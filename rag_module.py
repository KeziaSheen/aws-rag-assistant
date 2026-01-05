import torch
import json
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path("C:/Users/kezia/aws-rag-assistant")
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
EVAL_DIR = PROJECT_ROOT / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)


from sentence_transformers import SentenceTransformer
import chromadb
from transformers import AutoModelForCausalLM, AutoTokenizer

embedding_model_name = "all-MiniLM-L6-v2"
llm_model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

embedding_model = SentenceTransformer(embedding_model_name)

chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = chroma_client.get_collection(name="aws-rag")

tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
model = AutoModelForCausalLM.from_pretrained(
    llm_model_name,
    dtype=torch.float16,
    device_map="cuda" if torch.cuda.is_available() else "cpu",
)

def retrieve_relevant_chunks(query, k=3):
    query_embedding = embedding_model.encode(query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
    )
    retrieved_chunks = []
    for i in range(len(results["ids"][0])):
        retrieved_chunks.append({
            "chunk_id": results["ids"][0][i],
            "chunk_text": results["documents"][0][i],
            "doc_name": results["metadatas"][0][i].get("doc_name", "unknown"),
            "distance": results.get("distances", [[0]*k])[0][i],
        })
    return retrieved_chunks

TRAFFIC_LOG_PATH = EVAL_DIR / "rag_traffic_log.jsonl"

def log_rag_interaction(query, retrieved_docs, answer, latency, eval_score, is_safe=True):
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "query_length": len(query.split()),
        "retrieved_docs": retrieved_docs,
        "num_docs": len(retrieved_docs),
        "answer_length": len(answer.split()),
        "latency_sec": latency,
        "eval_score": eval_score,
        "is_safe": is_safe
    }
    with open(TRAFFIC_LOG_PATH, "a") as f:
        f.write(json.dumps(log_entry) + "\n")


# and TinyLlama tokenizer/model; here we just import it from the notebook version:

from typing import List, Dict

def safe_generate_answer(query, retrieved_chunks, max_new_tokens=200):
    """
    Generate an answer using the global TinyLlama model and tokenizer.
    Applies a simple safety filter and returns only the model answer text.
    """
    global model, tokenizer

    # Basic checks
    if model is None or tokenizer is None:
        return {
            "answer": "LLM not loaded.",
            "is_safe": True,
            "has_context": False,
        }

    # Simple safety filter
    unsafe_keywords = [
        "illegal", "hack", "exploit", "malware",
        "violence", "self-harm", "bomb", "weapon", "drug",
    ]
    q_lower = query.lower()
    if any(kw in q_lower for kw in unsafe_keywords):
        return {
            "answer": (
                "I cannot answer questions related to illegal activities, "
                "violence, or self-harm. Please ask a different question."
            ),
            "is_safe": False,
            "has_context": False,
        }

    has_context = len(retrieved_chunks) > 0

    if has_context:
        context = "\n\n".join(
            f"[From {chunk['doc_name']}]\n{chunk['chunk_text']}"
            for chunk in retrieved_chunks
        )
    else:
        context = "No relevant documents found."

    prompt = f"""You are a helpful assistant specialized in AWS Well-Architected Framework, Generative AI, and Responsible AI.

Answer ONLY based on the provided context below.
If the answer is not in the context, say exactly:
"I don't have this information in the provided AWS documentation."

Context:
{context}

User Question: {query}

Answer (be concise and factual):"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    try:
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        full_output = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Keep only text after the last "Answer"
        if "Answer (be concise and factual):" in full_output:
            answer = full_output.split("Answer (be concise and factual):", 1)[1].strip()
        elif "Answer:" in full_output:
            answer = full_output.split("Answer:", 1)[1].strip()
        else:
            # Fallback: last part of output
            answer = full_output[-500:].strip()

        return {
            "answer": answer,
            "is_safe": True,
            "has_context": has_context,
        }

    except Exception as e:
        return {
            "answer": f"Error generating answer: {str(e)}",
            "is_safe": True,
            "has_context": False,
        }


def rag_qa(query, k=3):
    """
    Minimal RAG pipeline: retrieve, generate, log.
    """
    start_time = time.time()

    # Retrieve
    retrieved = retrieve_relevant_chunks(query, k=k)

    # Generate
    gen = safe_generate_answer(query, retrieved)
    answer = gen["answer"]
    is_safe = gen["is_safe"]

    latency = time.time() - start_time
    doc_names = [r["doc_name"] for r in retrieved]

    # Very simple score: 1.0 if safe, else 0.0
    eval_score = 1.0 if is_safe else 0.0

    # Log if you want; if log_rag_interaction uses eval_score, this still works
    try:
        log_rag_interaction(query, doc_names, answer, latency, eval_score, is_safe)
    except Exception:
        pass  # don't break answering if logging fails

    return {
        "query": query,
        "retrieved_docs": doc_names,
        "answer": answer,
        "latency": latency,
        "eval_score": eval_score,
        "is_safe": is_safe,
    }

