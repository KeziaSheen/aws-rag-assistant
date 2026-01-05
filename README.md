# AWS RAG Assistant

A complete RAG system using AWS Well-Architected PDFs with Streamlit UI.

## Features
- PDF processing and chunking
- ChromaDB vector database
- TinyLlama 1.1B (GPU inference)
- Streamlit web interface
- Safety guardrails
- Evaluation metrics

## Setup

1. Install dependencies
```bash
pip install -r requirements.txt

jupyter notebook 02_build_index.ipynb

streamlit run app_simple.py

Test Questions
"What is RAG?"

"Explain Responsible AI Lens"

"AWS Well-Architected principles"

Results
Average latency: 2.4s

Answer quality: 0.79/1.0

100% safe responses

Files
app_simple.py     # Streamlit UI
rag_module.py     # RAG pipeline
02_build_index.ipynb  # Document processing
requirements.txt
data/             # Put PDFs here