import streamlit as st
from datetime import datetime
import time

# Import RAG
from rag_module import rag_qa

st.set_page_config(page_title="AWS RAG Assistant", page_icon="🤖", layout="wide")

st.title("🤖 AWS Generative AI RAG Assistant")
st.markdown("Ask about AWS Well-Architected, Generative AI Lens, Responsible AI")

# Sidebar
with st.sidebar:
    k = st.slider("Documents to retrieve", 1, 5, 3)

# Session history
if "history" not in st.session_state:
    st.session_state.history = []

# Input
col1, col2 = st.columns([4, 1])
with col1:
    query = st.text_input("Your question:", placeholder="Responsible AI pillars?")
with col2:
    if st.button("🔍 Ask", use_container_width=True):
        if query.strip():
            with st.spinner("Answering..."):
                # Call RAG
                result = rag_qa(query.strip(), k=k)
                
                # Store in history
                st.session_state.history.append({
                    "query": query.strip(),
                    "answer": result["answer"],
                    "docs": result["retrieved_docs"],
                    "latency": result["latency"],
                    "timestamp": datetime.now().isoformat()
                })
                
                # Clear input
                st.rerun()

# Show latest answer
if st.session_state.history:
    latest = st.session_state.history[-1]
    
    st.markdown("### 📝 Answer")
    st.write(latest["answer"])
    
    st.markdown("### 📚 Sources")
    for doc in latest["docs"]:
        st.write(f"• {doc}")
    
    st.markdown(f"**Latency:** {latest['latency']:.2f}s")

# History
if len(st.session_state.history) > 1:
    st.markdown("---")
    st.subheader("📜 History")
    for item in reversed(st.session_state.history[:-1]):
        with st.expander(item["query"][:50]):
            st.write(item["answer"][:300] + "...")

