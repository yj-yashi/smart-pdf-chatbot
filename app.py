import streamlit as st
import os
from utils.pdf_processor import process_pdf
from utils.rag_engine import RAGEngine

st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="wide")

# ── Session State ─────────────────────────────────────────
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "pdf_stats" not in st.session_state:
    st.session_state.pdf_stats = {}

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.title("📄 PDF Chatbot")
    st.caption("RAG · Embeddings · ChromaDB")
    st.divider()

    st.markdown("**🔑 Gemini API Key**")
    api_key = st.text_input("API Key", type="password", placeholder="AIza...", label_visibility="collapsed")
    if api_key:
        st.success("API Key set!")

    st.divider()

    st.markdown("**📂 Upload PDF**")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf", label_visibility="collapsed")

    if uploaded_file:
        if st.button("⚡ Process PDF"):
            if not api_key:
                st.error("Please enter your Gemini API key first.")
            else:
                with st.spinner("Extracting text, chunking, embedding..."):
                    try:
                        stats = process_pdf(uploaded_file)
                        st.session_state.rag_engine = RAGEngine(api_key=api_key)
                        st.session_state.pdf_name = uploaded_file.name
                        st.session_state.pdf_stats = stats
                        st.session_state.chat_history = []
                        st.success(f"✅ Ready! {stats['chunks']} chunks indexed.")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")

    st.divider()

    if st.session_state.pdf_stats:
        s = st.session_state.pdf_stats
        col1, col2 = st.columns(2)
        col1.metric("Pages", s.get("pages", "—"))
        col2.metric("Chunks", s.get("chunks", "—"))

    st.divider()
    top_k = st.slider("Chunks to retrieve", 2, 8, 4)
    show_sources = st.toggle("Show source chunks", value=True)

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()

# ── Main Area ─────────────────────────────────────────────
if not st.session_state.rag_engine:
    st.title("📄 PDF Chatbot")
    st.markdown("Upload a PDF in the sidebar, then ask questions about it.")
    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("🔍 **Semantic Search**\n\nFinds relevant chunks using embeddings, not just keywords")
    with col2:
        st.info("🧠 **RAG Pipeline**\n\nRetrieval-Augmented Generation with ChromaDB vector store")
    with col3:
        st.info("⚡ **Gemini LLM**\n\nPowered by Google Gemini for accurate, grounded answers")

else:
    st.markdown(f"**Chatting with:** `{st.session_state.pdf_name}`")
    st.divider()

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and show_sources and msg.get("sources"):
                with st.expander("📎 Source chunks used"):
                    for i, src in enumerate(msg["sources"], 1):
                        st.markdown(f"**Chunk {i} · Page {src.get('page', '?')}** (similarity: {src.get('score', '?')})")
                        st.caption(src['text'][:300])

    # Chat input
    if prompt := st.chat_input("Ask anything about the PDF..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching and generating answer..."):
                try:
                    result = st.session_state.rag_engine.query(prompt, top_k=top_k)
                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    if show_sources and sources:
                        with st.expander("📎 Source chunks used"):
                            for i, src in enumerate(sources, 1):
                                st.markdown(f"**Chunk {i} · Page {src.get('page', '?')}** (similarity: {src.get('score', '?')})")
                                st.caption(src['text'][:300])

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:
                    err_msg = f"❌ Error: {str(e)}"
                    st.error(err_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": err_msg,
                        "sources": []
                    })