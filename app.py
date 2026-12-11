import streamlit as st
import os
from utils.pdf_processor import process_pdf
from utils.rag_engine import RAGEngine
from utils.llm import GatewayBackend, GeminiBackend
from utils.errors import AppError
from utils import store

DEFAULT_GATEWAY_URL = "https://llm-gateway-ot13.onrender.com"
GATEWAY_QUESTION_CAP = 10  # per browser session, to protect the shared free quota


def make_backend(use_gateway, api_key):
    """Built per question so the sidebar choice always applies to the next answer."""
    if use_gateway:
        return GatewayBackend(_secret("GATEWAY_URL", DEFAULT_GATEWAY_URL), _secret("GATEWAY_API_KEY"))
    return GeminiBackend(api_key)


def _secret(name, default=None):
    """Read a Streamlit secret or environment variable, tolerating a missing secrets file."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name, default)

st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="wide")

# ── Session State ─────────────────────────────────────────
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = None
if "collection_name" not in st.session_state:
    st.session_state.collection_name = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "pdf_stats" not in st.session_state:
    st.session_state.pdf_stats = {}
if "questions_asked" not in st.session_state:
    st.session_state.questions_asked = 0

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.title("📄 PDF Chatbot")
    st.caption("RAG · Embeddings · ChromaDB")
    st.divider()

    st.markdown("**🤖 Answer with**")
    mode = st.radio("Answer with", ["LLM Gateway (no key needed)", "My own Gemini key"],
                    label_visibility="collapsed")
    use_gateway = mode.startswith("LLM Gateway")
    api_key = None
    if use_gateway:
        st.caption(f"Answers go through an LLM gateway with fallback and caching. "
                   f"Limit: {GATEWAY_QUESTION_CAP} questions per session. "
                   "The first request can take up to a minute while the gateway wakes up.")
    else:
        api_key = st.text_input("API Key", type="password", placeholder="AIza...",
                                label_visibility="collapsed")
        if api_key:
            st.success("API Key set!")

    st.divider()

    st.markdown("**📂 Upload PDF**")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf", label_visibility="collapsed")

    if uploaded_file:
        if st.button("⚡ Process PDF"):
            with st.spinner("Extracting text, chunking, embedding..."):
                try:
                    # Each session owns one collection; replace it on re-upload.
                    store.delete_collection(store.get_client(), st.session_state.collection_name)
                    name = store.new_collection_name()
                    stats = process_pdf(uploaded_file, name)
                    st.session_state.collection_name = name
                    st.session_state.rag_engine = RAGEngine(name)
                    st.session_state.pdf_name = uploaded_file.name
                    st.session_state.pdf_stats = stats
                    st.session_state.chat_history = []
                    st.success(f"✅ Ready! {stats['chunks']} chunks indexed.")
                except AppError as e:
                    st.error(str(e))
                except Exception:
                    st.error("Something went wrong while processing this PDF. Please try another file.")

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
    over_cap = use_gateway and st.session_state.questions_asked >= GATEWAY_QUESTION_CAP
    if over_cap:
        st.warning(f"You have used the {GATEWAY_QUESTION_CAP} free questions for this session. "
                   "Switch to 'My own Gemini key' in the sidebar to keep going.")
    if prompt := st.chat_input("Ask anything about the PDF...", disabled=over_cap):
        st.session_state.questions_asked += 1
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching and generating answer..."):
                try:
                    if not use_gateway and not api_key:
                        raise AppError("Enter your Gemini API key in the sidebar, or switch to the LLM Gateway.")
                    result = st.session_state.rag_engine.query(
                        prompt, make_backend(use_gateway, api_key), top_k=top_k)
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

                except AppError as e:
                    err_msg = f"❌ {e}"
                    st.error(err_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant", "content": err_msg, "sources": []})
                except Exception as e:
                    err_msg = f"❌ Error: {str(e)}"
                    st.error(err_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": err_msg,
                        "sources": []
                    })