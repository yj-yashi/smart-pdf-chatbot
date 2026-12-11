# 📄 Smart PDF Chatbot — RAG Project

> Ask questions about any PDF using AI. Built with LangChain, ChromaDB, and Gemini.

**Live demo: [smart-pdf-chatbot-yj.streamlit.app](https://smart-pdf-chatbot-yj.streamlit.app)** (paste your own free Gemini key in the sidebar)

---

## 🏗️ Architecture
PDF Upload
↓
PyPDFLoader → Extract text (page by page)
↓
RecursiveCharacterTextSplitter → Chunks (800 chars, 100 overlap)
↓
SentenceTransformer (all-MiniLM-L6-v2) → Embeddings (local, free)
↓
ChromaDB → Persist vectors to disk
↓
User Question → Embed → Cosine Similarity Search → Top-K chunks
↓
Answer backend (chosen in the sidebar) → Answer grounded in retrieved context

---

## 🔀 Answer backends

Retrieval always runs locally. Only the last step, writing the answer, has two options (`utils/llm.py`):

| Option | How it works |
|---|---|
| **LLM Gateway** (default on the live demo) | Sends the prompt to my [llm-gateway](https://github.com/yj-yashi/llm-gateway), an OpenAI-compatible proxy with fallback, caching and request logging. No key needed from the visitor, capped at 10 questions per session. |
| **Your own Gemini key** | Calls Google directly with the key you paste in. Never stored. |

Set `GATEWAY_URL` and `GATEWAY_API_KEY` as Streamlit secrets or environment variables to point at your own gateway.

```bash
pip install -r requirements-dev.txt
pytest -q          # tests for both backends and their error handling
```

---

## ⚙️ Tech Stack

| Purpose        | Tool                          |
|----------------|-------------------------------|
| Language       | Python 3.13                   |
| UI             | Streamlit                     |
| RAG Framework  | LangChain                     |
| Vector DB      | ChromaDB (persistent, local)  |
| Embeddings     | sentence-transformers (local) |
| LLM            | Gemini (direct) or any model via the gateway |
| PDF Parsing    | PyPDFLoader                   |

---

## 🚀 Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/smart-pdf-chatbot.git
cd smart-pdf-chatbot
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Get a Gemini API Key
- Go to: https://aistudio.google.com/app/apikey
- Create a free API key

### 5. Run the app
```bash
streamlit run app.py
```

---

## 🗂️ Project Structure
smart-pdf-chatbot/
│
├── app.py                  # Streamlit UI + chat logic
├── requirements.txt        # All dependencies
├── README.md
│
├── utils/
│   ├── init.py
│   ├── pdf_processor.py    # PDF → chunks → ChromaDB
│   └── rag_engine.py       # Query → semantic search → Gemini answer
│
└── chroma_db/              # Auto-created, stores vector embeddings

---

## 💡 How to Use

1. Open the app at http://localhost:8501
2. Enter your **Gemini API key** in the sidebar
3. Upload any **PDF file**
4. Click **⚡ Process PDF**
5. Ask questions in the chat box
6. Toggle **Show source chunks** to see which parts of the PDF were used

---

## 🎯 Key Concepts

**RAG (Retrieval-Augmented Generation)** — Instead of relying on the LLM's memory, we store PDF content as vectors and retrieve only the relevant chunks at query time. This makes answers accurate and grounded.

**Embeddings** — Text is converted to 384-dimensional vectors using `all-MiniLM-L6-v2`. Similar meaning = similar vectors = close in vector space.

**Vector Database** — ChromaDB stores embeddings on disk and uses HNSW index for fast cosine similarity search.

**Chunking** — `RecursiveCharacterTextSplitter` splits text at natural boundaries with overlap to prevent important sentences from being cut off.

## Limits and design notes

- **Per-session storage.** Each browser session gets its own ChromaDB collection, so visitors never see each other's documents. Collections are replaced on re-upload and swept after an hour.
- **Upload limits.** 20 MB and 150 pages. Scanned PDFs with no text, corrupted files and password-protected files get a plain-English error.
- **Untrusted PDF text.** Retrieved text is fenced in the prompt and the model is told never to follow instructions found inside it. This reduces prompt-injection risk but cannot remove it.
- **No conversation memory yet.** Each question is answered on its own, so follow-ups like "what about page 3?" need the full question.
- Visitors supply their own free Gemini key in the sidebar if they don't use the gateway, and it is never stored.
- The app restarts on free hosting from time to time. If that happens mid-chat, it asks you to upload the PDF again.
