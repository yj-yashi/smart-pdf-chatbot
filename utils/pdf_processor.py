import os
import tempfile
import chromadb
from chromadb.utils import embedding_functions
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "pdf_chunks"


def process_pdf(uploaded_file) -> dict:
    # Step 1: Save uploaded file to disk temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        # Step 2: Extract text page by page
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        # Step 3: Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_documents(pages)

        # Step 4: Store in ChromaDB (embeddings happen automatically)
        _store_chunks(chunks)

        return {
            "pages": len(pages),
            "chunks": len(chunks),
        }

    finally:
        os.unlink(tmp_path)


def _store_chunks(chunks):
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Drop old collection so each new PDF starts fresh
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"}
    )

    ids       = [f"chunk_{i}" for i in range(len(chunks))]
    documents = [c.page_content for c in chunks]
    metadatas = [
        {
            "page": str(c.metadata.get("page", 0) + 1),
            "source": c.metadata.get("source", "pdf")
        }
        for c in chunks
    ]

    # Insert in batches of 500
    batch_size = 500
    for i in range(0, len(ids), batch_size):
        collection.add(
            ids=ids[i:i+batch_size],
            documents=documents[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size]
        )