import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils import store
from utils.errors import PDFError

MAX_BYTES = 20 * 1024 * 1024
MAX_PAGES = 150


def process_pdf(uploaded_file, collection_name: str, client=None, ef=None) -> dict:
    """Index a PDF into its own collection. Raises PDFError with a readable message
    for files that are too big, unreadable, or contain no text."""
    data = uploaded_file.read()
    if len(data) > MAX_BYTES:
        raise PDFError(f"This file is {len(data) / 1e6:.0f} MB. The limit is {MAX_BYTES // 1024 // 1024} MB.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        try:
            pages = PyPDFLoader(tmp_path).load()
        except Exception as e:  # noqa: BLE001 - malformed or encrypted files
            raise PDFError("Could not read this file as a PDF. It may be corrupted or password protected.") from e

        if len(pages) > MAX_PAGES:
            raise PDFError(f"This PDF has {len(pages)} pages. The limit is {MAX_PAGES}.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800, chunk_overlap=100, separators=["\n\n", "\n", ". ", " ", ""])
        chunks = [c for c in splitter.split_documents(pages) if c.page_content.strip()]
        if not chunks:
            raise PDFError("No readable text found in this PDF. It may be a scan or images only.")

        client = client or store.get_client()
        ef = ef or store.default_embedding_function()
        _store_chunks(client, ef, collection_name, chunks)
        store.sweep_old(client, keep=collection_name)
        return {"pages": len(pages), "chunks": len(chunks)}
    finally:
        os.unlink(tmp_path)


def _store_chunks(client, ef, collection_name, chunks):
    collection = store.create_collection(client, collection_name, ef)
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    documents = [c.page_content for c in chunks]
    metadatas = [{"page": str(c.metadata.get("page", 0) + 1),
                  "source": c.metadata.get("source", "pdf")} for c in chunks]
    for i in range(0, len(ids), 500):
        collection.add(ids=ids[i:i + 500], documents=documents[i:i + 500],
                       metadatas=metadatas[i:i + 500])
