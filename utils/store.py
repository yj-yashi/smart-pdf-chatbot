"""ChromaDB plumbing. Each browser session gets its own collection, so visitors
cannot see or overwrite each other's documents."""
from __future__ import annotations

import time
import uuid
from functools import lru_cache

CHROMA_DIR = "./chroma_db"
MAX_AGE_S = 3600  # collections older than this are removed


@lru_cache(maxsize=1)
def get_client():
    import chromadb
    return chromadb.PersistentClient(path=CHROMA_DIR)


@lru_cache(maxsize=1)
def default_embedding_function():
    """Loaded once per process. Loading the model is the slow part, so it must
    not happen on every upload or every question."""
    from chromadb.utils import embedding_functions
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


def new_collection_name() -> str:
    return "pdf_" + uuid.uuid4().hex[:16]


def create_collection(client, name: str, ef):
    return client.create_collection(
        name=name, embedding_function=ef,
        metadata={"hnsw:space": "cosine", "created": time.time()})


def delete_collection(client, name: str | None) -> None:
    if not name:
        return
    try:
        client.delete_collection(name)
    except Exception:  # already gone
        pass


def sweep_old(client, keep: str | None = None, max_age_s: float = MAX_AGE_S) -> int:
    """Delete other sessions' collections older than max_age_s. Returns how many."""
    removed = 0
    now = time.time()
    for c in client.list_collections():
        name = getattr(c, "name", c)
        if name == keep or not str(name).startswith("pdf_"):
            continue
        try:
            created = (client.get_collection(name).metadata or {}).get("created", 0)
        except Exception:
            continue
        if now - float(created) > max_age_s:
            delete_collection(client, name)
            removed += 1
    return removed
