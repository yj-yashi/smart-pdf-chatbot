import chromadb
from chromadb.utils import embedding_functions
from google import genai

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "pdf_chunks"


class RAGEngine:
    def __init__(self, api_key: str):
        # New SDK
        self.client = genai.Client(api_key=api_key)
        self.model = "gemini-3.5-flash-lite"

        # Same embedding function used during indexing
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        self.chroma = chromadb.PersistentClient(path=CHROMA_DIR)

    def _get_collection(self):
        return self.chroma.get_collection(
            name=COLLECTION_NAME,
            embedding_function=self.ef
        )

    def query(self, question: str, top_k: int = 4) -> dict:
        # Step 1: Semantic search in ChromaDB
        collection = self._get_collection()
        results = collection.query(
            query_texts=[question],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieved_docs = results["documents"][0]
        retrieved_meta = results["metadatas"][0]
        distances      = results["distances"][0]

        # Build sources list for UI display
        sources = [
            {
                "text":  doc,
                "page":  meta.get("page", "?"),
                "score": round(1 - dist, 3)
            }
            for doc, meta, dist in zip(retrieved_docs, retrieved_meta, distances)
        ]

        # Step 2: Build prompt with retrieved context
        context = "\n\n---\n\n".join(
            f"[Page {s['page']}]\n{s['text']}"
            for s in sources
        )

        prompt = f"""You are a helpful assistant that answers questions based ONLY on the provided PDF content.

INSTRUCTIONS:
- Answer using ONLY the context below.
- If the context doesn't contain enough information, say: "I couldn't find relevant information in the PDF for this question."
- Be concise but complete.
- Mention which page the information comes from when relevant.

CONTEXT FROM PDF:
{context}

QUESTION:
{question}

ANSWER:"""

        # Step 3: Call Gemini
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt
        )

        return {
            "answer":  response.text.strip(),
            "sources": sources
        }