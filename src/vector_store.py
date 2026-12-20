import chromadb
from chromadb.utils import embedding_functions
from src.llm_engine import OllamaClient
from src.config import (
    VECTOR_DB_PATH,
    MODELS,
    EMBEDDING_API_BASE,
    EMBEDDING_API_KEY,
    EMBEDDING_FALLBACK_API_BASE,
    EMBEDDING_FALLBACK_API_KEY,
    EMBEDDING_FALLBACK_MODEL,
)
import uuid
import logging

logger = logging.getLogger(__name__)


class OllamaEmbeddingFunction(embedding_functions.EmbeddingFunction):
    """Embedding function with an optional OpenAI-compatible fallback.

    The primary embedding endpoint defaults to the configured LLM endpoint
    (usually Ollama). When it does not serve the configured embedding model,
    a second endpoint such as OpenRouter is used instead.
    """

    def __init__(self):
        self.primary = OllamaClient(
            base_url=EMBEDDING_API_BASE,
            api_key=EMBEDDING_API_KEY,
        )
        self.fallback = None
        if EMBEDDING_FALLBACK_API_BASE:
            self.fallback = OllamaClient(
                base_url=EMBEDDING_FALLBACK_API_BASE,
                api_key=EMBEDDING_FALLBACK_API_KEY or "unused",
            )

    def _embed(self, text: str) -> list:
        embedding = self.primary.embeddings(
            model=MODELS['rag_embedding'], prompt=text
        )
        if embedding:
            return embedding

        if self.fallback is not None:
            logger.warning(
                "Primary embedding model %s is unavailable, using fallback "
                "model %s via %s",
                MODELS['rag_embedding'],
                EMBEDDING_FALLBACK_MODEL,
                EMBEDDING_FALLBACK_API_BASE,
            )
            embedding = self.fallback.embeddings(
                model=EMBEDDING_FALLBACK_MODEL, prompt=text
            )
            if embedding:
                return embedding

        raise RuntimeError(
            "No embedding backend available. Pull the configured Ollama "
            f"embedding model ({MODELS['rag_embedding']}) or configure "
            "EMBEDDING_FALLBACK_API_BASE / EMBEDDING_FALLBACK_API_KEY."
        )

    def __call__(self, input):
        # input is a list of strings
        return [self._embed(text) for text in input]


class RAGEngine:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
        self.embedding_fn = OllamaEmbeddingFunction()
        self.collection = self.client.get_or_create_collection(
            name="documents",
            embedding_function=self.embedding_fn
        )
        self.llm = OllamaClient()

    def add_document(self, text, doc_id=None):
        if not doc_id:
            doc_id = str(uuid.uuid4())

        chunks = self._chunk_text(text)
        ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
        metadatas = [{"source": doc_id, "chunk_index": i} for i in range(len(chunks))]

        self.collection.add(
            documents=chunks,
            ids=ids,
            metadatas=metadatas
        )
        return len(chunks)

    def query(self, question, n_results=3):
        results = self.collection.query(
            query_texts=[question],
            n_results=n_results
        )
        # results['documents'] is a list of lists (one list per query)
        context = "\n".join(results['documents'][0]) if results['documents'] else ""
        sources = results['metadatas'][0] if results['metadatas'] else []

        # Now generate answer
        prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer the question based on the context provided."
        answer = self.llm.chat(MODELS['rag_generation'], messages=[{'role': 'user', 'content': prompt}])

        response_content = answer.get('message', {}).get('content', "No answer generated.")

        return response_content, sources

    def _chunk_text(self, text, chunk_size=1000, overlap=100):
        chunks = []
        if len(text) < chunk_size:
            return [text]
        for i in range(0, len(text), chunk_size - overlap):
            chunks.append(text[i:i + chunk_size])
        return chunks

    def clear_database(self):
        try:
            self.client.delete_collection("documents")
            self.collection = self.client.get_or_create_collection(name="documents", embedding_function=self.embedding_fn)
            return True
        except Exception as e:
            logger.error(f"Error clearing DB: {e}")
            return False
