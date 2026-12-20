"""Central configuration for PrivatLM.

Every value can be overridden with an environment variable, so the same
code (and the same container image) can talk to llama-swap or any other
OpenAI-compatible endpoint.
"""

import os


def _model(env_name: str, default: str) -> str:
    """Return a model name from the environment, falling back to *default*."""
    return os.environ.get(env_name, default)


def _flag(env_name: str, default: bool = True) -> bool:
    value = os.environ.get(env_name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


# Model configuration. The defaults match the model IDs used by llama-swap;
# override them when your llama-swap configuration uses different names.
MODELS = {
    "chat": [
        m.strip()
        for m in os.environ.get(
            "CHAT_MODELS", "Nemotron-3.5-Bolt-E4B,qwen2.5-7b-instruct"
        ).split(",")
        if m.strip()
    ],
    "ocr": _model("OCR_MODEL", "qwen3-vl-8b"),
    "summary": _model("SUMMARY_MODEL", "Nemotron-3.5-Bolt-E4B"),
    "translate": _model("TRANSLATE_MODEL", "Nemotron-3.5-Bolt-E4B"),
    "rag_embedding": _model("EMBEDDING_MODEL", "bge-m3-gguf"),
    "rag_generation": _model("RAG_GENERATION_MODEL", "Nemotron-3.5-Bolt-E4B"),
    "rerank": _model("RERANK_MODEL", "bge-reranker-v2-m3"),
    "web_search": _model("WEB_SEARCH_MODEL", "Nemotron-3.5-Bolt-E4B"),
    "image_description": _model("IMAGE_DESCRIPTION_MODEL", "qwen3-vl-8b"),
    "object_detection": _model("OBJECT_DETECTION_MODEL", "qwen3-vl-8b"),
}

# OpenAI-compatible LLM endpoint. llama-swap listens on port 8080 by default.
LLM_API_BASE = os.environ.get("LLM_API_BASE", "http://localhost:8080/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "llama-swap")

# Embeddings are requested from the primary endpoint first. If that endpoint
# does not provide the configured embedding model, PrivatLM can fall back to
# a second OpenAI-compatible endpoint, for example OpenRouter.
EMBEDDING_API_BASE = os.environ.get("EMBEDDING_API_BASE", LLM_API_BASE)
EMBEDDING_API_KEY = os.environ.get("EMBEDDING_API_KEY", LLM_API_KEY)
EMBEDDING_FALLBACK_API_BASE = os.environ.get("EMBEDDING_FALLBACK_API_BASE", "").strip()
EMBEDDING_FALLBACK_API_KEY = os.environ.get("EMBEDDING_FALLBACK_API_KEY", "").strip()
# `baai/bge-m3` is OpenRouter's ID for the same 1024-dimensional model that
# llama-swap serves as `bge-m3-gguf`, so an existing ChromaDB collection stays
# usable.
EMBEDDING_FALLBACK_MODEL = _model("EMBEDDING_FALLBACK_MODEL", "baai/bge-m3")

# Cross-encoder reranking. llama.cpp serves bge-reranker-v2-m3 through
# llama-swap at /v1/rerank. If the endpoint is unavailable, retrieval falls
# back to the RRF ranking instead of failing the query.
RERANK_API_BASE = os.environ.get("RERANK_API_BASE", LLM_API_BASE)
RERANK_API_KEY = os.environ.get("RERANK_API_KEY", LLM_API_KEY)
RERANK_TIMEOUT = int(os.environ.get("RERANK_TIMEOUT", "120"))
RAG_RERANK_ENABLED = _flag("RAG_RERANK_ENABLED", True)
# If the retrieved context names a special mode, run a targeted follow-up
# search for that mode's control page (for example "Modus Thermostat Innenraum"
# -> "Einstellungen der thermostatischen Kabine").
RAG_FOLLOWUP_ENABLED = _flag("RAG_FOLLOWUP_ENABLED", True)

# RAG retrieval tuning. Candidate chunks are fetched with both vector and
# keyword search, fused, reranked, and then expanded to their full page before
# they are sent to the generation model.
RAG_TOP_K = int(os.environ.get("RAG_TOP_K", "6"))
RAG_CANDIDATES = int(os.environ.get("RAG_CANDIDATES", "20"))
# 1000 characters keep every candidate below the reranker's 512-token batch
# limit while still preserving enough context for embeddings and BM25.
RAG_CHUNK_SIZE = int(os.environ.get("RAG_CHUNK_SIZE", "1000"))
RAG_CHUNK_OVERLAP = int(os.environ.get("RAG_CHUNK_OVERLAP", "200"))

# Paths
VECTOR_DB_PATH = os.environ.get(
    "VECTOR_DB_PATH", os.path.join(os.getcwd(), "data", "chroma_db")
)

# Fallback messages
FALLBACK_ERROR_MSG = (
    "Systemfehler: Das erforderliche Modell ist nicht verfügbar. "
    "Bitte überprüfen Sie Ihre LLM-Instanz."
)
