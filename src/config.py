"""Central configuration for PrivatLM.

Every value can be overridden with an environment variable, so the same
code (and the same container image) can talk to a local Ollama instance, a
remote Ollama instance or any OpenAI-compatible API such as OpenRouter.
"""

import os


def _model(env_name: str, default: str) -> str:
    """Return a model name from the environment, falling back to *default*."""
    return os.environ.get(env_name, default)


# Model configuration
MODELS = {
    "chat": [
        m.strip()
        for m in os.environ.get(
            "CHAT_MODELS", "ministral-3:latest,qwen2.5:latest"
        ).split(",")
        if m.strip()
    ],
    "ocr": _model("OCR_MODEL", "deepseek-ocr:latest"),
    "summary": _model("SUMMARY_MODEL", "qwen3:latest"),
    "translate": _model("TRANSLATE_MODEL", "qwen3:latest"),
    "rag_embedding": _model("EMBEDDING_MODEL", "bge-m3:latest"),
    "rag_generation": _model("RAG_GENERATION_MODEL", "ministral-3:latest"),
    "web_search": _model("WEB_SEARCH_MODEL", "qwen2.5:latest"),
    "image_description": _model("IMAGE_DESCRIPTION_MODEL", "qwen3-vl:latest"),
    "object_detection": _model("OBJECT_DETECTION_MODEL", "qwen3-vl:latest"),
}

# OpenAI-compatible LLM endpoint. Defaults to a local Ollama instance.
OLLAMA_API_BASE = os.environ.get(
    "LLM_API_BASE",
    os.environ.get("OLLAMA_API_BASE", "http://localhost:11434/v1"),
)
OLLAMA_API_KEY = os.environ.get(
    "LLM_API_KEY",
    os.environ.get("OLLAMA_API_KEY", "ollama"),
)

# Embeddings are requested from the primary endpoint first. If that endpoint
# does not provide the configured embedding model, PrivatLM can fall back to
# a second OpenAI-compatible endpoint, for example OpenRouter.
EMBEDDING_API_BASE = os.environ.get("EMBEDDING_API_BASE", OLLAMA_API_BASE)
EMBEDDING_API_KEY = os.environ.get("EMBEDDING_API_KEY", OLLAMA_API_KEY)
EMBEDDING_FALLBACK_API_BASE = os.environ.get("EMBEDDING_FALLBACK_API_BASE", "").strip()
EMBEDDING_FALLBACK_API_KEY = os.environ.get("EMBEDDING_FALLBACK_API_KEY", "").strip()
# `baai/bge-m3` is OpenRouter's ID for the same 1024-dimensional model that
# Ollama ships as `bge-m3`, so an existing ChromaDB collection stays usable.
EMBEDDING_FALLBACK_MODEL = _model("EMBEDDING_FALLBACK_MODEL", "baai/bge-m3")

# Paths
VECTOR_DB_PATH = os.environ.get(
    "VECTOR_DB_PATH", os.path.join(os.getcwd(), "chroma_db")
)

# Fallback messages
FALLBACK_ERROR_MSG = (
    "Systemfehler: Das erforderliche Modell ist nicht verfügbar. "
    "Bitte überprüfen Sie Ihre LLM-Instanz."
)
