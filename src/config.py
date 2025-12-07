import os

# Model Configuration
MODELS = {
    "chat": ["ministral-3:latest", "qwen2.5:latest"],
    "ocr": "deepseek-ocr:latest",
    "summary": "qwen3:latest",
    "translate": "qwen3:latest",
    "rag_embedding": "bge-m3:latest",
    "rag_generation": "ministral-3:latest",
    "web_search": "qwen2.5:latest",
    "image_description": "qwen3-vl:latest",
    "object_detection": "qwen3-vl:latest"
}

# API Configuration
OLLAMA_API_BASE = "http://localhost:11434/v1"
OLLAMA_API_KEY = "ollama" # Not used but required by client

# Paths
VECTOR_DB_PATH = os.path.join(os.getcwd(), "chroma_db")

# Fallback Messages
FALLBACK_ERROR_MSG = "Systemfehler: Das erforderliche Ollama-Modell ist nicht verfügbar. Bitte überprüfen Sie Ihre Ollama-Instanz."
