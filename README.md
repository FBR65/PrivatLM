# PrivatLM

PrivatLM is a modular, local-first AI workspace built around Ollama. It
provides a single web interface for chat, document analysis, retrieval-augmented
generation (RAG), web search and image analysis. Everything runs on your own
machine by default; only the optional web search and an explicitly configured
external embedding provider leave the local network. The application talks to
Ollama through its OpenAI-compatible API, so it also works with other
OpenAI-compatible endpoints such as OpenRouter.

## Features

*   **Multi-model chat**: Streaming chat interface. Available models are
    discovered dynamically from the configured endpoint.
*   **Document analysis**:
    *   **Summarisation**: Concise summaries of uploaded documents.
    *   **Translation**: Translates document content into German.
    *   **OCR**: Converts images and PDFs to text using vision-language models
        (for example DeepSeek-OCR), with page-by-page streaming feedback and
        high-resolution rendering.
*   **Knowledge base (RAG)**:
    *   Indexes documents (PDF, TXT, DOCX, HTML) in a local ChromaDB vector
        store.
    *   Answers questions with retrieved context from the indexed documents.
    *   Optional fallback embedding backend when the Ollama instance does not
        provide an embedding model.
*   **Web search**: Live DuckDuckGo searches with cited, synthesised answers.
*   **Image analysis**:
    *   **Description**: Detailed image descriptions.
    *   **Object detection**: Identifies objects and draws bounding boxes
        directly on the image.

## Requirements

*   **Ollama** (v0.1.28 or newer recommended) or any OpenAI-compatible API.
*   **Python** 3.10 or newer.
*   **uv** (recommended) or `pip`.
*   **Podman** or **Docker** (optional, for the container image).

## Installation

1.  **Clone the repository**

    ```bash
    git clone https://github.com/FBR65/PrivatLM.git
    cd PrivatLM
    ```

2.  **Install dependencies**

    With uv (recommended):

    ```bash
    uv sync
    ```

    Or with pip:

    ```bash
    python -m venv .venv
    source .venv/bin/activate
    pip install -e .
    ```

3.  **System dependencies**

    PDF rendering uses pypdfium2, which ships prebuilt PDFium binaries for
    common platforms. No additional system packages are normally required.

## Configuration

Configuration is read from environment variables in `src/config.py`; the
defaults target a local Ollama instance. Copy `.env.example` and adjust the
values for your setup.

### LLM endpoint

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_API_BASE` | `http://localhost:11434/v1` | OpenAI-compatible base URL (Ollama, OpenRouter, ...). |
| `LLM_API_KEY` | `ollama` | API key for the endpoint. |
| `CHAT_MODELS` | `ministral-3:latest,qwen2.5:latest` | Comma-separated list of chat models. |
| `OCR_MODEL` | `deepseek-ocr:latest` | Vision model used for OCR. |
| `SUMMARY_MODEL` | `qwen3:latest` | Model used for summarisation. |
| `TRANSLATE_MODEL` | `qwen3:latest` | Model used for translation. |
| `RAG_GENERATION_MODEL` | `ministral-3:latest` | Model used to answer RAG questions. |
| `WEB_SEARCH_MODEL` | `qwen2.5:latest` | Model used to synthesise web search results. |
| `IMAGE_DESCRIPTION_MODEL` | `qwen3-vl:latest` | Vision model for image descriptions. |
| `OBJECT_DETECTION_MODEL` | `qwen3-vl:latest` | Vision model for object detection. |
| `VECTOR_DB_PATH` | `./chroma_db` | Location of the ChromaDB vector store. |

Download the models you need from Ollama:

```bash
ollama pull qwen3-vl
ollama pull bge-m3
```

### Ollama Cloud

Ollama Cloud exposes the same OpenAI-compatible API. To run the models in the
cloud instead of locally:

```bash
export LLM_API_BASE="https://ollama.com/v1"
export LLM_API_KEY="<your Ollama Cloud API key>"
# Choose models available in your Ollama Cloud plan, for example:
export CHAT_MODELS="gemma4:31b,deepseek-v4.1-flash"
```

If your Ollama Cloud plan has no embedding model, keep the LLM endpoint on
Ollama Cloud and use OpenRouter for embeddings with the fallback variables
described below.

### Embeddings and OpenRouter fallback

RAG requires an embedding model. Ollama serves `bge-m3`, which PrivatLM uses by
default. If the Ollama instance has no embedding model, configure a fallback
endpoint. OpenRouter offers an OpenAI-compatible `/embeddings` API and serves
`baai/bge-m3`, the same 1024-dimensional model:

```bash
export LLM_API_BASE="http://localhost:11434/v1"       # chat via Ollama
export EMBEDDING_FALLBACK_API_BASE="https://openrouter.ai/api/v1"
export EMBEDDING_FALLBACK_API_KEY="sk-or-v1-..."
export EMBEDDING_FALLBACK_MODEL="baai/bge-m3"
```

To send chat and vision requests through OpenRouter as well, point
`LLM_API_BASE` at `https://openrouter.ai/api/v1`, set `LLM_API_KEY` to your
OpenRouter key and override the model variables with OpenRouter model IDs. Also
set `EMBEDDING_MODEL` (for example `baai/bge-m3`) or `EMBEDDING_API_BASE` back
to your Ollama endpoint. The fallback is only used if the primary endpoint
cannot produce an embedding; if neither backend works, document import fails
with a clear error instead of silently storing zero vectors.

Existing ChromaDB collections are tied to the embedding dimension. If you switch
to a model with a different dimension, remove the old `chroma_db` directory or
clear the knowledge base before indexing new documents.

## Usage

1.  **Start Ollama**

    ```bash
    ollama serve
    ```

2.  **Start the application**

    ```bash
    uv run python -m src.app
    ```

    The interface is available at <http://localhost:7860>.

## Container usage

The repository contains a `Dockerfile` and a `compose.yaml` that work with both
Podman and Docker.

### Build and run with Podman

```bash
podman build --format docker -t localhost/privatlm:latest .
podman volume create privatlm-data
podman run -d --name privatlm \
    -p 7860:7860 \
    -e LLM_API_BASE="http://host.containers.internal:11434/v1" \
    -e LLM_API_KEY="ollama" \
    -v privatlm-data:/app/chroma_db \
    localhost/privatlm:latest
```

`--format docker` is required for Podman to keep the image health check; without
it the container still runs, only the health check is omitted.

`host.containers.internal` resolves to the Podman host, where Ollama listens on
port 11434. With `--network=host` you can use `http://localhost:11434/v1`
instead.

To use OpenRouter as the embedding fallback, add:

```bash
    -e EMBEDDING_FALLBACK_API_BASE="https://openrouter.ai/api/v1" \
    -e EMBEDDING_FALLBACK_API_KEY="sk-or-v1-..." \
    -e EMBEDDING_FALLBACK_MODEL="baai/bge-m3"
```

### Compose

```bash
podman compose up -d --build
# or: docker compose up -d --build
```

The named volume `privatlm-data` keeps the vector database across container
restarts. Check the status with `podman logs -f privatlm`; the image includes a
health check for the Gradio endpoint.

## Project structure

*   `src/app.py`: Entry point and Gradio user interface.
*   `src/llm_engine.py`: Wrapper for OpenAI-compatible LLM communication.
*   `src/doc_processor.py`: File parsing, PDF rendering (pypdfium2) and OCR.
*   `src/web_search.py`: DuckDuckGo integration and answer synthesis.
*   `src/vector_store.py`: ChromaDB integration and embedding fallback logic.
*   `src/config.py`: Central configuration for models, endpoints and paths.
*   `Dockerfile`, `compose.yaml`: Container build and runtime configuration.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
