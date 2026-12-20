# PrivatLM

PrivatLM is a modular, local-first AI workspace built around **llama-swap**.
It provides a single web interface for chat, document analysis,
retrieval-augmented generation (RAG), web search and image analysis.
Everything runs on your own machine by default; only the optional web search
and an explicitly configured external provider leave the local network.
PrivatLM talks to llama-swap through its OpenAI-compatible API, so any other
OpenAI-compatible endpoint works as well.

## Features

*   **Multi-model chat**: Streaming chat interface. Available models are
    discovered dynamically from the configured endpoint.
*   **Document analysis**:
    *   **Summarisation**: Concise summaries of uploaded documents.
    *   **Translation**: Translates document content into German.
    *   **OCR**: Converts images and PDFs to text using vision-language models,
        with page-by-page streaming feedback and high-resolution rendering.
*   **Knowledge base (RAG)**:
    *   Indexes documents (PDF, TXT, DOCX, HTML) in a local ChromaDB vector
        store.
    *   PDF pages are stored with their page numbers, so answers can cite the
        exact page and short notes at the end of a page are not lost.
    *   Retrieval combines dense vector search with BM25 keyword search,
        fuses both rankings and reranks the candidates with a cross-encoder.
    *   Answers questions with retrieved context from the indexed documents and
        explicitly asks the model for conditions, exceptions and automatic
        deactivation cases.
    *   Optional fallback embedding backend when the primary endpoint does not
        provide an embedding model.
    *   Documents indexed by older versions remain searchable, but page
        numbers and page expansion require re-indexing them.
*   **Web search**: Live DuckDuckGo searches with cited, synthesised answers.
*   **Image analysis**:
    *   **Description**: Detailed image descriptions.
    *   **Object detection**: Identifies objects and draws bounding boxes
        directly on the image.

## Requirements

*   **llama-swap** with OpenAI-compatible chat, embedding and reranking
    endpoints. The defaults expect these model IDs:
    *   Chat: `Nemotron-3.5-Bolt-E4B`, `qwen2.5-7b-instruct`
    *   Embeddings: `bge-m3-gguf`
    *   Reranking: `bge-reranker-v2-m3`
    *   Vision: `qwen3-vl-8b`
*   **Python** 3.10 or newer.
*   **uv** (recommended) or `pip`.
*   **Podman** or **Docker** (optional, for the container image).

## llama-swap configuration

PrivatLM uses three llama-swap endpoints:

*   `POST /v1/chat/completions` for chat, summaries, translation and RAG answers.
*   `POST /v1/embeddings` with `bge-m3-gguf` for the vector store.
*   `POST /v1/rerank` with `bge-reranker-v2-m3` for reranking.

The reranker needs llama.cpp's `--reranking` flag (llama-swap config):

```yaml
models:
  bge-m3-gguf:
    cmd: >
      llama-server --port ${PORT} --embeddings
      -m /path/to/bge-m3-q8_0.gguf
    ttl: 300

  bge-reranker-v2-m3:
    cmd: >
      llama-server --port ${PORT} --reranking -c 2048
      -m /path/to/bge-reranker-v2-m3-Q8_0.gguf
    ttl: 300
```

PrivatLM chunks pages into 1000-character pieces before reranking so every
query/document pair stays below the reranker's 512-token batch limit.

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
defaults target llama-swap on `http://localhost:8080/v1`. Copy `.env.example`
and adjust the values for your setup.

### LLM endpoint

| Variable | Default | Description |
| --- | --- | --- |
| `LLM_API_BASE` | `http://localhost:8080/v1` | OpenAI-compatible llama-swap base URL. |
| `LLM_API_KEY` | `llama-swap` | API key (llama-swap ignores it by default). |
| `CHAT_MODELS` | `Nemotron-3.5-Bolt-E4B,qwen2.5-7b-instruct` | Comma-separated chat model IDs. |
| `OCR_MODEL` | `qwen3-vl-8b` | Vision model used for OCR. |
| `SUMMARY_MODEL` | `Nemotron-3.5-Bolt-E4B` | Model used for summarisation. |
| `TRANSLATE_MODEL` | `Nemotron-3.5-Bolt-E4B` | Model used for translation. |
| `RAG_GENERATION_MODEL` | `Nemotron-3.5-Bolt-E4B` | Model used to answer RAG questions. |
| `WEB_SEARCH_MODEL` | `Nemotron-3.5-Bolt-E4B` | Model used to synthesise web search results. |
| `IMAGE_DESCRIPTION_MODEL` | `qwen3-vl-8b` | Vision model for image descriptions. |
| `OBJECT_DETECTION_MODEL` | `qwen3-vl-8b` | Vision model for object detection. |
| `VECTOR_DB_PATH` | `./data/chroma_db` | Location of the ChromaDB vector store. |

### Embeddings and reranking

| Variable | Default | Description |
| --- | --- | --- |
| `EMBEDDING_API_BASE` | `LLM_API_BASE` | Endpoint serving `/v1/embeddings`. |
| `EMBEDDING_MODEL` | `bge-m3-gguf` | Embedding model ID in llama-swap. |
| `RERANK_API_BASE` | `LLM_API_BASE` | Endpoint serving `/v1/rerank`. |
| `RERANK_MODEL` | `bge-reranker-v2-m3` | Reranker model ID in llama-swap. |
| `RAG_RERANK_ENABLED` | `true` | Disable reranking with `false`. |
| `RERANK_TIMEOUT` | `120` | Reranker timeout in seconds. |
| `RAG_TOP_K` | `6` | Number of pages passed to the answer model. |
| `RAG_CANDIDATES` | `20` | Candidates fetched by each retrieval method. |
| `RAG_FOLLOWUP_ENABLED` | `true` | Follow-up retrieval for control pages of named special modes. |
| `RAG_CHUNK_SIZE` | `1000` | Maximum characters per indexed chunk. |
| `RAG_CHUNK_OVERLAP` | `200` | Character overlap between chunks. |

If the reranker endpoint is unavailable, retrieval falls back to the RRF
ranking instead of failing the query.

### Embedding fallback

If the llama-swap instance has no embedding model, configure a second
OpenAI-compatible endpoint. OpenRouter offers `baai/bge-m3`, the same
1024-dimensional model:

```bash
export EMBEDDING_FALLBACK_API_BASE="https://openrouter.ai/api/v1"
export EMBEDDING_FALLBACK_API_KEY="sk-or-v1-..."
export EMBEDDING_FALLBACK_MODEL="baai/bge-m3"
```

Existing ChromaDB collections are tied to the embedding dimension. If you switch
to a model with a different dimension, remove the old database or clear the
knowledge base before indexing new documents.

## Usage

1.  **Start llama-swap** (or make sure it is already running on port 8080).

2.  **Start the application**

    ```bash
    uv run python -m src.app
    ```

    The interface is available at <http://localhost:7860>.

## Container usage

The repository contains a `Dockerfile` and a `compose.yaml`. The container
image copies the source code, so **a rebuild is required after code changes**:

```bash
podman build --format docker -t localhost/privatlm:latest .
```

The knowledge base is bind-mounted from `./data/chroma_db` and therefore
survives image rebuilds. Create it once:

```bash
mkdir -p data/chroma_db
```

### Run with Podman

```bash
podman run -d --name privatlm \
    -p 7860:7860 \
    --userns=keep-id \
    --user "$(id -u):$(id -g)" \
    -e LLM_API_BASE="http://host.containers.internal:8080/v1" \
    -e LLM_API_KEY="llama-swap" \
    -e EMBEDDING_API_BASE="http://host.containers.internal:8080/v1" \
    -e EMBEDDING_MODEL="bge-m3-gguf" \
    -e RERANK_API_BASE="http://host.containers.internal:8080/v1" \
    -e RERANK_MODEL="bge-reranker-v2-m3" \
    -v "$PWD/data/chroma_db:/app/chroma_db" \
    localhost/privatlm:latest
```

`--format docker` keeps the image health check; without it the container still
runs, only the health check is omitted. `host.containers.internal` resolves to
the Podman host, where llama-swap listens on port 8080.

### Compose

```bash
podman compose up -d --build
# or: docker compose up -d --build
```

The compose file uses `./data/chroma_db` as a bind mount and `userns_mode:
keep-id` so the host user owns the database files. Override `PRIVATLM_UID` and
`PRIVATLM_GID` if your user ID is not 1000. `userns_mode: keep-id` is
Podman-specific; Docker users should remove it and make sure the container user
can write to `data/chroma_db` (for example by adjusting ownership).

If you previously used the named volume `privatlm-data`, copy its contents to
the host before switching:

```bash
podman volume export privatlm-data | tar -x -C data/chroma_db
```

Check the status with `podman logs -f privatlm`.

## Project structure

*   `src/app.py`: Entry point and Gradio user interface.
*   `src/llm_engine.py`: Wrapper for OpenAI-compatible LLM communication.
*   `src/doc_processor.py`: File parsing, PDF rendering (pypdfium2) and OCR.
*   `src/web_search.py`: DuckDuckGo integration and answer synthesis.
*   `src/vector_store.py`: ChromaDB integration, hybrid retrieval and
    embedding fallback logic.
*   `src/retrieval.py`: Dependency-free BM25, chunking and rank-fusion helpers.
*   `src/reranker.py`: llama-swap `/v1/rerank` client with fail-open fallback.
*   `src/config.py`: Central configuration for models, endpoints and paths.
*   `Dockerfile`, `compose.yaml`: Container build and runtime configuration.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
