import chromadb
from chromadb.utils import embedding_functions
from src.llm_engine import LLMClient
from src.config import (
    VECTOR_DB_PATH,
    MODELS,
    RAG_TOP_K,
    RAG_CANDIDATES,
    RAG_CHUNK_SIZE,
    RAG_CHUNK_OVERLAP,
    RAG_RERANK_ENABLED,
    RAG_FOLLOWUP_ENABLED,
    RERANK_API_BASE,
    RERANK_API_KEY,
    RERANK_TIMEOUT,
    EMBEDDING_API_BASE,
    EMBEDDING_API_KEY,
    EMBEDDING_FALLBACK_API_BASE,
    EMBEDDING_FALLBACK_API_KEY,
    EMBEDDING_FALLBACK_MODEL,
)
from src.reranker import Reranker
from src.retrieval import BM25Index, chunk_text, reciprocal_rank_fusion
import re
import uuid
import logging

logger = logging.getLogger(__name__)

_AUTO_RERANKER = object()


class OpenAICompatibleEmbeddingFunction(embedding_functions.EmbeddingFunction):
    """Embedding function with an optional OpenAI-compatible fallback.

    The primary embedding endpoint defaults to the configured LLM endpoint
    (llama-swap). When it does not serve the configured embedding model, a
    second endpoint such as OpenRouter is used instead.
    """

    def __init__(self):
        self.primary = LLMClient(
            base_url=EMBEDDING_API_BASE,
            api_key=EMBEDDING_API_KEY,
        )
        self.fallback = None
        if EMBEDDING_FALLBACK_API_BASE:
            self.fallback = LLMClient(
                base_url=EMBEDDING_FALLBACK_API_BASE,
                api_key=EMBEDDING_FALLBACK_API_KEY or "unused",
            )

    def _embed_many(self, texts: list) -> list:
        if not texts:
            return []

        embeddings = []
        batch_size = 32
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            batch_embeddings = self.primary.embeddings_batch(
                model=MODELS['rag_embedding'], prompts=batch
            )
            if batch_embeddings and len(batch_embeddings) == len(batch):
                embeddings.extend(batch_embeddings)
                continue

            if self.fallback is not None:
                logger.warning(
                    "Primary embedding model %s is unavailable, using fallback "
                    "model %s via %s",
                    MODELS['rag_embedding'],
                    EMBEDDING_FALLBACK_MODEL,
                    EMBEDDING_FALLBACK_API_BASE,
                )
                batch_embeddings = self.fallback.embeddings_batch(
                    model=EMBEDDING_FALLBACK_MODEL, prompts=batch
                )
                if batch_embeddings and len(batch_embeddings) == len(batch):
                    embeddings.extend(batch_embeddings)
                    continue

            # Older servers may not support batched input; fall back to one
            # request per text so ingestion still works.
            for text in batch:
                embedding = self.primary.embeddings(
                    model=MODELS['rag_embedding'], prompt=text
                )
                if not embedding and self.fallback is not None:
                    embedding = self.fallback.embeddings(
                        model=EMBEDDING_FALLBACK_MODEL, prompt=text
                    )
                if not embedding:
                    raise RuntimeError(
                        "No embedding backend available. Load the configured "
                        f"embedding model ({MODELS['rag_embedding']}) in "
                        "llama-swap or configure EMBEDDING_FALLBACK_API_BASE / "
                        "EMBEDDING_FALLBACK_API_KEY."
                    )
                embeddings.append(embedding)
        return embeddings

    def __call__(self, input):
        return self._embed_many(list(input))


class RAGEngine:
    def __init__(self, collection=None, llm=None, reranker=_AUTO_RERANKER):
        """Create a RAG engine.

        ``collection``, ``llm`` and ``reranker`` are injectable for tests. In
        normal use the persistent ChromaDB collection, the configured
        llama-swap client and the reranker are created from configuration.
        """

        if collection is None:
            self.client = chromadb.PersistentClient(path=VECTOR_DB_PATH)
            self.embedding_fn = OpenAICompatibleEmbeddingFunction()
            self.collection = self.client.get_or_create_collection(
                name="documents",
                embedding_function=self.embedding_fn
            )
        else:
            self.client = None
            self.embedding_fn = None
            self.collection = collection

        self.llm = llm or LLMClient()
        if reranker is _AUTO_RERANKER:
            self.reranker = (
                Reranker(
                    base_url=RERANK_API_BASE,
                    api_key=RERANK_API_KEY,
                    model=MODELS.get("rerank", ""),
                    timeout=RERANK_TIMEOUT,
                )
                if RAG_RERANK_ENABLED
                else None
            )
        else:
            self.reranker = reranker or None
        self._bm25 = None

    def add_document(self, text, doc_id=None):
        """Add a document to the knowledge base.

        ``text`` may be a plain string (backwards compatible) or a list of
        page dictionaries such as those returned by
        :meth:`DocProcessor.read_pages`. Each page is chunked separately so
        page numbers survive retrieval.
        """

        if not doc_id:
            doc_id = str(uuid.uuid4())

        pages = self._normalise_pages(text)
        chunks = []
        metadatas = []
        ids = []

        for page in pages:
            page_text = page.get("text") or ""
            page_number = page.get("page")
            for chunk in chunk_text(
                page_text,
                chunk_size=RAG_CHUNK_SIZE,
                overlap=RAG_CHUNK_OVERLAP,
            ):
                index = len(chunks)
                chunks.append(chunk)
                metadata = {"source": doc_id, "chunk_index": index}
                if page_number is not None:
                    metadata["page"] = int(page_number)
                metadatas.append(metadata)
                ids.append(f"{doc_id}_{index}")

        if not chunks:
            return 0

        # Compute embeddings before deleting existing chunks so a missing
        # embedding backend cannot destroy an already indexed document.
        embeddings = None
        if self.embedding_fn is not None:
            embeddings = self.embedding_fn(chunks)

        # Re-uploading a file replaces its previous chunks. This also migrates
        # documents indexed by older versions to page-aware metadata.
        try:
            self.collection.delete(where={"source": doc_id})
        except Exception as exc:
            logger.warning("Could not replace existing chunks for %s: %s", doc_id, exc)

        add_kwargs = {
            "documents": chunks,
            "ids": ids,
            "metadatas": metadatas,
        }
        if embeddings is not None:
            add_kwargs["embeddings"] = embeddings
        self.collection.add(**add_kwargs)
        self._bm25 = None
        return len(chunks)

    def query(self, question, n_results=None):
        """Answer *question* from the knowledge base.

        Retrieval combines dense vector search with BM25 keyword search,
        fuses both rankings with reciprocal rank fusion, sends the candidates
        through the cross-encoder reranker, and expands the selected chunks to
        their complete pages. This keeps short but important notes (for
        example warnings at the bottom of a page) in the context.
        """

        if n_results is None:
            n_results = RAG_TOP_K

        document_count = self.collection.count()
        if document_count == 0:
            return "Die Wissensdatenbank ist leer.", []

        candidate_count = min(
            max(n_results * 4, RAG_CANDIDATES),
            document_count,
        )

        candidate_ids = self._retrieve_ranked_ids(question, candidate_count)

        ranked_ids = candidate_ids
        if self.reranker is not None:
            candidates = self._candidate_chunks(candidate_ids)
            if candidates:
                order = self.reranker.rerank(
                    question,
                    [candidate["text"] for candidate in candidates],
                    top_n=len(candidates),
                )
                if order:
                    ranked_ids = [candidates[index]["id"] for index in order]
                else:
                    ranked_ids = [candidate["id"] for candidate in candidates]

        entries = self._expand_entries(ranked_ids, limit=n_results)
        entries = self._add_mode_followups(entries, limit=2)
        context = self._format_context(entries)
        sources = [
            {
                "source": entry["source"],
                "page": entry["page"],
                "chunk_index": entry["chunks"][0]["chunk_index"],
            }
            for entry in entries
        ]

        prompt = (
            "Beantworte die Frage ausschließlich anhand des folgenden Kontexts "
            "und auf Deutsch.\n"
            "Schreibe eine nutzerorientierte Antwort, keinen Handbuchauszug. "
            "Der Nutzer will wissen, was er tun muss und was das für ihn "
            "bedeutet.\n"
            "Beginne mit einer direkten Handlungsanweisung: Menüpfad und genaue "
            "Aktion, zum Beispiel „Tippen Sie auf Punkt 3 (Lebenserkennung)“.\n"
            "Erkläre danach in kurzen Absätzen die praktische Bedeutung der "
            "Bedingungen und Ausnahmen: Was gilt nach dem Ausschalten? Wann ist die Funktion "
            "ohnehin automatisch aus (automatische Beendigung, z. B. ein Zeitlimit)? Wie erreicht oder beendet man einen "
            "genannten Spezialmodus? Nenne keine Fakten ohne praktische "
            "Bedeutung für die Frage und wiederhole nichts.\n"
            "Formuliere automatische Deaktivierungen ausdrücklich als "
            "„wird automatisch deaktiviert“, zum Beispiel: „Wenn der "
            "Camping-Modus eingeschaltet ist, wird die Vitalzeichen-Erkennung "
            "automatisch deaktiviert.“ "
            "Wenn ein Spezialmodus genannt wird, der die Funktion deaktiviert, "
            "erkläre auch, wie man diesen Modus erreicht oder deaktiviert, "
            "sofern der Kontext das beschreibt. Achte dabei auf abweichende "
            "Bezeichnungen, zum Beispiel „Modus Thermostat Innenraum“ und "
            "„Einstellungen der thermostatischen Kabine“. "
            "Lasse Haftungsausschlüsse, Warnungen und allgemeine "
            "Sicherheitshinweise weg, außer die Frage fragt ausdrücklich "
            "danach.\n"
            "Fasse sinngleiche Angaben aus mehreren Quellen zu einem Punkt "
            "zusammen.\n"
            "Belege konkrete Aussagen mit der Nummer der Quelle in eckigen "
            "Klammern, zum Beispiel [1] oder [1][4]. Nicht jeder Satz braucht "
            "eine Quellenangabe; die Belege müssen aber im Antworttext stehen, "
            "nicht nur am Ende.\n"
            "Wenn der Kontext die Antwort nicht enthält, sage das ausdrücklich.\n\n"
            f"Kontext:\n{context}\n\n"
            f"Frage: {question}\n\n"
            "Antwort:"
        )
        answer = self.llm.chat(
            MODELS['rag_generation'],
            messages=[{'role': 'user', 'content': prompt}],
        )

        response_content = answer.get(
            'message', {}
        ).get('content', "No answer generated.")

        return response_content, sources

    def _retrieve_ranked_ids(self, query, candidate_count):
        results = self.collection.query(
            query_texts=[query],
            n_results=candidate_count,
        )
        vector_ids = results.get("ids", [[]])[0] if results.get("ids") else []

        lexical_ids = []
        bm25 = self._get_bm25()
        if bm25 is not None:
            lexical_ids = bm25.search(query, limit=candidate_count)

        fused_ids = reciprocal_rank_fusion([vector_ids, lexical_ids])
        return fused_ids[:candidate_count] or vector_ids[:candidate_count]

    def _entry_text(self, entry):
        return "\n".join(chunk["text"] for chunk in entry["chunks"])

    def _extract_mode_names(self, entries):
        text = "\n".join(self._entry_text(entry) for entry in entries)
        modes = []
        patterns = [
            r"\b([A-ZÄÖÜ][\wäöüß]*(?:-[A-ZÄÖÜ][\wäöüß]*)*-[Mm]odus)\b",
            r"\bModus\s+([A-ZÄÖÜ][\wäöüß]+(?:\s+[A-ZÄÖÜ][\wäöüß]+){0,2})",
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, text):
                name = match.group(0).strip(" .,;:")
                name = re.sub(r"\s+", " ", name)
                if name.lower() in {
                    "modus auto", "modus eco", "modus sport",
                    "modus normal", "modus individual",
                }:
                    continue
                if name not in modes:
                    modes.append(name)
        # Temperature/thermostat modes are the most likely follow-up target.
        modes.sort(
            key=lambda name: 0
            if "thermostat" in name.lower() or "temperatur" in name.lower()
            else 1
        )
        return modes[:4]

    def _add_mode_followups(self, entries, limit=2):
        """Load the control page for special modes named in the context."""

        if not RAG_FOLLOWUP_ENABLED or not entries or limit <= 0:
            return entries

        seen = {(entry["source"], entry["page"]) for entry in entries}
        added = 0
        for mode in self._extract_mode_names(entries):
            query = f"{mode} Einstellungen aktivieren deaktivieren"
            ids = self._retrieve_ranked_ids(query, RAG_CANDIDATES)
            for entry in self._expand_entries(ids, limit=5):
                key = (entry["source"], entry["page"])
                if key in seen:
                    continue
                text = self._entry_text(entry).lower()
                mode_text = mode.lower()
                is_thermostat_page = (
                    "thermostat" in mode_text
                    and "thermostatisch" in text
                )
                if mode_text not in text and not is_thermostat_page:
                    continue
                if is_thermostat_page:
                    entry["note"] = ("Einstellungen der thermostatischen Kabine "
                                    "(Zahnrad-Symbol im Modus-verlassen-/Szenenmodus)")
                entries.append(entry)
                seen.add(key)
                added += 1
                break
            if added >= limit:
                break
        return entries

    def _normalise_pages(self, text):
        if text is None:
            return []
        if isinstance(text, str):
            return [{"text": text, "page": None}]

        pages = []
        for item in text:
            if isinstance(item, str):
                pages.append({"text": item, "page": None})
            elif isinstance(item, dict):
                pages.append({
                    "text": item.get("text") or "",
                    "page": item.get("page"),
                })
        return pages

    def _get_bm25(self):
        if self._bm25 is not None:
            return self._bm25

        try:
            data = self.collection.get(include=["documents"])
        except Exception as exc:
            logger.warning("Could not build lexical index: %s", exc)
            self._bm25 = BM25Index([], [])
            return self._bm25

        ids = data.get("ids") or []
        documents = data.get("documents") or []
        if len(ids) != len(documents):
            logger.warning(
                "Lexical index skipped: %s ids but %s documents",
                len(ids),
                len(documents),
            )
            ids, documents = [], []

        self._bm25 = BM25Index(ids, documents)
        return self._bm25

    def _candidate_chunks(self, chunk_ids):
        """Return chunk texts and metadata in the given rank order."""

        if not chunk_ids:
            return []

        data = self.collection.get(
            ids=list(chunk_ids),
            include=["documents", "metadatas"],
        )
        by_id = {}
        for chunk_id, document, metadata in zip(
            data.get("ids") or [],
            data.get("documents") or [],
            data.get("metadatas") or [],
        ):
            by_id[chunk_id] = {
                "id": chunk_id,
                "text": document or "",
                "source": metadata.get("source"),
                "page": metadata.get("page"),
                "chunk_index": int(metadata.get("chunk_index", 0)),
            }
        return [by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in by_id]

    def _expand_entries(self, chunk_ids, limit=None):
        """Expand selected chunks to complete pages, preserving rank order."""

        if not chunk_ids:
            return []

        data = self.collection.get(
            ids=list(chunk_ids),
            include=["metadatas"],
        )
        metadata_by_id = dict(zip(data.get("ids") or [], data.get("metadatas") or []))

        entries = []
        seen = set()
        for chunk_id in chunk_ids:
            metadata = metadata_by_id.get(chunk_id) or {}
            source = metadata.get("source")
            page = metadata.get("page")
            key = (source, page)

            if key in seen:
                continue
            seen.add(key)

            if source is not None and page is not None:
                page_chunks = self._page_chunks(source, page)
                if page_chunks:
                    entries.append({
                        "source": source,
                        "page": page,
                        "chunks": page_chunks,
                    })
                    if limit is not None and len(entries) >= limit:
                        break
                    continue

            fallback = self._chunk_entry(chunk_id)
            if fallback:
                entries.append(fallback)
                if limit is not None and len(entries) >= limit:
                    break

        return entries

    def _page_chunks(self, source, page):
        try:
            data = self.collection.get(
                where={"$and": [{"source": source}, {"page": page}]},
                include=["documents", "metadatas"],
            )
        except Exception as exc:
            logger.warning("Could not expand page %s of %s: %s", page, source, exc)
            return []

        chunks = []
        for chunk_id, document, metadata in zip(
            data.get("ids") or [],
            data.get("documents") or [],
            data.get("metadatas") or [],
        ):
            chunks.append({
                "id": chunk_id,
                "text": document,
                "chunk_index": int(metadata.get("chunk_index", 0)),
            })
        chunks.sort(key=lambda item: item["chunk_index"])
        return chunks

    def _chunk_entry(self, chunk_id):
        data = self.collection.get(
            ids=[chunk_id],
            include=["documents", "metadatas"],
        )
        ids = data.get("ids") or []
        documents = data.get("documents") or []
        metadatas = data.get("metadatas") or []
        if not ids:
            return None
        metadata = metadatas[0] if metadatas else {}
        return {
            "source": metadata.get("source"),
            "page": metadata.get("page"),
            "chunks": [{
                "id": ids[0],
                "text": documents[0] if documents else "",
                "chunk_index": int(metadata.get("chunk_index", 0)),
            }],
        }

    def _format_context(self, entries):
        parts = []
        for number, entry in enumerate(entries, start=1):
            source = entry["source"] or "unbekannte Quelle"
            page = entry["page"]
            header = f"[{number}] Quelle: {source}"
            if page is not None:
                header += f", Seite {page}"
            if entry.get("note"):
                header += f" – {entry['note']}"
            text = "\n".join(chunk["text"] for chunk in entry["chunks"])
            parts.append(f"{header}\n{text}")
        return "\n\n".join(parts)

    def _chunk_text(self, text, chunk_size=RAG_CHUNK_SIZE,
                    overlap=RAG_CHUNK_OVERLAP):
        return chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    def clear_database(self):
        try:
            if self.client is None:
                raise RuntimeError("Injected collections cannot be cleared")
            self.client.delete_collection("documents")
            self.collection = self.client.get_or_create_collection(
                name="documents",
                embedding_function=self.embedding_fn,
            )
            self._bm25 = None
            return True
        except Exception as e:
            logger.error(f"Error clearing DB: {e}")
            return False
