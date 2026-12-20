"""Dependency-free retrieval helpers.

The functions in this module are intentionally independent of ChromaDB so
they can be unit-tested without an embedding backend:

* :func:`tokenize` normalises German text for the lexical index.
* :class:`BM25Index` provides keyword search for rare terms that embeddings
  tend to miss (for example "Camping-Modus").
* :func:`reciprocal_rank_fusion` merges vector and keyword rankings.
* :func:`chunk_text` splits long pages into overlapping chunks.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Sequence

_TOKEN_RE = re.compile(r"[a-zäöüß0-9]+")


def tokenize(text: str) -> list[str]:
    """Return lowercase word tokens, keeping German umlauts and digits."""

    return _TOKEN_RE.findall((text or "").lower())


def chunk_text(
    text: str,
    chunk_size: int = 3000,
    overlap: int = 200,
) -> list[str]:
    """Split *text* into overlapping chunks of at most *chunk_size* chars.

    Short texts are returned as a single chunk.  The overlap must be smaller
    than the chunk size so the loop always advances.
    """

    text = (text or "").strip()
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(text), step):
        end = start + chunk_size
        if end >= len(text):
            # Align the final chunk to the end so no tiny remainder chunk is
            # created.
            chunks.append(text[-chunk_size:].strip())
            break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


class BM25Index:
    """Small in-memory BM25 index over chunk documents."""

    def __init__(
        self,
        ids: Sequence[str],
        documents: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if len(ids) != len(documents):
            raise ValueError("ids and documents must have the same length")

        self.ids = list(ids)
        self.tokens = [tokenize(doc) for doc in documents]
        self.k1 = k1
        self.b = b
        self.document_count = len(self.tokens)
        self.average_length = (
            sum(len(tokens) for tokens in self.tokens) / self.document_count
            if self.document_count
            else 0.0
        )
        self.term_frequencies = [Counter(tokens) for tokens in self.tokens]
        self.document_frequencies: Counter[str] = Counter()
        for tokens in self.tokens:
            self.document_frequencies.update(set(tokens))

    def search(self, query: str, limit: int = 20) -> list[str]:
        """Return chunk IDs ordered by descending BM25 score."""

        query_terms = tokenize(query)
        if not query_terms or not self.ids or limit <= 0:
            return []

        scored: list[tuple[float, str]] = []
        for chunk_id, frequencies in zip(self.ids, self.term_frequencies):
            length = sum(frequencies.values())
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                document_frequency = self.document_frequencies.get(term, 0)
                idf = math.log(
                    1.0
                    + (self.document_count - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * length / self.average_length
                )
                score += idf * frequency * (self.k1 + 1.0) / denominator
            if score > 0.0:
                scored.append((score, chunk_id))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [chunk_id for _, chunk_id in scored[:limit]]


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence[str]],
    k: int = 60,
) -> list[str]:
    """Merge ranked ID lists using reciprocal rank fusion (RRF).

    RRF rewards documents that appear in several rankings and is robust to
    different score scales (cosine distance vs. BM25).
    """

    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return [
        chunk_id
        for chunk_id, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ]
