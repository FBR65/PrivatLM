"""Cross-encoder reranking through an OpenAI-compatible /v1/rerank endpoint."""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)


class Reranker:
    """Score query/document pairs with llama-swap + bge-reranker-v2-m3.

    The reranker is fail-open: any network, parsing or server error returns
    ``None`` and the caller keeps the RRF ranking.
    """

    def __init__(
        self,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        timeout: int = 120,
    ) -> None:
        self.base_url = (base_url or "").rstrip("/")
        self.api_key = api_key or ""
        self.model = model or ""
        self.timeout = timeout

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.model)

    def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[int] | None:
        """Return document indices ordered by descending relevance.

        ``None`` means "reranking unavailable"; the caller must fall back to
        its existing ranking.
        """

        if not self.enabled or not documents:
            return None

        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": top_n or len(documents),
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(
            self._endpoint(),
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            logger.warning("Reranking failed, using RRF order: %s", exc)
            return None
        except Exception as exc:  # Defensive: a reranker must never break RAG.
            logger.warning("Reranking failed unexpectedly: %s", exc)
            return None

        results = data.get("results")
        if not isinstance(results, list) or not results:
            logger.warning("Reranker returned no results")
            return None

        ranked = []
        for item in results:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            score = item.get("relevance_score")
            if isinstance(index, int) and 0 <= index < len(documents):
                ranked.append((score if isinstance(score, (int, float)) else float("-inf"), index))

        if not ranked:
            return None

        ranked.sort(key=lambda item: (-item[0], item[1]))
        indices = []
        for _, index in ranked:
            if index not in indices:
                indices.append(index)
        return indices

    def _endpoint(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/rerank"
        return f"{self.base_url}/v1/rerank"
