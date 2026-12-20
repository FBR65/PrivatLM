import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from src.reranker import Reranker


class RerankerTest(unittest.TestCase):
    def setUp(self):
        self.reranker = Reranker(
            base_url="http://localhost:8080/v1",
            api_key="secret",
            model="bge-reranker-v2-m3",
            timeout=5,
        )

    def test_orders_documents_by_relevance_score(self):
        payload = {
            "results": [
                {"index": 0, "relevance_score": 1.0},
                {"index": 1, "relevance_score": 5.0},
                {"index": 2, "relevance_score": -1.0},
            ]
        }
        response = io.BytesIO(json.dumps(payload).encode("utf-8"))

        with patch("src.reranker.urllib.request.urlopen", return_value=response) as urlopen:
            order = self.reranker.rerank("Frage", ["a", "b", "c"])

        self.assertEqual(order, [1, 0, 2])
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:8080/v1/rerank")
        self.assertEqual(request.get_header("Authorization"), "Bearer secret")

    def test_returns_none_when_disabled(self):
        reranker = Reranker(base_url="", model="")
        self.assertIsNone(reranker.rerank("Frage", ["a"]))

    def test_returns_none_on_network_error(self):
        with patch(
            "src.reranker.urllib.request.urlopen",
            side_effect=urllib.error.URLError("offline"),
        ):
            self.assertIsNone(self.reranker.rerank("Frage", ["a"]))

    def test_returns_none_on_empty_results(self):
        response = io.BytesIO(b'{"results": []}')
        with patch("src.reranker.urllib.request.urlopen", return_value=response):
            self.assertIsNone(self.reranker.rerank("Frage", ["a"]))

    def test_endpoint_without_v1_suffix(self):
        reranker = Reranker(
            base_url="http://localhost:8080",
            model="bge-reranker-v2-m3",
        )
        self.assertEqual(
            reranker._endpoint(),
            "http://localhost:8080/v1/rerank",
        )


if __name__ == "__main__":
    unittest.main()
