import unittest

from src.retrieval import (
    BM25Index,
    chunk_text,
    reciprocal_rank_fusion,
    tokenize,
)


class RetrievalHelpersTest(unittest.TestCase):
    def test_tokenize_keeps_german_umlauts(self):
        self.assertEqual(
            tokenize("Lebenserkennung, Camping-Modus & Thermostat Innenraum!"),
            ["lebenserkennung", "camping", "modus", "thermostat", "innenraum"],
        )

    def test_chunk_text_returns_short_text_unchanged(self):
        self.assertEqual(chunk_text("kurz", 3000, 200), ["kurz"])

    def test_chunk_text_splits_with_overlap(self):
        text = "abcdefghijklmnopqrstuvwxy"
        chunks = chunk_text(text, chunk_size=10, overlap=3)
        self.assertEqual([len(chunk) for chunk in chunks], [10, 10, 10, 10])
        self.assertEqual(chunks[0][-3:], chunks[1][:3])
        self.assertEqual(chunks[1][-3:], chunks[2][:3])
        self.assertEqual(chunks[-1], text[-10:])

    def test_chunk_text_rejects_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("text", chunk_size=10, overlap=10)

    def test_bm25_prefers_rare_term(self):
        index = BM25Index(
            ["common-1", "common-2", "rare"],
            [
                "Fahrzeug Sitz Airbag Fahrzeug",
                "Fahrzeug Bremsen Fahrzeug",
                "Warnung Camping-Modus deaktiviert Vitalzeichen",
            ],
        )
        self.assertEqual(
            index.search("Camping-Modus", limit=3)[0],
            "rare",
        )

    def test_bm25_ignores_unknown_terms(self):
        index = BM25Index(["a"], ["Fahrzeug Sitz"])
        self.assertEqual(index.search("Raumschiff", limit=3), [])

    def test_reciprocal_rank_fusion_rewards_agreement(self):
        vector = ["page-62", "page-63", "page-101"]
        keyword = ["page-63", "page-105", "page-62"]
        fused = reciprocal_rank_fusion([vector, keyword])
        self.assertEqual(fused[0], "page-63")
        self.assertEqual(fused[1], "page-62")
        self.assertIn("page-105", fused)


if __name__ == "__main__":
    unittest.main()
