import unittest

from src.vector_store import RAGEngine


class FakeCollection:
    """Minimal ChromaDB collection double for retrieval tests."""

    def __init__(self, entries, vector_order=None):
        self.entries = {entry["id"]: entry for entry in entries}
        self.vector_order = vector_order or list(self.entries)
        self.added = []
        self.deleted_sources = []

    def count(self):
        return len(self.entries)

    def delete(self, where):
        source = where.get("source")
        self.deleted_sources.append(source)
        self.entries = {
            chunk_id: entry
            for chunk_id, entry in self.entries.items()
            if entry["metadata"].get("source") != source
        }
        self.vector_order = [
            chunk_id for chunk_id in self.vector_order if chunk_id in self.entries
        ]

    def add(self, documents, ids, metadatas):
        for chunk_id, document, metadata in zip(ids, documents, metadatas):
            self.entries[chunk_id] = {
                "id": chunk_id,
                "text": document,
                "metadata": metadata,
            }
            self.added.append(chunk_id)

    def query(self, query_texts, n_results):
        return {"ids": [self.vector_order[:n_results]]}

    def get(self, ids=None, where=None, include=None):
        if ids is not None:
            selected = [
                self.entries[chunk_id]
                for chunk_id in ids
                if chunk_id in self.entries
            ]
        elif where is not None:
            selected = [
                entry for entry in self.entries.values()
                if self._matches(entry, where)
            ]
        else:
            selected = list(self.entries.values())

        return {
            "ids": [entry["id"] for entry in selected],
            "documents": [entry["text"] for entry in selected],
            "metadatas": [entry["metadata"] for entry in selected],
        }

    def _matches(self, entry, where):
        conditions = where.get("$and", [where])
        return all(
            entry["metadata"].get(key) == value
            for condition in conditions
            for key, value in condition.items()
        )


class FakeLLM:
    def __init__(self):
        self.prompts = []

    def chat(self, model, messages, stream=False):
        self.prompts.append(messages[-1]["content"])
        return {"message": {"content": "Antwort aus dem Kontext."}}


class PageReranker:
    """Select the candidate that contains a marker, like a real reranker."""

    def __init__(self, marker):
        self.marker = marker
        self.documents = None

    def rerank(self, query, documents, top_n=None):
        self.documents = documents
        for index, document in enumerate(documents):
            if self.marker in document:
                return [index]
        return None


def page_entry(chunk_id, source, page, text):
    return {
        "id": chunk_id,
        "text": text,
        "metadata": {
            "source": source,
            "page": page,
            "chunk_index": 0,
        },
    }


class RAGEngineTest(unittest.TestCase):
    def setUp(self):
        self.entries = [
            page_entry(
                "doc_1", "handbuch.pdf", 1,
                "Sitze und ISOFIX-Verankerungen.",
            ),
            page_entry(
                "doc_2", "handbuch.pdf", 2,
                "Die Lebenserfassungsfunktion kann deaktiviert werden. "
                "Der Funktionsschalter ist standardmäßig aktiviert.",
            ),
            page_entry(
                "doc_3", "handbuch.pdf", 3,
                "Warnung: Die Lebenserfassungswarnung ist unterstützend. "
                "WARNUNG: Wenn der Camping-Modus, der Ruhe-Modus oder der "
                "Modus Thermostat Innenraum aktiviert ist, ist die "
                "Vitalzeichen-Erkennung deaktiviert. "
                "Sekundärkollision Vermeidung.",
            ),
            page_entry(
                "doc_4", "handbuch.pdf", 4,
                "Sekundärkollision Vermeidung (SCR).",
            ),
        ]
        # The special-modes page is the least similar vector hit on purpose.
        self.collection = FakeCollection(
            self.entries,
            vector_order=["doc_1", "doc_2", "doc_4", "doc_3"],
        )
        self.llm = FakeLLM()
        self.engine = RAGEngine(
            collection=self.collection, llm=self.llm, reranker=False
        )

    def test_special_modes_page_is_retrieved_despite_low_vector_rank(self):
        answer, sources = self.engine.query(
            "Wie kann man die Lebenserkennung ausschalten?"
        )

        self.assertEqual(answer, "Antwort aus dem Kontext.")
        prompt = self.llm.prompts[-1]
        self.assertIn("Camping-Modus", prompt)
        self.assertIn("Vitalzeichen-Erkennung", prompt)
        self.assertIn("Quelle: handbuch.pdf, Seite 3", prompt)
        self.assertIn(3, [source["page"] for source in sources])

    def test_prompt_asks_for_conditions_and_exceptions(self):
        self.engine.query("Wie kann man die Lebenserkennung ausschalten?")
        prompt = self.llm.prompts[-1]
        self.assertIn("Ausnahmen", prompt)
        self.assertIn("nutzerorientierte Antwort", prompt)
        self.assertIn("Handlungsanweisung", prompt)
        self.assertIn("praktische Bedeutung", prompt)
        self.assertIn("Menüpfad", prompt)
        self.assertIn("automatische Beendigung", prompt)
        self.assertIn("Zeitlimit", prompt)
        self.assertIn("abweichende Bezeichnungen", prompt)
        self.assertIn("wird automatisch deaktiviert", prompt)
        self.assertIn("eckigen Klammern", prompt)
        self.assertIn("im Antworttext", prompt)

    def test_reranker_selects_the_page_with_the_warning(self):
        reranker = PageReranker("Camping-Modus")
        engine = RAGEngine(
            collection=self.collection,
            llm=self.llm,
            reranker=reranker,
        )

        _, sources = engine.query("Lebenserfassung")

        self.assertEqual([source["page"] for source in sources], [3])
        self.assertTrue(
            any("Camping-Modus" in document for document in reranker.documents)
        )

    def test_mode_followup_adds_the_control_page(self):
        self.collection.entries["doc_42"] = page_entry(
            "doc_42", "handbuch.pdf", 42,
            "Modus verlassen: Tippen Sie auf die Taste, um die Einstellungen "
            "der thermostatischen Kabine zu öffnen. Der Modus der "
            "thermostatischen Kabine kann auch per Sprachbefehl geschaltet "
            "werden.",
        )
        calls = []

        def fake_retrieve(query, candidate_count):
            calls.append(query)
            if "Thermostat" in query:
                return ["doc_42"]
            return []

        self.engine._retrieve_ranked_ids = fake_retrieve
        entries = self.engine._expand_entries(["doc_3"], limit=1)

        result = self.engine._add_mode_followups(entries, limit=2)

        self.assertIn(42, [entry["page"] for entry in result])
        self.assertTrue(any("Thermostat" in query for query in calls))

    def test_selected_chunk_expands_to_complete_page(self):
        self.collection.entries["doc_3b"] = {
            "id": "doc_3b",
            "text": "Zweiter Teil der Seite mit dem Hinweis.",
            "metadata": {
                "source": "handbuch.pdf",
                "page": 3,
                "chunk_index": 1,
            },
        }
        self.collection.vector_order = ["doc_3", "doc_1"]
        self.engine._bm25 = None

        _, sources = self.engine.query("Lebenserfassung", n_results=2)

        prompt = self.llm.prompts[-1]
        self.assertIn("Zweiter Teil der Seite mit dem Hinweis.", prompt)
        self.assertEqual(
            [source["page"] for source in sources if source["page"] == 3],
            [3],
        )

    def test_add_document_preserves_page_metadata(self):
        chunks = self.engine.add_document(
            [
                {"text": "Seite eins", "page": 1},
                {"text": "Seite zwei", "page": 2},
            ],
            doc_id="neu.pdf",
        )

        self.assertEqual(chunks, 2)
        self.assertEqual(self.collection.added, ["neu.pdf_0", "neu.pdf_1"])
        self.assertEqual(
            self.collection.entries["neu.pdf_1"]["metadata"]["page"],
            2,
        )

    def test_add_document_accepts_plain_text_for_compatibility(self):
        chunks = self.engine.add_document("Ein kurzer Text.", doc_id="text.txt")
        self.assertEqual(chunks, 1)
        self.assertNotIn(
            "page",
            self.collection.entries["text.txt_0"]["metadata"],
        )

    def test_readding_a_document_replaces_old_chunks(self):
        self.engine.add_document("Alter Inhalt.", doc_id="doc.pdf")
        self.engine.add_document("Neuer Inhalt.", doc_id="doc.pdf")

        self.assertEqual(
            self.collection.entries["doc.pdf_0"]["text"],
            "Neuer Inhalt.",
        )
        self.assertIn("doc.pdf", self.collection.deleted_sources)
        self.assertEqual(
            sum(
                1 for entry in self.collection.entries.values()
                if entry["metadata"].get("source") == "doc.pdf"
            ),
            1,
        )

    def test_empty_collection_returns_message(self):
        engine = RAGEngine(
            collection=FakeCollection([]), llm=self.llm, reranker=False
        )
        answer, sources = engine.query("Frage")
        self.assertIn("leer", answer)
        self.assertEqual(sources, [])


if __name__ == "__main__":
    unittest.main()
