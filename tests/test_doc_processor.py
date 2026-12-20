import os
import tempfile
import unittest

from src.doc_processor import DocProcessor


class DocProcessorPagesTest(unittest.TestCase):
    def test_plain_text_is_returned_as_single_page(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as handle:
            handle.write("Hallo Welt")
            path = handle.name

        try:
            pages = DocProcessor().read_pages(path)
        finally:
            os.remove(path)

        self.assertEqual(pages, [{"text": "Hallo Welt", "page": None}])

    def test_read_pdf_pages_returns_error_as_single_page(self):
        pages = DocProcessor().read_pdf_pages("/nonexistent/file.pdf")
        self.assertEqual(len(pages), 1)
        self.assertIsNone(pages[0]["page"])
        self.assertIn("Error reading PDF", pages[0]["text"])


if __name__ == "__main__":
    unittest.main()
