import logging
import os
import pypdfium2 as pdfium
from pypdf import PdfReader
from docx import Document
from bs4 import BeautifulSoup
from src.llm_engine import LLMClient
from src.config import MODELS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocProcessor:
    def __init__(self):
        self.llm = LLMClient()

    def read_file(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.pdf':
            return self.read_pdf(file_path)
        elif ext == '.docx':
            return self.read_docx(file_path)
        elif ext in ['.html', '.htm']:
            return self.read_html(file_path)
        elif ext == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        else:
            return f"Unsupported file format: {ext}"

    def read_pages(self, file_path):
        """Read *file_path* as a list of page dictionaries for RAG.

        PDFs keep their physical page numbers; other formats are treated as a
        single page. The shape is ``[{"text": str, "page": int | None}, ...]``
        so retrieval can expand a matching chunk back to its full page.
        """

        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.pdf':
            return self.read_pdf_pages(file_path)
        return [{"text": self.read_file(file_path), "page": None}]

    def read_pdf(self, path):
        pages = self.read_pdf_pages(path)
        if len(pages) == 1 and pages[0]["text"].startswith("Error reading PDF"):
            return pages[0]["text"]
        return "\n".join(page["text"] for page in pages)

    def read_pdf_pages(self, path):
        try:
            reader = PdfReader(path)
            pages = []
            for index, page in enumerate(reader.pages, start=1):
                text_content = page.extract_text()
                if text_content:
                    pages.append({"text": text_content, "page": index})
            return pages
        except Exception as e:
            logger.error(f"Error reading PDF {path}: {e}")
            return [{"text": f"Error reading PDF: {e}", "page": None}]

    def read_docx(self, path):
        try:
            doc = Document(path)
            return "\n".join([para.text for para in doc.paragraphs])
        except Exception as e:
            logger.error(f"Error reading DOCX {path}: {e}")
            return f"Error reading DOCX: {e}"

    def read_html(self, path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                soup = BeautifulSoup(f, 'html.parser')
                return soup.get_text()
        except Exception as e:
            logger.error(f"Error reading HTML {path}: {e}")
            return f"Error reading HTML: {e}"

    def _render_pdf_pages(self, file_path):
        """Render every PDF page to a PNG file and return the file paths."""
        images = []
        pdf = pdfium.PdfDocument(file_path)
        try:
            for i in range(len(pdf)):
                page = pdf[i]
                bitmap = page.render(scale=4)  # ~288 dpi (72 * 4)
                image = bitmap.to_pil()
                img_path = f"{file_path}_page_{i}.png"
                image.save(img_path)
                image.close()
                bitmap.close()
                page.close()
                images.append(img_path)
        except Exception:
            for temp_image in images:
                try:
                    os.remove(temp_image)
                except OSError:
                    pass
            raise
        finally:
            pdf.close()
        return images

    def perform_ocr(self, file_path, progress=None):
        """
        Uses deepseek-ocr to extract text from image or PDF (by rendering to image).
        Yields accumulated text updates.
        """
        if not os.path.exists(file_path):
            yield "Datei nicht gefunden."
            return

        ext = os.path.splitext(file_path)[1].lower()
        images_to_process = []

        # 1. Handle PDF -> Images
        if ext == '.pdf':
            if progress: progress(0.05, desc="PDF wird gerendert...")
            # yield "Rendere PDF-Seiten..." 
            # (Optional: yield status if consumer handles it, but simpler to just build text)
            try:
                images_to_process = self._render_pdf_pages(file_path)
            except Exception as e:
                yield f"Fehler beim Rendern des PDFs: {e}"
                return
        # 2. Handle Image
        elif ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            images_to_process.append(file_path)
        else:
            yield "OCR erfordert Bild oder PDF."
            return

        # 3. Process Images
        logger.info(f"Performing OCR on {len(images_to_process)} images")
        full_text = ""
        total = len(images_to_process)
        
        for i, img_path in enumerate(images_to_process):
            if progress: progress(0.1 + (0.9 * (i/total)), desc=f"OCR Seite {i+1}/{total}...")
            
            # User suggested specific prompts for deepseek-ocr
            # "Convert the document to markdown." seems best for structure.
            # We use English prompt as the model likely expects it, but it should extract German text.
            prompt = "Convert the document to markdown."
            
            # Use generate but we want it blocking here usually, or stream? 
            # Blocking per page is fine, as long as we yield between pages.
            response = self.llm.generate(MODELS['ocr'], prompt, images=[img_path])
            
            content = ""
            if isinstance(response, dict) and 'response' in response:
                 content = response['response']
            else:
                 content = str(response)
            
            page_text = f"\n--- Seite {i+1} ---\n{content}\n"
            full_text += page_text
            
            # Yield the current full text so the UI updates
            yield full_text
            
            # Cleanup temp files if they were created from PDF
            if ext == '.pdf':
                try:
                    os.remove(img_path)
                except:
                    pass

        return # End of generator

    def summarize_document(self, text):
        prompt = f"Fasse den folgenden Dokumenteninhalt auf Deutsch zusammen:\n\n{text[:10000]}" # Truncate for safety if needed
        response = self.llm.generate(MODELS['summary'], prompt)
        if isinstance(response, dict) and 'response' in response:
             return response['response']
        return str(response)

    def translate_document(self, text, target_language="Deutsch"):
        prompt = (
            "Übersetze den folgenden Text vollständig und sinngemäß in die "
            f"Zielsprache {target_language}. Behalte Absätze und Formatierung "
            "bei. Gib nur die Übersetzung aus, ohne Kommentare.\n\n"
            f"{text[:5000]}"
        )
        response = self.llm.generate(MODELS['translate'], prompt)
        if isinstance(response, dict) and 'response' in response:
             return response['response']
        return str(response)
