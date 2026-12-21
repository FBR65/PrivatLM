import os

# Keep the local-first promise: disable usage telemetry before importing
# Gradio and ChromaDB. Explicit environment settings take precedence.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import gradio as gr
from src.llm_engine import LLMClient
from src.doc_processor import DocProcessor
from src.vector_store import RAGEngine
from src.web_search import WebSearcher
from src.config import MODELS

# Initialize Engines
llm = LLMClient()
doc_proc = DocProcessor()
rag_engine = RAGEngine()
web_searcher = WebSearcher()

# Models
# Prefer the configured chat models when they are available; otherwise fall
# back to everything the endpoint reports (for example a llama-swap instance
# with arbitrary model names).
try:
    available_models = llm.list_models()
except Exception:
    available_models = []

if available_models:
    configured_chat_models = [
        model for model in MODELS['chat'] if model in available_models
    ]
    CHAT_MODELS = configured_chat_models or available_models
else:
    CHAT_MODELS = MODELS['chat']
OCR_MODEL = MODELS['ocr']
OCR_ACTION = f"OCR ({OCR_MODEL})"

def chat_response(message, history, model_name):
    """
    Chat wrapper for Gradio ChatInterface
    """
    print(f"DEBUG: chat_response aufgerufen mit message='{message}', history={history}, model_name={model_name}")
    messages = []
    
    if not history:
        print("DEBUG: History ist leer, füge nur aktuelle Nachricht hinzu")
        messages.append({"role": "user", "content": message})
    else:
        for i, h in enumerate(history):
            print(f"DEBUG: History-Eintrag {i}: h={h}, Typ={type(h)}")
            
            if h is None:
                print(f"DEBUG: History-Eintrag {i} ist None, überspringe")
                continue
                
            if not isinstance(h, (list, tuple)):
                print(f"DEBUG: History-Eintrag {i} ist keine Liste/Tupel, überspringe")
                continue
                
            if len(h) < 2:
                print(f"DEBUG: History-Eintrag {i} hat weniger als 2 Elemente: {len(h)}, überspringe")
                continue
                
            try:
                user_content = h[0]
                assistant_content = h[1]
                
                if user_content is not None:
                    messages.append({"role": "user", "content": str(user_content)})
                if assistant_content is not None:
                    messages.append({"role": "assistant", "content": str(assistant_content)})
                    
            except (KeyError, IndexError) as e:
                print(f"DEBUG: Fehler bei Verarbeitung von History-Eintrag {i}: {e}")
                continue
        
        messages.append({"role": "user", "content": message})
    
    print(f"DEBUG: Verarbeitete Nachrichten: {messages}")
    
    print(f"DEBUG: Starte Chat-Stream für Modell: {model_name}")
    response_gen = llm.chat(model_name, messages, stream=True)
    partial_message = ""
    chunk_count = 0
    
    try:
        for chunk in response_gen:
            chunk_count += 1
            print(f"DEBUG: Empfangener Chunk {chunk_count}: '{str(chunk)[:50]}...'")
            # chunk is now a string thanks to _stream_generator
            # but if error_gen was returned, it might check for that?
            # actually _stream_generator yields strings. error_gen yields strings.
            # so just append.
            partial_message += str(chunk)
            yield partial_message
    except Exception as e:
        print(f"DEBUG: Fehler beim Streamen nach {chunk_count} Chunks: {e}")
        yield f"Fehler beim Streamen: {e}"

def process_document(file_obj, action, progress=gr.Progress()):
    if not file_obj:
        yield "Bitte laden Sie eine Datei hoch."
        return
    
    file_path = file_obj.name
    print(f"DEBUG: Processing document. Action received: '{action}'")
    progress(0.2, desc="Datei wird gelesen...")
    yield "Lese Datei..."
    
    if action.startswith("OCR ("):
        # Allow PDF or Image
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in ['.jpg', '.jpeg', '.png', '.bmp', '.pdf']:
            yield "OCR erfordert eine Bild- oder PDF-Datei."
            return
        
        progress(0.1, desc="Starte OCR (Seite für Seite)...")
        yield "OCR gestartet..."
        
        # Consume generator
        for partial_result in doc_proc.perform_ocr(file_path, progress=progress):
            yield partial_result
            
        return
    
    # Text-based actions
    text = doc_proc.read_file(file_path)
    if not text or "Error" in text[:20]:
        yield f"Konnte Text nicht lesen: {text}"
        return
    
    progress(0.5, desc="Verarbeite Text...")
    yield f"Text gelesen ({len(text)} Zeichen). Starte {action}..."
    
    if action == "Zusammenfassen":
        print("DEBUG: Calling summarize_document...")
        result = doc_proc.summarize_document(text)
        print("DEBUG: summarize_document finished.")
        yield result
    elif action == "Übersetzen (nach Deutsch)":
        print("DEBUG: Calling translate_document...")
        result = doc_proc.translate_document(text)
        print("DEBUG: translate_document finished.")
        yield result
    else:
        yield "Unbekannte Aktion."

def upload_to_rag(files, progress=gr.Progress()):
    if not files:
        return "Keine Dateien ausgewählt."
    
    progress(0, desc="Starte Import...")
    count = 0
    total = len(files)
    for i, file_obj in enumerate(files):
        progress((i / total), desc=f"Verarbeite Datei {i+1} von {total}...")
        pages = doc_proc.read_pages(file_obj.name)
        first_text = pages[0].get("text", "") if pages else ""
        if pages and "Error" not in first_text[:20]:
            try:
                count += rag_engine.add_document(
                    pages, doc_id=os.path.basename(file_obj.name)
                )
            except Exception as e:
                return f"Import fehlgeschlagen: {e}"

    return f"{len(files)} Dateien verarbeitet. {count} Abschnitte erstellt."

def rag_or_web_search(query, mode): 
    # History is meant for chat context if we were doing a chat, but here simple query
    if mode == "RAG":
        yield "Durchsuche Wissensdatenbank..."
        try:
            answer, sources = rag_engine.query(query)
        except Exception as e:
            yield f"RAG-Abfrage fehlgeschlagen: {e}"
            return
        source_text = "\n".join(
            f"[{index}] {source.get('source', 'unbekannt')}"
            + (f", Seite {source['page']}" if source.get('page') is not None else "")
            for index, source in enumerate(sources, start=1)
        )
        yield f"{answer}\n\n**Quellen:**\n{source_text}"
    else:
        # Web Search
        yield "Suche im Web..."
        results = web_searcher.search(query)
        
        if not results:
            yield "Keine Ergebnisse gefunden."
            return

        yield f"{len(results)} Ergebnisse gefunden. Generiere Antwort..."
        
        # answer returns (generator, sources) if stream=True
        answer_gen, sources = web_searcher.answer(query, results, stream=True)
        source_text = "\n".join(sources)
        
        partial_answer = ""
        try:
            for chunk in answer_gen:
                partial_answer += str(chunk)
                yield f"{partial_answer}\n\n**Quellen:**\n{source_text}"
        except Exception as e:
            yield f"Fehler bei der Antwortgenerierung: {e}"

from PIL import Image, ImageDraw
import re

# ...

def analyze_image(image_path, mode, user_prompt, progress=gr.Progress()):
    if image_path is None:
        yield "Bitte laden Sie ein Bild hoch.", None
        return
    
    progress(0.2, desc="Analysiere Bild...")
    
    prompt = ""
    if mode == "Beschreibung":
        prompt = "Beschreibe dieses Bild im Detail auf Deutsch. Gib bitte nur die reine Beschreibung aus, ohne interne Überlegungen, Selbstkorrekturen oder englisches 'Chain-of-Thought'. Start direkt mit der Beschreibung."
        if user_prompt: 
            prompt += f" Fokus: {user_prompt}"
    else:
        # Object Detection
        if user_prompt:
             prompt = f"Finde '{user_prompt}' im Bild und gib die Bounding Boxen im Format [x1, y1, x2, y2] (0-1000 normalisiert) aus."
        else:
             prompt = "Liste alle erkannten Objekte in diesem Bild auf Deutsch auf. Gib Koordinaten im Format [x1, y1, x2, y2] an (0-1000)."

    model = MODELS['image_description']
    yield f"Sende Anfrage an {model}...", None
    
    # We use stream=False usually for generation unless we want to stream text updates
    # Let's stream it for feedback
    response_gen = llm.generate(model, prompt, images=[image_path], stream=True)
    
    partial_response = ""
    try:
        for chunk in response_gen:
            partial_response += str(chunk)
            yield partial_response, None
            
        # Post-processing for boxes
        try:
            # Look for patterns like [810, 158, 879, 202]
            # Assumes x1, y1, x2, y2 relative 0-1000
            boxes = re.findall(r'\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]', partial_response)
            if boxes:
                img = Image.open(image_path)
                draw = ImageDraw.Draw(img)
                width, height = img.size
                
                for box in boxes:
                    # coords 0-1000
                    x1 = int(box[0]) * width / 1000
                    y1 = int(box[1]) * height / 1000
                    x2 = int(box[2]) * width / 1000
                    y2 = int(box[3]) * height / 1000
                    
                    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                
                yield partial_response, img
        except Exception as e:
            print(f"Error drawing boxes: {e}")
            yield partial_response, None
            
    except Exception as e:
        yield f"Fehler: {e}", None

# UI Construction
with gr.Blocks() as demo:
    demo.theme = gr.themes.Monochrome()
    gr.Markdown("# PrivatLM")
    
    with gr.Tabs():
        # TAB 1: Chat
        with gr.Tab("Chat"):
            # We define choices but don't render it here, we pass it to ChatInterface
            chat_interface = gr.ChatInterface(
                fn=chat_response,
                additional_inputs=[
                    gr.Dropdown(choices=CHAT_MODELS, value=CHAT_MODELS[0], label="Modell wählen")
                ],
                title="Chat mit llama-swap",
                description="Wählen Sie ein Modell aus dem Menü 'Zusätzliche Eingaben'."
            )
        
        # TAB 2: Document API
        with gr.Tab("Dokumentenanalyse"):
            gr.Markdown("Dokumente hochladen (PDF, DOCX, HTML, TXT, Bilder)")
            doc_file = gr.File(label="Dokument hochladen")
            doc_action = gr.Radio(
                ["Zusammenfassen", "Übersetzen (nach Deutsch)", OCR_ACTION],
                label="Aktion",
            )
            doc_btn = gr.Button("Verarbeiten")
            doc_output = gr.Markdown(label="Ausgabe")
            
            doc_btn.click(process_document, inputs=[doc_file, doc_action], outputs=doc_output)
            
        # TAB 3: RAG / Web Search
        with gr.Tab("Wissensdatenbank (RAG) & Websuche"):
            with gr.Row():
                rag_mode = gr.Radio(["RAG", "Websuche"], value="RAG", label="Modus")
            
            with gr.Row(visible=True) as rag_upload_row:
                rag_files = gr.File(file_count="multiple", label="In Wissensdatenbank hochladen")
                rag_upload_btn = gr.Button("Zur Wissensdatenbank hinzufügen")
                rag_status = gr.Textbox(label="Status", interactive=False)
                rag_upload_btn.click(upload_to_rag, inputs=rag_files, outputs=rag_status)
            
            # Simple toggle visibility
            def toggle_upload(mode):
                return gr.update(visible=(mode=="RAG"))
            
            rag_mode.change(toggle_upload, inputs=rag_mode, outputs=rag_upload_row)
            
            query_input = gr.Textbox(label="Frage / Suchbegriff")
            search_btn = gr.Button("Fragen / Suchen")
            search_output = gr.Markdown()
            
            search_btn.click(rag_or_web_search, inputs=[query_input, rag_mode], outputs=search_output)
            
        # TAB 4: Image Analysis
        with gr.Tab("Bildanalyse (Vision)"):
            with gr.Row():
                with gr.Column():
                    img_input = gr.Image(type="filepath", label="Bild hochladen")
                with gr.Column():
                    img_output_visual = gr.Image(label="Visualisierung", type="pil")
            
            with gr.Row():
                with gr.Column():
                    img_mode = gr.Radio(["Beschreibung", "Objekterkennung"], value="Beschreibung", label="Modus")
                    img_text_input = gr.Textbox(label="Zu suchendes Objekt / Zusätzlicher Prompt (Optional)", placeholder="z.B. 'Katze' oder 'Rotes Auto'")
                    img_btn = gr.Button("Analysieren")
                with gr.Column():
                    img_output_text = gr.Markdown(label="Ergebnis Text")
            
            img_btn.click(analyze_image, inputs=[img_input, img_mode, img_text_input], outputs=[img_output_text, img_output_visual])

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
