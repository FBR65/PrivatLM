# PrivatLM - Universelles Ollama System

PrivatLM ist eine modulare, lokale KI-Schnittstelle, die für die Interaktion mit Ollama-Modellen entwickelt wurde. Sie bietet eine einheitliche webbasierte Oberfläche für Chat, Dokumentenanalyse, Retrieval-Augmented Generation (RAG), Websuche und Bildverarbeitungsaufgaben. Das System priorisiert den Datenschutz, indem es vollständige lokal ausgeführt wird (vernetzte Dienste wie die Websuche ausgenommen) und nutzt die OpeAI-kompatible API von Ollama.

## Funktionen

*   **Multi-Modell Chat**: Interaktive Chat-Oberfläche mit Streaming-Unterstützung. Verfügbare Modelle werden dynamisch von der lokalen Ollama-Instanz abgerufen.
*   **Dokumentenanalyse**:
    *   **Zusammenfassung**: Erstellt prägnante Zusammenfassungen von hochgeladenen Dokumenten.
    *   **Übersetzung**: Übersetzt Inhalte ins Deutsche.
    *   **OCR (Optische Zeichenerkennung)**: Konvertiert Bilder und PDF-Dateien mittels visueller Sprachmodelle (z. B. DeepSeek-VL) in Text. Bietet seitenweises Streaming-Feedback und hochauflösendes Rendering.
*   **Wissensdatenbank (RAG)**:
    *   Indiziert Dokumente (PDF, TXT, DOCX) in einen lokalen ChromaDB-Vektor-Store.
    *   Retrieval-Augmented Generation beantwortet Fragen kontextbezogen auf Basis des gespeicherten Wissens.
*   **Websuche**: Führt Live-Internetsuchen via DuckDuckGo durch und synthetisiert Antworten mit Quellenangaben.
*   **Bildanalyse**:
    *   **Beschreibung**: Generiert detaillierte Bildbeschreibungen.
    *   **Objekterkennung**: Identifiziert spezifische Objekte und visualisiert diese mit Bounding Boxes direkt im Bild.

## Voraussetzungen

*   **Ollama**: Eine laufende Instanz von Ollama (v0.1.28 oder neuer empfohlen für OpenAI-Konformität).
*   **Python**: Version 3.10 oder höher.
*   **UV**: Empfohlen für das Abhängigkeitsmanagement (optional; Standard-pip funktioniert ebenfalls).

## Installation

1.  **Repository klonen**
    ```bash
    git clone <repository-url>
    cd PrivatLM
    ```

2.  **Abhängigkeiten installieren**
    Mit uv (empfohlen):
    ```bash
    uv sync
    ```
    Oder mit pip:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Systemabhängigkeiten**
    Für die PDF-Verarbeitung stellen Sie sicher, dass alle Voraussetzungen für `pymupdf` erfüllt sind (in der Regel über vorinstallierte Wheels abgedeckt).

## Konfiguration

Das System verwendet `src/config.py` für die Modellkonfiguration. Stellen Sie sicher, dass Ihre Ollama-Instanz über die folgenden Modelle verfügt (oder passen Sie die Konfigurationsdatei entsprechend an):

*   **Chat**: `ministral-3`, `qwen2.5`
*   **OCR**: `deepseek-ocr`
*   **Vision**: `qwen3-vl`
*   **Embeddings**: `bge-m3`
*   **Websuche/Zusammenfassung**: `qwen3`

Um ein Modell herunterzuladen:
```bash
ollama pull qwen3-vl
```

## Nutzung

1.  **Ollama starten**
    Stellen Sie sicher, dass Ihr lokaler Ollama-Server läuft (Standard-Port 11434):
    ```bash
    ollama serve
    ```

2.  **Anwendung starten**
    Starten Sie den Gradio-Server:
    ```bash
    uv run src/app.py
    ```
    Die Oberfläche ist unter `http://localhost:7860` erreichbar.

## Projektstruktur

*   `src/app.py`: Haupteinstiegspunkt und Definition der Benutzeroberfläche mittels Gradio.
*   `src/llm_engine.py`: Zentraler Wrapper für die Backend-LLM-Kommunikation über die OpenAI-kompatible API.
*   `src/doc_processor.py`: Logik für das Einlesen von Dateien, PDF-Rendering (PyMuPDF) und OCR-Verarbeitung.
*   `src/web_search.py`: Integration der Websuche via DuckDuckGo und Synthese der Ergebnisse.
*   `src/vector_store.py`: Integration von ChromaDB zur Speicherung und zum Abruf von Dokumenten-Embeddings.
*   `src/config.py`: Zentrale Konfiguration für Modellnamen, API-Schlüssel und Pfade.

## Lizenz

Dieses Projekt ist unter AGPLv3 lizenziert.
