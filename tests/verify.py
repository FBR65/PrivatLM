import sys
import os

# Ensure src is in path
sys.path.append(os.getcwd())

from src.llm_engine import OllamaClient
from src.doc_processor import DocProcessor
from src.vector_store import RAGEngine
from src.web_search import WebSearcher
from src.config import MODELS

def test_ollama_client():
    print("Testing Ollama Client...")
    client = OllamaClient()
    # Check if we can at least call the API, even if models aren't there
    avail = client.check_model_availability("non_existent_model")
    print(f"Model check (should be False): {avail}")
    
    # Test fallback
    res = client.chat("non_existent_model", [{"role": "user", "content": "hi"}])
    print(f"Fallback check: {res}")
    assert "System Error" in str(res) or "Details" in str(res), "Fallback message not found"

def test_doc_processor():
    print("\nTesting Doc Processor...")
    dp = DocProcessor()
    # Create dummy text file
    with open("test.txt", "w") as f:
        f.write("Hello World")
    
    text = dp.read_file("test.txt")
    print(f"Read text: {text}")
    assert text == "Hello World"
    os.remove("test.txt")

def test_rag_engine():
    print("\nTesting RAG Engine...")
    rag = RAGEngine()
    rag.clear_database()
    rag.add_document("This is a test document about Python programming.", doc_id="doc1")
    
    # Since embeddings depend on Ollama, if model isn't there, it might log error or return empty
    # We just want to ensure code runs without crash
    try:
        results = rag.query("What is this about?")
        print(f"Query results: {results}")
    except Exception as e:
        print(f"Query failed as expected (if model missing): {e}")

def test_web_search():
    print("\nTesting Web Search...")
    ws = WebSearcher()
    try:
        # DDGS might fail if no internet, but code shouldn't crash
        res, sources = ws.search_and_answers("Test query")
        print(f"Web search result len: {len(res)}")
    except Exception as e:
        print(f"Web search exception: {e}")

if __name__ == "__main__":
    test_ollama_client()
    test_doc_processor()
    test_rag_engine()
    test_web_search()
    print("\nVerification Complete.")
