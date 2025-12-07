from ddgs import DDGS
from src.llm_engine import OllamaClient
from src.config import MODELS
import logging

logger = logging.getLogger(__name__)

class WebSearcher:
    def __init__(self):
        self.llm = OllamaClient()

    def search(self, query, max_results=5):
        try:
            with DDGS() as ddgs:
                results = [r for r in ddgs.text(query, max_results=max_results)]
            return results
        except Exception as e:
            logger.error(f"Web search error: {e}")
            return []

    def answer(self, query, results, stream=False):
        if not results:
            if stream:
                def gen(): yield "Keine Ergebnisse gefunden."
                return gen()
            return "Keine Ergebnisse gefunden."

        context = ""
        sources = []
        for r in results:
            context += f"Source: {r['title']} ({r['href']})\nContent: {r['body']}\n\n"
            sources.append(r['href'])
        
        prompt = f"Beantworte die folgende Frage basierend auf den Suchergebnissen auf Deutsch: '{query}'. Zitiere die Quellen wenn möglich.\n\nSuchergebnisse:\n{context}"
        
        # This will return a generator if stream=True (str generator from our new llm client)
        response = self.llm.chat(MODELS['web_search'], messages=[{'role': 'user', 'content': prompt}], stream=stream)
        
        if stream:
            return response, sources # generator, list
        
        content = response.get('message', {}).get('content', "Zusammenfassung fehlgeschlagen.")
        return content, sources

    def search_and_answers(self, query, max_results=5):
        # Legacy wrapper or simple usage
        results = self.search(query, max_results)
        content, sources = self.answer(query, results, stream=False)
        return content, sources
