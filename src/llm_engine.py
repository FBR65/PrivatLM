from openai import OpenAI
from src.config import LLM_API_BASE, LLM_API_KEY, FALLBACK_ERROR_MSG
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMClient:
    """
    Wrapper for an OpenAI-compatible API.

    Works with llama-swap, OpenRouter and any other endpoint that implements
    the OpenAI chat, completion and embedding APIs.
    """

    def __init__(self, base_url: str = None, api_key: str = None):
        self.base_url = base_url or LLM_API_BASE
        self.client = OpenAI(
            base_url=self.base_url,
            api_key=api_key or LLM_API_KEY,
        )

    def list_models(self) -> list:
        try:
            models = self.client.models.list()
            return [m.id for m in models.data]
        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []

    def check_model_availability(self, model_name: str) -> bool:
        try:
            available_models = self.list_models()
            for m in available_models:
                if model_name in m:
                    return True
            return False
        except Exception as e:
            logger.error(f"Error checking model availability: {e}")
            return False

    def chat(self, model: str, messages: list, stream: bool = False):
        try:
            logger.info(f"Chat request to {model}")
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                stream=stream
            )

            if stream:
                return self._stream_generator(response)

            return {"message": {"content": response.choices[0].message.content}}
        except Exception as e:
            logger.error(f"Error in chat with model {model}: {e}")
            if stream:
                def error_gen(): yield f"{FALLBACK_ERROR_MSG}\nDetails: {e}"
                return error_gen()
            return {"message": {"content": f"{FALLBACK_ERROR_MSG}\nDetails: {str(e)}"}}

    def generate(self, model: str, prompt: str, images: list = None, stream: bool = False):
        """
        Uses chat completions for generation as well, because chat messages
        carry images for vision models.
        """
        try:
            messages = []
            if images:
                # Construct vision message
                content = [{"type": "text", "text": prompt}]
                for img_path in images:
                    import base64
                    import mimetypes

                    mime_type, _ = mimetypes.guess_type(img_path)
                    if not mime_type:
                        mime_type = "image/jpeg" # Default fallback

                    with open(img_path, "rb") as image_file:
                        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')

                    content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{encoded_string}"}
                    })
                messages.append({"role": "user", "content": content})
            else:
                messages.append({"role": "user", "content": prompt})

            logger.info(f"Generate request to {model}")
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                stream=stream
            )

            if stream:
                return self._stream_generator(response)

            return {"response": response.choices[0].message.content}
        except Exception as e:
            logger.error(f"Error in generate with model {model}: {e}")
            return {"response": f"{FALLBACK_ERROR_MSG}\nDetails: {str(e)}"}

    def embeddings(self, model: str, prompt: str):
        try:
            response = self.client.embeddings.create(
                model=model,
                input=prompt
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error getting embeddings with model {model}: {e}")
            return []

    def embeddings_batch(self, model: str, prompts: list):
        """Return one embedding per prompt using the batch embeddings API."""

        if not prompts:
            return []
        try:
            response = self.client.embeddings.create(
                model=model,
                input=prompts,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.error(f"Error getting batch embeddings with model {model}: {e}")
            return []

    def _stream_generator(self, response_stream):
        for chunk in response_stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
