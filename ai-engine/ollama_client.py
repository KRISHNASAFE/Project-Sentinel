import requests

import config


class OllamaClientError(Exception):
    """Base exception for Ollama client errors."""


class OllamaConnectionError(OllamaClientError):
    """Ollama is unavailable."""


class OllamaResponseError(OllamaClientError):
    """Ollama returned an invalid or unsuccessful response."""


class OllamaClient:
    def __init__(self):
        self.session = requests.Session()

    def generate(self, prompt: str) -> dict:
        """Send a prompt to Ollama and return its response and metrics."""

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if len(prompt) > config.MAX_PROMPT_LENGTH:
            raise ValueError("Prompt exceeds the maximum allowed length.")

        payload = {
            "model": config.MODEL,
            "prompt": prompt,
            "stream": False,
            "keep_alive": config.KEEP_ALIVE,
            "options": {"num_ctx": config.NUM_CTX, "num_predict": config.NUM_PREDICT},
        }

        try:
            response = self.session.post(
                config.GENERATE_ENDPOINT, json=payload, timeout=config.REQUEST_TIMEOUT
            )
            response.raise_for_status()

        except requests.exceptions.ConnectionError as error:
            raise OllamaConnectionError(
                "Cannot connect to Ollama. Check that it is running."
            ) from error

        except requests.exceptions.Timeout as error:
            raise OllamaConnectionError("Ollama request timed out.") from error

        except requests.exceptions.RequestException as error:
            raise OllamaResponseError("Ollama API request failed.") from error

        try:
            result = response.json()

        except ValueError as error:
            raise OllamaResponseError("Ollama returned invalid JSON.") from error

        if not isinstance(result, dict):
            raise OllamaResponseError("Unexpected Ollama response format.")

        if not isinstance(result.get("response"), str):
            raise OllamaResponseError("Ollama response is missing generated text.")

        return result
