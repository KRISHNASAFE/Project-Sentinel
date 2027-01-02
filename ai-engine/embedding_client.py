
import math
import requests

import config


class EmbeddingClientError(Exception):
    """Base exception for embedding client errors."""


class EmbeddingConnectionError(EmbeddingClientError):
    """Ollama embedding service is unavailable."""


class EmbeddingResponseError(EmbeddingClientError):
    """Ollama returned an invalid embedding response."""


class EmbeddingClient:
    def __init__(self):
        self.session = requests.Session()

    def embed(self, text: str) -> list[float]:
        """Generate an embedding using Ollama's /api/embed endpoint."""

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text cannot be empty.")

        if len(text) > config.MAX_PROMPT_LENGTH:
            raise ValueError("Text exceeds the maximum allowed length.")

        payload = {
            "model": config.EMBEDDING_MODEL,
            "input": text,
        }

        try:
            response = self.session.post(
                f"{config.OLLAMA_URL}/api/embed",
                json=payload,
                timeout=config.REQUEST_TIMEOUT,
            )
            response.raise_for_status()

        except requests.exceptions.ConnectionError as error:
            raise EmbeddingConnectionError(
                "Cannot connect to Ollama."
            ) from error

        except requests.exceptions.Timeout as error:
            raise EmbeddingConnectionError(
                "Ollama embedding request timed out."
            ) from error

        except requests.exceptions.RequestException as error:
            raise EmbeddingResponseError(
                f"Ollama embedding API request failed: {error}"
            ) from error

        try:
            result = response.json()
        except ValueError as error:
            raise EmbeddingResponseError(
                "Ollama returned invalid JSON."
            ) from error

        if not isinstance(result, dict):
            raise EmbeddingResponseError(
                "Unexpected embedding response format."
            )

        embeddings = result.get("embeddings")

        if (
            not isinstance(embeddings, list)
            or len(embeddings) != 1
            or not isinstance(embeddings[0], list)
            or not embeddings[0]
        ):
            raise EmbeddingResponseError(
                "Ollama returned an invalid embedding response."
            )

        embedding = embeddings[0]

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in embedding
        ):
            raise EmbeddingResponseError(
                "Ollama returned invalid embedding values."
            )

        return [float(value) for value in embedding]
