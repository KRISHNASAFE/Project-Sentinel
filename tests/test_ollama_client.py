
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

# Make ai-engine modules importable during pytest.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "ai-engine"))

from ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaResponseError,
)


@pytest.fixture
def client():
    return OllamaClient()


def successful_response():
    response = Mock()
    response.json.return_value = {
        "response": "RAG retrieves relevant information.",
        "eval_count": 12,
        "eval_duration": 500_000_000,
        "done_reason": "stop",
    }
    response.raise_for_status.return_value = None
    return response


def test_generate_success(client):
    mock_response = successful_response()
    client.session.post = Mock(return_value=mock_response)

    result = client.generate("Explain RAG")

    assert result["response"] == "RAG retrieves relevant information."
    client.session.post.assert_called_once()


def test_reject_empty_prompt(client):
    with pytest.raises(ValueError, match="cannot be empty"):
        client.generate("   ")

    client.session.post = Mock()
    client.session.post.assert_not_called()


def test_reject_oversized_prompt(client):
    with pytest.raises(ValueError, match="maximum allowed length"):
        client.generate("A" * 8001)


def test_connection_error(client):
    client.session.post = Mock(
        side_effect=requests.exceptions.ConnectionError()
    )

    with pytest.raises(OllamaConnectionError):
        client.generate("Explain RAG")


def test_timeout_error(client):
    client.session.post = Mock(
        side_effect=requests.exceptions.Timeout()
    )

    with pytest.raises(OllamaConnectionError, match="timed out"):
        client.generate("Explain RAG")


def test_http_error(client):
    mock_response = successful_response()
    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError()
    )
    client.session.post = Mock(return_value=mock_response)

    with pytest.raises(OllamaResponseError):
        client.generate("Explain RAG")


def test_invalid_json(client):
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.side_effect = ValueError("Invalid JSON")
    client.session.post = Mock(return_value=mock_response)

    with pytest.raises(OllamaResponseError, match="invalid JSON"):
        client.generate("Explain RAG")


def test_unexpected_response_format(client):
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = ["unexpected"]
    client.session.post = Mock(return_value=mock_response)

    with pytest.raises(OllamaResponseError, match="format"):
        client.generate("Explain RAG")


def test_missing_generated_text(client):
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {"eval_count": 10}
    client.session.post = Mock(return_value=mock_response)

    with pytest.raises(OllamaResponseError, match="generated text"):
        client.generate("Explain RAG")
