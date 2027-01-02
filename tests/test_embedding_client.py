import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "ai-engine")
)

from embedding_client import (
    EmbeddingClient,
    EmbeddingConnectionError,
    EmbeddingResponseError
)


@pytest.fixture
def client():
    return EmbeddingClient()


def mock_response(embedding=None):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {
        "embeddings": [embedding] if embedding is not None else []
        #if embedding is not None else [0.1, 0.2]
    }
    return response


def test_embed_success(client):
    client.session.post = Mock(
        return_value=mock_response([0.1, 0.2, 0.3])
    )

    result = client.embed("Project Sentinel")

    assert result == [0.1, 0.2, 0.3]
    assert all(isinstance(value, float) for value in result)


def test_reject_empty_text(client):
    with pytest.raises(ValueError):
        client.embed("  ")


def test_reject_oversized_text(client, monkeypatch):
    monkeypatch.setattr("config.MAX_PROMPT_LENGTH", 5)

    with pytest.raises(ValueError):
        client.embed("This text is too long")


def test_connection_error(client):
    client.session.post = Mock(
        side_effect=requests.exceptions.ConnectionError()
    )

    with pytest.raises(EmbeddingConnectionError):
        client.embed("test")


def test_timeout_error(client):
    client.session.post = Mock(
        side_effect=requests.exceptions.Timeout()
    )

    with pytest.raises(EmbeddingConnectionError):
        client.embed("test")


def test_http_error(client):
    response = Mock()
    response.raise_for_status.side_effect = requests.exceptions.HTTPError()

    client.session.post = Mock(return_value=response)

    with pytest.raises(EmbeddingResponseError):
        client.embed("test")


def test_invalid_json(client):
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.side_effect = ValueError()

    client.session.post = Mock(return_value=response)

    with pytest.raises(EmbeddingResponseError):
        client.embed("test")


@pytest.mark.parametrize(
    "embedding",
    [
        None,
        [],
        "not-a-vector",
        [0.1, "invalid"],
        [True, 0.2],
        [float("nan")],
        [float("inf")],
        [float("-inf")]
    ]
)
def test_reject_invalid_embeddings(client, embedding):
    client.session.post = Mock(
        return_value=mock_response(embedding)
    )

    with pytest.raises(EmbeddingResponseError):
        client.embed("test")
