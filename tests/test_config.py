
import importlib
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "ai-engine"))

import config


@pytest.fixture
def reload_config():
    def _reload(monkeypatch, name, value):
        monkeypatch.setenv(name, value)
        return importlib.reload(config)
    return _reload


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:11434",
    "http://localhost:11434",
    "http://[::1]:11434",
])
def test_accepts_local_urls(monkeypatch, reload_config, url):
    reload_config(monkeypatch, "SENTINEL_OLLAMA_URL", url)
    assert config.OLLAMA_URL.startswith("http://")


@pytest.mark.parametrize("url", [
    "http://example.com:11434",
    "http://192.168.1.10:11434",
    "https://localhost:11434",
    "http://localhost:11434/path",
    "http://user:password@localhost:11434",
])
def test_rejects_untrusted_urls(monkeypatch, reload_config, url):
    monkeypatch.setenv("SENTINEL_OLLAMA_URL", url)

    with pytest.raises(ValueError):
        importlib.reload(config)


@pytest.mark.parametrize("name,value", [
    ("SENTINEL_NUM_CTX", "invalid"),
    ("SENTINEL_NUM_CTX", "100"),
    ("SENTINEL_NUM_CTX", "999999"),
    ("SENTINEL_NUM_PREDICT", "0"),
    ("SENTINEL_NUM_PREDICT", "-10"),
    ("SENTINEL_NUM_PREDICT", "999999"),
])
def test_rejects_invalid_numeric_config(
    monkeypatch, name, value
):
    monkeypatch.delenv("SENTINEL_OLLAMA_URL", raising=False)
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError):
        importlib.reload(config)


def test_rejects_empty_model(monkeypatch):
    monkeypatch.delenv("SENTINEL_OLLAMA_URL", raising=False)
    monkeypatch.setenv("SENTINEL_MODEL", "")

    with pytest.raises(ValueError):
        importlib.reload(config)
