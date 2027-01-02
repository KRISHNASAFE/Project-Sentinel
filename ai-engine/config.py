import os
from urllib.parse import urlsplit
from pathlib import Path

# PROJECT_ROOT = Path(__file__).resolve.parents[1]


def _positive_int(name, default, minimum, maximum):
    raw_value = os.getenv(name, str(default))

    try:
        value = int(raw_value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer.") from error

    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")

    return value


def _validate_ollama_url(url):
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ValueError("Invalid Ollama URL.") from error

    allowed_hosts = {"127.0.0.1", "localhost", "::1"}

    if (
        parsed.scheme != "http"
        or hostname not in allowed_hosts
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Ollama must use HTTP on localhost or a loopback address.")

    if port is None:
        port = 11434  # 80

    if not 1 <= port <= 65535:
        raise ValueError("Invalid Ollama port.")

    formatted_host = f"[{hostname}]" if ":" in hostname else hostname
    return f"http://{hostname}:{port}"


OLLAMA_URL = _validate_ollama_url(
    os.getenv("SENTINEL_OLLAMA_URL", "http://127.0.0.1:11434")
)

MODEL = os.getenv("SENTINEL_MODEL", "qwen2.5:3b").strip()

if not MODEL or len(MODEL) > 128:
    raise ValueError("SENTINEL_MODEL must contain 1–128 characters.")

EMBEDDING_MODEL = os.getenv("SENTINEL_EMBEDDING_MODEL", "nomic-embed-text:latest").strip()
if not EMBEDDING_MODEL or len(EMBEDDING_MODEL) > 128:
    raise ValueError("Invalid embedding model name")

NUM_CTX = _positive_int("SENTINEL_NUM_CTX", 2048, 512, 32768)
NUM_PREDICT = _positive_int("SENTINEL_NUM_PREDICT", 600, 1, 4096)

REQUEST_TIMEOUT = 180
KEEP_ALIVE = "10m"
MAX_PROMPT_LENGTH = 8000

GENERATE_ENDPOINT = f"{OLLAMA_URL}/api/generate"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
DATA_DIR = PROJECT_ROOT / "data"
VECTOR_DB_PATH = DATA_DIR / "sentinel.db"

RAG_TOP_K = 3
