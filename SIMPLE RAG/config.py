"""Central configuration for the Simple RAG workflow.

Edit the values here (or set the matching environment variables) to point the
pipeline at different models, folders, or an Ollama server on another host.
"""

import math
import os


def _str_env(name: str, default: str) -> str:
    raw = os.getenv(name, "").strip()
    return raw or default


def _positive_int_env(name: str, default: str) -> int:
    raw = os.getenv(name, "").strip() or default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _positive_float_env(name: str, default: str) -> float:
    raw = os.getenv(name, "").strip() or default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive finite number, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {raw!r}")
    return value

# Ollama server endpoint. Ollama listens on port 11434 by default.
OLLAMA_BASE_URL = _str_env("OLLAMA_BASE_URL", "http://localhost:11434")

# Chat model used to generate the final answer.
LLM_MODEL = _str_env("RAG_LLM_MODEL", "gemma3:4b")

# Embedding model used to turn text chunks into vectors.
EMBED_MODEL = _str_env("RAG_EMBED_MODEL", "nomic-embed-text")

# Folder that holds the source documents to index.
DATA_DIR = _str_env("RAG_DATA_DIR", "data")

# Folder where the built vector index is persisted so it can be reused.
STORAGE_DIR = _str_env("RAG_STORAGE_DIR", "storage")

# How many of the most relevant chunks to retrieve for each question.
TOP_K = _positive_int_env("RAG_TOP_K", "3")

# Seconds to wait for the LLM before timing out (local models can be slow).
REQUEST_TIMEOUT = _positive_float_env("RAG_REQUEST_TIMEOUT", "120")
