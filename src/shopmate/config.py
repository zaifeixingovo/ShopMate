from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def database_url() -> str:
    return os.getenv("DATABASE_URL", "sqlite:///./shopmate.db")


def model_config() -> dict[str, str] | None:
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        return None
    return {
        "api_key": api_key,
        "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "model": os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
    }


def rag_config() -> dict[str, str | float | bool]:
    return {
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "bge-m3"),
        "milvus_uri": os.getenv("MILVUS_URI", "http://127.0.0.1:19530").rstrip("/"),
        "milvus_token": os.getenv("MILVUS_TOKEN", "").strip(),
        "milvus_collection": os.getenv("MILVUS_COLLECTION", "shopmate_knowledge"),
        "min_similarity": float(os.getenv("RAG_MIN_SIMILARITY", "0.60")),
    }


def cors_origins() -> list[str]:
    return [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS", "http://localhost:5174,http://127.0.0.1:5174"
        ).split(",")
        if origin.strip()
    ]


def sqlite_path() -> Path | None:
    url = database_url()
    if url.startswith("sqlite:///") and url != "sqlite:///:memory:":
        return Path(url.removeprefix("sqlite:///"))
    return None
