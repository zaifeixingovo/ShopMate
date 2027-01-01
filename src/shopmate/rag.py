from __future__ import annotations

import hashlib
import logging
import re
import threading
from typing import Any

import httpx

from .config import rag_config
from .models import KnowledgeEntry

logger = logging.getLogger(__name__)


def split_knowledge_chunks(text: str, *, max_chars: int = 500, overlap: int = 70) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    units: list[str] = []
    for sentence in re.split(r"(?<=[。！？!?；;])", normalized):
        sentence = sentence.strip()
        while len(sentence) > max_chars:
            units.append(sentence[:max_chars])
            sentence = sentence[max_chars - overlap :]
        if sentence:
            units.append(sentence)
    chunks: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) + 1 > max_chars:
            chunks.append(current)
            current = current[-overlap:] + unit
        else:
            current = f"{current} {unit}".strip()
    if current:
        chunks.append(current)
    return chunks


class LocalRAGStore:
    """Ollama BGE-M3 embeddings with a persistent standalone Milvus collection."""

    def __init__(self) -> None:
        config = rag_config()
        self.ollama_base_url = str(config["ollama_base_url"])
        self.embedding_model = str(config["embedding_model"])
        self.uri = str(config["milvus_uri"])
        self.token = str(config["milvus_token"])
        self.collection_name = str(config["milvus_collection"])
        self.min_similarity = float(config["min_similarity"])
        self._client: Any = None
        self._dimension: int | None = None
        self._fingerprint: str | None = None
        self._loaded = False
        self._lock = threading.RLock()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        response = httpx.post(
            f"{self.ollama_base_url}/api/embed",
            json={"model": self.embedding_model, "input": texts, "truncate": True},
            timeout=90.0,
        )
        response.raise_for_status()
        embeddings = response.json().get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise RuntimeError("Ollama returned an unexpected embedding count")
        vectors = [[float(value) for value in vector] for vector in embeddings]
        if (
            not vectors
            or not vectors[0]
            or any(len(vector) != len(vectors[0]) for vector in vectors)
        ):
            raise RuntimeError("Ollama returned empty or inconsistent embedding dimensions")
        return vectors

    def _milvus(self, dimension: int) -> Any:
        from pymilvus import DataType, MilvusClient

        if self._client is None:
            self._client = MilvusClient(uri=self.uri, token=self.token or None)
        if self._dimension is not None and self._dimension != dimension:
            if self._client.has_collection(self.collection_name):
                self._client.drop_collection(self.collection_name)
            self._dimension = None
            self._fingerprint = None
            self._loaded = False
        if not self._client.has_collection(self.collection_name):
            schema = self._client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field(
                field_name="doc_id", datatype=DataType.VARCHAR, is_primary=True, max_length=128
            )
            schema.add_field(field_name="entry_id", datatype=DataType.INT64)
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=dimension)
            indexes = self._client.prepare_index_params()
            indexes.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
            self._client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=indexes,
            )
        if not self._loaded:
            self._client.load_collection(self.collection_name)
            self._loaded = True
        self._dimension = dimension
        return self._client

    @staticmethod
    def _entry_text(entry: KnowledgeEntry) -> str:
        prefix = " ".join([entry.title, entry.category, *(entry.keywords or [])])
        return prefix

    def _sync(self, entries: list[KnowledgeEntry]) -> Any:
        documents = [
            (entry, chunk_index, f"{self._entry_text(entry)} {chunk}")
            for entry in entries
            if entry.enabled
            for chunk_index, chunk in enumerate(split_knowledge_chunks(entry.content))
        ]
        fingerprint = hashlib.sha256(
            "\n".join(
                f"{entry.id}:{chunk_index}:{text}" for entry, chunk_index, text in documents
            ).encode("utf-8")
        ).hexdigest()
        if not documents:
            client = self._milvus(1024)
            if client.has_collection(self.collection_name):
                client.delete(collection_name=self.collection_name, filter='doc_id != ""')
            self._fingerprint = fingerprint
            return client
        if fingerprint == self._fingerprint and self._client is not None:
            return self._client
        vectors = self._embed([text for _, _, text in documents])
        client = self._milvus(len(vectors[0]))
        if client.has_collection(self.collection_name):
            client.delete(collection_name=self.collection_name, filter='doc_id != ""')
        client.insert(
            collection_name=self.collection_name,
            data=[
                {
                    "doc_id": f"knowledge:{entry.id}:{chunk_index}",
                    "entry_id": entry.id,
                    "text": text,
                    "vector": vector,
                }
                for (entry, chunk_index, text), vector in zip(documents, vectors, strict=True)
            ],
        )
        self._fingerprint = fingerprint
        logger.info(
            "Milvus knowledge index refreshed collection=%s entries=%d dimensions=%d",
            self.collection_name,
            len(documents),
            len(vectors[0]),
        )
        return client

    def synchronize(self, entries: list[KnowledgeEntry]) -> dict[str, Any]:
        with self._lock:
            self._sync(entries)
            return {
                "collection": self.collection_name,
                "indexed_entries": len([entry for entry in entries if entry.enabled]),
                "dimensions": self._dimension,
                "vector_store": "milvus",
                "model": self.embedding_model,
            }

    def search(
        self, query: str, entries: list[KnowledgeEntry], limit: int = 8
    ) -> list[tuple[int, float]]:
        if not entries:
            return []
        with self._lock:
            client = self._sync(entries)
            query_vector = self._embed([query])[0]
            results = client.search(
                collection_name=self.collection_name,
                data=[query_vector],
                anns_field="vector",
                search_params={"metric_type": "COSINE"},
                limit=min(max(limit * 3, limit), len(entries) * 12),
                output_fields=["entry_id", "text"],
            )
            best_by_entry: dict[int, float] = {}
            for hit in results[0]:
                entry_id = int(hit["entity"]["entry_id"])
                score = float(hit["distance"])
                if score >= self.min_similarity:
                    best_by_entry[entry_id] = max(best_by_entry.get(entry_id, -1.0), score)
            return sorted(best_by_entry.items(), key=lambda item: item[1], reverse=True)[:limit]

    def invalidate(self) -> None:
        with self._lock:
            self._fingerprint = None

    def status(self) -> dict[str, Any]:
        ollama_status = "unavailable"
        model_available = False
        try:
            response = httpx.get(f"{self.ollama_base_url}/api/tags", timeout=2.0)
            response.raise_for_status()
            ollama_status = "ready"
            model_available = any(
                item.get("name", "").split(":", 1)[0] == self.embedding_model
                for item in response.json().get("models", [])
            )
        except Exception:
            logger.debug("Ollama health check failed", exc_info=True)
        with self._lock:
            milvus_status = "unavailable"
            status_client = self._client
            temporary_client = False
            try:
                if status_client is None:
                    from pymilvus import MilvusClient

                    status_client = MilvusClient(uri=self.uri, token=self.token or None)
                    temporary_client = True
                if status_client is not None:
                    milvus_status = (
                        "ready" if status_client.has_collection(self.collection_name) else "empty"
                    )
            except Exception:
                logger.debug("Milvus health check failed uri=%s", self.uri, exc_info=True)
            finally:
                if temporary_client and status_client is not None:
                    try:
                        status_client.close()
                    except Exception:
                        logger.debug("Temporary Milvus client close failed", exc_info=True)
        return {
            "provider": "ollama",
            "model": self.embedding_model,
            "model_available": model_available,
            "ollama_status": ollama_status,
            "vector_store": "milvus",
            "collection": self.collection_name,
            "milvus_status": milvus_status,
            "ready": ollama_status == "ready"
            and model_available
            and milvus_status == "ready",
        }


rag_store = LocalRAGStore()
