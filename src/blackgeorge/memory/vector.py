import hashlib
import json
import logging
import re
from typing import Any, cast

try:
    import chromadb
    import numpy as np
    from chromadb.api.types import Documents, Embeddable, EmbeddingFunction, Embeddings, Metadatas
    from chromadb.config import DEFAULT_DATABASE, DEFAULT_TENANT
    from chromadb.errors import NotFoundError
    from numpy.typing import NDArray
except ModuleNotFoundError as exc:
    raise ImportError(
        "VectorMemoryStore requires the vector extra: uv add 'blackgeorge[vector]'"
    ) from exc

from blackgeorge.memory.base import MemoryScope, MemoryStore
from blackgeorge.utils import to_json_value, utc_now

logger = logging.getLogger(__name__)
DEFAULT_CHUNK_SIZE = 8000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_EMBEDDING_DIMENSIONS = 256
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _where(scope: MemoryScope, key: str | None = None) -> Any:
    if key is None:
        return {"scope": {"$eq": scope}}
    return {"$and": [{"scope": {"$eq": scope}}, {"key": {"$eq": key}}]}


def _chunk_text(
    text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_CHUNK_OVERLAP
) -> list[str]:
    if chunk_size <= 0 or len(text) <= chunk_size:
        return [text]
    step = chunk_size - min(max(overlap, 0), chunk_size - 1)
    chunks: list[str] = []
    for start in range(0, len(text), step):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
    return chunks


class DeterministicEmbeddingFunction(EmbeddingFunction[Embeddable]):
    def __init__(self, dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS) -> None:
        self._dimensions = max(int(dimensions), 1)

    def __call__(self, input: Embeddable) -> Embeddings:
        if not input:
            return []
        if isinstance(input[0], str):
            return [self._embed_document(doc) for doc in cast(Documents, input)]
        raise TypeError("DeterministicEmbeddingFunction only supports text documents")

    @staticmethod
    def name() -> str:
        return "blackgeorge_deterministic_embedding"

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "DeterministicEmbeddingFunction":
        return DeterministicEmbeddingFunction(
            _safe_int(config.get("dimensions"), DEFAULT_EMBEDDING_DIMENSIONS)
        )

    def get_config(self) -> dict[str, Any]:
        return {"dimensions": self._dimensions}

    def _embed_document(self, document: str) -> NDArray[np.float32]:
        vector = np.zeros(self._dimensions, dtype=np.float32)
        for token in TOKEN_PATTERN.findall(document.lower()) or [document.lower()]:
            hashed = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
            vector[hashed % self._dimensions] += 1.0 if ((hashed >> 1) & 1) == 0 else -1.0
        magnitude = float(np.linalg.norm(vector))
        if magnitude == 0.0:
            vector[0] = 1.0
            return vector
        return vector / magnitude


def _embedding_from_collection(collection: Any) -> DeterministicEmbeddingFunction | None:
    cfg = getattr(getattr(collection, "_model", None), "configuration_json", None)
    ef = cfg.get("embedding_function") if isinstance(cfg, dict) else None
    if isinstance(ef, dict) and ef.get("name") == DeterministicEmbeddingFunction.name():
        raw = ef.get("config")
        return DeterministicEmbeddingFunction.build_from_config(
            raw if isinstance(raw, dict) else {}
        )
    return None


class VectorMemoryStore(MemoryStore):
    def __init__(
        self,
        path: str,
        collection_name: str = "memories",
        tenant: str = DEFAULT_TENANT,
        database: str = DEFAULT_DATABASE,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        embedding_function: EmbeddingFunction[Embeddable] | None = None,
    ) -> None:
        self._path = path
        self._collection_name = collection_name
        self._embedding_function = embedding_function
        self._client = chromadb.PersistentClient(path=path, tenant=tenant, database=database)
        self._chunk_size = max(chunk_size, 1)
        self._chunk_overlap = min(max(chunk_overlap, 0), self._chunk_size - 1)
        try:
            existing = self._client.get_collection(name=collection_name)
            if self._embedding_function is None:
                self._embedding_function = _embedding_from_collection(existing)
            self._collection = (
                existing
                if self._embedding_function is None
                else self._client.get_collection(
                    name=collection_name, embedding_function=self._embedding_function
                )
            )
        except NotFoundError:
            self._embedding_function = self._embedding_function or DeterministicEmbeddingFunction()
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=self._embedding_function,
            )

    def _resolve_chunk_config(self, metadata: dict[str, Any]) -> tuple[int, int]:
        size = _safe_int(metadata.get("chunk_size"), self._chunk_size)
        if size <= 0:
            size = self._chunk_size
        overlap = max(_safe_int(metadata.get("chunk_overlap"), self._chunk_overlap), 0)
        return size, min(overlap, size - 1)

    def write(self, key: str, value: Any, scope: MemoryScope) -> None:
        text, vtype = (
            (value, "str")
            if isinstance(value, str)
            else (json.dumps(to_json_value(value), ensure_ascii=True, default=str), "json")
        )
        chunks = _chunk_text(text, self._chunk_size, self._chunk_overlap)
        now = utc_now().isoformat()
        existing_ids = set(self._collection.get(where=_where(scope, key), include=[])["ids"] or ())
        ids = [
            hashlib.blake2b(
                json.dumps([scope, key, i], ensure_ascii=True).encode(), digest_size=16
            ).hexdigest()
            for i in range(len(chunks))
        ]
        metadatas: Metadatas = [
            {
                "scope": scope,
                "key": key,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "chunk_size": self._chunk_size,
                "chunk_overlap": self._chunk_overlap,
                "value_type": vtype,
                "created_at": now,
            }
            for i in range(len(chunks))
        ]
        self._collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
        if stale := list(existing_ids - set(ids)):
            self._collection.delete(ids=stale)

    def read(self, key: str, scope: MemoryScope) -> Any | None:
        res = self._collection.get(where=_where(scope, key), include=["documents", "metadatas"])
        if not res["ids"]:
            return None
        pairs = sorted(
            [
                (dict(m), str(d))
                for m, d in zip(res["metadatas"] or (), res["documents"] or (), strict=False)
            ],
            key=lambda x: _safe_int(x[0].get("chunk_index"), 0),
        )
        meta = pairs[0][0] if pairs else {}
        _, overlap = self._resolve_chunk_config(meta)
        full_text = "".join(doc if i == 0 else doc[overlap:] for i, (_, doc) in enumerate(pairs))
        if meta.get("value_type") == "str":
            return full_text
        try:
            return json.loads(full_text)
        except json.JSONDecodeError:
            return full_text

    def search(self, query: str, scope: MemoryScope, top_k: int = 5) -> list[tuple[str, Any]]:
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if top_k == 0:
            return []
        scope_count = len(self._collection.get(where=_where(scope), include=[])["ids"] or ())
        if scope_count == 0:
            return []
        res = self._collection.query(
            query_texts=[query],
            where=_where(scope),
            n_results=min(scope_count, top_k * 4),
            include=["metadatas"],
        )
        if not res["ids"] or not res["ids"][0]:
            return []
        seen: set[str] = set()
        matches: list[tuple[str, Any]] = []
        metadatas = res["metadatas"][0] if res["metadatas"] else []
        for i, doc_id in enumerate(res["ids"][0]):
            key = str(dict(metadatas[i]).get("key", doc_id) if i < len(metadatas) else doc_id)
            if key in seen:
                continue
            seen.add(key)
            if (val := self.read(key, scope)) is not None:
                matches.append((key, val))
                if len(matches) >= top_k:
                    break
        return matches

    def reset(self, scope: MemoryScope) -> None:
        try:
            self._collection.delete(where=_where(scope))
        except Exception as exc:
            logger.debug("Failed to reset memory scope %s: %s", scope, exc)
