"""Semantic caching backed by Redis with an in-memory fallback."""

from __future__ import annotations

import json
import logging
import math
import uuid
from typing import Any

from .config import CACHE_SIMILARITY_THRESHOLD, CACHE_TTL_SECONDS, REDIS_URL

logger = logging.getLogger(__name__)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class SemanticCache:
    """Cache QA responses keyed by question embedding and metadata filters."""

    KEY_PREFIX = "qa_semantic_cache:"

    def __init__(
        self,
        redis_url: str = REDIS_URL,
        redis_client: Any = None,
        similarity_threshold: float = CACHE_SIMILARITY_THRESHOLD,
        ttl_seconds: int = CACHE_TTL_SECONDS,
        use_redis: bool = True,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self._memory: dict[str, str] = {}
        self.redis = None

        if redis_client is not None:
            self.redis = redis_client
        elif use_redis:
            try:
                import redis

                client = redis.Redis.from_url(redis_url, decode_responses=True)
                client.ping()
                self.redis = client
            except Exception as exc:
                logger.info("Redis unavailable (%s); using in-memory semantic cache fallback.", exc)

    @property
    def backend(self) -> str:
        return "redis" if self.redis is not None else "memory"

    @staticmethod
    def _scope_key(company_name: str | None, fiscal_year: str | None) -> str:
        return f"{company_name or '*'}|{fiscal_year or '*'}"

    def _iter_entries(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        if self.redis is not None:
            keys = list(self.redis.scan_iter(match=f"{self.KEY_PREFIX}*"))
            if not keys:
                return []
            raw_values = self.redis.mget(keys)
            for raw in raw_values:
                if raw:
                    try:
                        entries.append(json.loads(raw))
                    except json.JSONDecodeError:
                        continue
            return entries

        for raw in self._memory.values():
            try:
                entries.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return entries

    def lookup(
        self,
        query_embedding: list[float],
        company_name: str | None = None,
        fiscal_year: str | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any] | None:
        """Return the closest cached response above the similarity threshold, or None."""
        min_sim = self.similarity_threshold if threshold is None else threshold
        scope = self._scope_key(company_name, fiscal_year)

        best_entry: dict[str, Any] | None = None
        best_sim = -1.0
        for entry in self._iter_entries():
            if entry.get("scope") != scope:
                continue
            sim = cosine_similarity(query_embedding, entry.get("embedding", []))
            if sim >= min_sim and sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is None:
            return None

        response = dict(best_entry["response"])
        response["cache_hit"] = True
        response["cache_backend"] = self.backend
        response["cache_similarity"] = round(float(best_sim), 4)
        response["cached_query"] = best_entry.get("query", "")
        return response

    def store(
        self,
        query: str,
        query_embedding: list[float],
        response: dict[str, Any],
        company_name: str | None = None,
        fiscal_year: str | None = None,
    ) -> str:
        """Persist a validated QA response and its query embedding in the cache."""
        key = f"{self.KEY_PREFIX}{uuid.uuid4().hex}"
        payload = json.dumps(
            {
                "query": query,
                "scope": self._scope_key(company_name, fiscal_year),
                "embedding": list(query_embedding),
                "response": response,
            },
            ensure_ascii=False,
        )
        if self.redis is not None:
            if self.ttl_seconds and self.ttl_seconds > 0:
                self.redis.setex(key, self.ttl_seconds, payload)
            else:
                self.redis.set(key, payload)
        else:
            self._memory[key] = payload
        return key

    def clear(self) -> int:
        """Remove all cached QA entries and return the number removed."""
        if self.redis is not None:
            keys = list(self.redis.scan_iter(match=f"{self.KEY_PREFIX}*"))
            if keys:
                return int(self.redis.delete(*keys))
            return 0
        count = len(self._memory)
        self._memory.clear()
        return count
