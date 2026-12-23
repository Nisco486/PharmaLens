"""Redis semantic cache.

Stores (question embedding, answer) pairs. A new question whose embedding has
cosine similarity >= threshold with a cached one returns the cached answer.

TODO(M5):
- Use Redis vector search (RediSearch HNSW index) or, for a first version,
  keep the last N embeddings and compare in Python.
- Include the drug filter and prompt version in the cache key so a changed
  prompt or filter never returns a stale answer.
- Set a TTL so answers refresh when labels are re-ingested.
- Record hit rate in query_logs.
"""

import math


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class SemanticCache:
    def __init__(self, redis_url: str, threshold: float = 0.95):
        self.redis_url = redis_url
        self.threshold = threshold

    async def get(self, embedding: list[float]) -> dict | None:
        raise NotImplementedError

    async def set(self, embedding: list[float], response: dict, ttl_s: int = 86400) -> None:
        raise NotImplementedError
