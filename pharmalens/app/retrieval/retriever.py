"""Hybrid retriever: dense (Qdrant) + sparse (BM25), merged with reciprocal rank fusion.

TODO(M2):
- dense_search: qdrant_client.AsyncQdrantClient.query_points with a payload filter on drug.
- sparse_search: rank_bm25.BM25Okapi over chunk texts (or Qdrant sparse vectors).
- rerank: cross-encoder (BAAI/bge-reranker-base) on the fused top 20, keep top_k.
"""

from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    id: str
    text: str
    drug: str
    section: str
    set_id: str
    score: float


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge several ranked id lists. Higher score is better."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    async def retrieve(self, question: str, top_k: int = 5, drugs: list[str] | None = None) -> list[RetrievedChunk]:
        raise NotImplementedError
