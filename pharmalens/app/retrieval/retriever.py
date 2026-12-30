"""Hybrid search: by meaning (Qdrant) plus by keyword (BM25), merged into one ranking."""

import re

from qdrant_client import AsyncQdrantClient
from rank_bm25 import BM25Okapi

from app.llm.base import LLMClient
from app.retrieval.models import RetrievedChunk, StoredChunk
from app.retrieval.vector_store import dense_search

# If a question uses one of these words, prefer chunks from the matching label sections.
SECTION_WORDS = {
    "contraindi": ["contraindications", "do_not_use"],
    "boxed warning": ["boxed_warning"],
    "side effect": ["adverse_reactions"],
    "adverse": ["adverse_reactions"],
    "interact": ["drug_interactions", "ask_doctor_or_pharmacist"],
    "dose": ["dosage_and_administration"],
    "dosage": ["dosage_and_administration"],
}


def sections_in(question: str) -> set[str]:
    """'What are the contraindications of X?' -> {'contraindications', 'do_not_use'}"""
    lowered = question.lower()
    return {section for word, sections in SECTION_WORDS.items() if word in lowered for section in sections}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge several ranked id lists. Higher score is better."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


def is_near_duplicate(text: str, chosen: list[RetrievedChunk], threshold: float = 0.8) -> bool:
    """True if `text` shares most of its words with a chunk we already picked."""
    words = set(tokenize(text))
    for other in chosen:
        other_words = set(tokenize(other.text))
        union = words | other_words
        if union and len(words & other_words) / len(union) >= threshold:
            return True
    return False


class HybridRetriever:
    def __init__(self, client: AsyncQdrantClient, collection: str, llm: LLMClient, chunks: list[StoredChunk]):
        self._client = client
        self._collection = collection
        self._llm = llm
        self._chunks = chunks
        self._by_id = {c.id: c for c in chunks}
        self._drug_names = {c.drug for c in chunks}
        self._bm25 = BM25Okapi([tokenize(c.search_text()) for c in chunks]) if chunks else None

    def keyword_search(self, question: str, limit: int, drugs: list[str] | None) -> list[str]:
        """Return the ids of the chunks that best match the question's words, best first."""
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(question))
        ranked = sorted(zip(self._chunks, scores), key=lambda pair: pair[1], reverse=True)
        return [c.id for c, score in ranked if score > 0 and (not drugs or c.drug in drugs)][:limit]

    async def retrieve(self, question: str, top_k: int = 5, drugs: list[str] | None = None) -> list[RetrievedChunk]:
        if not drugs:  # no filter given: use the drugs named in the question, if any
            drugs = [name for name in self._drug_names if name in question.lower()]
        drugs = [d.lower().strip() for d in drugs] or None
        candidates = max(50, top_k * 10)  # look at many, because near-duplicates are dropped below
        dense = await dense_search(self._client, self._collection, self._llm, question, candidates, drugs)
        sparse = self.keyword_search(question, candidates, drugs)

        rankings = [dense, sparse]
        wanted = sections_in(question)
        if wanted:  # a third ranking: only the chunks from the section the question asks about
            merged = [chunk_id for chunk_id, _ in reciprocal_rank_fusion(rankings)]
            rankings.append([i for i in merged if i in self._by_id and self._by_id[i].section in wanted])

        chosen: list[RetrievedChunk] = []
        for chunk_id, score in reciprocal_rank_fusion(rankings):
            chunk = self._by_id.get(chunk_id)
            if chunk is None or is_near_duplicate(chunk.text, chosen):
                continue
            chosen.append(RetrievedChunk(**vars(chunk), score=score))
            if len(chosen) == top_k:
                break
        return chosen
