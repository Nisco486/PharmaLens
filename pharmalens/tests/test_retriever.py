import pytest
from qdrant_client import AsyncQdrantClient

from app.llm.base import LLMClient
from app.retrieval.models import StoredChunk
from app.retrieval.retriever import HybridRetriever
from app.retrieval.vector_store import index_chunks
from app.services.answer import cited_numbers
from app.services.prompts import remove_label_references

WORDS = ["kidney", "bleeding", "pregnancy"]


class FakeLLM(LLMClient):
    """Its 'embedding' only counts three words, so results are predictable."""

    async def complete(self, messages, temperature=0.0):
        raise NotImplementedError

    async def structured(self, messages, schema):
        raise NotImplementedError

    async def embed(self, texts):
        return [[t.lower().count(w) + 0.01 for w in WORDS] for t in texts]


def make_chunk(number: int, text: str, drug: str) -> StoredChunk:
    return StoredChunk(f"00000000-0000-0000-0000-{number:012d}", text, drug, "warnings", f"set-{number}")


CHUNKS = [
    make_chunk(1, "Do not use in severe kidney disease.", "metformin"),
    make_chunk(2, "Do not use in severe kidney disease.", "metformin"),  # same text, another maker
    make_chunk(3, "Can cause major or fatal bleeding.", "warfarin"),
    make_chunk(4, "Avoid during pregnancy.", "lisinopril"),
]


async def make_retriever() -> HybridRetriever:
    client = AsyncQdrantClient(":memory:")  # a temporary Qdrant, no Docker needed
    await index_chunks(client, "test", FakeLLM(), CHUNKS, batch_size=3)
    return HybridRetriever(client, "test", FakeLLM(), CHUNKS)


@pytest.mark.asyncio
async def test_finds_the_relevant_chunk_first():
    results = await (await make_retriever()).retrieve("Which drug causes bleeding?", top_k=2)
    assert results[0].drug == "warfarin"


@pytest.mark.asyncio
async def test_drops_near_duplicates():
    results = await (await make_retriever()).retrieve("kidney disease", top_k=4)
    texts = [r.text for r in results]
    assert len(texts) == len(set(texts))


@pytest.mark.asyncio
async def test_drug_filter_ignores_case():
    results = await (await make_retriever()).retrieve("bleeding", top_k=4, drugs=["Metformin"])
    assert {r.drug for r in results} == {"metformin"}


def test_cited_numbers():
    assert cited_numbers("Avoid in kidney disease [1]. See also [2, 3].") == {1, 2, 3}
    assert cited_numbers("The provided labels do not cover this.") == set()


@pytest.mark.asyncio
async def test_prefers_the_section_named_in_the_question():
    def chunk(number: int, section: str, text: str) -> StoredChunk:
        return StoredChunk(f"00000000-0000-0000-0000-{number:012d}", text, "metformin", section, "set-1")

    chunks = [
        chunk(1, "warnings_and_cautions", "Kidney kidney kidney: see contraindications. Metformin contraindications."),
        chunk(2, "adverse_reactions", "Kidney kidney effects, see contraindications of metformin."),
        chunk(3, "contraindications", "Severe kidney impairment."),
    ]
    client = AsyncQdrantClient(":memory:")
    await index_chunks(client, "test", FakeLLM(), chunks)
    results = await HybridRetriever(client, "test", FakeLLM(), chunks).retrieve("contraindications of metformin", top_k=3)
    assert results[0].section == "contraindications"


@pytest.mark.asyncio
async def test_only_searches_the_drug_named_in_the_question():
    results = await (await make_retriever()).retrieve("Does Warfarin affect the kidney?", top_k=4)
    assert {r.drug for r in results} == {"warfarin"}


def test_remove_label_references():
    text = "Severe renal impairment (eGFR below 30) ( 4) Lactic Acidosis. ( 5.1, 5.2 ) [see Warnings (5.1) ] Take (850 mg)."
    assert remove_label_references(text) == "Severe renal impairment (eGFR below 30) Lactic Acidosis. Take (850 mg)."
