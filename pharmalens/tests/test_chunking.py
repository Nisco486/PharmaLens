import pytest

from app.ingestion.chunking import fixed_size_chunks, section_recursive_chunks
from app.retrieval.retriever import reciprocal_rank_fusion


def test_fixed_size_overlap():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = fixed_size_chunks(text, "warnings", size=40, overlap=10)
    assert len(chunks) == 4
    assert chunks[1].text.split()[0] == "w30"


def test_fixed_size_rejects_bad_overlap():
    with pytest.raises(ValueError):
        fixed_size_chunks("a b c", "x", size=5, overlap=5)


def test_section_recursive_keeps_sentences_whole():
    text = "First sentence here. Second one too.\n\nNew paragraph."
    chunks = section_recursive_chunks(text, "contraindications", size=6)
    assert all(c.text.endswith((".", ";")) for c in chunks)
    assert all(c.section == "contraindications" for c in chunks)


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert {fused[0][0], fused[1][0]} == {"a", "b"}
