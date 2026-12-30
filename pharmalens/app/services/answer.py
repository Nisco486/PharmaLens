import re
import time

from app.llm.base import LLMClient
from app.retrieval.retriever import HybridRetriever
from app.schemas import AskRequest, AskResponse, Citation
from app.services.prompts import ANSWER_SYSTEM, FEW_SHOT, build_context


def cited_numbers(answer: str) -> set[int]:
    """Find the passage numbers used in an answer: '[1] ... [2, 3]' -> {1, 2, 3}."""
    numbers: set[int] = set()
    for group in re.findall(r"\[([\d,\s]+)\]", answer):
        numbers.update(int(n) for n in re.findall(r"\d+", group))
    return numbers


async def answer_question(req: AskRequest, llm: LLMClient, retriever: HybridRetriever) -> AskResponse:
    start = time.perf_counter()
    # TODO(M5): check SemanticCache before retrieval
    chunks = await retriever.retrieve(req.question, top_k=req.top_k, drugs=req.drugs)
    if not chunks:
        return AskResponse(
            answer="The provided labels do not cover this.",
            citations=[],
            latency_ms=int((time.perf_counter() - start) * 1000),
        )

    messages = [
        {"role": "system", "content": ANSWER_SYSTEM},
        *FEW_SHOT,
        {"role": "user", "content": f"Context:\n{build_context(chunks)}\n\nQuestion: {req.question}"},
    ]
    result = await llm.complete(messages)
    used = cited_numbers(result.text)
    citations = [
        Citation(id=i, drug=c.drug, section=c.section, set_id=c.set_id, snippet=c.text[:200])
        for i, c in enumerate(chunks, start=1)
        if i in used
    ]
    # TODO(M3): log to query_logs; (M5): store in cache
    return AskResponse(
        answer=result.text,
        citations=citations,
        latency_ms=int((time.perf_counter() - start) * 1000),
    )
