from functools import lru_cache

import psycopg
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from qdrant_client import AsyncQdrantClient

from app.config import get_settings
from app.db.repository import fetch_chunks
from app.llm.base import LLMClient, LLMError
from app.llm.factory import get_llm
from app.retrieval.retriever import HybridRetriever
from app.schemas import (
    AgentRequest,
    AgentResponse,
    AskRequest,
    AskResponse,
    ErrorResponse,
    ExtractRequest,
    LabelSummary,
)
from app.services.answer import answer_question

app = FastAPI(
    title="PharmaLens",
    version="0.1.0",
    description="GenAI answering and extraction engine for FDA drug labels",
)


@lru_cache  # build it once, on the first question, then reuse it
def get_retriever() -> HybridRetriever:
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        chunks = fetch_chunks(conn)
    client = AsyncQdrantClient(url=settings.qdrant_url)
    return HybridRetriever(client, settings.qdrant_collection, get_llm(), chunks)


@app.exception_handler(LLMError)
async def llm_error_handler(_: Request, exc: LLMError):
    status = 503 if exc.retryable else 502
    return JSONResponse(status_code=status, content=ErrorResponse(error="llm_error", detail=str(exc)).model_dump())


@app.exception_handler(NotImplementedError)
async def not_implemented_handler(_: Request, exc: NotImplementedError):
    return JSONResponse(status_code=501, content=ErrorResponse(error="not_implemented", detail=str(exc)).model_dump())


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/ask", response_model=AskResponse, responses={502: {"model": ErrorResponse}})
async def ask(
    req: AskRequest,
    llm: LLMClient = Depends(get_llm),
    retriever: HybridRetriever = Depends(get_retriever),
):
    return await answer_question(req, llm, retriever)


@app.post("/v1/extract", response_model=LabelSummary)
async def extract(req: ExtractRequest):
    # TODO(M3): load sections for req.drug, call llm.structured(messages, LabelSummary)
    raise NotImplementedError("Extraction is planned for milestone 3")


@app.post("/v1/agent", response_model=AgentResponse)
async def agent(req: AgentRequest):
    # TODO(M3): run the LangGraph agent from app.agents.graph
    raise NotImplementedError("Agent is planned for milestone 3")
