import time
from functools import lru_cache

import psycopg
from fastapi import BackgroundTasks, Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from qdrant_client import AsyncQdrantClient

from app.agents.graph import run_agent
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
    ExtractResponse,
)
from app.services.answer import answer_question
from app.services.extract import LabelNotFound, load_label, summarize_label
from app.services.query_log import save_query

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


def get_label_loader():
    return load_label


def get_query_logger():
    return save_query


@app.exception_handler(LabelNotFound)
async def label_not_found_handler(_: Request, exc: LabelNotFound):
    return JSONResponse(status_code=404, content=ErrorResponse(error="label_not_found", detail=str(exc)).model_dump())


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
    background: BackgroundTasks,
    llm: LLMClient = Depends(get_llm),
    retriever: HybridRetriever = Depends(get_retriever),
    log_query=Depends(get_query_logger),
):
    response = await answer_question(req, llm, retriever)
    background.add_task(log_query, "ask", req.question, response.latency_ms)
    return response


@app.post("/v1/extract", response_model=ExtractResponse, responses={404: {"model": ErrorResponse}})
async def extract(
    req: ExtractRequest,
    background: BackgroundTasks,
    llm: LLMClient = Depends(get_llm),
    label_loader=Depends(get_label_loader),
    log_query=Depends(get_query_logger),
):
    response = await summarize_label(req.drug, llm, label_loader)
    background.add_task(log_query, "extract", req.drug, response.latency_ms)
    return response


@app.post("/v1/agent", response_model=AgentResponse)
async def agent(
    req: AgentRequest,
    background: BackgroundTasks,
    llm: LLMClient = Depends(get_llm),
    retriever: HybridRetriever = Depends(get_retriever),
    label_loader=Depends(get_label_loader),
    log_query=Depends(get_query_logger),
):
    start = time.perf_counter()
    answer, steps = await run_agent(req.task, llm, retriever, label_loader)
    latency_ms = int((time.perf_counter() - start) * 1000)
    background.add_task(log_query, "agent", req.task, latency_ms)
    return AgentResponse(answer=answer, steps=steps, latency_ms=latency_ms)