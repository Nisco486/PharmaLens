# PharmaLens

**A GenAI answering and extraction engine for FDA drug labels.**

PharmaLens lets pharma analysts, medical-affairs teams and pharmacists ask plain-English questions about drug labels and get grounded answers with citations. It can also pull structured fields (indications, dosage, contraindications, boxed warnings, interactions) out of a label as validated JSON.

It is built as a production-style service: an async FastAPI backend, a provider-agnostic LLM layer, a vector database, a Redis semantic cache, an agentic workflow with tool calling, and an evaluation suite that measures retrieval and answer quality.

> Status: in active development. See [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) for milestones.

---

## Features

| Feature | What it does |
|---|---|
| **Answering engine** | `POST /v1/ask`: hybrid retrieval over label chunks, then an answer with inline citations to label sections |
| **Extraction component** | `POST /v1/extract`: function/tool calling returns a Pydantic-validated `LabelSummary` JSON |
| **Comparison agent** | `POST /v1/agent`: LangGraph agent that plans, calls tools (search, extract, compare), and writes a comparison of two or more drugs |
| **Provider-agnostic LLMs** | One `LLMClient` interface; switch between OpenAI, Gemini and local Ollama (Llama/Mistral) with one env variable |
| **Semantic cache** | Redis cache keyed on query embeddings; near-duplicate questions skip the LLM call |
| **Evaluation** | RAGAS (faithfulness, answer relevancy, context precision/recall) and DeepEval tests on a golden question set, plus LLM-as-a-judge |
| **Observability** | Langfuse traces for every request: prompts, tokens, latency, cost |
| **Async ingestion** | Background queue ingests labels from the public openFDA API without blocking the API |

## Architecture

```text
              openFDA drug label API
                       │
                       ▼
   Ingestion worker (async queue) ──► PostgreSQL (drugs, documents, chunks, query logs)
     clean → section-aware chunking
                       │
                       ▼
            Embeddings ──► Qdrant vector DB
                       │
Client ──► FastAPI (validation, error handling, async)
              │
              ├── Redis semantic cache (hit → return)
              ├── /ask     → retriever (dense + BM25 hybrid, rerank) → LLM → cited answer
              ├── /extract → LLM tool calling → Pydantic LabelSummary
              └── /agent   → LangGraph: plan → tools → compare → answer
              │
              ▼
     LLMClient (OpenAI | Gemini | Ollama)    Langfuse tracing
```

## Tech stack

- **Language:** Python 3.11
- **API:** FastAPI, Pydantic v2, Uvicorn
- **GenAI:** OpenAI API (default), Gemini, Ollama; LangChain, LangGraph
- **Retrieval:** Qdrant, OpenAI `text-embedding-3-small` or `BAAI/bge-small-en-v1.5`, BM25 hybrid search
- **Data:** PostgreSQL (SQL schema with joins and indexes), Redis
- **Evaluation:** RAGAS, DeepEval, LLM-as-a-judge
- **DevOps:** Docker, Docker Compose, GitHub Actions CI, pytest; optional GCP Cloud Run deployment
- **Observability:** Langfuse

## Quick start

```bash
git clone https://github.com/Nisco486/PharmaLens.git
cd PharmaLens
cp .env.example .env            # add OPENAI_API_KEY (or set LLM_PROVIDER=ollama)
docker compose up -d qdrant redis postgres
pip install -r requirements.txt
python -m scripts.ingest --drugs metformin atorvastatin warfarin --limit 50
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for the Swagger UI.

### Example

```bash
curl -X POST localhost:8000/v1/ask -H "Content-Type: application/json" \
  -d '{"question": "What are the contraindications of metformin?", "top_k": 5}'
```

```json
{
  "answer": "Metformin is contraindicated in severe renal impairment (eGFR below 30) ... [1]",
  "citations": [{"id": 1, "drug": "metformin", "section": "contraindications", "set_id": "..."}],
  "cached": false,
  "latency_ms": 840
}
```

## Evaluation

```bash
python -m eval.run_ragas --dataset eval/golden_set.jsonl
pytest eval/test_deepeval.py
```

Results go in [docs/EVALUATION.md](docs/EVALUATION.md). Each experiment (chunk size, chunking strategy, hybrid vs dense retrieval, reranking, model choice) is recorded with its metrics.

| Experiment | Faithfulness | Answer relevancy | Context precision | p95 latency |
|---|---|---|---|---|
| Baseline (fixed 512-token chunks, dense) | TBD | TBD | TBD | TBD |
| Section-aware chunks + hybrid + rerank | TBD | TBD | TBD | TBD |
| + semantic cache (repeat queries) | TBD | TBD | TBD | TBD |

## Project layout

```text
app/
  main.py            FastAPI app, routes, error handlers
  config.py          settings from environment
  schemas.py         request/response and extraction models
  llm/               provider-agnostic LLM layer
  ingestion/         openFDA loader, cleaning, chunking strategies
  retrieval/         vector store, hybrid retriever, semantic cache
  services/          answering and extraction logic, prompts
  agents/            LangGraph comparison agent and tools
  db/schema.sql      PostgreSQL schema
scripts/ingest.py    ingestion entry point
eval/                golden set, RAGAS and DeepEval runners
tests/               unit and API tests
```

## Disclaimer

PharmaLens is a portfolio project for information retrieval research. It is not medical advice. Answers come from public FDA label text and may be incomplete.

## License

MIT
