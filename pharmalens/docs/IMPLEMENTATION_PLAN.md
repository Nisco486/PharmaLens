# Implementation plan

Build in this order. Each milestone ends with something you can demo and commit. Commit small and often, using feature branches and pull request.

## Milestone 1: Ingestion and data (day 1–2)

- [ ] `app/ingestion/loader.py`: fetch labels from openFDA (`https://api.fda.gov/drug/label.json?search=openfda.generic_name:"metformin"&limit=5`). No API key needed for small volumes.
- [ ] Clean HTML and whitespace; keep each label section (indications, dosage, contraindications, warnings, boxed_warning, drug_interactions, adverse_reactions) separate.
- [ ] Create the PostgreSQL tables in `app/db/schema.sql`; store drugs, documents and chunks.
- [ ] Implement two chunking strategies in `chunking.py`: fixed-size with overlap, and section-aware recursive. Unit-test both.
- [ ] Ingest about 30 common drugs.

## Milestone 2: Answering engine (day 3–4)

- [ ] Embed chunks and upsert them into Qdrant with payload (drug, section, set_id).
- [ ] Implement `LLMClient` for OpenAI first, then Ollama, then Gemini.
- [ ] `/v1/ask`: retrieve top-k, build a context-injected prompt with few-shot examples, return an answer with citations.
- [ ] Add BM25 + dense hybrid retrieval and a reranker (`BAAI/bge-reranker-base` or a cross-encoder).
- [ ] Request validation, typed errors, timeouts, async endpoints.

## Milestone 3: Extraction and agent (day 5–6)

- [ ] `/v1/extract`: OpenAI tool calling or JSON mode into `LabelSummary`; retry when validation fails.
- [ ] LangGraph agent with tools `search_labels`, `extract_label`, `compare_drugs`; cap at 5 steps.
- [ ] Log every query, latency, token count and cache hit to the `query_logs` table.

## Milestone 4: Evaluation (day 7–8)

- [ ] Write 30–50 golden questions with reference answers in `eval/golden_set.jsonl`.
- [ ] Run RAGAS: faithfulness, answer relevancy, context precision, context recall.
- [ ] DeepEval tests for hallucination and for agent tool use (did it call the right tools?).
- [ ] Run at least three experiments (chunking strategy, hybrid vs dense, rerank on/off) and fill in the table in the README and `docs/EVALUATION.md`.

## Milestone 5: Performance and DevOps (day 9–10)

- [ ] Redis semantic cache: cosine similarity above 0.95 returns the cached answer. Measure the hit rate and latency saved.
- [ ] Langfuse tracing on all LLM calls.
- [ ] Dockerfile, Docker Compose, GitHub Actions running lint and tests on each push.
- [ ] Load test with `locust` (for example 50 concurrent users) and record p50/p95 latency.
- [ ] Optional: deploy to GCP Cloud Run.

## Finish

- [ ] README screenshots or a short GIF of Swagger UI
- [ ] Replace all TBD values with your real measured numbers
- [ ] Pin the repository on your GitHub profile

## Interview questions to prepare

- Why section-aware chunking? What chunk size won, and what did the metrics show?
- How does the semantic cache avoid returning wrong answers for similar but different questions?
- How do you stop the model from answering outside the retrieved context?
- What does faithfulness measure in RAGAS, and how is it computed?
- How would you scale this to 100k labels and 1,000 users? (async workers, batching embeddings, HNSW index settings, horizontal API replicas)
- How do you swap OpenAI for a local model without changing business logic?
