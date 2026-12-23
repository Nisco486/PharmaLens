# Evaluation log

Record every experiment here with the date, what changed, and the measured numbers.

## Setup

- Golden set: `eval/golden_set.jsonl` (target 30–50 questions)
- Metrics: RAGAS faithfulness, answer relevancy, context precision, context recall; DeepEval hallucination; agent tool-call correctness
- Judge model: gpt-4o-mini

## Experiments

| Date | Experiment | Faithfulness | Relevancy | Ctx precision | Ctx recall | p95 latency | Notes |
|---|---|---|---|---|---|---|---|
| | Baseline: fixed 512, dense only | | | | | | |
| | Section-aware chunks | | | | | | |
| | + BM25 hybrid (RRF) | | | | | | |
| | + cross-encoder rerank | | | | | | |
| | + semantic cache | | | | | | |

## Findings

(Write 3–5 bullets on what worked and why.)
