"""Run RAGAS over the golden set.

Usage: python -m eval.run_ragas --dataset eval/golden_set.jsonl

TODO(M4):
1. For each row, call the /v1/ask pipeline (import answer_question directly) and
   collect: user_input, response, retrieved_contexts, reference.
2. Build ragas.EvaluationDataset.from_list(rows).
3. ragas.evaluate(dataset, metrics=[Faithfulness(), ResponseRelevancy(),
   LLMContextPrecisionWithReference(), LLMContextRecall()]).
4. Save results to eval/results/<experiment>.csv and add a row to docs/EVALUATION.md.
Golden-set reference answers are short paraphrases; check each one against the
current FDA label before using it.
"""

import argparse
import json


def load(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval/golden_set.jsonl")
    parser.add_argument("--experiment", default="baseline")
    args = parser.parse_args()
    rows = load(args.dataset)
    print(f"Loaded {len(rows)} questions for experiment '{args.experiment}'")
    raise SystemExit("TODO(M4): implement the RAGAS run")
