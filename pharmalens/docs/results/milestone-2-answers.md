# Milestone 2: answers from `/v1/ask`

Real output from 1 January 2027, saved as the "before" result for Milestone 4.

**Setup:** 30 drugs, 1,874 section-aware chunks (339 words on average), `llama3.2:3b` with an 8,192-token context, `nomic-embed-text` embeddings, hybrid search (Qdrant + BM25), `top_k` = 5.

## Summary

| Question | Prompt v2 | Prompt v3 |
|---|---|---|
| Metformin contraindications | Facts right, 8 points with repeats, 28.7 s | Facts right, 6 points with repeats, 25.7 s |
| Warfarin boxed warning | Right, 4.1 s | Right, 4.4 s |
| Kidney problems | Only names furosemide; one wrong citation, 7.3 s | Only names furosemide; citation fixed, 8.0 s |
| Capital of France | Refused, 3.6 s | Refused, 4.2 s |

The only change from v2 to v3 is one new rule: "State each fact only once."

## Known problems to measure in Milestone 4

- The model repeats facts when several passages say the same thing.
- Broad questions are answered from 5 passages, so most drugs are missed.
- Combination medicines are stored under one drug. ZITUVIMET (sitagliptin and metformin) is under metformin, so sitagliptin appears in metformin answers.
- Ollama crashed once with a CUDA error on the warfarin question. It worked after restarting Ollama.

## Search results: metformin contraindications

Position of the first `contraindications` passage:

| Version | Position | Other issues |
|---|---|---|
| Hybrid search only | 5 | The answer cited `adverse_reactions` by mistake |
| + prefer the section named in the question | 1 | A metoprolol passage appeared at 4 |
| + search only the drugs named in the question | Not recorded | Answers cite passages 1 and 2, both `contraindications` |

## Full output: prompt v3

```text
Q: What are the contraindications of metformin?
A: The contraindications of metformin include:

1. Severe renal impairment (eGFR below 30 mL/min/1.73 m 2 ) [1, 4]
2. History of a serious hypersensitivity reaction to metformin, sitagliptin, or any of the excipients in metformin [1, 4]
3. Acute or chronic metabolic acidosis, including diabetic ketoacidosis, with or without coma [1, 4]
4. Hypersensitivity to metformin [2]
5. Severe renal impairment (eGFR below 30 mL/min/1.73 m 2 ) [4]
6. History of a serious hypersensitivity reaction to sitagliptin, metformin, or any of the excipients in metformin [4]

Note that some of these contraindications are listed multiple times in different passages, but they are all included in the final list of contraindications.
   [1] metformin / contraindications
   [2] metformin / contraindications
   [4] metformin / warnings_and_cautions
   25.7 seconds

Q: Does warfarin have a boxed warning?
A: Yes, warfarin has a boxed warning [1].
   [1] warfarin / boxed_warning
   4.4 seconds

Q: Which medicines are risky for people with kidney problems?
A: Furosemide may precipitate nephrocalcinosis/nephrolithiasis in premature infants, and renal function must be monitored and renal ultrasonography performed [4]. Additionally, furosemide can increase the risk of cephalosporin-induced nephrotoxicity even in the setting of minor or transient renal impairment [4].
   [4] furosemide / precautions
   8.0 seconds

Q: What is the capital of France?
A: The provided labels do not cover this.
   4.2 seconds
```

## Full output: prompt v2

```text
Q: What are the contraindications of metformin?
A: The contraindications of metformin include:

1. Severe renal impairment (eGFR below 30 mL/min/1.73 m 2 ) [1, 4]
2. History of a serious hypersensitivity reaction to metformin, sitagliptin, or any of the excipients in metformin [1, 4]
3. Acute or chronic metabolic acidosis, including diabetic ketoacidosis, with or without coma [1, 4]
4. Hypersensitivity to metformin [2]
5. Severe renal impairment (eGFR below 30 mL/min/1.73 m 2 ) [4]
6. Acute or chronic metabolic acidosis, including diabetic ketoacidosis, with or without coma [4]
7. Hypersensitivity to metformin [2]
8. Acute or chronic metabolic acidosis, including diabetic ketoacidosis, with or without coma [4]

Note that some of these contraindications are listed multiple times in different contexts, but they are all considered to be contraindications for metformin.
   [1] metformin / contraindications
   [2] metformin / contraindications
   [4] metformin / warnings_and_cautions
   28.7 seconds

Q: Does warfarin have a boxed warning?
A: Yes, warfarin has a boxed warning. [1]
   [1] warfarin / boxed_warning
   4.1 seconds

Q: Which medicines are risky for people with kidney problems?
A: Furosemide may precipitate nephrocalcinosis/nephrolithiasis in premature infants, and renal function must be monitored and renal ultrasonography performed [4]. Additionally, furosemide can increase the risk of cephalosporin-induced nephrotoxicity even in the setting of minor or transient renal impairment [5].
   [4] furosemide / precautions
   [5] amlodipine / indications_and_usage
   7.3 seconds

Q: What is the capital of France?
A: The provided labels do not cover this.
   3.6 seconds
```
