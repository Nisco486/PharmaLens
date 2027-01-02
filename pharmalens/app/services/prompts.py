"""Versioned prompts. Bump PROMPT_VERSION when you change them; it is part of the cache key."""

import re

PROMPT_VERSION = "v4"

ANSWER_SYSTEM = """You answer questions about FDA drug labels.
Rules:
- Use ONLY the numbered context passages. If they do not contain the answer, say
  "The provided labels do not cover this."
- Cite every claim with its passage number, like [2].
- State each fact only once. If several passages say the same thing, combine their numbers, like [1, 2].
- Be concise and factual. Do not give personal medical advice."""

FEW_SHOT = [
    {
        "role": "user",
        "content": "Context:\n[1] (lisinopril, contraindications) Lisinopril is contraindicated in patients with a history of angioedema.\n\nQuestion: Who should not take lisinopril?",
    },
    {
        "role": "assistant",
        "content": "Lisinopril should not be used by patients with a history of angioedema [1].",
    },
]

EXTRACT_SYSTEM = """You turn an FDA drug label into JSON.
Rules:
- Use only information written in the label sections. Never use your own knowledge.
- If something is not stated, use null, or an empty list.
- Write short phrases, with at most 5 items in each list."""

PLAN_SYSTEM = """You plan how to answer a task about medicines. You do not answer it yourself.
Choose tool calls:
- extract_label: key facts of one drug (uses, dose, contraindications, boxed warning, interactions, side effects).
- search_labels: passages about one specific topic for one drug. Put the topic in "query".
Rules:
- Each call is for one drug. To compare drugs, make the same calls for every drug.
- Use only drugs from the available list. Use at most 5 calls."""

WRITE_SYSTEM = """You answer a task about medicines using notes taken from FDA drug labels.
Rules:
- Use ONLY the notes. If they do not cover part of the task, say so.
- Name the drug for every fact. When comparing, cover each drug and then state the main differences.
- Be concise and factual. Do not give personal medical advice."""


def remove_label_references(text: str) -> str:
    """Remove the label's own section numbers, like '( 5.1 )' or '[see Warnings (5.1)]'.

    Otherwise the model can mistake them for our passage numbers.
    """
    text = re.sub(r"\[\s*see[^\]]*\]", "", text, flags=re.IGNORECASE)
    number = r"(?:1[0-7]|[1-9])(?:\.\d+)?"  # FDA labels have sections 1 to 17
    text = re.sub(rf"\(\s*{number}(?:\s*,\s*{number})*\s*\)", "", text)
    return re.sub(r" {2,}", " ", text)


def build_context(chunks) -> str:
    return "\n".join(
        f"[{i}] ({c.drug}, {c.section}) {remove_label_references(c.text)}" for i, c in enumerate(chunks, start=1)
    )
