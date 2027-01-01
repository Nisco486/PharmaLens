"""Versioned prompts. Bump PROMPT_VERSION when you change them; it is part of the cache key."""

import re

PROMPT_VERSION = "v3"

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

EXTRACT_SYSTEM = """Extract the requested fields from the drug label sections provided.
Use only information present in the text. Leave a field empty or null if it is not stated."""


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
