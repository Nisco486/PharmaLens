"""Versioned prompts. Bump PROMPT_VERSION when you change them; it is part of the cache key."""

PROMPT_VERSION = "v1"

ANSWER_SYSTEM = """You answer questions about FDA drug labels.
Rules:
- Use ONLY the numbered context passages. If they do not contain the answer, say
  "The provided labels do not cover this."
- Cite every claim with its passage number, like [2].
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


def build_context(chunks) -> str:
    return "\n".join(f"[{i}] ({c.drug}, {c.section}) {c.text}" for i, c in enumerate(chunks, start=1))
