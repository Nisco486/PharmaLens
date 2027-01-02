"""Turn one drug label into a structured LabelSummary."""

import asyncio
import time
from collections.abc import Callable

import psycopg

from app.config import get_settings
from app.db.repository import fetch_best_label
from app.llm.base import LLMClient
from app.llm.structured import structured_with_retry
from app.schemas import ExtractResponse, LabelSummary
from app.services.prompts import EXTRACT_SYSTEM, remove_label_references

MAX_WORDS_PER_SECTION = 300  # keeps the whole prompt inside the model's context window

# Most important first. The second line is for over-the-counter and older labels.
SECTIONS_TO_READ = [
    "boxed_warning", "indications_and_usage", "contraindications", "dosage_and_administration", "drug_interactions",
    "adverse_reactions", "warnings", "do_not_use", "ask_doctor_or_pharmacist", "stop_use",
]

Label = tuple[str, dict[str, str]]  # (set_id, {section: text})
LabelLoader = Callable[[str], Label | None]


class LabelNotFound(Exception):
    pass


def load_label(drug: str) -> Label | None:
    with psycopg.connect(get_settings().database_url) as conn:
        return fetch_best_label(conn, drug)


def build_label_text(sections: dict[str, str]) -> str:
    parts = []
    for name in SECTIONS_TO_READ:
        if name in sections:
            words = remove_label_references(sections[name]).split()[:MAX_WORDS_PER_SECTION]
            parts.append(f"## {name}\n{' '.join(words)}")
    return "\n\n".join(parts)


async def summarize_label(drug: str, llm: LLMClient, label_loader: LabelLoader) -> ExtractResponse:
    start = time.perf_counter()
    drug = drug.lower().strip()
    label = await asyncio.to_thread(label_loader, drug)  # psycopg is not async, so run it in a thread
    if label is None:
        raise LabelNotFound(f"No label saved for '{drug}'")

    set_id, sections = label
    messages = [
        {"role": "system", "content": EXTRACT_SYSTEM},
        {"role": "user", "content": f"Drug: {drug}\n\n{build_label_text(sections)}"},
    ]
    summary = await structured_with_retry(llm, messages, LabelSummary)

    # Facts we already know for certain should not depend on the model.
    summary.drug = drug
    if "boxed_warning" not in sections:
        summary.boxed_warning = None
    return ExtractResponse(set_id=set_id, summary=summary, latency_ms=int((time.perf_counter() - start) * 1000))