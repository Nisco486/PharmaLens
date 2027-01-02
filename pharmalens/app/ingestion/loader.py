"""Download drug labels from the public openFDA API and clean them."""

import re
from datetime import date, datetime

import httpx

OPENFDA_URL = "https://api.fda.gov/drug/label.json"

# The label sections PharmaLens keeps. Each is a field in the openFDA JSON.
SECTIONS = [
    "indications_and_usage",
    "dosage_and_administration",
    "contraindications",
    "warnings_and_cautions",
    "boxed_warning",
    "drug_interactions",
    "adverse_reactions",
    "warnings",
    "precautions",
    "do_not_use",
    "ask_doctor",
    "ask_doctor_or_pharmacist",
    "when_using",
    "stop_use",
]


def clean_text(text: str) -> str:
    """Remove HTML tags and extra spaces, but keep paragraph breaks."""
    text = re.sub(r"<[^>]+>", " ", text)          # drop HTML tags like <br>
    text = re.sub(r"[ \t\r\f\v]+", " ", text)     # many spaces -> one space
    text = re.sub(r" ?\n ?", "\n", text)          # trim spaces around line breaks
    text = re.sub(r"\n{2,}", "\n\n", text)        # 3+ line breaks -> one blank line
    return text.strip()


def parse_date(value: str | None) -> date | None:
    """openFDA writes dates as '20231215'. Turn that into a Python date."""
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y%m%d").date()
    except ValueError:
        return None


def parse_label(item: dict, generic_name: str) -> dict:
    """Keep only the fields we need from one openFDA label record."""
    openfda = item.get("openfda", {})
    sections = {}
    for name in SECTIONS:
        if name in item:
            # Each section is a list of strings; join them with a blank line.
            sections[name] = clean_text("\n\n".join(item[name]))
    return {
        "set_id": item["set_id"],
        "version": item.get("version"),
        "effective_date": parse_date(item.get("effective_time")),
        "generic_name": generic_name.lower().strip(),
        "brand_names": openfda.get("brand_name", []),
        "manufacturer": (openfda.get("manufacturer_name") or [None])[0],
        "sections": {k: v for k, v in sections.items() if v},
    }

def is_single_ingredient(item: dict) -> bool:
    """False for combination medicines, such as sitagliptin with metformin."""
    return len(item.get("openfda", {}).get("substance_name", [])) <= 1

async def fetch_labels(client: httpx.AsyncClient, generic_name: str, limit: int = 5) -> list[dict]:
    """Download up to `limit` labels for one drug. Returns [] if openFDA has none."""
    params = {"search": f'openfda.generic_name:"{generic_name}"', "limit": min(limit * 5, 1000)}
    resp = await client.get(OPENFDA_URL, params=params)
    if resp.status_code == 404:  # openFDA answers 404 when nothing matches
        return []
    resp.raise_for_status()      # any other error (429, 500...) raises an exception
    items = [item for item in resp.json().get("results", []) if is_single_ingredient(item)]
    return [parse_label(item, generic_name) for item in items[:limit]]
