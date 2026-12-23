"""Fetch drug labels from the public openFDA API."""

import re

import httpx

OPENFDA_URL = "https://api.fda.gov/drug/label.json"
SECTIONS = [
    "indications_and_usage",
    "dosage_and_administration",
    "contraindications",
    "warnings_and_cautions",
    "boxed_warning",
    "drug_interactions",
    "adverse_reactions",
]


def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


async def fetch_labels(generic_name: str, limit: int = 5) -> list[dict]:
    params = {"search": f'openfda.generic_name:"{generic_name}"', "limit": limit}
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(OPENFDA_URL, params=params)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
    labels = []
    for item in resp.json().get("results", []):
        openfda = item.get("openfda", {})
        labels.append(
            {
                "set_id": item.get("set_id"),
                "version": item.get("version"),
                "effective_date": item.get("effective_time"),
                "generic_name": generic_name.lower(),
                "brand_names": openfda.get("brand_name", []),
                "manufacturer": (openfda.get("manufacturer_name") or [None])[0],
                "sections": {s: clean(" ".join(item[s])) for s in SECTIONS if s in item},
            }
        )
    return labels

# TODO(M1): write labels to PostgreSQL, chunk each section, embed, upsert to Qdrant.
# Run ingestion as a background job (asyncio queue, arq or Celery) so the API stays responsive.
