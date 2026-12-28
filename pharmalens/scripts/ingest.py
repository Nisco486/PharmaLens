"""Download drug labels, chunk them and save them to PostgreSQL.

Usage:
    python -m scripts.ingest --drugs metformin warfarin --limit 3
    python -m scripts.ingest --file data/drugs.txt --limit 5 --strategy section
"""

import argparse
import asyncio

import httpx
import psycopg

from app.config import get_settings
from app.db.repository import replace_chunks, upsert_document, upsert_drug
from app.ingestion.chunking import Chunk, fixed_size_chunks, section_recursive_chunks
from app.ingestion.loader import fetch_labels


async def fetch_all(drugs: list[str], limit: int, concurrency: int = 4) -> list[tuple[str, list[dict]]]:
    """Download labels for many drugs at once, but at most `concurrency` requests at a time."""
    semaphore = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=30) as client:

        async def fetch_one(drug: str) -> tuple[str, list[dict]]:
            async with semaphore:
                try:
                    return drug, await fetch_labels(client, drug, limit)
                except httpx.HTTPError as exc:
                    print(f"  ! {drug}: download failed ({exc})")
                    return drug, []

        return await asyncio.gather(*(fetch_one(d) for d in drugs))


def chunk_label(label: dict, strategy: str) -> list[Chunk]:
    settings = get_settings()
    chunks: list[Chunk] = []
    for section, text in label["sections"].items():
        if strategy == "fixed":
            chunks += fixed_size_chunks(text, section, settings.chunk_size, settings.chunk_overlap)
        else:
            chunks += section_recursive_chunks(text, section, settings.chunk_size)
    return chunks


def save_all(results: list[tuple[str, list[dict]]], strategy: str) -> None:
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        for drug, labels in results:
            n_chunks = 0
            for label in labels:
                with conn.transaction():  # all-or-nothing for each label
                    drug_id = upsert_drug(conn, label["generic_name"], label["brand_names"])
                    document_id = upsert_document(conn, drug_id, label)
                    n_chunks += replace_chunks(conn, document_id, chunk_label(label, strategy))
            print(f"  {drug}: {len(labels)} labels, {n_chunks} chunks saved")


def read_drug_file(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest openFDA drug labels into PostgreSQL")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--drugs", nargs="+", help="generic names, e.g. metformin warfarin")
    group.add_argument("--file", help="text file with one generic name per line")
    parser.add_argument("--limit", type=int, default=5, help="labels per drug (max 1000)")
    parser.add_argument("--strategy", choices=["fixed", "section"], default="section")
    args = parser.parse_args()

    drugs = args.drugs or read_drug_file(args.file)
    print(f"Downloading labels for {len(drugs)} drugs...")
    results = asyncio.run(fetch_all(drugs, args.limit))
    print("Saving to PostgreSQL...")
    save_all(results, args.strategy)
    print("Done.")


if __name__ == "__main__":
    main()
