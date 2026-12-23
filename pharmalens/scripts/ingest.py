"""Usage: python -m scripts.ingest --drugs metformin warfarin --limit 5"""

import argparse
import asyncio

from app.ingestion.chunking import section_recursive_chunks
from app.ingestion.loader import fetch_labels


async def main(drugs: list[str], limit: int) -> None:
    for drug in drugs:
        labels = await fetch_labels(drug, limit=limit)
        n_chunks = sum(
            len(section_recursive_chunks(text, section))
            for label in labels
            for section, text in label["sections"].items()
        )
        print(f"{drug}: {len(labels)} labels, {n_chunks} chunks")
        # TODO(M1): save to PostgreSQL; (M2): embed and upsert to Qdrant


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drugs", nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(main(args.drugs, args.limit))
