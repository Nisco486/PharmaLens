"""Embed every chunk in PostgreSQL and store the vectors in Qdrant.

Usage: python -m scripts.index
Run it again after every import, or after changing the embedding model.
"""

import asyncio

import psycopg
from qdrant_client import AsyncQdrantClient

from app.config import get_settings
from app.db.repository import fetch_chunks
from app.llm.factory import get_llm
from app.retrieval.vector_store import index_chunks


async def main() -> None:
    settings = get_settings()
    with psycopg.connect(settings.database_url) as conn:
        chunks = fetch_chunks(conn)
    if not chunks:
        raise SystemExit("No chunks found. Run scripts.ingest first.")

    print(f"Embedding {len(chunks)} chunks with {settings.llm_provider}...")
    client = AsyncQdrantClient(url=settings.qdrant_url)
    try:
        await index_chunks(client, settings.qdrant_collection, get_llm(), chunks)
    finally:
        await client.close()
    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
