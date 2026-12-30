"""Store chunk embeddings in Qdrant and search them by meaning."""

from qdrant_client import AsyncQdrantClient, models

from app.llm.base import LLMClient
from app.retrieval.models import StoredChunk

# nomic-embed-text was trained with these prefixes, so it expects them.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
MAX_CHARS = 5000  # the embedding model reads about 2,000 tokens; cut longer text


async def index_chunks(
    client: AsyncQdrantClient, collection: str, llm: LLMClient, chunks: list[StoredChunk], batch_size: int = 32
) -> int:
    """Delete the old collection, then embed and store every chunk. Returns how many were stored."""
    if await client.collection_exists(collection):
        await client.delete_collection(collection)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = await llm.embed([(DOCUMENT_PREFIX + c.search_text())[:MAX_CHARS] for c in batch])
        if start == 0:  # the first vector tells us the size to create
            await client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
            )
        await client.upsert(
            collection,
            points=[
                models.PointStruct(id=c.id, vector=v, payload={"drug": c.drug, "section": c.section})
                for c, v in zip(batch, vectors)
            ],
        )
        print(f"  {start + len(batch)}/{len(chunks)} chunks indexed")
    return len(chunks)


async def dense_search(
    client: AsyncQdrantClient, collection: str, llm: LLMClient, question: str, limit: int, drugs: list[str] | None
) -> list[str]:
    """Return the ids of the chunks closest in meaning to the question, best first."""
    vector = (await llm.embed([QUERY_PREFIX + question]))[0]
    query_filter = None
    if drugs:
        query_filter = models.Filter(must=[models.FieldCondition(key="drug", match=models.MatchAny(any=drugs))])
    result = await client.query_points(collection, query=vector, query_filter=query_filter, limit=limit)
    return [str(point.id) for point in result.points]
