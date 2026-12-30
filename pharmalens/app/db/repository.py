"""All SQL that reads or writes PharmaLens tables lives here."""

import uuid

import psycopg

from app.ingestion.chunking import Chunk
from app.retrieval.models import StoredChunk


def upsert_drug(conn: psycopg.Connection, generic_name: str, brand_names: list[str]) -> int:
    """Insert a drug, or update it if it exists. Returns the drug's id."""
    row = conn.execute(
        """
        INSERT INTO drugs (generic_name, brand_names)
        VALUES (%s, %s)
        ON CONFLICT (generic_name) DO UPDATE
            SET brand_names = ARRAY(
                SELECT DISTINCT unnest(drugs.brand_names || EXCLUDED.brand_names)
            )
        RETURNING id
        """,
        (generic_name, brand_names),
    ).fetchone()
    return row[0]


def upsert_document(conn: psycopg.Connection, drug_id: int, label: dict) -> int:
    """Insert one label, or refresh it if we saw this set_id before. Returns its id."""
    row = conn.execute(
        """
        INSERT INTO documents (drug_id, set_id, version, effective_date, manufacturer)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (set_id) DO UPDATE
            SET version = EXCLUDED.version,
                effective_date = EXCLUDED.effective_date,
                manufacturer = EXCLUDED.manufacturer,
                ingested_at = now()
        RETURNING id
        """,
        (drug_id, label["set_id"], label["version"], label["effective_date"], label["manufacturer"]),
    ).fetchone()
    return row[0]


def replace_chunks(conn: psycopg.Connection, document_id: int, chunks: list[Chunk]) -> int:
    """Delete a document's old chunks and insert the new ones. Returns how many were saved."""
    conn.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (id, document_id, section, chunk_index, text, token_count, strategy)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            [
                (uuid.uuid4(), document_id, c.section, c.index, c.text, len(c.text.split()), c.strategy)
                for c in chunks
            ],
        )
    return len(chunks)


def fetch_chunks(conn: psycopg.Connection) -> list[StoredChunk]:
    """Read every chunk together with its drug name and label id."""
    rows = conn.execute(
        """
        SELECT c.id::text, c.text, d.generic_name, c.section, doc.set_id
        FROM chunks c
        JOIN documents doc ON doc.id = c.document_id
        JOIN drugs d ON d.id = doc.drug_id
        ORDER BY d.generic_name, doc.set_id, c.section, c.chunk_index
        """
    ).fetchall()
    return [StoredChunk(*row) for row in rows]
