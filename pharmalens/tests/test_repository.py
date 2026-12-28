"""Integration test: needs the PostgreSQL container running (docker compose up -d postgres).

It is skipped automatically when the database can't be reached, e.g. in CI.
"""

from datetime import date

import psycopg
import pytest

from app.config import get_settings
from app.db.repository import replace_chunks, upsert_document, upsert_drug
from app.ingestion.chunking import Chunk


@pytest.fixture
def conn():
    try:
        connection = psycopg.connect(get_settings().database_url, connect_timeout=3)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL is not reachable: {exc}")
    with connection.transaction(force_rollback=True):  # undo everything after the test
        yield connection
    connection.close()


LABEL = {
    "set_id": "test-set-id-1",
    "version": "1",
    "effective_date": date(2024, 1, 1),
    "manufacturer": "Test Pharma",
}


def test_upsert_drug_is_idempotent_and_merges_brands(conn):
    first = upsert_drug(conn, "testdrug", ["A"])
    second = upsert_drug(conn, "testdrug", ["B"])
    assert first == second
    brands = conn.execute("SELECT brand_names FROM drugs WHERE id = %s", (first,)).fetchone()[0]
    assert sorted(brands) == ["A", "B"]


def test_replace_chunks_overwrites_old_chunks(conn):
    drug_id = upsert_drug(conn, "testdrug", [])
    doc_id = upsert_document(conn, drug_id, LABEL)
    replace_chunks(conn, doc_id, [Chunk("old text", "warnings", 0, "fixed")] * 3)
    replace_chunks(conn, doc_id, [Chunk("new text here", "warnings", 0, "fixed")])
    rows = conn.execute("SELECT text, token_count FROM chunks WHERE document_id = %s", (doc_id,)).fetchall()
    assert rows == [("new text here", 3)]
