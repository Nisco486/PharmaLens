"""Save one row per request in query_logs, so speed and usage can be measured."""

import logging

import psycopg

from app.config import get_settings
from app.db.repository import insert_query_log

logger = logging.getLogger(__name__)


def save_query(endpoint: str, question: str, latency_ms: int) -> None:
    s = get_settings()
    model = {"openai": s.openai_model, "ollama": s.ollama_model}.get(s.llm_provider, "")
    try:
        with psycopg.connect(s.database_url, connect_timeout=3) as conn:
            insert_query_log(conn, endpoint, question, s.llm_provider, model, latency_ms)
    except psycopg.Error as exc:  # a logging problem must never break an answer
        logger.warning("Could not save the query log: %s", exc)