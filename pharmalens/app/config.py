from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["openai", "gemini", "ollama"] = "openai"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "pharmalens-llm"
    ollama_embedding_model: str = "nomic-embed-text"

    embedding_model: str = "text-embedding-3-small"

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "drug_labels"
    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "postgresql://pharmalens:pharmalens@localhost:5434/pharmalens"

    cache_similarity_threshold: float = 0.95
    chunk_size: int = 512
    chunk_overlap: int = 64
    request_timeout_s: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
