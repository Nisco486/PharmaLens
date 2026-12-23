from functools import lru_cache

from app.config import get_settings
from app.llm.base import LLMClient


@lru_cache
def get_llm() -> LLMClient:
    s = get_settings()
    if s.llm_provider == "openai":
        from app.llm.openai_client import OpenAIClient

        return OpenAIClient(s.openai_api_key, s.openai_model, s.embedding_model)
    if s.llm_provider == "gemini":
        # TODO(M2): implement GeminiClient with google-genai (response_schema for structured output)
        raise NotImplementedError("GeminiClient not implemented yet")
    if s.llm_provider == "ollama":
        # TODO(M2): implement OllamaClient; Ollama exposes an OpenAI-compatible API at /v1,
        # so AsyncOpenAI(base_url=f"{s.ollama_base_url}/v1", api_key="ollama") is a quick start.
        raise NotImplementedError("OllamaClient not implemented yet")
    raise ValueError(f"Unknown LLM provider: {s.llm_provider}")
