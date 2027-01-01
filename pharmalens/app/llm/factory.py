from functools import lru_cache

from app.config import get_settings
from app.llm.base import LLMClient
from app.llm.openai_client import OpenAIClient


@lru_cache
def get_llm() -> LLMClient:
    s = get_settings()
    if s.llm_provider == "openai":
        return OpenAIClient(s.openai_api_key, s.openai_model, s.embedding_model, timeout=s.request_timeout_s)
    if s.llm_provider == "ollama":
        # Ollama copies OpenAI's API, so the same client works with a different address.
        return OpenAIClient(
            api_key="ollama",  # required by the library, ignored by Ollama
            model=s.ollama_model,
            embedding_model=s.ollama_embedding_model,
            base_url=f"{s.ollama_base_url}/v1",
            provider="ollama",
            timeout=300.0,  # a local model can be slow, mainly on its first answer
        )
    raise NotImplementedError(f"{s.llm_provider} is not supported yet")
