"""Provider-agnostic LLM interface.

Business logic depends only on LLMClient, so OpenAI, Gemini or a local
Ollama model can be swapped by changing LLM_PROVIDER.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class LLMClient(ABC):
    @abstractmethod
    async def complete(self, messages: list[dict[str, str]], temperature: float = 0.0) -> LLMResult:
        """Plain chat completion."""

    @abstractmethod
    async def structured(self, messages: list[dict[str, str]], schema: type[BaseModel]) -> BaseModel:
        """Return output validated against a Pydantic schema (JSON mode or tool calling)."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts."""


class LLMError(Exception):
    def __init__(self, message: str, provider: str, retryable: bool = False, raw: Any = None):
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable
        self.raw = raw
