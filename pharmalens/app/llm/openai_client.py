from openai import APIError, AsyncOpenAI
from pydantic import BaseModel

from app.llm.base import LLMClient, LLMError, LLMResult


class OpenAIClient(LLMClient):
    """Works with OpenAI, and with any server that copies its API, such as Ollama."""

    def __init__(
        self,
        api_key: str,
        model: str,
        embedding_model: str,
        base_url: str | None = None,
        provider: str = "openai",
        timeout: float = 30.0,
    ):
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self._model = model
        self._embedding_model = embedding_model
        self._provider = provider

    def _error(self, exc: APIError) -> LLMError:
        return LLMError(str(exc), provider=self._provider, retryable=True)

    async def complete(self, messages, temperature: float = 0.0) -> LLMResult:
        try:
            resp = await self._client.chat.completions.create(
                model=self._model, messages=messages, temperature=temperature
            )
        except APIError as exc:
            raise self._error(exc) from exc
        usage = resp.usage
        return LLMResult(
            text=resp.choices[0].message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model=self._model,
        )

    async def structured(self, messages, schema: type[BaseModel]) -> BaseModel:
        # The SDK turns the Pydantic model into a JSON schema and validates the reply.
        try:
            resp = await self._client.beta.chat.completions.parse(
                model=self._model, messages=messages, response_format=schema, temperature=0
            )
        except APIError as exc:
            raise self._error(exc) from exc
        parsed = resp.choices[0].message.parsed
        if parsed is None:
            raise LLMError("Model refused or returned no parsable output", provider=self._provider)
        return parsed

    async def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            resp = await self._client.embeddings.create(model=self._embedding_model, input=texts)
        except APIError as exc:
            raise self._error(exc) from exc
        return [d.embedding for d in resp.data]
