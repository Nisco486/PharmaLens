from openai import APIError, AsyncOpenAI
from pydantic import BaseModel

from app.llm.base import LLMClient, LLMError, LLMResult


class OpenAIClient(LLMClient):
    def __init__(self, api_key: str, model: str, embedding_model: str):
        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model
        self._embedding_model = embedding_model

    async def complete(self, messages, temperature: float = 0.0) -> LLMResult:
        try:
            resp = await self._client.chat.completions.create(
                model=self._model, messages=messages, temperature=temperature
            )
        except APIError as exc:
            raise LLMError(str(exc), provider="openai", retryable=True) from exc
        usage = resp.usage
        return LLMResult(
            text=resp.choices[0].message.content or "",
            prompt_tokens=usage.prompt_tokens if usage else 0,
            completion_tokens=usage.completion_tokens if usage else 0,
            model=self._model,
        )

    async def structured(self, messages, schema: type[BaseModel]) -> BaseModel:
        # Structured outputs: the SDK converts the Pydantic model to a JSON schema
        # and validates the response.
        try:
            resp = await self._client.beta.chat.completions.parse(
                model=self._model, messages=messages, response_format=schema, temperature=0
            )
        except APIError as exc:
            raise LLMError(str(exc), provider="openai", retryable=True) from exc
        parsed = resp.choices[0].message.parsed
        if parsed is None:
            raise LLMError("Model refused or returned no parsable output", provider="openai")
        return parsed

    async def embed(self, texts: list[str]) -> list[list[float]]:
        resp = await self._client.embeddings.create(model=self._embedding_model, input=texts)
        return [d.embedding for d in resp.data]
