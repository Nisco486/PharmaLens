"""Ask an LLM for JSON that matches a schema, and try again if it doesn't."""

from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.llm.base import LLMClient, LLMError

T = TypeVar("T", bound=BaseModel)


async def structured_with_retry(llm: LLMClient, messages: list[dict], schema: type[T], attempts: int = 2) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return await llm.structured(messages, schema)
        except ValidationError as exc:
            if attempt == attempts:
                raise LLMError(f"The model returned invalid {schema.__name__} JSON", provider="llm") from exc
            # Show the model what was wrong, so the next try can be better.
            messages = [*messages, {"role": "user", "content": f"Your JSON was invalid: {exc}. Return only valid JSON."}]
    raise AssertionError("attempts must be at least 1")