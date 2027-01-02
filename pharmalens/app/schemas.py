from typing import Literal

from pydantic import BaseModel, Field

Section = Literal[
    "indications_and_usage",
    "dosage_and_administration",
    "contraindications",
    "warnings_and_cautions",
    "boxed_warning",
    "drug_interactions",
    "adverse_reactions",
]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    drugs: list[str] | None = Field(default=None, description="Optional filter by generic name")


class Citation(BaseModel):
    id: int
    drug: str
    section: str
    set_id: str
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    cached: bool = False
    latency_ms: int


class ExtractRequest(BaseModel):
    drug: str = Field(min_length=2, max_length=100)


class LabelSummary(BaseModel):
    """The fields the LLM must fill in from a drug label."""

    drug: str
    indications: list[str]
    adult_dosage: str | None
    contraindications: list[str]
    boxed_warning: str | None
    major_interactions: list[str]
    common_adverse_reactions: list[str]


class ExtractResponse(BaseModel):
    set_id: str  # which label the facts came from
    summary: LabelSummary
    latency_ms: int

class AgentRequest(BaseModel):
    task: str = Field(min_length=5, max_length=1000, examples=["Compare the bleeding risks of warfarin and apixaban"])

class ToolCall(BaseModel):
    """One step the agent wants to take."""

    tool: Literal["extract_label", "search_labels"]
    drug: str
    query: str = Field(description="What to search for. Leave empty for extract_label.")


class Plan(BaseModel):
    calls: list[ToolCall]

class AgentResponse(BaseModel):
    answer: str
    steps: list[str]
    latency_ms: int


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
