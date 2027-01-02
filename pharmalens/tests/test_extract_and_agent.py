import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.agents.graph import MAX_CALLS, check_plan, run_agent
from app.llm.base import LLMClient, LLMError, LLMResult
from app.llm.factory import get_llm
from app.main import app, get_label_loader, get_query_logger, get_retriever
from app.retrieval.models import RetrievedChunk
from app.schemas import LabelSummary, Plan, ToolCall
from app.services.extract import summarize_label

LABELS = {
    "warfarin": ("set-w", {"boxed_warning": "Bleeding risk.", "contraindications": "Pregnancy."}),
    "apixaban": ("set-a", {"contraindications": "Active bleeding."}),
}


def load_fake_label(drug):
    return LABELS.get(drug)


class FakeLLM(LLMClient):
    """Returns a fixed plan and summary. Can also fail first, to test the retry."""

    def __init__(self, plan: list[ToolCall] | None = None, bad_replies: int = 0):
        self.plan = Plan(calls=plan or [])
        self.bad_replies = bad_replies
        self.prompts: list[str] = []

    async def complete(self, messages, temperature=0.0):
        self.prompts.append(messages[-1]["content"])
        return LLMResult(text="Both can cause bleeding.")

    async def structured(self, messages, schema):
        if self.bad_replies > 0:
            self.bad_replies -= 1
            schema.model_validate({})  # raises ValidationError, like a real bad reply
        if schema is Plan:
            return self.plan
        return LabelSummary(
            drug="WRONG", indications=["clots"], adult_dosage=None, contraindications=["pregnancy"],
            boxed_warning="made up", major_interactions=[], common_adverse_reactions=[],
        )

    async def embed(self, texts):
        raise NotImplementedError


class FakeRetriever:
    drug_names = {"warfarin", "apixaban"}

    async def retrieve(self, question, top_k=5, drugs=None):
        return [RetrievedChunk("1", f"Passage about {question}.", drugs[0], "warnings", "set", 0.9)]


def extract_call(drug: str) -> ToolCall:
    return ToolCall(tool="extract_label", drug=drug, query="")


@pytest.mark.asyncio
async def test_extract_corrects_facts_we_already_know():
    warfarin = await summarize_label("Warfarin ", FakeLLM(), load_fake_label)
    assert warfarin.set_id == "set-w"
    assert warfarin.summary.drug == "warfarin"
    apixaban = await summarize_label("apixaban", FakeLLM(), load_fake_label)
    assert apixaban.summary.boxed_warning is None  # this label has no boxed warning


@pytest.mark.asyncio
async def test_bad_json_is_retried_once_then_reported():
    assert (await summarize_label("warfarin", FakeLLM(bad_replies=1), load_fake_label)).set_id == "set-w"
    with pytest.raises(LLMError):
        await summarize_label("warfarin", FakeLLM(bad_replies=2), load_fake_label)
    with pytest.raises(ValidationError):
        LabelSummary.model_validate({})


def test_check_plan_removes_bad_calls_and_adds_forgotten_drugs():
    plan = Plan(calls=[extract_call("Warfarin"), extract_call("warfarin"), extract_call("unicornium")])
    calls = check_plan(plan, "Compare warfarin and apixaban", {"warfarin", "apixaban"})
    assert [c.drug for c in calls] == ["warfarin", "apixaban"]


def test_check_plan_has_a_limit():
    plan = Plan(calls=[ToolCall(tool="search_labels", drug="warfarin", query=str(i)) for i in range(20)])
    calls = check_plan(plan, "Compare warfarin and apixaban", {"warfarin", "apixaban"})
    assert len(calls) == MAX_CALLS
    assert calls[-1].drug == "apixaban"


@pytest.mark.asyncio
async def test_agent_uses_both_tools_and_gives_notes_to_the_writer():
    llm = FakeLLM(plan=[extract_call("warfarin"), ToolCall(tool="search_labels", drug="apixaban", query="bleeding")])
    answer, steps = await run_agent("Compare bleeding risks", llm, FakeRetriever(), load_fake_label)
    assert answer == "Both can cause bleeding."
    assert steps == ["plan: 2 tool calls", "extract_label(warfarin)", "search_labels(apixaban, 'bleeding')", "write answer"]
    assert "warfarin key facts" in llm.prompts[0] and "Passage about bleeding" in llm.prompts[0]


@pytest.mark.asyncio
async def test_agent_stops_when_no_drug_is_named():
    answer, steps = await run_agent("Tell me a joke", FakeLLM(), FakeRetriever(), load_fake_label)
    assert "name at least one medicine" in answer
    assert steps == ["plan: 0 tool calls"]


def test_endpoints_and_query_log():
    logged = []
    overrides = {
        get_llm: lambda: FakeLLM(plan=[extract_call("warfarin")]),
        get_retriever: lambda: FakeRetriever(),
        get_label_loader: lambda: load_fake_label,
        get_query_logger: lambda: lambda *row: logged.append(row[0]),
    }
    before = dict(app.dependency_overrides)
    app.dependency_overrides.update(overrides)
    try:
        client = TestClient(app)
        assert client.post("/v1/extract", json={"drug": "warfarin"}).json()["summary"]["drug"] == "warfarin"
        assert client.post("/v1/extract", json={"drug": "unicornium"}).status_code == 404
        assert client.post("/v1/agent", json={"task": "Describe warfarin"}).json()["steps"][-1] == "write answer"
    finally:
        app.dependency_overrides = before
    assert logged == ["extract", "agent"]
