from fastapi.testclient import TestClient

from app.llm.base import LLMClient, LLMResult
from app.llm.factory import get_llm
from app.main import app, get_query_logger, get_retriever
from app.retrieval.models import RetrievedChunk


class FakeLLM(LLMClient):
    async def complete(self, messages, temperature=0.0):
        return LLMResult(text="Avoid in severe renal impairment [1].")

    async def structured(self, messages, schema):
        raise NotImplementedError

    async def embed(self, texts):
        return [[0.0] * 3 for _ in texts]


class FakeRetriever:
    async def retrieve(self, question, top_k=5, drugs=None):
        return [RetrievedChunk("1", "Contraindicated in severe renal impairment.", "metformin", "contraindications", "abc", 0.9)]


app.dependency_overrides[get_llm] = lambda: FakeLLM()
app.dependency_overrides[get_retriever] = lambda: FakeRetriever()
app.dependency_overrides[get_query_logger] = lambda: lambda *row: None  # do not write to the real database
client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_citations():
    resp = client.post("/v1/ask", json={"question": "Who should not take metformin?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["citations"][0]["drug"] == "metformin"


def test_ask_validates_input():
    assert client.post("/v1/ask", json={"question": "a"}).status_code == 422
