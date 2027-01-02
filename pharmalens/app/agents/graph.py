"""LangGraph agent for tasks that need several steps, such as comparing drugs.

plan -> run_tools -> write, or plan -> no_drug when the task names no drug we have.
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.llm.base import LLMClient
from app.llm.structured import structured_with_retry
from app.retrieval.retriever import HybridRetriever
from app.schemas import Plan, ToolCall
from app.services.extract import LabelLoader, LabelNotFound, summarize_label
from app.services.prompts import PLAN_SYSTEM, WRITE_SYSTEM, remove_label_references

MAX_CALLS = 5
WORDS_PER_PASSAGE = 150


class AgentState(TypedDict):
    """The notebook that is passed from step to step."""

    task: str
    calls: list[ToolCall]
    notes: list[str]
    steps: list[str]
    answer: str


def check_plan(plan: Plan, task: str, known_drugs: set[str]) -> list[ToolCall]:
    """Never trust a plan blindly: drop unknown drugs and repeats, and add drugs the model forgot."""
    calls: list[ToolCall] = []
    for call in plan.calls:
        call = ToolCall(tool=call.tool, drug=call.drug.lower().strip(), query=call.query.strip())
        if call.tool == "extract_label":
            call.query = ""
        elif not call.query:
            call.query = task
        if call.drug in known_drugs and call not in calls:
            calls.append(call)

    planned = {call.drug for call in calls}
    forgotten = [d for d in sorted(known_drugs) if d in task.lower() and d not in planned]
    missing = [ToolCall(tool="extract_label", drug=d, query="") for d in forgotten][:MAX_CALLS]
    return calls[: MAX_CALLS - len(missing)] + missing


def build_agent(llm: LLMClient, retriever: HybridRetriever, label_loader: LabelLoader):
    async def plan(state: AgentState) -> dict:
        drugs = ", ".join(sorted(retriever.drug_names))
        messages = [
            {"role": "system", "content": PLAN_SYSTEM},
            {"role": "user", "content": f"Available drugs: {drugs}\n\nTask: {state['task']}"},
        ]
        result = await structured_with_retry(llm, messages, Plan)
        calls = check_plan(result, state["task"], retriever.drug_names)
        return {"calls": calls, "steps": [f"plan: {len(calls)} tool calls"]}

    async def run_tools(state: AgentState) -> dict:
        notes, steps = [], list(state["steps"])
        for call in state["calls"]:
            if call.tool == "extract_label":
                steps.append(f"extract_label({call.drug})")
                try:
                    result = await summarize_label(call.drug, llm, label_loader)
                    notes.append(f"{call.drug} key facts: {result.summary.model_dump_json()}")
                except LabelNotFound as exc:
                    notes.append(str(exc))
            else:
                steps.append(f"search_labels({call.drug}, {call.query!r})")
                for chunk in await retriever.retrieve(call.query, top_k=3, drugs=[call.drug]):
                    words = remove_label_references(chunk.text).split()[:WORDS_PER_PASSAGE]
                    notes.append(f"{call.drug} label, {chunk.section}: {' '.join(words)}")
        return {"notes": notes, "steps": steps}

    async def write(state: AgentState) -> dict:
        notes = "\n\n".join(state["notes"])
        messages = [
            {"role": "system", "content": WRITE_SYSTEM},
            {"role": "user", "content": f"Notes:\n{notes}\n\nTask: {state['task']}"},
        ]
        result = await llm.complete(messages)
        return {"answer": result.text, "steps": [*state["steps"], "write answer"]}

    async def no_drug(state: AgentState) -> dict:
        return {"answer": "Please name at least one medicine that PharmaLens has a label for."}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("run_tools", run_tools)
    graph.add_node("write", write)
    graph.add_node("no_drug", no_drug)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", lambda state: "run_tools" if state["calls"] else "no_drug")
    graph.add_edge("run_tools", "write")
    graph.add_edge("write", END)
    graph.add_edge("no_drug", END)
    return graph.compile()


async def run_agent(
    task: str, llm: LLMClient, retriever: HybridRetriever, label_loader: LabelLoader
) -> tuple[str, list[str]]:
    start: AgentState = {"task": task, "calls": [], "notes": [], "steps": [], "answer": ""}
    final = await build_agent(llm, retriever, label_loader).ainvoke(start)
    return final["answer"], final["steps"]
