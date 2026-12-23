"""LangGraph comparison agent.

TODO(M3):
Tools (decorate with langchain_core.tools.tool):
- search_labels(query: str, drug: str | None) -> list of passages
- extract_label(drug: str) -> LabelSummary JSON
- compare_drugs(summaries: list[dict]) -> table of differences

Graph:
  START -> planner (LLM with tools bound) -> tools (ToolNode) -> planner ... -> writer -> END
Use langgraph.prebuilt.create_react_agent for a first version, then a custom StateGraph.
Limit to 5 tool calls (recursion_limit) and record each step for AgentResponse.steps.

Evaluate with DeepEval: did the agent call extract_label for every drug in the task?
"""
