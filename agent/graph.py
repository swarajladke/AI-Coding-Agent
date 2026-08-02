"""LangGraph wiring.

    explore → plan → edit → verify ─┐
                      ▲            ├→ summarise → END
                      └─ repair ───┘  (bounded)

The only conditional edge is the repair loop, and it is capped by
``settings.max_repair_attempts`` so a confused model cannot burn tokens forever.
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from . import console
from .config import Settings
from .llm import build_llm
from .models import AgentState, VerifyReport
from .nodes import Nodes
from .sandbox import Sandbox
from .tools import build_tools


def build_graph(sandbox: Sandbox, settings: Settings):
    llm = build_llm(settings)
    read_tools, write_tools = build_tools(sandbox)
    nodes = Nodes(llm, sandbox, read_tools, write_tools, settings)

    graph = StateGraph(AgentState)
    graph.add_node("explore", nodes.explore)
    graph.add_node("plan", nodes.plan)
    graph.add_node("edit", nodes.edit)
    graph.add_node("verify", nodes.verify)
    graph.add_node("summarise", nodes.summarise)

    graph.set_entry_point("explore")
    graph.add_edge("explore", "plan")
    graph.add_edge("plan", "edit")
    graph.add_edge("edit", "verify")

    def route_after_verify(state: AgentState) -> str:
        report: VerifyReport | None = state.get("verification")
        if report is None or report.passed:
            return "summarise"
        if state.get("repair_attempts", 0) >= settings.max_repair_attempts:
            console.warn(
                "Repair budget exhausted — reporting the failure honestly "
                "instead of guessing further."
            )
            return "summarise"
        return "edit"

    graph.add_conditional_edges(
        "verify",
        route_after_verify,
        {"edit": "edit", "summarise": "summarise"},
    )
    graph.add_edge("summarise", END)

    return graph.compile()


def run_agent(request: str, repo_path: str, settings: Settings) -> AgentState:
    sandbox = Sandbox(repo_path)
    app = build_graph(sandbox, settings)

    initial: AgentState = {
        "request": request,
        "repo_path": str(sandbox.root),
        "changes": [],
        "repair_attempts": 0,
    }
    return app.invoke(initial, config={"recursion_limit": 60})
