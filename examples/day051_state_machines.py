"""Prototype the read-only state machine in LangGraph with a scripted model."""

import argparse
import json
from collections.abc import Mapping
from functools import partial
from time import perf_counter
from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from examples.day011_agent_architecture import ScriptedClient
from forgemesh.application.agent import AgentClient, LoopBudget, Run, run_read_only
from forgemesh.application.workflow.state_machine import (
    IllegalTransitionError,
    Stage,
    UnknownNodeError,
    allowed_transitions,
    transition,
)
from forgemesh.application.workflow.supervisor import Assignment, Supervisor


class GraphState(TypedDict):
    goal: str
    history: tuple[Stage, ...]
    run: NotRequired[Run]
    assignment: NotRequired[Assignment]


def run_graph(
    client: AgentClient, goal: str, sources: Mapping[str, str], *,
    budget: LoopBudget | None = None, requested_role: str = "research",
) -> GraphState:
    supervisor = Supervisor() if budget is None else Supervisor(budget)

    def act(state: GraphState) -> dict:
        assignment = supervisor.assign(state["history"][-1], requested_role)
        return {
            "history": (*state["history"], assignment.stage),
            "assignment": assignment,
            "run": run_read_only(client, state["goal"], sources, budget=supervisor.budget),
        }

    def outcome(state: GraphState) -> Stage:
        return supervisor.outcome(state["history"][-1], state["run"])

    def finish(state: GraphState, *, stage: Stage) -> dict:
        return {"history": (*state["history"], stage)}

    graph = StateGraph(GraphState)
    graph.add_node(Stage.ACTING.value, act)
    graph.add_edge(START, Stage.ACTING.value)
    destinations = {stage: stage.value for stage in sorted(allowed_transitions(Stage.ACTING))}
    for stage, node in destinations.items():
        graph.add_node(node, partial(finish, stage=stage))
        graph.add_edge(node, END)
    graph.add_conditional_edges(Stage.ACTING.value, outcome, destinations)
    with tracing_context(enabled=False):
        return graph.compile().invoke({"goal": goal, "history": (Stage.QUEUED,)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "rejected", "unresolved", "illegal", "unknown"), default="normal")
    args = parser.parse_args()
    started = perf_counter()
    if args.case in ("illegal", "unknown"):
        target = Stage.FINISHED if args.case == "illegal" else "missing_node"
        try:
            transition(Stage.QUEUED, target)
        except (IllegalTransitionError, UnknownNodeError) as error:
            print(json.dumps({"error": type(error).__name__, "detail": str(error)}, indent=2))
            return 0
        raise RuntimeError("The transition should have been rejected.")

    goal = "Locate normalize_email."
    sources = {"contacts.py": "def normalize_email(value: str) -> str:\n    return value.strip().lower()\n"}
    state = run_graph(
        ScriptedClient(unknown_action=args.case == "rejected"), goal, sources,
        budget=LoopBudget(max_steps=1) if args.case == "unresolved" else None,
    )
    run = state["run"]
    print(json.dumps({
        "history": state["history"],
        "status": run.status,
        "model_steps": run.steps,
        "tool_calls": sum(action.observation is not None for action in run.actions),
        "stop_reason": run.stop_reason,
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
    }, indent=2))
    expected = Stage.FINISHED if args.case == "normal" else args.case
    return 0 if state["history"][-1] == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
