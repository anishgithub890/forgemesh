from collections.abc import Mapping

from forgemesh.application.fixture_tools import make_fixture_registry
from forgemesh.application.workflow.loop import Action, AgentClient, LoopBudget, Run, run_loop

__all__ = ["Action", "AgentClient", "LoopBudget", "Run", "run_read_only"]


def run_read_only(
    client: AgentClient, goal: str, sources: Mapping[str, str], *, budget: LoopBudget | None = None
) -> Run:
    """Run a budgeted search of a supplied in-memory fixture."""
    tools = make_fixture_registry(sources, allowed_tools={"search_code"})
    return run_loop(client, goal, tools, budget if budget is not None else LoopBudget())
