from collections.abc import Mapping
from itertools import islice

from forgemesh.application.tools import ToolRegistry
from forgemesh.application.workflow.loop import Action, AgentClient, LoopBudget, Run, run_loop
from forgemesh.inference.contracts import SearchCodeArgs

__all__ = ["Action", "AgentClient", "LoopBudget", "Run", "run_read_only"]


def run_read_only(
    client: AgentClient, goal: str, sources: Mapping[str, str], *, budget: LoopBudget | None = None
) -> Run:
    """Run a budgeted search of a supplied in-memory fixture."""
    fixture = tuple(sources.items())

    def search_code(args: SearchCodeArgs) -> str:
        matches = (
            f"{label}:{number}: {line}"
            for label, source in fixture
            for number, line in enumerate(source.splitlines(), 1)
            if args.query in line
        )
        return "\n".join(islice(matches, args.limit))

    tools = ToolRegistry()
    tools.register("search_code", SearchCodeArgs, search_code)
    return run_loop(client, goal, tools, budget if budget is not None else LoopBudget())
