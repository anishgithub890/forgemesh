"""Run a supervised search fixture or exercise a role denial and budget stop."""

import argparse
import json
from time import perf_counter

from examples.day011_agent_architecture import ScriptedClient
from examples.day051_state_machines import run_graph
from forgemesh.application.agent import LoopBudget, Run
from forgemesh.application.workflow.supervisor import RoleDeniedError
from forgemesh.inference.contracts import Generation


class CountedClient(ScriptedClient):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def propose(self, run: Run) -> Generation:
        self.calls += 1
        return super().propose(run)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "invalid-role", "budget"), default="normal")
    args = parser.parse_args()
    role = "developer" if args.case == "invalid-role" else "research"
    budget = LoopBudget(max_steps=1 if args.case == "budget" else 2)
    client = CountedClient()
    started = perf_counter()
    try:
        state = run_graph(
            client, "Locate normalize_email.",
            {"contacts.py": "def normalize_email(value):\n    return value.strip().lower()\n"},
            budget=budget, requested_role=role,
        )
    except RoleDeniedError as error:
        print(json.dumps({
            "requested_role": role,
            "error": type(error).__name__,
            "model_calls": client.calls,
            "elapsed_ms": round((perf_counter() - started) * 1000, 3),
        }, indent=2))
        return 0 if args.case == "invalid-role" and client.calls == 0 else 1

    run = state["run"]
    print(json.dumps({
        "assigned_role": state["assignment"].role,
        "history": state["history"],
        "status": run.status,
        "max_steps": budget.max_steps,
        "model_calls": client.calls,
        "tool_calls": sum(action.observation is not None for action in run.actions),
        "stop_reason": run.stop_reason,
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
    }, indent=2))
    if args.case == "budget":
        return 0 if run.status == "unresolved" and run.stop_reason == "step_budget" else 1
    return 0 if args.case == "normal" and run.status == "finished" else 1


if __name__ == "__main__":
    raise SystemExit(main())
