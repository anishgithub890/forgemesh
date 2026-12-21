"""Verify step, token, and wall-time budgets with a scripted read-only agent."""

import argparse
import json

from forgemesh.application.agent import LoopBudget, Run, run_read_only
from forgemesh.inference.contracts import Generation


class ScriptedClient:
    def __init__(self, repeat_search: bool):
        self.repeat_search = repeat_search

    def propose(self, run: Run) -> Generation:
        if run.actions and not self.repeat_search:
            action = {"type": "finish", "summary": "Found normalize_email in the fixture."}
        else:
            action = {
                "type": "tool_call", "tool": "search_code",
                "args": {"query": "def normalize_email", "limit": 1},
            }
        return Generation("scripted", json.dumps({"action": action}), 8, 4, 0.0, "stop")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat-search", action="store_true")
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--max-seconds", type=float, default=5.0)
    args = parser.parse_args()
    try:
        budget = LoopBudget(
            max_steps=args.max_steps, max_seconds=args.max_seconds, max_tokens=args.max_tokens
        )
    except ValueError as error:
        parser.error(str(error))

    sources = {"contacts.py": "def normalize_email(value):\n    return value.strip().lower()\n"}
    run = run_read_only(ScriptedClient(args.repeat_search), "Locate normalize_email.", sources, budget=budget)
    print(json.dumps({
        "status": run.status,
        "stop_reason": run.stop_reason,
        "detail": run.detail,
        "steps": run.steps,
        "tokens_used": run.tokens_used,
        "actions": [action.proposal.type for action in run.actions],
        "observations": [action.observation.model_dump() for action in run.actions if action.observation],
    }, indent=2))
    return 0 if run.status == "finished" else 1


if __name__ == "__main__":
    raise SystemExit(main())
