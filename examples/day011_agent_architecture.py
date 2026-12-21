"""Demonstrate one read-only agent run with a scripted model and synthetic source."""

import argparse
import json

from forgemesh.application.agent import Run, run_read_only
from forgemesh.inference.contracts import Generation


class ScriptedClient:
    def __init__(self, unknown_action: bool = False):
        self.unknown_action = unknown_action

    def propose(self, run: Run) -> Generation:
        if self.unknown_action:
            action = {"type": "unknown"}
        elif run.actions:
            observation = run.actions[-1].observation
            assert observation is not None
            action = {"type": "finish", "summary": f"Found {observation.result}"}
        else:
            action = {
                "type": "tool_call", "tool": "search_code",
                "args": {"query": "def normalize_email", "limit": 1},
            }
        return Generation("scripted", json.dumps({"action": action}), None, None, 0, "stop")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unknown-action", action="store_true", help="Exercise the rejection path")
    args = parser.parse_args()
    sources = {"contacts.py": 'def normalize_email(value: str) -> str:\n    return value.strip().lower()\n'}
    run = run_read_only(ScriptedClient(args.unknown_action), "Locate normalize_email.", sources)
    print(json.dumps({
        "goal": run.goal,
        "status": run.status,
        "detail": run.detail,
        "actions": [
            {
                "proposal": action.proposal.model_dump(),
                "observation": action.observation.model_dump() if action.observation else None,
            }
            for action in run.actions
        ],
    }, indent=2))
    return 0 if run.status == "finished" else 1


if __name__ == "__main__":
    raise SystemExit(main())
