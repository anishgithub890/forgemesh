"""Demonstrate typed planning and protected-path rejection with a scripted model."""

import argparse
import json
from time import perf_counter

from forgemesh.application.workflow.planner import PlanScopeError, plan_task
from forgemesh.inference.contracts import Generation
from forgemesh.verification_fixture import ACCEPTANCE_ID, REGRESSION_ID, SOURCE_PATH


TASK = "Return 0.0 for the mean of an empty list."
REPOSITORY_SUMMARY = "The statistics fixture defines mean in src/stats.py and uses an independent grader."


class ScriptedPlanner:
    def __init__(self, *, proposed_path: str = SOURCE_PATH):
        self.proposed_path = proposed_path
        self.calls = 0

    def generate(self, prompt: str, *, schema: dict) -> Generation:
        self.calls += 1
        steps = [
            {
                "action": "inspect",
                "objective": "Identify how mean handles an empty input.",
                "paths": [SOURCE_PATH],
                "acceptance_checks": ["Identify the branch that divides by the input length."],
            },
            {
                "action": "propose_change",
                "objective": "Propose an early return of 0.0 for empty input.",
                "paths": [self.proposed_path],
                "acceptance_checks": ["The proposal leaves nonempty-list behavior intact."],
            },
            {
                "action": "verify",
                "objective": "Check the empty-input and regression cases with the independent grader.",
                "paths": [SOURCE_PATH],
                "acceptance_checks": [f"{ACCEPTANCE_ID} passes.", f"{REGRESSION_ID} passes."],
            },
        ]
        return Generation("scripted-planner", json.dumps({"steps": steps}), None, None, 0, "stop")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "protected-path"), default="normal")
    args = parser.parse_args()
    client = ScriptedPlanner() if args.case == "normal" else ScriptedPlanner(proposed_path=".env")
    started = perf_counter()
    try:
        plan = plan_task(client, TASK, repository_summary=REPOSITORY_SUMMARY, allowed_paths={SOURCE_PATH})
    except PlanScopeError as error:
        print(json.dumps({
            "status": "rejected", "error": type(error).__name__, "detail": str(error),
            "model_calls": client.calls, "elapsed_ms": round((perf_counter() - started) * 1000, 3),
        }, indent=2))
        return 0 if args.case == "protected-path" else 1
    print(json.dumps({
        "status": "planned", "scope": plan.scope, **plan.model_dump(mode="json"),
        "model_calls": client.calls, "elapsed_ms": round((perf_counter() - started) * 1000, 3),
    }, indent=2))
    return 0 if args.case == "normal" else 1


if __name__ == "__main__":
    raise SystemExit(main())
