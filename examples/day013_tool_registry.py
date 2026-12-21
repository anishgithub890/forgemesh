"""Inspect and exercise authorized read/search tools on an offline source fixture."""

import argparse
import json

from forgemesh.application.fixture_tools import make_fixture_registry
from forgemesh.application.tools import ToolAuthorizationError
from forgemesh.inference.contracts import ToolCall


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deny-read", action="store_true", help="Exercise a tool allowlist denial")
    args = parser.parse_args()

    fixture = {"contacts.py": "def normalize_email(value):\n    return value.strip().lower()\n"}
    allowed = {"search_code"} if args.deny_read else {"search_code", "read_fixture"}
    tools = make_fixture_registry(fixture, allowed_tools=allowed)
    calls = (
        ToolCall(
            type="tool_call", call_id="search-1", tool="search_code",
            args={"query": "normalize_email", "limit": 1},
        ),
        ToolCall(
            type="tool_call", call_id="read-1", tool="read_fixture",
            args={"path": "contacts.py", "start_line": 2, "line_count": 1},
        ),
    )
    observations = []
    try:
        for call in calls:
            observations.append(tools.dispatch(call.model_dump_json()).model_dump())
    except ToolAuthorizationError as error:
        print(json.dumps({"status": "denied", "detail": str(error), "observations": observations}, indent=2))
        return 1

    print(json.dumps({"status": "ok", "tools": tools.describe(), "observations": observations}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
