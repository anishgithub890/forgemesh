"""List, read, and search a pinned synthetic repository snapshot offline."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import create_fixture
from forgemesh.application.snapshot_tools import make_snapshot_registry
from forgemesh.inference.contracts import ToolCall
from forgemesh.repository import SnapshotError, export_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traversal", action="store_true", help="Exercise a rejected path outside the snapshot")
    args = parser.parse_args()

    with TemporaryDirectory(prefix="forgemesh-search-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_fixture(repo)
        with export_snapshot(repo, commit, allowed_paths={"src/stats.py"}) as snapshot:
            tools = make_snapshot_registry(snapshot)

            def invoke(name: str, arguments: dict):
                call = ToolCall(type="tool_call", call_id=name, tool=name, args=arguments)
                return json.loads(tools.dispatch(call.model_dump_json()).result)

            try:
                report = {
                    "status": "ok",
                    "listing": invoke("list_files", {"limit": 5}),
                    "read": invoke("read_file", {
                        "path": "../src/stats.py" if args.traversal else "src/stats.py",
                        "start_line": 1, "line_count": 2,
                    }),
                    "matches": invoke("search_code", {"query": "total", "mode": "identifier", "limit": 3}),
                }
            except SnapshotError as error:
                print(json.dumps({"status": "rejected", "detail": str(error)}, indent=2))
                return 1
        report["workspace_removed"] = not snapshot.root.exists()
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
