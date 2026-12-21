"""Show static dependency evidence and depth-limited traversal of a pinned fixture."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.dependency_graph import build_dependency_graph, reachable_dependencies
from forgemesh.repository import export_snapshot, inventory_repository


ENTRY = "src/graph_demo/entry.py"
WORKER = "src/graph_demo/worker.py"
UTILITY = "src/graph_demo/util.py"
DYNAMIC_TARGET = "src/graph_demo/plugin.py"
BROKEN = "src/graph_demo/broken.py"
FILES = {
    "src/graph_demo/__init__.py": "",
    ENTRY: (
        "import importlib\n"
        "from . import worker as task\n"
        "hook = task.run\n"
        "\n"
        "def start():\n"
        "    return task.run()\n"
        "\n"
        "def load_plugin():\n"
        "    return importlib.import_module('graph_demo.plugin')\n"
    ),
    WORKER: (
        "import graph_demo.entry\n"
        "from .util import scale as multiply\n"
        "\n"
        "def run():\n"
        "    return multiply(2)\n"
    ),
    UTILITY: "def scale(number):\n    return number * 2\n",
    DYNAMIC_TARGET: "def register():\n    pass\n",
    BROKEN: "def unfinished(:\n",
}


def create_graph_fixture(repo: Path) -> str:
    create_fixture(repo)
    (repo / "src/graph_demo").mkdir()
    for path, source in FILES.items():
        (repo / path).write_text(source, encoding="utf-8")
    fixture_git(repo, "add", "--", *sorted(FILES))
    fixture_git(repo, "commit", "-qm", "Add dependency graph fixture")
    return fixture_git(repo, "rev-parse", "HEAD")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=2, help="Maximum traversal depth from the entry module")
    args = parser.parse_args()
    if args.depth < 0:
        parser.error("--depth must be nonnegative")
    with TemporaryDirectory(prefix="forgemesh-dependency-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_graph_fixture(repo)
        inventory = inventory_repository(repo, commit, allowed_paths=FILES)
        with export_snapshot(repo, commit, allowed_paths=FILES) as snapshot:
            graph = build_dependency_graph("dependency-fixture", snapshot, inventory, source_root="src")

    report = {
        **graph.graph,
        "reachable": reachable_dependencies(graph, ENTRY, max_depth=args.depth),
        "edges": [
            {
                "source": source, "target": target, "kind": edge["kind"], "confidence": edge["confidence"],
                "span": asdict(edge["span"]),
                "target_symbol": asdict(edge["target_symbol"]) if "target_symbol" in edge else None,
            }
            for source, target, edge in graph.edges(data=True)
        ],
        "diagnostics": {
            path: asdict(node["diagnostic"])
            for path, node in graph.nodes(data=True) if node["diagnostic"] is not None
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
