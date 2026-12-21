"""Compare Tree-sitter and the built-in Python AST on a pinned Git snapshot."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day022_python_ast import APPROVED_PATHS, create_ast_fixture
from forgemesh.python_ast import index_python_snapshot
from forgemesh.python_tree_sitter import index_python_with_tree_sitter
from forgemesh.repository import export_snapshot, inventory_repository


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-tree-sitter-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_ast_fixture(repo)
        inventory = inventory_repository(repo, commit, allowed_paths=APPROVED_PATHS)
        with export_snapshot(repo, commit, allowed_paths=APPROVED_PATHS) as snapshot:
            builtin = index_python_snapshot(snapshot, inventory)
            tree_sitter = index_python_with_tree_sitter(snapshot, inventory)
    print(json.dumps({"python_ast": asdict(builtin), "tree_sitter": asdict(tree_sitter)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
