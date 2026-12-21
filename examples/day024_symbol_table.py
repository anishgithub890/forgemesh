"""Resolve exact declaration names from a pinned Python symbol table."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import fixture_git
from examples.day022_python_ast import APPROVED_PATHS, create_ast_fixture
from forgemesh.python_tree_sitter import index_python_with_tree_sitter
from forgemesh.repository import export_snapshot, inventory_repository
from forgemesh.symbol_table import SymbolTable


SYMBOL_PATHS = APPROVED_PATHS | {"src/other.py"}


def create_symbol_fixture(repo: Path) -> str:
    create_ast_fixture(repo)
    path = "src/other.py"
    (repo / path).write_text("def outer(label: str) -> str:\n    return label\n", encoding="utf-8")
    fixture_git(repo, "add", "--", path)
    fixture_git(repo, "commit", "-qm", "Add second module with an outer declaration")
    return fixture_git(repo, "rev-parse", "HEAD")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="outer", help="Exact lexical name, for example Counter.read")
    parser.add_argument("--path", help="Limit matches to this exact repository-relative path")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-symbol-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_symbol_fixture(repo)
        inventory = inventory_repository(repo, commit, allowed_paths=SYMBOL_PATHS)
        with export_snapshot(repo, commit, allowed_paths=SYMBOL_PATHS) as snapshot:
            table = SymbolTable("symbol-table-fixture", index_python_with_tree_sitter(snapshot, inventory))
    report = {
        "commit": commit,
        "name": args.name,
        "path": args.path,
        "symbol_count": len(table.records),
        "matches": [asdict(record) for record in table.resolve_exact(args.name, path=args.path)],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
