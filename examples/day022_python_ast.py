"""Index Python declarations from a synthetic, pinned Git snapshot."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.python_ast import index_python_snapshot
from forgemesh.repository import export_snapshot, inspect_repository, inventory_repository


DECLARATIONS = """\
def outer(value: int) -> int:
    def inner(step=1, /):
        return value + step
    return inner()

class Counter(Base, metaclass=Registry):
    @trace
    async def read(self, *, label="café") -> str:
        return label
"""
BROKEN = "def unfinished(:\n" + "# Fixture line\n" * 20
APPROVED_PATHS = frozenset({"src/symbols.py", "src/broken.py", "src/helper.ts"})


def create_ast_fixture(repo: Path) -> str:
    create_fixture(repo)
    (repo / "src/symbols.py").write_text(DECLARATIONS, encoding="utf-8")
    (repo / "src/broken.py").write_text(BROKEN, encoding="utf-8")
    (repo / "src/helper.ts").write_text("export const total = 0;\n", encoding="utf-8")
    fixture_git(repo, "add", "--", *sorted(APPROVED_PATHS))
    fixture_git(repo, "commit", "-qm", "Add Python AST fixture")
    return inspect_repository(repo).head


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-ast-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_ast_fixture(repo)
        inventory = inventory_repository(repo, commit, allowed_paths=APPROVED_PATHS)
        with export_snapshot(repo, commit, allowed_paths=APPROVED_PATHS) as snapshot:
            report = index_python_snapshot(snapshot, inventory)
        print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
