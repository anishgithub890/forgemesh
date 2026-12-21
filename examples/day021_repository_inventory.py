"""Inventory source metadata from a synthetic repository at a pinned commit."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.repository import inspect_repository, inventory_repository


APPROVED_PATHS = frozenset({
    ".env.fixture.py", "README.md", "ignored.py", "src/binary.py", "src/obsolete.py", "src/stats.py",
    "web/helper.js", "web/index.ts",
})


def create_inventory_fixture(repo: Path) -> tuple[str, str]:
    create_fixture(repo)
    (repo / "web").mkdir()
    (repo / "web/index.ts").write_text("export const total: number = 0;\n", encoding="utf-8")
    (repo / "web/helper.js").write_text("export const add = (x, y) => x + y;\n", encoding="utf-8")
    (repo / "src/obsolete.py").write_text("# Tracked before deletion\n", encoding="utf-8")
    (repo / "src/binary.py").write_bytes(b"synthetic\0binary\n")
    (repo / "src/unselected.py").write_text("# Outside the selected inventory scope\n", encoding="utf-8")
    (repo / ".env.fixture.py").write_text("FIXTURE_VALUE = 'synthetic'\n", encoding="utf-8")
    (repo / ".gitignore").write_text(".env\nignored.py\n", encoding="utf-8")
    fixture_git(repo, "add", "--", ".gitignore", ".env.fixture.py", "src", "web")
    fixture_git(repo, "commit", "-qm", "Populate inventory fixture")
    previous = inspect_repository(repo).head
    fixture_git(repo, "rm", "--quiet", "--", "src/obsolete.py")
    fixture_git(repo, "commit", "-qm", "Delete obsolete source")
    (repo / "ignored.py").write_text("# Ignored working file\n", encoding="utf-8")
    return previous, inspect_repository(repo).head


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", action="store_true", help="Inventory the commit before a source file was deleted")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-inventory-fixture-") as directory:
        repo = Path(directory) / "source"
        previous, current = create_inventory_fixture(repo)
        report = inventory_repository(repo, previous if args.previous else current, allowed_paths=APPROVED_PATHS)
        print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
