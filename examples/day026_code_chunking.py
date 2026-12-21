"""Compare line and declaration chunks from a pinned Python snapshot."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.repository import export_snapshot, inventory_repository


VALID = "src/chunks.py"
BROKEN = "src/broken.py"
PATHS = frozenset({VALID, BROKEN})
SOURCE = '''\
# Fixture module
def café(value: int) -> int:
    """Explain the calculation.
    Preserve this docstring."""
    factor = (
        2
        + 3
    )
    def inner(step):
        return step + factor
    first = inner(value)
    return first

def tiny():
    return "é"'''


def create_chunk_fixture(repo: Path) -> str:
    create_fixture(repo)
    (repo / VALID).write_bytes(SOURCE.replace("\n", "\r\n").encode("utf-8"))
    (repo / BROKEN).write_text("def unfinished(:\n# fallback evidence\n", encoding="utf-8")
    fixture_git(repo, "add", "--", *sorted(PATHS))
    fixture_git(repo, "commit", "-qm", "Add code chunking fixture")
    return fixture_git(repo, "rev-parse", "HEAD")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-lines", type=int, default=4)
    parser.add_argument("--overlap", type=int, default=1)
    args = parser.parse_args()
    try:
        with TemporaryDirectory(prefix="forgemesh-chunk-fixture-") as directory:
            repo = Path(directory) / "source"
            commit = create_chunk_fixture(repo)
            inventory = inventory_repository(repo, commit, allowed_paths=PATHS)
            with export_snapshot(repo, commit, allowed_paths=PATHS) as snapshot:
                files = chunk_python_snapshot(
                    "chunk-fixture", snapshot, inventory, max_lines=args.max_lines, overlap=args.overlap,
                )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"commit": commit, "files": [asdict(file) for file in files]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
