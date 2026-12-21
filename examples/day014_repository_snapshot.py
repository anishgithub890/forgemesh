"""Export an exact commit from a temporary synthetic Git repository."""

import argparse
import json
import os
import subprocess
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from forgemesh.repository import SnapshotError, export_snapshot, inspect_repository


def fixture_git(repo: Path, *args: str) -> str:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(
        GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_DATE="2000-01-01T00:00:00Z", GIT_COMMITTER_DATE="2000-01-01T00:00:00Z",
    )
    return subprocess.check_output(
        ["git", "-c", f"core.hooksPath={os.devnull}", "-c", "commit.gpgSign=false",
         "-c", "user.name=ForgeMesh Fixture", "-c", "user.email=fixture@example.invalid",
         "-C", str(repo), *args],
        env=env, text=True,
    ).strip()


def create_fixture(repo: Path) -> str:
    repo.mkdir()
    fixture_git(repo, "init", "--quiet", "--template=", "--initial-branch=main")
    (repo / "src").mkdir()
    (repo / "src/stats.py").write_text("def total(values):\n    return sum(values)\n", encoding="utf-8")
    (repo / "README.md").write_text("# Synthetic statistics fixture\n", encoding="utf-8")
    (repo / ".gitignore").write_text(".env\n", encoding="utf-8")
    fixture_git(repo, "add", "--", ".gitignore", "README.md", "src/stats.py")
    fixture_git(repo, "commit", "--quiet", "-m", "Create snapshot fixture")
    return inspect_repository(repo).head


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dirty", action="store_true", help="Verify rejection of a modified fixture")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-source-fixture-") as directory:
        repo = Path(directory) / "source"
        commit = create_fixture(repo)
        if args.dirty:
            (repo / "src/stats.py").write_text("# Uncommitted edit\n", encoding="utf-8")
        try:
            with export_snapshot(repo, commit, allowed_paths={"src/stats.py"}) as snapshot:
                report = {
                    "status": "exported", "commit": snapshot.commit,
                    "files": [asdict(file) for file in snapshot.files],
                }
        except SnapshotError as error:
            print(json.dumps({"status": "rejected", "detail": str(error)}, indent=2))
            return 1
        report["workspace_removed"] = not snapshot.root.exists()
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
