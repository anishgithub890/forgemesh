"""Propose a unified diff for an offline synthetic repository snapshot."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day014_repository_snapshot import create_fixture
from forgemesh.application.patches import PatchRejected, propose_patch, validate_patch
from forgemesh.repository import export_snapshot


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forbidden-path", action="store_true", help="Exercise rejection of changed patch headers")
    args = parser.parse_args()
    path = "src/stats.py"
    with TemporaryDirectory(prefix="forgemesh-patch-fixture-") as directory:
        source = Path(directory) / "source"
        commit = create_fixture(source)
        with export_snapshot(source, commit, allowed_paths={path}) as snapshot:
            base = snapshot.read_text(path)
            candidate = propose_patch(snapshot, path, base.replace("sum(values)", "sum(values, 0)"), allowed_paths={path})
            if args.forbidden_path:
                diff = candidate.diff.replace("a/src/stats.py", "a/../outside.py").replace("b/src/stats.py", "b/../outside.py")
                try:
                    validate_patch(snapshot, path, diff, allowed_paths={path})
                except PatchRejected as error:
                    print(json.dumps({"status": "rejected", "detail": str(error)}, indent=2))
                    return 1
                raise AssertionError("Forbidden patch path unexpectedly accepted")
            unchanged = (source / path).read_text(encoding="utf-8") == snapshot.read_text(path) == base
            report = {"status": "accepted", "sources_unchanged": unchanged, "candidate": asdict(candidate)}
        report["workspace_removed"] = not snapshot.root.exists()
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
