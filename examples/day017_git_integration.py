"""Export a review archive for a synthetic Git fixture."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from examples.day014_repository_snapshot import create_fixture, fixture_git
from forgemesh.application.git_review import ReviewIdentity, ReviewRejected, capture_review_base, export_review
from forgemesh.application.patches import propose_patch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Retain the archive at this path")
    stale = parser.add_mutually_exclusive_group()
    stale.add_argument("--stale-base", action="store_true")
    stale.add_argument("--stale-candidate", action="store_true")
    args = parser.parse_args()

    path = "src/stats.py"
    allowed = {path}
    with TemporaryDirectory(prefix="forgemesh-review-fixture-") as directory:
        root = Path(directory)
        source = root / "source"
        create_fixture(source)
        destination = args.output or root / "review.zip"
        with capture_review_base(source, selected_paths={path, "README.md"}) as base:
            original = base.snapshot.read_text(path)
            candidate = propose_patch(base.snapshot, path, original.replace("sum(values)", "sum(values, 0)"), allowed_paths=allowed)
            reviewed = ReviewIdentity(candidate.base_commit, candidate.diff_sha256)
            if args.stale_base:
                fixture_git(source, "commit", "--allow-empty", "-qm", "Move source HEAD after review")
            if args.stale_candidate:
                diff = candidate.diff.replace("sum(values, 0)", "sum(values, 1)")
                candidate = replace(candidate, diff=diff, diff_sha256=hashlib.sha256(diff.encode()).hexdigest())

            try:
                archive = export_review(base, candidate, reviewed, destination, allowed_paths=allowed)
            except ReviewRejected as error:
                print(json.dumps({"status": "rejected", "detail": str(error)}, indent=2))
                return 1
            with ZipFile(archive) as bundle:
                entries = bundle.namelist()
            print(json.dumps({
                "status": "exported", "archive": str(archive) if args.output else None,
                "entries": entries, "base_commit": reviewed.base_commit, "diff_sha256": reviewed.diff_sha256,
                "source_unchanged": (source / path).read_text(encoding="utf-8") == original,
            }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
