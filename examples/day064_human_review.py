"""Record local consent and export only the approved statistics patch."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

from examples.day019_independent_tests import create_statistics_fixture
from examples.day042_rate_limiting import Clock
from forgemesh.application.git_review import capture_review_base
from forgemesh.application.patches import propose_patch
from forgemesh.application.verification import verify_fixture_candidate
from forgemesh.application.workflow.approval import ApprovalDenied, ApprovalStore
from forgemesh.executor import MacOSFixtureExecutor
from forgemesh.repository import inspect_repository
from forgemesh.verification_fixture import REPAIRED_SOURCE, SOURCE_PATH


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "stale", "expired"), default="normal")
    args = parser.parse_args()
    clock = Clock()
    with TemporaryDirectory(prefix="forgemesh-approval-fixture-") as directory:
        root = Path(directory)
        repo = root / "source"
        commit = create_statistics_fixture(repo)
        target = root / "review.zip"
        database = root / "approvals.sqlite"
        with capture_review_base(repo, selected_paths={SOURCE_PATH}) as base:
            candidate = propose_patch(base.snapshot, SOURCE_PATH, REPAIRED_SOURCE, allowed_paths={SOURCE_PATH})
            verification = verify_fixture_candidate(base.snapshot, candidate, MacOSFixtureExecutor())
            store = ApprovalStore(database, clock=clock)
            started = perf_counter()
            approval = store.approve(
                base, candidate, verification, run_id="fixture-run", actor="fixture-human",
                destination=target, ttl_seconds=5,
            )
            store = ApprovalStore(database, clock=clock)
            if args.case == "stale":
                candidate = propose_patch(
                    base.snapshot, SOURCE_PATH, REPAIRED_SOURCE.replace("return 0.0", "return 1.0"),
                    allowed_paths={SOURCE_PATH},
                )
            elif args.case == "expired":
                clock.now = 5
            try:
                archive = store.export(
                    approval.approval_id, base, candidate, run_id="fixture-run", actor="fixture-human",
                    destination=target, allowed_paths={SOURCE_PATH},
                )
            except ApprovalDenied as error:
                report = {"status": "denied", "detail": str(error), "archive_exists": target.exists()}
            else:
                with ZipFile(archive) as bundle:
                    digest = sha256(bundle.read("candidate.patch")).hexdigest()
                report = {
                    "status": "exported", "patch_sha256": digest,
                    "hash_matches_approval": digest == approval.diff_sha256,
                }
            report["consumed"] = store.load(approval.approval_id).consumed_at is not None
            report["elapsed_ms"] = round((perf_counter() - started) * 1000, 3)
            source = inspect_repository(repo)
            report["source_unchanged"] = source.head == commit and not source.dirty
    print(json.dumps(report, indent=2))
    if args.case == "normal":
        return 0 if report["status"] == "exported" and report["hash_matches_approval"] and report["consumed"] else 1
    return 0 if report["status"] == "denied" and not report["archive_exists"] and not report["consumed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
