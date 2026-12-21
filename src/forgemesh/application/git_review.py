"""Export a pinned patch and base manifest for offline review."""

import hashlib
import json
import os
from collections.abc import Collection, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo

from forgemesh.application.patches import PatchCandidate, PatchRejected, validate_patch
from forgemesh.repository import Snapshot, SnapshotError, export_snapshot, inspect_repository


class ReviewRejected(ValueError):
    """The candidate, source checkout, or destination cannot be exported."""


@dataclass(frozen=True)
class ReviewBase:
    source_root: Path
    snapshot: Snapshot


@dataclass(frozen=True)
class ReviewIdentity:
    base_commit: str
    diff_sha256: str


@contextmanager
def capture_review_base(repo: Path, *, selected_paths: Collection[str]) -> Iterator[ReviewBase]:
    source = inspect_repository(repo)
    with export_snapshot(source.root, source.head, allowed_paths=selected_paths) as snapshot:
        yield ReviewBase(source.root, snapshot)


def _check_source(base: ReviewBase) -> None:
    try:
        source = inspect_repository(base.source_root)
    except SnapshotError as error:
        raise ReviewRejected(f"Could not verify the source checkout: {error}") from error
    if source.root != base.source_root or source.head != base.snapshot.commit:
        raise ReviewRejected("Source checkout no longer matches the reviewed base commit.")
    if source.dirty:
        raise ReviewRejected("Source checkout is dirty. Review the change against a clean base.")


def export_review(
    base: ReviewBase,
    candidate: PatchCandidate,
    reviewed: ReviewIdentity,
    destination: Path,
    *,
    allowed_paths: Collection[str],
) -> Path:
    if candidate.base_commit != reviewed.base_commit or base.snapshot.commit != reviewed.base_commit:
        raise ReviewRejected("Candidate base does not match the reviewed base commit.")
    try:
        diff = candidate.diff.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ReviewRejected("Candidate diff must be UTF-8 text.") from error
    if candidate.diff_sha256 != reviewed.diff_sha256 or hashlib.sha256(diff).hexdigest() != reviewed.diff_sha256:
        raise ReviewRejected("Candidate diff does not match the reviewed hash.")

    _check_source(base)
    try:
        for file in base.snapshot.files:
            base.snapshot.read_text(file.path)
        validated = validate_patch(base.snapshot, candidate.path, candidate.diff, allowed_paths=allowed_paths)
    except (SnapshotError, PatchRejected) as error:
        raise ReviewRejected(str(error)) from error
    if validated != candidate:
        raise ReviewRejected("Candidate metadata does not match the validated patch.")

    if not destination.name:
        raise ReviewRejected("Choose a filename for the review archive.")
    try:
        target = destination.parent.resolve(strict=True) / destination.name
    except OSError as error:
        raise ReviewRejected("The review archive's parent directory is unavailable.") from error
    if target.is_relative_to(base.source_root.resolve()) or target.is_relative_to(base.snapshot.root.resolve()):
        raise ReviewRejected("Export the review archive outside the source checkout and snapshot.")

    candidate_metadata = asdict(validated)
    del candidate_metadata["diff"]
    manifest = {
        "format": "forgemesh-review-v1",
        "base": {"commit": base.snapshot.commit, "files": [asdict(file) for file in base.snapshot.files]},
        "reviewed": asdict(reviewed),
        "candidate": candidate_metadata,
    }

    try:
        with TemporaryDirectory(prefix=".forgemesh-review-", dir=target.parent) as staging:
            archive = Path(staging) / "review.zip"
            with ZipFile(archive, "x") as bundle:
                bundle.writestr(ZipInfo("manifest.json"), json.dumps(manifest, indent=2) + "\n")
                bundle.writestr(ZipInfo("candidate.patch"), diff)
            _check_source(base)
            os.link(archive, target)
    except FileExistsError as error:
        raise ReviewRejected("The review archive destination already exists.") from error
    except OSError as error:
        raise ReviewRejected("Could not write the review archive.") from error
    return target
