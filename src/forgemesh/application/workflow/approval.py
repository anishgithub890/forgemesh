"""Persist action-specific local human approval for a one-shot patch export."""

import hashlib
import sqlite3
from collections.abc import Callable, Collection, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import time
from uuid import uuid4

from forgemesh.application.git_review import ReviewBase, ReviewIdentity, ReviewRejected, export_review
from forgemesh.application.patches import PatchCandidate
from forgemesh.application.verification import VerificationReport


class ApprovalDenied(ReviewRejected):
    """The requested export is outside an active approval."""


@dataclass(frozen=True)
class Approval:
    approval_id: str
    run_id: str
    actor: str
    source_root: str
    base_commit: str
    diff_sha256: str
    destination: str
    issued_at: float
    expires_at: float
    consumed_at: float | None = None
    action: str = "export_review"


def _identity(base: ReviewBase, candidate: PatchCandidate) -> ReviewIdentity:
    if candidate.base_commit != base.snapshot.commit:
        raise ApprovalDenied("Candidate base does not match the pinned source.")
    try:
        actual = hashlib.sha256(candidate.diff.encode("utf-8")).hexdigest()
    except UnicodeEncodeError as error:
        raise ApprovalDenied("Candidate diff is not UTF-8.") from error
    if actual != candidate.diff_sha256:
        raise ApprovalDenied("Candidate diff does not match its hash.")
    return ReviewIdentity(base.snapshot.commit, actual)


def _destination(base: ReviewBase, destination: Path) -> Path:
    if not destination.name:
        raise ApprovalDenied("An export filename is required.")
    try:
        target = destination.parent.resolve(strict=True) / destination.name
    except OSError as error:
        raise ApprovalDenied("The export destination is unavailable.") from error
    if target.is_relative_to(base.source_root.resolve()) or target.is_relative_to(base.snapshot.root.resolve()):
        raise ApprovalDenied("The export destination must be outside the source and snapshot.")
    return target


class ApprovalStore:
    def __init__(self, path: Path, *, clock: Callable[[], float] = time):
        self.path = path
        self._clock = clock
        with self._connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS patch_approvals (
                    approval_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    source_root TEXT NOT NULL,
                    base_commit TEXT NOT NULL,
                    diff_sha256 TEXT NOT NULL,
                    destination TEXT NOT NULL,
                    issued_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    consumed_at REAL,
                    action TEXT NOT NULL CHECK (action = 'export_review')
                )
            """)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def approve(
        self, base: ReviewBase, candidate: PatchCandidate, verification: VerificationReport, *,
        run_id: str, actor: str, destination: Path, ttl_seconds: float,
    ) -> Approval:
        """Record a local caller's explicit consent to export the verified patch."""
        if not run_id.strip() or not actor.strip():
            raise ValueError("An approval requires its run and actor.")
        if not isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("Approval TTL must be positive and finite.")
        identity = _identity(base, candidate)
        if verification.verdict != "verified" or (
            verification.base_commit, verification.candidate_sha256
        ) != (identity.base_commit, identity.diff_sha256):
            raise ApprovalDenied("Approval requires matching independent verification.")
        target = _destination(base, destination)
        issued = self._clock()
        expires = issued + ttl_seconds
        if not isfinite(issued) or not isfinite(expires) or expires <= issued:
            raise ValueError("Approval timestamps must be finite and ordered.")
        approval = Approval(
            uuid4().hex, run_id, actor, str(base.source_root.resolve()), identity.base_commit,
            identity.diff_sha256, str(target), issued, expires,
        )
        with self._connection() as db:
            db.execute(
                "INSERT INTO patch_approvals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (approval.approval_id, approval.run_id, approval.actor, approval.source_root,
                 approval.base_commit, approval.diff_sha256, approval.destination, approval.issued_at,
                 approval.expires_at, approval.consumed_at, approval.action),
            )
        return approval

    @staticmethod
    def _load(db: sqlite3.Connection, approval_id: str) -> Approval:
        row = db.execute(
            "SELECT approval_id, run_id, actor, source_root, base_commit, diff_sha256, destination, "
            "issued_at, expires_at, consumed_at, action FROM patch_approvals WHERE approval_id = ?",
            (approval_id,),
        ).fetchone()
        if row is None:
            raise ApprovalDenied("Approval was not found.")
        return Approval(*row)

    def load(self, approval_id: str) -> Approval:
        with self._connection() as db:
            return self._load(db, approval_id)

    def export(
        self, approval_id: str, base: ReviewBase, candidate: PatchCandidate, *,
        run_id: str, actor: str, destination: Path, allowed_paths: Collection[str],
    ) -> Path:
        """Atomically consume consent before invoking the existing patch exporter."""
        identity = _identity(base, candidate)
        target = _destination(base, destination)
        requested = (run_id, actor, str(base.source_root.resolve()), identity.base_commit,
                     identity.diff_sha256, str(target))
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            approval = self._load(db, approval_id)
            approved = (approval.run_id, approval.actor, approval.source_root, approval.base_commit,
                        approval.diff_sha256, approval.destination)
            if requested != approved or approval.action != "export_review":
                raise ApprovalDenied("The requested export does not match the approved action and scope.")
            now = self._clock()
            if not isfinite(now) or not approval.issued_at <= now < approval.expires_at:
                raise ApprovalDenied("Approval has expired or its clock is invalid.")
            if approval.consumed_at is not None:
                raise ApprovalDenied("Approval has already been consumed.")
            db.execute("UPDATE patch_approvals SET consumed_at = ? WHERE approval_id = ?", (now, approval_id))

        return export_review(base, candidate, identity, target, allowed_paths=allowed_paths)
