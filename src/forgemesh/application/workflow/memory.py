"""Persist source observation references and revalidate them when recalled."""

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import time
from typing import Literal

from forgemesh.repository import Snapshot, SnapshotError
from forgemesh.source_evidence import SourceCitation, VerifiedEvidence, read_citation, verify_evidence
from forgemesh.vector_index import IndexScope


@dataclass(frozen=True)
class SourceObservation:
    citation: SourceCitation
    origin_run_id: str
    created_at: float
    expires_at: float
    text: str
    origin: Literal["tool"] = "tool"
    trust: Literal["verified_source"] = "verified_source"


class ObservationStore:
    def __init__(self, path: Path, *, ttl_seconds: float, clock: Callable[[], float] = time):
        if not isfinite(ttl_seconds) or ttl_seconds <= 0:
            raise ValueError("Observation TTL must be positive and finite.")
        self.path = path
        self._ttl = ttl_seconds
        self._clock = clock
        with self._connection() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS source_observations (
                    repo_id TEXT NOT NULL,
                    base_commit TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    origin_run_id TEXT NOT NULL,
                    path TEXT NOT NULL,
                    start_byte INTEGER NOT NULL,
                    end_byte INTEGER NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    text_sha256 TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    PRIMARY KEY (repo_id, base_commit, chunk_id, origin_run_id)
                )
            """)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def remember(
        self, scope: IndexScope, snapshot: Snapshot, evidence: VerifiedEvidence, *, origin_run_id: str,
    ) -> SourceObservation:
        if not origin_run_id.strip():
            raise ValueError("An observation requires its originating run ID.")
        actual, = verify_evidence(scope, snapshot, (evidence.candidate,))
        if actual.citation != evidence.citation:
            raise SnapshotError("The observation citation does not match the verified evidence.")
        citation = actual.citation
        created = self._clock()
        expires = created + self._ttl
        if not isfinite(created) or not isfinite(expires) or expires <= created:
            raise ValueError("Observation timestamps must be finite and ordered.")
        with self._connection() as db:
            db.execute("DELETE FROM source_observations WHERE expires_at <= ?", (created,))
            db.execute("""
                INSERT INTO source_observations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (repo_id, base_commit, chunk_id, origin_run_id)
                DO UPDATE SET path = excluded.path, start_byte = excluded.start_byte, end_byte = excluded.end_byte,
                              start_line = excluded.start_line, end_line = excluded.end_line,
                              text_sha256 = excluded.text_sha256, created_at = excluded.created_at,
                              expires_at = excluded.expires_at
                """, (
                    citation.repo_id, citation.commit, citation.chunk_id, origin_run_id, citation.path,
                    citation.start_byte, citation.end_byte, citation.start_line, citation.end_line,
                    citation.text_sha256, created, expires,
                ))
        return SourceObservation(citation, origin_run_id, created, expires, actual.candidate.chunk.text)

    def recall(
        self, scope: IndexScope, snapshot: Snapshot, *, limit: int = 5,
    ) -> tuple[SourceObservation, ...]:
        if scope.commit != snapshot.commit:
            raise SnapshotError("Memory scope and snapshot must pin the same commit.")
        if type(limit) is not int or limit < 1:
            raise ValueError("Observation limit must be a positive integer.")
        now = self._clock()
        if not isfinite(now):
            raise ValueError("Observation clock must be finite.")
        with self._connection() as db:
            db.execute(
                "DELETE FROM source_observations WHERE repo_id = ? AND base_commit = ? AND expires_at <= ?",
                (scope.repo_id, scope.commit, now),
            )
            rows = db.execute("""
                SELECT chunk_id, origin_run_id, path, start_byte, end_byte, start_line, end_line,
                       text_sha256, created_at, expires_at
                FROM source_observations
                WHERE repo_id = ? AND base_commit = ? AND created_at <= ? AND expires_at > ?
                ORDER BY created_at DESC, chunk_id, origin_run_id
                LIMIT ?
                """, (scope.repo_id, scope.commit, now, now, limit)).fetchall()

        observations = []
        for chunk_id, run_id, path, start, end, first, last, digest, created, expires in rows:
            citation = SourceCitation(
                chunk_id, scope.repo_id, scope.commit, path, start, end, first, last, digest,
            )
            text = read_citation(scope, snapshot, citation)
            observations.append(SourceObservation(citation, run_id, created, expires, text))
        return tuple(observations)

    def forget(self, scope: IndexScope, chunk_id: str) -> int:
        """Delete observations for this citation within the specified repository and revision."""
        with self._connection() as db:
            return db.execute(
                "DELETE FROM source_observations WHERE repo_id = ? AND base_commit = ? AND chunk_id = ?",
                (scope.repo_id, scope.commit, chunk_id),
            ).rowcount
