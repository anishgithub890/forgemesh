"""Atomic local checkpoints and action intent for a single workflow run."""

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from forgemesh.application.workflow.state_machine import Stage, transition


class CheckpointConflict(ValueError):
    """The checkpoint is stale or the requested action conflicts with run state."""


@dataclass(frozen=True)
class Checkpoint:
    run_id: str
    repo_id: str
    base_commit: str
    stage: Stage = Stage.QUEUED
    version: int = 0
    completed_actions: int = 0
    pending_action: str | None = None
    action_id: str | None = None


@dataclass(frozen=True)
class CheckpointEvent:
    sequence: int
    kind: str
    action: str | None
    action_id: str | None
    output_sha256: str | None


class CheckpointStore:
    def __init__(self, path: Path):
        self.path = path
        with self._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS checkpoint_runs (
                    run_id TEXT PRIMARY KEY,
                    repo_id TEXT NOT NULL,
                    base_commit TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    completed_actions INTEGER NOT NULL,
                    pending_action TEXT,
                    action_id TEXT
                );
                CREATE TABLE IF NOT EXISTS checkpoint_events (
                    run_id TEXT NOT NULL REFERENCES checkpoint_runs(run_id),
                    sequence INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    action TEXT,
                    action_id TEXT,
                    output_sha256 TEXT,
                    PRIMARY KEY (run_id, sequence)
                );
            """)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    def create(self, run_id: str, repo_id: str, base_commit: str) -> Checkpoint:
        if not run_id.strip() or not repo_id.strip() or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", base_commit):
            raise ValueError("A run ID, repository ID and full Git commit are required.")
        state = Checkpoint(run_id, repo_id, base_commit)
        with self._connection() as db:
            db.execute(
                "INSERT INTO checkpoint_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, repo_id, base_commit, state.stage, 0, 0, None, None),
            )
            self._event(db, state, "created")
        return state

    def load(self, run_id: str) -> Checkpoint:
        with self._connection() as db:
            return self._load(db, run_id)

    @staticmethod
    def _load(db: sqlite3.Connection, run_id: str) -> Checkpoint:
        row = db.execute(
            "SELECT repo_id, base_commit, stage, version, completed_actions, pending_action, action_id "
            "FROM checkpoint_runs WHERE run_id = ?", (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(run_id)
        return Checkpoint(run_id, row[0], row[1], Stage(row[2]), *row[3:])

    def events(self, run_id: str) -> tuple[CheckpointEvent, ...]:
        with self._connection() as db:
            rows = db.execute(
                "SELECT sequence, kind, action, action_id, output_sha256 "
                "FROM checkpoint_events WHERE run_id = ? ORDER BY sequence", (run_id,),
            )
            return tuple(CheckpointEvent(*row) for row in rows)

    def begin_action(self, state: Checkpoint, action: str) -> Checkpoint:
        if state.pending_action is not None or state.stage not in (Stage.QUEUED, Stage.ACTING):
            raise CheckpointConflict("A pending or terminal run cannot start another action.")
        if not action.strip():
            raise ValueError("An action name is required.")
        stage = transition(state.stage, Stage.ACTING) if state.stage == Stage.QUEUED else state.stage
        updated = replace(state, stage=stage, pending_action=action, action_id=uuid4().hex)
        return self._change(state, updated, "intent")

    def complete_action(self, state: Checkpoint, output_sha256: str) -> Checkpoint:
        return self._complete(state, output_sha256, "completed")

    def reconcile(self, state: Checkpoint, output_sha256: str | None) -> Checkpoint:
        """Record independently confirmed completion or stop an uncertain action."""
        self._require_pending(state)
        if output_sha256 is not None:
            return self._complete(state, output_sha256, "reconciled")
        updated = replace(state, stage=transition(state.stage, Stage.UNRESOLVED))
        return self._change(state, updated, "uncertain")

    def finish(self, state: Checkpoint) -> Checkpoint:
        if state.pending_action is not None or not state.completed_actions:
            raise CheckpointConflict("The run has unfinished actions.")
        updated = replace(state, stage=transition(state.stage, Stage.FINISHED))
        return self._change(state, updated, "finished")

    @staticmethod
    def _require_pending(state: Checkpoint) -> None:
        if state.stage != Stage.ACTING or state.pending_action is None or state.action_id is None:
            raise CheckpointConflict("The run has no active action to complete.")

    def _complete(self, state: Checkpoint, output_sha256: str, kind: str) -> Checkpoint:
        self._require_pending(state)
        if not re.fullmatch(r"[0-9a-f]{64}", output_sha256):
            raise ValueError("A SHA-256 receipt reference is required.")
        updated = replace(state, completed_actions=state.completed_actions + 1, pending_action=None, action_id=None)
        return self._change(state, updated, kind, output_sha256)

    def _change(
        self, state: Checkpoint, updated: Checkpoint, kind: str, output_sha256: str | None = None,
    ) -> Checkpoint:
        updated = replace(updated, version=state.version + 1)
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if self._load(db, state.run_id) != state:
                raise CheckpointConflict("The checkpoint changed. Reload the run before continuing.")
            db.execute(
                "UPDATE checkpoint_runs SET stage = ?, version = ?, completed_actions = ?, "
                "pending_action = ?, action_id = ? WHERE run_id = ? AND version = ?",
                (updated.stage, updated.version, updated.completed_actions, updated.pending_action,
                 updated.action_id, state.run_id, state.version),
            )
            action_state = updated if kind == "intent" else state
            self._event(db, updated, kind, action_state.pending_action, action_state.action_id, output_sha256)
        return updated

    @staticmethod
    def _event(
        db: sqlite3.Connection, state: Checkpoint, kind: str, action: str | None = None,
        action_id: str | None = None, output_sha256: str | None = None,
    ) -> None:
        db.execute(
            "INSERT INTO checkpoint_events VALUES (?, ?, ?, ?, ?, ?)",
            (state.run_id, state.version, kind, action, action_id, output_sha256),
        )
