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


class CheckpointCorrupt(CheckpointConflict):
    """The persisted state is inconsistent with its action history."""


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

    def load(
        self, run_id: str, *, repo_id: str | None = None, base_commit: str | None = None,
    ) -> Checkpoint:
        if (repo_id is None) != (base_commit is None):
            raise ValueError("Recovery scope needs both repository and base commit.")
        with self._connection() as db:
            db.execute("BEGIN")
            state = self._load(db, run_id)
            if repo_id is not None and (state.repo_id, state.base_commit) != (repo_id, base_commit):
                raise CheckpointCorrupt("Checkpoint scope does not match the recovery request.")
            return state

    @staticmethod
    def _load(db: sqlite3.Connection, run_id: str) -> Checkpoint:
        row = db.execute(
            "SELECT repo_id, base_commit, stage, version, completed_actions, pending_action, action_id "
            "FROM checkpoint_runs WHERE run_id = ?", (run_id,),
        ).fetchone()
        if row is None:
            raise KeyError(run_id)
        try:
            state = Checkpoint(run_id, row[0], row[1], Stage(row[2]), *row[3:])
        except ValueError as error:
            raise CheckpointCorrupt("Checkpoint contains an unknown workflow stage.") from error
        _validate_history(state, CheckpointStore._events(db, run_id))
        return state

    def events(self, run_id: str) -> tuple[CheckpointEvent, ...]:
        with self._connection() as db:
            return self._events(db, run_id)

    @staticmethod
    def _events(db: sqlite3.Connection, run_id: str) -> tuple[CheckpointEvent, ...]:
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


def _matches_pending(state: Checkpoint, event: CheckpointEvent) -> bool:
    return (
        state.stage == Stage.ACTING
        and state.pending_action is not None
        and (event.action, event.action_id) == (state.pending_action, state.action_id)
    )


def _validate_history(state: Checkpoint, events: tuple[CheckpointEvent, ...]) -> None:
    """Reconstruct progress from committed intents and their matching outcomes."""
    if (
        not isinstance(state.repo_id, str) or not state.repo_id.strip()
        or not isinstance(state.base_commit, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", state.base_commit)
        or type(state.version) is not int or type(state.completed_actions) is not int
        or not events or state.version != len(events) - 1
        or events[0] != CheckpointEvent(0, "created", None, None, None)
    ):
        raise CheckpointCorrupt("Checkpoint history is missing or inconsistent.")

    replayed = Checkpoint(state.run_id, state.repo_id, state.base_commit)
    used_ids: set[str] = set()
    for sequence, event in enumerate(events[1:], 1):
        if event.sequence != sequence:
            raise CheckpointCorrupt("Checkpoint event sequence is not contiguous.")
        if event.kind == "intent":
            if (
                replayed.stage not in (Stage.QUEUED, Stage.ACTING) or replayed.pending_action is not None
                or not isinstance(event.action, str) or not event.action.strip()
                or not isinstance(event.action_id, str) or not re.fullmatch(r"[0-9a-f]{32}", event.action_id)
                or event.action_id in used_ids or event.output_sha256 is not None
            ):
                raise CheckpointCorrupt("Checkpoint contains an invalid action intent.")
            used_ids.add(event.action_id)
            replayed = replace(replayed, stage=Stage.ACTING, pending_action=event.action, action_id=event.action_id)
        elif event.kind in ("completed", "reconciled"):
            if (
                not _matches_pending(replayed, event) or not isinstance(event.output_sha256, str)
                or not re.fullmatch(r"[0-9a-f]{64}", event.output_sha256)
            ):
                raise CheckpointCorrupt("Checkpoint contains a completion without matching intent.")
            replayed = replace(
                replayed, completed_actions=replayed.completed_actions + 1, pending_action=None, action_id=None,
            )
        elif event.kind == "uncertain":
            if not _matches_pending(replayed, event) or event.output_sha256 is not None:
                raise CheckpointCorrupt("Checkpoint contains an invalid uncertain outcome.")
            replayed = replace(replayed, stage=Stage.UNRESOLVED)
        elif event.kind == "finished":
            if (
                replayed.stage != Stage.ACTING or replayed.pending_action is not None or not replayed.completed_actions
                or (event.action, event.action_id, event.output_sha256) != (None, None, None)
            ):
                raise CheckpointCorrupt("Checkpoint contains an invalid terminal event.")
            replayed = replace(replayed, stage=Stage.FINISHED)
        else:
            raise CheckpointCorrupt("Checkpoint contains an unknown event.")
        replayed = replace(replayed, version=sequence)
    if replayed != state:
        raise CheckpointCorrupt("Checkpoint state does not match committed action history.")
