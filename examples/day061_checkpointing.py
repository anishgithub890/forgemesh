"""Resume a local run with SQLite checkpoints and independent fixture receipts."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from forgemesh.application.workflow.checkpointing import Checkpoint, CheckpointStore
from forgemesh.application.workflow.state_machine import Stage


ACTIONS = ("research", "review")


def receipt_bytes(state: Checkpoint) -> bytes:
    return json.dumps({
        "run_id": state.run_id, "action": state.pending_action, "action_id": state.action_id,
    }, sort_keys=True).encode()


def perform_action(state: Checkpoint, directory: Path) -> str:
    receipt = receipt_bytes(state)
    # A duplicate dispatch of the same intent fails rather than replacing its receipt.
    with (directory / state.action_id).open("xb") as output:
        output.write(receipt)
    return sha256(receipt).hexdigest()


def recover_receipt(state: Checkpoint, directory: Path) -> str | None:
    path = directory / state.action_id
    if not path.is_file():
        return None
    receipt = path.read_bytes()
    return sha256(receipt).hexdigest() if receipt == receipt_bytes(state) else None


def resume_fixture(store: CheckpointStore, state: Checkpoint, receipts: Path) -> Checkpoint:
    if state.stage not in (Stage.QUEUED, Stage.ACTING):
        return state
    if state.pending_action is not None:
        state = store.reconcile(state, recover_receipt(state, receipts))
        if state.stage == Stage.UNRESOLVED:
            return state
    for action in ACTIONS[state.completed_actions:]:
        intent = store.begin_action(state, action)
        state = store.complete_action(intent, perform_action(intent, receipts))
    return store.finish(state)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("normal", "uncertain", "reconcile"), default="normal")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="forgemesh-checkpoint-fixture-") as temporary:
        root = Path(temporary)
        receipts = root / "receipts"
        receipts.mkdir()
        database = root / "checkpoints.sqlite"
        started = perf_counter()
        store = CheckpointStore(database)
        state = store.create("demo-run", "fixture", "a" * 40)
        first = store.begin_action(state, "research")
        state = store.complete_action(first, perform_action(first, receipts))

        if args.case != "normal":
            state = store.begin_action(state, "review")
            if args.case == "reconcile":
                perform_action(state, receipts)
        # Simulate a process interruption by reopening the committed checkpoint.
        store = CheckpointStore(database)
        state = store.load("demo-run")
        resumed_completed = state.completed_actions
        state = resume_fixture(store, state, receipts)

        report = {
            "stage": state.stage,
            "completed_on_resume": resumed_completed,
            "completed_actions": state.completed_actions,
            "pending_action": state.pending_action,
            "external_receipts": len(list(receipts.iterdir())),
            "events": [event.kind for event in store.events(state.run_id)],
            "elapsed_ms": round((perf_counter() - started) * 1000, 3),
        }
    print(json.dumps(report, indent=2))
    expected = "unresolved" if args.case == "uncertain" else "finished"
    return 0 if report["stage"] == expected and report["external_receipts"] == report["completed_actions"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
