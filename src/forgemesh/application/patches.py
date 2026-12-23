"""Create and validate plain, single-file patch proposals against a snapshot."""

import hashlib
import re
from collections.abc import Collection
from dataclasses import dataclass
from difflib import unified_diff
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from forgemesh.repository import MAX_FILE_BYTES, Snapshot, SnapshotError, _git


MAX_PATCH_BYTES = 16 * 1024
MAX_CHANGED_LINES = 50
MAX_HUNKS = 10
HUNK = re.compile(r"@@ -[0-9]{1,9}(?:,([0-9]{1,9}))? \+[0-9]{1,9}(?:,([0-9]{1,9}))? @@(?: .*)?")


class PatchRejected(ValueError):
    """A proposed diff failed the patch policy or applicability check."""


class ProposePatchAction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    type: Literal["propose_patch"]
    path: Annotated[str, Field(min_length=1, max_length=256)]
    diff: Annotated[str, Field(min_length=1, max_length=MAX_PATCH_BYTES)]


@dataclass(frozen=True)
class PatchCandidate:
    base_commit: str
    path: str
    base_sha256: str
    diff_sha256: str
    hunks: int
    additions: int
    deletions: int
    diff: str


def _base_text(snapshot: Snapshot, path: str, allowed_paths: Collection[str]) -> str:
    if isinstance(allowed_paths, str) or path not in allowed_paths or any(ord(character) < 32 for character in path):
        raise PatchRejected("Patch path is outside the approved edit scope.")
    try:
        text = snapshot.read_text(path)
    except SnapshotError as error:
        raise PatchRejected(str(error)) from error
    if not text.endswith("\n") or "\r" in text:
        raise PatchRejected("Patch targets must be LF-terminated text files.")
    return text


def _patch_stats(diff: str, path: str) -> tuple[int, int, int]:
    if not diff.endswith("\n") or "\0" in diff or "\r" in diff:
        raise PatchRejected("Patch must be newline-terminated unified text.")
    lines = diff[:-1].split("\n")
    if lines[:2] != [f"--- a/{path}", f"+++ b/{path}"]:
        raise PatchRejected("Patch headers must name the single approved file.")

    old_left = new_left = hunks = additions = deletions = 0
    for line in lines[2:]:
        header = HUNK.fullmatch(line)
        if header is not None:
            if old_left or new_left:
                raise PatchRejected("Malformed patch hunk: line counts do not match.")
            old_left, new_left = (int(count) if count is not None else 1 for count in header.groups())
            if not (old_left or new_left):
                raise PatchRejected("Malformed patch hunk: empty line ranges.")
            hunks += 1
        else:
            if not line or line[0] not in " +-" or not (old_left or new_left):
                raise PatchRejected("Malformed patch hunk or extra patch content.")
            prefix = line[0]
            old_left -= prefix in " -"
            new_left -= prefix in " +"
            additions += prefix == "+"
            deletions += prefix == "-"
            if old_left < 0 or new_left < 0:
                raise PatchRejected("Malformed patch hunk: line counts do not match.")

    if old_left or new_left or not hunks or not (additions or deletions):
        raise PatchRejected("Patch must contain complete hunks with at least one change.")
    if hunks > MAX_HUNKS or additions + deletions > MAX_CHANGED_LINES:
        raise PatchRejected("Patch exceeds the hunk or changed-line limit.")
    return hunks, additions, deletions


def validate_patch(
    snapshot: Snapshot, path: str, diff: str, *, allowed_paths: Collection[str]
) -> PatchCandidate:
    base = _base_text(snapshot, path, allowed_paths).encode("utf-8")
    try:
        encoded = diff.encode("utf-8")
    except UnicodeEncodeError as error:
        raise PatchRejected("Patch must be UTF-8 text.") from error
    if len(encoded) > MAX_PATCH_BYTES:
        raise PatchRejected("Patch exceeds the byte limit.")
    hunks, additions, deletions = _patch_stats(diff, path)

    with TemporaryDirectory(prefix="forgemesh-patch-check-") as directory:
        root = Path(directory)
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base)
        try:
            stats = _git(
                root, "apply", "--check", "--numstat", "-z", "--", "-",
                input_data=encoded, isolated=True,
            )
        except SnapshotError as error:
            raise PatchRejected("Patch does not apply cleanly to the pinned snapshot.") from error
        if stats != f"{additions}\t{deletions}\t{path}\0".encode("utf-8"):
            raise PatchRejected("Git parsed different paths or change counts from the proposal.")

    return PatchCandidate(
        snapshot.commit, path, hashlib.sha256(base).hexdigest(), hashlib.sha256(encoded).hexdigest(),
        hunks, additions, deletions, diff,
    )


def propose_patch(
    snapshot: Snapshot, path: str, revised_text: str, *, allowed_paths: Collection[str]
) -> PatchCandidate:
    base = _base_text(snapshot, path, allowed_paths)
    try:
        size = len(revised_text.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise PatchRejected("Revised file must be UTF-8 text.") from error
    if size > MAX_FILE_BYTES or not revised_text.endswith("\n") or any(char in revised_text for char in "\r\0"):
        raise PatchRejected("Revised file must be bounded LF-terminated text.")
    diff = "".join(unified_diff(
        [line + "\n" for line in base.split("\n")[:-1]],
        [line + "\n" for line in revised_text.split("\n")[:-1]],
        fromfile=f"a/{path}", tofile=f"b/{path}",
    ))
    if not diff:
        raise PatchRejected("Revised file matches the pinned snapshot.")
    return validate_patch(snapshot, path, diff, allowed_paths=allowed_paths)
