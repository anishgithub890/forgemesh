"""Inspect a local Git worktree and export selected committed text files."""

import hashlib
import os
import re
import stat
import subprocess
from collections.abc import Collection, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Literal


MAX_FILE_BYTES = 256 * 1024
BLOCKED_NAMES = frozenset({
    ".git", ".venv", ".env", "node_modules", "__pycache__", "build", "dist",
    "id_rsa", "id_ed25519", "credentials.json", "secrets.json",
})
SOURCE_LANGUAGES = {
    ".py": "python", ".pyi": "python", ".js": "javascript",
    ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript",
}
INVENTORY_SCHEMA_VERSION = 1


class SnapshotError(ValueError):
    """The repository or requested export is outside the snapshot contract."""


class _BlockedPath(SnapshotError):
    pass


class _NonTextBlob(SnapshotError):
    pass


@dataclass(frozen=True)
class RepositoryInfo:
    root: Path
    head: str
    dirty: bool


@dataclass(frozen=True)
class FileRef:
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class InventoryFile(FileRef):
    language: str


ExclusionReason = Literal[
    "not_tracked", "blocked_path", "non_regular_file", "too_large", "unsupported_language", "non_text",
]


@dataclass(frozen=True)
class InventoryExclusion:
    path: str
    reason: ExclusionReason


@dataclass(frozen=True)
class RepositoryInventory:
    schema_version: int
    commit: str
    files: tuple[InventoryFile, ...]
    excluded: tuple[InventoryExclusion, ...]


@dataclass(frozen=True)
class _TreeEntry:
    path: str
    blob: str
    size_bytes: int | None


@dataclass(frozen=True)
class Snapshot:
    root: Path
    commit: str
    files: tuple[FileRef, ...]

    def read_text(self, path: str) -> str:
        """Read verified bytes from a regular file in the snapshot manifest."""
        _check_path(path)
        reference = next((file for file in self.files if file.path == path), None)
        if reference is None:
            raise SnapshotError("Requested path is not in the snapshot manifest.")

        directories = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        parts = path.split("/")
        try:
            with ExitStack() as stack:
                parent = os.open(self.root, directories)
                stack.callback(os.close, parent)
                for part in parts[:-1]:
                    parent = os.open(part, directories, dir_fd=parent)
                    stack.callback(os.close, parent)
                fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
                with os.fdopen(fd, "rb") as source:
                    info = os.fstat(source.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_size != reference.size_bytes:
                        raise SnapshotError("Snapshot file no longer matches its manifest.")
                    data = source.read(min(reference.size_bytes, MAX_FILE_BYTES) + 1)
        except OSError as error:
            raise SnapshotError("Snapshot file cannot be opened as a regular file.") from error

        if len(data) != reference.size_bytes or hashlib.sha256(data).hexdigest() != reference.sha256:
            raise SnapshotError("Snapshot file no longer matches its manifest.")
        return data.decode("utf-8")


def _git_environment() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")
    return env


def _git(root: Path, *args: str, input_data: bytes | None = None, isolated: bool = False) -> bytes:
    env = _git_environment()
    if isolated:
        env["GIT_CEILING_DIRECTORIES"] = str(root.resolve().parent)
    try:
        return subprocess.run(
            ["git", "--no-optional-locks", "--no-replace-objects", "--no-lazy-fetch",
             "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={os.devnull}",
             "-C", str(root), *args],
            check=True, capture_output=True, input=input_data, env=env, timeout=15,
        ).stdout
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise SnapshotError(f"Git {args[0]} failed for the source repository.") from error


def inspect_repository(path: Path) -> RepositoryInfo:
    root = Path(os.fsdecode(_git(path.resolve(), "rev-parse", "--show-toplevel").removesuffix(b"\n")))
    keys = _git(root, "config", "--null", "--name-only", "--list").split(b"\0")
    if any(key.startswith(b"filter.") and key.endswith((b".clean", b".process")) for key in keys):
        raise SnapshotError("Source repositories with external Git clean filters are unsupported.")
    head = _git(root, "rev-parse", "--verify", "HEAD^{commit}").decode("ascii").strip()
    status = _git(root, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignore-submodules=dirty")
    return RepositoryInfo(root, head, bool(status))


def _check_path(path: str) -> None:
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts) or any(char in path for char in "\\:\0"):
        raise SnapshotError("Snapshot paths must be canonical relative Git paths.")
    for part in (piece.casefold() for piece in parts):
        if part in BLOCKED_NAMES or part.startswith(".env.") or part.endswith((".pem", ".key", ".p12", ".pfx")):
            raise _BlockedPath("A selected path is blocked by the snapshot file policy.")


def _pinned_repository(path: Path, commit: str) -> RepositoryInfo:
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit) is None:
        raise SnapshotError("Select a full Git commit ID.")
    info = inspect_repository(path)
    if info.dirty:
        raise SnapshotError("Source worktree is dirty. Use a clean checkout for the snapshot.")
    verified = _git(info.root, "rev-parse", "--verify", "--end-of-options", f"{commit}^{{commit}}")
    if verified.decode("ascii").strip() != commit:
        raise SnapshotError("Select a Git commit object by its own ID.")
    return info


def _tree_entries(root: Path, commit: str) -> Iterator[_TreeEntry]:
    tree = _git(root, "ls-tree", "--full-tree", "-r", "-l", "-z", commit)
    for entry in tree.split(b"\0")[:-1]:
        metadata, raw_name = entry.split(b"\t", 1)
        mode, kind, blob, size = metadata.split()
        regular = mode in {b"100644", b"100755"} and kind == b"blob"
        yield _TreeEntry(os.fsdecode(raw_name), blob.decode("ascii"), int(size) if regular else None)


def _read_text_blob(root: Path, entry: _TreeEntry) -> bytes:
    data = _git(root, "cat-file", "blob", entry.blob)
    if len(data) != entry.size_bytes:
        raise SnapshotError(f"Selected file {entry.path!r} does not match its Git tree size.")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise _NonTextBlob(f"Selected file {entry.path!r} is not UTF-8 text.") from error
    if b"\0" in data:
        raise _NonTextBlob(f"Selected file {entry.path!r} contains binary data.")
    return data


def inventory_repository(path: Path, commit: str, *, allowed_paths: Collection[str]) -> RepositoryInventory:
    """Inventory the approved tracked source files at one commit without reading worktree files."""
    info = _pinned_repository(path, commit)
    selected = set(allowed_paths)
    entries = {entry.path: entry for entry in _tree_entries(info.root, commit) if entry.path in selected}
    files = []
    excluded = []
    for name in sorted(selected):
        try:
            _check_path(name)
        except _BlockedPath:
            excluded.append(InventoryExclusion(name, "blocked_path"))
            continue
        entry = entries.get(name)
        language = SOURCE_LANGUAGES.get(PurePosixPath(name).suffix.casefold())
        if entry is None:
            excluded.append(InventoryExclusion(name, "not_tracked"))
        elif entry.size_bytes is None:
            excluded.append(InventoryExclusion(name, "non_regular_file"))
        elif entry.size_bytes > MAX_FILE_BYTES:
            excluded.append(InventoryExclusion(name, "too_large"))
        elif language is None:
            excluded.append(InventoryExclusion(name, "unsupported_language"))
        else:
            try:
                data = _read_text_blob(info.root, entry)
            except _NonTextBlob:
                excluded.append(InventoryExclusion(name, "non_text"))
                continue
            files.append(InventoryFile(name, len(data), hashlib.sha256(data).hexdigest(), language))
    return RepositoryInventory(INVENTORY_SCHEMA_VERSION, commit, tuple(files), tuple(excluded))


@contextmanager
def export_snapshot(path: Path, commit: str, *, allowed_paths: Collection[str]) -> Iterator[Snapshot]:
    selected = set(allowed_paths)
    if not selected:
        raise SnapshotError("Select at least one tracked file for the snapshot.")
    for name in selected:
        _check_path(name)

    info = _pinned_repository(path, commit)
    entries = {}
    for entry in _tree_entries(info.root, commit):
        if entry.path not in selected:
            continue
        if entry.size_bytes is None:
            raise SnapshotError(f"Selected path {entry.path!r} is not a regular tracked file.")
        if entry.size_bytes > MAX_FILE_BYTES:
            raise SnapshotError(f"Selected file {entry.path!r} exceeds the {MAX_FILE_BYTES}-byte limit.")
        entries[entry.path] = entry
    if entries.keys() != selected:
        raise SnapshotError("Every selected path must be tracked in the pinned commit.")

    with TemporaryDirectory(prefix="forgemesh-snapshot-") as workspace:
        root = Path(workspace)
        files = []
        for name, entry in sorted(entries.items()):
            data = _read_text_blob(info.root, entry)
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with target.open("xb") as file:
                    file.write(data)
            except FileExistsError as error:
                raise SnapshotError(f"Selected file {name!r} collides in the snapshot workspace.") from error
            files.append(FileRef(name, len(data), hashlib.sha256(data).hexdigest()))
        yield Snapshot(root, commit, tuple(files))
