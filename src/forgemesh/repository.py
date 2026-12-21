"""Inspect a local Git worktree and export selected committed text files."""

import hashlib
import os
import re
import stat
import subprocess
from collections.abc import Collection, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


MAX_FILE_BYTES = 256 * 1024
BLOCKED_NAMES = frozenset({
    ".git", ".venv", ".env", "node_modules", "__pycache__", "build", "dist",
    "id_rsa", "id_ed25519", "credentials.json", "secrets.json",
})


class SnapshotError(ValueError):
    """The repository or requested export is outside the snapshot contract."""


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
            raise SnapshotError("A selected path is blocked by the snapshot file policy.")


@contextmanager
def export_snapshot(path: Path, commit: str, *, allowed_paths: Collection[str]) -> Iterator[Snapshot]:
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit) is None:
        raise SnapshotError("Select a full Git commit ID.")
    selected = set(allowed_paths)
    if not selected:
        raise SnapshotError("Select at least one tracked file for the snapshot.")
    for name in selected:
        _check_path(name)

    info = inspect_repository(path)
    if info.dirty:
        raise SnapshotError("Source worktree is dirty. Use a clean checkout for the snapshot.")
    verified = _git(info.root, "rev-parse", "--verify", "--end-of-options", f"{commit}^{{commit}}")
    if verified.decode("ascii").strip() != commit:
        raise SnapshotError("Select a Git commit object by its own ID.")

    entries = {}
    tree = _git(info.root, "ls-tree", "--full-tree", "-r", "-l", "-z", commit)
    for entry in tree.split(b"\0")[:-1]:
        metadata, raw_name = entry.split(b"\t", 1)
        name = os.fsdecode(raw_name)
        if name not in selected:
            continue
        mode, kind, blob, size = metadata.split()
        if mode not in {b"100644", b"100755"} or kind != b"blob":
            raise SnapshotError(f"Selected path {name!r} is not a regular tracked file.")
        if int(size) > MAX_FILE_BYTES:
            raise SnapshotError(f"Selected file {name!r} exceeds the {MAX_FILE_BYTES}-byte limit.")
        entries[name] = blob.decode("ascii")
    if entries.keys() != selected:
        raise SnapshotError("Every selected path must be tracked in the pinned commit.")

    with TemporaryDirectory(prefix="forgemesh-snapshot-") as workspace:
        root = Path(workspace)
        files = []
        for name, blob in sorted(entries.items()):
            data = _git(info.root, "cat-file", "blob", blob)
            try:
                data.decode("utf-8")
            except UnicodeDecodeError as error:
                raise SnapshotError(f"Selected file {name!r} is not UTF-8 text.") from error
            if b"\0" in data:
                raise SnapshotError(f"Selected file {name!r} contains binary data.")
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with target.open("xb") as file:
                    file.write(data)
            except FileExistsError as error:
                raise SnapshotError(f"Selected file {name!r} collides in the snapshot workspace.") from error
            files.append(FileRef(name, len(data), hashlib.sha256(data).hexdigest()))
        yield Snapshot(root, commit, tuple(files))
