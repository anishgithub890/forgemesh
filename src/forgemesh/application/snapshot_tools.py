import json
import re
from dataclasses import asdict
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from forgemesh.application.fixture_tools import ReadFixtureArgs
from forgemesh.application.tools import ToolRegistry
from forgemesh.inference.contracts import SearchCodeArgs
from forgemesh.repository import FileRef, Snapshot, SnapshotError


class ListFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    limit: Annotated[int, Field(ge=1, le=20)] = 20


class SnapshotSearchArgs(SearchCodeArgs):
    mode: Literal["literal", "identifier"] = "literal"


def _lines(text: str) -> list[str]:
    if not text:
        return []
    return [line.removesuffix("\r") for line in text.removesuffix("\n").split("\n")]


def make_snapshot_registry(snapshot: Snapshot) -> ToolRegistry:
    """Expose only bounded reads of the exported snapshot."""
    files = {file.path: file for file in snapshot.files}

    def excerpt(file: FileRef, start: int, lines: list[str]) -> dict:
        return {
            "path": file.path, "start_line": start, "end_line": start + len(lines) - 1,
            "sha256": file.sha256, "commit": snapshot.commit, "text": "\n".join(lines),
        }

    def list_files(args: ListFilesArgs) -> str:
        return json.dumps({
            "commit": snapshot.commit,
            "files": [asdict(file) for file in snapshot.files[:args.limit]],
        }, ensure_ascii=False)

    def read_file(args: ReadFixtureArgs) -> str:
        lines = _lines(snapshot.read_text(args.path))
        offset = args.start_line - 1
        if offset >= len(lines):
            raise SnapshotError("Requested start line is outside the snapshot file.")
        return json.dumps(
            excerpt(files[args.path], args.start_line, lines[offset:offset + args.line_count]),
            ensure_ascii=False,
        )

    def search_code(args: SnapshotSearchArgs) -> str:
        pattern = None
        if args.mode == "identifier":
            if not args.query.isidentifier():
                raise ValueError("Identifier search requires a single identifier.")
            pattern = re.compile(rf"(?<!\w){re.escape(args.query)}(?!\w)")

        matches = []
        for file in snapshot.files:
            for number, line in enumerate(_lines(snapshot.read_text(file.path)), 1):
                matched = pattern.search(line) is not None if pattern is not None else args.query in line
                if matched:
                    matches.append(excerpt(file, number, [line]))
                    if len(matches) == args.limit:
                        return json.dumps(matches, ensure_ascii=False)
        return json.dumps(matches, ensure_ascii=False)

    tools = ToolRegistry(allowed_tools={"list_files", "read_file", "search_code"})
    tools.register("list_files", ListFilesArgs, list_files, description="List files in the pinned snapshot manifest.")
    tools.register("read_file", ReadFixtureArgs, read_file, description="Read a one-based line range in the snapshot.")
    tools.register("search_code", SnapshotSearchArgs, search_code, description="Search snapshot text by literal or identifier.")
    return tools
