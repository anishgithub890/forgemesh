"""Chunk pinned Python source by line windows and declaration boundaries."""

import ast
import hashlib
import json
import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal

from .python_ast import ParseDiagnostic, PythonSymbol, index_python_snapshot
from .repository import RepositoryInventory, Snapshot


@dataclass(frozen=True)
class CodeChunk:
    chunk_id: str
    repo_id: str
    commit: str
    path: str
    start_byte: int
    end_byte: int
    start_line: int
    end_line: int
    text_sha256: str
    text: str
    kind: Literal["line", "symbol", "fallback"]
    qualified_name: str | None = None
    signature: str | None = None


@dataclass(frozen=True)
class ChunkedFile:
    path: str
    sha256: str
    line_chunks: tuple[CodeChunk, ...]
    symbol_chunks: tuple[CodeChunk, ...]
    diagnostic: ParseDiagnostic | None


def source_line_offsets(data: bytes) -> list[int]:
    """Return physical line starts and the final byte offset."""
    starts = [0, *(match.end() for match in re.finditer(rb"\r\n|\r|\n", data))]
    if starts[-1] != len(data):
        starts.append(len(data))
    return starts


def chunk_identity(repo_id: str, commit: str, path: str, start: int, end: int, text_sha256: str) -> str:
    identity = json.dumps([repo_id, commit, path, start, end, text_sha256], separators=(",", ":"))
    return hashlib.sha256(identity.encode()).hexdigest()


def chunk_python_snapshot(
    repo_id: str,
    snapshot: Snapshot,
    inventory: RepositoryInventory,
    *,
    max_lines: int = 40,
    overlap: int = 1,
) -> tuple[ChunkedFile, ...]:
    """Return comparable line and symbol chunks from verified source."""
    if not 0 <= overlap < max_lines:
        raise ValueError("Overlap must be nonnegative and smaller than the line limit.")

    index = index_python_snapshot(snapshot, inventory)
    files = []
    for file in index.files:
        source = snapshot.read_text(file.path)
        data = source.encode("utf-8")
        chunker = _FileChunker(repo_id, snapshot.commit, file.path, data, source_line_offsets(data), max_lines)
        line_chunks = tuple(chunker.line_chunks(overlap))
        if file.diagnostic is not None:
            symbol_chunks = tuple(replace(chunk, kind="fallback") for chunk in line_chunks)
        else:
            symbol_chunks = tuple(chunker.symbol_chunks(source, file.symbols))
        files.append(ChunkedFile(file.path, file.sha256, line_chunks, symbol_chunks, file.diagnostic))
    return tuple(files)


class _FileChunker:
    def __init__(self, repo_id: str, commit: str, path: str, data: bytes, starts: list[int], max_lines: int):
        self.repo_id = repo_id
        self.commit = commit
        self.path = path
        self.data = data
        self.starts = starts
        self.max_lines = max_lines

    def line_chunks(self, overlap: int) -> Iterator[CodeChunk]:
        line_count = len(self.starts) - 1
        for start in range(0, line_count, self.max_lines - overlap):
            stop = min(start + self.max_lines, line_count)
            yield self._chunk(self.starts[start], self.starts[stop])
            if stop == line_count:
                break

    def symbol_chunks(self, source: str, symbols: tuple[PythonSymbol, ...]) -> Iterator[CodeChunk]:
        if not symbols:
            return
        tree = ast.parse(source, filename=self.path)
        definitions = {
            (node.lineno, node.col_offset): node
            for node in ast.walk(tree)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for symbol in symbols:
            span = symbol.span
            start = self.starts[span.start_line - 1] + span.start_column
            end = self.starts[span.end_line - 1] + span.end_column
            node = definitions[span.start_line, span.start_column]
            body = node.body[1:] if ast.get_docstring(node, clean=False) is not None else node.body
            boundaries = []
            for statement in body:
                line_start = self.starts[statement.lineno - 1]
                before_statement = self.data[line_start:line_start + statement.col_offset]
                if not before_statement.strip() and not getattr(statement, "decorator_list", ()):
                    boundaries.append(line_start)
            while start < end:
                stop_line = min(self._line(start) - 1 + self.max_lines, len(self.starts) - 1)
                stop = min(self.starts[stop_line], end)
                if stop < end:
                    position = bisect_right(boundaries, stop)
                    if position and boundaries[position - 1] > start:
                        stop = boundaries[position - 1]
                yield self._chunk(start, stop, symbol)
                start = stop

    def _line(self, byte: int) -> int:
        return bisect_right(self.starts, byte)

    def _chunk(self, start: int, end: int, symbol: PythonSymbol | None = None) -> CodeChunk:
        data = self.data[start:end]
        text_sha = hashlib.sha256(data).hexdigest()
        return CodeChunk(
            chunk_identity(self.repo_id, self.commit, self.path, start, end, text_sha),
            self.repo_id, self.commit, self.path,
            start, end, self._line(start), self._line(end - 1), text_sha, data.decode("utf-8"),
            "line" if symbol is None else "symbol",
            None if symbol is None else symbol.qualified_name,
            None if symbol is None else symbol.signature,
        )
