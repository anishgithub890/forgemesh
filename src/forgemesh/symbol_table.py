"""Look up exact declaration names with source identity from a pinned index."""

from collections import defaultdict
from dataclasses import dataclass
from operator import attrgetter

from .python_ast import PythonIndex, PythonSymbol, SourceSpan


@dataclass(frozen=True)
class SymbolKey:
    repo_id: str
    commit: str
    path: str
    span: SourceSpan


@dataclass(frozen=True)
class SymbolRecord:
    key: SymbolKey
    file_sha256: str
    declaration: PythonSymbol


class SymbolTable:
    """Index declarations from one parser and one pinned repository revision."""

    def __init__(self, repo_id: str, index: PythonIndex):
        by_key: dict[SymbolKey, SymbolRecord] = {}
        by_name: dict[str, list[SymbolRecord]] = defaultdict(list)
        span_order = attrgetter("span.start_line", "span.start_column", "span.end_line", "span.end_column")
        for file in sorted(index.files, key=attrgetter("path")):
            for symbol in sorted(file.symbols, key=span_order):
                key = SymbolKey(repo_id, index.commit, file.path, symbol.span)
                if key in by_key:
                    raise ValueError(f"Duplicate declaration span in {file.path!r}.")
                record = SymbolRecord(key, file.sha256, symbol)
                by_key[key] = record
                by_name[symbol.qualified_name].append(record)
        self._by_key = by_key
        self._by_name = {name: tuple(records) for name, records in by_name.items()}

    @property
    def records(self) -> tuple[SymbolRecord, ...]:
        return tuple(self._by_key.values())

    def get(self, key: SymbolKey) -> SymbolRecord | None:
        return self._by_key.get(key)

    def resolve_exact(self, qualified_name: str, *, path: str | None = None) -> tuple[SymbolRecord, ...]:
        """Return every exact lexical match, optionally scoped to one module path."""
        matches = self._by_name.get(qualified_name, ())
        if path is None:
            return matches
        return tuple(record for record in matches if record.key.path == path)
