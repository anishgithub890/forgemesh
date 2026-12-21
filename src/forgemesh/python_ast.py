"""Extract Python declarations from verified, pinned source files."""

import ast
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from .repository import RepositoryInventory, Snapshot, SnapshotError


FALLBACK_WINDOW_LINES = 20


@dataclass(frozen=True)
class SourceSpan:
    """One-based lines and zero-based UTF-8 byte columns, with an exclusive end."""

    start_line: int
    start_column: int
    end_line: int
    end_column: int


@dataclass(frozen=True)
class PythonSymbol:
    kind: Literal["function", "async_function", "class"]
    qualified_name: str
    signature: str
    decorators: tuple[str, ...]
    span: SourceSpan


@dataclass(frozen=True)
class ParseDiagnostic:
    message: str
    line: int | None


@dataclass(frozen=True)
class FallbackRange:
    """Approximate source windows with inclusive line numbers."""

    start_line: int
    end_line: int
    approximate: Literal[True] = True


@dataclass(frozen=True)
class IndexedPythonFile:
    path: str
    sha256: str
    symbols: tuple[PythonSymbol, ...]
    diagnostic: ParseDiagnostic | None = None
    fallback_ranges: tuple[FallbackRange, ...] = ()


@dataclass(frozen=True)
class PythonIndex:
    commit: str
    files: tuple[IndexedPythonFile, ...]


_Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


class _SymbolVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.scope: list[str] = []
        self.symbols: list[PythonSymbol] = []

    def _record(
        self,
        node: _Definition,
        kind: Literal["function", "async_function", "class"],
        signature: str,
    ) -> None:
        self.scope.append(node.name)
        self.symbols.append(PythonSymbol(
            kind,
            ".".join(self.scope),
            signature,
            tuple(ast.unparse(decorator) for decorator in node.decorator_list),
            SourceSpan(node.lineno, node.col_offset, node.end_lineno, node.end_col_offset),
        ))
        self.generic_visit(node)
        self.scope.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        name = _declaration_name(node)
        arguments = ", ".join(ast.unparse(argument) for argument in [*node.bases, *node.keywords])
        if arguments:
            name = f"{name}({arguments})"
        self._record(node, "class", f"class {name}")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record(node, "function", f"def {_function_header(node)}")

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record(node, "async_function", f"async def {_function_header(node)}")


def _declaration_name(node: _Definition) -> str:
    if not node.type_params:
        return node.name
    parameters = ", ".join(ast.unparse(parameter) for parameter in node.type_params)
    return f"{node.name}[{parameters}]"


def _function_header(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    header = f"{_declaration_name(node)}({ast.unparse(node.args)})"
    if node.returns is not None:
        header += f" -> {ast.unparse(node.returns)}"
    return header


def _index_file(path: str, sha256: str, source: str) -> IndexedPythonFile:
    visitor = _SymbolVisitor()
    try:
        visitor.visit(ast.parse(source, filename=path))
    except SyntaxError as error:
        diagnostic = ParseDiagnostic(error.msg, error.lineno)
    except RecursionError:
        diagnostic = ParseDiagnostic("Source exceeded the Python AST recursion limit.", None)
    else:
        return IndexedPythonFile(path, sha256, tuple(visitor.symbols))

    return _failed_file(path, sha256, source, diagnostic)


def _failed_file(path: str, sha256: str, source: str, diagnostic: ParseDiagnostic) -> IndexedPythonFile:
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    line_count = source.count("\n") + bool(source and not source.endswith("\n"))
    ranges = tuple(
        FallbackRange(start, min(start + FALLBACK_WINDOW_LINES - 1, line_count))
        for start in range(1, line_count + 1, FALLBACK_WINDOW_LINES)
    )
    return IndexedPythonFile(path, sha256, (), diagnostic, ranges)


def index_python_snapshot(snapshot: Snapshot, inventory: RepositoryInventory) -> PythonIndex:
    """Index only the inventoried Python paths in the matching snapshot."""
    return _index_snapshot(snapshot, inventory, _index_file)


def _index_snapshot(
    snapshot: Snapshot,
    inventory: RepositoryInventory,
    parse_file: Callable[[str, str, str], IndexedPythonFile],
) -> PythonIndex:
    if snapshot.commit != inventory.commit:
        raise SnapshotError("Python inventory and snapshot must pin the same commit.")

    manifest = {file.path: file for file in snapshot.files}
    indexed_files = []
    for file in inventory.files:
        if file.language != "python":
            continue
        reference = manifest.get(file.path)
        if reference is None or (file.size_bytes, file.sha256) != (reference.size_bytes, reference.sha256):
            raise SnapshotError(f"Inventory entry {file.path!r} does not match the snapshot manifest.")
        indexed_files.append(parse_file(file.path, file.sha256, snapshot.read_text(file.path)))
    return PythonIndex(snapshot.commit, tuple(indexed_files))
