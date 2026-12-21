"""Index Python declarations using the Tree-sitter Python grammar."""

from functools import partial
from typing import Literal

from tree_sitter import Language, Node, Parser
from tree_sitter_python import language

from .python_ast import (
    IndexedPythonFile,
    ParseDiagnostic,
    PythonIndex,
    PythonSymbol,
    SourceSpan,
    _failed_file,
    _index_snapshot,
)
from .repository import RepositoryInventory, Snapshot


def index_python_with_tree_sitter(snapshot: Snapshot, inventory: RepositoryInventory) -> PythonIndex:
    """Use the same pinned Python files and result format as the built-in AST."""
    try:
        parser = Parser(Language(language()))
    except (TypeError, ValueError):
        diagnostic = ParseDiagnostic("Tree-sitter Python grammar is incompatible with the parser.", None)
        return _index_snapshot(snapshot, inventory, partial(_failed_file, diagnostic=diagnostic))
    return _index_snapshot(snapshot, inventory, partial(_parse_file, parser))


def _parse_file(parser: Parser, path: str, sha256: str, source: str) -> IndexedPythonFile:
    data = source.encode("utf-8")
    root = parser.parse(data).root_node
    if root.has_error:
        return _failed_file(path, sha256, source, _syntax_diagnostic(root))

    symbols = []
    pending: list[tuple[Node, tuple[str, ...]]] = [(root, ())]
    while pending:
        node, scope = pending.pop()
        if node.type in ("class_definition", "function_definition"):
            name = node.child_by_field_name("name")
            scope = (*scope, data[name.start_byte:name.end_byte].decode("utf-8"))
            symbols.append(_symbol(node, scope, data))
        pending.extend((child, scope) for child in reversed(node.named_children))
    return IndexedPythonFile(path, sha256, tuple(symbols))


def _syntax_diagnostic(root: Node) -> ParseDiagnostic:
    pending = [root]
    while pending:
        node = pending.pop()
        line = node.start_point.row + 1
        if node.is_missing:
            return ParseDiagnostic(f"Tree-sitter expected {node.type!r}.", line)
        if node.is_error:
            return ParseDiagnostic("Tree-sitter found invalid Python syntax.", line)
        pending.extend(child for child in reversed(node.children) if child.has_error or child.is_missing)
    return ParseDiagnostic("Tree-sitter found invalid Python syntax.", None)


def _symbol(node: Node, scope: tuple[str, ...], data: bytes) -> PythonSymbol:
    kind: Literal["function", "async_function", "class"] = "function"
    if node.type == "class_definition":
        kind = "class"
    elif node.children[0].type == "async":
        kind = "async_function"

    colon = next(child for child in node.children if child.type == ":")
    signature = data[node.start_byte:colon.start_byte].decode("utf-8").rstrip()
    parent = node.parent
    decorators = ()
    if parent is not None and parent.type == "decorated_definition":
        decorators = tuple(
            data[child.start_byte + 1:child.end_byte].decode("utf-8").lstrip()
            for child in parent.named_children if child.type == "decorator"
        )
    start, end = node.start_point, node.end_point
    return PythonSymbol(
        kind, ".".join(scope), signature, decorators,
        SourceSpan(start.row + 1, start.column, end.row + 1, end.column),
    )
