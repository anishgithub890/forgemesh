"""Retrieve one-hop source evidence from pinned call and reference edges."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from heapq import nsmallest
from typing import Literal

import networkx as nx

from .code_chunking import CodeChunk
from .python_ast import SourceSpan
from .symbol_table import SymbolKey, SymbolRecord, SymbolTable
from .vector_index import IndexScope, IndexScopeError


MAX_NEIGHBORS = 10
Direction = Literal["incoming", "outgoing"]


@dataclass(frozen=True)
class EdgeEvidence:
    direction: Direction
    kind: Literal["call", "reference"]
    confidence: str
    source_path: str
    target_path: str
    span: SourceSpan
    target_symbol: SymbolKey


@dataclass(frozen=True)
class GraphMatch:
    chunk: CodeChunk
    neighbor: SymbolKey
    edge: EdgeEvidence


def expand_symbol_neighbors(
    scope: IndexScope,
    seed: SymbolRecord,
    graph: nx.MultiDiGraph,
    symbols: SymbolTable,
    chunks: Iterable[CodeChunk],
    *,
    max_neighbors: int = MAX_NEIGHBORS,
) -> tuple[GraphMatch, ...]:
    """Return one verified chunk per neighboring declaration, with no recursive expansion."""
    if type(max_neighbors) is not int or not 1 <= max_neighbors <= MAX_NEIGHBORS:
        raise ValueError(f"Neighbor limit must be between 1 and {MAX_NEIGHBORS}.")
    pin = scope.repo_id, scope.commit
    if (graph.graph.get("repo_id"), graph.graph.get("commit")) != pin:
        raise IndexScopeError("Dependency graph does not match the retrieval repository and commit.")
    if (seed.key.repo_id, seed.key.commit) != pin or symbols.get(seed.key) != seed:
        raise IndexScopeError("Seed symbol does not match the pinned symbol table.")

    by_symbol: dict[tuple[str, str | None], list[CodeChunk]] = defaultdict(list)
    for chunk in chunks:
        if (chunk.repo_id, chunk.commit) != pin:
            raise IndexScopeError("Candidate chunk does not match the retrieval repository and commit.")
        if chunk.kind == "symbol":
            by_symbol[chunk.path, chunk.qualified_name].append(chunk)
    if seed.key.path not in graph:
        return ()

    by_path: dict[str, list[SymbolRecord]] = defaultdict(list)
    for record in symbols.records:
        by_path[record.key.path].append(record)
    best: dict[SymbolKey, GraphMatch] = {}
    for direction, edges in (
        ("outgoing", graph.out_edges(seed.key.path, data=True)),
        ("incoming", graph.in_edges(seed.key.path, data=True)),
    ):
        for source, target, edge in edges:
            if (edge.get("repo_id"), edge.get("commit")) != pin:
                raise IndexScopeError("Dependency edge does not match the retrieval repository and commit.")
            if edge.get("kind") not in ("call", "reference"):
                continue
            target_key = edge.get("target_symbol")
            if not isinstance(target_key, SymbolKey) or (target_key.repo_id, target_key.commit, target_key.path) != (*pin, target):
                raise IndexScopeError("Dependency edge target does not match its pinned declaration.")
            destination = symbols.get(target_key)
            if destination is None:
                raise ValueError("Dependency edge target is missing from the symbol table.")

            span = edge.get("span")
            if not isinstance(span, SourceSpan):
                raise ValueError("Dependency edge is missing its source span.")
            if direction == "outgoing":
                if not _contains(seed.key.span, span):
                    continue
                origin = _enclosing_symbol(by_path[source], span)
                if origin != seed:
                    continue
                neighbor = destination
                anchor_line = target_key.span.start_line
            else:
                if target_key != seed.key:
                    continue
                neighbor = _enclosing_symbol(by_path[source], span)
                anchor_line = span.start_line
            if neighbor is None or neighbor.key == seed.key:
                continue
            chunk = _chunk_at(by_symbol[neighbor.key.path, neighbor.declaration.qualified_name], neighbor, anchor_line)
            if chunk is None:
                continue
            evidence = EdgeEvidence(direction, edge["kind"], edge["confidence"], source, target, span, target_key)
            match = GraphMatch(chunk, neighbor.key, evidence)
            previous = best.get(neighbor.key)
            if previous is None or _priority(match) < _priority(previous):
                best[neighbor.key] = match
    return tuple(nsmallest(max_neighbors, best.values(), key=_priority))


def _contains(outer: SourceSpan, inner: SourceSpan) -> bool:
    return (
        (outer.start_line, outer.start_column) <= (inner.start_line, inner.start_column)
        and (inner.end_line, inner.end_column) <= (outer.end_line, outer.end_column)
    )


def _enclosing_symbol(records: list[SymbolRecord], span: SourceSpan) -> SymbolRecord | None:
    return max(
        (record for record in records if _contains(record.key.span, span)),
        key=lambda record: (record.key.span.start_line, record.key.span.start_column),
        default=None,
    )


def _chunk_at(chunks: list[CodeChunk], symbol: SymbolRecord, line: int) -> CodeChunk | None:
    span = symbol.key.span
    return min(
        (chunk for chunk in chunks if span.start_line <= chunk.start_line <= line <= chunk.end_line <= span.end_line),
        key=lambda chunk: (chunk.start_byte, chunk.end_byte, chunk.chunk_id),
        default=None,
    )


def _priority(match: GraphMatch) -> tuple:
    edge = match.edge
    return (
        edge.kind != "call", edge.direction != "outgoing", match.chunk.path, match.chunk.start_byte,
        edge.span.start_line, edge.span.start_column, edge.span.end_line, edge.span.end_column, match.chunk.chunk_id,
    )
