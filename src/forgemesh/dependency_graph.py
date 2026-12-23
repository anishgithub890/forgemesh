"""Build a static Python module dependency graph from a pinned snapshot."""

import ast
from collections import defaultdict
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import PurePosixPath

import networkx as nx

from .python_ast import SourceSpan, index_python_snapshot
from .repository import RepositoryInventory, Snapshot
from .symbol_table import SymbolTable


def build_dependency_graph(
    repo_id: str,
    snapshot: Snapshot,
    inventory: RepositoryInventory,
    *,
    source_root: str = ".",
) -> nx.MultiDiGraph:
    """Index static dependencies among approved Python modules under source_root."""
    index = index_python_snapshot(snapshot, inventory)
    symbols = SymbolTable(repo_id, index)
    graph = nx.MultiDiGraph(repo_id=repo_id, commit=index.commit)
    paths_by_module: dict[str, list[str]] = defaultdict(list)
    root = PurePosixPath(source_root)
    for file in index.files:
        path = PurePosixPath(file.path)
        if path.suffix != ".py" or not path.is_relative_to(root):
            continue
        parts = path.relative_to(root).with_suffix("").parts
        module = ".".join(parts[:-1] if path.name == "__init__.py" else parts)
        if module:
            paths_by_module[module].append(file.path)
            graph.add_node(
                file.path, module=module, sha256=file.sha256, diagnostic=file.diagnostic,
                declarations=file.symbols,
            )

    modules = {module: paths[0] for module, paths in paths_by_module.items() if len(paths) == 1}
    for path, node in graph.nodes(data=True):
        if node["diagnostic"] is None:
            tree = ast.parse(snapshot.read_text(path), filename=path)
            _add_dependencies(graph, path, node["module"], modules, tree, symbols)
    return graph


def reachable_dependencies(graph: nx.MultiDiGraph, path: str, *, max_depth: int) -> dict[str, int]:
    """Return paths and shortest distances, including the source at depth zero."""
    if max_depth < 0:
        raise ValueError("Maximum dependency depth must be nonnegative.")
    distances = nx.single_source_shortest_path_length(graph, path, cutoff=max_depth)
    return dict(sorted(distances.items(), key=lambda item: (item[1], item[0])))


def _add_dependencies(
    graph: nx.MultiDiGraph,
    path: str,
    module: str,
    modules: dict[str, str],
    tree: ast.Module,
    symbols: SymbolTable,
) -> None:
    package = module if path.endswith("/__init__.py") else module.rpartition(".")[0]
    scope = {"repo_id": graph.graph["repo_id"], "commit": graph.graph["commit"]}
    bindings: dict[str, set[tuple[str, str | None]]] = defaultdict(set)
    for node in tree.body:
        for local, target_module, member in _static_imports(node, package, modules):
            if target_module in modules:
                target = modules[target_module]
                bindings[local].add((target, member))
                graph.add_edge(path, target, kind="import", confidence="static", span=_span(node), **scope)

    callees = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
            continue
        spelling = _dotted_name(node)
        if spelling is None:
            continue
        candidates = bindings.get(spelling, ())
        if len(candidates) == 1:
            (target, member), = candidates
        elif not candidates:
            prefix, _, member = spelling.rpartition(".")
            targets = bindings.get(prefix, ())
            if len(targets) != 1:
                continue
            (target, imported_member), = targets
            if imported_member is not None:
                continue
        else:
            continue
        if not member:
            continue
        matches = symbols.resolve_exact(member, path=target)
        if len(matches) == 1:
            is_call = node in callees
            graph.add_edge(
                path, target, kind="call" if is_call else "reference",
                confidence="heuristic" if is_call else "syntactic",
                span=_span(node), target_symbol=matches[0].key, **scope,
            )


def _static_imports(
    node: ast.stmt,
    package: str,
    modules: dict[str, str],
) -> Iterator[tuple[str, str, str | None]]:
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.asname or alias.name, alias.name, None
    elif isinstance(node, ast.ImportFrom):
        name = "." * node.level + (node.module or "")
        try:
            module = resolve_name(name, package)
        except ImportError:
            return
        for alias in node.names:
            submodule = f"{module}.{alias.name}"
            if submodule in modules:
                yield alias.asname or alias.name, submodule, None
            else:
                yield alias.asname or alias.name, module, alias.name


def _dotted_name(node: ast.Name | ast.Attribute) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _span(node: ast.expr | ast.stmt) -> SourceSpan:
    return SourceSpan(node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)
