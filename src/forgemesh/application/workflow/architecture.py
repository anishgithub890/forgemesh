"""Map a module's local architecture from pinned static source evidence."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from forgemesh.dependency_graph import build_dependency_graph
from forgemesh.python_ast import ParseDiagnostic, PythonSymbol, SourceSpan
from forgemesh.repository import RepositoryInventory, Snapshot
from forgemesh.symbol_table import SymbolKey


@dataclass(frozen=True)
class ModuleEvidence:
    path: str
    module: str
    file_sha256: str
    declarations: tuple[PythonSymbol, ...]
    diagnostic: ParseDiagnostic | None


@dataclass(frozen=True)
class DependencyClaim:
    source_path: str
    target_path: str
    kind: Literal["import", "reference", "call"]


@dataclass(frozen=True)
class SourceCitation:
    path: str
    file_sha256: str
    span: SourceSpan


@dataclass(frozen=True)
class DependencyEvidence:
    claim: DependencyClaim
    confidence: Literal["static", "syntactic", "heuristic"]
    citation: SourceCitation
    target_symbol: SymbolKey | None


@dataclass(frozen=True)
class ClaimAssessment:
    claim: DependencyClaim
    status: Literal["supported", "uncertain"]
    reason: str
    citations: tuple[SourceCitation, ...]


@dataclass(frozen=True)
class ArchitectureMap:
    repo_id: str
    commit: str
    focus_path: str
    modules: tuple[ModuleEvidence, ...]
    dependencies: tuple[DependencyEvidence, ...]
    assessments: tuple[ClaimAssessment, ...]


def _assess_claim(claim: DependencyClaim, evidence: tuple[DependencyEvidence, ...]) -> ClaimAssessment:
    matches = tuple(item for item in evidence if item.claim == claim)
    citations = tuple(item.citation for item in matches)
    if any(item.confidence in ("static", "syntactic") for item in matches):
        return ClaimAssessment(claim, "supported", "Matching static source evidence.", citations)
    if matches:
        return ClaimAssessment(claim, "uncertain", "Static call candidates do not prove runtime dispatch.", citations)
    return ClaimAssessment(claim, "uncertain", "No matching relationship in the one-hop static map.", ())


def map_architecture(
    repo_id: str, snapshot: Snapshot, inventory: RepositoryInventory, *, focus_path: str,
    source_root: str = ".", claims: Iterable[DependencyClaim] = (),
) -> ArchitectureMap:
    """Report one hop of incoming and outgoing dependencies for an indexed module."""
    graph = build_dependency_graph(repo_id, snapshot, inventory, source_root=source_root)
    if focus_path not in graph:
        raise ValueError("The focus path is outside the indexed Python modules.")

    edges = list(graph.out_edges(focus_path, data=True))
    edges.extend(
        (source, target, edge) for source, target, edge in graph.in_edges(focus_path, data=True)
        if source != focus_path
    )
    edges.sort(key=lambda item: (
        item[0], item[2]["span"].start_line, item[2]["span"].start_column, item[1], item[2]["kind"],
    ))
    dependencies = tuple(
        DependencyEvidence(
            DependencyClaim(source, target, edge["kind"]),
            edge["confidence"],
            SourceCitation(source, graph.nodes[source]["sha256"], edge["span"]),
            edge.get("target_symbol"),
        )
        for source, target, edge in edges
    )
    paths = {focus_path}
    for source, target, _ in edges:
        paths.update((source, target))
    modules = []
    for path in sorted(paths):
        node = graph.nodes[path]
        modules.append(ModuleEvidence(path, node["module"], node["sha256"], node["declarations"], node["diagnostic"]))
    return ArchitectureMap(
        repo_id, snapshot.commit, focus_path, tuple(modules), dependencies,
        tuple(_assess_claim(claim, dependencies) for claim in claims),
    )
