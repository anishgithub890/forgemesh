"""Run cooperative read-only retrieval branches with one shared deadline."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from math import isfinite

from forgemesh.repository import Snapshot, SnapshotError
from forgemesh.source_evidence import EvidenceCandidate, VerifiedEvidence, verify_evidence
from forgemesh.vector_index import IndexScope


class ParallelReadDeadlineExceeded(TimeoutError):
    """The retrieval branches exceeded their shared deadline."""


@dataclass(frozen=True)
class ReadBranch:
    name: str
    retrieve: Callable[[IndexScope, int], Awaitable[tuple[EvidenceCandidate, ...]]]


@dataclass(frozen=True)
class ReadResult:
    name: str
    evidence: tuple[VerifiedEvidence, ...]


async def parallel_research(
    scope: IndexScope,
    snapshot: Snapshot,
    branches: Sequence[ReadBranch],
    *,
    timeout_seconds: float,
    max_concurrency: int = 2,
    limit: int = 5,
) -> tuple[ReadResult, ...]:
    """Retrieve and verify all branches in input order, or cancel the batch."""
    if scope.commit != snapshot.commit:
        raise SnapshotError("Parallel research scope and snapshot must pin the same commit.")
    if not isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("The shared read deadline must be positive and finite.")
    if type(max_concurrency) is not int or max_concurrency < 1 or type(limit) is not int or limit < 1:
        raise ValueError("Concurrency and per-branch limits must be positive integers.")
    if any(not branch.name.strip() for branch in branches) or len({branch.name for branch in branches}) != len(branches):
        raise ValueError("Read branches must have unique, nonempty names.")

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    pending = iter(enumerate(branches))
    results: dict[int, ReadResult] = {}

    async def worker() -> None:
        for position, branch in pending:
            if loop.time() >= deadline:
                return
            candidates = await branch.retrieve(scope, limit)
            if loop.time() >= deadline:
                return
            if len(candidates) > limit:
                raise ValueError("A read branch returned more evidence than requested.")
            evidence = verify_evidence(scope, snapshot, candidates)
            results[position] = ReadResult(branch.name, evidence)
            await asyncio.sleep(0)

    try:
        async with asyncio.timeout_at(deadline):
            async with asyncio.TaskGroup() as tasks:
                for _ in range(min(max_concurrency, len(branches))):
                    tasks.create_task(worker())
    except TimeoutError as error:
        raise ParallelReadDeadlineExceeded("Parallel research exceeded its shared deadline.") from error
    if loop.time() >= deadline:
        raise ParallelReadDeadlineExceeded("Parallel research exceeded its shared deadline.")
    if len(results) != len(branches):
        raise RuntimeError("A retrieval branch cancelled before returning its evidence.")
    return tuple(results[position] for position in range(len(branches)))
