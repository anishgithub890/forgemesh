import asyncio
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.day025_dependency_graph import FILES, create_graph_fixture
from forgemesh.application.workflow.parallel_reads import ParallelReadDeadlineExceeded, ReadBranch, parallel_research
from forgemesh.bm25 import BM25Index
from forgemesh.code_chunking import chunk_python_snapshot
from forgemesh.repository import SnapshotError, export_snapshot, inventory_repository
from forgemesh.source_evidence import EvidenceCandidate
from forgemesh.vector_index import IndexScope


class TestParallelReads(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        directory = cls.enterClassContext(TemporaryDirectory())
        repo = Path(directory) / "source"
        commit = create_graph_fixture(repo)
        cls.scope = IndexScope("parallel-test", commit, 1)
        inventory = inventory_repository(repo, commit, allowed_paths=FILES)
        cls.snapshot = cls.enterClassContext(export_snapshot(repo, commit, allowed_paths=FILES))
        files = chunk_python_snapshot(cls.scope.repo_id, cls.snapshot, inventory)
        cls.index = BM25Index(cls.scope, (item for file in files for item in file.symbol_chunks))

    def candidates(self, query, scope, limit):
        return tuple(EvidenceCandidate(item.chunk, item.score)
                     for item in self.index.search(query, scope=scope, limit=limit))

    async def test_parallel_order_cap_and_verified_results(self):
        started = []
        active = set()
        peak = 0
        two_started = asyncio.Event()
        third_started = asyncio.Event()
        first_release = asyncio.Event()

        def branch(query):
            async def read(scope, limit):
                nonlocal peak
                started.append(query)
                active.add(query)
                peak = max(peak, len(active))
                if len(started) == 2:
                    two_started.set()
                if query == "register":
                    third_started.set()
                try:
                    if query == "multiply":
                        await first_release.wait()
                    elif query == "scale":
                        await two_started.wait()
                    return self.candidates(query, scope, limit)
                finally:
                    active.remove(query)
            return ReadBranch(query, read)

        branches = [branch(query) for query in ("multiply", "scale", "register")]
        task = asyncio.create_task(parallel_research(
            self.scope, self.snapshot, branches, max_concurrency=2, timeout_seconds=2,
        ))
        try:
            await asyncio.wait_for(third_started.wait(), timeout=1)
            self.assertIn("multiply", active)
            self.assertEqual(peak, 2)
            first_release.set()
            results = await task
        finally:
            if not task.done():
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertEqual([result.name for result in results], ["multiply", "scale", "register"])
        self.assertTrue(all(result.evidence for result in results))
        self.assertTrue(all(item.citation.commit == self.scope.commit for result in results for item in result.evidence))
        self.assertFalse(active)

    async def test_shared_deadline_cancels_active_and_prevents_queued_reads(self):
        active = set()
        cancelled = []
        started = []

        def branch(name):
            async def read(scope, limit):
                started.append(name)
                active.add(name)
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(name)
                    raise
                finally:
                    active.remove(name)
            return ReadBranch(name, read)

        before = asyncio.all_tasks()
        with self.assertRaises(ParallelReadDeadlineExceeded):
            await parallel_research(
                self.scope, self.snapshot, [branch(str(i)) for i in range(3)],
                max_concurrency=2, timeout_seconds=0.1,
            )
        self.assertEqual(started, ["0", "1"])
        self.assertEqual(set(cancelled), {"0", "1"})
        self.assertFalse(active)
        self.assertEqual(asyncio.all_tasks(), before)

    async def test_bad_citation_cancels_other_branch_without_partial_result(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def slow(scope, limit):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        async def forged(scope, limit):
            await started.wait()
            candidate, = self.candidates("multiply", scope, limit)
            return (replace(candidate, chunk=replace(candidate.chunk, commit="0" * 40)),)

        with self.assertRaises(ExceptionGroup) as caught:
            await parallel_research(
                self.scope, self.snapshot, [ReadBranch("slow", slow), ReadBranch("forged", forged)],
                timeout_seconds=2,
            )
        self.assertIsInstance(caught.exception.exceptions[0], SnapshotError)
        self.assertTrue(cancelled.is_set())

    async def test_caller_cancellation_joins_all_workers(self):
        started = asyncio.Event()
        active = 0

        async def read(scope, limit):
            nonlocal active
            active += 1
            if active == 2:
                started.set()
            try:
                await asyncio.Event().wait()
            finally:
                active -= 1

        task = asyncio.create_task(parallel_research(
            self.scope, self.snapshot, [ReadBranch("a", read), ReadBranch("b", read)], timeout_seconds=2,
        ))
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
        finally:
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(active, 0)
