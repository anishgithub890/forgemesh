import asyncio
import unittest
from unittest.mock import AsyncMock

from examples.day043_inference_queue import FixtureAsyncClient, demo, wait_until_queued
from forgemesh.application.ask import ask_async
from forgemesh.application.inference_queue import AsyncInferenceQueue
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import InferenceConnectionError, QueueDeadlineExceeded, QueueSaturated


class TestInferenceQueue(unittest.IsolatedAsyncioTestCase):
    async def test_fifo_wait_time_and_response_shape(self):
        queue = AsyncInferenceQueue(max_waiting=2)
        client = FixtureAsyncClient()
        async with asyncio.TaskGroup() as tasks:
            first = tasks.create_task(ask_async(client, "first", queue=queue))
            try:
                await asyncio.wait_for(client.started.wait(), timeout=3)
                second = tasks.create_task(ask_async(client, "second", queue=queue))
                await wait_until_queued(queue, 1)
                third = tasks.create_task(ask_async(client, "third", queue=queue))
                await wait_until_queued(queue, 2)
                self.assertEqual(client.dispatches, ["first"])
            finally:
                client.release.set()
        self.assertEqual(client.dispatches, ["first", "second", "third"])
        self.assertGreaterEqual(first.result().queue_wait_seconds, 0)
        self.assertGreater(second.result().queue_wait_seconds, 0)
        self.assertNotIn("queue_wait_seconds", third.result().json_payload())

    async def test_overflow_and_queued_cancellation_release_waiting_capacity(self):
        report = await demo(False)
        self.assertEqual(report["saturation"], "QueueSaturated")
        self.assertTrue(report["cancelled"])
        self.assertEqual(report["dispatches"], ["first", "replacement"])
        self.assertEqual(report["waiting"], 0)

    async def test_cancellation_during_handoff_does_not_strand_the_next_request(self):
        queue = AsyncInferenceQueue(max_waiting=2)
        client = FixtureAsyncClient()
        async with asyncio.timeout(3), asyncio.TaskGroup() as tasks:
            async with queue.slot():
                head = tasks.create_task(ask_async(client, "head", queue=queue))
                await wait_until_queued(queue, 1)
                next_request = tasks.create_task(ask_async(client, "next", queue=queue))
                await wait_until_queued(queue, 2)
            head.cancel()
        self.assertTrue(head.cancelled())
        self.assertEqual(next_request.result().content, "next")
        self.assertEqual(client.dispatches, ["next"])

    async def test_expiry_does_not_dispatch_and_next_request_can_acquire(self):
        queue = AsyncInferenceQueue(max_waiting=1)
        client = FixtureAsyncClient()
        async with queue.slot():
            with self.assertRaises(QueueDeadlineExceeded):
                await ask_async(client, "expired", queue=queue, queue_timeout_seconds=0.01)
            self.assertEqual(queue.waiting_count, 0)
            self.assertEqual(client.dispatches, [])
        self.assertTrue((await ask_async(client, "next", queue=queue)).complete)

    async def test_zero_waiting_limit_and_runtime_failure_release_slot(self):
        queue = AsyncInferenceQueue(max_waiting=0)
        client = AsyncMock()
        async with queue.slot():
            with self.assertRaises(QueueSaturated):
                await ask_async(client, "overflow", queue=queue)
        client.generate.assert_not_awaited()
        client.generate.side_effect = InferenceConnectionError("Fixture transport failed")
        with self.assertRaises(InferenceConnectionError):
            await ask_async(client, "failed", queue=queue)
        client.generate.side_effect = None
        client.generate.return_value = Generation("fixture", "Hello", 1, 1, 0, "stop")
        self.assertTrue((await ask_async(client, "retry", queue=queue)).complete)
