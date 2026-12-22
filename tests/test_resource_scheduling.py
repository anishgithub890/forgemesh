import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from examples.day037_runtime_adapters import FixtureRuntime
from examples.day041_resource_scheduling import wait_for_waiters
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.scheduler import SingleConcurrencyScheduler
from forgemesh.config import Settings
from forgemesh.inference.errors import InferenceConnectionError, QueueDeadlineExceeded
from forgemesh.inference.ollama import OllamaClient


class TestResourceScheduling(unittest.TestCase):
    def test_shared_gateway_dispatches_in_fifo_order_without_overlap(self):
        scheduler = SingleConcurrencyScheduler()
        active = Event()
        release = Event()
        order = []

        def backend(prompt):
            order.append(prompt)
            if prompt == "first":
                active.set()
                if not release.wait(5):
                    raise TimeoutError("Test did not release first request.")
            return prompt

        runtime = FixtureRuntime(backend)
        gateway = Gateway(Settings(), runtime=runtime, scheduler=scheduler)
        with ThreadPoolExecutor(max_workers=3) as workers:
            first = workers.submit(gateway.generate, GenerationRequest("first"))
            try:
                self.assertTrue(active.wait(3))
                second = workers.submit(gateway.generate, GenerationRequest("second"))
                wait_for_waiters(scheduler, 1)
                third = workers.submit(gateway.generate, GenerationRequest("third"))
                wait_for_waiters(scheduler, 2)
                self.assertEqual(order, ["first"])
            finally:
                release.set()
            self.assertEqual([future.result(timeout=3).content for future in (first, second, third)],
                             ["first", "second", "third"])
        self.assertEqual(order, ["first", "second", "third"])

    def test_queue_deadline_removes_expired_request_before_dispatch(self):
        scheduler = SingleConcurrencyScheduler()
        fixture = FixtureRuntime()
        gateway = Gateway(Settings(), runtime=fixture, scheduler=scheduler)
        with ThreadPoolExecutor(max_workers=1) as workers, scheduler.slot():
            expired = workers.submit(gateway.generate, GenerationRequest("expire", queue_timeout_seconds=0.05))
            with self.assertRaises(QueueDeadlineExceeded):
                expired.result(timeout=3)
            self.assertEqual(scheduler.waiting_count, 0)
            self.assertEqual(fixture.dispatches, 0)
        self.assertTrue(gateway.generate(GenerationRequest("next", queue_timeout_seconds=1)).complete)

    def test_failed_runtime_releases_slot(self):
        def backend(prompt):
            if prompt == "fail":
                raise ConnectionError("Fixture transport failed")
            return prompt

        gateway = Gateway(Settings(), runtime=FixtureRuntime(backend))
        with self.assertRaises(InferenceConnectionError):
            gateway.generate(GenerationRequest("fail"))
        self.assertEqual(gateway.generate(GenerationRequest("retry", queue_timeout_seconds=1)).content, "retry")

    def test_ollama_observations_preserve_cli_response_shape(self):
        settings = Settings()
        with patch("forgemesh.inference.ollama.HTTPConnection", autospec=True) as connect:
            connection = connect.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.side_effect = [
                json.dumps(payload).encode() for payload in (
                    {"models": []},
                    {"model": settings.model, "message": {"content": "Hello"}, "done_reason": "stop", "load_duration": 400},
                    {"models": [{"name": settings.model, "size": 1000, "size_vram": 900}]},
                )
            ]
            client = OllamaClient(settings)
            self.assertIsNone(client.loaded_model_memory())
            generation = client.generate("Hi")
            memory = client.loaded_model_memory()
        self.assertEqual([call.args for call in connection.request.call_args_list],
                         [("GET", "/api/ps"), ("POST", "/api/chat"), ("GET", "/api/ps")])
        self.assertEqual(generation.load_duration_ns, 400)
        self.assertNotIn("load_duration_ns", generation.json_payload())
        self.assertEqual((memory.size_bytes, memory.vram_bytes), (1000, 900))
