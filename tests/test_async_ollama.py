import asyncio
import json
import unittest

import httpx

from forgemesh.config import Settings
from forgemesh.inference.errors import (
    InferenceConnectionError,
    InferenceServerError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    ModelUnavailableError,
)
from forgemesh.inference.ollama import AsyncOllamaClient


class TrackingTransport(httpx.MockTransport):
    closed = False

    async def aclose(self):
        self.closed = True
        await super().aclose()


class TestAsyncOllamaClient(unittest.IsolatedAsyncioTestCase):
    async def test_generates_a_buffered_response_from_local_ollama(self):
        settings = Settings(timeout=3, context_size=2048, max_output_tokens=64)

        async def respond(request):
            self.assertEqual(str(request.url), "http://127.0.0.1:11434/api/chat")
            self.assertEqual(request.method, "POST")
            self.assertEqual(json.loads(request.content), {
                "model": settings.model,
                "messages": [{"role": "user", "content": "Hi"}],
                "think": False,
                "stream": False,
                "options": {"num_ctx": 2048, "num_predict": 64},
            })
            return httpx.Response(200, json={
                "model": settings.model, "message": {"content": "Hello"},
                "done": True, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 2,
            })

        transport = TrackingTransport(respond)
        result = await AsyncOllamaClient(settings, transport=transport).generate("Hi")

        self.assertEqual(result.content, "Hello")
        self.assertEqual((result.input_tokens, result.output_tokens), (7, 2))
        self.assertTrue(result.complete)
        self.assertTrue(transport.closed)

    async def test_maps_transport_errors_without_retrying(self):
        for source, expected in (
            (httpx.ReadTimeout, InferenceTimeoutError),
            (httpx.ConnectError, InferenceConnectionError),
            (httpx.RemoteProtocolError, InvalidInferenceResponseError),
        ):
            with self.subTest(source=source):
                calls = []

                async def fail(request):
                    calls.append(request)
                    raise source("transport failure", request=request)

                transport = TrackingTransport(fail)
                with self.assertRaises(expected) as caught:
                    await AsyncOllamaClient(Settings(), transport=transport).generate("Hi")
                self.assertIsInstance(caught.exception.__cause__, source)
                self.assertEqual(len(calls), 1)
                self.assertTrue(transport.closed)

    async def test_maps_http_status_and_invalid_response_body(self):
        cases = (
            (404, b"{}", ModelUnavailableError),
            (503, b"{}", InferenceServerError),
            (200, b"{", InvalidInferenceResponseError),
            (200, b'{"message":{"content":false}}', InvalidInferenceResponseError),
        )
        for status, body, expected in cases:
            with self.subTest(status=status, body=body):
                transport = TrackingTransport(lambda _: httpx.Response(status, content=body))
                with self.assertRaises(expected):
                    await AsyncOllamaClient(Settings(), transport=transport).generate("Hi")
                self.assertTrue(transport.closed)

    async def test_total_deadline_cancels_a_request_that_never_finishes(self):
        async def stall(_):
            await asyncio.Future()

        transport = TrackingTransport(stall)
        with self.assertRaisesRegex(InferenceTimeoutError, "async request limit 1s"):
            await AsyncOllamaClient(Settings(timeout=1), transport=transport).generate("Hi")
        self.assertTrue(transport.closed)

    async def test_cancellation_propagates_and_closes_the_transport(self):
        started = asyncio.Event()

        async def stall(_):
            started.set()
            await asyncio.Future()

        transport = TrackingTransport(stall)
        client = AsyncOllamaClient(Settings(), transport=transport)
        task = asyncio.create_task(client.generate("Hi"))
        await asyncio.wait_for(started.wait(), timeout=3)
        task.cancel()

        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(transport.closed)
