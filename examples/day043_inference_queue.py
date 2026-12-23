"""Exercise bounded async inference, cancellation, and queue deadlines."""

import argparse
import asyncio
import json

from forgemesh.application.ask import ask_async
from forgemesh.application.inference_queue import AsyncInferenceQueue
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import QueueDeadlineExceeded, QueueSaturated


class FixtureAsyncClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.dispatches: list[str] = []

    async def generate(self, prompt: str) -> Generation:
        self.dispatches.append(prompt)
        if prompt == "first":
            self.started.set()
            await self.release.wait()
        return Generation("fixture", prompt, 1, 1, 0.0, "stop")


async def wait_until_queued(queue: AsyncInferenceQueue, count: int) -> None:
    async with asyncio.timeout(3):
        while queue.waiting_count < count:
            await asyncio.sleep(0)


async def demo(expire: bool) -> dict:
    queue = AsyncInferenceQueue(max_waiting=1)
    client = FixtureAsyncClient()
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(ask_async(client, "first", queue=queue))
        await asyncio.wait_for(client.started.wait(), timeout=3)
        try:
            if expire:
                try:
                    await ask_async(client, "expired", queue=queue, queue_timeout_seconds=0.05)
                except QueueDeadlineExceeded:
                    return {"status": "queue_timeout", "dispatches": client.dispatches, "waiting": queue.waiting_count}
                raise RuntimeError("The queued fixture should have expired.")

            cancelled = tasks.create_task(ask_async(client, "cancelled", queue=queue))
            await wait_until_queued(queue, 1)
            try:
                await ask_async(client, "overflow", queue=queue)
            except QueueSaturated as error:
                saturation = type(error).__name__
            else:
                raise RuntimeError("The fixture should have rejected the overflow.")
            cancelled.cancel()
            try:
                await cancelled
            except asyncio.CancelledError:
                pass
            replacement = tasks.create_task(ask_async(client, "replacement", queue=queue))
            await wait_until_queued(queue, 1)
        finally:
            client.release.set()
    return {
        "status": "completed", "saturation": saturation, "cancelled": cancelled.cancelled(),
        "dispatches": client.dispatches, "queue_wait_ms": replacement.result().queue_wait_seconds * 1000,
        "waiting": queue.waiting_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expire", action="store_true", help="Let a queued request expire before dispatch")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(demo(args.expire)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
