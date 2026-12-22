"""Exercise FIFO admission, queue deadlines, and local model residency."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from time import monotonic, sleep

from examples.day037_runtime_adapters import FixtureRuntime
from forgemesh.application.ask import parse_structured_generation, structured_prompt
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.scheduler import SingleConcurrencyScheduler
from forgemesh.config import Settings
from forgemesh.inference.contracts import StructuredMessage
from forgemesh.inference.errors import InferenceError, QueueDeadlineExceeded
from forgemesh.inference.ollama import OllamaClient, OllamaRuntimeAdapter


def wait_for_waiters(scheduler: SingleConcurrencyScheduler, count: int) -> None:
    deadline = monotonic() + 3
    while scheduler.waiting_count < count:
        if monotonic() >= deadline:
            raise TimeoutError("Fixture did not enter the queue.")
        sleep(0.001)


def fixture_report(expire: bool) -> dict:
    scheduler = SingleConcurrencyScheduler()
    order = []

    def backend(prompt):
        order.append(prompt)
        return "Hello from the scheduled runtime."

    gateway = Gateway(Settings(), runtime=FixtureRuntime(backend), scheduler=scheduler)
    with ThreadPoolExecutor(max_workers=2) as workers:
        with scheduler.slot():
            first = workers.submit(gateway.generate, GenerationRequest("first", queue_timeout_seconds=0.05 if expire else None))
            if expire:
                try:
                    first.result(timeout=3)
                except QueueDeadlineExceeded:
                    return {"status": "queue_timeout", "dispatches": len(order), "waiting": scheduler.waiting_count}
                raise RuntimeError("Fixture should have expired while the slot was occupied.")
            wait_for_waiters(scheduler, 1)
            second = workers.submit(gateway.generate, GenerationRequest("second"))
            wait_for_waiters(scheduler, 2)
        first.result(timeout=3)
        second.result(timeout=3)
    return {"status": "completed", "dispatches": len(order), "dispatch_order": order}


def live_report(model: str | None) -> dict:
    settings = Settings.from_env(model_override=model)
    probe = OllamaClient(settings)
    gateway = Gateway(settings, runtime=OllamaRuntimeAdapter())
    prompt = structured_prompt(
        'Return exactly this JSON object with no extra text: {"action":{"type":"finish","summary":"Hello."}}'
    )
    request = GenerationRequest(prompt, response_schema=StructuredMessage.model_json_schema())
    samples = []
    for _ in range(2):
        before = probe.loaded_model_memory()
        started = monotonic()
        result = gateway.generate(request)
        elapsed = monotonic() - started
        parse_structured_generation(result)
        after = probe.loaded_model_memory()
        samples.append({
            "resident_before": before is not None,
            "load_ms": None if result.load_duration_ns is None else result.load_duration_ns / 1_000_000,
            "request_ms": round(elapsed * 1000, 3),
            "loaded_memory": None if after is None else asdict(after),
        })
    return {"status": "completed", "model": settings.model, "samples": samples}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--expire", action="store_true", help="Expire a request behind an occupied slot")
    mode.add_argument("--live", action="store_true", help="Measure local Ollama load time and resident memory")
    parser.add_argument("--model", help="Choose the approved local model for the live measurement")
    args = parser.parse_args()
    if args.model and not args.live:
        parser.error("--model requires --live")
    try:
        report = live_report(args.model) if args.live else fixture_report(args.expire)
    except (InferenceError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
