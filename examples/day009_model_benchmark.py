"""Measure local Qwen structured output with the EXP-001 prompt suite."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from examples.day005_quantization import local_metadata, runner_snapshot
from forgemesh.application.ask import parse_structured_generation, structured_prompt
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation, StructuredMessage
from forgemesh.inference.errors import InferenceError, InvalidInferenceResponseError
from forgemesh.inference.ollama import OllamaClient


ANSWERS = (
    ("py-function", "Which Python keyword starts a regular function definition?", "def"),
    ("py-return", "Which Python keyword sends a value back from a function?", "return"),
    ("py-length", "Which Python built-in returns the number of items in a list?", "len"),
    ("py-none", "What value does a Python function return when it falls off the end?", "None"),
    ("py-list", "What is the name of the Python type produced by [1, 2]?", "list"),
    ("py-import", "Which Python keyword loads a module by name?", "import"),
    ("py-raise", "Which Python keyword explicitly triggers an exception?", "raise"),
    ("py-break", "Which Python keyword exits the innermost loop?", "break"),
    ("git-status", "Which Git command shows the state of the working tree?", "git status"),
    ("git-diff", "Which Git command shows unstaged changes?", "git diff"),
)
SEARCHES = (
    ("normalize_email", 3), ("parse_config", 2), ("load_manifest", 5),
    ("render_report", 1), ("format_duration", 4), ("read_settings", 6),
    ("build_index", 7), ("update_cache", 8), ("parse_prompt", 9), ("write_summary", 10),
)
SUITE = tuple(
    (task_id, f"{question} Put only the answer in the summary.", {"type": "finish", "summary": answer})
    for task_id, question, answer in ANSWERS
) + tuple(
    (f"find-{query}", f"Search the codebase for {query} and return at most {limit} matches.",
     {"type": "tool_call", "tool": "search_code", "args": {"query": query, "limit": limit}})
    for query, limit in SEARCHES
)


def evaluate(result: Generation, expected: dict) -> dict:
    rate = None
    if result.output_tokens is not None and result.decode_duration_ns:
        rate = round(result.output_tokens * 1_000_000_000 / result.decode_duration_ns, 3)

    action = None
    try:
        action = parse_structured_generation(result).action.model_dump()
    except InvalidInferenceResponseError:
        pass

    if action is not None and action["type"] == expected["type"] == "finish":
        success = action["summary"].strip("` .").casefold() == expected["summary"].casefold()
    else:
        success = action == expected

    return {
        "elapsed_seconds": result.duration_seconds,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "decode_tokens_per_second": rate,
        "finish_reason": result.finish_reason,
        "nonempty": bool(result.content.strip()),
        "schema_valid": action is not None,
        "task_success": success,
        "action": action,
    }


def measure(client: OllamaClient, task: tuple, phase: str, attempt: int) -> dict:
    task_id, prompt, expected = task
    start = time.perf_counter()
    first_text = None
    try:
        with closing(client.stream(structured_prompt(prompt), schema=StructuredMessage.model_json_schema())) as events:
            for event in events:
                if isinstance(event, Generation):
                    measurements = evaluate(event, expected)
                    break
                if first_text is None and event.strip():
                    first_text = round(time.perf_counter() - start, 3)
            else:
                raise InvalidInferenceResponseError("Stream ended without a generation result.")
    except InferenceError as error:
        measurements = {
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "input_tokens": None, "output_tokens": None, "decode_tokens_per_second": None,
            "finish_reason": None, "nonempty": first_text is not None, "schema_valid": False,
            "task_success": False, "action": None, "error": type(error).__name__,
        }
    return {
        "record": "sample", "phase": phase, "attempt": attempt, "task_id": task_id,
        "first_text_seconds": first_text, "peak_ram_bytes": None, **measurements,
    }


def model_manifest(settings: Settings, quick: bool) -> dict:
    inventory = local_metadata("/api/tags", settings.timeout)["models"]
    model = next((entry for entry in inventory if entry["name"] == settings.model), None)
    if model is None:
        raise ValueError(f"Model {settings.model} is missing from local Ollama.")
    details = local_metadata("/api/show", settings.timeout, {"model": settings.model})
    license_text = details.get("license") or ""
    hardware = {"os": platform.platform(), "architecture": platform.machine(), "cpu": platform.processor()}
    if platform.system() == "Darwin":
        cpu, memory = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string", "hw.memsize"], text=True
        ).splitlines()
        hardware.update(cpu=cpu, memory_bytes=int(memory))
    return {
        "record": "manifest", "experiment": "EXP-001", "quick": quick,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "suite_sha256": hashlib.sha256(json.dumps(SUITE).encode()).hexdigest(),
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model": settings.model, "model_digest": model["digest"],
        "quantization": model["details"]["quantization_level"],
        "license": "Apache-2.0" if "Apache License" in license_text and "Version 2.0" in license_text else None,
        "license_sha256": hashlib.sha256(license_text.encode()).hexdigest() if license_text else None,
        "ollama_version": local_metadata("/api/version", settings.timeout)["version"],
        "hardware": hardware, "context_tokens": settings.context_size,
        "max_output_tokens": settings.max_output_tokens, "socket_timeout_seconds": settings.timeout,
        "temperature": 0,
    }


def emit(record: dict) -> None:
    print(json.dumps(record, ensure_ascii=False), flush=True)


def run(settings: Settings, quick: bool) -> int:
    emit(model_manifest(settings, quick))
    client = OllamaClient(settings)
    samples = []
    for phase, tasks in (
        ("cold", [SUITE[0]] * (1 if quick else 3)),
        ("warm", [SUITE[0]] * (1 if quick else 10)),
        ("quality", (SUITE[0], SUITE[len(ANSWERS)]) if quick else SUITE),
    ):
        for attempt, task in enumerate(tasks, 1):
            if phase == "cold":
                local_metadata("/api/generate", settings.timeout, {
                    "model": settings.model, "keep_alive": 0, "stream": False,
                })
            before = runner_snapshot(settings)
            if (phase == "cold" and before is not None) or (phase == "warm" and before is None):
                raise RuntimeError(f"Could not establish the {phase} runner state for attempt {attempt}.")
            sample = measure(client, task, phase, attempt)
            sample["runner_before"] = before
            sample["runner_after"] = runner_snapshot(settings)
            emit(sample)
            samples.append(sample)

    summary = {"record": "summary"}
    for phase in ("cold", "warm", "quality"):
        group = [sample for sample in samples if sample["phase"] == phase]
        completed = [sample["elapsed_seconds"] for sample in group if sample["schema_valid"]]
        summary[phase] = {
            "attempts": len(group), "schema_valid": len(completed),
            "task_success": sum(sample["task_success"] for sample in group),
            "median_valid_elapsed_seconds": median(completed) if completed else None,
        }
    emit(summary)
    return 1 if any("error" in sample for sample in samples) else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run one cold, one warm, and two quality samples")
    args = parser.parse_args()
    try:
        return run(Settings.from_env(), args.quick)
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
