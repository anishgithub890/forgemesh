"""Compare an ideal Q4 weight estimate with local Ollama memory snapshots."""

import argparse
import json
import sys
from dataclasses import replace
from http.client import HTTPConnection, HTTPException

from forgemesh.config import Settings
from forgemesh.inference.ollama import OLLAMA_HOST, OLLAMA_PORT, OllamaClient


CONTEXT_SIZES = (2048, 4096)
PROMPT = "Reply with only the word hello."


def ideal_q4_weight_bytes(parameter_count: int) -> int:
    """Pack two four-bit weights per byte, rounding up for odd counts."""
    if type(parameter_count) is not int or parameter_count <= 0:
        raise ValueError("Expected a positive integer parameter count in Ollama model metadata.")
    return (parameter_count + 1) // 2


def local_metadata(path: str, timeout: int, payload: dict | None = None) -> dict:
    connection = HTTPConnection(OLLAMA_HOST, OLLAMA_PORT, timeout=timeout)
    method = "GET" if payload is None else "POST"
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    try:
        connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"Ollama returned HTTP {response.status} for {path}.")
            return json.load(response)
    finally:
        connection.close()


def runner_snapshot(settings: Settings) -> dict | None:
    models = local_metadata("/api/ps", settings.timeout)["models"]
    for model in models:
        if model["name"] == settings.model:
            return {
                "context_tokens": model.get("context_length"),
                "model_bytes": model["size"],
                "accelerator_bytes": model["size_vram"],
            }
    return None


def measure_context(settings: Settings) -> dict:
    before = runner_snapshot(settings)
    client = OllamaClient(settings)
    samples = {}
    for phase in ("first", "warm"):
        result = client.generate(PROMPT)
        if result.finish_reason not in {"stop", "length"}:
            raise RuntimeError(f"Unexpected finish reason for the {phase} run: {result.finish_reason}.")
        samples[phase] = {
            "latency_seconds": result.duration_seconds,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "finish_reason": result.finish_reason,
            "runner": runner_snapshot(settings),
        }
    return {"requested_context_tokens": settings.context_size, "before": before, **samples}


def quantization_report(settings: Settings) -> dict:
    inventory = local_metadata("/api/tags", settings.timeout)["models"]
    installed = next((model for model in inventory if model["name"] == settings.model), None)
    if installed is None:
        raise ValueError(f"Run `ollama pull {settings.model}` to install the selected model.")

    details = local_metadata("/api/show", settings.timeout, {"model": settings.model})
    parameter_count = details["model_info"]["general.parameter_count"]
    return {
        "model": settings.model,
        "digest": installed["digest"],
        "ollama_version": local_metadata("/api/version", settings.timeout)["version"],
        "quantization": details["details"]["quantization_level"],
        "parameters": parameter_count,
        "ideal_q4_weight_bytes": ideal_q4_weight_bytes(parameter_count),
        "installed_model_bytes": installed["size"],
        "max_output_tokens": settings.max_output_tokens,
        "contexts": [
            measure_context(replace(settings, context_size=context_size))
            for context_size in CONTEXT_SIZES
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check Q4 arithmetic without Ollama")
    if parser.parse_args().check:
        assert ideal_q4_weight_bytes(4_000_000_000) == 2_000_000_000
        assert ideal_q4_weight_bytes(3) == 2
        print("Passed: Q4 weight size and odd parameter rounding.")
        return 0

    try:
        settings = replace(Settings.from_env(), max_output_tokens=64)
        report = quantization_report(settings)
    except (OSError, HTTPException, KeyError, TypeError, ValueError, RuntimeError) as error:
        print(f"Quantization lab failed: {error}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
