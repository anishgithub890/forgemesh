"""Check a bundled model manifest against fixture or live Ollama inventory."""

import argparse
import json
import sys

from pydantic import ValidationError

from forgemesh.config import Settings
from forgemesh.inference.errors import InferenceError, ModelRevisionError
from forgemesh.inference.model_registry import ModelRegistry, load_model_registry, verify_installed_model
from forgemesh.inference.ollama import OllamaClient


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="Read the local Ollama inventory")
    mode.add_argument("--deny", choices=("wrong-digest", "unknown-license", "unapproved-alias"))
    args = parser.parse_args()
    try:
        if args.live:
            manifest = OllamaClient(Settings.from_env()).check_model()
        else:
            registry = load_model_registry()
            manifest = registry.require(Settings().model)
            if args.deny in ("unknown-license", "unapproved-alias"):
                document = registry.model_dump(mode="json")
                entry = next(item for item in document["models"] if item["alias"] == manifest.alias)
                if args.deny == "unknown-license":
                    entry["license"] = "unknown"
                else:
                    entry["alias"] = "qwen3:cloud"
                ModelRegistry.model_validate_json(json.dumps(document))
            verify_installed_model(manifest, {"models": [{
                "name": manifest.alias,
                "digest": "0" * 64 if args.deny == "wrong-digest" else manifest.digest,
                "details": {"quantization_level": manifest.quantization},
            }]})
    except (ValidationError, ModelRevisionError) as error:
        if args.deny:
            print(json.dumps({"status": "denied", "scenario": args.deny, "error": type(error).__name__}, indent=2))
            return 0
        print(error, file=sys.stderr)
        return 1
    except (InferenceError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    if args.deny:
        print("The registry accepted an invalid fixture.", file=sys.stderr)
        return 1
    print(json.dumps({"status": "ready", "model": manifest.model_dump(mode="json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
