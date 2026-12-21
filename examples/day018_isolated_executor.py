"""Run the macOS sandbox fixture or exercise timeout and cancellation."""

import argparse
import json
from dataclasses import asdict
from threading import Event, Timer

from forgemesh.executor import MacOSFixtureExecutor, SandboxUnavailable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-timeout", action="store_true")
    mode.add_argument("--check-cancel", action="store_true")
    args = parser.parse_args()

    profile = "pytest-timeout-fixture" if args.check_timeout or args.check_cancel else "pytest-fixture"
    cancel = Event()
    timer = Timer(0.8, cancel.set)
    if args.check_cancel:
        timer.start()
    try:
        result = MacOSFixtureExecutor().run(
            profile, timeout_seconds=1.5 if args.check_timeout else 10.0, cancel=cancel,
        )
    except SandboxUnavailable as error:
        print(json.dumps({"status": "unavailable", "detail": str(error)}, indent=2))
        return 2
    except KeyboardInterrupt:
        print(json.dumps({"status": "cancelled"}, indent=2))
        return 130
    finally:
        timer.cancel()

    print(json.dumps(asdict(result), indent=2))
    return {"passed": 0, "failed": 1, "timed_out": 1, "cancelled": 130}[result.status]


if __name__ == "__main__":
    raise SystemExit(main())
