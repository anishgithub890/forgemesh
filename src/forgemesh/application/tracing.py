"""Emit local JSONL spans using a fixed set of fields and stage names."""

import json
from asyncio import CancelledError
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from threading import Lock
from time import monotonic, time_ns
from typing import TextIO
from uuid import uuid4

from forgemesh.inference.errors import InferenceError


class Stage(StrEnum):
    REPAIR = "repair"
    MODEL = "model"
    RETRIEVAL = "retrieval"
    TOOL = "tool"
    VERIFICATION = "verification"


class _Outcome(StrEnum):
    SUCCESS = "success"
    UNRESOLVED = "unresolved"
    ERROR = "error"
    CANCELLED = "cancelled"


@dataclass
class Span:
    run_id: str
    span_id: str
    _outcome: _Outcome = _Outcome.SUCCESS

    def mark_unresolved(self) -> None:
        self._outcome = _Outcome.UNRESOLVED


class LocalTracer:
    def __init__(self, output: TextIO, *, clock: Callable[[], float] = monotonic):
        self._output = output
        self._clock = clock
        self._lock = Lock()
        self.dropped_spans = 0

    @contextmanager
    def span(self, stage: Stage, *, parent: Span | None = None) -> Iterator[Span]:
        span_id = uuid4().hex
        run_id = span_id if parent is None else parent.run_id
        name = Stage(stage).value
        started_at_unix_ns = time_ns()
        started = self._clock()
        span = Span(run_id, span_id)
        error_code = None
        try:
            yield span
        except (CancelledError, GeneratorExit, KeyboardInterrupt):
            span._outcome = _Outcome.CANCELLED
            raise
        except BaseException as error:
            span._outcome = _Outcome.ERROR
            if isinstance(error, InferenceError):
                error_code = "inference_error"
            elif isinstance(error, ValueError):
                error_code = "invalid_input"
            else:
                error_code = "unexpected_error"
            raise
        finally:
            line = json.dumps({
                "run_id": run_id,
                "span_id": span_id,
                "parent_span_id": parent.span_id if parent else None,
                "stage": name,
                "started_at_unix_ns": started_at_unix_ns,
                "duration_seconds": self._clock() - started,
                "outcome": span._outcome.value,
                "error_code": error_code,
            })
            with self._lock:
                try:
                    self._output.write(line + "\n")
                    self._output.flush()
                except (OSError, ValueError):
                    self.dropped_spans += 1


@contextmanager
def trace_span(
    tracer: LocalTracer | None, stage: Stage, *, parent: Span | None = None,
) -> Iterator[Span | None]:
    if tracer is None:
        yield None
    else:
        with tracer.span(stage, parent=parent) as span:
            yield span
