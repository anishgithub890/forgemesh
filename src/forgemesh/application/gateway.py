"""In-process gateway for generation through the approved local route."""

import hashlib
import json
from collections.abc import Callable, Generator, Iterator
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Literal

from forgemesh.application.circuit_breaker import CircuitBreaker
from forgemesh.application.metrics import GatewayMetrics, InferenceAttempt
from forgemesh.application.rate_limit import TokenBucket
from forgemesh.application.response_cache import CacheScope, ResponseCache, ResponseCacheKey
from forgemesh.application.retry import RetryPolicy
from forgemesh.application.routing import RuleBasedRouter, TaskKind
from forgemesh.application.scheduler import SingleConcurrencyScheduler
from forgemesh.config import OLLAMA_ENDPOINT, Settings
from forgemesh.inference.contracts import Generation, StreamComplete, StreamEvent, StreamFailure, StreamText
from forgemesh.inference.deadline import Deadline, remaining_timeout, use_deadline
from forgemesh.inference.errors import (
    CircuitOpenError, IncompleteGenerationError, InferenceError, InvalidInferenceResponseError, NoRouteError,
    RequestDeadlineExceeded, UnsupportedRuntimeCapabilityError,
)
from forgemesh.inference.runtime import (
    BufferedRuntimeAdapter, CacheRevisionRuntime, LocalClientFactory, RuntimeAdapter, RuntimeCapability, RuntimeMetadata,
    StreamingRuntimeAdapter,
)
from forgemesh.inference.token_budget import estimate_prompt_tokens, estimate_schema_tokens, validate_prompt_budget


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    model_alias: str | None = None
    endpoint: str = OLLAMA_ENDPOINT
    response_schema: dict | None = None
    task_kind: TaskKind | None = None
    queue_timeout_seconds: float | None = None
    cache_scope: CacheScope | None = None
    cache_policy: Literal["read_only", "mutation", "tool"] | None = None
    deadline_seconds: float | None = None


class Gateway:
    def __init__(
        self,
        settings: Settings,
        client_factory: LocalClientFactory | None = None,
        *,
        runtime: RuntimeAdapter | None = None,
        router: RuleBasedRouter | None = None,
        scheduler: SingleConcurrencyScheduler | None = None,
        token_bucket: TokenBucket | None = None,
        response_cache: ResponseCache | None = None,
        retry_policy: RetryPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        metrics: GatewayMetrics | None = None,
    ):
        if runtime is None:
            if client_factory is None:
                raise ValueError("Configure a local runtime or buffered client factory.")
            runtime = BufferedRuntimeAdapter(client_factory)
        elif client_factory is not None:
            raise ValueError("Configure exactly one local runtime or buffered client factory.")
        self._settings = settings
        self._runtime = runtime
        self._router = router
        self._scheduler = SingleConcurrencyScheduler() if scheduler is None else scheduler
        self._token_bucket = token_bucket
        self._response_cache = response_cache
        self._retry = RetryPolicy() if retry_policy is None else retry_policy
        self._circuit_breaker = circuit_breaker
        self._metrics = metrics

    @property
    def runtime_metadata(self) -> RuntimeMetadata:
        return self._runtime.metadata

    def generate(self, request: GenerationRequest) -> Generation:
        deadline = self._retry.deadline(request.deadline_seconds)
        failures = 0
        with use_deadline(deadline):
            while True:
                remaining_timeout()
                try:
                    result = self._generate_once(request)
                    remaining_timeout()
                    return result
                except InferenceError as error:
                    failures += 1
                    if not self._wait_to_retry(request, error, failures, deadline):
                        raise

    def _generate_once(self, request: GenerationRequest) -> Generation:
        settings, tokens = self._prepare(request, "buffered")
        cache = self._response_cache
        key = self._cache_key(request, settings) if cache is not None else None
        if cache is not None and key is not None:
            cached = cache.get(key)
            if cached is not None:
                return replace(
                    cached, cache_hit=True, input_tokens=None, output_tokens=None, duration_seconds=0.0,
                    decode_duration_ns=None, load_duration_ns=None, queue_wait_seconds=None,
                )
        with self._admission(settings, tokens, request.queue_timeout_seconds) as (settle, attempt):
            result = self._runtime.generate(request.prompt, settings=settings, schema=request.response_schema)
            _check_result(result, settings, settle)
            if attempt is not None:
                attempt.result(result)
        if cache is not None and key is not None and result.complete:
            # Skip the write if the model revision changed during generation.
            try:
                confirmed = self._cache_key(request, settings)
            except InferenceError:
                confirmed = None
            if confirmed == key:
                cache.put(key, result)
        return result

    def stream(self, request: GenerationRequest) -> Generator[StreamEvent, None, None]:
        deadline = self._retry.deadline(request.deadline_seconds)
        failures = 0
        partial = False
        excluded_alias = None
        try:
            while True:
                with closing(self._stream_once(request, excluded_alias)) as events:
                    while True:
                        with use_deadline(deadline):
                            remaining_timeout()
                            event = next(events)
                            remaining_timeout()
                        if isinstance(event, StreamFailure) and not event.partial:
                            if (
                                isinstance(event.error, CircuitOpenError)
                                and excluded_alias is None
                                and request.model_alias is None
                                and request.task_kind is not None
                                and request.cache_policy not in ("mutation", "tool")
                            ):
                                excluded_alias = event.error.model
                                break
                            failures += 1
                            if self._wait_to_retry(request, event.error, failures, deadline):
                                break
                        if isinstance(event, StreamText):
                            partial = True
                            yield event
                        else:
                            yield event
                            return
        except RequestDeadlineExceeded as error:
            yield StreamFailure(error, partial)

    def _stream_once(
        self, request: GenerationRequest, excluded_alias: str | None,
    ) -> Generator[StreamEvent, None, None]:
        partial = False
        try:
            settings, tokens = self._prepare(request, "stream", excluded_alias=excluded_alias)
            with self._admission(settings, tokens, request.queue_timeout_seconds) as (settle, attempt):
                if not isinstance(self._runtime, StreamingRuntimeAdapter):
                    raise UnsupportedRuntimeCapabilityError("The runtime has no streaming adapter.")
                with closing(self._runtime.stream(request.prompt, settings=settings, schema=request.response_schema)) as events:
                    for event in events:
                        if isinstance(event, Generation):
                            _check_result(event, settings, settle)
                            if attempt is not None:
                                attempt.result(event)
                            if event.complete:
                                terminal = StreamComplete(event)
                            else:
                                terminal = StreamFailure(
                                    IncompleteGenerationError("Incomplete generation."), partial, event,
                                )
                            break
                        if not isinstance(event, str):
                            raise InvalidInferenceResponseError("The runtime returned an invalid streaming event.")
                        if event:
                            if not partial and attempt is not None:
                                attempt.first_text()
                            partial = True
                            yield StreamText(event)
                    else:
                        raise InvalidInferenceResponseError("Stream ended without a final generation result.")
        except InferenceError as error:
            terminal = StreamFailure(error, partial)
        yield terminal

    @contextmanager
    def _admission(
        self, settings: Settings, tokens: int, timeout: float | None,
    ) -> Iterator[tuple[Callable[[int], None] | None, InferenceAttempt | None]]:
        settle = self._token_bucket.reserve(tokens) if self._token_bucket is not None else None
        dispatched = False
        try:
            with self._scheduler.slot(timeout_seconds=remaining_timeout(timeout)) as waited:
                remaining_timeout()
                breaker = self._circuit_breaker
                guard = breaker.protect(self.runtime_metadata.name, settings.model) if breaker else nullcontext()
                with guard:
                    dispatched = True
                    measurement = self._metrics.measure(settings.model, waited) if self._metrics else nullcontext()
                    with measurement as attempt:
                        yield settle, attempt
        except BaseException:
            if settle is not None and not dispatched:
                settle(0)
            raise

    def _prepare(
        self, request: GenerationRequest, capability: RuntimeCapability, *, excluded_alias: str | None = None,
    ) -> tuple[Settings, int]:
        if request.endpoint != OLLAMA_ENDPOINT:
            raise ValueError("Gateway generation requires the configured loopback Ollama endpoint.")
        settings = (
            self._settings if request.model_alias is None
            else replace(self._settings, model=request.model_alias)
        )
        if not request.prompt.strip():
            raise ValueError("Prompt cannot be empty")
        validate_prompt_budget(
            request.prompt, context_size=settings.context_size, max_output_tokens=settings.max_output_tokens,
        )
        required = {capability}
        if request.response_schema is not None:
            required.add("response_schema")
        missing = required - self.runtime_metadata.capabilities
        if missing:
            raise UnsupportedRuntimeCapabilityError(
                f"Runtime {self.runtime_metadata.name} does not support {', '.join(sorted(missing))}."
            )
        task_routed = request.model_alias is None and request.task_kind is not None
        tokens = 0
        if task_routed or self._token_bucket is not None:
            tokens = (
                estimate_prompt_tokens(request.prompt) + estimate_schema_tokens(request.response_schema)
                + settings.max_output_tokens
            )
        if task_routed:
            if self._router is None:
                raise NoRouteError("No task router is configured for this gateway.")
            if tokens > settings.context_size:
                raise NoRouteError(
                    f"Configured context allows {settings.context_size} tokens, but the routed request needs {tokens}."
                )
            selected = self._router.select(
                request.task_kind, required_tokens=tokens, required_capabilities=frozenset(required),
                excluded_alias=excluded_alias,
            )
            settings = replace(
                settings, model=selected.alias, context_size=min(settings.context_size, selected.context_limit),
            )
        return settings, tokens

    def _cache_key(self, request: GenerationRequest, settings: Settings) -> ResponseCacheKey | None:
        if request.cache_policy != "read_only" or request.cache_scope is None:
            return None
        if not isinstance(self._runtime, CacheRevisionRuntime):
            return None
        revision = self._runtime.cache_model_revision(settings, request.response_schema)
        if not revision:
            return None
        schema_sha256 = None
        if request.response_schema is not None:
            encoded = json.dumps(request.response_schema, sort_keys=True, separators=(",", ":"), allow_nan=False)
            schema_sha256 = hashlib.sha256(encoded.encode()).hexdigest()
        return ResponseCacheKey(
            request.cache_scope, self.runtime_metadata.name, revision, settings,
            hashlib.sha256(request.prompt.encode()).hexdigest(), schema_sha256,
        )

    def _wait_to_retry(
        self, request: GenerationRequest, error: InferenceError, failures: int, deadline: Deadline | None,
    ) -> bool:
        return request.cache_policy not in ("mutation", "tool") and self._retry.wait_to_retry(error, failures, deadline)


def _check_result(result: Generation, settings: Settings, settle: Callable[[int], None] | None) -> None:
    if result.model != settings.model:
        raise InvalidInferenceResponseError("The local runtime returned a different model than requested.")
    if settle is not None and result.input_tokens is not None and result.output_tokens is not None:
        settle(result.input_tokens + result.output_tokens)
