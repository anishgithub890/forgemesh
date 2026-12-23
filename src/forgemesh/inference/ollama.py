import asyncio
import json
import re
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException, HTTPResponse, RemoteDisconnected
from socket import socket

import httpx

from forgemesh.config import OLLAMA_ENDPOINT, OLLAMA_HOST, OLLAMA_PORT, Settings
from forgemesh.inference.contracts import Generation
from forgemesh.inference.deadline import remaining_timeout
from forgemesh.inference.embeddings import Embedding
from forgemesh.inference.errors import (
    InferenceConnectionError,
    InferenceServerError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    ModelUnavailableError,
    UnsupportedRuntimeCapabilityError,
)
from forgemesh.inference.model_registry import ModelManifest, load_model_registry, verify_installed_model
from forgemesh.inference.runtime import RuntimeMetadata
from forgemesh.inference.token_budget import validate_prompt_budget


EMBEDDING_MODEL = "qwen3-embedding:0.6b"


def _chat_payload(
    settings: Settings, prompt: str, *, stream: bool, schema: dict | None = None
) -> dict:
    validate_prompt_budget(prompt, context_size=settings.context_size, max_output_tokens=settings.max_output_tokens)

    payload = {
        "model": settings.model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "stream": stream,
        "think": False,
        "options": {
            "num_ctx": settings.context_size,
            "num_predict": settings.max_output_tokens,
        },
    }
    if schema is not None:
        payload["format"] = schema
        payload["options"]["temperature"] = 0
    return payload


def _message_content(data: dict) -> str:
    message = data.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise InvalidInferenceResponseError("Ollama returned an invalid chat response.")
    return content


def _generation_result(data: dict, content: str, elapsed: float) -> Generation:
    model = data.get("model")
    finish_reason = data.get("done_reason")
    input_tokens = data.get("prompt_eval_count")
    output_tokens = data.get("eval_count")
    decode_duration = data.get("eval_duration")
    load_duration = data.get("load_duration")

    if (
        not isinstance(model, str)
        or not model.strip()
        or data.get("done", True) is not True
        or (finish_reason is not None and not isinstance(finish_reason, str))
        or (finish_reason == "stop" and not content.strip())
        or any(
            count is not None and (type(count) is not int or count < 0)
            for count in (input_tokens, output_tokens)
        )
    ):
        raise InvalidInferenceResponseError("Ollama returned an invalid chat response.")

    return Generation(
        model=model,
        content=content,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        duration_seconds=round(elapsed, 3),
        finish_reason=finish_reason,
        decode_duration_ns=decode_duration if type(decode_duration) is int and decode_duration > 0 else None,
        load_duration_ns=load_duration if type(load_duration) is int and load_duration >= 0 else None,
    )


def _decode_response(body: bytes) -> dict:
    try:
        data = json.loads(body)
    except (ValueError, RecursionError) as error:
        raise InvalidInferenceResponseError("Ollama returned invalid JSON.") from error
    if not isinstance(data, dict) or "error" in data:
        raise InvalidInferenceResponseError("Ollama returned an invalid response object.")
    return data


def _model_unavailable(model: str) -> ModelUnavailableError:
    return ModelUnavailableError(
        f"Model {model} is unavailable in local Ollama. "
        f"Run `ollama pull {model}` or use --model with an installed approved tag."
    )


def _check_status(status: int, path: str, model: str) -> None:
    if status == 404 and path == "/api/chat":
        raise _model_unavailable(model)
    if status == 404 and path == "/api/embed":
        raise ModelUnavailableError(f"Run `ollama pull {model}` to install the local embedding model.")
    if status != 200:
        raise InferenceServerError(f"Ollama returned HTTP {status}.", status=status)


def _refresh_socket_timeout(sock: socket | None, timeout: int) -> None:
    available = remaining_timeout()
    if sock is not None and available is not None:
        sock.settimeout(min(timeout, available))


@contextmanager
def _open_response(
    method: str, path: str, payload: dict | None, *, timeout: int, model: str,
) -> Iterator[tuple[HTTPResponse, socket | None]]:
    connection = HTTPConnection(OLLAMA_HOST, OLLAMA_PORT, timeout=remaining_timeout(timeout))
    body = None if payload is None else json.dumps(payload)
    headers = {} if payload is None else {"Content-Type": "application/json"}
    try:
        connection.request(method, path, body=body, headers=headers)
        sock = connection.sock if remaining_timeout() is not None else None
        _refresh_socket_timeout(sock, timeout)
        with connection.getresponse() as response:
            _check_status(response.status, path, model)
            yield response, sock
    except TimeoutError as error:
        remaining_timeout()
        raise InferenceTimeoutError(
            f"Ollama timed out (socket timeout {timeout}s). "
            "Check server load or adjust FORGEMESH_TIMEOUT."
        ) from error
    except (RemoteDisconnected, OSError) as error:
        raise InferenceConnectionError(
            f"Could not communicate with Ollama at {OLLAMA_HOST}:{OLLAMA_PORT}. "
            "Check that the local server is running."
        ) from error
    except (HTTPException, ValueError, RecursionError) as error:
        raise InvalidInferenceResponseError("Ollama returned an invalid HTTP or JSON response.") from error
    finally:
        connection.close()


def _request_json(
    method: str, path: str, payload: dict | None = None, *, timeout: int, model: str,
) -> dict:
    with _open_response(method, path, payload, timeout=timeout, model=model) as (response, sock):
        _refresh_socket_timeout(sock, timeout)
        body = response.read()
        remaining_timeout()
        return _decode_response(body)


@dataclass(frozen=True)
class LoadedModelMemory:
    size_bytes: int
    vram_bytes: int | None


class OllamaClient:

    def __init__(self, settings: Settings | None = None):
        self.settings = (
            settings
            if settings is not None
            else Settings.from_env()
        )

    def check_model(self) -> ModelManifest:
        manifest = load_model_registry().require(self.settings.model)
        if self.settings.context_size > manifest.context_limit:
            raise ValueError("Configured context size exceeds the approved model context limit.")
        verify_installed_model(manifest, self.model_inventory())
        return manifest

    def model_inventory(self) -> dict:
        return _request_json("GET", "/api/tags", timeout=self.settings.timeout, model=self.settings.model)

    def loaded_model_memory(self) -> LoadedModelMemory | None:
        data = _request_json("GET", "/api/ps", timeout=self.settings.timeout, model=self.settings.model)
        models = data.get("models")
        if not isinstance(models, list) or any(not isinstance(model, dict) for model in models):
            raise InvalidInferenceResponseError("Ollama returned an invalid running model list.")
        for model in models:
            if model.get("name", model.get("model")) == self.settings.model:
                size, vram = model.get("size"), model.get("size_vram")
                if type(size) is not int or size < 0 or (vram is not None and (type(vram) is not int or vram < 0)):
                    raise InvalidInferenceResponseError("Ollama returned invalid loaded model memory.")
                return LoadedModelMemory(size, vram)
        return None

    def generate(self, prompt: str, *, schema: dict | None = None) -> Generation:
        payload = _chat_payload(self.settings, prompt, stream=False, schema=schema)
        start = time.perf_counter()
        data = _request_json("POST", "/api/chat", payload, timeout=self.settings.timeout, model=self.settings.model)
        elapsed = time.perf_counter() - start
        return _generation_result(data, _message_content(data), elapsed)

    def stream(self, prompt: str, *, schema: dict | None = None) -> Generator[str | Generation, None, None]:
        payload = _chat_payload(self.settings, prompt, stream=True, schema=schema)
        fragments: list[str] = []
        start = time.perf_counter()

        with _open_response(
            "POST", "/api/chat", payload, timeout=self.settings.timeout, model=self.settings.model,
        ) as (response, sock):
            lines = iter(response)
            while True:
                _refresh_socket_timeout(sock, self.settings.timeout)
                line = next(lines, None)
                remaining_timeout()
                if line is None:
                    raise InvalidInferenceResponseError("Ollama stream ended before its final event.")
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise InvalidInferenceResponseError("Ollama returned an invalid stream event.")
                if "error" in data:
                    raise InferenceServerError("Ollama reported an error during streaming.")
                if type(data.get("done")) is not bool:
                    raise InvalidInferenceResponseError("Ollama returned an invalid stream event.")

                text = _message_content(data)
                if text:
                    fragments.append(text)
                    yield text
                if data["done"]:
                    elapsed = time.perf_counter() - start
                    result = _generation_result(data, "".join(fragments), elapsed)
                    break
        yield result


class OllamaRuntimeAdapter:
    metadata = RuntimeMetadata("ollama", frozenset({"buffered", "response_schema", "stream"}))

    def __init__(self, client_factory: Callable[..., OllamaClient] = OllamaClient):
        self._client_factory = client_factory

    def generate(self, prompt: str, *, settings: Settings, schema: dict | None = None) -> Generation:
        client = self._client_factory(settings=settings)
        self._check_model(client, schema)
        if schema is None:
            return client.generate(prompt)
        return client.generate(prompt, schema=schema)

    def cache_model_revision(self, settings: Settings, schema: dict | None) -> str:
        return self._check_model(self._client_factory(settings=settings), schema).digest

    @staticmethod
    def _check_model(client: OllamaClient, schema: dict | None) -> ModelManifest:
        manifest = client.check_model()
        if schema is not None and "response_schema" not in manifest.capabilities:
            raise UnsupportedRuntimeCapabilityError(f"Model {manifest.alias} does not support response_schema.")
        return manifest

    def stream(
        self, prompt: str, *, settings: Settings, schema: dict | None = None,
    ) -> Generator[str | Generation, None, None]:
        client = self._client_factory(settings=settings)
        manifest = self._check_model(client, schema)
        if "stream" not in manifest.capabilities:
            raise UnsupportedRuntimeCapabilityError(f"Model {manifest.alias} does not support stream.")
        return client.stream(prompt) if schema is None else client.stream(prompt, schema=schema)


class OllamaEmbeddingClient:
    """Embed a batch on the local Ollama server with the approved embedding tag."""

    def __init__(self, *, timeout: int = 120) -> None:
        if type(timeout) is not int or not 1 <= timeout <= 300:
            raise ValueError("Invalid timeout")
        self.timeout = timeout

    def embed(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        if isinstance(texts, str):
            raise ValueError("Embedding input must be a sequence of nonempty texts.")
        inputs = list(texts)
        if not inputs or any(not isinstance(text, str) or not text.strip() for text in inputs):
            raise ValueError("Embedding input must be a sequence of nonempty texts.")

        revision = self._model_revision()
        data = _request_json(
            "POST", "/api/embed", {"model": EMBEDDING_MODEL, "input": inputs, "truncate": False},
            timeout=self.timeout, model=EMBEDDING_MODEL,
        )
        vectors = data.get("embeddings")
        if (
            data.get("model") != EMBEDDING_MODEL
            or not isinstance(vectors, list)
            or len(vectors) != len(inputs)
            or any(not isinstance(vector, list) for vector in vectors)
        ):
            raise InvalidInferenceResponseError("Ollama returned an invalid embedding batch.")
        try:
            embeddings = tuple(Embedding(EMBEDDING_MODEL, revision, tuple(vector)) for vector in vectors)
        except ValueError as error:
            raise InvalidInferenceResponseError("Ollama returned an invalid embedding vector.") from error
        if len({embedding.dimensions for embedding in embeddings}) != 1:
            raise InvalidInferenceResponseError("Ollama returned inconsistent embedding dimensions.")
        if self._model_revision() != revision:
            raise InvalidInferenceResponseError("The Ollama embedding model revision changed during the batch.")
        return embeddings

    def _model_revision(self) -> str:
        data = _request_json("GET", "/api/tags", timeout=self.timeout, model=EMBEDDING_MODEL)
        models = data.get("models")
        if not isinstance(models, list):
            raise InvalidInferenceResponseError("Ollama returned an invalid model list.")
        matches = [
            entry for entry in models
            if isinstance(entry, dict) and entry.get("name", entry.get("model")) == EMBEDDING_MODEL
        ]
        if not matches:
            raise ModelUnavailableError(f"Run `ollama pull {EMBEDDING_MODEL}` to install the local embedding model.")
        digest = matches[0].get("digest")
        if len(matches) != 1 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise InvalidInferenceResponseError("Ollama returned an invalid embedding model digest.")
        return digest


class AsyncOllamaClient:
    def __init__(
        self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.settings = settings
        self.transport = transport

    async def generate(self, prompt: str) -> Generation:
        payload = _chat_payload(self.settings, prompt, stream=False)
        path = "/api/chat"
        start = time.perf_counter()
        try:
            async with (
                httpx.AsyncClient(
                    base_url=OLLAMA_ENDPOINT,
                    timeout=self.settings.timeout,
                    trust_env=False,
                    transport=self.transport,
                ) as client,
                asyncio.timeout(self.settings.timeout),
            ):
                response = await client.post(path, json=payload)
        except (TimeoutError, httpx.TimeoutException) as error:
            raise InferenceTimeoutError(
                f"Ollama timed out (async request limit {self.settings.timeout}s). "
                "Check server load or adjust FORGEMESH_TIMEOUT."
            ) from error
        except (httpx.ProtocolError, httpx.DecodingError) as error:
            raise InvalidInferenceResponseError("Ollama returned an invalid HTTP response.") from error
        except httpx.RequestError as error:
            raise InferenceConnectionError(
                f"Could not communicate with Ollama at {OLLAMA_HOST}:{OLLAMA_PORT}. "
                "Check that the local server is running."
            ) from error

        elapsed = time.perf_counter() - start
        _check_status(response.status_code, path, self.settings.model)
        data = _decode_response(response.content)
        return _generation_result(data, _message_content(data), elapsed)


if __name__ == "__main__":
    client = OllamaClient()

    result = client.generate(
        "Explain dependency injection in Python "
        "in exactly two sentences. No code examples."
    )

    print(
        json.dumps(
            result.json_payload(),
            indent=2,
            ensure_ascii=False,
        )
    )

    if not result.complete:
        raise SystemExit(1)
