import asyncio
import json
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException, HTTPResponse, RemoteDisconnected

import httpx

from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation
from forgemesh.inference.errors import (
    InferenceConnectionError,
    InferenceServerError,
    InferenceTimeoutError,
    InvalidInferenceResponseError,
    ModelUnavailableError,
)


OLLAMA_HOST = "127.0.0.1"
OLLAMA_PORT = 11434
CHAT_TEMPLATE_TOKEN_ALLOWANCE = 32


def _estimate_prompt_tokens(prompt: str) -> int:
    """Estimate a conservative budget for a single Qwen chat message."""
    return len(prompt.encode("utf-8")) + CHAT_TEMPLATE_TOKEN_ALLOWANCE


def _chat_payload(
    settings: Settings, prompt: str, *, stream: bool, schema: dict | None = None
) -> dict:
    input_budget = settings.context_size - settings.max_output_tokens
    estimated_tokens = _estimate_prompt_tokens(prompt)
    if estimated_tokens > input_budget:
        raise ValueError(
            f"Prompt exceeds the input budget: estimated {estimated_tokens} tokens "
            f"including chat formatting, with {input_budget} available. "
            "Shorten the prompt, increase FORGEMESH_CONTEXT_SIZE, "
            "or reduce FORGEMESH_MAX_OUTPUT_TOKENS."
        )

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
    if path == "/api/chat" and status == 404:
        raise _model_unavailable(model)
    if status != 200:
        raise InferenceServerError(f"Ollama returned HTTP {status}.")


class OllamaClient:

    def __init__(self, settings: Settings | None = None):
        self.settings = (
            settings
            if settings is not None
            else Settings.from_env()
        )

    def check_model(self) -> None:
        data = self._request_json("GET", "/api/tags")
        models = data.get("models")
        if not isinstance(models, list):
            raise InvalidInferenceResponseError("Ollama returned an invalid model list.")

        names = set()
        for model in models:
            name = model.get("name", model.get("model")) if isinstance(model, dict) else None
            if not isinstance(name, str) or not name.strip():
                raise InvalidInferenceResponseError("Ollama returned an invalid model entry.")
            names.add(name)

        if self.settings.model not in names:
            raise _model_unavailable(self.settings.model)

    def generate(self, prompt: str, *, schema: dict | None = None) -> Generation:
        payload = _chat_payload(self.settings, prompt, stream=False, schema=schema)
        start = time.perf_counter()
        data = self._request_json("POST", "/api/chat", payload)
        elapsed = time.perf_counter() - start
        return _generation_result(data, _message_content(data), elapsed)

    def stream(self, prompt: str, *, schema: dict | None = None) -> Generator[str | Generation, None, None]:
        payload = _chat_payload(self.settings, prompt, stream=True, schema=schema)
        fragments: list[str] = []
        start = time.perf_counter()

        with self._open_response("POST", "/api/chat", payload) as response:
            for line in response:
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
            else:
                raise InvalidInferenceResponseError("Ollama stream ended before its final event.")

        yield result

    def _request_json(
        self, method: str, path: str, payload: dict | None = None
    ) -> dict:
        with self._open_response(method, path, payload) as response:
            return _decode_response(response.read())

    @contextmanager
    def _open_response(
        self, method: str, path: str, payload: dict | None
    ) -> Iterator[HTTPResponse]:
        connection = HTTPConnection(
            OLLAMA_HOST, OLLAMA_PORT, timeout=self.settings.timeout
        )
        body = None if payload is None else json.dumps(payload)
        headers = {} if payload is None else {"Content-Type": "application/json"}
        try:
            connection.request(method, path, body=body, headers=headers)
            with connection.getresponse() as response:
                _check_status(response.status, path, self.settings.model)
                yield response
        except TimeoutError as error:
            raise InferenceTimeoutError(
                f"Ollama timed out (socket timeout {self.settings.timeout}s). "
                "Check server load or adjust FORGEMESH_TIMEOUT."
            ) from error
        except (RemoteDisconnected, OSError) as error:
            raise InferenceConnectionError(
                f"Could not communicate with Ollama at {OLLAMA_HOST}:{OLLAMA_PORT}. "
                "Check that the local server is running."
            ) from error
        except (HTTPException, ValueError, RecursionError) as error:
            raise InvalidInferenceResponseError(
                "Ollama returned an invalid HTTP or JSON response."
            ) from error
        finally:
            connection.close()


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
                    base_url=f"http://{OLLAMA_HOST}:{OLLAMA_PORT}",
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
