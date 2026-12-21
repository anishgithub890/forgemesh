import json
import time
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from http.client import HTTPConnection, HTTPException, HTTPResponse, RemoteDisconnected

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
            raise self._model_unavailable()

    def generate(self, prompt: str, *, schema: dict | None = None) -> Generation:
        payload = self._chat_payload(prompt, stream=False)
        if schema is not None:
            payload["format"] = schema
            payload["options"]["temperature"] = 0
        start = time.perf_counter()
        data = self._request_json("POST", "/api/chat", payload)
        elapsed = time.perf_counter() - start
        return self._generation_result(data, self._message_content(data), elapsed)

    def stream(self, prompt: str) -> Generator[str | Generation, None, None]:
        payload = self._chat_payload(prompt, stream=True)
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

                text = self._message_content(data)
                if text:
                    fragments.append(text)
                    yield text
                if data["done"]:
                    elapsed = time.perf_counter() - start
                    result = self._generation_result(data, "".join(fragments), elapsed)
                    break
            else:
                raise InvalidInferenceResponseError("Ollama stream ended before its final event.")

        yield result

    def _chat_payload(self, prompt: str, *, stream: bool) -> dict:
        input_budget = self.settings.context_size - self.settings.max_output_tokens
        estimated_tokens = _estimate_prompt_tokens(prompt)
        if estimated_tokens > input_budget:
            raise ValueError(
                f"Prompt exceeds the input budget: estimated {estimated_tokens} tokens "
                f"including chat formatting, with {input_budget} available. "
                "Shorten the prompt, increase FORGEMESH_CONTEXT_SIZE, "
                "or reduce FORGEMESH_MAX_OUTPUT_TOKENS."
            )

        return {
            "model": self.settings.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "stream": stream,
            "think": False,
            "options": {
                "num_ctx": self.settings.context_size,
                "num_predict": self.settings.max_output_tokens,
            },
        }

    @staticmethod
    def _message_content(data: dict) -> str:
        message = data.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise InvalidInferenceResponseError("Ollama returned an invalid chat response.")
        return content

    @staticmethod
    def _generation_result(data: dict, content: str, elapsed: float) -> Generation:
        model = data.get("model")
        finish_reason = data.get("done_reason")
        input_tokens = data.get("prompt_eval_count")
        output_tokens = data.get("eval_count")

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
        )

    def _request_json(
        self, method: str, path: str, payload: dict | None = None
    ) -> dict:
        with self._open_response(method, path, payload) as response:
            data = json.loads(response.read())
        if not isinstance(data, dict) or "error" in data:
            raise InvalidInferenceResponseError("Ollama returned an invalid response object.")
        return data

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
                if path == "/api/chat" and response.status == 404:
                    raise self._model_unavailable()
                if response.status != 200:
                    raise InferenceServerError(f"Ollama returned HTTP {response.status}.")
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

    def _model_unavailable(self) -> ModelUnavailableError:
        return ModelUnavailableError(
            f"Model {self.settings.model} is unavailable in local Ollama. "
            f"Run `ollama pull {self.settings.model}` or use --model with an installed approved tag."
        )


if __name__ == "__main__":
    client = OllamaClient()

    result = client.generate(
        "Explain dependency injection in Python "
        "in exactly two sentences. No code examples."
    )

    output = {
        **asdict(result),
        "complete": result.complete,
    }

    print(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        )
    )

    if not result.complete:
        raise SystemExit(1)
