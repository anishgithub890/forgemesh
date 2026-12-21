import json
import time
from dataclasses import asdict
from http.client import HTTPConnection

from forgemesh.inference.contracts import Generation


class OllamaClient:

    def __init__(
        self,
        model: str = "qwen3:4b-instruct",
        timeout: int = 120,
        context_size: int = 4096,
        max_output_tokens: int = 256,
    ):
        self.model = model
        self.timeout = timeout
        self.context_size = context_size
        self.max_output_tokens = max_output_tokens

    def generate(self, prompt: str) -> Generation:

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "stream": False,
            "think": False,
            "options": {
                "num_ctx": self.context_size,
                "num_predict": self.max_output_tokens,
            },
        }

        connection = HTTPConnection(
            "127.0.0.1",
            11434,
            timeout=self.timeout,
        )

        start = time.perf_counter()

        try:
            connection.request(
                "POST",
                "/api/chat",
                body=json.dumps(payload),
                headers={
                    "Content-Type": "application/json"
                },
            )

            with connection.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(
                        f"Ollama returned HTTP {response.status}"
                    )

                data = json.loads(response.read())

        finally:
            connection.close()

        elapsed = time.perf_counter() - start

        return Generation(
            model=data["model"],
            content=data["message"]["content"],
            input_tokens=data.get("prompt_eval_count"),
            output_tokens=data.get("eval_count"),
            duration_seconds=round(elapsed, 3),
            finish_reason=data.get("done_reason"),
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