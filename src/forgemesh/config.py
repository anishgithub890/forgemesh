import os
from dataclasses import dataclass


OLLAMA_HOST = "127.0.0.1"
OLLAMA_PORT = 11434
OLLAMA_ENDPOINT = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"


APPROVED_MODELS = frozenset({
    "qwen3:4b-instruct",
    "qwen3:4b",
    "qwen3:4b-thinking",
})


@dataclass(frozen=True)
class Settings:
    model: str = "qwen3:4b-instruct"
    timeout: int = 120
    context_size: int = 4096
    max_output_tokens: int = 256

    def __post_init__(self):
        if self.model not in APPROVED_MODELS:
            raise ValueError("Unapproved model")

        if not 1 <= self.timeout <= 300:
            raise ValueError("Invalid timeout")

        if not 1024 <= self.context_size <= 8192:
            raise ValueError("Invalid context size")

        if not 1 <= self.max_output_tokens <= 2048:
            raise ValueError("Invalid output token limit")

        if self.max_output_tokens >= self.context_size:
            raise ValueError(
                "Output limit must be smaller than context size"
            )

    @classmethod
    def from_env(
        cls,
        model_override: str | None = None,
    ) -> "Settings":
        return cls(
            model=(
                model_override
                if model_override is not None
                else os.getenv(
                    "FORGEMESH_MODEL",
                    "qwen3:4b-instruct",
                )
            ),
            timeout=int(os.getenv("FORGEMESH_TIMEOUT", "120")),
            context_size=int(
                os.getenv("FORGEMESH_CONTEXT_SIZE", "4096")
            ),
            max_output_tokens=int(
                os.getenv("FORGEMESH_MAX_OUTPUT_TOKENS", "256")
            ),
        )
