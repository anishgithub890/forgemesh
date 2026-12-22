"""Conservative UTF-8 token estimates for ForgeMesh's chat prompts."""

CHAT_TEMPLATE_TOKEN_ALLOWANCE = 32


def estimate_text_tokens(text: str) -> int:
    return len(text.encode("utf-8"))


def estimate_prompt_tokens(prompt: str) -> int:
    return estimate_text_tokens(prompt) + CHAT_TEMPLATE_TOKEN_ALLOWANCE


def validate_prompt_budget(prompt: str, *, context_size: int, max_output_tokens: int) -> None:
    input_budget = context_size - max_output_tokens
    estimated_tokens = estimate_prompt_tokens(prompt)
    if estimated_tokens > input_budget:
        raise ValueError(
            f"Prompt exceeds the input budget: estimated {estimated_tokens} tokens "
            f"including chat formatting, with {input_budget} available. "
            "Shorten the prompt, increase FORGEMESH_CONTEXT_SIZE, "
            "or reduce FORGEMESH_MAX_OUTPUT_TOKENS."
        )
