"""Conservative UTF-8 token estimates for ForgeMesh's chat prompts."""

CHAT_TEMPLATE_TOKEN_ALLOWANCE = 32


def estimate_text_tokens(text: str) -> int:
    return len(text.encode("utf-8"))


def estimate_prompt_tokens(prompt: str) -> int:
    return estimate_text_tokens(prompt) + CHAT_TEMPLATE_TOKEN_ALLOWANCE
