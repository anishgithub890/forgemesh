from forgemesh.inference.contracts import (
    Generation,
    ModelClient,
)


class AskService:

    def __init__(self, client: ModelClient):
        self.client = client

    def ask(self, prompt: str) -> Generation:
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        return self.client.generate(prompt)