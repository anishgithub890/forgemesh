import unittest

from forgemesh.application.ask import AskService
from forgemesh.inference.contracts import Generation


class FakeModelClient:

    def generate(self, prompt: str) -> Generation:
        return Generation(
            model="fake-model",
            content=f"Received: {prompt}",
            input_tokens=2,
            output_tokens=3,
            duration_seconds=0.0,
            finish_reason="stop",
        )


class TestAskService(unittest.TestCase):

    def test_ask_returns_generation(self):
        service = AskService(FakeModelClient())

        result = service.ask("Hello")

        self.assertEqual(result.content, "Received: Hello")
        self.assertTrue(result.complete)

    def test_empty_prompt(self):
        service = AskService(FakeModelClient())

        with self.assertRaises(ValueError):
            service.ask("   ")


if __name__ == "__main__":
    unittest.main()