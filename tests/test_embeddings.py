import json
import unittest
from unittest.mock import patch

from forgemesh.inference.embeddings import Embedding, cosine_similarity
from forgemesh.inference.errors import InvalidInferenceResponseError, ModelUnavailableError
from forgemesh.inference.ollama import EMBEDDING_MODEL, OllamaEmbeddingClient


class TestCosineSimilarity(unittest.TestCase):
    def test_known_vectors_and_large_finite_values(self):
        left = Embedding("fixture", "r1", (1e308, 0.0))
        for values, expected in (((3, 4), 0.6), ((0, 1), 0), ((-1e-308, 0), -1), ((1, 0), 1)):
            with self.subTest(values=values):
                self.assertAlmostEqual(cosine_similarity(left, Embedding("fixture", "r1", values)), expected)

    def test_invalid_vectors_and_incompatible_dimensions_or_revisions(self):
        for values in ((), (0, 0), (float("nan"), 1), (float("inf"), 1), (True, 0)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Embedding("fixture", "r1", values)
        left = Embedding("fixture", "r1", (1, 0))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            cosine_similarity(left, Embedding("fixture", "r1", (1,)))
        for model, revision in (("fixture", "r2"), ("other", "r1")):
            with self.subTest(model=model, revision=revision), self.assertRaisesRegex(ValueError, "revisions"):
                cosine_similarity(left, Embedding(model, revision, left.values))


class TestOllamaEmbeddingClient(unittest.TestCase):
    def setUp(self):
        self.connect = self.enterContext(patch("forgemesh.inference.ollama.HTTPConnection", autospec=True))
        self.connection = self.connect.return_value
        self.response = self.connection.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.client = OllamaEmbeddingClient(timeout=3)
        self.revision = "a" * 64

    def inventory(self, digest):
        return {"models": [{"name": EMBEDDING_MODEL, "digest": digest}]}

    def respond(self, *objects):
        self.response.read.side_effect = [json.dumps(obj).encode() for obj in objects]

    def test_sends_ordered_batch_to_loopback_and_records_revision(self):
        before = self.inventory(self.revision)
        self.respond(before, {"model": EMBEDDING_MODEL, "embeddings": [[1, 0], [0, 1]]}, before)
        result = self.client.embed(["query", "café"])
        self.assertEqual(result, (
            Embedding(EMBEDDING_MODEL, self.revision, (1, 0)),
            Embedding(EMBEDDING_MODEL, self.revision, (0, 1)),
        ))
        self.assertEqual(result[0].dimensions, 2)
        calls = self.connection.request.call_args_list
        self.assertEqual([call.args for call in calls], [
            ("GET", "/api/tags"), ("POST", "/api/embed"), ("GET", "/api/tags"),
        ])
        self.assertEqual(json.loads(calls[1].kwargs["body"]), {
            "model": EMBEDDING_MODEL, "input": ["query", "café"], "truncate": False,
        })
        self.assertEqual(self.connect.call_count, 3)
        self.assertTrue(all(call.args == ("127.0.0.1", 11434) and call.kwargs == {"timeout": 3}
                            for call in self.connect.call_args_list))
        self.assertEqual(self.connection.close.call_count, 3)

    def test_rejects_a_tag_change_during_embedding(self):
        self.respond(
            self.inventory(self.revision), {"model": EMBEDDING_MODEL, "embeddings": [[1, 0]]},
            self.inventory("b" * 64),
        )
        with self.assertRaisesRegex(InvalidInferenceResponseError, "revision changed"):
            self.client.embed(["query"])

    def test_rejects_bad_response_batches(self):
        for model, vectors in (
            ("different", [[1], [1]]),
            (EMBEDDING_MODEL, [[1]]),
            (EMBEDDING_MODEL, [[1], [0]]),
            (EMBEDDING_MODEL, [[1], [1, 0]]),
            (EMBEDDING_MODEL, [[1], ["1"]]),
        ):
            with self.subTest(model=model, vectors=vectors):
                self.respond(self.inventory(self.revision), {"model": model, "embeddings": vectors})
                with self.assertRaises(InvalidInferenceResponseError):
                    self.client.embed(["query", "source"])

    def test_rejects_missing_model_and_bad_digest_before_sending_text(self):
        self.respond({"models": [{"name": "qwen3:4b", "digest": self.revision}]})
        with self.assertRaisesRegex(ModelUnavailableError, "ollama pull"):
            self.client.embed(["source"])
        self.respond(self.inventory("invalid"))
        with self.assertRaisesRegex(InvalidInferenceResponseError, "digest"):
            self.client.embed(["source"])
        self.assertTrue(all(call.args == ("GET", "/api/tags") for call in self.connection.request.call_args_list))

    def test_rejects_empty_input_before_connecting(self):
        for texts in ("plain string", [], ["  "], [True]):
            with self.subTest(texts=texts), self.assertRaisesRegex(ValueError, "nonempty texts"):
                self.client.embed(texts)
        self.connect.assert_not_called()
