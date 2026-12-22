import json
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from forgemesh.config import APPROVED_MODELS, Settings
from forgemesh.inference.errors import ModelRevisionError, ModelUnavailableError
from forgemesh.inference.model_registry import ModelRegistry, load_model_registry, verify_installed_model
from forgemesh.inference.ollama import OllamaRuntimeAdapter


class TestModelRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = load_model_registry()
        self.settings = Settings()
        self.manifest = self.registry.require(self.settings.model)

    def inventory(self, *, digest=None, quantization=None):
        return {"models": [{
            "name": self.manifest.alias,
            "digest": self.manifest.digest if digest is None else digest,
            "details": {"quantization_level": self.manifest.quantization if quantization is None else quantization},
        }]}

    def test_bundled_manifests_cover_approved_aliases_and_match_installed_inventory(self):
        self.assertEqual({entry.alias for entry in self.registry.models}, APPROVED_MODELS)
        self.assertEqual(self.manifest.license, "Apache-2.0")
        self.assertIn("response_schema", self.manifest.capabilities)
        verify_installed_model(self.manifest, self.inventory())
        with self.assertRaises(ModelUnavailableError):
            self.registry.require("qwen3:cloud")

    def test_rejects_bad_digest_unreviewed_license_and_unapproved_alias(self):
        for field, value in (("digest", "unknown"), ("license", "unknown"), ("alias", "qwen3:cloud")):
            with self.subTest(field=field):
                document = self.registry.model_dump(mode="json")
                document["models"][0][field] = value
                with self.assertRaises(ValidationError):
                    ModelRegistry.model_validate_json(json.dumps(document))

    def test_rejects_duplicate_alias_and_unexpected_manifest_fields(self):
        for mutate in (lambda rows: rows.append(rows[0]), lambda rows: rows[0].update(endpoint="https://example.invalid")):
            document = self.registry.model_dump(mode="json")
            mutate(document["models"])
            with self.assertRaises(ValidationError):
                ModelRegistry.model_validate_json(json.dumps(document))

    def test_installed_revision_and_quantization_must_match(self):
        for inventory in (self.inventory(digest="0" * 64), self.inventory(quantization="Q8_0")):
            with self.subTest(inventory=inventory), self.assertRaises(ModelRevisionError):
                verify_installed_model(self.manifest, inventory)

    def test_unapproved_installed_revision_receives_no_prompt(self):
        with patch("forgemesh.inference.ollama.HTTPConnection", autospec=True) as connect:
            connection = connect.return_value
            response = connection.getresponse.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = json.dumps(self.inventory(digest="0" * 64)).encode()
            with self.assertRaises(ModelRevisionError):
                OllamaRuntimeAdapter().generate("Do not send this prompt.", settings=self.settings)
            connection.request.assert_called_once_with("GET", "/api/tags", body=None, headers={})
