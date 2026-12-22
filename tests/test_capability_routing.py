import unittest
from unittest.mock import Mock

from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.routing import RuleBasedRouter, TaskKind
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation, StructuredMessage
from forgemesh.inference.errors import NoRouteError
from forgemesh.inference.model_registry import load_model_registry
from forgemesh.inference.runtime import RuntimeMetadata
from forgemesh.inference.token_budget import estimate_schema_tokens


class TestCapabilityRouting(unittest.TestCase):
    def setUp(self):
        self.registry = load_model_registry()
        self.preferred = self.registry.require("qwen3:4b-instruct")
        self.fallback = self.registry.require("qwen3:4b")
        self.runtime = Mock(metadata=RuntimeMetadata("fixture", frozenset({"buffered", "response_schema"})))
        self.runtime.generate.side_effect = lambda prompt, *, settings, schema: Generation(
            settings.model, "Hello", None, None, 0, "stop",
        )

    def gateway(self, manifests, installed=None):
        self.inventory = Mock(return_value={"models": [
            {"name": entry.alias, "digest": entry.digest, "details": {"quantization_level": entry.quantization}}
            for entry in (manifests if installed is None else installed)
        ]})
        registry = self.registry.model_copy(update={"models": tuple(manifests)})
        return Gateway(Settings(), runtime=self.runtime, router=RuleBasedRouter(registry, self.inventory))

    def test_schema_request_skips_text_only_model_and_preserves_the_schema(self):
        text_only = self.preferred.model_copy(update={"capabilities": frozenset({"buffered"})})
        gateway = self.gateway((text_only, self.fallback))
        schema = StructuredMessage.model_json_schema()
        request = GenerationRequest("Say hello.", task_kind=TaskKind.CHAT, response_schema=schema)
        self.assertEqual(gateway.generate(request).model, self.fallback.alias)
        self.assertIs(self.runtime.generate.call_args.kwargs["schema"], schema)
        self.inventory.assert_called_once_with()

    def test_exact_boundary_and_dispatched_context_match_the_selected_model(self):
        small = self.preferred.model_copy(update={"context_limit": 1024})
        gateway = self.gateway((small, self.fallback))
        request = GenerationRequest("é" * 368, task_kind=TaskKind.CHAT)
        self.assertEqual(gateway.generate(request).model, small.alias)
        chosen = self.runtime.generate.call_args.kwargs["settings"]
        self.assertEqual((chosen.context_size, chosen.max_output_tokens), (1024, 256))
        self.assertEqual(gateway.generate(GenerationRequest(request.prompt + "x", task_kind=TaskKind.CHAT)).model,
                         self.fallback.alias)

    def test_output_and_schema_reservations_can_make_the_fallback_ineligible(self):
        small = self.fallback.model_copy(update={"context_limit": 1024})
        gateway = self.gateway((self.preferred, small), installed=(small,))
        schema = {"type": "object"}
        payload_length = 1024 - 32 - 256 - estimate_schema_tokens(schema)
        gateway.generate(GenerationRequest("x" * payload_length, task_kind=TaskKind.CHAT, response_schema=schema))
        self.runtime.generate.reset_mock()
        with self.assertRaisesRegex(NoRouteError, "allows 1024 context tokens, needs 1025"):
            gateway.generate(GenerationRequest("x" * (payload_length + 1), task_kind=TaskKind.CHAT,
                                               response_schema=schema))
        self.runtime.generate.assert_not_called()

    def test_schema_budget_above_configured_context_is_rejected_before_inventory(self):
        gateway = self.gateway((self.preferred, self.fallback))
        schema = {"description": "x" * 4096}
        with self.assertRaisesRegex(NoRouteError, "Configured context"):
            gateway.generate(GenerationRequest("Hello", task_kind=TaskKind.CHAT, response_schema=schema))
        self.inventory.assert_not_called()
        self.runtime.generate.assert_not_called()
