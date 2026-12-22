import unittest
from unittest.mock import Mock

from examples.day037_runtime_adapters import FixtureRuntime
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.routing import RuleBasedRouter, TaskKind
from forgemesh.config import Settings
from forgemesh.inference.errors import InvalidInferenceResponseError, NoRouteError
from forgemesh.inference.model_registry import load_model_registry


class TestRuleBasedRouting(unittest.TestCase):
    def setUp(self):
        self.registry = load_model_registry()
        self.items = {
            model.alias: {"name": model.alias, "digest": model.digest,
                          "details": {"quantization_level": model.quantization}}
            for model in self.registry.models
        }
        self.inventory = Mock(return_value={"models": list(reversed(self.items.values()))})
        self.router = RuleBasedRouter(self.registry, self.inventory)

    def test_task_priority_is_independent_of_inventory_order(self):
        for task, expected in ((TaskKind.CHAT, "qwen3:4b-instruct"), (TaskKind.CODE, "qwen3:4b"),
                               (TaskKind.REASONING, "qwen3:4b-thinking")):
            with self.subTest(task=task):
                self.inventory.reset_mock()
                self.assertEqual(self.router.select(task).alias, expected)
                self.inventory.assert_called_once_with()

    def test_skips_missing_or_unpinned_candidates(self):
        bad = dict(self.items["qwen3:4b-thinking"], digest="0" * 64)
        self.inventory.return_value = {"models": [bad, self.items["qwen3:4b"]]}
        self.assertEqual(self.router.select(TaskKind.REASONING).alias, "qwen3:4b")
        self.assertEqual(self.router.select(TaskKind.CHAT).alias, "qwen3:4b")

    def test_no_route_never_dispatches_or_uses_a_different_task_policy(self):
        self.inventory.return_value = {"models": [self.items["qwen3:4b-instruct"]]}
        runtime = FixtureRuntime()
        gateway = Gateway(Settings(), runtime=runtime, router=self.router)
        with self.assertRaisesRegex(NoRouteError, "reasoning"):
            gateway.generate(GenerationRequest("Hello", task_kind=TaskKind.REASONING))
        self.assertEqual(runtime.dispatches, 0)

    def test_gateway_routes_classified_requests_and_preserves_explicit_alias(self):
        runtime = FixtureRuntime()
        gateway = Gateway(Settings(), runtime=runtime, router=self.router)
        self.assertEqual(gateway.generate(GenerationRequest("Hello", task_kind=TaskKind.CODE)).model, "qwen3:4b")
        self.inventory.reset_mock()
        explicit = GenerationRequest("Hello", model_alias="qwen3:4b-instruct", task_kind=TaskKind.CODE)
        self.assertEqual(gateway.generate(explicit).model, "qwen3:4b-instruct")
        self.assertEqual(gateway.generate(GenerationRequest("Hello")).model, "qwen3:4b-instruct")
        self.inventory.assert_not_called()

    def test_invalid_task_or_inventory_is_not_silently_treated_as_no_route(self):
        with self.assertRaisesRegex(ValueError, "Unknown routing task"):
            self.router.select("unknown")
        self.inventory.assert_not_called()
        self.inventory.return_value = {"models": None}
        with self.assertRaises(InvalidInferenceResponseError):
            self.router.select(TaskKind.CHAT)
