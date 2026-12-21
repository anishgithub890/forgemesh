import json
import unittest
from unittest.mock import Mock

from pydantic import BaseModel, ValidationError

from examples.day007_tool_calling import MultiplyArgs, ScriptedModel
from forgemesh.application.tools import ToolRegistry
from forgemesh.inference.contracts import ToolCall


class TestToolRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = ToolRegistry()
        self.handler = Mock(return_value=126)
        self.registry.register("multiply", MultiplyArgs, self.handler)
        self.call = ToolCall(
            type="tool_call", call_id="sample-1", tool="multiply", args={"left": 18, "right": 7}
        )

    def test_round_trip_validates_and_correlates_observation(self):
        model = ScriptedModel(self.call)
        definitions = self.registry.definitions()

        observation = self.registry.dispatch(model.propose(definitions))

        self.assertFalse(definitions["multiply"]["additionalProperties"])
        self.handler.assert_called_once_with(MultiplyArgs(left=18, right=7))
        self.assertEqual(observation.call_id, self.call.call_id)
        self.assertEqual(model.respond(observation), "multiply returned 126")

    def test_rejects_invalid_calls_before_handler_execution(self):
        base = self.call.model_dump()
        for payload in (
            {**base, "tool": "unknown"},
            {**base, "call_id": "invalid id"},
            {**base, "extra": True},
            {**base, "args": {"left": 18, "right": 7, "extra": True}},
            {**base, "args": {"left": "18", "right": 7}},
            {**base, "args": {"left": 1_000_001, "right": 7}},
            {**base, "args": {"left": 18}},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    self.registry.dispatch(json.dumps(payload))
                self.handler.assert_not_called()

        with self.assertRaises(ValidationError):
            self.registry.dispatch('{"type":"tool_call",')
        self.handler.assert_not_called()

    def test_registry_rejects_argument_schema_that_ignores_extra_fields(self):
        class LooseArgs(BaseModel):
            value: int

        with self.assertRaisesRegex(ValueError, "forbid extra fields"):
            self.registry.register("loose", LooseArgs, self.handler)

        self.handler.assert_not_called()
