import json
import unittest
from unittest.mock import Mock

from pydantic import BaseModel, ValidationError

from examples.day007_tool_calling import MultiplyArgs, ScriptedModel
from forgemesh.application.fixture_tools import make_fixture_registry
from forgemesh.application.tools import ToolAuthorizationError, ToolOutputLimitError, ToolRegistry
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

    def test_duplicate_registration_cannot_replace_a_handler(self):
        replacement = Mock(return_value=0)
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.registry.register("multiply", MultiplyArgs, replacement)

        self.assertEqual(self.registry.dispatch(self.call.model_dump_json()).result, 126)
        replacement.assert_not_called()

    def test_registered_tool_can_be_denied_before_dispatch(self):
        registry = ToolRegistry(allowed_tools=set())
        registry.register("multiply", MultiplyArgs, self.handler)

        self.assertEqual(registry.describe(), {})
        with self.assertRaises(ToolAuthorizationError):
            registry.dispatch(self.call.model_dump_json())

        self.handler.assert_not_called()

    def test_result_limit_uses_utf8_bytes(self):
        registry = ToolRegistry()
        registry.register("multiply", MultiplyArgs, self.handler, max_result_bytes=5)
        self.handler.return_value = "ééa"
        self.assertEqual(registry.dispatch(self.call.model_dump_json()).result, "ééa")

        self.handler.return_value = "ééé"
        with self.assertRaisesRegex(ToolOutputLimitError, "5-byte limit"):
            registry.dispatch(self.call.model_dump_json())


class TestFixtureTools(unittest.TestCase):
    def setUp(self):
        self.registry = make_fixture_registry(
            {"contacts.py": "# contacts\nnormalize_email(value)\nnormalize_email(other)\n"},
            allowed_tools={"search_code", "read_fixture"},
        )

    def dispatch(self, tool, args):
        call = ToolCall(type="tool_call", call_id="fixture-1", tool=tool, args=args)
        return self.registry.dispatch(call.model_dump_json())

    def test_read_and_search_return_bounded_fixture_results(self):
        meta = self.registry.describe()["read_fixture"]
        self.assertIn("fixture", meta["description"])
        self.assertEqual(meta["max_result_bytes"], 4096)
        self.assertFalse(meta["parameters"]["additionalProperties"])

        read = self.dispatch("read_fixture", {"path": "contacts.py", "start_line": 2, "line_count": 1})
        search = self.dispatch("search_code", {"query": "normalize_email", "limit": 1})
        self.assertEqual(read.result, "normalize_email(value)")
        self.assertEqual(search.result, "contacts.py:2: normalize_email(value)")

    def test_read_rejects_paths_outside_fixture_and_invalid_line_counts(self):
        args = {"path": "contacts.py", "start_line": 2, "line_count": 1}
        with self.assertRaises(ToolAuthorizationError):
            self.dispatch("read_fixture", {**args, "path": "../contacts.py"})
        with self.assertRaises(ValidationError):
            self.dispatch("read_fixture", {**args, "line_count": 51})
