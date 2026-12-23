import unittest
from dataclasses import replace
from unittest.mock import patch

from examples.day042_rate_limiting import Clock
from examples.day045_response_caching import CacheFixture
from forgemesh.application.gateway import Gateway, GenerationRequest
from forgemesh.application.rate_limit import TokenBucket
from forgemesh.application.response_cache import CacheScope, ResponseCache
from forgemesh.config import Settings
from forgemesh.inference.contracts import Generation
from forgemesh.inference.runtime import RuntimeMetadata


class SchemaRuntime(CacheFixture):
    metadata = RuntimeMetadata("schema-fixture", frozenset({"buffered", "response_schema"}))

    def generate(self, prompt, *, settings, schema=None):
        return super().generate(prompt, settings=settings)


class TestResponseCache(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.cache = ResponseCache(ttl_seconds=5, max_entries=3, clock=self.clock)
        self.runtime = CacheFixture()
        self.settings = Settings()
        self.gateway = Gateway(self.settings, runtime=self.runtime, response_cache=self.cache)
        self.scope = CacheScope("owner", "repo", "a" * 40)
        self.request = GenerationRequest("Hello", cache_scope=self.scope, cache_policy="read_only")

    def test_hit_has_no_new_usage_and_bypasses_token_reservation(self):
        bucket = TokenBucket(293, 0, clock=self.clock)
        gateway = Gateway(self.settings, runtime=self.runtime, response_cache=self.cache, token_bucket=bucket)
        first = gateway.generate(self.request)
        self.assertFalse(first.cache_hit)
        self.assertEqual(bucket.available_tokens, 0)
        second = gateway.generate(self.request)
        self.assertTrue(second.cache_hit)
        self.assertEqual(second.content, first.content)
        self.assertEqual((second.input_tokens, second.output_tokens), (None, None))
        self.assertEqual(self.runtime.dispatches, 1)

    def test_owner_repo_commit_and_revision_isolation(self):
        self.gateway.generate(self.request)
        for scope in (replace(self.scope, owner_id="other"), replace(self.scope, repo_id="other"),
                      replace(self.scope, commit="b" * 40)):
            with self.subTest(scope=scope):
                self.assertFalse(self.gateway.generate(replace(self.request, cache_scope=scope)).cache_hit)
        self.runtime.revision = "fixture-v2"
        self.assertFalse(self.gateway.generate(self.request).cache_hit)

    def test_schema_alias_and_generation_settings_change_the_key(self):
        runtime = SchemaRuntime()
        gateway = Gateway(self.settings, runtime=runtime, response_cache=self.cache)
        with_schema = replace(self.request, response_schema={"type": "object", "additionalProperties": False})
        self.assertFalse(gateway.generate(with_schema).cache_hit)
        equivalent = replace(with_schema, response_schema={"additionalProperties": False, "type": "object"})
        self.assertTrue(gateway.generate(equivalent).cache_hit)
        self.assertFalse(gateway.generate(replace(with_schema, response_schema={"type": "array"})).cache_hit)
        self.assertFalse(gateway.generate(replace(with_schema, model_alias="qwen3:4b")).cache_hit)
        other_settings = replace(self.settings, max_output_tokens=128)
        self.assertFalse(Gateway(other_settings, runtime=runtime, response_cache=self.cache).generate(with_schema).cache_hit)

    def test_mutation_tool_and_unscoped_requests_bypass_lookup_and_storage(self):
        self.gateway.generate(self.request)
        for request in (replace(self.request, cache_policy="mutation"), replace(self.request, cache_policy="tool"),
                        replace(self.request, cache_scope=None), replace(self.request, cache_policy=None)):
            with self.subTest(request=request), patch.object(self.cache, "get", wraps=self.cache.get) as lookup:
                self.assertFalse(self.gateway.generate(request).cache_hit)
                lookup.assert_not_called()
        self.assertTrue(self.gateway.generate(self.request).cache_hit)
        self.assertEqual(self.runtime.dispatches, 5)

    def test_expiry_boundary_and_capacity(self):
        self.gateway.generate(self.request)
        self.clock.now = 4
        self.assertTrue(self.gateway.generate(self.request).cache_hit)
        self.clock.now = 5
        self.assertFalse(self.gateway.generate(self.request).cache_hit)
        for name in ("second", "third", "fourth"):
            self.gateway.generate(replace(self.request, prompt=name))
        self.assertFalse(self.gateway.generate(self.request).cache_hit)

    def test_revision_change_during_generation_skips_the_cache_write(self):
        original_generate = self.runtime.generate

        def change_revision(*args, **kwargs):
            self.runtime.revision = "fixture-v2"
            return original_generate(*args, **kwargs)

        with patch.object(self.runtime, "generate", side_effect=change_revision):
            self.gateway.generate(self.request)
        self.runtime.revision = "fixture-v1"
        self.assertFalse(self.gateway.generate(self.request).cache_hit)

    def test_incomplete_generation_is_never_replayed(self):
        partial = Generation(self.settings.model, "Partial", 2, 1, 0.1, "length")
        with patch.object(self.runtime, "generate", return_value=partial) as generate:
            for _ in range(2):
                self.assertEqual(self.gateway.generate(self.request), partial)
        self.assertEqual(generate.call_count, 2)
