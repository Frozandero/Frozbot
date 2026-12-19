import asyncio
import importlib.util
import json
import os
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch


def _response(content=None, tool_calls=None, prompt_tokens=100, completion_tokens=10, cost=0.0001):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(
        model="deepseek/deepseek-v4.1-flash-1214",
        provider="ModelRun",
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cost=cost),
    )


class FakeLimitError(Exception):
    def __init__(self, status_code, body):
        super().__init__("limit")
        self.status_code = status_code
        self.body = body


@unittest.skipUnless(
    all(importlib.util.find_spec(m) is not None for m in ("PIL", "openrouter")),
    "Pillow and openrouter are required",
)
class OpenRouterRoutingTests(unittest.TestCase):
    def _provider(self, responses, env=None):
        from llm_providers.openrouter import OpenRouterProvider

        with patch.dict(os.environ, env or {}, clear=True):
            provider = OpenRouterProvider("key", text_models=["deepseek/deepseek-v4.1-flash-1214"])
        calls = []

        class FakeChat:
            async def send_async(self, **kwargs):
                calls.append(kwargs)
                item = responses.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        provider._client = SimpleNamespace(chat=FakeChat())
        return provider, calls

    def test_provider_routing_settings_build_the_provider_object(self):
        env = {
            "OPENROUTER_PROVIDER_SORT": "price",
            "OPENROUTER_PROVIDER_ALLOW_FALLBACKS": "true",
            "OPENROUTER_PROVIDER_REQUIRE_PARAMETERS": "true",
            "OPENROUTER_PROVIDER_DATA_COLLECTION": "deny",
            "OPENROUTER_PROVIDER_ZDR": "true",
            "OPENROUTER_PROVIDER_ONLY": "modelrun/fp4, dekallm",
            "OPENROUTER_PROVIDER_MAX_PRICE_PROMPT": "0.05",
            "OPENROUTER_PROVIDER_MAX_PRICE_COMPLETION": "0.3",
            "OPENROUTER_MAX_TOKENS": "800",
        }
        provider, calls = self._provider([_response("hi")], env)
        asyncio.run(provider.generate_response("q", "ctx", allow_search=False))

        self.assertEqual(
            calls[0]["provider"],
            {
                "only": ["modelrun/fp4", "dekallm"],
                "allow_fallbacks": True,
                "require_parameters": True,
                "zdr": True,
                "sort": "price",
                "data_collection": "deny",
                "max_price": {"prompt": "0.05", "completion": "0.3"},
            },
        )
        self.assertEqual(calls[0]["max_tokens"], 800)
        self.assertNotIn("tools", calls[0])

    def test_sdk_sends_the_provider_object(self):
        # Regression: the SDK silently sends "provider": null when the object
        # fails its schema (e.g. max_price as floats), dropping all routing.
        import httpx
        from openrouter import OpenRouter

        from llm_providers.openrouter import OpenRouterProvider, validate_provider_preferences

        env = {
            "OPENROUTER_PROVIDER_SORT": "price",
            "OPENROUTER_PROVIDER_DATA_COLLECTION": "deny",
            "OPENROUTER_PROVIDER_ZDR": "false",
            "OPENROUTER_PROVIDER_MAX_PRICE_PROMPT": "0.05",
            "OPENROUTER_PROVIDER_MAX_PRICE_COMPLETION": "0.30",
        }
        bodies = []

        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "id": "gen-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "deepseek/deepseek-v4.1-flash-1214",
                    "system_fingerprint": None,
                    "choices": [
                        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}
                    ],
                },
            )

        with patch.dict(os.environ, env, clear=True):
            provider = OpenRouterProvider("key", text_models=["deepseek/deepseek-v4.1-flash-1214"])
        self.assertTrue(validate_provider_preferences(provider.provider_preferences))
        self.assertFalse(validate_provider_preferences({"max_price": {"prompt": 0.05}}))

        async def run():
            provider._client = OpenRouter(
                api_key="key", async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
            )
            return await provider.generate_response("q", "ctx", allow_search=False)

        self.assertEqual(asyncio.run(run())[0], "hi")
        self.assertEqual(
            bodies[0]["provider"],
            {
                "sort": "price",
                "data_collection": "deny",
                "zdr": False,
                "max_price": {"prompt": "0.05", "completion": "0.3"},
            },
        )

    def test_web_search_tool_round_trip(self):
        tool_call = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(name="web_search", arguments=json.dumps({"query": "python release"})),
        )
        provider, calls = self._provider(
            [_response(None, [tool_call]), _response("Python 3.x is out", prompt_tokens=300)],
            {"MISTRAL_API_KEY": "m"},
        )
        self.assertTrue(provider.web_search_enabled)
        searches = []

        async def fake_search(query, timeout):
            from llm_providers.base import TokenUsage

            searches.append(query)
            return "Evidence", ["https://python.org"], TokenUsage(5, 5)

        with patch("llm_providers.openrouter.mistral_hosted_search", fake_search):
            text, usage = asyncio.run(provider.generate_response("latest python?", "ctx"))

        self.assertEqual(text, "Python 3.x is out")
        self.assertEqual(searches, ["python release"])
        self.assertEqual(calls[0]["tools"][0]["function"]["name"], "web_search")
        self.assertEqual(calls[1]["messages"][2]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(calls[1]["messages"][3]["role"], "tool")
        self.assertEqual((usage.input_tokens, usage.output_tokens), (400, 20))

    def test_key_limit_error_pauses_until_reset(self):
        body = json.dumps(
            {
                "error": {
                    "code": 403,
                    "message": "Key limit exceeded (daily limit).",
                    "metadata": {
                        "limit_source": "openrouter_key_limit",
                        "resets_at": "2099-01-01T00:00:00.000Z",
                    },
                }
            }
        )
        provider, calls = self._provider([FakeLimitError(403, body)])

        self.assertEqual(asyncio.run(provider.generate_response("q", "ctx", allow_search=False))[0], None)
        self.assertEqual(provider.pause.until, datetime(2099, 1, 1, tzinfo=timezone.utc))
        # Paused: no further API calls until the reset.
        self.assertEqual(asyncio.run(provider.generate_response("q2", "ctx", allow_search=False))[0], None)
        self.assertEqual(len(calls), 1)

    def test_other_errors_do_not_pause(self):
        provider, _calls = self._provider([FakeLimitError(500, "{}")])
        asyncio.run(provider.generate_response("q", "ctx", allow_search=False))
        self.assertFalse(provider.pause.active())

    def test_summaries_never_search(self):
        provider, calls = self._provider([_response("summary")], {"MISTRAL_API_KEY": "m"})
        text, _usage = asyncio.run(provider.summarize_messages("a: b"))
        self.assertEqual(text, "summary")
        self.assertNotIn("tools", calls[0])
        self.assertEqual(calls[0]["max_tokens"], 160)
        self.assertEqual(calls[0]["temperature"], 0.2)

    def test_summary_provider_order_is_separate(self):
        from llm_providers import get_provider
        from llm_providers.chain import ProviderChain

        env = {
            "LLM_PROVIDER": "openrouter",
            "LLM_FALLBACK_PROVIDERS": "cloudflare",
            "LLM_SUMMARY_PROVIDERS": "cloudflare",
            "OPENROUTER_API_KEY": "k",
            "CLOUDFLARE_API_TOKEN": "t",
            "CLOUDFLARE_ACCOUNT_ID": "a",
        }
        with patch.dict(os.environ, env, clear=True):
            chain = get_provider()
        self.assertIsInstance(chain, ProviderChain)
        self.assertEqual([p.provider_name for p in chain.providers], ["openrouter", "cloudflare"])
        self.assertEqual([p.provider_name for p in chain.summary_providers], ["cloudflare"])
        self.assertIs(chain.providers[1], chain.summary_providers[0])


if __name__ == "__main__":
    unittest.main()
