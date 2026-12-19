import asyncio
import importlib.util
import json
import os
import unittest
from datetime import datetime, timezone
from unittest.mock import patch


def _completion(content=None, tool_calls=None, prompt_tokens=100, completion_tokens=20):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": 5},
        },
    }


@unittest.skipUnless(
    importlib.util.find_spec("PIL") is not None,
    "Pillow is required to instantiate CloudflareProvider",
)
class CloudflareProviderTests(unittest.TestCase):
    def _provider(self, responses, **kwargs):
        from llm_providers.cloudflare import CloudflareProvider

        with patch.dict(os.environ, {}, clear=True):
            provider = CloudflareProvider("token", account_id="acct", **kwargs)
        calls = []

        async def fake_chat(payload, timeout):
            calls.append(json.loads(json.dumps(payload)))
            response = responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        provider._chat = fake_chat
        return provider, calls

    def test_defaults_use_qwen_low_reasoning_then_gemma(self):
        from llm_providers.cloudflare import GEMMA_MODEL, QWEN_MODEL

        provider, _calls = self._provider([])
        self.assertEqual(provider.text_models, [QWEN_MODEL, GEMMA_MODEL])
        self.assertEqual(provider.summary_model, GEMMA_MODEL)
        self.assertEqual(provider.reasoning_effort, "low")

    def test_disallowed_models_are_ignored(self):
        from llm_providers.cloudflare import CloudflareProvider, QWEN_MODEL

        provider = CloudflareProvider(
            "token", account_id="acct", text_models=["@cf/other/model", QWEN_MODEL]
        )
        self.assertEqual(provider.text_models, [QWEN_MODEL])

    def test_generate_response_sends_reasoning_effort_and_strips_thinking(self):
        from llm_providers.cloudflare import QWEN_MODEL

        provider, calls = self._provider(
            [_completion("<think>hmm</think>  hello there ", prompt_tokens=300, completion_tokens=40)]
        )
        text, usage = asyncio.run(
            provider.generate_response("hi", "context", allow_search=False)
        )

        self.assertEqual(text, "hello there")
        self.assertEqual((usage.input_tokens, usage.output_tokens), (300, 40))
        self.assertEqual(calls[0]["model"], QWEN_MODEL)
        self.assertEqual(calls[0]["reasoning_effort"], "low")
        self.assertNotIn("tools", calls[0])
        self.assertEqual(calls[0]["messages"][0]["role"], "system")
        self.assertTrue(calls[0]["messages"][0]["content"].startswith("context"))

    def test_image_inputs_use_openai_image_url_parts(self):
        from PIL import Image

        provider, calls = self._provider([_completion("a red square")])
        image = Image.new("RGB", (4, 4), "red")
        text, _usage = asyncio.run(
            provider.generate_response("what is this", "ctx", [image], allow_search=False)
        )

        self.assertEqual(text, "a red square")
        content = calls[0]["messages"][1]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "what is this"})
        self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_web_search_tool_round_trip(self):
        from llm_providers.base import TokenUsage

        tool_call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "web_search", "arguments": json.dumps({"query": "news today"})},
        }
        provider, calls = self._provider(
            [_completion(None, [tool_call]), _completion("here is the news", prompt_tokens=500)]
        )
        searches = []

        async def fake_search(query, request_id):
            searches.append(query)
            return "Evidence text", ["https://example.com/a"], TokenUsage(10, 5)

        provider._web_search = fake_search
        text, usage = asyncio.run(provider.generate_response("what happened", "ctx", allow_search=True))

        self.assertEqual(text, "here is the news")
        self.assertEqual(searches, ["news today"])
        self.assertEqual(calls[0]["tools"][0]["function"]["name"], "web_search")
        tool_message = calls[1]["messages"][-1]
        self.assertEqual(tool_message["role"], "tool")
        self.assertEqual(tool_message["tool_call_id"], "call_1")
        self.assertIn("Evidence text", tool_message["content"])
        # Cloudflare usage only; Mistral search tokens are logged separately.
        self.assertEqual((usage.input_tokens, usage.output_tokens), (600, 40))

    def test_falls_back_to_gemma_without_reasoning_effort(self):
        from llm_providers.cloudflare import CloudflareAPIError, GEMMA_MODEL

        provider, calls = self._provider(
            [CloudflareAPIError(500, "internal error"), _completion("gemma answer")]
        )
        text, _usage = asyncio.run(provider.generate_response("hi", "ctx", allow_search=False))

        self.assertEqual(text, "gemma answer")
        self.assertEqual(calls[1]["model"], GEMMA_MODEL)
        self.assertNotIn("reasoning_effort", calls[1])
        self.assertEqual(calls[1]["chat_template_kwargs"], {"enable_thinking": False})

    def test_daily_limit_pauses_cloudflare_until_utc_midnight(self):
        from llm_providers.cloudflare import CloudflareAPIError

        limit_error = CloudflareAPIError(
            429, "you have used up your daily free allocation of 10,000 neurons", 4006
        )
        provider, calls = self._provider([limit_error])

        text, _usage = asyncio.run(provider.generate_response("hi", "ctx", allow_search=False))
        self.assertIsNone(text)
        self.assertEqual(len(calls), 1)  # Gemma is not tried after a daily-limit error.

        summary, _usage = asyncio.run(provider.summarize_messages("a: b"))
        text2, _usage = asyncio.run(provider.generate_response("again", "ctx", allow_search=False))
        self.assertEqual((summary, text2), (None, None))
        self.assertEqual(len(calls), 1)  # Cloudflare stays paused until the reset.
        self.assertEqual(provider._unavailable_until.hour, 0)
        self.assertGreater(provider._unavailable_until, datetime.now(timezone.utc))

    def test_summary_uses_gemma_with_thinking_disabled(self):
        from llm_providers.cloudflare import GEMMA_MODEL

        provider, calls = self._provider([_completion("They planned a trip.")])
        summary, usage = asyncio.run(provider.summarize_messages("[t] a: lets go to rome"))

        self.assertEqual(summary, "They planned a trip.")
        self.assertEqual(calls[0]["model"], GEMMA_MODEL)
        self.assertEqual(calls[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(calls[0]["max_completion_tokens"], 160)
        self.assertEqual(usage.input_tokens, 100)

    def test_error_body_parsing(self):
        from llm_providers.cloudflare import _error_from_body

        error = _error_from_body(
            429, {"success": False, "errors": [{"code": 4006, "message": "daily free allocation of 10,000 neurons used"}]}
        )
        self.assertTrue(error.is_daily_limit)
        self.assertEqual(error.status_code, 429)
        self.assertFalse(_error_from_body(500, {"error": {"message": "boom"}}).is_daily_limit)

    def test_registry_selects_cloudflare(self):
        from llm_providers import get_provider
        from llm_providers.cloudflare import CloudflareProvider

        env = {
            "LLM_PROVIDER": "cloudflare",
            "CLOUDFLARE_API_TOKEN": "token",
            "CLOUDFLARE_ACCOUNT_ID": "acct",
        }
        with patch.dict(os.environ, env, clear=True):
            provider = get_provider()
        self.assertIsInstance(provider, CloudflareProvider)
        self.assertTrue(provider.is_available())


if __name__ == "__main__":
    unittest.main()
