import asyncio
import importlib.util
import os
import unittest
from unittest.mock import patch


class FakeProvider:
    def __init__(self, name, text=None, summary=None, image=None, media=("image/",), available=True):
        self.provider_name = name
        self.text, self.summary, self.image = text, summary, image
        self.media, self.available = media, available
        self.calls = []

    def is_available(self):
        return self.available

    def get_client(self):
        return self if self.available else None

    def supports_media_type(self, mime_type):
        return any(mime_type.startswith(prefix) for prefix in self.media)

    def supports_image_generation(self):
        return self.image is not None

    async def generate_response(self, question, context_string, media_parts=None, request_id=None):
        from llm_providers.base import TokenUsage

        self.calls.append("generate_response")
        return self.text, TokenUsage(10, 1)

    async def summarize_messages(self, serialized_messages, request_id=None):
        from llm_providers.base import TokenUsage

        self.calls.append("summarize_messages")
        return self.summary, TokenUsage(5, 1)

    async def generate_image(self, prompt, image_parts=None, request_id=None):
        self.calls.append("generate_image")
        return "desc", self.image


@unittest.skipUnless(importlib.util.find_spec("PIL") is not None, "Pillow is required")
class ProviderChainTests(unittest.TestCase):
    def test_tries_providers_in_order_until_one_answers(self):
        from llm_providers.chain import ProviderChain

        first, second, third = FakeProvider("a"), FakeProvider("b", text="hi"), FakeProvider("c", text="no")
        chain = ProviderChain([first, second, third])

        text, _usage = asyncio.run(chain.generate_response("q", "ctx"))

        self.assertEqual(text, "hi")
        self.assertEqual((first.calls, second.calls, third.calls), (["generate_response"], ["generate_response"], []))
        self.assertEqual(chain.provider_name, "a+b+c")

    def test_summary_and_image_routing(self):
        from llm_providers.chain import ProviderChain

        first = FakeProvider("cloudflare", summary=None)
        second = FakeProvider("mistral", summary="sum", image=b"png")
        chain = ProviderChain([first, second])

        self.assertEqual(asyncio.run(chain.summarize_messages("m"))[0], "sum")
        self.assertTrue(chain.supports_image_generation())
        self.assertEqual(asyncio.run(chain.generate_image("cat")), ("desc", b"png"))
        self.assertNotIn("generate_image", first.calls)

    def test_skips_providers_that_cannot_take_the_media(self):
        from llm_providers.base import BinaryMediaPart
        from llm_providers.chain import ProviderChain

        no_audio = FakeProvider("a", text="a answer")
        audio = FakeProvider("b", text="b answer", media=("image/", "audio/"))
        chain = ProviderChain([no_audio, audio])
        part = BinaryMediaPart(b"x", "audio/mpeg")

        text, _usage = asyncio.run(chain.generate_response("q", "ctx", [part]))

        self.assertEqual(text, "b answer")
        self.assertEqual(no_audio.calls, [])
        self.assertTrue(chain.supports_media_type("audio/mpeg"))

    def test_a_raising_provider_does_not_stop_the_chain(self):
        from llm_providers.chain import ProviderChain

        broken = FakeProvider("a")

        async def boom(*args, **kwargs):
            raise RuntimeError("down")

        broken.generate_response = boom
        chain = ProviderChain([broken, FakeProvider("b", text="ok")])
        self.assertEqual(asyncio.run(chain.generate_response("q", "ctx"))[0], "ok")

    def test_get_provider_builds_chain_from_config(self):
        from llm_providers import configured_provider_names, get_provider
        from llm_providers.chain import ProviderChain

        env = {
            "LLM_PROVIDER": "cloudflare",
            "LLM_FALLBACK_PROVIDERS": "mistral, cloudflare,none",
            "CLOUDFLARE_API_TOKEN": "t",
            "CLOUDFLARE_ACCOUNT_ID": "acct",
            "MISTRAL_API_KEY": "k",
        }
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(configured_provider_names(), ["cloudflare", "mistral"])
            provider = get_provider()
        self.assertIsInstance(provider, ProviderChain)
        self.assertEqual(
            [p.provider_name for p in provider.providers], ["cloudflare", "mistral"]
        )

    def test_single_provider_is_not_wrapped_and_missing_keys_are_skipped(self):
        from llm_providers import get_provider
        from llm_providers.cloudflare import CloudflareProvider

        env = {
            "LLM_PROVIDER": "cloudflare",
            "LLM_FALLBACK_PROVIDERS": "mistral",
            "CLOUDFLARE_API_TOKEN": "t",
            "CLOUDFLARE_ACCOUNT_ID": "acct",
        }
        with patch.dict(os.environ, env, clear=True):
            provider = get_provider()
        self.assertIsInstance(provider, CloudflareProvider)


if __name__ == "__main__":
    unittest.main()
