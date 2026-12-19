import asyncio
import importlib.util
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

HAS_PIL = importlib.util.find_spec("PIL") is not None


def _tool_call(name, call_id="call_1", **arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


class FakeToolbox:
    def __init__(self, images=None):
        self.calls = []
        self.images = images or []

    def definitions(self, *, images):
        names = ["view_media", "read_messages"] if images else ["read_messages"]
        return [{"type": "function", "function": {"name": n, "parameters": {}}} for n in names]

    def instructions(self, *, images):
        return "\nTOOLBOX INSTRUCTIONS images=%s" % images

    def handles(self, name):
        return name in ("view_media", "read_messages")

    async def run(self, name, arguments):
        from llm_providers.base import ToolResult

        self.calls.append((name, arguments))
        if name == "view_media":
            return ToolResult("Showing 1 image", list(self.images))
        return ToolResult("#9 [t] Alice: older message")

    def log_fields(self):
        return {"discord_tool_calls": len(self.calls)}


def _make_provider(turns, attempts=(("model-a",),), images=True):
    """A ChatAgentProvider whose _send replays scripted ModelTurns (or raises)."""
    from llm_providers.agent import ChatAgentProvider
    from llm_providers.spend_pause import SpendPause

    class ScriptedProvider(ChatAgentProvider):
        provider_name = "scripted"

        def __init__(self):
            self.pause = SpendPause(self.provider_name)
            self.web_search_enabled = False
            self.sent = []
            self.failures = []

        def is_available(self):
            return True

        def get_client(self):
            return self

        async def summarize_messages(self, serialized_messages, request_id=None):
            return None, None

        async def generate_image(self, prompt, image_parts=None, request_id=None):
            return None, None

        def _model_attempts(self, media_parts):
            return [list(models) for models in attempts]

        def _accepts_images(self, models):
            return images

        def _image_part(self, image):
            return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}

        def _note_failure(self, exc, request_id):
            self.failures.append(exc)
            return isinstance(exc, PermissionError)

        async def _send(self, models, messages, *, tools, temperature, max_tokens):
            self.sent.append({"models": models, "messages": [dict(m) for m in messages], "tools": tools})
            turn = turns.pop(0)
            if isinstance(turn, BaseException):
                raise turn
            return turn

    return ScriptedProvider()


@unittest.skipUnless(HAS_PIL, "Pillow is required")
class AgentLoopTests(unittest.TestCase):
    def test_view_media_images_come_back_as_a_user_message(self):
        from PIL import Image

        from llm_providers.agent import ModelTurn
        from llm_providers.base import TokenUsage

        toolbox = FakeToolbox(images=[Image.new("RGB", (2, 2))])
        provider = _make_provider(
            [
                ModelTurn(tool_calls=[_tool_call("view_media", ref="#3")], usage=TokenUsage(100, 5), cost_usd=0.001),
                ModelTurn(text="It's a tweet about pizza.", usage=TokenUsage(400, 20), cost_usd=0.002),
            ]
        )
        text, usage = asyncio.run(provider.generate_response("explain the above image", "CTX", toolbox=toolbox))

        self.assertEqual(text, "It's a tweet about pizza.")
        self.assertEqual((usage.input_tokens, usage.output_tokens), (500, 25))
        self.assertEqual(toolbox.calls, [("view_media", {"ref": "#3"})])
        first, second = provider.sent
        self.assertIn("TOOLBOX INSTRUCTIONS images=True", first["messages"][0]["content"])
        self.assertEqual([t["function"]["name"] for t in first["tools"]], ["view_media", "read_messages"])
        roles = [m["role"] for m in second["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "user"])
        image_message = second["messages"][-1]["content"]
        self.assertIn("view_media", image_message[0]["text"])
        self.assertEqual(image_message[1]["type"], "image_url")

    def test_models_without_vision_are_not_offered_view_media(self):
        from llm_providers.agent import ModelTurn

        provider = _make_provider([ModelTurn(text="ok")], images=False)
        asyncio.run(provider.generate_response("q", "CTX", toolbox=FakeToolbox()))
        self.assertEqual([t["function"]["name"] for t in provider.sent[0]["tools"]], ["read_messages"])
        self.assertIn("images=False", provider.sent[0]["messages"][0]["content"])

    def test_last_round_offers_no_tools(self):
        from llm_providers.agent import ModelTurn

        turns = [ModelTurn(tool_calls=[_tool_call("read_messages", call_id=f"c{i}")]) for i in range(2)]
        turns.append(ModelTurn(text="final"))
        provider = _make_provider(turns)
        with patch.dict(os.environ, {"TOOLS_MAX_ROUNDS": "3"}):
            text, _ = asyncio.run(provider.generate_response("q", "CTX", toolbox=FakeToolbox()))
        self.assertEqual(text, "final")
        self.assertEqual([bool(s["tools"]) for s in provider.sent], [True, True, False])

    def test_plain_requests_keep_the_raw_system_prompt(self):
        from llm_providers.agent import ModelTurn

        provider = _make_provider([ModelTurn(text="summary")])
        text, _ = asyncio.run(provider.generate_response("q", "CTX", allow_search=False))
        self.assertEqual(text, "summary")
        self.assertEqual(provider.sent[0]["messages"][0]["content"], "CTX")
        self.assertIsNone(provider.sent[0]["tools"])

    def test_model_attempts_fall_back_and_note_failure_can_stop(self):
        from llm_providers.agent import ModelTurn

        provider = _make_provider(
            [RuntimeError("boom"), ModelTurn(text="from b")], attempts=(("a",), ("b",))
        )
        self.assertEqual(asyncio.run(provider.generate_response("q", "CTX"))[0], "from b")
        self.assertEqual([s["models"] for s in provider.sent], [["a"], ["b"]])

        provider = _make_provider([PermissionError("spent")], attempts=(("a",), ("b",)))
        self.assertIsNone(asyncio.run(provider.generate_response("q", "CTX"))[0])
        self.assertEqual(len(provider.sent), 1)

    def test_paused_provider_is_skipped(self):
        from datetime import datetime, timedelta, timezone

        provider = _make_provider([])
        provider.pause.pause(datetime.now(timezone.utc) + timedelta(hours=1), "test", None)
        self.assertIsNone(asyncio.run(provider.generate_response("q", "CTX"))[0])
        self.assertEqual(provider.sent, [])


@unittest.skipUnless(
    HAS_PIL and importlib.util.find_spec("openrouter") is not None, "Pillow and openrouter are required"
)
class OpenRouterToolImagesTests(unittest.TestCase):
    def test_openrouter_sends_tool_images_as_data_urls(self):
        from PIL import Image

        from llm_providers.openrouter import OpenRouterProvider

        calls = []
        replies = [
            SimpleNamespace(
                id="gen-1",
                model="m",
                usage=None,
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    id="c1", function=SimpleNamespace(name="view_media", arguments='{"ref": "#1"}')
                                )
                            ],
                        )
                    )
                ],
            ),
            SimpleNamespace(
                id="gen-2", model="m", usage=None,
                choices=[SimpleNamespace(message=SimpleNamespace(content="A red square.", tool_calls=None))],
            ),
        ]

        class FakeChat:
            async def send_async(self, **kwargs):
                calls.append(kwargs)
                return replies.pop(0)

        with patch.dict(
            os.environ, {"OPENROUTER_MULTIMODAL_INPUTS": "image", "WEB_FETCH_ENABLE": "false"}, clear=True
        ):
            provider = OpenRouterProvider("key", text_models=["m"], multimodal_models=["m"])
        provider._client = SimpleNamespace(chat=FakeChat())
        toolbox = FakeToolbox(images=[Image.new("RGB", (2, 2), (255, 0, 0))])

        text, _ = asyncio.run(provider.generate_response("what is above?", "CTX", toolbox=toolbox))
        self.assertEqual(text, "A red square.")
        self.assertEqual(calls[0]["tools"][0]["function"]["name"], "view_media")
        image_part = calls[1]["messages"][-1]["content"][1]
        self.assertTrue(image_part["image_url"]["url"].startswith("data:image/jpeg;base64,"))

        # Text-only model lists never get view_media.
        with patch.dict(
            os.environ, {"OPENROUTER_MULTIMODAL_INPUTS": "image", "WEB_FETCH_ENABLE": "false"}, clear=True
        ):
            text_only = OpenRouterProvider("key", text_models=["t"], multimodal_models=["m"])
        self.assertFalse(text_only._accepts_images(["t"]))


class ChainToolboxTests(unittest.TestCase):
    def test_chain_passes_the_toolbox_only_to_tool_providers(self):
        from llm_providers.base import TokenUsage
        from llm_providers.chain import ProviderChain

        seen = []

        class Plain:
            provider_name = "plain"
            supports_tools = False

            def is_available(self):
                return True

            def supports_media_type(self, mime_type):
                return True

            async def generate_response(self, question, context, media_parts=None, request_id=None):
                seen.append(("plain", None))
                return None, TokenUsage()

        class WithTools(Plain):
            provider_name = "tools"
            supports_tools = True

            async def generate_response(self, question, context, media_parts=None, request_id=None, *, toolbox=None):
                seen.append(("tools", toolbox))
                return "answer", TokenUsage()

        toolbox = object()
        chain = ProviderChain([Plain(), WithTools()])
        self.assertEqual(asyncio.run(chain.generate_response("q", "c", toolbox=toolbox))[0], "answer")
        self.assertEqual(seen, [("plain", None), ("tools", toolbox)])

    def test_brief_prompts_need_tools_on_every_provider(self):
        from llm_providers.chain import ProviderChain, every_provider_supports_tools

        tools = SimpleNamespace(provider_name="a", supports_tools=True)
        plain = SimpleNamespace(provider_name="b", supports_tools=False)
        self.assertTrue(every_provider_supports_tools(ProviderChain([tools, tools])))
        self.assertFalse(every_provider_supports_tools(ProviderChain([tools, plain])))
        self.assertTrue(every_provider_supports_tools(tools))
        self.assertFalse(every_provider_supports_tools(None))


if __name__ == "__main__":
    unittest.main()
