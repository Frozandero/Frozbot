import asyncio
import importlib.util
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

TENOR_THUMB = "https://images-ext-1.discordapp.net/external/abc/https/media.tenor.com/a/AAAAe/x.png"
TENOR_VIDEO = "https://images-ext-1.discordapp.net/external/def/https/media.tenor.com/a/AAAPo/x.mp4"


def _png_bytes(color=(255, 0, 0)):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _gifv_embed():
    return SimpleNamespace(
        type="gifv",
        image=SimpleNamespace(url=None, proxy_url=None),
        thumbnail=SimpleNamespace(url="https://media.tenor.com/a/AAAAe/x.png", proxy_url=TENOR_THUMB),
        video=SimpleNamespace(url="https://media.tenor.com/a/AAAPo/x.mp4", proxy_url=TENOR_VIDEO),
    )


class FakeAttachment:
    def __init__(self, content_type, data, filename="file.png", url="https://cdn.discordapp.com/attachments/1/2/file.png"):
        self.content_type = content_type
        self.filename = filename
        self.size = len(data)
        self.url = url
        self.proxy_url = url.replace("cdn.discordapp.com", "media.discordapp.net")
        self._data = data

    async def read(self):
        return self._data


@unittest.skipUnless(importlib.util.find_spec("PIL") is not None, "Pillow is required")
class EmbedUrlTests(unittest.TestCase):
    def test_only_discord_https_hosts_are_fetchable(self):
        from attachments import is_discord_media_url

        self.assertTrue(is_discord_media_url("https://cdn.discordapp.com/attachments/1/2/a.gif"))
        self.assertTrue(is_discord_media_url("https://media.discordapp.net/attachments/1/2/a.gif"))
        self.assertTrue(is_discord_media_url(TENOR_THUMB))
        self.assertFalse(is_discord_media_url("https://media.tenor.com/a/x.png"))
        self.assertFalse(is_discord_media_url("http://cdn.discordapp.com/a.png"))
        self.assertFalse(is_discord_media_url("https://cdn.discordapp.com.evil.example/a.png"))
        self.assertFalse(is_discord_media_url("https://images-ext-x.discordapp.net/a.png"))
        self.assertFalse(is_discord_media_url(None))

    def test_gif_embed_uses_proxied_thumbnail(self):
        from attachments import embed_image_urls

        self.assertEqual(embed_image_urls(_gifv_embed()), [TENOR_THUMB])

    def test_link_previews_are_skipped_but_rich_embed_images_kept(self):
        from attachments import embed_image_urls

        big = SimpleNamespace(url="x", proxy_url="https://images-ext-2.discordapp.net/external/big.png")
        icon = SimpleNamespace(url="y", proxy_url="https://images-ext-2.discordapp.net/external/icon.png")
        article = SimpleNamespace(type="article", image=big, thumbnail=icon)
        self.assertEqual(embed_image_urls(article), [])
        tweet = SimpleNamespace(type="rich", image=big, thumbnail=icon)
        self.assertEqual(embed_image_urls(tweet), ["https://images-ext-2.discordapp.net/external/big.png"])
        unproxied = SimpleNamespace(type="image", image=None, thumbnail=SimpleNamespace(url="https://example.com/a.png", proxy_url=None))
        self.assertEqual(embed_image_urls(unproxied), [])


@unittest.skipUnless(importlib.util.find_spec("PIL") is not None, "Pillow is required")
class CollectMessageMediaTests(unittest.TestCase):
    def _collect(self, message, **kwargs):
        from attachments import collect_message_media

        fetched = []

        async def fake_fetch(url, *, max_bytes):
            fetched.append(url)
            return _png_bytes((0, 0, 255)), "image/png"

        kwargs.setdefault("max_parts", 4)
        parts = asyncio.run(collect_message_media(message, source_name="test", fetch=fake_fetch, **kwargs))
        return parts, fetched

    def test_gif_embed_becomes_an_image(self):
        message = SimpleNamespace(attachments=[], embeds=[_gifv_embed()], message_snapshots=[])
        parts, fetched = self._collect(message)
        self.assertEqual(fetched, [TENOR_THUMB])
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0].getpixel((0, 0)), (0, 0, 255))

    def test_attachments_forwards_and_limit(self):
        forwarded = SimpleNamespace(
            attachments=[FakeAttachment("image/gif", _png_bytes(), url="https://cdn.discordapp.com/attachments/1/3/f.gif")],
            embeds=[],
        )
        message = SimpleNamespace(
            attachments=[FakeAttachment("image/png", _png_bytes())],
            embeds=[_gifv_embed()],
            message_snapshots=[forwarded],
        )
        parts, _ = self._collect(message)
        self.assertEqual(len(parts), 3)
        parts, fetched = self._collect(message, max_parts=1)
        self.assertEqual((len(parts), fetched), (1, []))

    def test_image_embed_of_an_attachment_is_not_fetched_twice(self):
        attachment = FakeAttachment("image/png", _png_bytes())
        embed = SimpleNamespace(type="image", image=None, thumbnail=SimpleNamespace(url=attachment.url, proxy_url=attachment.proxy_url))
        message = SimpleNamespace(attachments=[attachment], embeds=[embed], message_snapshots=[])
        parts, fetched = self._collect(message)
        self.assertEqual((len(parts), fetched), (1, []))

    def test_unsupported_and_broken_media_are_skipped(self):
        message = SimpleNamespace(
            attachments=[
                FakeAttachment("video/mp4", b"\x00" * 10, filename="v.mp4"),
                FakeAttachment("image/png", b"not an image"),
            ],
            embeds=[],
            message_snapshots=[],
        )
        parts, _ = self._collect(message, supports_media_type=lambda t: t.startswith("image/"))
        self.assertEqual(parts, [])

    def test_unsupported_attachment_is_never_downloaded(self):
        class NoRead(FakeAttachment):
            async def read(self):
                raise AssertionError("downloaded unsupported media")

        message = SimpleNamespace(
            attachments=[NoRead("video/mp4", b"\x00" * 10, filename="v.mp4")], embeds=[], message_snapshots=[]
        )
        parts, _ = self._collect(message, supports_media_type=lambda t: t.startswith("image/"))
        self.assertEqual(parts, [])

        from attachments import MediaValidationError, read_validated_media_attachment

        with self.assertRaises(MediaValidationError):
            asyncio.run(
                read_validated_media_attachment(
                    NoRead("video/mp4", b"\x00", filename="v.mp4"),
                    source_name="test",
                    supports_media_type=lambda t: t.startswith("image/"),
                )
            )

    def test_large_images_are_downscaled_and_gifs_use_the_middle_frame(self):
        import config
        from PIL import Image

        from attachments import validate_image_bytes

        big = io.BytesIO()
        Image.new("RGB", (3000, 1500), (0, 255, 0)).save(big, format="PNG")
        image = validate_image_bytes(big.getvalue(), source_name="t", max_side=1024)
        self.assertEqual(image.size, (1024, 512))

        frames = [Image.new("RGB", (8, 8), color) for color in ((0, 0, 0), (255, 0, 0), (0, 0, 255))]
        gif = io.BytesIO()
        frames[0].save(gif, format="GIF", save_all=True, append_images=frames[1:], duration=100)
        middle = validate_image_bytes(gif.getvalue(), source_name="t")
        self.assertEqual(middle.getpixel((0, 0)), (255, 0, 0))

        message = SimpleNamespace(attachments=[FakeAttachment("image/png", big.getvalue())], embeds=[], message_snapshots=[])
        old = config.MAX_IMAGE_INPUT_SIDE
        config.MAX_IMAGE_INPUT_SIDE = 512
        try:
            parts, _ = self._collect(message)
        finally:
            config.MAX_IMAGE_INPUT_SIDE = old
        self.assertEqual(parts[0].size, (512, 256))

    def test_text_only_provider_gets_nothing(self):
        message = SimpleNamespace(attachments=[FakeAttachment("image/png", _png_bytes())], embeds=[_gifv_embed()], message_snapshots=[])
        parts, fetched = self._collect(message, supports_media_type=lambda t: False)
        self.assertEqual((parts, fetched), ([], []))


@unittest.skipUnless(importlib.util.find_spec("discord") is not None, "discord.py is required")
class ReplyMediaHandlerTests(unittest.TestCase):
    def test_mention_reply_picks_up_gif_from_replied_message(self):
        import handlers

        replied = SimpleNamespace(
            attachments=[],
            embeds=[_gifv_embed()],
            message_snapshots=[],
            author=SimpleNamespace(display_name="lolxd", name="lolxd"),
        )
        fetches = []

        class Channel:
            async def fetch_message(self, message_id):
                fetches.append(message_id)
                return replied

        reference = SimpleNamespace(message_id=42, channel_id=7, resolved=None)
        message = SimpleNamespace(
            reference=reference,
            embeds=[],
            guild=None,
            channel=Channel(),
            author=SimpleNamespace(id=1),
        )

        async def fake_fetch(url, *, max_bytes):
            return _png_bytes(), "image/png"

        media_parts = []
        with patch("handlers.get_llm_provider", return_value=None), patch(
            "attachments.fetch_discord_media_bytes", fake_fetch
        ):
            note = asyncio.run(handlers._add_referenced_media(message, media_parts))

        self.assertEqual(len(media_parts), 1)
        self.assertIn("replied-to message by lolxd", note)
        # The fetched message is cached on the reference for context building.
        self.assertIs(reference.resolved, replied)
        self.assertEqual(fetches, [42])

    def test_plain_mention_adds_nothing(self):
        import handlers

        message = SimpleNamespace(reference=None, embeds=[], author=SimpleNamespace(id=1))
        media_parts = []
        with patch("handlers.get_llm_provider", return_value=None):
            note = asyncio.run(handlers._add_referenced_media(message, media_parts))
        self.assertEqual((note, media_parts), (None, []))


@unittest.skipUnless(importlib.util.find_spec("discord") is not None, "discord.py is required")
class LinkEmbedWaitTests(unittest.TestCase):
    def _message(self, content, embeds=None, suppress=False):
        return SimpleNamespace(
            id=5, content=content, embeds=list(embeds or []), flags=SimpleNamespace(suppress_embeds=suppress)
        )

    def _client(self, result=None):
        calls = []

        class Client:
            async def wait_for(self, event, *, check, timeout):
                calls.append((event, timeout))
                if result is None:
                    raise asyncio.TimeoutError
                before, after = result
                assert check(before, after)
                return result

        return Client(), calls

    def test_waits_for_preview_of_a_fresh_link(self):
        import handlers

        preview = SimpleNamespace(author=SimpleNamespace(name="unusual_whales"), title=None, description="JUST IN", fields=[])
        message = self._message("<@1> what about this https://x.com/a/status/1")
        client, calls = self._client((message, SimpleNamespace(id=5, embeds=[preview])))
        asyncio.run(handlers._wait_for_link_embeds(client, message))
        self.assertEqual(calls[0][0], "message_edit")
        self.assertEqual(message.embeds, [preview])
        self.assertEqual(handlers._question_embed_note(message), "Link previews in the question: [embed: unusual_whales | JUST IN]")

    def test_no_wait_without_link_with_preview_or_suppressed(self):
        import handlers

        for message in (
            self._message("no link here"),
            self._message("https://x.com/a", embeds=[SimpleNamespace()]),
            self._message("<https://x.com/a>"),
            self._message("https://x.com/a", suppress=True),
        ):
            client, calls = self._client()
            asyncio.run(handlers._wait_for_link_embeds(client, message))
            self.assertEqual(calls, [])

    def test_timeout_leaves_message_unchanged(self):
        import handlers

        message = self._message("https://example.com/no-preview")
        client, calls = self._client()
        asyncio.run(handlers._wait_for_link_embeds(client, message))
        self.assertEqual((len(calls), message.embeds), (1, []))
        self.assertIsNone(handlers._question_embed_note(message))


if __name__ == "__main__":
    unittest.main()
