import asyncio
import importlib.util
import json
import os
import unittest
from unittest.mock import patch

HAS_PIL = importlib.util.find_spec("PIL") is not None
HAS_AIOHTTP = importlib.util.find_spec("aiohttp") is not None

SEARXNG_REPLY = {
    "query": "python release",
    "answers": [{"answer": "Python 3.14 was released on 7 October 2025."}],
    "infoboxes": [{"infobox": "Python", "content": "A programming language."}],
    "results": [
        {
            "title": "Python Release Python 3.14.0",
            "url": "https://www.python.org/downloads/release/python-3140/",
            "content": "Python 3.14.0 is the newest   major release.\nIt has many features.",
            "publishedDate": "2025-10-07T00:00:00",
        },
        {"title": "Duplicate", "url": "https://www.python.org/downloads/release/python-3140/", "content": "x"},
        {"title": "Not a web link", "url": "magnet:?xt=urn:btih:abc", "content": "x"},
        {"title": "Broken link", "url": "http:///go/v1/Aao8EHWReeb9", "content": "x"},
        {"title": "What's new", "url": "https://docs.python.org/3/whatsnew/3.14.html", "content": "y" * 900},
        {"title": "Third", "url": "https://example.org/3", "content": None},
    ],
    "unresponsive_engines": [["duckduckgo", "access denied"]],
}


class SearxngBackendTests(unittest.TestCase):
    def _search(self, reply, env=None, query="python release"):
        from llm_providers import web_search

        seen = {}

        async def fake_json(params, timeout):
            seen["params"] = params
            seen["timeout"] = timeout
            if isinstance(reply, Exception):
                raise reply
            return reply

        settings = {"WEB_SEARCH_BACKEND": "searxng", **(env or {})}
        with patch.dict(os.environ, settings, clear=True), patch.object(web_search, "_searxng_json", fake_json):
            result = asyncio.run(web_search.backend_search(query, 55))
        return result, seen

    def test_results_become_numbered_evidence_with_their_urls(self):
        (evidence, urls, usage), seen = self._search(SEARXNG_REPLY, {"WEB_SEARCH_MAX_RESULTS": "2"})

        self.assertEqual(seen["params"]["q"], "python release")
        self.assertEqual(seen["params"]["format"], "json")
        self.assertEqual(seen["params"]["language"], "auto")
        self.assertLessEqual(seen["timeout"], 15)
        lines = evidence.split("\n")
        self.assertEqual(lines[0], "Answer: Python 3.14 was released on 7 October 2025.")
        self.assertEqual(lines[1], "About Python: A programming language.")
        self.assertEqual(lines[2], "1. Python Release Python 3.14.0 (2025-10-07)")
        self.assertEqual(lines[3], "https://www.python.org/downloads/release/python-3140/")
        self.assertEqual(lines[4], "Python 3.14.0 is the newest major release. It has many features.")
        self.assertEqual(lines[5], "2. What's new")
        self.assertLessEqual(len(lines[7]), 300)
        self.assertEqual(len(lines), 8)  # duplicate, unusable links and results past the limit are dropped
        self.assertEqual(urls, [])
        self.assertEqual(usage.input_tokens, 0)

    def test_no_results_is_empty_evidence_but_failed_engines_are_an_error(self):
        from llm_providers.web_search import SearchBackendError

        (evidence, _urls, _usage), _ = self._search({"results": [], "unresponsive_engines": []})
        self.assertEqual(evidence, "")
        with self.assertRaises(SearchBackendError):
            self._search({"results": [], "unresponsive_engines": [["brave", "CAPTCHA"]]})

    def test_backend_setting_decides_availability_and_dispatch(self):
        from llm_providers import web_search

        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(web_search.search_backend(), "mistral")
            self.assertFalse(web_search.web_search_available())
            self.assertFalse(web_search.search_enabled("OPENROUTER_WEB_SEARCH_ENABLE"))
        with patch.dict(os.environ, {"WEB_SEARCH_BACKEND": "SearXNG"}, clear=True):
            self.assertTrue(web_search.web_search_available())
            self.assertTrue(web_search.search_enabled("OPENROUTER_WEB_SEARCH_ENABLE"))
        with patch.dict(
            os.environ, {"WEB_SEARCH_BACKEND": "searxng", "OPENROUTER_WEB_SEARCH_ENABLE": "false"}, clear=True
        ):
            self.assertFalse(web_search.search_enabled("OPENROUTER_WEB_SEARCH_ENABLE"))

        called = []

        async def fake_mistral(query, timeout):
            called.append(query)
            return "E", ["https://a.example"], web_search.TokenUsage()

        with patch.dict(os.environ, {"MISTRAL_API_KEY": "k"}, clear=True), patch.object(
            web_search, "mistral_hosted_search", fake_mistral
        ):
            asyncio.run(web_search.backend_search("q", 5))
        self.assertEqual(called, ["q"])

    def test_session_reports_backend_failure_and_inline_urls(self):
        from llm_providers.web_search import SearchBackendError, SearchSession, TokenUsage

        async def failing(query, request_id):
            raise SearchBackendError("SearXNG answered HTTP 403", 403)

        session = SearchSession(failing, "openrouter", "r1")
        with self.assertLogs("llm_providers.web_search", level="WARNING") as logs:
            text = asyncio.run(session.run_search("q"))
        self.assertTrue(text.startswith("Search failed."))
        self.assertEqual(logs.records[0].status_code, 403)

        async def inline(query, request_id):
            return "1. Title\nhttps://a.example\nsnippet", [], TokenUsage()

        session = SearchSession(inline, "openrouter", "r1")
        text = asyncio.run(session.run_search("q"))
        self.assertEqual(text, "1. Title\nhttps://a.example\nsnippet")
        self.assertNotIn("Sources:", text)


class FetchUrlCheckTests(unittest.TestCase):
    def test_public_urls_pass(self):
        from llm_providers.web_fetch import check_url

        self.assertEqual(check_url("https://Example.com/a?b=1"), "example.com")
        self.assertEqual(check_url("http://example.com:80/"), "example.com")
        self.assertEqual(check_url("https://93.184.215.14/"), "93.184.215.14")

    def test_local_private_and_odd_urls_are_refused(self):
        from llm_providers.web_fetch import FetchRefused, check_url

        for url in (
            "ftp://example.com/file",
            "file:///etc/passwd",
            "http://localhost/",
            "http://localhost.:80/",
            "http://127.0.0.1:8888/search?q=x",
            "http://127.1/",
            "http://2130706433/",
            "http://0x7f.0.0.1/",
            "http://0.0.0.0/",
            "http://10.0.0.5/",
            "http://192.168.1.1/admin",
            "http://172.16.0.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1/",
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://[2606:4700:4700::1111]/",
            "http://intranet/",
            "https://example.com:8443/",
            "http://example.com:22/",
            "https://user:pass@example.com/",
            "https:///nohost",
            "http://example.com:notaport/",
        ):
            with self.subTest(url=url), self.assertRaises(FetchRefused):
                check_url(url)

    def test_only_public_ipv4_addresses_count_as_public(self):
        from llm_providers.web_fetch import is_public_address

        self.assertTrue(is_public_address("1.1.1.1"))
        for address in ("127.0.0.1", "10.1.2.3", "192.168.0.1", "169.254.169.254", "100.64.0.1",
                        "0.0.0.0", "224.0.0.1", "::1", "2606:4700:4700::1111", "not-an-ip"):
            with self.subTest(address=address):
                self.assertFalse(is_public_address(address))

    @unittest.skipUnless(HAS_AIOHTTP, "aiohttp is required")
    def test_resolver_drops_private_answers_and_refuses_when_none_are_public(self):
        from llm_providers.web_fetch import _public_resolver

        async def run(answers):
            resolver = _public_resolver()

            async def fake_resolve(host, port=0, family=0):
                return [{"hostname": host, "host": a, "port": port, "family": family, "proto": 0, "flags": 0}
                        for a in answers]

            resolver.inner.resolve = fake_resolve
            try:
                return await resolver.resolve("example.com", 443), resolver.refused
            except OSError:
                return None, resolver.refused

        found, refused = asyncio.run(run(["10.0.0.1", "93.184.215.14"]))
        self.assertEqual([entry["host"] for entry in found], ["93.184.215.14"])
        self.assertFalse(refused)
        found, refused = asyncio.run(run(["127.0.0.1", "192.168.1.1"]))
        self.assertIsNone(found)
        self.assertTrue(refused)


class FetchPageTests(unittest.TestCase):
    HTML = (
        b"<html><head><title>Big &amp; Small News</title><style>p{color:red}</style></head><body>"
        b"<nav>Home | About</nav><script>alert('x')</script>"
        b"<article><h1>Headline</h1><p>" + b"The first paragraph has the facts. " * 12 + b"</p>"
        b"<p>Second paragraph.</p></article><footer>Copyright</footer></body></html>"
    )

    def _fetch(self, body, content_type="text/html", env=None, final_url="https://example.com/final"):
        from llm_providers import web_fetch

        async def fake_download(url, timeout):
            return final_url, content_type, "utf-8", body

        with patch.dict(os.environ, env or {}, clear=True), patch.object(web_fetch, "download", fake_download):
            return asyncio.run(web_fetch.fetch_page("https://example.com/start"))

    def test_html_is_reduced_to_title_url_and_main_text(self):
        text = self._fetch(self.HTML)
        lines = text.split("\n")
        self.assertEqual(lines[0], "Page: Big & Small News")
        self.assertEqual(lines[1], "URL: https://example.com/final")
        self.assertIn("The first paragraph has the facts.", text)
        self.assertIn("Second paragraph.", text)
        self.assertNotIn("alert(", text)
        self.assertNotIn("color:red", text)

    def test_long_pages_are_cut_and_say_so(self):
        text = self._fetch(("word " * 5000).encode(), "text/plain", {"WEB_FETCH_MAX_CHARS": "1000"})
        self.assertIn("[Cut off: the first 1,000 of 24,999 characters.]", text)
        self.assertLess(len(text), 1200)

    def test_json_and_plain_text_pass_through(self):
        text = self._fetch(b'{"version": "3.14.2"}', "application/json")
        self.assertEqual(text, 'URL: https://example.com/final\n{"version": "3.14.2"}')

    def test_page_without_text_is_refused(self):
        from llm_providers.web_fetch import FetchRefused

        with self.assertRaises(FetchRefused):
            self._fetch(b"<html><body><script>render()</script></body></html>")

    def test_fallback_extraction_without_trafilatura(self):
        from llm_providers.web_fetch import extract_text

        with patch.dict("sys.modules", {"trafilatura": None}):
            title, text = extract_text(self.HTML, "text/html", "utf-8", "https://example.com/")
        self.assertEqual(title, "Big & Small News")
        self.assertIn("Headline", text)
        self.assertIn("Second paragraph.", text)
        self.assertNotIn("alert(", text)
        self.assertNotIn("Home | About", text)


class RenderedFetchTests(unittest.TestCase):
    """WEB_FETCH_RENDER=cloudflare: browser first, the direct download as fallback."""

    ENV = {
        "WEB_FETCH_RENDER": "cloudflare",
        "CLOUDFLARE_API_TOKEN": "token",
        "CLOUDFLARE_ACCOUNT_ID": "acct",
    }
    RENDERED = (
        "<html><head><title>ignored</title></head><body><div id='app'><article><h1>Live scores</h1><p>"
        + "Rendered by JavaScript in the browser. " * 12
        + "</p></article></div></body></html>"
    )

    def setUp(self):
        from llm_providers import web_fetch

        self.web_fetch = web_fetch
        self.now = 1000.0
        self.requests = []
        self.downloads = []
        self.answers = []
        self.sleeps = []
        self.sleep_moves_clock = True

        async def fake_sleep(seconds):
            self.sleeps.append(seconds)
            if self.sleep_moves_clock:
                self.now += seconds
            await asyncio.sleep(0)

        self.renderer = web_fetch.BrowserRenderer(clock=lambda: self.now, sleep=fake_sleep)

    def _answer(self, status=200, headers=None, **body):
        self.answers.append((status, headers or {}, json.dumps(body).encode()))

    def _page(self, html=None, **meta):
        meta = {"status": 200, "finalUrl": "https://example.com/app", "title": "Scores  today", **meta}
        self._answer(
            200, {"x-browser-ms-used": "2400.537109375"}, success=True, result=html or self.RENDERED, meta=meta
        )

    def _fetch(self, url="https://example.com/start", env=None):
        async def fake_request(endpoint, token, payload, timeout):
            self.requests.append((endpoint, token, payload))
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

        async def fake_download(url, timeout):
            self.downloads.append(url)
            return url, "text/plain", "utf-8", b"direct download text"

        with patch.dict(os.environ, self.ENV if env is None else env, clear=True), patch.object(
            self.web_fetch, "render_request", fake_request
        ), patch.object(self.web_fetch, "download", fake_download), patch.object(
            self.web_fetch, "_renderer", self.renderer
        ):
            return asyncio.run(self.web_fetch.fetch_page(url))

    def test_page_is_rendered_in_the_browser_first(self):
        self._page()
        with self.assertLogs("llm_providers.web_fetch", level="INFO") as logs:
            text = self._fetch()
        lines = text.split("\n")
        self.assertEqual(lines[0], "Page: Scores today")
        self.assertEqual(lines[1], "URL: https://example.com/app")
        self.assertIn("Rendered by JavaScript in the browser.", text)
        self.assertEqual(self.downloads, [])
        endpoint, token, payload = self.requests[0]
        self.assertEqual(
            endpoint, "https://api.cloudflare.com/client/v4/accounts/acct/browser-rendering/content"
        )
        self.assertEqual(token, "token")
        self.assertEqual(payload["url"], "https://example.com/start")
        record = logs.records[-1]
        self.assertEqual(record.getMessage(), "web_fetch_render")
        self.assertEqual(record.browser_ms, 2400)
        self.assertEqual(record.url_host, "example.com")

    def test_own_render_token_wins_over_the_workers_ai_token(self):
        self._page()
        self._fetch(env={**self.ENV, "WEB_FETCH_RENDER_API_TOKEN": "render-token"})
        self.assertEqual(self.requests[0][1], "render-token")

    def test_second_fetch_inside_the_rate_limit_window_waits_for_its_turn(self):
        self._page()
        self._fetch()
        self.now += 4
        self._page()
        text = self._fetch("https://example.com/second")
        self.assertIn("Rendered by JavaScript", text)
        self.assertEqual(self.sleeps, [6.25])
        self.assertEqual(self.downloads, [])
        self.assertEqual(len(self.requests), 2)
        # The slot after the waited one is a full interval later.
        self.assertEqual(self.renderer.ready_at, 1020.25)

    def test_fetch_that_would_wait_too_long_downloads_directly(self):
        self.sleep_moves_clock = False
        for _ in range(2):
            self._page()

        async def fake_request(endpoint, token, payload, timeout):
            self.requests.append(payload["url"])
            return self.answers.pop(0)

        async def fake_download(url, timeout):
            self.downloads.append(url)
            return url, "text/plain", "utf-8", b"direct download text"

        async def three():
            return await asyncio.gather(
                *(self.web_fetch.fetch_page(f"https://example.com/{n}") for n in range(3))
            )

        with patch.dict(os.environ, self.ENV, clear=True), patch.object(
            self.web_fetch, "render_request", fake_request
        ), patch.object(self.web_fetch, "download", fake_download), patch.object(
            self.web_fetch, "_renderer", self.renderer
        ):
            texts = asyncio.run(three())
        # First: at once. Second: waits 10 s. Third: would wait 20 s, over the 12 s budget.
        self.assertEqual(self.requests, ["https://example.com/0", "https://example.com/1"])
        self.assertEqual(self.sleeps, [10.25])
        self.assertEqual(self.downloads, ["https://example.com/2"])
        self.assertIn("direct download text", texts[2])

    def test_waiting_can_be_switched_off(self):
        self._page()
        self._fetch()
        self.now += 4
        text = self._fetch("https://example.com/second", env={**self.ENV, "WEB_FETCH_RENDER_MAX_WAIT_SECONDS": "0"})
        self.assertEqual(text, "URL: https://example.com/second\ndirect download text")
        self.assertEqual(self.sleeps, [])
        self.assertEqual(len(self.requests), 1)

    def test_rate_limit_answer_is_retried_once_after_retry_after(self):
        self._answer(429, {"Retry-After": "10"}, success=False, errors=[{"code": 2001, "message": "Rate limit exceeded"}])
        self._page()
        text = self._fetch()
        self.assertIn("Rendered by JavaScript", text)
        self.assertEqual(self.sleeps, [10.25])
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.downloads, [])

    def test_second_rate_limit_answer_falls_back_to_the_direct_download(self):
        for _ in range(2):
            self._answer(429, {"Retry-After": "5"}, success=False, errors=[{"code": 2001, "message": "Rate limit exceeded"}])
        with self.assertLogs("llm_providers.web_fetch", level="INFO") as logs:
            text = self._fetch()
        self.assertIn("direct download text", text)
        self.assertEqual(logs.records[0].getMessage(), "web_fetch_render_skipped")
        self.assertEqual(logs.records[0].reason, "rate limit")
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(len(self.sleeps), 1)

    def test_long_retry_after_is_not_waited_for(self):
        self._answer(429, {"Retry-After": "30"}, success=False, errors=[{"code": 2001, "message": "Rate limit exceeded"}])
        self.assertIn("direct download text", self._fetch())
        self.assertEqual(self.sleeps, [])
        self.now += 10
        self.assertIn("direct download text", self._fetch("https://example.com/again"))
        self.assertEqual(len(self.requests), 1)
        self.now += 15
        self._page()
        self.assertIn("Rendered by JavaScript", self._fetch("https://example.com/later"))
        self.assertEqual(self.sleeps, [5.25])
        self.assertEqual(len(self.requests), 2)

    def test_used_up_daily_browser_time_holds_until_the_next_utc_day(self):
        self._answer(
            429,
            success=False,
            errors=[{"code": 2001, "message": "Unable to create new browser: code: 429: message: Browser time limit exceeded for today"}],
        )
        with patch.object(self.web_fetch, "_seconds_to_utc_midnight", lambda: 7200.0):
            self.assertIn("direct download text", self._fetch())
        self.assertEqual(self.renderer.hold_reason, "daily browser time used up")
        self.now += 7195
        self._fetch("https://example.com/again")
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.sleeps, [])
        self.now += 10
        self._page()
        self._fetch("https://example.com/tomorrow")
        self.assertEqual(len(self.requests), 2)

    def test_refused_token_is_logged_and_not_retried_for_an_hour(self):
        self._answer(401, success=False, errors=[{"code": 10000, "message": "Authentication error"}])
        with self.assertLogs("llm_providers.web_fetch", level="WARNING") as logs:
            self.assertIn("direct download text", self._fetch())
        self.assertEqual(logs.records[0].getMessage(), "web_fetch_render_denied")
        self.now += 3595
        self._fetch("https://example.com/again")
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.sleeps, [])

    def test_browser_failures_fall_back_to_the_direct_download(self):
        cases = [
            lambda: self._page(status=404),
            lambda: self._page(html="<html><body><script>boot()</script></body></html>"),
            lambda: self._answer(422, success=False, errors=[{"code": 2000, "message": "site issue"}]),
            lambda: self._answer(200, success=True, result=None),
            lambda: self.answers.append((200, {}, b"not json")),
            lambda: self.answers.append((200, {}, b"x" * (self.web_fetch.RENDER_MAX_BYTES + 1))),
            lambda: self.answers.append(asyncio.TimeoutError()),
            lambda: self.answers.append(OSError("connection reset")),
        ]
        for number, prepare in enumerate(cases):
            with self.subTest(case=number):
                self.now += 60
                prepare()
                text = self._fetch(f"https://example.com/{number}")
                self.assertEqual(text, f"URL: https://example.com/{number}\ndirect download text")
        self.assertEqual(len(self.requests), len(cases))
        self.assertEqual(len(self.downloads), len(cases))

    def test_unusable_final_url_keeps_the_requested_one(self):
        self._page(finalUrl="about:blank", title=None)
        lines = self._fetch().split("\n")
        self.assertEqual(lines[0], "Page: ignored")
        self.assertEqual(lines[1], "URL: https://example.com/start")

    def test_refused_addresses_never_reach_the_browser(self):
        for url in ("http://127.0.0.1/", "http://localhost/admin", "https://example.com:8443/", "http://169.254.169.254/"):
            with self.subTest(url=url), self.assertRaises(self.web_fetch.FetchRefused):
                self._fetch(url)
        self.assertEqual(self.requests, [])
        self.assertEqual(self.downloads, [])

    def test_rendering_is_off_without_the_setting_or_credentials(self):
        for env in ({}, {"WEB_FETCH_RENDER": "cloudflare"}, {**self.ENV, "WEB_FETCH_RENDER": "off"}):
            with self.subTest(env=env):
                self.assertIn("direct download text", self._fetch(env=env))
        self.assertEqual(self.requests, [])


class FetchSessionTests(unittest.TestCase):
    def test_limit_cache_and_refusals(self):
        from llm_providers.web_fetch import MAX_FETCHES, FetchRefused, FetchSession

        fetched = []

        async def fake_fetch(url):
            fetched.append(url)
            if "private" in url:
                raise FetchRefused("That address is not on the public internet.")
            if "broken" in url:
                raise RuntimeError("boom")
            return "URL: " + url + "\ntext"

        cache = {}
        session = FetchSession("openrouter", "r1", cache, fetch=fake_fetch)
        run = lambda url: asyncio.run(session.run(url))

        self.assertEqual(run("example.com/a"), "URL: https://example.com/a\ntext")
        self.assertEqual(run(" https://example.com/a "), "URL: https://example.com/a\ntext")
        self.assertEqual(fetched, ["https://example.com/a"])  # second call came from the cache
        self.assertEqual(run(""), "web_fetch needs a url.")
        self.assertEqual(
            run("http://private.example/"), "Could not fetch the page: That address is not on the public internet."
        )
        with self.assertLogs("llm_providers.web_fetch", level="WARNING"):
            self.assertEqual(run("https://broken.example/"), "Could not fetch the page.")
        self.assertEqual(session.calls, MAX_FETCHES)
        self.assertTrue(run("https://example.com/more").startswith("Fetch limit reached"))
        self.assertEqual(session.log_fields(), {"fetch_calls": 3, "fetch_successes": 1})

        # A later model attempt reuses the pages already read.
        later = FetchSession("cloudflare", "r1", cache, fetch=fake_fetch)
        self.assertEqual(asyncio.run(later.run("https://example.com/a")), "URL: https://example.com/a\ntext")
        self.assertEqual(later.calls, 0)


def _tool_call(name, call_id, **arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


@unittest.skipUnless(HAS_PIL, "Pillow is required")
class AgentWebToolsTests(unittest.TestCase):
    def _provider(self, turns, *, search=True, fetch=True):
        from llm_providers.agent import ChatAgentProvider, ModelTurn
        from llm_providers.spend_pause import SpendPause

        class ScriptedProvider(ChatAgentProvider):
            provider_name = "scripted"

            def __init__(self):
                self.pause = SpendPause(self.provider_name)
                self.web_search_enabled = search
                self.web_fetch_enabled = fetch
                self.sent = []

            def is_available(self):
                return True

            def get_client(self):
                return self

            async def summarize_messages(self, serialized_messages, request_id=None):
                return None, None

            async def generate_image(self, prompt, image_parts=None, request_id=None):
                return None, None

            def _model_attempts(self, media_parts):
                return [["model-a"]]

            def _image_part(self, image):
                return {}

            async def _send(self, models, messages, *, tools, temperature, max_tokens):
                self.sent.append({"messages": [dict(m) for m in messages], "tools": tools})
                return turns.pop(0)

        return ScriptedProvider(), ModelTurn

    def test_search_then_fetch_round_trip(self):
        from llm_providers import agent, web_fetch
        from llm_providers.agent import ModelTurn
        from llm_providers.base import TokenUsage

        provider, _ = self._provider(
            [
                ModelTurn(tool_calls=[_tool_call("web_search", "c1", query="python release")]),
                ModelTurn(tool_calls=[_tool_call("web_fetch", "c2", url="https://python.org/news")]),
                ModelTurn(text="3.14 came out in October 2025."),
            ]
        )

        async def fake_search(query, timeout):
            return "1. Python news\nhttps://python.org/news\nRelease notes", [], TokenUsage()

        async def fake_fetch(url):
            return "URL: " + url + "\nPython 3.14 was released on 7 October 2025."

        with patch.object(agent, "backend_search", fake_search), patch.object(web_fetch, "fetch_page", fake_fetch):
            with self.assertLogs("llm_providers.agent", level="INFO") as logs:
                text, _ = asyncio.run(provider.generate_response("latest python?", "PERSONA"))

        self.assertEqual(text, "3.14 came out in October 2025.")
        names = [tool["function"]["name"] for tool in provider.sent[0]["tools"]]
        self.assertEqual(names, ["web_search", "web_fetch"])
        system = provider.sent[0]["messages"][0]["content"]
        self.assertIn("Use web_search before answering", system)
        self.assertIn("Use web_fetch to read a web page", system)
        self.assertEqual(provider.sent[1]["messages"][-1]["content"], "1. Python news\nhttps://python.org/news\nRelease notes")
        self.assertIn("released on 7 October 2025", provider.sent[2]["messages"][-1]["content"])
        done = [r for r in logs.records if r.getMessage() == "provider_agent_completed"][0]
        self.assertEqual((done.search_calls, done.fetch_calls, done.fetch_successes), (1, 1, 1))

    def test_fetch_is_offered_without_a_search_backend(self):
        from llm_providers.agent import ModelTurn

        provider, _ = self._provider([ModelTurn(text="ok")], search=False)
        asyncio.run(provider.generate_response("what does this link say", "PERSONA"))
        self.assertEqual([t["function"]["name"] for t in provider.sent[0]["tools"]], ["web_fetch"])
        system = provider.sent[0]["messages"][0]["content"]
        self.assertIn("Web search is disabled", system)
        self.assertIn("Use web_fetch to read a web page", system)

    def test_plain_completions_get_no_web_tools(self):
        from llm_providers.agent import ModelTurn

        provider, _ = self._provider([ModelTurn(text="summary"), ModelTurn(text="ok")])
        asyncio.run(provider.generate_response("q", "SUMMARY PROMPT", allow_search=False))
        self.assertIsNone(provider.sent[0]["tools"])
        self.assertEqual(provider.sent[0]["messages"][0]["content"], "SUMMARY PROMPT")

        provider, _ = self._provider([ModelTurn(text="ok")], fetch=False)
        asyncio.run(provider.generate_response("q", "PERSONA"))
        self.assertEqual([t["function"]["name"] for t in provider.sent[0]["tools"]], ["web_search"])
        self.assertNotIn("web_fetch", provider.sent[0]["messages"][0]["content"])


if __name__ == "__main__":
    unittest.main()
