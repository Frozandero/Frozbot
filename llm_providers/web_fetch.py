"""web_fetch tool: download one public web page and hand the model its text.

Discord users steer which URLs get fetched from the bot's host, so every hop is
checked before it is requested:

    - http/https on the default port only, no user:password@ part
    - IPv4 only, and the address must be on the public internet: loopback,
      private, link-local, shared (CGNAT) and reserved ranges are refused, both
      for IP literals and for what a host name resolves to. The check is in the
      connector's resolver, so the address that was checked is the one used.
    - redirects are followed by hand (MAX_REDIRECTS), each one checked again
    - text content types only, a byte cap on the download and a total timeout

The page is reduced to its main text (trafilatura when installed, a plain tag
stripper otherwise) and cut to WEB_FETCH_MAX_CHARS.

With WEB_FETCH_RENDER=cloudflare the page is first loaded in a headless browser
on Cloudflare's network (Browser Run "content" quick action), so pages that
build their content with JavaScript are readable. The browser runs at
Cloudflare, never on this host, and the URL still has to pass check_url. The
direct download above is the fallback whenever the browser is out of its
daily allowance, refused or fails. A fetch that meets the request-rate limit
waits for its turn in the browser (WEB_FETCH_RENDER_MAX_WAIT_SECONDS in total,
one retry after a 429) and only then falls back.
"""

import asyncio
import datetime
import ipaddress
import json
import logging
import os
import re
import socket
import time
import warnings
from html.parser import HTMLParser
from typing import Awaitable, Callable, Optional
from urllib.parse import urljoin, urlsplit

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

MAX_FETCHES = 3
MAX_REDIRECTS = 4
MAX_BYTES = 2_000_000
DEFAULT_MAX_CHARS = 6000
DEFAULT_TIMEOUT_SECONDS = 12.0
DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; web_fetch/1.0)"
# Browser rendering (Cloudflare Browser Run). The Workers Free plan allows one
# quick action every 10 seconds and 10 minutes of browser time per UTC day.
RENDER_API = "https://api.cloudflare.com/client/v4/accounts/{account_id}/browser-rendering/content"
DEFAULT_RENDER_INTERVAL_SECONDS = 10.0
DEFAULT_RENDER_TIMEOUT_SECONDS = 20.0
RENDER_NAVIGATION_TIMEOUT_MS = 10000
RENDER_MAX_BYTES = 8_000_000
RENDER_DENIED_HOLD_SECONDS = 3600.0
# A fetch that meets the request-rate limit waits this long in total for its
# turn in the browser before it uses the direct download instead.
DEFAULT_RENDER_MAX_WAIT_SECONDS = 12.0
RENDER_ATTEMPTS = 2
REDIRECT_STATUSES = (301, 302, 303, 307, 308)
HTML_TYPES = ("text/html", "application/xhtml+xml")
OTHER_TEXT_TYPES = (
    "application/json",
    "application/xml",
    "application/rss+xml",
    "application/atom+xml",
)

WEB_FETCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_fetch",
        "description": "Read a public web page (http/https URL) as plain text.",
        "parameters": {
            "type": "object",
            "properties": {"url": {"type": "string", "description": "The page URL."}},
            "required": ["url"],
        },
    },
}


class FetchRefused(Exception):
    """The page was not fetched; the message is written for the model."""


def fetch_enabled() -> bool:
    """WEB_FETCH_ENABLE (default true)."""
    return os.getenv("WEB_FETCH_ENABLE", "true").lower() == "true"


def _env_number(name: str, default: float, low: float, high: float) -> float:
    try:
        return max(low, min(high, float(os.getenv(name, "") or default)))
    except ValueError:
        return default


def max_chars() -> int:
    return int(_env_number("WEB_FETCH_MAX_CHARS", DEFAULT_MAX_CHARS, 500, 40000))


def is_public_address(address: str) -> bool:
    """Whether an IPv4 address is on the public internet."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return ip.version == 4 and ip.is_global and not ip.is_multicast


def check_url(url: str) -> str:
    """Return the host of a URL that may be requested; raise FetchRefused otherwise."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise FetchRefused("That is not a valid URL.") from None
    if parts.scheme not in ("http", "https"):
        raise FetchRefused("Only http and https URLs can be fetched.")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host or parts.username is not None or parts.password is not None:
        raise FetchRefused("That is not a valid URL.")
    if port is not None and port != (443 if parts.scheme == "https" else 80):
        raise FetchRefused("Only the default web ports can be fetched.")
    literal = None
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        # Decimal, hex and short IPv4 forms ("2130706433", "0x7f.1", "127.1") are
        # read as addresses by the socket layer without touching the resolver.
        try:
            literal = ipaddress.ip_address(socket.inet_aton(host))
        except (OSError, UnicodeError):
            pass
    if literal is not None and not is_public_address(str(literal)):
        raise FetchRefused("That address is not on the public internet.")
    if literal is None and (host == "localhost" or "." not in host):
        raise FetchRefused("That address is not on the public internet.")
    return host


def _public_resolver():
    """A resolver that only hands public IPv4 addresses to the connector."""
    from aiohttp.abc import AbstractResolver
    from aiohttp.resolver import ThreadedResolver

    class PublicResolver(AbstractResolver):
        def __init__(self) -> None:
            self.inner = ThreadedResolver()
            self.refused = False

        async def resolve(self, host, port=0, family=socket.AF_INET):
            found = await self.inner.resolve(host, port, socket.AF_INET)
            public = [entry for entry in found if is_public_address(entry["host"])]
            if not public:
                self.refused = True
                raise OSError("address is not on the public internet")
            return public

        async def close(self) -> None:
            await self.inner.close()

    return PublicResolver()


async def download(url: str, timeout: float) -> tuple[str, str, Optional[str], bytes]:
    """GET a page, following checked redirects.

    Returns (final_url, content_type, charset, body); the body is capped at
    MAX_BYTES. Raises FetchRefused with a reason the model can read.
    """
    import aiohttp

    resolver = _public_resolver()
    connector = aiohttp.TCPConnector(
        resolver=resolver, family=socket.AF_INET, use_dns_cache=False, limit=2
    )
    headers = {
        "User-Agent": os.getenv("WEB_FETCH_USER_AGENT") or DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
        "Accept-Language": "en-US,en;q=0.8",
    }
    try:
        async with aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=timeout),
            cookie_jar=aiohttp.DummyCookieJar(),
            trust_env=False,
            headers=headers,
        ) as session:
            for _ in range(MAX_REDIRECTS + 1):
                check_url(url)
                async with session.get(url, allow_redirects=False) as response:
                    if response.status in REDIRECT_STATUSES:
                        location = response.headers.get("Location")
                        if not location:
                            raise FetchRefused("The site sent a redirect without a target.")
                        url = urljoin(url, location)
                        continue
                    if response.status != 200:
                        raise FetchRefused(f"The site answered HTTP {response.status}.")
                    content_type = (response.content_type or "").lower()
                    if not (content_type.startswith("text/") or content_type in HTML_TYPES + OTHER_TEXT_TYPES):
                        raise FetchRefused(f"Not a text page (content type {content_type or 'unknown'}).")
                    chunks: list[bytes] = []
                    size = 0
                    async for chunk in response.content.iter_chunked(65536):
                        chunks.append(chunk)
                        size += len(chunk)
                        if size >= MAX_BYTES:
                            break
                    return url, content_type, response.charset, b"".join(chunks)[:MAX_BYTES]
            raise FetchRefused("Too many redirects.")
    except asyncio.TimeoutError:
        raise FetchRefused("The site took too long to answer.") from None
    except aiohttp.ClientError as exc:
        if resolver.refused:
            raise FetchRefused("That address is not on the public internet.") from None
        raise FetchRefused(f"The page could not be loaded ({type(exc).__name__}).") from None


class _TextOnly(HTMLParser):
    """Fallback extraction: visible text without scripts, styles or page chrome."""

    SKIP = {"script", "style", "noscript", "svg", "template", "head", "nav", "footer", "form", "iframe"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "blockquote", "pre"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skipping += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skipping:
            self.skipping -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skipping:
            self.parts.append(data)


def _tidy(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _html_title(html: str) -> str:
    match = re.search(r"<title[^>]*>(.*?)</title>", html[:200000], re.IGNORECASE | re.DOTALL)
    if not match:
        return ""
    parser = _TextOnly()
    parser.feed(match.group(1))
    return " ".join("".join(parser.parts).split())[:200]


def extract_text(body: bytes, content_type: str, charset: Optional[str], url: str) -> tuple[str, str]:
    """Return (title, text) for a downloaded page."""
    try:
        decoded = body.decode(charset or "utf-8", errors="replace")
    except LookupError:
        decoded = body.decode("utf-8", errors="replace")
    return text_from_markup(decoded, content_type, url)


def text_from_markup(decoded: str, content_type: str, url: str) -> tuple[str, str]:
    """Return (title, text) for page source that is already a string."""
    if content_type not in HTML_TYPES and "<html" not in decoded[:2000].lower():
        return "", _tidy(decoded)
    title = _html_title(decoded)
    text = ""
    try:
        with warnings.catch_warnings():
            # urllib3 warns about optional SOCKS support when trafilatura loads it.
            warnings.simplefilter("ignore")
            import trafilatura

        text = trafilatura.extract(
            decoded, url=url, include_comments=False, include_tables=True, favor_recall=True
        ) or ""
    except ImportError:
        pass
    except Exception as exc:  # a parser failure must not lose the page
        logger.warning("web_fetch_extract_failed", extra={"error_type": type(exc).__name__})
    if len(text) < 200:
        parser = _TextOnly()
        try:
            parser.feed(decoded)
            fallback = _tidy("".join(parser.parts))
        except Exception:
            fallback = ""
        if len(fallback) > len(text):
            text = fallback
    return title, _tidy(text)


class RenderUnavailable(Exception):
    """The browser did not produce the page; the message is a reason for the log."""


def render_backend() -> str:
    """WEB_FETCH_RENDER: "cloudflare" or "off" (default)."""
    value = os.getenv("WEB_FETCH_RENDER", "off").strip().lower()
    return value if value == "cloudflare" else "off"


def _seconds_to_utc_midnight() -> float:
    now = datetime.datetime.now(datetime.timezone.utc)
    tomorrow = (now + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return (tomorrow - now).total_seconds()


async def render_request(endpoint: str, token: str, payload: dict, timeout: float) -> tuple[int, dict, bytes]:
    """POST one quick action; returns (status, headers, body capped at RENDER_MAX_BYTES + 1)."""
    import aiohttp

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=timeout), cookie_jar=aiohttp.DummyCookieJar()
    ) as session:
        async with session.post(
            endpoint, json=payload, headers={"Authorization": "Bearer " + token}
        ) as response:
            chunks: list[bytes] = []
            size = 0
            async for chunk in response.content.iter_chunked(65536):
                chunks.append(chunk)
                size += len(chunk)
                if size > RENDER_MAX_BYTES:
                    break
            return response.status, dict(response.headers), b"".join(chunks)


class _RateLimited(Exception):
    """The browser API answered 429 for its request rate; `delay` is in seconds."""

    def __init__(self, delay: float):
        super().__init__("rate limit")
        self.delay = delay


class BrowserRenderer:
    """Loads pages in Cloudflare's headless browser, within the plan's limits.

    `ready_at` is the earliest moment (time.monotonic) the next request may be
    sent: one request per WEB_FETCH_RENDER_INTERVAL_SECONDS, longer after a 429,
    until the next UTC day once the daily browser time is used up, and an hour
    when the token is refused.

    A fetch that meets the request-rate limit waits for its turn and tries the
    browser (again), as long as its waiting stays within
    WEB_FETCH_RENDER_MAX_WAIT_SECONDS. The other holds are not waited for.
    """

    RATE_LIMIT = "rate limit"
    # Sent a moment after the slot opens, so the request is not early by jitter.
    SLOT_MARGIN_SECONDS = 0.25

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        self.clock = clock
        self.sleep = sleep
        self.ready_at = 0.0
        self.hold_reason = self.RATE_LIMIT

    def hold(self, seconds: float, reason: str) -> None:
        until = self.clock() + seconds
        if until > self.ready_at:
            self.ready_at = until
            self.hold_reason = reason

    async def _take_slot(self, interval: float, wait_budget: float) -> float:
        """Wait for this request's turn; returns the seconds waited."""
        wait = self.ready_at - self.clock()
        if wait <= 0:
            wait = 0.0
        elif self.hold_reason != self.RATE_LIMIT:
            raise RenderUnavailable(self.hold_reason)
        elif wait + self.SLOT_MARGIN_SECONDS > wait_budget:
            raise RenderUnavailable(self.RATE_LIMIT)
        else:
            wait += self.SLOT_MARGIN_SECONDS
        # Reserved before waiting or sending, so fetches that arrive meanwhile
        # queue behind this one (or go to the direct download).
        self.ready_at = self.clock() + wait + interval
        self.hold_reason = self.RATE_LIMIT
        if wait:
            await self.sleep(wait)
            if self.hold_reason != self.RATE_LIMIT:
                raise RenderUnavailable(self.hold_reason)
        return wait

    async def render(self, url: str) -> tuple[str, str, str, dict]:
        """Return (title, final_url, html, log_fields) or raise RenderUnavailable."""
        token = os.getenv("WEB_FETCH_RENDER_API_TOKEN") or os.getenv("CLOUDFLARE_API_TOKEN") or ""
        account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID") or ""
        if not token or not account_id:
            raise RenderUnavailable("no Cloudflare credentials")
        interval = _env_number(
            "WEB_FETCH_RENDER_INTERVAL_SECONDS", DEFAULT_RENDER_INTERVAL_SECONDS, 0, 3600
        )
        budget = _env_number(
            "WEB_FETCH_RENDER_MAX_WAIT_SECONDS", DEFAULT_RENDER_MAX_WAIT_SECONDS, 0, 120
        )
        timeout = _env_number("WEB_FETCH_RENDER_TIMEOUT_SECONDS", DEFAULT_RENDER_TIMEOUT_SECONDS, 5, 60)
        endpoint = RENDER_API.format(account_id=account_id)
        waited = 0.0
        for attempt in range(RENDER_ATTEMPTS):
            waited += await self._take_slot(interval, budget - waited)
            try:
                title, final_url, html, fields = await self._request(endpoint, token, url, timeout)
            except _RateLimited as limited:
                self.hold(max(interval, limited.delay), self.RATE_LIMIT)
                if attempt + 1 == RENDER_ATTEMPTS:
                    raise RenderUnavailable(self.RATE_LIMIT) from None
                continue
            return title, final_url, html, {**fields, "waited_ms": int(waited * 1000)}
        raise RenderUnavailable(self.RATE_LIMIT)

    async def _request(self, endpoint: str, token: str, url: str, timeout: float) -> tuple[str, str, str, dict]:
        payload = {
            "url": url,
            "gotoOptions": {"waitUntil": "networkidle2", "timeout": RENDER_NAVIGATION_TIMEOUT_MS},
            # A page that never goes idle is still returned as far as it got.
            "bestAttempt": True,
            "rejectResourceTypes": ["image", "media", "font"],
        }
        try:
            status, headers, body = await render_request(endpoint, token, payload, timeout)
        except asyncio.TimeoutError:
            raise RenderUnavailable("browser timeout") from None
        except Exception as exc:
            raise RenderUnavailable(f"browser request failed ({type(exc).__name__})") from None
        lowered = {str(key).lower(): value for key, value in headers.items()}
        if len(body) > RENDER_MAX_BYTES:
            raise RenderUnavailable("rendered page too large")
        try:
            data = json.loads(body)
        except ValueError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        if status == 429:
            message = " ".join(
                str(error.get("message", "")) for error in data.get("errors") or [] if isinstance(error, dict)
            ).lower()
            if "today" in message or "time limit" in message:
                self.hold(_seconds_to_utc_midnight(), "daily browser time used up")
                raise RenderUnavailable("daily browser time used up")
            retry_after = str(lowered.get("retry-after", "")).strip()
            raise _RateLimited(float(retry_after) if retry_after.isdigit() else 0.0)
        if status in (401, 403):
            self.hold(RENDER_DENIED_HOLD_SECONDS, "token refused")
            logger.warning("web_fetch_render_denied", extra={"status": status})
            raise RenderUnavailable("token refused")
        html = data.get("result")
        if status != 200 or not data.get("success") or not isinstance(html, str):
            raise RenderUnavailable(f"browser API answered HTTP {status}")
        meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
        page_status = meta.get("status")
        if isinstance(page_status, int) and page_status >= 400:
            raise RenderUnavailable(f"the site answered HTTP {page_status}")
        final_url = meta.get("finalUrl") if isinstance(meta.get("finalUrl"), str) else ""
        if not final_url.startswith(("http://", "https://")):
            final_url = url
        title = meta.get("title") if isinstance(meta.get("title"), str) else ""
        try:
            # Sent as a decimal, e.g. "1138.537109375".
            browser_ms = int(float(lowered.get("x-browser-ms-used", "")))
        except (TypeError, ValueError):
            browser_ms = None
        return " ".join(title.split())[:200], final_url, html, {"browser_ms": browser_ms}


_renderer = BrowserRenderer()


def _format_page(title: str, final_url: str, text: str) -> str:
    limit = max_chars()
    lines = []
    if title:
        lines.append("Page: " + title)
    lines.append("URL: " + final_url)
    lines.append(text[:limit])
    if len(text) > limit:
        lines.append(f"[Cut off: the first {limit:,} of {len(text):,} characters.]")
    return "\n".join(lines)


async def _rendered_page(url: str) -> Optional[str]:
    """The page as the browser renders it, or None when the direct download should run."""
    host = urlsplit(url).hostname
    started = time.monotonic()
    try:
        title, final_url, html, fields = await _renderer.render(url)
        found_title, text = await asyncio.to_thread(text_from_markup, html, "text/html", final_url)
        if not text:
            raise RenderUnavailable("no readable text")
    except RenderUnavailable as exc:
        logger.info("web_fetch_render_skipped", extra={"url_host": host, "reason": str(exc)})
        return None
    logger.info(
        "web_fetch_render",
        extra={
            **fields,
            "url_host": host,
            "text_chars": len(text),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        },
    )
    return _format_page(title or found_title, final_url, text)


async def fetch_page(url: str) -> str:
    """Fetch one page and return the text shown to the model."""
    check_url(url)
    if render_backend() == "cloudflare":
        rendered = await _rendered_page(url)
        if rendered is not None:
            return rendered
    timeout = _env_number("WEB_FETCH_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS, 2, 60)
    final_url, content_type, charset, body = await download(url, timeout)
    title, text = await asyncio.to_thread(extract_text, body, content_type, charset, final_url)
    if not text:
        raise FetchRefused("The page has no readable text (it may need JavaScript or a login).")
    return _format_page(title, final_url, text)


FetchFunction = Callable[[str], Awaitable[str]]


class FetchSession:
    """Executes web_fetch tool calls for one request."""

    def __init__(
        self,
        provider_name: str,
        request_id: Optional[str],
        cache: Optional[dict] = None,
        fetch: Optional[FetchFunction] = None,
    ):
        self.provider_name = provider_name
        self.request_id = request_id
        # url -> page text; shared between a request's model attempts.
        self.cache = cache if cache is not None else {}
        self.fetch = fetch or fetch_page
        self.calls = 0
        self.successes = 0

    async def run(self, url: str) -> str:
        url = url.strip()
        if not url:
            return "web_fetch needs a url."
        if "://" not in url:
            url = "https://" + url
        if url in self.cache:
            return self.cache[url]
        if self.calls >= MAX_FETCHES:
            return "Fetch limit reached. Answer from what you already have."
        self.calls += 1
        started = time.monotonic()
        fields = {
            "request_id": self.request_id,
            "provider": self.provider_name,
            "url_host": urlsplit(url).hostname if "://" in url else None,
        }
        try:
            text = await self.fetch(url)
        except FetchRefused as exc:
            logger.info("web_fetch_refused", extra={**fields, "reason": str(exc)})
            return f"Could not fetch the page: {exc}"
        except Exception as exc:
            logger.warning(
                "web_fetch_failed",
                extra={**fields, "error_type": type(exc).__name__, "error_message": str(exc)[:300]},
            )
            return "Could not fetch the page."
        self.successes += 1
        self.cache[url] = text
        logger.info(
            "web_fetch",
            extra={
                **fields,
                "result_chars": len(text),
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            },
        )
        return text

    def log_fields(self) -> dict:
        return {"fetch_calls": self.calls, "fetch_successes": self.successes}
