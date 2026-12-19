"""Lazy-loaded Mistral SDK tools with request-local callback state."""

from contextvars import ContextVar
from typing import Awaitable, Callable, Optional

from mistralai import agents

# Set for a single SDK session, inherited by its tasks, and reset in finally.
search_callback: ContextVar[Optional[Callable[[str], Awaitable[str]]]] = ContextVar(
    "mistral_search_callback", default=None
)


@agents.tool(model_access="direct")
async def web_search(query: str) -> str:
    """Search the web for current facts. Use a focused query without private Discord context."""
    callback = search_callback.get()
    if callback is None:
        return "Search unavailable. Say you cannot verify current information."
    return await callback(query)


usage_callback: ContextVar[Optional[Callable[[object], None]]] = ContextVar(
    "mistral_usage_callback", default=None
)


class UsageHook(agents.Hook):
    async def post_llm_call(self, ctx, invocation):
        callback = usage_callback.get()
        if callback is not None:
            callback(invocation)


# Request-scoped Toolbox (discord_tools.DiscordToolbox) for the Discord tools.
toolbox_var: ContextVar[Optional[object]] = ContextVar("mistral_toolbox", default=None)


async def _run_toolbox(name: str, **arguments) -> str:
    toolbox = toolbox_var.get()
    if toolbox is None:
        return "Discord tools are unavailable for this request."
    result = await toolbox.run(name, arguments)  # type: ignore[attr-defined]
    # Mistral tools return text only; images (view_media) are not offered here.
    return result.text


@agents.tool(model_access="direct")
async def read_messages(before: str = "", around: str = "", count: int = 10) -> str:
    """Read older messages in this Discord channel, or the conversation around a labelled message. before/around take a #n label from the context; leave both empty to read the messages just before the oldest one shown. Returns labelled messages, oldest first."""
    return await _run_toolbox(
        "read_messages", before=before or None, around=around or None, count=count
    )


@agents.tool(model_access="direct")
async def search_messages(
    query: str = "",
    user: str = "",
    has: str = "",
    mentions: str = "",
    pinned: bool = False,
    limit: int = 10,
    offset: int = 0,
) -> str:
    """Search this Discord channel's whole history; give at least one of: words in query, an author in user (name, @username or id), has (image, video, file, link or embed), mentions (a user the message mentions), pinned=true. Returns labelled matches, newest first, with the total; limit 1-25, offset skips matches for the next page."""
    return await _run_toolbox(
        "search_messages",
        query=query,
        user=user or None,
        has=has or None,
        mentions=mentions or None,
        pinned=pinned,
        limit=limit,
        offset=offset,
    )


@agents.tool(model_access="direct")
async def user_messages(user: str, count: int = 5) -> str:
    """Show a server member's profile and their newest messages in this channel. user is a name, @username, mention or id."""
    return await _run_toolbox("user_messages", user=user, count=count)


DISCORD_TEXT_TOOLS = [read_messages, search_messages, user_messages]
