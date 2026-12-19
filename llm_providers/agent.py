"""Shared conversation loop for chat-completions providers (template method).

ChatAgentProvider owns everything that is the same for every OpenAI-style
provider: the spend pause, trying model lists in order, the multi-turn tool loop
(web search, web page fetching and an optional request Toolbox such as Discord
history), feeding
images that tools return back to the model, usage/cost totals and logging.

A provider subclasses it and implements only its transport hooks:

    _model_attempts(media_parts)  which model lists to try, in order
    _send(models, messages, ...)  one chat request, normalized into a ModelTurn
    _image_part(image)            how an image is encoded in a message

and may override the optional hooks (_user_content, _accepts_images,
_note_failure, _failure_log_fields, _completion_log_fields, _web_search).
"""

import asyncio
import json
import logging
from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

from PIL import Image

from logging_utils import context_log_fields, text_log_fields, token_usage_log_fields

from .base import LLMProvider, TokenUsage, Toolbox, ToolResult
from .spend_pause import SpendPause
from .web_fetch import WEB_FETCH_TOOL, FetchSession
from .web_search import (
    WEB_SEARCH_TOOL,
    SearchSession,
    backend_search,
    max_tool_rounds,
    system_instructions,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

TOOL_IMAGES_NOTE = (
    "Images returned by your view_media call (from Discord, not sent by the user in "
    "this message). Look at them to answer."
)


@dataclass
class ModelTurn:
    """One chat-completion reply, normalized across providers."""

    text: Optional[str] = None
    tool_calls: list[dict] = field(default_factory=list)  # OpenAI-style dicts
    assistant_content: str = ""  # echoed back alongside tool calls
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: Optional[str] = None
    cost_usd: Optional[float] = None
    generation_id: Optional[str] = None
    reasoning_tokens: int = 0


@dataclass
class ConversationResult:
    """Totals for one model attempt (all of its tool rounds)."""

    text: Optional[str]
    usage: TokenUsage
    model: Optional[str]
    cost_usd: Optional[float]


class ToolRunner:
    """Runs one request's tool calls: web search, web fetch and an optional Toolbox."""

    def __init__(
        self,
        search: Optional[SearchSession],
        toolbox: Optional[Toolbox],
        *,
        images: bool,
        fetch: Optional[FetchSession] = None,
    ):
        self.search = search
        self.fetch = fetch
        self.toolbox = toolbox
        self.images = images

    @property
    def definitions(self) -> list[dict]:
        tools = [WEB_SEARCH_TOOL] if self.search else []
        if self.fetch is not None:
            tools.append(WEB_FETCH_TOOL)
        if self.toolbox is not None:
            tools.extend(self.toolbox.definitions(images=self.images))
        return tools

    def system_prompt(self, context_string: str) -> str:
        """Context with the search and toolbox instructions before its Discord data.

        Built once per model attempt; every tool round re-sends it unchanged, so a
        later round can reuse the provider's prompt cache from the first.
        """
        cache = self.search.cache if self.search else {}
        toolbox_text = self.toolbox.instructions(images=self.images) if self.toolbox is not None else ""
        return system_instructions(
            context_string,
            self.search is not None,
            cache,
            toolbox_text,
            allow_fetch=self.fetch is not None,
        )

    async def run(self, tool_calls: list[dict]) -> tuple[list[dict], list]:
        """Run the calls; return role=tool messages and any images to show the model."""
        messages: list[dict] = []
        images: list = []
        for call in tool_calls:
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except ValueError:
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            result = await self._run_one(name, arguments)
            messages.append(
                {"role": "tool", "tool_call_id": call.get("id", ""), "content": result.text}
            )
            images.extend(result.images)
        return messages, images

    async def _run_one(self, name: str, arguments: dict) -> ToolResult:
        if name == "web_search" and self.search is not None:
            query = str(arguments.get("query") or "").strip()
            return ToolResult(await self.search.run_search(query))
        if name == "web_fetch" and self.fetch is not None:
            return ToolResult(await self.fetch.run(str(arguments.get("url") or "")))
        if self.toolbox is not None and self.toolbox.handles(name):
            if name == "view_media" and not self.images:
                return ToolResult("This model cannot view images.")
            return await self.toolbox.run(name, arguments)
        return ToolResult(f"Unknown tool {name!r}.")

    def log_fields(self) -> dict:
        fields: dict[str, Any] = {}
        if self.search is not None:
            fields.update(self.search.log_fields())
        if self.fetch is not None:
            fields.update(self.fetch.log_fields())
        if self.toolbox is not None:
            fields.update(self.toolbox.log_fields())
        return fields


class ChatAgentProvider(LLMProvider):
    """Template for providers built on OpenAI-style chat completions + function tools."""

    supports_tools = True

    # Set by subclasses in __init__.
    timeout_seconds: float = 55.0
    web_search_enabled: bool = False
    web_fetch_enabled: bool = False
    default_temperature: float = 0.9
    pause: SpendPause

    # -- required hooks -----------------------------------------------------

    @abstractmethod
    def _model_attempts(self, media_parts: Optional[list]) -> list[list[str]]:
        """Model lists to try in order. Each list is one request; a provider may
        route within it (OpenRouter sends the whole list as server-side fallback)."""

    @abstractmethod
    async def _send(
        self,
        models: list[str],
        messages: list[dict],
        *,
        tools: Optional[list[dict]],
        temperature: float,
        max_tokens: Optional[int],
    ) -> ModelTurn:
        """Send one chat request and normalize the reply."""

    @abstractmethod
    def _image_part(self, image: Image.Image) -> dict:
        """Encode an image as a message content part."""

    # -- optional hooks -----------------------------------------------------

    def _user_content(self, question: str, media_parts: Optional[list]) -> object:
        """The first user message: the question plus any media."""
        if not media_parts:
            return question
        content: list[object] = [{"type": "text", "text": question}]
        content.extend(
            self._image_part(part) for part in media_parts if isinstance(part, Image.Image)
        )
        return content

    def _accepts_images(self, models: list[str]) -> bool:
        """Whether these models can be shown images that tools return."""
        return self.supports_media_type("image/jpeg")

    def _note_failure(self, exc: BaseException, request_id: Optional[str]) -> bool:
        """React to a failed attempt (e.g. pause on a spend limit). True stops
        trying this provider's remaining model lists."""
        return False

    def _failure_log_fields(self, exc: BaseException) -> dict:
        return {"status_code": getattr(exc, "status_code", None)}

    def _completion_log_fields(self, models: list[str]) -> dict:
        return {}

    async def _web_search(self, query: str, request_id: Optional[str]):
        return await backend_search(query, self.timeout_seconds)

    # -- shared behaviour ---------------------------------------------------

    def _skip_for_pause(self, request_id: Optional[str]) -> bool:
        if not self.pause.active():
            return False
        logger.info(
            "provider_skipped_spend_limit",
            extra={
                "request_id": request_id,
                "provider": self.provider_name,
                "paused_until": self.pause.until.isoformat() if self.pause.until else None,
            },
        )
        return True

    async def generate_response(
        self,
        question: str,
        context_string: str,
        media_parts: Optional[list] = None,
        request_id: Optional[str] = None,
        *,
        toolbox: Optional[Toolbox] = None,
        allow_search: Optional[bool] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[Optional[str], TokenUsage]:
        if not self.is_available() or self._skip_for_pause(request_id):
            return None, TokenUsage()
        attempts = [models for models in self._model_attempts(media_parts) if models]
        if not attempts:
            logger.error(
                "provider_models_missing",
                extra={
                    "request_id": request_id,
                    "provider": self.provider_name,
                    "operation": "generate_response",
                    "media_parts": len(media_parts or []),
                },
            )
            return None, TokenUsage()

        search_allowed = self.web_search_enabled if allow_search is None else allow_search
        # Summaries and other plain completions (allow_search=False) get no web tools.
        fetch_allowed = self.web_fetch_enabled and allow_search is not False
        # Evidence found and pages read by one model attempt are reused by the next.
        search_cache: dict = {}
        fetch_cache: dict = {}
        for attempt, models in enumerate(attempts, 1):
            logger.info(
                "provider_model_attempt",
                extra={
                    "request_id": request_id,
                    "provider": self.provider_name,
                    "models": models,
                    "model": models[0] if len(models) == 1 else None,
                    "operation": "generate_response",
                    "model_attempt": attempt,
                    "model_count": len(attempts),
                    "media_parts": len(media_parts or []),
                    "tools_offered": toolbox is not None,
                    **text_log_fields("question", question),
                    **context_log_fields(context_string),
                },
            )
            try:
                result = await self._converse(
                    models,
                    question,
                    context_string,
                    media_parts,
                    request_id,
                    search=search_allowed,
                    search_cache=search_cache,
                    fetch_cache=fetch_cache if fetch_allowed else None,
                    toolbox=toolbox,
                    temperature=self.default_temperature if temperature is None else temperature,
                    max_tokens=max_tokens,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "provider_model_timeout",
                    extra={"request_id": request_id, "provider": self.provider_name, "models": models},
                )
                continue
            except Exception as exc:
                logger.error(
                    "provider_model_failed",
                    extra={
                        "request_id": request_id,
                        "provider": self.provider_name,
                        "models": models,
                        **self._failure_log_fields(exc),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc)[:300],
                    },
                )
                if self._note_failure(exc, request_id):
                    break
                continue

            usage_fields: dict[str, object] = token_usage_log_fields(result.usage)
            usage_fields["cached_input_tokens"] = result.usage.cached_input_tokens
            if result.cost_usd is not None:
                usage_fields["cost_usd"] = result.cost_usd
            log_extra = {
                "request_id": request_id,
                "provider": self.provider_name,
                "model": result.model,
                **usage_fields,
            }
            logger.info("provider_model_token_usage", extra=log_extra)
            if result.text:
                logger.info("provider_model_succeeded", extra=log_extra)
                return result.text, result.usage
            logger.warning(
                "provider_model_missing_response_text",
                extra={"request_id": request_id, "provider": self.provider_name, "model": result.model},
            )

        logger.error(
            "provider_all_models_failed",
            extra={
                "request_id": request_id,
                "provider": self.provider_name,
                "model_count": len(attempts),
                **text_log_fields("question", question),
            },
        )
        return None, TokenUsage()

    async def _converse(
        self,
        models: list[str],
        question: str,
        context_string: str,
        media_parts: Optional[list],
        request_id: Optional[str],
        *,
        search: bool,
        search_cache: dict,
        toolbox: Optional[Toolbox],
        fetch_cache: Optional[dict] = None,
        temperature: float,
        max_tokens: Optional[int],
    ) -> ConversationResult:
        """One model attempt: ask, run requested tools, ask again, until an answer."""
        search_session = (
            SearchSession(self._web_search, self.provider_name, request_id, search_cache)
            if search
            else None
        )
        fetch_session = (
            FetchSession(self.provider_name, request_id, fetch_cache)
            if fetch_cache is not None
            else None
        )
        runner = ToolRunner(
            search_session, toolbox, images=self._accepts_images(models), fetch=fetch_session
        )
        tools = runner.definitions
        if tools:
            system = runner.system_prompt(context_string)
        else:
            # Plain completions (summaries) get the instruction text untouched.
            system = context_string
        messages: list[dict] = [
            {"role": "system", "content": system},
            {"role": "user", "content": self._user_content(question, media_parts)},
        ]

        usage = TokenUsage()
        cost: Optional[float] = None
        reasoning_tokens = 0
        cached_by_round: list[int] = []
        generation_ids: list[str] = []
        model: Optional[str] = None
        text: Optional[str] = None
        rounds = max_tool_rounds()
        rounds_used = 0
        for round_number in range(rounds):
            offer_tools = bool(tools) and round_number < rounds - 1
            turn = await self._send(
                models,
                messages,
                tools=tools if offer_tools else None,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            rounds_used += 1
            usage.input_tokens += turn.usage.input_tokens
            usage.output_tokens += turn.usage.output_tokens
            usage.cached_input_tokens += turn.usage.cached_input_tokens
            cached_by_round.append(turn.usage.cached_input_tokens)
            reasoning_tokens += turn.reasoning_tokens
            if turn.cost_usd is not None:
                cost = (cost or 0.0) + turn.cost_usd
            if turn.generation_id:
                generation_ids.append(turn.generation_id)
            model = turn.model or model

            if not turn.tool_calls or not offer_tools:
                text = turn.text
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": turn.assistant_content or "",
                    "tool_calls": turn.tool_calls,
                }
            )
            tool_messages, images = await runner.run(turn.tool_calls)
            messages.extend(tool_messages)
            if images:
                # Tool results are text-only in chat APIs, so images follow as a
                # user message the model sees before its next turn.
                messages.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": TOOL_IMAGES_NOTE},
                            *(self._image_part(image) for image in images),
                        ],
                    }
                )

        logger.info(
            "provider_agent_completed",
            extra={
                "request_id": request_id,
                "provider": self.provider_name,
                "model": model,
                "rounds": rounds_used,
                "generation_ids": generation_ids,
                "cost_usd": cost,
                "reasoning_tokens": reasoning_tokens,
                # Prompt-cache hits: the total, and per round (round two onwards
                # should reuse round one's prefix).
                "cached_input_tokens": usage.cached_input_tokens,
                "cached_tokens_by_round": cached_by_round,
                **self._completion_log_fields(models),
                **runner.log_fields(),
            },
        )
        return ConversationResult(text=text, usage=usage, model=model, cost_usd=cost)
