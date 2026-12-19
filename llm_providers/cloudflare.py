"""Cloudflare Workers AI provider implementation.

Uses the OpenAI-compatible Chat Completions endpoint over REST, so no extra SDK
is needed. When Cloudflare cannot answer it returns no result, so a provider
chain (LLM_FALLBACK_PROVIDERS) moves on to the next provider. After the free daily
Neuron allocation is used up, Cloudflare is skipped until the 00:00 UTC reset.
"""

import asyncio
import base64
import io
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional, Tuple

from PIL import Image

from logging_utils import context_log_fields, text_log_fields, token_usage_log_fields

from .base import LLMProvider, TokenUsage
from .spend_pause import SpendPause
from .web_search import (
    MAX_TOOL_ROUNDS,
    WEB_SEARCH_TOOL,
    SearchSession,
    mistral_hosted_search,
    normalize_tool_calls,
    search_enabled,
    system_instructions,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

QWEN_MODEL = "@cf/qwen/qwen3.8-27b"
GEMMA_MODEL = "@cf/google/gemma-4-26b-a4b-it"
# Owner-approved Workers AI models (2026-12-19). Do not add models without owner authorization.
ALLOWED_CLOUDFLARE_MODELS = frozenset({QWEN_MODEL, GEMMA_MODEL})
DEFAULT_CLOUDFLARE_TEXT_MODELS = [QWEN_MODEL, GEMMA_MODEL]
DEFAULT_CLOUDFLARE_SUMMARY_MODEL = GEMMA_MODEL
QWEN_REASONING_EFFORTS = ("low", "medium", "xhigh")
API_BASE_URL = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class CloudflareAPIError(RuntimeError):
    """A failed Workers AI request."""

    def __init__(self, status_code: int, message: str, error_code: Any = None):
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(message)

    @property
    def is_daily_limit(self) -> bool:
        """Whether the account's daily Neuron allocation is used up."""
        text = str(self).lower()
        return str(self.error_code) == "4006" or "neuron" in text or (
            "daily" in text and ("allocation" in text or "limit" in text)
        )


def _parse_model_list(raw_value: Optional[str], default_models: list[str]) -> list[str]:
    if not raw_value:
        return list(default_models)
    return [model.strip() for model in raw_value.split(",") if model.strip()]


def _restrict_models(models: list[str], default_models: list[str], setting: str) -> list[str]:
    selected: list[str] = []
    for model in models:
        if model not in ALLOWED_CLOUDFLARE_MODELS:
            logger.warning(
                "provider_model_not_allowed",
                extra={"provider": "cloudflare", "model": model, "setting": setting},
            )
        elif model not in selected:
            selected.append(model)
    return selected or list(default_models)


def _image_to_content(image: Image.Image) -> dict:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}


def _build_user_content(question: str, media_parts: Optional[list]) -> object:
    if not media_parts:
        return question
    content: list[dict] = [{"type": "text", "text": question}]
    for part in media_parts:
        if isinstance(part, Image.Image):
            content.append(_image_to_content(part))
    return content


def _clean_text(content: object) -> Optional[str]:
    if isinstance(content, list):
        content = "\n".join(
            str(chunk.get("text", ""))
            for chunk in content
            if isinstance(chunk, dict) and chunk.get("type") == "text"
        )
    if not isinstance(content, str):
        return None
    cleaned = _THINK_BLOCK.sub("", content).strip()
    return cleaned or None


def _usage_from_response(response: dict) -> tuple[TokenUsage, int]:
    usage = response.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return (
        TokenUsage(
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
        ),
        int(details.get("reasoning_tokens") or 0),
    )


def _error_from_body(status_code: int, body: object) -> CloudflareAPIError:
    message, code = f"HTTP {status_code}", None
    if isinstance(body, dict):
        errors = body.get("errors")
        error = body.get("error")
        if isinstance(errors, list) and errors and isinstance(errors[0], dict):
            message = str(errors[0].get("message") or message)
            code = errors[0].get("code")
        elif isinstance(error, dict):
            message = str(error.get("message") or message)
            code = error.get("code")
        elif isinstance(error, str):
            message = error
    elif isinstance(body, str) and body.strip():
        message = body.strip()[:500]
    return CloudflareAPIError(status_code, message, code)


class CloudflareProvider(LLMProvider):
    """Cloudflare Workers AI provider (Qwen 3.8 27B by default)."""

    provider_name = "cloudflare"

    def __init__(
        self,
        api_token: str,
        account_id: Optional[str] = None,
        text_models: Optional[list[str]] = None,
        summary_model: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ):
        self.api_token = api_token
        self.account_id = (
            account_id if account_id is not None else os.getenv("CLOUDFLARE_ACCOUNT_ID", "")
        ).strip()
        self.text_models = _restrict_models(
            text_models
            or _parse_model_list(os.getenv("CLOUDFLARE_TEXT_MODELS"), DEFAULT_CLOUDFLARE_TEXT_MODELS),
            DEFAULT_CLOUDFLARE_TEXT_MODELS,
            "CLOUDFLARE_TEXT_MODELS",
        )
        self.summary_model = _restrict_models(
            [summary_model or os.getenv("CLOUDFLARE_SUMMARY_MODEL", DEFAULT_CLOUDFLARE_SUMMARY_MODEL)],
            [DEFAULT_CLOUDFLARE_SUMMARY_MODEL],
            "CLOUDFLARE_SUMMARY_MODEL",
        )[0]
        effort = (reasoning_effort or os.getenv("CLOUDFLARE_REASONING_EFFORT", "low")).strip().lower()
        if effort not in QWEN_REASONING_EFFORTS:
            logger.warning(
                "provider_reasoning_effort_invalid",
                extra={"provider": "cloudflare", "reasoning_effort": effort},
            )
            effort = "low"
        self.reasoning_effort = effort
        self.timeout_seconds = timeout_seconds or float(
            os.getenv("CLOUDFLARE_TIMEOUT_SECONDS", "45")
        )
        self.max_completion_tokens = int(os.getenv("CLOUDFLARE_MAX_COMPLETION_TOKENS", "2048"))
        self.web_search_enabled = search_enabled("CLOUDFLARE_WEB_SEARCH_ENABLE")
        self.pause = SpendPause(self.provider_name)

    # -- availability -----------------------------------------------------

    def is_available(self) -> bool:
        return bool(self.api_token) and bool(self.account_id)

    def get_client(self):
        return self if self.is_available() else None

    def _note_failure(self, exc: BaseException, request_id: Optional[str]) -> bool:
        """Pause Cloudflare until the daily reset when its allocation is used up."""
        if isinstance(exc, CloudflareAPIError) and exc.is_daily_limit:
            self.pause.pause(None, "daily_neuron_allocation", request_id)
            return True
        return False

    # -- HTTP -------------------------------------------------------------

    async def _post_json(self, path: str, payload: dict, timeout: float) -> dict:
        import aiohttp

        url = API_BASE_URL.format(account_id=self.account_id) + path
        headers = {"Authorization": f"Bearer {self.api_token}"}
        client_timeout = aiohttp.ClientTimeout(total=timeout)
        async with aiohttp.ClientSession(timeout=client_timeout) as session:
            async with session.post(url, json=payload, headers=headers) as response:
                text = await response.text()
                try:
                    body: object = json.loads(text) if text else {}
                except ValueError:
                    body = text
                if response.status >= 400 or not isinstance(body, dict):
                    raise _error_from_body(response.status, body)
                if body.get("success") is False:
                    raise _error_from_body(response.status, body)
                return body.get("result", body) if "choices" not in body else body

    async def _chat(self, payload: dict, timeout: float) -> dict:
        return await self._post_json("/chat/completions", payload, timeout)

    def _model_options(self, model: str) -> dict:
        if model == QWEN_MODEL:
            return {"reasoning_effort": self.reasoning_effort}
        if model == GEMMA_MODEL:
            return {"chat_template_kwargs": {"enable_thinking": False}}
        return {}

    async def _web_search(self, query: str, request_id: Optional[str]) -> tuple[str, list[str], TokenUsage]:
        return await mistral_hosted_search(query, self.timeout_seconds)

    # -- generation -------------------------------------------------------

    async def _run_model(
        self,
        model: str,
        question: str,
        context_string: str,
        media_parts: Optional[list],
        request_id: Optional[str],
        allow_search: bool,
        search_cache: dict,
    ) -> Tuple[Optional[str], TokenUsage]:
        usage = TokenUsage()
        reasoning_tokens = 0
        session = SearchSession(self._web_search, self.provider_name, request_id, search_cache)
        messages: list[dict] = [
            {
                "role": "system",
                "content": system_instructions(
                    context_string, allow_search, search_cache,
                    datetime.now(timezone.utc).date().isoformat(),
                ),
            },
            {"role": "user", "content": _build_user_content(question, media_parts)},
        ]

        text: Optional[str] = None
        for round_number in range(MAX_TOOL_ROUNDS):
            offer_tools = allow_search and round_number < MAX_TOOL_ROUNDS - 1
            payload = {
                "model": model,
                "messages": messages,
                "temperature": 0.9,
                "max_completion_tokens": self.max_completion_tokens,
                **self._model_options(model),
            }
            if offer_tools:
                payload["tools"] = [WEB_SEARCH_TOOL]
                payload["tool_choice"] = "auto"
            response = await self._chat(payload, self.timeout_seconds)
            round_usage, round_reasoning = _usage_from_response(response)
            usage.input_tokens += round_usage.input_tokens
            usage.output_tokens += round_usage.output_tokens
            reasoning_tokens += round_reasoning

            choices = response.get("choices") or []
            message = (choices[0].get("message") if choices else None) or {}
            tool_calls = normalize_tool_calls(message.get("tool_calls"))
            if not tool_calls or not offer_tools:
                text = _clean_text(message.get("content"))
                break
            messages.append(
                {"role": "assistant", "content": message.get("content") or "", "tool_calls": tool_calls}
            )
            messages.extend(await session.tool_messages(tool_calls))

        logger.info(
            "provider_agent_completed",
            extra={
                "request_id": request_id,
                "provider": self.provider_name,
                "model": model,
                "reasoning_effort": self.reasoning_effort if model == QWEN_MODEL else None,
                "reasoning_tokens": reasoning_tokens,
                **session.log_fields(),
            },
        )
        return text, usage

    async def generate_response(
        self,
        question: str,
        context_string: str,
        media_parts: Optional[list] = None,
        request_id: Optional[str] = None,
        *,
        allow_search: Optional[bool] = None,
    ) -> Tuple[Optional[str], TokenUsage]:
        search_allowed = self.web_search_enabled if allow_search is None else allow_search
        if self.pause.active():
            logger.info(
                "provider_skipped_spend_limit",
                extra={
                    "request_id": request_id,
                    "provider": self.provider_name,
                    "paused_until": self.pause.until.isoformat() if self.pause.until else None,
                },
            )
            return None, TokenUsage()
        if not self.is_available():
            return None, TokenUsage()

        search_cache: dict = {}
        for attempt, model in enumerate(self.text_models, 1):
            logger.info(
                "provider_model_attempt",
                extra={
                    "request_id": request_id,
                    "provider": self.provider_name,
                    "model": model,
                    "operation": "generate_response",
                    "model_attempt": attempt,
                    "model_count": len(self.text_models),
                    "media_parts": len(media_parts or []),
                    **text_log_fields("question", question),
                    **context_log_fields(context_string),
                },
            )
            try:
                text, usage = await self._run_model(
                    model, question, context_string, media_parts, request_id,
                    search_allowed, search_cache,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "provider_model_timeout",
                    extra={"request_id": request_id, "provider": self.provider_name, "model": model},
                )
                continue
            except Exception as exc:
                logger.error(
                    "provider_model_failed",
                    extra={
                        "request_id": request_id,
                        "provider": self.provider_name,
                        "model": model,
                        "status_code": getattr(exc, "status_code", None),
                        "error_code": getattr(exc, "error_code", None),
                        "error_type": type(exc).__name__,
                        "error_message": str(exc)[:300],
                    },
                )
                if self._note_failure(exc, request_id):
                    break
                continue

            logger.info(
                "provider_model_token_usage",
                extra={
                    "request_id": request_id,
                    "provider": self.provider_name,
                    "model": model,
                    **token_usage_log_fields(usage),
                },
            )
            if text:
                logger.info(
                    "provider_model_succeeded",
                    extra={"request_id": request_id, "provider": self.provider_name, "model": model},
                )
                return text, usage
            logger.warning(
                "provider_model_missing_response_text",
                extra={"request_id": request_id, "provider": self.provider_name, "model": model},
            )

        logger.error(
            "provider_all_models_failed",
            extra={
                "request_id": request_id,
                "provider": self.provider_name,
                "model_count": len(self.text_models),
                **text_log_fields("question", question),
            },
        )
        return None, TokenUsage()

    async def summarize_messages(
        self, serialized_messages: str, request_id: Optional[str] = None
    ) -> Tuple[Optional[str], TokenUsage]:
        if not self.is_available() or self.pause.active():
            return None, TokenUsage()
        payload = {
            "model": self.summary_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are summarizing a Discord channel's recent conversation for an assistant. "
                        "Compress only. Do not speculate. Keep it to 1-2 sentences, focusing on the main "
                        "topics, decisions, or questions. Include notable entities or links if critical."
                    ),
                },
                {
                    "role": "user",
                    "content": "Summarize the following messages in at most 2 sentences."
                    "\n\nMessages:\n" + serialized_messages,
                },
            ],
            "temperature": 0.2,
            "max_completion_tokens": 160,
            **self._model_options(self.summary_model),
        }
        try:
            response = await self._chat(payload, min(self.timeout_seconds, 8.0))
            choices = response.get("choices") or []
            message = (choices[0].get("message") if choices else None) or {}
            usage, _reasoning = _usage_from_response(response)
            text = _clean_text(message.get("content"))
            if text:
                return text, usage
        except Exception as exc:
            logger.warning(
                "provider_summarize_messages_failed",
                extra={
                    "request_id": request_id,
                    "provider": self.provider_name,
                    "model": self.summary_model,
                    "status_code": getattr(exc, "status_code", None),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc)[:300],
                },
            )
            self._note_failure(exc, request_id)
        return None, TokenUsage()

    async def generate_image(
        self,
        prompt: str,
        image_parts: Optional[list] = None,
        request_id: Optional[str] = None,
    ) -> Tuple[Optional[str], Optional[bytes]]:
        # Image generation is not configured for Cloudflare; a provider chain routes
        # /imagine to the first provider that supports it.
        return None, None
