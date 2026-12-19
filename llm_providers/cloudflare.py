"""Cloudflare Workers AI provider implementation.

Uses the OpenAI-compatible Chat Completions endpoint over REST, so no extra SDK
is needed. When Cloudflare cannot answer it returns no result, so a provider
chain (LLM_FALLBACK_PROVIDERS) moves on to the next provider. After the free daily
Neuron allocation is used up, Cloudflare is skipped until the 00:00 UTC reset.
"""

import base64
import io
import json
import logging
import os
import re
from typing import Any, Optional, Tuple

from PIL import Image

from .agent import ChatAgentProvider, ModelTurn
from .base import TokenUsage
from .spend_pause import SpendPause
from .web_fetch import fetch_enabled
from .web_search import normalize_tool_calls, search_enabled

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
    # Reported only by models/endpoints with prefix caching; 0 otherwise.
    prompt_details = usage.get("prompt_tokens_details") or {}
    return (
        TokenUsage(
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            cached_input_tokens=int(prompt_details.get("cached_tokens") or 0),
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


class CloudflareProvider(ChatAgentProvider):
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
        self.web_fetch_enabled = fetch_enabled()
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

    # -- ChatAgentProvider hooks ---------------------------------------------

    def _model_attempts(self, media_parts: Optional[list]) -> list[list[str]]:
        # Workers AI takes one model per request; fall back client-side.
        return [[model] for model in self.text_models]

    def _image_part(self, image: Image.Image) -> dict:
        return _image_to_content(image)

    def _failure_log_fields(self, exc: BaseException) -> dict:
        return {
            "status_code": getattr(exc, "status_code", None),
            "error_code": getattr(exc, "error_code", None),
        }

    def _completion_log_fields(self, models: list[str]) -> dict:
        return {"reasoning_effort": self.reasoning_effort if models[0] == QWEN_MODEL else None}

    async def _send(
        self,
        models: list[str],
        messages: list[dict],
        *,
        tools: Optional[list[dict]],
        temperature: float,
        max_tokens: Optional[int],
    ) -> ModelTurn:
        model = models[0]
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_completion_tokens": max_tokens or self.max_completion_tokens,
            **self._model_options(model),
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        response = await self._chat(payload, self.timeout_seconds)
        usage, reasoning_tokens = _usage_from_response(response)
        choices = response.get("choices") or []
        message = (choices[0].get("message") if choices else None) or {}
        return ModelTurn(
            text=_clean_text(message.get("content")),
            tool_calls=normalize_tool_calls(message.get("tool_calls")),
            assistant_content=message.get("content") or "",
            usage=usage,
            model=model,
            reasoning_tokens=reasoning_tokens,
        )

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
