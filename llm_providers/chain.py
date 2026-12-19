"""Provider fallback chain.

Wraps several configured providers and tries them in order. Each provider still
walks its own configured model list first, so the full order is: every model of
the first provider, then every model of the next provider, and so on.
"""

import logging
from typing import Optional, Tuple

from PIL import Image

from .base import BinaryMediaPart, LLMProvider, TokenUsage, Toolbox

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


def tool_kwargs(provider: LLMProvider, toolbox: Optional[Toolbox]) -> dict:
    """generate_response kwargs: the toolbox only for providers that take one."""
    if toolbox is not None and getattr(provider, "supports_tools", False):
        return {"toolbox": toolbox}
    return {}


def every_provider_supports_tools(provider: Optional[LLMProvider]) -> bool:
    """True when every provider a request may fall back to accepts a toolbox.

    Ask prompts leave fetchable context out only then; a provider without tools
    would otherwise answer from the short prompt with no way to read more.
    """
    if provider is None:
        return False
    members = getattr(provider, "providers", None) or [provider]
    return all(getattr(member, "supports_tools", False) for member in members)


def _media_types(media_parts: Optional[list]) -> list[str]:
    types = []
    for part in media_parts or []:
        if isinstance(part, BinaryMediaPart):
            types.append(part.mime_type)
        elif isinstance(part, Image.Image):
            types.append("image/png")
    return types


class ProviderChain(LLMProvider):
    """Try providers in order until one returns a result."""

    # Accepts a toolbox and hands it to the providers that support tools.
    supports_tools = True

    def __init__(
        self,
        providers: list[LLMProvider],
        summary_providers: Optional[list[LLMProvider]] = None,
    ):
        if not providers:
            raise ValueError("ProviderChain needs at least one provider")
        self.providers = providers
        # Channel summaries may use their own order (LLM_SUMMARY_PROVIDERS).
        self.summary_providers = summary_providers if summary_providers is not None else providers
        self.provider_name = "+".join(p.provider_name for p in providers)

    def is_available(self) -> bool:
        return any(provider.is_available() for provider in self.providers)

    def get_client(self):
        for provider in self.providers:
            client = provider.get_client()
            if client:
                return client
        return None

    def supports_media_type(self, mime_type: str) -> bool:
        return any(provider.supports_media_type(mime_type) for provider in self.providers)

    def supports_image_generation(self) -> bool:
        return any(provider.supports_image_generation() for provider in self.providers)

    def _log_fallback(self, provider: LLMProvider, next_provider: LLMProvider, operation: str, request_id, reason: str):
        logger.warning(
            "provider_fallback_used",
            extra={
                "request_id": request_id,
                "provider": provider.provider_name,
                "fallback_provider": next_provider.provider_name,
                "operation": operation,
                "reason": reason,
            },
        )

    async def generate_response(
        self,
        question: str,
        context_string: str,
        media_parts: Optional[list] = None,
        request_id: Optional[str] = None,
        *,
        toolbox: Optional[Toolbox] = None,
    ) -> Tuple[Optional[str], TokenUsage]:
        media_types = _media_types(media_parts)
        candidates = [
            p for p in self.providers
            if p.is_available() and all(p.supports_media_type(t) for t in media_types)
        ]
        for index, provider in enumerate(candidates):
            try:
                text, usage = await provider.generate_response(
                    question,
                    context_string,
                    media_parts,
                    request_id=request_id,
                    **tool_kwargs(provider, toolbox),
                )
            except Exception as exc:
                logger.error(
                    "provider_chain_step_failed",
                    extra={
                        "request_id": request_id,
                        "provider": provider.provider_name,
                        "operation": "generate_response",
                        "error_type": type(exc).__name__,
                    },
                )
                text, usage = None, TokenUsage()
            if text:
                return text, usage
            if index + 1 < len(candidates):
                self._log_fallback(provider, candidates[index + 1], "generate_response", request_id, "no_response")
        return None, TokenUsage()

    async def summarize_messages(
        self, serialized_messages: str, request_id: Optional[str] = None
    ) -> Tuple[Optional[str], TokenUsage]:
        candidates = [p for p in self.summary_providers if p.is_available()]
        for index, provider in enumerate(candidates):
            try:
                summary, usage = await provider.summarize_messages(
                    serialized_messages, request_id=request_id
                )
            except Exception as exc:
                logger.warning(
                    "provider_chain_step_failed",
                    extra={
                        "request_id": request_id,
                        "provider": provider.provider_name,
                        "operation": "summarize_messages",
                        "error_type": type(exc).__name__,
                    },
                )
                summary, usage = None, TokenUsage()
            if summary:
                return summary, usage
            if index + 1 < len(candidates):
                self._log_fallback(provider, candidates[index + 1], "summarize_messages", request_id, "no_summary")
        return None, TokenUsage()

    async def generate_image(
        self,
        prompt: str,
        image_parts: Optional[list] = None,
        request_id: Optional[str] = None,
    ) -> tuple[Optional[str], Optional[bytes]]:
        candidates = [p for p in self.providers if p.supports_image_generation()]
        for index, provider in enumerate(candidates):
            try:
                text, image = await provider.generate_image(prompt, image_parts, request_id=request_id)
            except Exception as exc:
                logger.error(
                    "provider_chain_step_failed",
                    extra={
                        "request_id": request_id,
                        "provider": provider.provider_name,
                        "operation": "generate_image",
                        "error_type": type(exc).__name__,
                    },
                )
                text, image = None, None
            if image:
                return text, image
            if index + 1 < len(candidates):
                self._log_fallback(provider, candidates[index + 1], "generate_image", request_id, "no_image")
        return None, None
