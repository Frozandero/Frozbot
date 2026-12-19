"""LLM Provider system for Frozbot."""

import logging
import os
from dataclasses import dataclass
from typing import Callable, Optional

from .base import LLMProvider, TokenUsage

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


@dataclass(frozen=True)
class ProviderRegistration:
    """Configuration needed to instantiate an LLM provider."""

    name: str
    api_key_env: str
    factory: Callable[[str], LLMProvider]


def _create_gemini_provider(api_key: str) -> LLMProvider:
    from .gemini import GeminiProvider

    return GeminiProvider(api_key)


def _create_mistral_provider(api_key: str) -> LLMProvider:
    from .mistral import MistralProvider

    return MistralProvider(api_key)


def _create_xai_provider(api_key: str) -> LLMProvider:
    from .xai import XAIProvider

    return XAIProvider(api_key)


def _create_cloudflare_provider(api_key: str) -> LLMProvider:
    from .cloudflare import CloudflareProvider

    return CloudflareProvider(api_key)


def _create_openrouter_provider(api_key: str) -> LLMProvider:
    from .openrouter import OpenRouterProvider

    return OpenRouterProvider(api_key)


PROVIDER_REGISTRY: dict[str, ProviderRegistration] = {
    "gemini": ProviderRegistration(
        name="gemini",
        api_key_env="GEMINI_API_KEY",
        factory=_create_gemini_provider,
    ),
    "mistral": ProviderRegistration(
        name="mistral",
        api_key_env="MISTRAL_API_KEY",
        factory=_create_mistral_provider,
    ),
    "xai": ProviderRegistration(
        name="xai",
        api_key_env="XAI_API_KEY",
        factory=_create_xai_provider,
    ),
    "openrouter": ProviderRegistration(
        name="openrouter",
        api_key_env="OPENROUTER_API_KEY",
        factory=_create_openrouter_provider,
    ),
    "cloudflare": ProviderRegistration(
        name="cloudflare",
        api_key_env="CLOUDFLARE_API_TOKEN",
        factory=_create_cloudflare_provider,
    ),
}


def available_provider_names() -> tuple[str, ...]:
    """Return configured provider names."""
    return tuple(PROVIDER_REGISTRY)


def _create_provider(provider_name: str) -> Optional[LLMProvider]:
    """Instantiate one registered provider, or None when unknown or unconfigured."""
    registration = PROVIDER_REGISTRY.get(provider_name)
    if registration is None:
        supported = ", ".join(available_provider_names())
        logger.error(
            "llm_provider_unknown",
            extra={"provider": provider_name, "supported_providers": supported},
        )
        return None

    api_key = os.getenv(registration.api_key_env)
    if not api_key:
        logger.error(
            "llm_provider_api_key_missing",
            extra={
                "provider": provider_name,
                "api_key_env": registration.api_key_env,
            },
        )
        return None

    return registration.factory(api_key)


def _parse_provider_names(*raw_values: str) -> list[str]:
    ordered: list[str] = []
    for raw in raw_values:
        for name in raw.split(","):
            name = name.strip().lower()
            if name and name not in {"none", "off"} and name not in ordered:
                ordered.append(name)
    return ordered


def configured_provider_names() -> list[str]:
    """Return LLM_PROVIDER followed by LLM_FALLBACK_PROVIDERS, without duplicates."""
    return _parse_provider_names(
        os.getenv("LLM_PROVIDER", "gemini"), os.getenv("LLM_FALLBACK_PROVIDERS", "")
    )


def configured_summary_provider_names() -> Optional[list[str]]:
    """Return LLM_SUMMARY_PROVIDERS, or None to summarize with the chat order."""
    raw = os.getenv("LLM_SUMMARY_PROVIDERS", "")
    return _parse_provider_names(raw) if raw.strip() else None


def get_provider() -> Optional[LLMProvider]:
    """
    Get the configured LLM provider based on environment variables.

    LLM_PROVIDER selects the primary provider. LLM_FALLBACK_PROVIDERS optionally
    lists more providers (comma-separated) that are tried in order when the
    previous one returns nothing. LLM_SUMMARY_PROVIDERS optionally gives channel
    summaries their own order. Each provider walks its own model list first.

    Returns:
        LLMProvider instance or None if no provider is configured.
    """
    instances: dict[str, Optional[LLMProvider]] = {}

    def resolve(names: list[str]) -> list[LLMProvider]:
        resolved = []
        for name in names:
            if name not in instances:
                instances[name] = _create_provider(name)
            if instances[name] is not None:
                resolved.append(instances[name])
        return resolved

    providers = resolve(configured_provider_names())
    summary_names = configured_summary_provider_names()
    summary_providers = resolve(summary_names) if summary_names is not None else None
    if not providers:
        return None
    if len(providers) == 1 and summary_providers is None:
        return providers[0]

    from .chain import ProviderChain

    return ProviderChain(providers, summary_providers=summary_providers)
