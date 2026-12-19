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


def configured_provider_names() -> list[str]:
    """Return LLM_PROVIDER followed by LLM_FALLBACK_PROVIDERS, without duplicates."""
    names = [os.getenv("LLM_PROVIDER", "gemini")]
    names += os.getenv("LLM_FALLBACK_PROVIDERS", "").split(",")
    ordered: list[str] = []
    for name in names:
        name = name.strip().lower()
        if name and name not in {"none", "off"} and name not in ordered:
            ordered.append(name)
    return ordered


def get_provider() -> Optional[LLMProvider]:
    """
    Get the configured LLM provider based on environment variables.

    LLM_PROVIDER selects the primary provider. LLM_FALLBACK_PROVIDERS optionally
    lists more providers (comma-separated) that are tried in order when the
    previous one returns nothing. Each provider walks its own model list first.

    Returns:
        LLMProvider instance or None if no provider is configured.
    """
    providers = [
        provider
        for provider in (_create_provider(name) for name in configured_provider_names())
        if provider is not None
    ]
    if not providers:
        return None
    if len(providers) == 1:
        return providers[0]

    from .chain import ProviderChain

    return ProviderChain(providers)
