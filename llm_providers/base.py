"""Base LLM Provider interface for Frozbot.

Every provider implements LLMProvider. Providers that speak OpenAI-style chat
completions build on llm_providers.agent.ChatAgentProvider, which supplies the
shared conversation loop (tools, model fallback, spend pause, logging) and asks
each provider only for its transport hooks. Providers with their own SDK loop
(Mistral) implement the same interface their own way.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Tuple, runtime_checkable


@dataclass
class TokenUsage:
    """Token usage information from an LLM request."""

    input_tokens: int = 0
    output_tokens: int = 0
    # Part of input_tokens the provider served from its prompt cache, where the
    # API reports it (OpenRouter, Cloudflare); 0 when unknown.
    cached_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """Total tokens used (input + output)."""
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class BinaryMediaPart:
    """Validated non-image media passed to multimodal providers."""

    data: bytes
    mime_type: str
    filename: Optional[str] = None


@dataclass
class ToolResult:
    """What a tool hands back to the model: text, plus images for it to look at."""

    text: str
    images: list = field(default_factory=list)


@runtime_checkable
class Toolbox(Protocol):
    """Request-scoped tools (such as Discord history) a provider can offer its model.

    Defined here so providers depend only on this shape, not on Discord code;
    discord_tools.DiscordToolbox is the implementation.
    """

    def definitions(self, *, images: bool) -> list[dict[str, Any]]:
        """OpenAI-style function definitions; images=False drops image tools."""
        ...

    def instructions(self, *, images: bool) -> str:
        """System-prompt text explaining when to use the tools."""
        ...

    def handles(self, name: str) -> bool:
        ...

    async def run(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        ...

    def log_fields(self) -> dict[str, Any]:
        ...


class LLMProvider(ABC):
    """Base class for LLM providers."""

    provider_name = "unknown"
    # Whether generate_response accepts a Toolbox (multi-turn context fetching).
    supports_tools = False

    def supports_image_generation(self) -> bool:
        """Return whether this provider can generate images in the current config."""
        return False

    def supports_media_type(self, mime_type: str) -> bool:
        """Return whether this provider accepts the given input media type."""
        return mime_type.lower().startswith("image/")

    @abstractmethod
    async def generate_response(
        self,
        question: str,
        context_string: str,
        media_parts: Optional[list] = None,
        request_id: Optional[str] = None,
        *,
        toolbox: Optional[Toolbox] = None,
    ) -> Tuple[Optional[str], TokenUsage]:
        """
        Generate a response from the LLM.

        Args:
            question: The user's question/prompt
            context_string: System context/instructions
            media_parts: Optional list of media (images, etc.)
            request_id: Optional queue/request identifier for logs
            toolbox: Optional request-scoped tools; providers with
                supports_tools = False ignore it

        Returns:
            Tuple of (response_text, token_usage) where response_text may be None if generation failed
        """
        pass

    @abstractmethod
    async def summarize_messages(
        self, serialized_messages: str, request_id: Optional[str] = None
    ) -> Tuple[Optional[str], TokenUsage]:
        """
        Summarize a set of messages.

        Args:
            serialized_messages: Serialized message history
            request_id: Optional queue/request identifier for logs

        Returns:
            Tuple of (summary_text, token_usage) where summary_text may be None if summarization failed
        """
        pass

    @abstractmethod
    async def generate_image(
        self,
        prompt: str,
        image_parts: Optional[list] = None,
        request_id: Optional[str] = None,
    ) -> tuple[Optional[str], Optional[bytes]]:
        """
        Generate an image (and optional descriptive text).

        Args:
            prompt: Prompt text for image generation
            image_parts: Optional list of PIL Images as references
            request_id: Optional queue/request identifier for logs

        Returns:
            (description_text, image_bytes_png) where either may be None on failure
        """
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if the provider is available/configured.

        Returns:
            True if provider is available, False otherwise
        """
        pass

    @abstractmethod
    def get_client(self):
        """
        Get the underlying client object (for compatibility with existing code).

        Returns:
            Provider-specific client object or None
        """
        pass
