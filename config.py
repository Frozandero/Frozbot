"""Configuration and global state for Frozbot."""

import os
import datetime
import asyncio
import itertools
from typing import Dict, Any, Optional

from dotenv import load_dotenv
import discord

from settings_file import apply_settings_file

# Load environment variables. .env (and the process environment) win; the
# optional frozbot.toml settings file only fills in variables that are unset.
load_dotenv()
SETTINGS_FILE = apply_settings_file()

# ============================================================================
# ENVIRONMENT VARIABLES
# ============================================================================

# Required tokens and IDs
TOKEN: Optional[str] = os.getenv("DISCORD_BOT_TOKEN")
OWNER_ID: int = int(os.getenv("OWNER_ID", "0"))
GUILD_ID_ENV: Optional[str] = os.getenv("DISCORD_GUILD_ID")

# Guild objects for dev server commands
GUILD_ID_IF_PRESENT: Optional[discord.Object] = (
    discord.Object(id=int(os.getenv("DEV_SERVER_ID", "0")))
    if os.getenv("DEV_SERVER_ID")
    else None
)

IS_DEV_SERVER_COMMAND: Optional[discord.Object] = (
    discord.Object(id=int(os.getenv("DEV_SERVER_ID", "0")))
    if os.getenv("DEV_SERVER_ID")
    else None
)

# LLM Provider Configuration
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").lower()
LLM_FALLBACK_PROVIDERS: str = os.getenv("LLM_FALLBACK_PROVIDERS", "").lower()
ELEVENLABS_API_KEY: Optional[str] = os.getenv("ELEVENLABS_API_KEY")

# Feature toggles
CENSOR_MESSAGES: bool = os.getenv("CENSOR_MESSAGES", "false").lower() == "true"
IMAGINE_ENABLE: bool = os.getenv("IMAGINE_ENABLE", "true").lower() == "true"
ASK_ENABLE: bool = os.getenv("ASK_ENABLE", "true").lower() == "true"
REQUIRE_EXPLICIT_MENTION: bool = (
    os.getenv("REQUIRE_EXPLICIT_MENTION", "false").lower() == "true"
)

# Overall ask/retry deadline, including agent tool calls and model fallbacks.
ASK_REQUEST_TIMEOUT_SECONDS: float = max(1.0, float(os.getenv("ASK_REQUEST_TIMEOUT_SECONDS", "180")))

# Rate limiting settings
CONFIG_DEPRECATION_WARNINGS: list[str] = []


def _read_cooldown_seconds(
    seconds_env: str,
    deprecated_minutes_env: str,
    default_seconds: int,
) -> int:
    """Read cooldown seconds with deprecated minute-based env compatibility."""
    seconds_value = os.getenv(seconds_env)
    minutes_value = os.getenv(deprecated_minutes_env)

    if seconds_value is not None and seconds_value.strip():
        if minutes_value is not None and minutes_value.strip():
            CONFIG_DEPRECATION_WARNINGS.append(
                f"{deprecated_minutes_env} is deprecated and ignored because {seconds_env} is set. "
                f"Use {seconds_env} only."
            )
        return max(0, int(seconds_value))

    if minutes_value is not None and minutes_value.strip():
        converted_seconds = max(0, int(minutes_value) * 60)
        CONFIG_DEPRECATION_WARNINGS.append(
            f"{deprecated_minutes_env} is deprecated. Converted {minutes_value} minute(s) "
            f"to {converted_seconds} seconds. Use {seconds_env} instead."
        )
        return converted_seconds

    return default_seconds


ASK_COMMAND_COOLDOWN_SECONDS: int = _read_cooldown_seconds(
    "ASK_COMMAND_COOLDOWN_SECONDS",
    "ASK_COMMAND_COOLDOWN_MINUTES",
    30 * 60,
)
IMAGINE_COMMAND_COOLDOWN_SECONDS: int = _read_cooldown_seconds(
    "IMAGINE_COMMAND_COOLDOWN_SECONDS",
    "IMAGINE_COMMAND_COOLDOWN_MINUTES",
    15 * 60,
)
# Backward-compatible aliases for older imports. New code should use seconds.
ASK_COMMAND_COOLDOWN_MINUTES: int = ASK_COMMAND_COOLDOWN_SECONDS // 60
IMAGINE_COMMAND_COOLDOWN_MINUTES: int = IMAGINE_COMMAND_COOLDOWN_SECONDS // 60
RETRY_BUTTON_EXPIRE_MINUTES: int = int(os.getenv("RETRY_BUTTON_EXPIRE_MINUTES", "5"))
RETRY_BUTTON_TTL_MINUTES: int = 60

# Message history settings
MESSAGE_HISTORY_LIMIT: int = int(os.getenv("MESSAGE_HISTORY_LIMIT", "5"))
MESSAGE_HISTORY_SEARCH_DEPTH: int = int(
    os.getenv("MESSAGE_HISTORY_SEARCH_DEPTH", "10000")
)

# Channel context and summary settings
CHANNEL_CONTEXT_LAST: int = int(os.getenv("CHANNEL_CONTEXT_LAST", "10"))
CHANNEL_CONTEXT_INCLUDE_BOT_MESSAGES: bool = (
    os.getenv("CHANNEL_CONTEXT_INCLUDE_BOT_MESSAGES", "false").lower() == "true"
)
CHANNEL_SUMMARY_DEPTH: int = int(os.getenv("CHANNEL_SUMMARY_DEPTH", "50"))
CHANNEL_SUMMARY_ENABLE: bool = (
    os.getenv("CHANNEL_SUMMARY_ENABLE", "true").lower() == "true"
)
CHANNEL_SUMMARY_TTL_MIN: int = int(os.getenv("CHANNEL_SUMMARY_TTL_MIN", "360"))
# Ask-style prompts reuse a cached summary until more than this many messages
# arrive (capped at CHANNEL_CONTEXT_LAST, which is sent raw alongside it).
CHANNEL_SUMMARY_REFRESH_MESSAGES: int = int(
    os.getenv("CHANNEL_SUMMARY_REFRESH_MESSAGES", "10")
)

# Queue settings
REQUEST_DELAY_SECONDS: int = int(os.getenv("REQUEST_DELAY_SECONDS", "2"))
MAX_CONCURRENT_REQUESTS: int = max(
    1, int(os.getenv("MAX_CONCURRENT_REQUESTS", "1"))
)
MAX_STORED_QUESTIONS: int = 5

# Image input validation
MAX_IMAGE_ATTACHMENT_BYTES: int = int(
    os.getenv("MAX_IMAGE_ATTACHMENT_BYTES", str(8 * 1024 * 1024))
)
MAX_IMAGE_PIXELS: int = int(os.getenv("MAX_IMAGE_PIXELS", "16000000"))
# Most images taken from a replied-to message (attachments, GIF/image embeds,
# forwards) and from the question's own embeds when the bot is mentioned.
REPLY_MEDIA_MAX_IMAGES: int = int(os.getenv("REPLY_MEDIA_MAX_IMAGES", "4"))
# Discord attaches link previews to a message a moment after it is sent; when a
# mention contains a link with no preview yet, wait up to this long for one.
LINK_EMBED_WAIT_SECONDS: float = float(os.getenv("LINK_EMBED_WAIT_SECONDS", "3"))
# Images sent to models are downscaled to this many pixels on the longest side
# (vision models bill by resolution; 1024 keeps screenshot text readable).
# 0 disables downscaling.
MAX_IMAGE_INPUT_SIDE: int = int(os.getenv("MAX_IMAGE_INPUT_SIDE", "1024"))

# Multi-turn Discord tools (discord_tools.py): the model may view a labelled
# message's images, read older history, search the channel and look up members.
# TOOLS_MAX_ROUNDS (model calls per request, read by llm_providers) defaults to 5.
TOOLS_DISCORD_ENABLE: bool = os.getenv("TOOLS_DISCORD_ENABLE", "true").lower() == "true"
TOOLS_MAX_CALLS: int = int(os.getenv("TOOLS_MAX_CALLS", "8"))
TOOLS_MAX_IMAGES: int = int(os.getenv("TOOLS_MAX_IMAGES", "4"))
TOOLS_READ_MAX_MESSAGES: int = int(os.getenv("TOOLS_READ_MAX_MESSAGES", "20"))
TOOLS_SEARCH_SCAN_MESSAGES: int = int(os.getenv("TOOLS_SEARCH_SCAN_MESSAGES", "500"))
# With the tools on, prompts carry only what the tools cannot fetch plus this many
# of the newest channel messages (the bot's own replies included); member profiles,
# per-user recent messages and older history are left to the tools.
TOOLS_CONTEXT_MESSAGES: int = int(os.getenv("TOOLS_CONTEXT_MESSAGES", "6"))
ALLOWED_IMAGE_FORMATS: str = os.getenv("ALLOWED_IMAGE_FORMATS", "JPEG,PNG,WEBP,GIF")
MAX_AUDIO_ATTACHMENT_BYTES: int = int(
    os.getenv("MAX_AUDIO_ATTACHMENT_BYTES", str(20 * 1024 * 1024))
)
MAX_VIDEO_ATTACHMENT_BYTES: int = int(
    os.getenv("MAX_VIDEO_ATTACHMENT_BYTES", str(25 * 1024 * 1024))
)
ALLOWED_AUDIO_FORMATS: str = os.getenv(
    "ALLOWED_AUDIO_FORMATS", "MP3,WAV,AIFF,AAC,OGG,FLAC,M4A"
)
ALLOWED_VIDEO_FORMATS: str = os.getenv(
    "ALLOWED_VIDEO_FORMATS", "MP4,MPEG,MOV,WEBM"
)

# ============================================================================
# GLOBAL STATE (Mutable runtime state)
# ============================================================================

# Rate limiting tracking
ASK_COMMAND_COOLDOWNS: Dict[int, datetime.datetime] = {}
IMAGINE_COMMAND_COOLDOWNS: Dict[int, datetime.datetime] = {}

# Recent questions for retry functionality
RECENT_QUESTIONS: Dict[int, list] = {}

# Track used retry buttons
USED_RETRY_BUTTONS: Dict[str, datetime.datetime] = {}

# Channel summary cache
CHANNEL_SUMMARY_CACHE: Dict[int, Dict[str, Any]] = {}

# Temp storage for retryable media and context
TEMP_MEDIA_DIR: str = os.path.join(os.getcwd(), "temp_media")
ASK_IMAGES_DIR: str = os.path.join(TEMP_MEDIA_DIR, "ask_images")
RETRY_RECORDS_DIR: str = os.path.join(TEMP_MEDIA_DIR, "retry_records")
RETRY_MEDIA_TEMP: Dict[str, list] = {}
RETRY_CONTEXT_TEMP: Dict[str, str] = {}

# Request queue
REQUEST_QUEUE: asyncio.PriorityQueue = asyncio.PriorityQueue()
REQUEST_QUEUE_SEQUENCE = itertools.count()
QUEUE_PROCESSOR_RUNNING: bool = False


def get_owner_id() -> int:
    """Get the owner ID from environment."""
    return int(os.getenv("OWNER_ID", "0"))


def is_owner(user_id: int) -> bool:
    """Check if a user is the bot owner."""
    return user_id == get_owner_id()


def is_tts_configured() -> bool:
    """Return whether ElevenLabs TTS has the minimum required configuration."""
    return bool(ELEVENLABS_API_KEY)
