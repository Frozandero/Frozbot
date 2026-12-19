"""Event handlers for Frozbot."""

import asyncio
import datetime
import hashlib
import logging
import re
from typing import Optional

import discord

from attachments import (
    MediaValidationError,
    collect_message_media,
    is_supported_media_attachment,
    read_validated_media_attachment,
)
import config
from context import (
    FOCUS_EMBED_TEXT_CHARS,
    build_ask_context,
    resolve_replied_message,
    summarize_embed_text,
)
from database import is_banned
from llm import get_llm_client, get_llm_provider
from request_queue import (
    RequestType,
    add_request_to_queue,
    add_message_request_to_queue,
)
from retry import (
    cleanup_expired_retry_records,
    cleanup_retry_record,
    load_retry_context,
    load_retry_media,
    load_retry_record,
)
from utils import format_duration_seconds

logger = logging.getLogger(__name__)


def _stable_question_hash(question: str) -> str:
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:12]


def _question_matches_retry_hash(question: str, question_hash: str) -> bool:
    legacy_hash = str(hash(question) % 1000000)
    return question_hash in {_stable_question_hash(question), legacy_hash}


async def _disable_retry_button_message(
    interaction: discord.Interaction, custom_id: str
) -> None:
    try:
        disable_view = discord.ui.View()
        disable_view.add_item(
            discord.ui.Button(
                style=discord.ButtonStyle.primary,
                label="🔄 Retry",
                custom_id=custom_id,
                disabled=True,
            )
        )
        await interaction.message.edit(view=disable_view)
    except Exception:
        pass


# A link Discord will unfurl: not wrapped in <...> (which suppresses previews).
_EMBEDDABLE_LINK = re.compile(r"(?<!<)https?://\S+")


async def _wait_for_link_embeds(client: discord.Client, message: discord.Message) -> None:
    """Give Discord a moment to attach link previews to the question.

    Discord adds embeds in a later MESSAGE_UPDATE, usually within a second or
    two, so a fresh message with a link has none yet. discord.py updates the
    cached message in place, so message.embeds is filled once this returns.
    """
    if config.LINK_EMBED_WAIT_SECONDS <= 0 or message.embeds:
        return
    flags = getattr(message, "flags", None)
    if getattr(flags, "suppress_embeds", False):
        return
    if not _EMBEDDABLE_LINK.search(message.content or ""):
        return
    try:
        _before, after = await client.wait_for(
            "message_edit",
            check=lambda _before, after: after.id == message.id and bool(after.embeds),
            timeout=config.LINK_EMBED_WAIT_SECONDS,
        )
    except asyncio.TimeoutError:
        logger.info("mention_link_embed_wait_timed_out", extra={"message_id": message.id})
        return
    if not message.embeds:
        message.embeds = after.embeds


def _question_embed_note(message: discord.Message) -> Optional[str]:
    """Link-preview text (tweets, articles, bot embeds) from the question itself."""
    text = summarize_embed_text(
        message.embeds, max_chars=FOCUS_EMBED_TEXT_CHARS, include_fields=True
    )
    return f"Link previews in the question: {text}" if text else None


def _retry_toolbox(interaction: discord.Interaction, refs: Optional[dict]):
    """Rebuild the Discord tools for a retry, keeping the context's #n labels."""
    if not refs or not config.TOOLS_DISCORD_ENABLE or interaction.channel is None:
        return None
    from discord_tools import DiscordToolbox
    from llm_providers.chain import every_provider_supports_tools

    provider = get_llm_provider()
    return DiscordToolbox(
        interaction.channel,
        client=interaction.client,
        guild=interaction.guild,
        bot_user_id=getattr(getattr(interaction.client, "user", None), "id", None),
        supports_media_type=provider.supports_media_type if provider else None,
        refs=refs,
        # Same rule as when the saved context was built (context._new_toolbox).
        brief=every_provider_supports_tools(provider),
    )


async def _add_referenced_media(
    message: discord.Message,
    media_parts: list,
    viewed: Optional[set] = None,
) -> Optional[str]:
    """Add images the question points at: its own embeds and the replied-to message.

    Appends to media_parts (best effort, never rejects the request) and returns a
    context note telling the model where the extra images came from, or None.
    """
    provider = get_llm_provider()
    supports = provider.supports_media_type if provider else None

    def remaining() -> int:
        return max(0, config.REPLY_MEDIA_MAX_IMAGES - len(media_parts))

    # A GIF or image link pasted with the question (its attachments are handled
    # strictly by the caller).
    own_embed_parts = []
    if remaining() and message.embeds:
        own_embed_parts = await collect_message_media(
            message,
            source_name="mention_embed",
            max_parts=remaining(),
            include_attachments=False,
            supports_media_type=supports,
        )
        media_parts.extend(own_embed_parts)

    replied_parts: list = []
    replied_author = None
    if remaining() and message.reference is not None:
        try:
            replied_message = await resolve_replied_message(message)
        except Exception as exc:
            logger.info(
                "replied_message_media_unavailable",
                extra={"error_type": type(exc).__name__},
            )
            replied_message = None
        if replied_message is not None:
            replied_parts = await collect_message_media(
                replied_message,
                source_name="replied_message_media",
                max_parts=remaining(),
                supports_media_type=supports,
            )
            media_parts.extend(replied_parts)
            if replied_parts and viewed is not None:
                # Already attached: view_media need not fetch it again.
                viewed.add(replied_message.id)
            replied_author = getattr(replied_message.author, "display_name", None) or getattr(
                replied_message.author, "name", "someone"
            )

    if own_embed_parts or replied_parts:
        logger.info(
            "referenced_media_added",
            extra={
                "user_id": message.author.id,
                "own_embed_parts": len(own_embed_parts),
                "replied_message_parts": len(replied_parts),
            },
        )
    notes = []
    if own_embed_parts:
        notes.append(f"{len(own_embed_parts)} from the GIF/image link in the question")
    if replied_parts:
        notes.append(f"{len(replied_parts)} from the replied-to message by {replied_author}")
    if not notes:
        return None
    return (
        "Attached media: the images included with this request ("
        + "; ".join(notes)
        + ") are visible to you. Look at them directly; GIFs and video previews are a single still frame."
    )


def setup_handlers(client: discord.Client, tree: discord.app_commands.CommandTree):
    """Setup all event handlers."""

    @client.event
    async def on_interaction(interaction: discord.Interaction) -> None:
        """Handle button interactions for retry functionality."""
        # Only handle button interactions, let the command tree handle slash commands
        if interaction.type != discord.InteractionType.component:
            return

        if not interaction.data or "custom_id" not in interaction.data:
            return

        custom_id = interaction.data["custom_id"]

        # Passive cleanup of expired used retry buttons
        try:
            now = datetime.datetime.now()
            expired_custom_ids = [
                cid
                for cid, ts in list(config.USED_RETRY_BUTTONS.items())
                if (now - ts).total_seconds() >= config.RETRY_BUTTON_TTL_MINUTES * 60
            ]
            for cid in expired_custom_ids:
                del config.USED_RETRY_BUTTONS[cid]
        except Exception:
            pass

        # Check if this is a retry button
        if custom_id.startswith("retry_"):
            await _handle_retry_button(interaction, custom_id)

    @client.event
    async def on_message(message: discord.Message) -> None:
        """Handle messages that mention the bot."""
        # Ignore messages from bots (including self)
        if message.author.bot:
            return

        # Check if the bot is mentioned
        if client.user is None or client.user not in message.mentions:
            return

        # Optionally check if the mention is explicit
        if config.REQUIRE_EXPLICIT_MENTION:
            bot_mention_patterns = [f"<@{client.user.id}>", f"<@!{client.user.id}>"]
            has_explicit_mention = any(
                pattern in message.content for pattern in bot_mention_patterns
            )
            if message.reference is not None and not has_explicit_mention:
                return

        # Check if ask command is enabled
        if not config.ASK_ENABLE:
            return

        # Check if user is banned
        if is_banned(message.author.id):
            return

        # Check if LLM provider is configured
        llm_client = get_llm_client()
        if not llm_client:
            return

        # Rate limiting check (owner bypass)
        user_id = message.author.id

        if not config.is_owner(user_id):
            current_time = datetime.datetime.now()
            if user_id in config.ASK_COMMAND_COOLDOWNS:
                last_used = config.ASK_COMMAND_COOLDOWNS[user_id]
                time_diff = current_time - last_used
                seconds_passed = time_diff.total_seconds()

                if seconds_passed < config.ASK_COMMAND_COOLDOWN_SECONDS:
                    remaining_seconds = int(
                        config.ASK_COMMAND_COOLDOWN_SECONDS - seconds_passed
                    )
                    logger.info(
                        "mention_rate_limited",
                        extra={
                            "user_id": message.author.id,
                            "remaining_seconds": remaining_seconds,
                            "remaining": format_duration_seconds(remaining_seconds),
                        },
                    )
                    return

        # Extract the question by removing the bot mention
        question = message.content
        bot_mention_patterns = [f"<@{client.user.id}>", f"<@!{client.user.id}>"]
        for pattern in bot_mention_patterns:
            question = question.replace(pattern, "").strip()

        if not question:
            return

        logger.info(
            "mention_received",
            extra={
                "user_id": message.author.id,
                "channel_id": getattr(message.channel, "id", None),
            },
        )

        # Show typing indicator while processing
        async with message.channel.typing():
            await _wait_for_link_embeds(client, message)

            # Prepare optional multimodal media parts
            media_parts: list = []
            try:
                provider = get_llm_provider()
                for attachment in message.attachments:
                    if not is_supported_media_attachment(attachment):
                        continue
                    # Rejects unsupported media before downloading it.
                    media_part = await read_validated_media_attachment(
                        attachment,
                        source_name="mention_attachment",
                        supports_media_type=provider.supports_media_type if provider else None,
                    )
                    media_parts.append(media_part)
            except MediaValidationError as e:
                await message.reply(f"❌ Invalid media attachment: {e}")
                return
            except Exception as e:
                logger.exception(
                    "mention_media_attachment_error",
                    extra={
                        "user_id": message.author.id,
                        "error_type": type(e).__name__,
                    },
                )
                await message.reply(
                    "❌ Invalid media attachment: the attachment could not be processed."
                )
                return

            viewed_message_ids: set = set()
            referenced_media_note = await _add_referenced_media(
                message, media_parts, viewed_message_ids
            )

            built_context = await build_ask_context(
                client=client,
                user=message.author,
                channel=message.channel,
                guild=message.guild,
                question=question,
                source_message=message,
            )
            context_string = built_context.context_string
            toolbox = built_context.toolbox
            if toolbox is not None:
                for message_id in viewed_message_ids:
                    toolbox.mark_viewed(message_id)
            for note in (_question_embed_note(message), referenced_media_note):
                if note:
                    context_string = f"{context_string}\n\n{note}"

            # Add to queue
            request_id = await add_message_request_to_queue(
                RequestType.ASK,
                message,
                built_context.processed_question,
                context_string,
                message.author.id,
                priority=1 if config.is_owner(message.author.id) else 0,
                media_parts=media_parts or None,
                toolbox=toolbox,
            )

            logger.info(
                "mention_request_queued",
                extra={
                    "request_id": request_id,
                    "user_id": message.author.id,
                },
            )

    @client.event
    async def on_ready() -> None:
        """Handle bot ready event."""
        logger.info(
            "bot_ready",
            extra={
                "bot_user": str(client.user),
                "bot_user_id": getattr(client.user, "id", None),
            },
        )
        logger.info("command_sync_started")
        removed_retry_records = cleanup_expired_retry_records(
            config.RETRY_BUTTON_EXPIRE_MINUTES * 60
        )
        if removed_retry_records:
            logger.info(
                "expired_retry_records_removed",
                extra={"removed": removed_retry_records},
            )

        # Remove disabled commands
        if not config.IMAGINE_ENABLE:
            tree.remove_command("imagine")
            logger.info(
                "imagine_command_registration_disabled",
                extra={"imagine_enable": config.IMAGINE_ENABLE},
            )

        try:
            if config.GUILD_ID_ENV:
                logger.info(
                    "guild_command_sync_configured",
                    extra={"guild_id": config.GUILD_ID_ENV},
                )
                test_guild = discord.Object(id=int(config.GUILD_ID_ENV))

                await tree.sync(guild=test_guild)
                logger.info(
                    "guild_command_sync_completed",
                    extra={"guild_id": config.GUILD_ID_ENV},
                )
            else:
                logger.info("global_command_sync_started")
                await tree.sync()
                logger.info("global_command_sync_completed")
        except Exception as sync_error:
            logger.exception(
                "command_sync_failed",
                extra={"error_type": type(sync_error).__name__},
            )


async def _handle_retry_button(
    interaction: discord.Interaction, custom_id: str
) -> None:
    """Handle retry button clicks."""
    try:
        # One-time guard
        if custom_id in config.USED_RETRY_BUTTONS:
            await interaction.response.send_message(
                "⛔ This retry button was already used.", ephemeral=True
            )
            return

        # Parse the custom_id
        parts = custom_id.split("_")
        if len(parts) < 3:
            await interaction.response.send_message(
                "❌ An error occurred while processing the retry button.",
                ephemeral=True,
            )
            return

        button_user_id = int(parts[1])
        question_hash = parts[2]
        created_ts = None
        if len(parts) >= 5:
            try:
                created_ts = int(parts[4])
            except ValueError:
                created_ts = None

        # Check if the button was pressed by the original user
        if interaction.user.id != button_user_id:
            await interaction.response.send_message(
                "❌ Only the person who asked the original question can use the retry button.",
                ephemeral=True,
            )
            return

        # Check expiry before consuming a one-time retry record.
        if created_ts is not None:
            age_seconds = int(datetime.datetime.now().timestamp()) - created_ts
            if age_seconds >= config.RETRY_BUTTON_EXPIRE_MINUTES * 60:
                await _disable_retry_button_message(interaction, custom_id)
                cleanup_retry_record(custom_id)
                await interaction.response.send_message(
                    "⏰ This retry button has expired.",
                    ephemeral=True,
                )
                return

        retry_record = load_retry_record(custom_id)
        if retry_record:
            question = str(retry_record.get("question", ""))
            loaded_context = str(retry_record.get("context_string", ""))
            tts = bool(retry_record.get("tts", False))
            retry_media_parts = retry_record.get("media_parts")
            retry_toolbox = _retry_toolbox(interaction, retry_record.get("tool_refs"))
        else:
            question = ""
            loaded_context = ""
            tts = False
            retry_media_parts = None
            retry_toolbox = None

            # Compatibility fallback for retry buttons created before retry
            # records were introduced and still living in the current process.
            if button_user_id in config.RECENT_QUESTIONS:
                for question_data in config.RECENT_QUESTIONS[button_user_id]:
                    if len(question_data) >= 3:
                        candidate_question, candidate_tts, _image = question_data
                    elif len(question_data) == 2:
                        candidate_question, candidate_tts = question_data
                    else:
                        candidate_question = question_data[0] if question_data else ""
                        candidate_tts = False

                    if _question_matches_retry_hash(candidate_question, question_hash):
                        question = candidate_question
                        loaded_context = load_retry_context(custom_id) or ""
                        tts = bool(candidate_tts)
                        retry_media_parts = load_retry_media(custom_id)
                        break

        if not question:
            await interaction.response.send_message(
                "❌ The original question is no longer available for retry.",
                ephemeral=True,
            )
            return

        # Mark as used and disable button.
        config.USED_RETRY_BUTTONS[custom_id] = datetime.datetime.now()
        await _disable_retry_button_message(interaction, custom_id)
        await interaction.response.defer(ephemeral=True, thinking=True)

        request_id = await add_request_to_queue(
            RequestType.RETRY,
            interaction,
            question,
            loaded_context if loaded_context else "",
            button_user_id,
            priority=2,
            media_parts=retry_media_parts,
            tts=tts,
            toolbox=retry_toolbox,
        )

        logger.info(
            "retry_request_queued",
            extra={
                "request_id": request_id,
                "user_id": button_user_id,
            },
        )

    except (ValueError, IndexError) as e:
        logger.warning(
            "retry_button_parse_error",
            extra={"custom_id": custom_id, "error_type": type(e).__name__},
        )
        await interaction.response.send_message(
            "❌ An error occurred while processing the retry button.",
            ephemeral=True,
        )
    except Exception as e:
        logger.exception(
            "retry_button_unexpected_error",
            extra={"custom_id": custom_id, "error_type": type(e).__name__},
        )
        try:
            if interaction.response.is_done():
                await interaction.followup.send(
                    "❌ An unexpected error occurred.", ephemeral=True
                )
            else:
                await interaction.response.send_message(
                    "❌ An unexpected error occurred.", ephemeral=True
                )
        except Exception:
            pass
