# Frozbot Agent Guide

Do not use code formatters unless explicitly instructed.

## Purpose

Frozbot is a personal Discord AI bot written in Python. It supports slash-command and mention-based LLM chat, channel summaries, image generation, ElevenLabs TTS, custom emoji replacement, retry buttons, per-channel memories in SQLite, and owner-only admin commands.

This file is the primary orientation document for future coding agents. Keep it accurate when changing architecture, commands, environment variables, or operational workflows.

## Quick Start For Agents

1. Check current state with `git status --short`.
2. Read this file, then inspect the specific modules you will touch.
3. Do not read `.env`, `database.db`, `venv/`, `.venv/`, `temp_media/`, or generated caches unless the task explicitly requires it.
4. Avoid live Discord, Gemini, Mistral, xAI, OpenRouter, ElevenLabs, or FFmpeg calls unless the user asks for integration testing.
5. Prefer small, local verification:
   - `python -m compileall -q .`
   - `python -m unittest discover -s tests`
   - For full dependency coverage, run these inside an activated environment after `pip install -r requirements.txt`.
6. If you change commands or runtime behavior, update `README.md`, `config.env.example`, and this file when relevant.

## Runtime

- Python 3.12+
- `discord.py` for Discord client, app commands, messages, views, and interactions
- Provider-based LLM layer under `llm_providers/`
- SQLite file storage through `database.py`
- Pillow for validated image inputs and generated image handling; validated audio/video inputs are forwarded as bounded binary media
- ElevenLabs for TTS, plus an external `ffmpeg` executable for MP3 to OGG/Opus conversion

Required environment:

- `DISCORD_BOT_TOKEN`
- `OWNER_ID`
- `GEMINI_API_KEY` when `LLM_PROVIDER=gemini`
- `MISTRAL_API_KEY` when `LLM_PROVIDER=mistral`
- `XAI_API_KEY` when `LLM_PROVIDER=xai`
- `OPENROUTER_API_KEY` when `LLM_PROVIDER=openrouter`
- `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` when `LLM_PROVIDER=cloudflare`

Important optional environment:

- `DISCORD_GUILD_ID` for guild-scoped command sync
- `DEV_SERVER_ID` for dev-only admin commands
- `LLM_PROVIDER`, currently `gemini`, `mistral`, `xai`, `openrouter`, or `cloudflare`
- `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID`
- `ASK_ENABLE`, `IMAGINE_ENABLE`, `REQUIRE_EXPLICIT_MENTION`
- seconds-based cooldown, context-depth, and channel-summary variables in `config.env.example`
- `ASK_COMMAND_COOLDOWN_SECONDS`, `IMAGINE_COMMAND_COOLDOWN_SECONDS`; deprecated `*_COOLDOWN_MINUTES` env vars are converted to seconds at startup and should not be used in new code
- `WEB_SEARCH_BACKEND` (`mistral` or `searxng`), `WEB_SEARCH_SEARXNG_URL`, `WEB_SEARCH_MAX_RESULTS`, `WEB_SEARCH_LANGUAGE`; `WEB_FETCH_ENABLE`, `WEB_FETCH_MAX_CHARS`, `WEB_FETCH_TIMEOUT_SECONDS`, `WEB_FETCH_USER_AGENT`, `WEB_FETCH_RENDER` (`off` or `cloudflare`), `WEB_FETCH_RENDER_API_TOKEN`, `WEB_FETCH_RENDER_INTERVAL_SECONDS`, `WEB_FETCH_RENDER_MAX_WAIT_SECONDS`, `WEB_FETCH_RENDER_TIMEOUT_SECONDS`
- `TOOLS_DISCORD_ENABLE`, `TOOLS_MAX_ROUNDS`, `TOOLS_MAX_CALLS`, `TOOLS_MAX_IMAGES`, `TOOLS_READ_MAX_MESSAGES`, `TOOLS_SEARCH_SCAN_MESSAGES`
- `REQUEST_DELAY_SECONDS`, `MAX_CONCURRENT_REQUESTS`, `LOG_LEVEL`, `MAX_IMAGE_ATTACHMENT_BYTES`, `MAX_IMAGE_PIXELS`, `ALLOWED_IMAGE_FORMATS`, `REPLY_MEDIA_MAX_IMAGES`, `MAX_IMAGE_INPUT_SIDE`, `LINK_EMBED_WAIT_SECONDS`
- `MISTRAL_TEXT_MODELS`, `MISTRAL_VISION_MODELS`, `MISTRAL_TIMEOUT_SECONDS`, `MISTRAL_WEB_SEARCH_ENABLE`, `MISTRAL_SEARCH_MODEL`
- `ASK_REQUEST_TIMEOUT_SECONDS` bounds ask/retry execution across provider fallbacks (default 180 seconds)
- `MISTRAL_IMAGE_AGENT_ID` for Mistral `/imagine` support through a Mistral image-generation agent
- `OPENROUTER_TEXT_MODELS`, `OPENROUTER_MULTIMODAL_MODELS`, `OPENROUTER_AUDIO_MODELS`, `OPENROUTER_IMAGE_MODELS`, `OPENROUTER_TIMEOUT_SECONDS`, `OPENROUTER_REASONING_EFFORT`, `OPENROUTER_MULTIMODAL_INPUTS`, `OPENROUTER_MAX_TOKENS`, `OPENROUTER_WEB_SEARCH_ENABLE`, `OPENROUTER_PROVIDER_*` routing
- `LLM_FALLBACK_PROVIDERS` for the provider fallback chain; `LLM_SUMMARY_PROVIDERS` for a separate summary order
- `CLOUDFLARE_TEXT_MODELS`, `CLOUDFLARE_SUMMARY_MODEL`, `CLOUDFLARE_REASONING_EFFORT`, `CLOUDFLARE_TIMEOUT_SECONDS`, `CLOUDFLARE_MAX_COMPLETION_TOKENS`, `CLOUDFLARE_WEB_SEARCH_ENABLE`
- `MAX_AUDIO_ATTACHMENT_BYTES`, `MAX_VIDEO_ATTACHMENT_BYTES`, `ALLOWED_AUDIO_FORMATS`, `ALLOWED_VIDEO_FORMATS`

## Architecture Map

- `bot.py`: Creates the Discord client, command tree, database tables, commands, handlers, and runs the bot.
- `frozbot.toml` / `settings_file.py`: Committed non-secret settings file that fills unset environment variables.
- `config.py`: Loads environment variables and owns mutable runtime state such as cooldowns, retry caches, channel-summary cache, and the request queue.
- `commands/`: Registers slash commands by feature area.
  - `ask.py`: `/ask`, context assembly for slash commands, optional image/audio/video input and TTS.
  - `summarize.py`: `/summarize`, recent channel conversation summaries using the shared summary helper.
  - `imagine.py`: `/imagine`, image generation, optional prompt reference images and mentioned-user avatars.
  - `memory.py`: `/setmemory`, `/getmemory`, `/deletememory`.
  - `admin.py`: owner-only settings, backend queue status/cleanup, cache controls, bans, refresh, emoji debug.
  - `misc.py`: `/iq`, `/say`.
- `handlers.py`: Discord events, retry-button interactions, mention-based chat, command sync on ready.
- `context.py`: Shared context construction for `/ask`, mention chat, and `/summarize`; recent messages with display name/username/user ID, channel summaries, user/member info, replied-message context, memories, and trusted/untrusted prompt sections. Builds a "brief" prompt when the Discord tools are on for every provider.
- `request_queue.py`: Backend-only priority-aware worker queue for ask/retry requests, UUID request IDs, worker concurrency, owner status/cleanup support, and response delivery. Long answers are split to retain source citations. Do not expose queue position/status to normal users.
- `llm.py`: Provider-neutral facade around the provider system.
- `llm_providers/`: Provider abstraction, provider registry, and concrete Gemini/Mistral/xAI/OpenRouter/Cloudflare implementations.
  - `base.py`: `LLMProvider` (the interface every provider implements), `Toolbox` (a `typing.Protocol` for request tools, so providers never import Discord code), `ToolResult`, `TokenUsage`.
  - `prompt_layout.py`: the ask-context layout shared by `context.py` and the providers (`UNTRUSTED_CONTEXT_START`/`_END`, `CURRENT_TIME_LABEL`, `place_instructions()`).
  - `agent.py`: `ChatAgentProvider`, the template-method base for OpenAI-style chat providers (OpenRouter, Cloudflare). It owns the spend pause, model-list fallback, the multi-turn tool loop (web search + `Toolbox`), images returned by tools, usage/cost totals and logging; subclasses implement `_model_attempts`, `_send` (returning a normalized `ModelTurn`) and `_image_part`, and may override `_user_content`, `_accepts_images`, `_note_failure`, `_failure_log_fields`, `_completion_log_fields`, `_web_search`.
- `discord_tools.py`: `DiscordToolbox`, the read-only Discord tools (`view_media`, `read_messages`, `search_messages`, `user_messages`) and the `#n` message labels used in prompts. The search tools call Discord's guild message search through `DiscordToolbox._search_request`.
- `llm_providers/execution.py`: Shared executor, timeout, retry, and logging helper for blocking provider SDK calls.
- `attachments.py`: Defensive image/audio/video validation for Discord attachments and avatar bytes; `collect_message_media()` gathers best-effort images from a message's attachments, embeds (GIFs, image links, link previews) and forwarded snapshots.
- `emoji.py`: Guild custom emoji discovery, replacement, and debug output.
- `eleven.py`: ElevenLabs TTS and FFmpeg conversion.
- `retry.py`: Persistent retry records plus temporary persisted media files for retry buttons.
- `database.py`: Synchronous SQLite helpers for bans and channel-scoped memories. User memories store stable Discord user IDs plus display names when available, with legacy username fallback.
- `views.py`: Discord UI views, currently memory pagination.
- `iq.py`: Pure deterministic entertainment IQ calculation.

## Coding Rules

- Preserve the provider abstraction. New LLM backends should implement `LLMProvider`, be wired in `llm_providers/__init__.py`, and expose config in `config.env.example`. OpenAI-compatible chat backends should subclass `ChatAgentProvider` and implement only its transport hooks instead of writing another loop; backends whose SDK runs its own loop (Mistral) implement `LLMProvider` directly, set `supports_tools = True` and expose the toolbox through their SDK.
- Multi-turn Discord tools: `build_ask_context()` creates a `DiscordToolbox` (when `TOOLS_DISCORD_ENABLE`), labels every context message `#n`, and the toolbox travels with the queued request (`QueuedRequest.toolbox`) to `generate_response(..., toolbox=)`. `ProviderChain`/`llm.py` pass it only to providers with `supports_tools`. Tools are read-only and limited to the channel the question was asked in; results are marked untrusted, sanitized, truncated (8000 chars) and bounded by `TOOLS_MAX_CALLS`, `TOOLS_MAX_IMAGES`, `TOOLS_READ_MAX_MESSAGES`, `TOOLS_SEARCH_SCAN_MESSAGES` and `TOOLS_MAX_ROUNDS`. `search_messages` and `user_messages` use `GET /guilds/{guild_id}/messages/search` (discord.py 2.7.1 has no wrapper yet, so `_search_request` calls `client.http.request(Route(...))`; swap it for the built-in method once discord.py ships one). Every search must send `channel_id` = the current channel, and `_search_hits` drops anything from another channel. Results (raw JSON) become `discord.Message` objects through the client's connection state and are cached, so `view_media` and `read_messages(around=)` work on them. A 202 (code 110000, index not ready; discord.py returns its body instead of raising) or an error is retried once (5xx/429/timeouts only), then that request falls back to scanning the newest `TOOLS_SEARCH_SCAN_MESSAGES` messages for the rest of its tool calls; DMs and toolboxes without a client always scan. Search filters are `has`, `mentions` and `pinned` (only `pinned=true` filters), mirrored in `llm_providers/mistral_tools.py`; result headers state the total matches and the next `offset`, or what the scan covered. The toolbox needs the Discord client: `context._new_toolbox` and `handlers._retry_toolbox` pass it. `view_media` uses `collect_message_media` with an image-only filter (never downloads audio/video) and is offered only to models that accept images (`_accepts_images`); its images reach the model as a user message after the tool results. Mistral gets the text tools only. Retry records persist the label map (`tool_refs`) so retries keep working labels. Summaries never get tools.
- Brief prompts: when the toolbox exists and `llm_providers.chain.every_provider_supports_tools()` holds, `build_ask_context()` leaves out whatever the tools can fetch and keeps only what they cannot: policy, time, server/channel, all memories, custom emojis, the question, the replied-to message, the channel summary, plus the newest `TOOLS_CONTEXT_MESSAGES` channel messages (own replies merged in, marked "(you)"). Users are reduced to name/username/id and memories; no per-user history scans run. `CHANNEL_CONTEXT_LAST` messages are still fetched so memories cover the same participants. `DiscordToolbox(brief=True)` tells the model the context is short on purpose. Tool schemas and instructions go out with every model call, so keep them terse. Anything new added to the prompt should be left out of the brief prompt if a tool can fetch it.
- Prompt order (prompt caching): every ask request in a server must start with the same bytes so the model provider's prefix cache covers them. `context.build_full_context_string()` writes the fixed part first (`PERSONA_TEMPLATE` with `{bot_name}`, then the custom emoji names sorted in their own `UNTRUSTED DISCORD CONTEXT` block, then `EMOJI_USAGE_INSTRUCTIONS`), then the per-request part (`Current time:` line, then the untrusted Discord context). Providers never append their instructions to the end: `llm_providers/web_search.system_instructions()` (used by `ChatAgentProvider` and Mistral) puts the web-search and Discord tool instructions in with `prompt_layout.place_instructions()`, right before the first untrusted block (after the persona), and appends web evidence at the very end. Keep the current time and anything else per request out of the persona, the instructions and the emoji block, and keep Discord-supplied text inside the untrusted blocks. Contexts saved before this order (retry records) have one untrusted block after a persona that holds the time; `place_instructions` handles them the same way. Each tool round re-sends the system prompt unchanged; cache hits are logged as `cached_input_tokens`/`cached_tokens_by_round`.
- Mistral model selection is restricted to the owner-approved `ministral-14b-latest`, `ministral-8b-latest`, `ministral-3b-latest`, `open-mistral-nemo`, `open-mistral-7b`, and `codestral-latest`. Text overrides must stay within this allowlist; vision uses only the three Ministral models. The owner separately approved `mistral-medium-latest` as the sole hosted-search model, because Ministral models reject builtin connectors. Do not use that exception for normal chat or summaries. Ignore disallowed overrides with warnings and fall back to allowed defaults. Do not add models without owner authorization.
- Provider loading is registry-based and lazy. Avoid top-level imports that make one provider's SDK mandatory for all other providers.
- The Gemini provider uses `google-genai>=2.3.0` and the Interactions API (`client.interactions.create`) with `store=False`. Do not reintroduce deprecated `google-generativeai` or `models.generate_content` paths unless intentionally adding a compatibility layer.
- Gemini text/chat and image-generation fallback models are configurable through `GEMINI_TEXT_IMAGE_MODELS` and `GEMINI_IMAGE_MODELS`; do not hard-code assumptions about the project's billing tier.
- The Mistral provider uses pinned `mistralai-agents==1.1.0` (Python 3.12+) for text and vision, with a request-local `web_search` tool defined in `llm_providers/mistral_tools.py`. Hosted search uses the documented `mistralai` Conversations API bridge with `store=False`; retain source URLs as internal evidence and bound tool calls. Log search rejection status and details; count successful searches separately from attempts. Do not append source lists automatically; show selective links only when the user asks. Summaries use native async chat completions directly, prefer configured Ministral 3B/8B models, and have an 8-second best-effort deadline without model fallback; they never search. Always cancel SDK sessions on success, failure and timeout. `/imagine` retains its separate legacy configured image-generation agent. Do not auto-create remote Mistral agents during normal bot requests.
- The Cloudflare provider calls the Workers AI OpenAI-compatible `/ai/v1/chat/completions` REST endpoint with `aiohttp` (no extra SDK). Its models are restricted to the owner-approved `@cf/qwen/qwen3.8-27b` (chat/vision, `reasoning_effort` low by default; Cloudflare defaults to xhigh) and `@cf/google/gemma-4-26b-a4b-it` (chat fallback and summaries, `enable_thinking` false); do not add models without owner authorization. Web search is a `web_search` function tool executed through Mistral's hosted search model, at most three searches; the tool loop comes from `ChatAgentProvider`. A daily-Neuron-limit error pauses Cloudflare until the next 00:00 UTC; it then returns no result so the provider chain moves on.
- Provider fallback is generic: `get_provider()` builds `LLM_PROVIDER` plus `LLM_FALLBACK_PROVIDERS` into `llm_providers/chain.py`'s `ProviderChain` (a single provider is returned unwrapped unless `LLM_SUMMARY_PROVIDERS` gives summaries their own order; provider instances are shared between both lists). Providers signal failure by returning no text, never by delegating to another provider themselves. Model fallback stays inside each provider via its own model-list setting.
- `settings_file.py` loads `frozbot.toml` (or `FROZBOT_CONFIG_FILE`) from `config.py` right after `load_dotenv()`. Keys map to environment variables (`[section] key` -> `SECTION_KEY`) and only fill unset variables, so `.env` always wins. Invalid TOML fails startup. Never put secrets in `frozbot.toml`; it is committed.
- Shared helpers: `llm_providers/web_search.py` holds the `web_search` function tool, prompt text and its backends (`backend_search()` dispatches on `WEB_SEARCH_BACKEND`: `searxng_search()` for a self-hosted SearXNG JSON API, `mistral_hosted_search()` for Mistral's hosted search) used by tool-calling providers (Cloudflare, OpenRouter); `llm_providers/web_fetch.py` holds the `web_fetch` tool (`FetchSession`, `fetch_page()`, `download()`, `check_url()`). Keep `web_fetch` safe: Discord users choose the URLs, so every hop must pass `check_url()` (http/https, default port, no credentials, no non-public IP literal) and connect through the public-only IPv4 resolver, redirects are followed by hand, and only text content types are read, with the byte, character, time and per-request (`MAX_FETCHES`) limits. Never let it reach loopback, private or link-local addresses (the SearXNG instance included). With `WEB_FETCH_RENDER=cloudflare`, `BrowserRenderer` asks Cloudflare's Browser Run to load the page first (the browser runs at Cloudflare, never on this host; never add a headless browser that runs here without the same address checks) and `fetch_page()` falls back to the direct download when it is out of daily time, refused or fails; a fetch that only meets the request-rate limit (`ready_at`) waits for its turn and retries the browser within `WEB_FETCH_RENDER_MAX_WAIT_SECONDS`; `check_url()` still runs before the URL is sent anywhere. `searxng/` holds the settings and unit file of the SearXNG instance the bot queries; `llm_providers/spend_pause.py` holds the "skip this provider until reset" state used for Cloudflare's Neuron limit and OpenRouter's key/budget limits.
- OpenRouter is the main provider in `frozbot.toml` with the owner-approved `deepseek/deepseek-v4.1-flash-1214`, routed by `OPENROUTER_PROVIDER_*` (price sort, tools required, data collection denied, ZDR off so Relace Prime is eligible, max price). Its key has a small daily cap: a 402/403 whose `error.metadata.limit_source` is a key limit or guardrail/workspace budget pauses OpenRouter until `resets_at` (next 00:00 UTC when missing); `openrouter_credits` pauses one hour. It uses the shared `web_search` tool loop (summaries never search).
- The OpenRouter provider uses the native async `openrouter` SDK. Its text and multimodal model fallbacks are configurable separately; `/imagine` is enabled only when `OPENROUTER_IMAGE_MODELS` is set. `OPENROUTER_REASONING_EFFORT` controls optional model reasoning, with `none` disabling it when the selected model permits. MiniMax M3 Free is the default and currently supports text/image/video input with text output, not audio input.
- Slash command registration is config-sensitive at sync time. `ASK_ENABLE` and `IMAGINE_ENABLE` hide commands when false, and TTS options are omitted when ElevenLabs is not configured.
- Keep slash-command `/ask` and mention-based chat behavior aligned through `context.build_ask_context()`.
- Ask-style prompts send each Discord message once (both full and brief prompts). `build_ask_context()` fetches the raw channel window first, removes the question and replied-to message from it (they have their own sections), and passes the sent message IDs as `exclude_message_ids` to per-user history fetches. The channel summary is reused until more than `min(CHANNEL_SUMMARY_REFRESH_MESSAGES, CHANNEL_CONTEXT_LAST)` new messages arrive, so the raw window always covers what the summary has not seen; `/summarize` still reuses a summary only when the channel is unchanged.
- Mistral agent completions retry transient errors (including HTTP 429) up to three attempts per model call, with exponential backoff and a 3-second cap on each Retry-After wait. The existing per-model and overall request deadlines still apply. Retries keep the current session and search results. Successful search evidence is also reused across model fallbacks within the same request, without a shared cross-request cache; SDK failed-turn records are logged with their error codes before model fallback.
- Keep the shared ask persona (`context.PERSONA_TEMPLATE`) irreverent and concise: normal replies default to 1–3 short sentences (usually 1–2), with contractions and everyday words. Avoid formal intros, headings, unnecessary lists, tangents, and forced jokes. Include sources or links only when asked. Casual profanity, dark humor, sarcasm, insults and playful roasting remain permitted. Its hard limits, worded by the owner, are no racial or homophobic slurs and no stereotypes or generalizations about racial, ethnic or cultural groups; do not reword or tighten the persona without the owner's approval.
- Always defer Discord interactions before long work such as history reads, LLM calls, image processing, TTS, or network fetches.
- Never call blocking SDK/network work directly on the event loop. Existing provider code uses executors around blocking clients.
- Keep user-visible Discord messages within the 2000-character limit or use attachments/files when appropriate.
- Keep owner-only commands guarded with `config.is_owner()`.
- Keep memory behavior channel-scoped. User-targeted memories should use stable Discord user IDs when available while preserving readable display names/usernames in LLM context.
- Validate image/audio/video inputs through `attachments.py` before model use; do not pass unverified attachment bytes directly to providers. Pass the provider's `supports_media_type` to `read_validated_media_attachment()` so unsupported media is rejected before download; model-bound images are downscaled to `MAX_IMAGE_INPUT_SIDE` and animated images use their middle frame.
- Keep media from bloating prompts: only embed images that carry content are fetched (image/gifv/video thumbnails, rich-embed images; not article/link preview images), and `context.summarize_embed_text()` turns embeds into one truncated `[embed: author | title | description]` text line instead.
- Embed text: message collectors store `embed_text` (`HISTORY_EMBED_TEXT_CHARS`, 300) and every context/summary formatter renders it through `context.format_message_extras()`; the question and replied-to message use `FOCUS_EMBED_TEXT_CHARS` (600) plus embed fields. Discord attaches previews in a later MESSAGE_UPDATE, so mention handling waits up to `LINK_EMBED_WAIT_SECONDS` for a link's preview (`handlers._wait_for_link_embeds`, relies on discord.py's message cache) and adds it as a "Link previews in the question" context note.
- Mention chat also sends media the question points at (`handlers._add_referenced_media`): the replied-to message's attachments/embeds/forwards and the question's own GIF/image embeds, capped by `REPLY_MEDIA_MAX_IMAGES`, with a context note naming where the images came from. These are best effort (skipped and logged, never rejecting the request), unlike the user's own attachments. Embed media must only be fetched from Discord's CDN/media proxy (`is_discord_media_url`), never the third-party URL. `context.resolve_replied_message()` caches the fetched message on `message.reference.resolved` so context building reuses it.
- The OpenRouter SDK silently sends `"provider": null` when the routing object fails its schema (for example `max_price` values must be strings); keep `validate_provider_preferences()` and its regression test.
- Avoid adding persistent state to globals unless it belongs in `config.py` and has a clear lifecycle.
- Do not commit secrets, local databases, virtual environments, generated media, or generated agent artifacts.
- Do not run the bot with `python bot.py` as a verification step unless the user explicitly wants a live run.

## Testing Guidance

There is no full integration test harness for Discord/API behavior. Favor pure unit tests for deterministic helpers and mock/fake objects for Discord-facing code.

Create or refresh a local environment when dependencies are missing:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Recommended checks after edits:

```powershell
python -m compileall -q .
python -m unittest discover -s tests
```

Some tests may skip in a bare interpreter when runtime dependencies are not installed. A clean run in an activated dependency environment is stronger than a bare-interpreter smoke run.

When adding tests:

- Use `unittest` unless the project explicitly adopts another test runner.
- Do not require API keys, `.env`, Discord connections, FFmpeg, or network access.
- Prefer tiny fake objects over importing or constructing live Discord models.

## Known Technical Debt

- LLM provider model names and SDK behavior can drift over time. Verify provider changes against official provider docs before changing model IDs or request shapes.

## Operational Notes

- Slash command sync happens in `handlers.on_ready()`. `DISCORD_GUILD_ID` gives fast guild sync; otherwise global sync can take up to an hour.
- `DEV_SERVER_ID` controls dev-only command registration via `config.IS_DEV_SERVER_COMMAND`.
- `deploy.sh bootstrap` deploys to `/opt/frozbot`, preserves `.env`, `database.db`, `temp_media/`, virtual environments, caches, coverage output, and logs by default, reinstalls dependencies, and restarts the service. Use `bootstrap --copy-env` only to intentionally replace the deployed `.env`.
- `database.db` is local runtime data and is intentionally ignored by git.
- `temp_media/` is runtime retry media and should remain ignored.
