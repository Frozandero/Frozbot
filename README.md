## Discord IQ Bot (Python)

A Discord bot that provides IQ calculation and AI chat functionality through a configurable LLM provider. The bot can calculate deterministic, fake IQ values and answer questions with context-aware responses.

### Features
- Deterministic per-user IQ calculation using SHA-256 of stable identifiers
- Normal distribution with mean 100 and standard deviation 15
- AI chat functionality using the configured LLM provider with model fallback
- Context-aware responses using server, user, and message history
- Channel summarization for recent conversation context and explicit `/summarize` requests
- Rate limiting and priority-aware request queuing system
- Backend request queue with concurrent workers and owner cleanup
- Retry buttons that persist retry context across bot restarts while they are unexpired
- Defensive image, audio, and video attachment validation before model calls
- Structured JSON logs with request IDs, provider/model fields, and token usage
- Owner-only configuration commands
- Implemented as slash commands: `/iq`, `/ask`, `/config`, etc.

### Prerequisites
- Python 3.12+
- A Discord application and bot token with the following OAuth2 scopes when inviting:
  - `bot`
  - `applications.commands`
- Gemini, Mistral, xAI, or OpenRouter API key for AI chat functionality, depending on `LLM_PROVIDER`
- `google-genai>=2.3.0` is required for Gemini's Interactions API
- `mistralai>=2.0.0` is required for Mistral chat, vision, and optional image-generation-agent support
- `openrouter>=1.1.113` is required for OpenRouter chat and multimodal support

### Setup
1. Clone or open this project.
2. Create and activate a virtual environment (recommended):
   - Windows (PowerShell):
     ```powershell
     py -3 -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - macOS/Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a `.env` file in the project directory. You can start from `config.env.example`:
   ```bash
   copy config.env.example .env  # Windows PowerShell
   # or
   cp config.env.example .env    # macOS/Linux
   ```
   Then edit `.env` and set:
   ```env
   DISCORD_BOT_TOKEN=your-bot-token-here
   OWNER_ID=your-user-id-here
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=your-gemini-api-key-here
   # or use LLM_PROVIDER=mistral with MISTRAL_API_KEY
   # or use LLM_PROVIDER=xai with XAI_API_KEY
   # or use LLM_PROVIDER=openrouter with OPENROUTER_API_KEY
   # Optional: provide a test guild ID to sync commands instantly in one server
   # If omitted, commands are synced globally (can take up to 1 hour to appear)
   # DISCORD_GUILD_ID=123456789012345678
   # Optional: development server ID for testing
   # DEV_SERVER_ID=123456789012345678
   ```

### Running
From the project directory, run:
```bash
python bot.py
```

- If `DISCORD_GUILD_ID` is set, commands appear almost immediately in that server.
- If not set, commands sync globally and may take up to ~1 hour to appear.

For an Ubuntu/Debian systemd deployment, the first bootstrap can copy the
checkout's `.env` explicitly, while later redeploys preserve deployed secrets
and runtime state by default:
```bash
sudo bash deploy.sh bootstrap --copy-env  # first deployment
sudo bash deploy.sh bootstrap             # later code redeploys
```
See `DEPLOYMENT.md` for service management and override options.

### Commands

#### User Commands
- `/iq [user]` - Get the IQ of a user (or yourself if no user specified)
- `/ask <question> [image] [audio] [video]` - Ask the bot a question using AI, optionally with multimodal attachments supported by the configured provider/model
- `/summarize [depth] [refresh]` - Summarize recent messages in the current channel
- `/imagine <prompt> [image]` - Generate an image from a text prompt when the configured provider supports image generation and the configured account has access. Optionally include an image for reference/modification.

#### Owner Commands
- `/config` - View current bot configuration
- `/sethistorylimit [number]` - Set number of recent messages to fetch per user (1-50)
- `/setsearchdepth [number]` - Set how far back to search in channel history (100-10000)
- `/queuestatus` - View backend request queue status
- `/clearqueue` - Clear pending backend request queue entries
- `/refresh` - Refresh slash commands (dev server only)

### Configuration
The bot supports several configurable parameters that can be set via environment variables or owner commands:

- **Message History Limit**: Number of recent messages to fetch per user, skipping ones already in the raw channel context (default: 5). Only used when the Discord tools are off; with them on, the model asks `user_messages` instead.
- **Channel Summary Cache**: `/ask` and mention chat reuse a cached channel summary until more than `CHANNEL_SUMMARY_REFRESH_MESSAGES` new messages arrive (default: 10, capped at `CHANNEL_CONTEXT_LAST`) or it is older than `CHANNEL_SUMMARY_TTL_MIN` (default: 360). The newest messages are always sent raw, so the summary never leaves a gap.
- **Message History Search Depth**: How far back to search in channel history (default: 1000)
- **Ask Command Cooldown**: Rate limiting for non-owner users via `ASK_COMMAND_COOLDOWN_SECONDS` (default: 1800 seconds)
- **Imagine Command Cooldown**: Rate limiting for non-owner users via `IMAGINE_COMMAND_COOLDOWN_SECONDS` (default: 900 seconds)
- **LLM Provider**: Set `LLM_PROVIDER` to `gemini`, `mistral`, `xai`, `openrouter`, or `cloudflare`.
- **Cloudflare Workers AI**: `LLM_PROVIDER=cloudflare` with `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` uses `@cf/qwen/qwen3.8-27b` (reasoning effort `low` by default via `CLOUDFLARE_REASONING_EFFORT`) for chat and image input, falling back to `@cf/google/gemma-4-26b-a4b-it`; channel summaries use Gemma with thinking disabled. Requests go to the OpenAI-compatible REST endpoint, so no extra SDK is needed. Web search is a function tool backed by Mistral's hosted search (needs `MISTRAL_API_KEY`). If the free 10,000 daily Neurons are used up, Cloudflare is skipped until the 00:00 UTC reset and the next provider in `LLM_FALLBACK_PROVIDERS` answers.
- **Discord Tools (multi-turn)**: Messages in the prompt are labelled `#n`, and the model can fetch more context when it needs it instead of guessing: `view_media` (look at a labelled message's images, GIFs or video previews, e.g. "explain the above image"), `read_messages` (older history or the conversation around a message), `search_messages` (the channel's whole history by words, author, attachment/link type (`has`), mentioned user or pinned, 25 results per call with the total and an offset for the next page) and `user_messages` (a member's profile, what the bot remembers about them and their newest messages in the channel, out of all of them). Both use Discord's guild message search, always filtered to the current channel; when the search index is not ready (HTTP 202) or the request fails, they retry once and then scan the last `TOOLS_SEARCH_SCAN_MESSAGES` messages instead (default 500). Tools are read-only and stay in the channel the question was asked in. Because the model can fetch, the prompt carries only what the tools cannot provide (persona, time, server/channel, memories, custom emojis, the question, the replied-to message, the channel summary) plus the newest `TOOLS_CONTEXT_MESSAGES` channel messages (default 6, the bot's own replies included); people are listed by name, id and memories only. This short prompt is used only when every provider in the chain supports tools; otherwise the full context is sent. Questions that need no extra context still take one model call; each tool round re-sends the conversation. Configure under `[tools]` in `frozbot.toml` (`TOOLS_*`); `TOOLS_DISCORD_ENABLE=false` turns them off. OpenRouter and Cloudflare get all four tools; Mistral gets the three text tools.
- **Provider Interface**: Every provider implements `LLMProvider`. OpenAI-style chat providers (OpenRouter, Cloudflare) subclass `ChatAgentProvider` in `llm_providers/agent.py`, which runs the shared tool loop, model fallback, spend pause and logging, so each provider only implements how to send one request and encode images. Mistral keeps its own SDK loop behind the same interface.
- **Provider Fallbacks**: `LLM_FALLBACK_PROVIDERS` lists providers (comma-separated) tried in order after `LLM_PROVIDER` when a provider returns nothing. Each provider walks its own model list (`CLOUDFLARE_TEXT_MODELS`, `MISTRAL_TEXT_MODELS`, ...) first. Image inputs skip providers that cannot accept them, and `/imagine` uses the first provider that supports image generation.
- **Summary Providers**: `LLM_SUMMARY_PROVIDERS` sets a separate provider order for channel summaries (for example `cloudflare` only, so a capped main provider is not spent on summaries). Unset, summaries follow the main chain. `frozbot.toml` sends them to OpenRouter first, then Cloudflare.
- **Settings File**: `frozbot.toml` (or the path in `FROZBOT_CONFIG_FILE`) can hold any setting from `config.env.example`; `[section] key` maps to `SECTION_KEY`, and lists become comma-separated values. Anything set in `.env` or the environment overrides the file, so keep secrets and machine-specific overrides in `.env`.
- **Mistral Live Information**: Chat and image input use the pinned `mistralai-agents` SDK, with automatic, model-selected web search for changing facts. Replies are short and casual; source links are shown only when requested, with one or two relevant links. `MISTRAL_WEB_SEARCH_ENABLE=false` disables search; `MISTRAL_SEARCH_MODEL` uses the separately approved `mistral-medium-latest` for hosted search; Ministral chat models reject built-in connectors. The SDK runs locally; its search tool uses Mistral's documented Conversations API bridge with `store=False`, without creating remote agents. Channel summaries use direct async chat on the smallest configured Ministral model, with an 8-second best-effort deadline, and never search. Search calls are limited to three per model attempt.
- **Mistral Models**: Chat uses only the owner-approved `ministral-14b-latest`, `ministral-8b-latest`, `ministral-3b-latest`, `open-mistral-nemo`, `open-mistral-7b`, and `codestral-latest` models, in that default text fallback order. `MISTRAL_TEXT_MODELS` can reorder/subset this list; vision input uses only the three Ministral models. `MISTRAL_VISION_MODELS` is validated too; hosted search has a separate allowlist containing only `mistral-medium-latest`. Disallowed overrides are logged and ignored, with allowed defaults used when no valid entries remain.
- **Mistral Image Generation**: Set `MISTRAL_IMAGE_AGENT_ID` to a Mistral agent that has the `image_generation` tool enabled if you want `/imagine` with Mistral.
- **OpenRouter Models**: Override `OPENROUTER_TEXT_MODELS` and `OPENROUTER_MULTIMODAL_MODELS` with comma-separated fallback lists; `OPENROUTER_MULTIMODAL_INPUTS` says which inputs the multimodal models take (`image`, `video`; `frozbot.toml` sets `image` for DeepSeek). Both default to `minimax/minimax-m3:free`; the committed `frozbot.toml` uses `deepseek/deepseek-v4.1-flash-1214` as the main provider. Configure `OPENROUTER_AUDIO_MODELS` separately for an audio-capable model.
- **OpenRouter Routing**: `OPENROUTER_PROVIDER_*` settings build the request's `provider` object (`SORT`, `ALLOW_FALLBACKS`, `REQUIRE_PARAMETERS`, `DATA_COLLECTION`, `ZDR`, `ORDER`, `ONLY`, `IGNORE`, `QUANTIZATIONS`, `MAX_PRICE_PROMPT`/`COMPLETION`/`REQUEST`/`IMAGE`). `OPENROUTER_MAX_TOKENS` caps reply length.
- **Web Search and Web Fetch**: OpenRouter and Cloudflare models get two web tools. `web_search` runs on `WEB_SEARCH_BACKEND`: `searxng` queries a self-hosted [SearXNG](https://docs.searxng.org/) instance over its JSON API (`WEB_SEARCH_SEARXNG_URL`, default `http://127.0.0.1:8888`; no API key) and returns up to `WEB_SEARCH_MAX_RESULTS` results as title, URL and snippet, while `mistral` (the default) uses Mistral's hosted search and needs `MISTRAL_API_KEY`. `web_fetch` (`WEB_FETCH_ENABLE`) reads one public web page as text, cut to `WEB_FETCH_MAX_CHARS`: a link someone posted or a search result. It only requests public http/https addresses on the default ports (loopback, private and link-local addresses are refused, also after redirects and DNS lookups), only text pages, at most three per request. `WEB_FETCH_USER_AGENT` is the User-Agent it sends; `frozbot.toml` sets one that names the bot and its repository, because some sites (Wikipedia) answer 403 to a client without a contact URL. With `WEB_FETCH_RENDER=cloudflare` (set in `frozbot.toml`) the page is first loaded in Cloudflare's headless browser ([Browser Run](https://developers.cloudflare.com/browser-run/), the `content` quick action), so pages that build their content with JavaScript are readable; the same text extraction runs on the rendered HTML. It uses `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` (or a separate `WEB_FETCH_RENDER_API_TOKEN`), and the token needs the `Browser Rendering - Edit` permission. A fetch that meets the request-rate limit (Workers Free allows one browser request per 10 seconds, `WEB_FETCH_RENDER_INTERVAL_SECONDS`) waits for its turn and tries the browser again, once more after a 429, as long as its total wait stays within `WEB_FETCH_RENDER_MAX_WAIT_SECONDS` (default 12). The direct download is the fallback: when that wait would be longer, for the rest of the UTC day once the free 10 minutes of browser time are used, when the token is refused, and whenever the browser fails or returns no text. Summaries get neither tool.
- **SearXNG Setup**: `searxng/settings.yml` and `searxng/searxng.service` are the settings and systemd unit used with the [step-by-step SearXNG install](https://docs.searxng.org/admin/installation-searxng.html) (user `searxng`, source in `/usr/local/searxng/searxng-src`, virtualenv in `/usr/local/searxng/searx-pyenv` with `pip install granian`). Copy the settings to `/etc/searxng/settings.yml` with a fresh `secret_key`, install the unit and `systemctl enable --now searxng`. The instance listens on `127.0.0.1:8888` only, with `json` in `search.formats` (without it the API answers 403) and the rate limiter off; put access control in front of it before publishing it anywhere. Which engines answer depends on the server's address, so check `unresponsive_engines` in a JSON reply and adjust the `engines:` list. `general.contact_url` is what lets the Wikipedia engine load (Wikimedia requires a contact in the User-Agent); change it to your own URL.
- **OpenRouter Web Search and Spend Cap**: Like Cloudflare, OpenRouter models get the `web_search` and `web_fetch` function tools (`OPENROUTER_WEB_SEARCH_ENABLE`; see Web Search and Web Fetch); summaries never search. When the API key's spending limit is hit, OpenRouter is skipped until the reset time it reports and the next provider in the chain answers.
- **OpenRouter Reasoning**: Set `OPENROUTER_REASONING_EFFORT=none` to disable reasoning for models where it is optional. Other supported values are `minimal`, `low`, `medium`, `high`, `xhigh`, and `max`; leaving it unset uses the model default.
- **OpenRouter Image Generation**: Set `OPENROUTER_IMAGE_MODELS` to one or more image-output model slugs to enable `/imagine`; MiniMax M3 Free is text-output only.
- **Queue Concurrency**: Set `MAX_CONCURRENT_REQUESTS` and `REQUEST_DELAY_SECONDS` to control worker count and pacing.
- **Replied-To Media**: Mentioning the bot in a reply sends the replied-to message's images to the model: attachments, GIF-picker/Tenor/Giphy GIFs and image links, video preview frames, images in rich embeds (tweets, bot embeds) and forwarded messages, plus GIF/image links in the question itself. Link-preview images are skipped; the preview's author/title/description go into the context as a short text line instead. Up to `REPLY_MEDIA_MAX_IMAGES` (default 4); media that no configured model accepts is never downloaded, and anything failing validation is skipped. Embed images are downloaded only through Discord's CDN/media proxy.
- **Embed Text**: The bot reads link previews, tweets and bot embeds as text. Every message in the context (channel window, users' recent messages, channel summaries) shows its embeds as one `[embed: author | title | description]` line of up to 300 characters; the question and the replied-to message get up to 600 characters plus embed fields. When a mention contains a link whose preview has not arrived yet, the bot waits up to `LINK_EMBED_WAIT_SECONDS` (default 3) for it.
- **Image Size**: Images sent to models are downscaled to `MAX_IMAGE_INPUT_SIDE` pixels on the longest side (default 1024; vision models bill by resolution, and 1024 keeps screenshot text readable). Animated GIFs use their middle frame.
- **Media Input Limits**: Image inputs use `MAX_IMAGE_ATTACHMENT_BYTES`, `MAX_IMAGE_PIXELS`, and `ALLOWED_IMAGE_FORMATS`. Audio/video inputs use their corresponding `MAX_*_ATTACHMENT_BYTES` and `ALLOWED_*_FORMATS` settings.
- **Logging**: Set `LOG_LEVEL` to control structured JSON logs. Context text is logged as length/hash metadata, not previews.

### Notes
- This bot requires the Message Content intent for AI chat functionality.
- The IQ is not meant to be real or serious; it is purely for entertainment.
- AI responses are context-aware and include server, user, and message history information. The shared ask persona defaults to 1–3 direct sentences and favors irreverent humor, sarcasm, and playful roasting. Its hard limits are no racial or homophobic slurs and no stereotypes or generalizations about racial, ethnic or cultural groups; insults and edgy humor are otherwise allowed.
- `/ask`, mention chat, and `/summarize` share the channel summary helpers. Ask-style prompts separate stable bot policy from untrusted Discord context. They are ordered for the model provider's prompt cache: the persona, the web-search and Discord tool instructions and the server's custom emoji names (sorted, in their own untrusted block) come first and are the same for every request in a server; the `Current time:` line, the Discord context of the request and any web evidence follow. OpenRouter (and Cloudflare, when its API reports it) logs cached prompt tokens as `cached_input_tokens` on `provider_model_token_usage` and `provider_agent_completed` (per round in `cached_tokens_by_round`). Each Discord message appears once in a prompt: the question and replied-to message have their own sections, and per-user recent messages skip the raw channel window. With the Discord tools on, the prompt is shortened to what the tools cannot fetch (see Discord Tools).
- Rate limiting applies to non-owner users to prevent spam.
- Deprecated `ASK_COMMAND_COOLDOWN_MINUTES` and `IMAGINE_COMMAND_COOLDOWN_MINUTES` values are converted to seconds at startup with a warning. Use the `*_SECONDS` names going forward.
- The bot uses a backend-only UUID-based queue with configurable worker concurrency. Users see Discord's normal thinking state and then the final response; queue details are exposed only through owner-only admin commands.
- Channel memories for specific users are stored with stable Discord user IDs when available, while display names/usernames remain visible in LLM context so users can refer to recent participants naturally.
- The Gemini provider uses the Interactions API with `store=False`; Frozbot sends its own Discord context each turn instead of relying on server-side Gemini conversation state.
- Slash commands are registered from startup config. Set `ASK_ENABLE=false` or `IMAGINE_ENABLE=false` before startup or `/refresh` to hide those commands from Discord.
- If ElevenLabs is not configured, TTS options are omitted from slash commands.
- Gemini text/chat and image-generation fallback models can be overridden with `GEMINI_TEXT_IMAGE_MODELS` and `GEMINI_IMAGE_MODELS`.
- Mistral text/chat and `/ask` image-input fallback models can be overridden with `MISTRAL_TEXT_MODELS` and `MISTRAL_VISION_MODELS`.
- Mistral agent completions retry transient errors (including HTTP 429) up to three attempts per model call, with exponential backoff and a 3-second cap on each Retry-After wait. The existing per-model and overall request deadlines still apply. Retries keep the current session and search results. Successful search evidence is also reused across model fallbacks within the same request, without a shared cross-request cache; SDK failed-turn records are logged with their error codes before model fallback.
- Ask/retry requests use `ASK_REQUEST_TIMEOUT_SECONDS` (default 180 seconds) across provider fallbacks; `MISTRAL_TIMEOUT_SECONDS` bounds each complete agent attempt (default 60 seconds). Long answers are split into Discord messages so citations survive.
- Mistral `/imagine` retains its separate legacy Conversations API path and requires `MISTRAL_IMAGE_AGENT_ID`; otherwise Mistral is treated as chat and vision-input only.
- OpenRouter uses its native async Python SDK. It accepts validated image, audio, and video payloads for models that advertise those modalities, and its dedicated image API backs `/imagine` when `OPENROUTER_IMAGE_MODELS` is configured.
- `minimax/minimax-m3:free` currently advertises text, image, and video input with text output. It does not advertise audio input, despite the OpenRouter provider being able to encode audio for other compatible models.
