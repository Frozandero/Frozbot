"""Defensive multimodal attachment validation."""

import io
import logging
import mimetypes
import os
import re
import warnings
from typing import Callable, Iterable, Optional
from urllib.parse import urlsplit

from PIL import Image

import config
from llm_providers.base import BinaryMediaPart

logger = logging.getLogger(__name__)


class MediaValidationError(ValueError):
    """Raised when a multimodal attachment is unsafe or unsupported."""


class ImageValidationError(MediaValidationError):
    """Raised when an image input is unsafe or unsupported."""


_AUDIO_MIME_FORMATS = {
    "audio/aac": "aac",
    "audio/aiff": "aiff",
    "audio/flac": "flac",
    "audio/m4a": "m4a",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/mpeg": "mp3",
    "audio/ogg": "ogg",
    "audio/wav": "wav",
    "audio/x-aiff": "aiff",
    "audio/x-flac": "flac",
    "audio/x-m4a": "m4a",
    "audio/x-wav": "wav",
}

_VIDEO_MIME_FORMATS = {
    "video/mov": "mov",
    "video/mp4": "mp4",
    "video/mpeg": "mpeg",
    "video/quicktime": "mov",
    "video/webm": "webm",
}


def _allowed_formats() -> set[str]:
    return {
        fmt.strip().upper()
        for fmt in config.ALLOWED_IMAGE_FORMATS.split(",")
        if fmt.strip()
    }


def _allowed_media_formats(raw_value: str) -> set[str]:
    return {value.strip().lower() for value in raw_value.split(",") if value.strip()}


def _normalized_content_type(content_type: Optional[str]) -> Optional[str]:
    if not content_type:
        return None
    return content_type.split(";", 1)[0].strip().lower() or None


def _attachment_content_type(attachment: object) -> Optional[str]:
    content_type = _normalized_content_type(getattr(attachment, "content_type", None))
    if content_type and content_type != "application/octet-stream":
        return content_type

    filename = str(getattr(attachment, "filename", "") or "")
    guessed_type, _ = mimetypes.guess_type(filename)
    return _normalized_content_type(guessed_type)


def is_supported_media_attachment(attachment: object) -> bool:
    """Return whether an attachment looks like a supported input modality."""
    content_type = _attachment_content_type(attachment)
    return bool(
        content_type
        and content_type.startswith(("image/", "audio/", "video/"))
    )


def _media_format(
    *,
    content_type: str,
    filename: Optional[str],
    mime_formats: dict[str, str],
) -> Optional[str]:
    media_format = mime_formats.get(content_type)
    if media_format:
        return media_format

    extension = os.path.splitext(filename or "")[1].lower().lstrip(".")
    return extension or None


def validate_binary_media_bytes(
    media_bytes: bytes,
    *,
    source_name: str,
    content_type: str,
    filename: Optional[str] = None,
    request_id: Optional[str] = None,
) -> BinaryMediaPart:
    """Validate audio/video bytes and return a provider-neutral media part."""
    normalized_type = _normalized_content_type(content_type)
    if not normalized_type:
        raise MediaValidationError("Attachment has no recognized media type.")

    if normalized_type.startswith("audio/"):
        media_kind = "audio"
        max_bytes = config.MAX_AUDIO_ATTACHMENT_BYTES
        allowed_formats = _allowed_media_formats(config.ALLOWED_AUDIO_FORMATS)
        mime_formats = _AUDIO_MIME_FORMATS
    elif normalized_type.startswith("video/"):
        media_kind = "video"
        max_bytes = config.MAX_VIDEO_ATTACHMENT_BYTES
        allowed_formats = _allowed_media_formats(config.ALLOWED_VIDEO_FORMATS)
        mime_formats = _VIDEO_MIME_FORMATS
    else:
        raise MediaValidationError("Attachment is not supported audio or video.")

    if not media_bytes:
        raise MediaValidationError(f"{media_kind.title()} attachment is empty.")
    if len(media_bytes) > max_bytes:
        raise MediaValidationError(
            f"{media_kind.title()} is too large ({len(media_bytes)} bytes; max {max_bytes})."
        )

    media_format = _media_format(
        content_type=normalized_type,
        filename=filename,
        mime_formats=mime_formats,
    )
    if not media_format or media_format not in allowed_formats:
        allowed = ", ".join(sorted(allowed_formats))
        raise MediaValidationError(
            f"Unsupported {media_kind} format {media_format or 'unknown'}; allowed: {allowed}."
        )

    logger.info(
        "media_attachment_validated",
        extra={
            "request_id": request_id,
            "source_name": source_name,
            "content_type": normalized_type,
            "media_kind": media_kind,
            "media_format": media_format,
            "media_bytes": len(media_bytes),
        },
    )
    return BinaryMediaPart(
        data=bytes(media_bytes),
        mime_type=normalized_type,
        filename=filename,
    )


def validate_image_bytes(
    image_bytes: bytes,
    *,
    source_name: str,
    content_type: Optional[str] = None,
    request_id: Optional[str] = None,
    max_side: Optional[int] = None,
) -> Image.Image:
    """Validate raw image bytes and return a loaded RGB PIL image.

    Animated images use their middle frame (first frames are often blank or a
    fade-in). With max_side, the image is downscaled to fit that many pixels
    on its longest side; vision models bill by resolution.
    """
    if content_type and not content_type.lower().startswith("image/"):
        raise ImageValidationError("Attachment is not an image.")

    max_bytes = config.MAX_IMAGE_ATTACHMENT_BYTES
    if len(image_bytes) > max_bytes:
        raise ImageValidationError(
            f"Image is too large ({len(image_bytes)} bytes; max {max_bytes})."
        )

    allowed_formats = _allowed_formats()
    max_pixels = config.MAX_IMAGE_PIXELS

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(image_bytes)) as verify_image:
                image_format = (verify_image.format or "").upper()
                if image_format not in allowed_formats:
                    allowed = ", ".join(sorted(allowed_formats))
                    raise ImageValidationError(
                        f"Unsupported image format {image_format or 'unknown'}; allowed: {allowed}."
                    )

                width, height = verify_image.size
                if width <= 0 or height <= 0:
                    raise ImageValidationError("Image has invalid dimensions.")

                pixel_count = width * height
                if pixel_count > max_pixels:
                    raise ImageValidationError(
                        f"Image has too many pixels ({pixel_count}; max {max_pixels})."
                    )

                verify_image.verify()

            with Image.open(io.BytesIO(image_bytes)) as loaded_image:
                frame_count = getattr(loaded_image, "n_frames", 1) or 1
                if frame_count > 1:
                    loaded_image.seek(frame_count // 2)
                loaded_image.load()
                image = loaded_image.convert("RGB")
            original_size = image.size
            if max_side and max(image.size) > max_side:
                image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    except ImageValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageValidationError("Image dimensions are unsafe.") from exc
    except Exception as exc:
        raise ImageValidationError("Attachment could not be decoded as a valid image.") from exc

    logger.info(
        "image_attachment_validated",
        extra={
            "request_id": request_id,
            "source_name": source_name,
            "content_type": content_type,
            "image_format": image_format,
            "image_width": image.width,
            "image_height": image.height,
            "original_width": original_size[0],
            "original_height": original_size[1],
            "frame_count": frame_count,
            "image_bytes": len(image_bytes),
        },
    )
    return image


async def read_validated_attachment(
    attachment: object,
    *,
    source_name: str,
    request_id: Optional[str] = None,
) -> Image.Image:
    """Read and validate a Discord attachment as an image."""
    content_type = getattr(attachment, "content_type", None)
    size = getattr(attachment, "size", None)
    if size is not None and int(size) > config.MAX_IMAGE_ATTACHMENT_BYTES:
        raise ImageValidationError(
            f"Image is too large ({size} bytes; max {config.MAX_IMAGE_ATTACHMENT_BYTES})."
        )

    read = getattr(attachment, "read", None)
    if not callable(read):
        raise ImageValidationError("Attachment cannot be read.")

    image_bytes = await read()
    return validate_image_bytes(
        image_bytes,
        source_name=source_name,
        content_type=content_type,
        request_id=request_id,
    )


def model_media_type(content_type: str) -> str:
    """The media type a model receives: images are always re-encoded as JPEG."""
    return "image/jpeg" if content_type.startswith("image/") else content_type


async def read_validated_media_attachment(
    attachment: object,
    *,
    source_name: str,
    request_id: Optional[str] = None,
    supports_media_type: Optional[Callable[[str], bool]] = None,
) -> object:
    """Read and validate an image, audio, or video Discord attachment for a model.

    The provider support check runs before anything is downloaded, and images
    are downscaled to MAX_IMAGE_INPUT_SIDE.
    """
    content_type = _attachment_content_type(attachment)
    if not content_type:
        raise MediaValidationError("Attachment has no recognized media type.")
    if supports_media_type is not None and not supports_media_type(
        model_media_type(content_type)
    ):
        media_kind = content_type.split("/", 1)[0]
        raise MediaValidationError(
            f"The configured provider does not support {media_kind} input."
        )

    if content_type.startswith("image/"):
        size = getattr(attachment, "size", None)
        if size is not None and int(size) > config.MAX_IMAGE_ATTACHMENT_BYTES:
            raise ImageValidationError(
                f"Image is too large ({size} bytes; max {config.MAX_IMAGE_ATTACHMENT_BYTES})."
            )
        read = getattr(attachment, "read", None)
        if not callable(read):
            raise ImageValidationError("Attachment cannot be read.")
        image_bytes = await read()
        return validate_image_bytes(
            image_bytes,
            source_name=source_name,
            content_type=content_type,
            request_id=request_id,
            max_side=config.MAX_IMAGE_INPUT_SIDE,
        )

    if content_type.startswith("audio/"):
        max_bytes = config.MAX_AUDIO_ATTACHMENT_BYTES
    elif content_type.startswith("video/"):
        max_bytes = config.MAX_VIDEO_ATTACHMENT_BYTES
    else:
        raise MediaValidationError("Only image, audio, and video attachments are supported.")

    size = getattr(attachment, "size", None)
    if size is not None and int(size) > max_bytes:
        media_kind = content_type.split("/", 1)[0]
        raise MediaValidationError(
            f"{media_kind.title()} is too large ({size} bytes; max {max_bytes})."
        )

    read = getattr(attachment, "read", None)
    if not callable(read):
        raise MediaValidationError("Attachment cannot be read.")

    media_bytes = await read()
    return validate_binary_media_bytes(
        media_bytes,
        source_name=source_name,
        content_type=content_type,
        filename=getattr(attachment, "filename", None),
        request_id=request_id,
    )


# Images in embeds (Tenor/Giphy GIFs, pasted image links, link previews) are
# fetched only through Discord's own CDN or media proxy, never from the original
# third-party URL, so a message cannot make the bot request arbitrary hosts.
_DISCORD_MEDIA_HOSTS = {"cdn.discordapp.com", "media.discordapp.net"}
_DISCORD_PROXY_HOST = re.compile(r"^images-ext-\d+\.discordapp\.net$")
# Which embed images are worth sending. image/gifv: the thumbnail is the content
# itself (a pasted image or GIF). video: the thumbnail is a preview frame.
# rich (tweets, bot embeds): the main image is usually the content. Link
# previews (article/link) are skipped: their image is mostly decorative and
# their title/description reach the model as text instead.
_THUMBNAIL_EMBED_TYPES = {"image", "gifv", "video"}
_MAIN_IMAGE_EMBED_TYPES = {"image", "gifv", "video", "rich"}
EMBED_MEDIA_FETCH_TIMEOUT_SECONDS = 10


def is_discord_media_url(url: Optional[str]) -> bool:
    """Return whether a URL points at Discord's CDN or media proxy over HTTPS."""
    if not url:
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and (
        host in _DISCORD_MEDIA_HOSTS or bool(_DISCORD_PROXY_HOST.match(host))
    )


def embed_image_urls(embed: object) -> list[str]:
    """Return Discord-proxied still-image URLs that show an embed's content."""
    candidates: list[Optional[str]] = []
    embed_type = getattr(embed, "type", None)
    if embed_type in _MAIN_IMAGE_EMBED_TYPES:
        image = getattr(embed, "image", None)
        candidates.append(getattr(image, "proxy_url", None) or getattr(image, "url", None))
    if embed_type in _THUMBNAIL_EMBED_TYPES:
        thumbnail = getattr(embed, "thumbnail", None)
        candidates.append(
            getattr(thumbnail, "proxy_url", None) or getattr(thumbnail, "url", None)
        )
    urls: list[str] = []
    for url in candidates:
        if url and is_discord_media_url(url) and url not in urls:
            urls.append(url)
    return urls


async def fetch_discord_media_bytes(
    url: str,
    *,
    max_bytes: int,
    timeout: float = EMBED_MEDIA_FETCH_TIMEOUT_SECONDS,
) -> tuple[bytes, Optional[str]]:
    """Download a Discord CDN/proxy URL with a size cap; return (bytes, content type)."""
    if not is_discord_media_url(url):
        raise MediaValidationError("Embed media is not hosted by Discord.")
    import aiohttp

    client_timeout = aiohttp.ClientTimeout(total=timeout)
    async with aiohttp.ClientSession(timeout=client_timeout) as session:
        async with session.get(url, allow_redirects=False) as response:
            if response.status != 200:
                raise MediaValidationError(f"Embed media request failed ({response.status}).")
            if response.content_length and response.content_length > max_bytes:
                raise MediaValidationError(
                    f"Embed media is too large ({response.content_length} bytes; max {max_bytes})."
                )
            data = bytearray()
            async for chunk in response.content.iter_chunked(64 * 1024):
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise MediaValidationError(
                        f"Embed media is too large (over {max_bytes} bytes)."
                    )
            return bytes(data), _normalized_content_type(response.headers.get("Content-Type"))


def _message_sources(message: object) -> list[object]:
    """The message itself plus any forwarded-message snapshots it carries."""
    return [message, *(getattr(message, "message_snapshots", None) or [])]


async def collect_message_media(
    message: object,
    *,
    source_name: str,
    max_parts: int,
    include_attachments: bool = True,
    supports_media_type: Optional[Callable[[str], bool]] = None,
    request_id: Optional[str] = None,
    fetch: Optional[Callable] = None,
) -> list:
    """Best-effort media from a message's attachments, embeds and forwards.

    Unlike the user's own attachments, problems here are logged and skipped
    rather than rejecting the request.
    """
    fetch = fetch or fetch_discord_media_bytes
    parts: list = []
    seen_urls: set[str] = set()

    def supported(media_type: str) -> bool:
        return supports_media_type is None or supports_media_type(media_type)

    def skip(reason: str, error: Optional[BaseException] = None) -> None:
        logger.warning(
            "message_media_skipped",
            extra={
                "request_id": request_id,
                "source_name": source_name,
                "reason": reason,
                "error_type": type(error).__name__ if error else None,
                "error_message": str(error)[:200] if error else None,
            },
        )

    for source in _message_sources(message):
        attachments: Iterable = getattr(source, "attachments", None) or []
        for attachment in attachments if include_attachments else []:
            if len(parts) >= max_parts:
                return parts
            if not is_supported_media_attachment(attachment):
                continue
            content_type = _attachment_content_type(attachment) or ""
            # Never download media no configured model can take.
            if not supported(model_media_type(content_type)):
                skip(f"unsupported_{content_type.split('/', 1)[0]}")
                continue
            url = getattr(attachment, "url", None)
            if url:
                seen_urls.add(url)
            proxy_url = getattr(attachment, "proxy_url", None)
            if proxy_url:
                seen_urls.add(proxy_url)
            try:
                parts.append(
                    await read_validated_media_attachment(
                        attachment, source_name=source_name, request_id=request_id
                    )
                )
            except Exception as exc:
                skip("attachment_invalid", exc)

        for embed in getattr(source, "embeds", None) or []:
            if not supported("image/jpeg"):
                break
            for url in embed_image_urls(embed):
                if len(parts) >= max_parts:
                    return parts
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                try:
                    data, content_type = await fetch(
                        url, max_bytes=config.MAX_IMAGE_ATTACHMENT_BYTES
                    )
                    parts.append(
                        validate_image_bytes(
                            data,
                            source_name=source_name,
                            # Pillow checks the real format; ignore odd proxy types.
                            content_type=(
                                content_type
                                if content_type and content_type.startswith("image/")
                                else None
                            ),
                            request_id=request_id,
                            max_side=config.MAX_IMAGE_INPUT_SIDE,
                        )
                    )
                    # One image per embed: the main image, else the thumbnail.
                    break
                except Exception as exc:
                    skip("embed_image_invalid", exc)
    return parts
