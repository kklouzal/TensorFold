"""CPU image inputs canonicalized to immutable, oriented RGB pixels."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import math
import struct
import sys
import threading
import time
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field
from collections.abc import Iterator
from typing import Any
from urllib.parse import unquote_to_bytes

from .images_http import MEDIA_TYPES, ImageInputError, fetch_image

_DETAILS = {"auto", "low", "high"}
_FORMATS = tuple(MEDIA_TYPES.values())
_MEDIA = {"image", "images", "image_url", "input_image", "audio", "input_audio", "video", "video_url"}


@dataclass(frozen=True, slots=True)
class ImageLimits:
    max_images: int | None = 4
    max_encoded_bytes: int = 10 * 1024 * 1024
    max_total_encoded_bytes: int = 20 * 1024 * 1024
    max_dimension: int = 8192
    max_pixels: int = 16 * 1024 * 1024
    max_total_pixels: int | None = 32 * 1024 * 1024
    timeout_seconds: float = 10.0
    total_timeout_seconds: float = 30.0      # seconds of URL fetching per request (decode work is bounded by pixels)
    max_redirects: int = 3
    max_url_chars: int = 4096
    max_visual_tokens: int = 4096        # the tokens a request's images share (CUDA Qwen: --vision-image-tokens)

    max_source_pixels: int | None = None  # opt in to resizing before retaining decoded RGB
    # the request's decode work: source pixels (before any resize) summed over its images, checked from each image's
    # header before it is decoded; None leaves decode work to the count and decoded-pixel limits
    max_total_source_pixels: int | None = None

    def __post_init__(self) -> None:
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if value is None and name in {"max_images", "max_source_pixels", "max_total_pixels",
                                          "max_total_source_pixels"}:
                continue
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or value < 0 or (name != "max_redirects" and value == 0)):
                raise ValueError(f"{name} must be finite and positive, except zero redirects")
            if name not in {"timeout_seconds", "total_timeout_seconds"} and not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")


DEFAULT_LIMITS = ImageLimits()


def _count_error(limits: ImageLimits) -> ImageInputError:
    return ImageInputError(
        f"a request supports at most {limits.max_images} images across the full message history, "
        "including prior turns; remove older image content, start a new conversation, or restart the server "
        "with --vision-max-images N to raise the count limit (other image limits still apply)")


@dataclass(frozen=True, slots=True)
class ImageSource:
    url: str
    detail: str = "auto"


@dataclass(frozen=True, slots=True)
class ImageInput:
    width: int
    height: int
    pixels: bytes
    detail: str = "auto"
    content_hash: str = field(init=False)

    def __post_init__(self) -> None:
        if (not isinstance(self.pixels, bytes)
                or any(type(size) is not int or not 0 < size < 2**32 for size in (self.width, self.height))
                or len(self.pixels) != self.width * self.height * 3
                or not isinstance(self.detail, str) or self.detail not in _DETAILS):
            raise ImageInputError("image input requires RGB bytes, matching dimensions and valid detail")
        digest = hashlib.sha256(b"providerone-rgb-v1\0" + struct.pack(">II", self.width, self.height))
        digest.update(self.pixels)
        object.__setattr__(self, "content_hash", digest.hexdigest())

    def to_pil(self):
        """Return a fresh mutable RGB image; cached pixels remain immutable."""
        image, _ = _pillow()
        return image.frombytes("RGB", (self.width, self.height), self.pixels)


@dataclass(frozen=True, slots=True)
class KnownImage:
    """What a server keeps of an inline image it prepared: ``item`` (immutable; what ``iter_images`` yields for the same
    source again) and what the image counted against a request's limits."""

    item: Any
    encoded_bytes: int
    source_pixels: int
    pixels: int


class ImageCache:
    """Prepared inline images by their source (the data URL and detail, compared whole), so an image that every turn of
    a conversation sends again is not decoded and resized again. Bounded by the bytes of the entries kept, least
    recently used first. Thread-safe; two requests that bring a new image at once both prepare it. URLs of remote
    images are never kept: their content may change. One cache serves one frontend: how an image is prepared
    (``ImageLimits``' per-image size bounds) is not part of its key."""

    ENTRY_BYTES = 1 << 10        # an entry's Python objects besides its URL and pixels

    def __init__(self, max_bytes: int) -> None:
        self._items: OrderedDict[ImageSource, tuple[KnownImage, int]] = OrderedDict()
        self._lock = threading.Lock()
        self.max_bytes, self.held = max_bytes, 0
        self.hits = self.misses = 0

    def get(self, source: ImageSource) -> KnownImage | None:
        with self._lock:
            found = self._items.get(source)
            if found is None:
                self.misses += 1
                return None
            self._items.move_to_end(source)
            self.hits += 1
            return found[0]

    def put(self, source: ImageSource, known: KnownImage, item_bytes: int) -> None:
        if not source.url.startswith("data:"):
            return
        size = sys.getsizeof(source.url) + item_bytes + self.ENTRY_BYTES     # a header may make the URL wide
        with self._lock:
            old = self._items.pop(source, None)
            self.held -= 0 if old is None else old[1]
            if size > self.max_bytes:
                return
            self._items[source] = known, size
            self.held += size
            while self.held > self.max_bytes:
                self.held -= self._items.popitem(last=False)[1][1]

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "entries": len(self._items), "bytes": self.held}


def _pillow():
    try:
        from PIL import Image, ImageOps
    except ImportError:
        raise ImageInputError("image inputs require Pillow; install providerone[vision]") from None
    return Image, ImageOps


def _source(value: Any, limits: ImageLimits, allow_urls: bool) -> ImageSource:
    if not isinstance(value, dict) or not isinstance(value.get("url"), str) or not value["url"]:
        raise ImageInputError("image_url must contain a non-empty url string")
    detail = value.get("detail", "auto")
    if not isinstance(detail, str) or detail not in _DETAILS:
        raise ImageInputError("image detail must be auto, low or high")
    source = ImageSource(value["url"], detail)
    _check_source(source, limits, allow_urls)
    return source


def _check_source(source: ImageSource, limits: ImageLimits, allow_urls: bool = False) -> None:
    if not isinstance(source, ImageSource) or not isinstance(source.url, str) or not source.url:
        raise ImageInputError("image source must contain a non-empty URL")
    if not isinstance(source.detail, str) or source.detail not in _DETAILS:
        raise ImageInputError("image detail must be auto, low or high")
    if source.url.startswith("data:"):
        if len(source.url) > limits.max_encoded_bytes * 3 + 256:
            raise ImageInputError("image data URL exceeds the encoded byte limit")
    elif not source.url.startswith("https://"):
        raise ImageInputError("images require data URLs or public HTTPS URLs")
    elif not allow_urls:
        raise ImageInputError("image URLs are off on this server; send the image as a data URL, or start the server "
                              "with --vision-urls")
    elif len(source.url) > limits.max_url_chars:
        raise ImageInputError("image URL is too long")


def split_images(messages: list[dict[str, Any]], *, limits: ImageLimits = DEFAULT_LIMITS, allow_urls: bool = False,
                 allow_videos: bool = False, video_limits=None, allow_audio: bool = False,
                 audio_limits=None) -> tuple[list[dict[str, Any]], list[ImageSource]]:
    """Preserve ordered parts, replacing user and tool-result image URLs with processor image markers; ``allow_videos``:
    also ``video_url`` parts (``VideoSource`` among the sources, a video marker in the template)."""
    if not isinstance(messages, list) or not messages:
        raise ImageInputError("messages must be a non-empty list")
    output, sources = [], []
    image_count = 0
    for message in messages:
        if not isinstance(message, dict):
            raise ImageInputError("each message must be an object")
        role = message.get("role")
        if not isinstance(role, str) or role not in {"system", "developer", "user", "assistant", "tool"}:
            raise ImageInputError("invalid message role")
        if any(message.get(key) for key in _MEDIA):
            raise ImageInputError("images must be image_url parts in user or tool message content")
        content = message.get("content")
        if content is None or isinstance(content, str):
            output.append(dict(message))
            continue
        if not isinstance(content, list):
            raise ImageInputError("message content must be text or an array of content parts")
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise ImageInputError("each content part must be an object")
            kind = part.get("type")
            if kind == "text":
                if not isinstance(part.get("text"), str) or any(part.get(key) for key in _MEDIA):
                    raise ImageInputError("text parts must contain a text string without media")
                parts.append(dict(part))
            elif kind == "input_audio" and allow_audio:
                from .audio import DEFAULT_AUDIO_LIMITS, audio_source

                if role != "user":
                    raise ImageInputError("input_audio parts are supported only in user messages")
                if any(part.get(key) for key in _MEDIA - {"input_audio"}):
                    raise ImageInputError("input_audio parts cannot contain other media")
                sources.append(audio_source(part.get("input_audio"),
                                            DEFAULT_AUDIO_LIMITS if audio_limits is None else audio_limits))
                parts.append({"type": "audio"})
            elif kind == "video_url" and allow_videos:
                from .videos import DEFAULT_VIDEO_LIMITS, VideoSource, video_source

                current_video_limits = DEFAULT_VIDEO_LIMITS if video_limits is None else video_limits

                if role != "user":
                    raise ImageInputError("video_url parts are supported only in user messages")
                if any(part.get(key) for key in _MEDIA - {"video_url"}):
                    raise ImageInputError("video_url parts cannot contain other media")
                videos = sum(isinstance(s, VideoSource) for s in sources)
                if videos >= current_video_limits.max_videos:
                    raise ImageInputError(f"a request supports at most {current_video_limits.max_videos} videos")
                sources.append(video_source(part.get("video_url"), current_video_limits, allow_urls))
                parts.append({"type": "video"})
            elif kind == "image_url":
                if role not in ("user", "tool"):
                    raise ImageInputError("image_url parts are supported only in user and tool messages")
                if any(part.get(key) for key in _MEDIA - {"image_url"}):
                    raise ImageInputError("image_url parts cannot contain other media")
                if limits.max_images is not None and image_count >= limits.max_images:
                    raise _count_error(limits)
                source = _source(part.get("image_url"), limits, allow_urls)
                sources.append(source)
                image_count += 1
                parts.append({"type": "image", "detail": source.detail})
            else:
                allowed = ["text", "image_url", *(["video_url"] if allow_videos else []),
                           *(["input_audio"] if allow_audio else [])]
                missing = [name for name, admitted in (("audio", allow_audio), ("video", allow_videos)) if not admitted]
                unsupported = (f"; {' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} unsupported"
                               if missing else "")
                raise ImageInputError(f"content parts must be {', '.join(allowed[:-1])} or {allowed[-1]}{unsupported}")
        output.append({**message, "content": parts})
    return output, sources


def _data_payload(url: str, max_bytes: int) -> tuple[int, bool]:
    """(where the data URL's payload starts, whether it is base64), refused if it is too long for ``max_bytes``."""
    comma = url.find(",", 0, 257)                # after a header of at most 256 characters
    if comma < 0:
        raise ImageInputError("invalid image data URL")
    media = url[5:comma].split(";")
    if len(media) > 2 or (len(media) == 2 and media[1].lower() != "base64"):
        raise ImageInputError("image data URL supports only optional base64 encoding")
    max_chars = 4 * ((max_bytes + 2) // 3) if len(media) == 2 else max_bytes * 3
    if len(url) - comma - 1 > max_chars:
        raise ImageInputError("image data URL exceeds the encoded byte limit")
    return comma + 1, len(media) == 2


def _data_bytes(url: str, max_bytes: int) -> bytes:
    start, encoded = _data_payload(url, max_bytes)
    payload = url[start:]
    if not payload.isascii():
        raise ImageInputError("invalid image data URL encoding")
    try:
        if encoded:
            data = base64.b64decode(payload, validate=True)
        else:
            data = unquote_to_bytes(payload)
    except (ValueError, binascii.Error):
        raise ImageInputError("invalid image data URL encoding") from None
    if not data or len(data) > max_bytes:
        raise ImageInputError("image is empty or exceeds the encoded byte limit")
    return data


def _check_pixels(source_pixels: int, pixels: int, limits: ImageLimits, remaining_pixels: int | None,
                  remaining_source_pixels: int | None) -> None:
    """Refuse an image past the per-image source limit or the request's remaining budgets."""
    if limits.max_source_pixels is not None and source_pixels > limits.max_source_pixels:
        raise ImageInputError("image dimensions exceed the decoded pixel limit at source resolution")
    if remaining_source_pixels is not None and source_pixels > remaining_source_pixels:
        raise ImageInputError(f"the request's images exceed {limits.max_total_source_pixels:,} source pixels across the "
                              "full message history, including prior turns; remove older image content or send smaller "
                              "images")
    if remaining_pixels is not None and pixels > remaining_pixels:
        raise ImageInputError("image dimensions exceed the decoded pixel limit for the full message history")


def _decode(data: bytes, detail: str, limits: ImageLimits, remaining_pixels: int | None,
            remaining_source_pixels: int | None = None) -> tuple[ImageInput, int]:
    """(decoded image, its source pixel count), refused before decoding past the request's remaining budgets."""
    image, image_ops = _pillow()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", image.DecompressionBombWarning)
            with image.open(io.BytesIO(data), formats=_FORMATS) as source:
                width, height = source.size
                pixels = width * height
                if min(width, height) <= 0:
                    raise ImageInputError("image dimensions must be positive")
                _check_pixels(pixels, 0, limits, None, remaining_source_pixels)
                resize = max(width, height) > limits.max_dimension or pixels > limits.max_pixels
                if resize:
                    if limits.max_source_pixels is None:
                        raise ImageInputError("image dimensions exceed the decoded pixel limit")
                    scale = min(limits.max_dimension / max(width, height), math.sqrt(limits.max_pixels / pixels))
                    target = max(1, int(width * scale)), max(1, int(height * scale))
                else:
                    target = width, height
                _check_pixels(pixels, target[0] * target[1], limits, remaining_pixels, None)
                if getattr(source, "n_frames", 1) != 1:
                    raise ImageInputError("animated and multipage images are unsupported; send a single frame")
                source.verify()
            with image.open(io.BytesIO(data), formats=_FORMATS) as source:
                if resize and source.format == "JPEG":
                    source.draft(None, target)
                source.load()
                if resize and source.getexif().get(274) in (5, 6, 7, 8):
                    target = target[::-1]
                oriented = image_ops.exif_transpose(source)
                if "A" in oriented.getbands() or "transparency" in oriented.info:
                    rgba = oriented.convert("RGBA")
                    rgb = image.new("RGB", oriented.size, "white")
                    rgb.paste(rgba, mask=rgba.getchannel("A"))
                else:
                    rgb = oriented.convert("RGB")
                if resize:
                    rgb = rgb.resize(target, image.Resampling.LANCZOS)
                return ImageInput(rgb.width, rgb.height, rgb.tobytes(), detail), pixels
    except ImageInputError:
        raise
    except (OSError, ValueError, SyntaxError, image.DecompressionBombWarning, image.DecompressionBombError):
        raise ImageInputError("image bytes are invalid or unsupported; use JPEG, PNG or WebP") from None


def load_images(sources: list[ImageSource], *, limits: ImageLimits = DEFAULT_LIMITS, allow_urls: bool = False
                ) -> list[ImageInput]:
    """Load decoded images without changing the caller's preparation interface."""
    return list(iter_images(sources, limits=limits, allow_urls=allow_urls))


def iter_images(sources: list[ImageSource], *, limits: ImageLimits = DEFAULT_LIMITS, allow_urls: bool = False
                ) -> Iterator[ImageInput]:
    """Decode one image at a time under the request's upload and decode limits (``iter_known_images``)."""
    for _source, known in iter_known_images(sources, None, limits=limits, allow_urls=allow_urls):
        image = known.item
        del known
        yield image
        del image


def iter_known_images(sources: list[ImageSource], cache: ImageCache | None, *, limits: ImageLimits = DEFAULT_LIMITS,
                      allow_urls: bool = False) -> Iterator[tuple[ImageSource, KnownImage]]:
    """Each source with what ``cache`` keeps of it, or else with its image decoded now (``item``: an ``ImageInput``; the
    caller keeps what it makes of it), one at a time, under the same limits either way: what a request may send does
    not depend on what the server remembers.

    ``total_timeout_seconds`` bounds the time spent fetching image URLs (a slow or stalling remote source), summed
    over the request's URL images. Inline data URLs and decoding are bounded by the byte and pixel limits
    (``max_total_source_pixels`` where a frontend admits history by context instead of by count), not by time: a
    deadline over decode work refused a conversation once its history held enough images for the server's CPU at
    that moment, and it kept refusing every later turn of that conversation (its history only grows). The caller's
    work between yields (the frontend's preprocessing) is never charged to this iterator either."""
    if not isinstance(sources, (list, tuple)) or (limits.max_images is not None and len(sources) > limits.max_images):
        raise _count_error(limits)
    total_bytes, total_pixels, source_pixels = 0, 0, 0
    fetch_left = limits.total_timeout_seconds          # seconds of URL fetching left for this request
    for source in sources:
        _check_source(source, limits, allow_urls)
        remaining = min(limits.max_encoded_bytes, limits.max_total_encoded_bytes - total_bytes)
        if remaining <= 0:
            raise ImageInputError("image request exceeds the total encoded byte limit")
        remaining_pixels = None if limits.max_total_pixels is None else limits.max_total_pixels - total_pixels
        remaining_source = (None if limits.max_total_source_pixels is None
                            else limits.max_total_source_pixels - source_pixels)
        inline = source.url.startswith("data:")
        known = cache.get(source) if cache is not None and inline else None
        if known is not None:
            _data_payload(source.url, remaining)             # ``_data_bytes``' refusals, in its order
            if known.encoded_bytes > remaining:
                raise ImageInputError("image is empty or exceeds the encoded byte limit")
            _check_pixels(known.source_pixels, known.pixels, limits, remaining_pixels, remaining_source)
        else:
            if inline:
                data = _data_bytes(source.url, remaining)
            else:
                if fetch_left <= 0:
                    raise ImageInputError("image request exceeds the total time limit for fetching image URLs")
                started = time.monotonic()
                try:
                    data, _ = fetch_image(source.url, max_bytes=remaining,
                                          deadline=started + min(fetch_left, limits.timeout_seconds),
                                          max_redirects=limits.max_redirects, max_url_chars=limits.max_url_chars)
                finally:
                    fetch_left -= time.monotonic() - started
            decoded, pixels = _decode(data, source.detail, limits, remaining_pixels, remaining_source)
            known = KnownImage(decoded, len(data), pixels, decoded.width * decoded.height)
            del data, decoded
        total_bytes += known.encoded_bytes
        source_pixels += known.source_pixels
        total_pixels += known.pixels
        yield source, known
        del known
