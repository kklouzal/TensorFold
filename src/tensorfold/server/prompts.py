"""Prepare bounded text or image prompts before queueing GPU work."""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, replace
import threading
from typing import Any

from tensorfold.server.errors import CapacityError, RequestError, refusal
from tensorfold.server.messages import _normalize_tool_call_arguments, normalize_messages
from tensorfold.vision.images import DEFAULT_LIMITS, ImageLimits


@dataclass
class RenderedPrompt:
    tokens: list[int]
    history_len: int = 0
    vision: Any = None


def has_images(messages):
    return any(isinstance(m, dict) and isinstance(m.get('content'), list)
               and any(isinstance(p, dict) and p.get('type') in ('image_url', 'video_url', 'input_audio') for p in m['content'])
               for m in messages or [])


IMAGE_SLOTS = threading.BoundedSemaphore(16)      # requests decoding and processing images at once (host memory)
IMAGE_WAITERS = threading.BoundedSemaphore(128)   # requests waiting for a slot; past that, refused at once
IMAGE_WAIT_S = 60.0
# with a vision frontend's own ``image_limits`` (many images sharing a larger token budget), a request with more
# than one image decodes and processes them alone: one such request's host memory at a time
MANY_IMAGES = threading.BoundedSemaphore(1)


def image_slot():
    """Hold one image-preparation slot, or refuse with 503 when the queue is full or the wait runs out."""
    if not IMAGE_WAITERS.acquire(blocking=False):
        raise CapacityError('image request queue is full; retry shortly')
    try:
        if not IMAGE_SLOTS.acquire(timeout=IMAGE_WAIT_S):
            raise CapacityError('image processing capacity is busy; retry shortly')
    finally:
        IMAGE_WAITERS.release()
    return IMAGE_SLOTS


def prepare_images(frontend, messages, render, *, context_limit=None, limits: ImageLimits = DEFAULT_LIMITS,
                   max_visual_tokens: int | None = None):
    from tensorfold.vision.images import ImageInputError, ImageSource, iter_images, load_images, split_images

    if frontend is None:
        raise RequestError('image input requires a supported vision checkpoint served with --vision')
    allow_urls = bool(getattr(frontend, 'allow_urls', False))
    videos = bool(getattr(frontend, 'videos', False))       # a frontend that encodes video frames too
    prepare = getattr(frontend, 'prepare_messages', None)
    if callable(prepare):
        slot = image_slot()
        if not MANY_IMAGES.acquire(timeout=IMAGE_WAIT_S):
            slot.release()
            raise CapacityError('multimodal processing capacity is busy; retry shortly')
        try:
            prepared = prepare(messages, render, max_prompt_tokens=context_limit,
                               max_visual_tokens=max_visual_tokens, image_limits=limits)
        except (ImageInputError, ValueError, ImportError) as exc:
            raise refusal(str(exc)) from exc
        finally:
            MANY_IMAGES.release()
            slot.release()
        return RenderedPrompt(list(prepared.token_ids), vision=prepared)
    if bool(getattr(frontend, 'audio', False)):
        raise RuntimeError('audio frontend must own bounded multimodal message preparation')
    # The SM70 admitted source frontend must branch before the existing eager
    # decode path. No envelope or resource defaults are inferred from flags.
    envelope = getattr(frontend, 'media_envelope', None)
    if envelope is not None:
        from tensorfold.vision.replay import MediaBusy, MediaEnvelope
        if (type(envelope) is not MediaEnvelope or not callable(getattr(frontend, 'prepare_sources', None))
                or not callable(getattr(frontend, 'check_media_health', None))):
            raise RequestError('bounded media requires an explicit admitted envelope, source frontend and health check')
        try:
            from types import SimpleNamespace
            source_limits = SimpleNamespace(max_images=envelope.max_images, max_videos=envelope.max_videos,
                                            max_encoded_bytes=envelope.max_upload_bytes, max_url_chars=envelope.max_url_chars)
            template, sources = split_images(messages, limits=source_limits, allow_urls=allow_urls, allow_videos=videos,
                                             video_limits=source_limits)
            prepared = frontend.prepare_sources(render(template), sources, allow_urls=allow_urls,
                                                max_prompt_tokens=context_limit, max_visual_tokens=max_visual_tokens)
        except MediaBusy as exc:
            frontend.check_media_health()
            raise CapacityError(str(exc)) from exc
        except (ImageInputError, ValueError, ImportError) as exc:
            frontend.check_media_health()
            raise refusal(str(exc)) from exc
        except Exception:
            frontend.check_media_health()
            raise
        try:
            return RenderedPrompt(list(prepared.token_ids), vision=prepared)
        except BaseException as primary:
            from tensorfold.cleanup import rollback
            rollback(prepared, primary, prepared.close)
    # Preserve frontend byte/pixel limits while applying configured request counts and token budgets.
    own = getattr(frontend, 'image_limits', None)
    if own is not None:
        limits = replace(own, max_images=limits.max_images if limits is not DEFAULT_LIMITS else own.max_images,
                         max_visual_tokens=limits.max_visual_tokens if limits.max_visual_tokens != DEFAULT_LIMITS.max_visual_tokens
                         else own.max_visual_tokens)
    try:
        template, sources = split_images(messages, limits=limits, allow_urls=allow_urls, allow_videos=videos)
    except (ImageInputError, ValueError) as exc:
        raise RequestError(str(exc)) from exc
    many = own is not None and sum(isinstance(s, ImageSource) for s in sources) > 1
    slot = image_slot()
    if many and not MANY_IMAGES.acquire(timeout=IMAGE_WAIT_S):
        slot.release()
        raise CapacityError('image processing capacity is busy; retry shortly')
    try:
        image_sources = [s for s in sources if isinstance(s, ImageSource)]
        prepare_stream = getattr(frontend, 'prepare_image_stream', None)
        if not callable(prepare_stream):
            images = load_images(image_sources, limits=limits, allow_urls=allow_urls)
        budget = {} if max_visual_tokens is None and limits.max_visual_tokens == DEFAULT_LIMITS.max_visual_tokens else \
            {"max_visual_tokens": limits.max_visual_tokens if max_visual_tokens is None else max_visual_tokens}
        clips = [s for s in sources if not isinstance(s, ImageSource)]
        if clips:
            from tensorfold.vision.videos import load_videos

            video_options = ({"preserve_timestamps": True}
                             if bool(getattr(frontend, 'preserve_video_timestamps', False)) else {})
            budget["videos"] = load_videos(clips, frontend.video_size, allow_urls=allow_urls, **video_options)
        if callable(prepare_stream):
            images = iter_images(image_sources, limits=limits, allow_urls=allow_urls)
            with closing(images):
                prepared = prepare_stream(render(template), images, len(image_sources),
                                          max_prompt_tokens=context_limit, **budget)
        else:
            prepared = frontend.prepare(render(template), images, max_prompt_tokens=context_limit, **budget)
    except (ImageInputError, ValueError, ImportError) as exc:
        raise refusal(str(exc)) from exc                # an image prompt past the window: context_length_exceeded
    finally:
        if many:
            MANY_IMAGES.release()
        slot.release()
    return RenderedPrompt(list(prepared.token_ids), vision=prepared)


def prepare_prompt(app, messages, tools, thinking, prompt, fields):
    if prompt is not None:
        if isinstance(prompt, str):
            with app.tokenizer_lock:
                tokens = [int(t) for t in app.tokenizer.encode(prompt)]
        else:
            tokens = [int(t) for t in prompt]
        return RenderedPrompt(tokens)
    if not has_images(messages):
        tokens, history = app.render(messages, tools, thinking=thinking)
        return RenderedPrompt(tokens, history)
    messages = _normalize_tool_call_arguments(normalize_messages(messages, late_system=app.late_system,
                                                                 allow_images=True,
                                                                 allow_audio=bool(getattr(getattr(app, 'vision', None), 'audio', False))))
    effort = app.effort_for(fields.get('reasoning_effort'))

    def render(template):
        from tensorfold.server.prompt_literals import render_hf_prompt

        kwargs = dict(add_generation_prompt=True, tokenize=False, enable_thinking=thinking)
        if tools:
            kwargs['tools'] = tools
        if thinking and effort:
            kwargs['reasoning_effort'] = effort
        with app.tokenizer_lock:
            return render_hf_prompt(app.tokenizer, template, renderer=getattr(app, "_prompt_renderer", None), **kwargs)

    return prepare_images(getattr(app, 'vision', None), messages, render, context_limit=app.context_window or None,
                          limits=getattr(app, 'image_limits', DEFAULT_LIMITS))
