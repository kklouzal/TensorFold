"""Requests of the companion models as token rows and encoder inputs. CPU only, on the HTTP threads."""

from __future__ import annotations

import json
import threading
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

from providerone.server.errors import CONTEXT_LIMIT, CapacityError, ContextLengthError, RequestError

EMBEDDING_CONTEXT = 8192                # Google's limit for one input, media included
SEGMENT_SAMPLES = 30 * 16_000           # the audio encoder hears at most 30 s at once
MAX_INPUTS = 2048                       # OpenAI's limit of inputs in one request
MAX_DOCUMENTS = 1000
TEXT_AT_ONCE = 1 << 20                  # characters tokenized in one call, or one longer text: a token takes about 100 bytes meanwhile
MEDIA_BYTES = 4 << 30                   # decoded images and sounds of all requests that are being prepared, wait or run


def refusal(message: str, field: str) -> RequestError:
    """A request's refusal that names the field it is about."""
    error = RequestError(message)
    error.param = field.split("[")[0]
    return error


def too_long(context: int, problem: str, field: str) -> RequestError:
    """The refusal of an input that a model's ``context`` does not hold, by the code clients split or cut on."""
    error = ContextLengthError(f"{CONTEXT_LIMIT} {context} tokens for this model; {problem}")
    error.param = field.split("[")[0]
    return error


@dataclass(frozen=True)
class Media:
    kind: str                           # "image" or "audio"
    first: int                          # position of its first placeholder row
    rows: int
    data: Any                           # FP32: an image's patches [n, 768], or mel frames [n, 128]
    grid: tuple[int, int] = (0, 0)      # an image's width and height in patches


@dataclass(frozen=True)
class Sequence:
    """One vector's or one score's input. ``shared``: its first tokens that are also those of its request's other inputs."""

    ids: np.ndarray
    media: tuple[Media, ...] = field(default=())
    shared: int = 0

    def __len__(self) -> int:
        return len(self.ids)


def _encoder(root: Path):
    """The checkpoint's tokenizer, and texts -> the ids of each, tokenized as they are taken. A special token's name in a text, such
    as ``<|im_end|>``, stays characters (Qwen3's ``<think>`` and tool markers are ordinary tokens to its tokenizer)."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    tokenizer.encode_special_tokens = True

    def call(texts: list[str]) -> list[list[int]]:
        # Of the tokenizer's calls only the batched ones release the GIL, which the main model's rounds wait for. One call
        # for many texts spreads them over the cores: 100 of 250 tokens take 4 ms, one after another 39.
        return [encoded.ids for encoded in tokenizer.encode_batch_fast(texts, add_special_tokens=False)]

    def encode(texts: Iterable[str]) -> Iterator[list[int]]:
        together, size = [], 0
        for text in texts:
            together.append(text)
            size += len(text)
            if size >= TEXT_AT_ONCE:
                yield from call(together)
                together, size = [], 0
        yield from call(together)

    return tokenizer, encode


class EmbeddingInputs:
    """EmbeddingGemma 2's inputs. Text goes in as it is: task prefixes ("task: search result | query: ...") are the
    caller's. Images, video frames and sounds take Google's own processors behind this server's bounded decoders."""

    def __init__(self, root, *, image_tokens: int = 1120, allow_urls: bool = False):
        from transformers import AutoProcessor

        root = Path(root)
        _, self.texts = _encoder(root)
        c = json.loads((root / "config.json").read_text())
        text = c["text_config"]
        self.vocabulary = text["vocab_size"]
        self.start, self.end = text["bos_token_id"], text["eos_token_id"]
        self.marks = {"image": (c["boi_token_id"], c["image_token_id"], c["eoi_token_id"]),
                      "video": (c["boi_token_id"], c["video_token_id"], c["eoi_token_id"]),
                      "audio": (c["boa_token_id"], c["audio_token_id"], c["eoa_token_index"])}
        self.reserved = frozenset(token for mark in self.marks.values() for token in mark)
        self.context, self.image_tokens, self.allow_urls = EMBEDDING_CONTEXT, image_tokens, allow_urls
        # At startup: loading them holds the GIL for up to half a second at a time.
        self._processor = AutoProcessor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        self._lock = threading.Lock()
        self._media_lock, self.media_bytes = threading.RLock(), 0       # reentrant: ``_released`` runs where the last user ends

    def one(self, value: Any, field: str = "input") -> Sequence:
        """An input: a string, a list of token ids (taken as they are), or an object with ``content`` parts."""
        if isinstance(value, str):
            if not value:
                raise refusal(f"{field} must not be empty", field)
            return self._text(next(self.texts([value])), field)
        if isinstance(value, dict):
            return self._parts(value.get("content"), field)
        if isinstance(value, list) and set(map(type, value)) == {int}:
            if min(value) < 0 or max(value) >= self.vocabulary or not self.reserved.isdisjoint(value):
                raise refusal(f"{field} has a token id outside the vocabulary or reserved for media", field)
            return self._fits(value, (), field)
        raise refusal(f"{field} must be a string, a list of token ids or an object with content parts", field)

    def many(self, value: Any) -> list[Sequence]:
        """A request's ``input``: one input or a list of them."""
        if isinstance(value, list) and value and type(value[0]) is not int:
            if len(value) > MAX_INPUTS:
                raise refusal(f"input has {len(value)} entries; the limit is {MAX_INPUTS}", "input")
            texts = self.texts(item for item in value if isinstance(item, str) and item)
            return [self._text(next(texts), f"input[{i}]") if isinstance(item, str) and item else self.one(item, f"input[{i}]")
                    for i, item in enumerate(value)]
        return [self.one(value)]

    def _text(self, ids, field) -> Sequence:
        return self._fits([self.start, *ids, self.end], (), field)

    def _fits(self, ids, media, field) -> Sequence:
        if len(ids) > self.context:
            raise too_long(self.context, f"{field} has {len(ids)}", field)
        return Sequence(np.asarray(ids, dtype=np.int32), tuple(media))

    def _parts(self, content: Any, field: str) -> Sequence:
        if isinstance(content, str):
            return self.one(content, field)
        if not isinstance(content, list) or not content:
            raise refusal(f"{field}.content must be a string or a non-empty list of parts", field)
        ids, media, text = [self.start], [], ""
        for i, part in enumerate(content):
            where = f"{field}.content[{i}]"
            kind = part.get("type") if isinstance(part, dict) else None
            if kind in ("text", "input_text"):
                if not isinstance(part.get("text"), str):
                    raise refusal(f"{where}.text must be a string", field)
                text += part["text"]
                continue
            ids += next(self.texts([text]))
            text = ""
            room = self.context - len(ids) - 1
            if room < 1:                                # before anything is decoded for it
                raise too_long(self.context, f"{field} takes more", field)
            for mark, items in self._media(kind, part, where, field, room):
                first, token, last = self.marks[mark]
                ids.append(first)
                for item in items:
                    media.append(replace(item, first=len(ids)))
                    ids += [token] * item.rows
                ids.append(last)
        return self._fits([*ids, *next(self.texts([text])), self.end], media, field)

    def _media(self, kind, part, where, field, room):
        """(marker kind, encoder inputs between one pair of markers) of one media part."""
        from providerone.vision.images_http import ImageInputError

        try:
            if kind in ("image_url", "input_image"):
                return self._image(part.get("image_url"), where, room)
            if kind == "input_audio":
                return self._audio(part.get("input_audio"), room)
            if kind in ("input_video", "video_url"):
                return self._video(kind, part.get(kind), room)
        except ImageInputError as error:
            raise refusal(f"{where}: {error}", field) from error
        raise refusal(f"{where} has type {str(kind)[:40]!r}; use text, image_url, input_audio, input_video or video_url", field)

    def _kept(self, data):
        """``data``, counted against ``MEDIA_BYTES`` for as long as it exists: an image of 100 bytes becomes 28 MiB."""
        with self._media_lock:
            if self.media_bytes + data.nbytes > MEDIA_BYTES:
                raise CapacityError(f"the images, sounds and videos of the embedding requests in progress fill their "
                                    f"{MEDIA_BYTES >> 20} MiB; send fewer at a time or retry later")
            self.media_bytes += data.nbytes
        weakref.finalize(data, self._released, data.nbytes)
        return data

    def _released(self, size: int) -> None:
        with self._media_lock:
            self.media_bytes -= size

    def _frames(self, pixels, positions):
        """Encoder inputs of the processors' padded frames."""
        out = []
        for patches, places in zip(pixels, positions):
            count = int((places[:, 0] >= 0).sum())
            width, height = (int(places[:count, axis].max()) + 1 for axis in (0, 1))
            if width * height != count:
                raise RuntimeError("the image processor returned an incomplete patch grid")
            out.append(Media("image", 0, count // 9, self._kept(patches[:count].float()), (width, height)))
        return out

    def _image(self, value, where, room):
        from providerone.vision.images import DEFAULT_LIMITS, _source, load_images

        value = {"url": value} if isinstance(value, str) else value
        limits = replace(DEFAULT_LIMITS, max_images=None)
        image = load_images([_source(value, limits, self.allow_urls)], limits=limits, allow_urls=self.allow_urls)[0]
        budget = min(280, self.image_tokens) if value.get("detail") == "low" else self.image_tokens
        with self._lock_of_processor() as processor:
            out = processor.image_processor(images=[image.to_pil()], do_convert_rgb=True, max_soft_tokens=budget,
                                            return_tensors="pt")
        return [("image", self._frames(out["pixel_values"], out["image_position_ids"]))]

    def _audio(self, value, room):
        from providerone.vision.audio import AudioLimits, audio_source, load_audios
        from .embedding_gemma2 import AudioEncoder

        limits = AudioLimits(max_encoded_bytes=48 << 20, max_total_encoded_bytes=48 << 20, max_seconds=max(room, 1) / 25)
        sound = load_audios([audio_source(value, limits)], max_total_samples=limits.max_samples, limits=limits)[0]
        items = []
        with self._lock_of_processor() as processor:
            for at in range(0, len(sound.samples), SEGMENT_SAMPLES):
                samples = np.asarray(sound.samples[at:at + SEGMENT_SAMPLES])
                if len(samples) <= processor.feature_extractor.frame_length:       # too short for one analysis window
                    samples = np.pad(samples, (0, processor.feature_extractor.frame_length + 1 - len(samples)))
                out = processor.feature_extractor([samples], sampling_rate=16_000, return_tensors="pt")
                mel = out["input_features"][0][out["input_features_mask"][0].bool()].float()
                items.append(Media("audio", 0, AudioEncoder.rows(len(mel)), self._kept(mel)))
        return [("audio", items)]

    def _video(self, kind, value, room):
        from providerone.vision.videos import VideoLimits, load_videos, video_source

        if kind == "input_video" and isinstance(value, dict) and isinstance(value.get("data"), str):
            value = {"url": f"data:video/{value.get('format', 'mp4')};base64,{value['data']}"}
        with self._lock_of_processor() as processor:
            component = processor.video_processor
        import torch
        from torchvision.transforms.v2.functional import InterpolationMode, resize
        from transformers.models.gemma4.image_processing_gemma4 import get_aspect_ratio_preserving_size
        from transformers.video_utils import VideoMetadata

        def size(_frames, height, width):
            return get_aspect_ratio_preserving_size(height, width, component.patch_size,
                                                    component.max_soft_tokens * component.pooling_kernel_size ** 2,
                                                    component.pooling_kernel_size)

        # Google's frame choice (one a second) and resize. Its limit of 32 frames is a default; the model takes as many as fit
        # its context, and a longer video is sampled evenly over its whole length.
        def choose(total, fps, height, width):
            height, width = size(1, height, width)
            tokens = height * width // (component.patch_size * component.pooling_kernel_size) ** 2 + 2
            return component.sample_frames(VideoMetadata(total_num_frames=total, fps=fps, duration=total / fps), fps=1,
                                           max_frames=max(1, room // tokens), overflow_strategy="uniform")

        def scale(frame, height, width):
            if frame.shape[:2] == (height, width):
                return frame
            resized = resize(torch.from_numpy(frame).permute(2, 0, 1), [height, width], InterpolationMode.BICUBIC, antialias=True)
            return resized.permute(1, 2, 0).numpy()

        limits = VideoLimits()
        video = load_videos([video_source(value, limits, self.allow_urls)], size, limits=limits, allow_urls=self.allow_urls,
                            minimum_frames=1, choose=choose, scale=scale)[0]
        with self._lock_of_processor() as processor:
            out = processor.video_processor(videos=[np.array(video.frames)], do_sample_frames=False, do_resize=False,
                                             return_tensors="pt")
        return [("video", [frame]) for frame in self._frames(out["pixel_values_videos"], out["video_position_ids"])]

    @contextmanager
    def _lock_of_processor(self):
        """The processors keep state while they run: one input at a time."""
        with self._lock:
            yield self._processor


class RerankInputs:
    """Qwen3-Reranker's prompt around one query and document (the model card's, token by token)."""

    INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
    SYSTEM = ("Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
              'Note that the answer can only be "yes" or "no".')

    def __init__(self, root):
        root = Path(root)
        tokenizer, self.texts = _encoder(root)
        self.context = json.loads((root / "config.json").read_text())["max_position_embeddings"]
        start, end, think, unthink = map(tokenizer.token_to_id, ("<|im_start|>", "<|im_end|>", "<think>", "</think>"))
        if None in (start, end, think, unthink):
            raise ValueError(f"{root}'s tokenizer lacks a chat marker of Qwen3")
        system, line, user, assistant, gap = self.texts([f"system\n{self.SYSTEM}", "\n", "user\n", "assistant\n", "\n\n"])
        self.before = [start, *system, end, *line, start, *user]
        self.after = [end, *line, start, *assistant, think, *gap, unthink, *gap]

    def pairs(self, query: Any, documents: Any, instruction: Any = None) -> list[Sequence]:
        if not isinstance(query, str) or not query:
            raise refusal("query must be a non-empty string", "query")
        if not isinstance(documents, list) or not 0 < len(documents) <= MAX_DOCUMENTS:
            raise refusal(f"documents must be a list of 1 to {MAX_DOCUMENTS} strings", "documents")
        if instruction is not None and (not isinstance(instruction, str) or not instruction):
            raise refusal("instruction must be a non-empty string", "instruction")
        head = f"<Instruct>: {instruction or self.INSTRUCTION}\n<Query>: {query}\n<Document>: "
        texts, out = [], []
        for i, document in enumerate(documents):
            text = document.get("text") if isinstance(document, dict) else document
            if not isinstance(text, str):
                raise refusal(f"documents[{i}] must be a string or an object with text", "documents")
            texts.append(text)
        for i, ids in enumerate(self.texts(head + text for text in texts)):
            ids = [*self.before, *ids, *self.after]
            if len(ids) > self.context:
                raise too_long(self.context, f"documents[{i}] needs {len(ids)} with its query", "documents")
            out.append(np.asarray(ids, dtype=np.int32))
        shared = 0
        if len(out) > 1:
            most = min(map(len, out)) - 1               # every document keeps a token of its own: its answer is read there
            differ = (np.stack([ids[:most] for ids in out]) != out[0][:most]).any(0)
            shared = int(differ.argmax()) if differ.any() else most
        return [Sequence(ids, shared=shared) for ids in out]
