"""OpenAI server for the CUDA engines: a family's ``cuda_engine`` gives ``eos``, ``generate`` and ``follow``."""
from __future__ import annotations

from array import array
from contextlib import contextmanager

import functools
import inspect
import json
import math
import operator
import sys
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from traceback import clear_frames
from typing import Any, Callable

from providerone.engine import grammar
from providerone.cleanup import raise_failures as _cache_raise_failures
from providerone.server import strict_tools
from providerone.server.cancellation import RequestCancelled
from providerone.server.errors import CONTEXT_LIMIT, RequestError, refusal
from providerone.server.messages import validate_modalities
from providerone.server.probabilities import TokenBytes, probability_options
from providerone.server.request_body import loads
from providerone.server.request_ids import new_request_id
from providerone.server.request_options import (
    PENALTY_FIELDS, drop_penalties, effort_aliases, fixed_thinking, heard_effort, parse_numbers, thinking_fields,
    thinking_budget, thinking_loop_guard,
)
from providerone.server.request_limits import RequestLimit, optional_limit
from providerone.server.segments import SegmentEncoder, UnsupportedSegmentOpener
from providerone.server.stats import token_sha
from providerone.server.stopping import matched_stop, stop_options
from providerone.server import failure_capture, metrics
from providerone.server.thinking_notes import ended_thinking, ended_thinking_note, thinking_loop_note, unanswered
from providerone.server.token_routes import flag, token_ids
from providerone.server.tool_policy import ToolCallPolicy, visible_tool_prose
from providerone.engine.call_gate import CallGate, ThinkBudget, call_format, generate_gated
from providerone.engine.thought_loop import NewlineTokens, ThoughtLoop
from providerone.engine.tool_draft import ToolCallStreamer
from providerone.server.tools import (
    active_tool_specs, normalize_qwen_tool_markup, parse_tool_calls_from_content, tool_choice_requires_call, tool_calls_complete, tool_spec_name,
)

from providerone.cuda import health
from providerone.cuda.chat_template import load_chat_template
from providerone.cuda.prompt_reuse import Prepared, PromptReuse, Start
from providerone.cuda.reply_audit import Finished, ReplyAudit
from providerone.cuda.reply_text import StopStrings, StreamDecoder, hide_tool_calls, parse_tool_calls
from providerone.cuda.turns import Turns, Yield
from providerone.server.text import CHANNEL_MARKERS, THINK_MARKERS, is_title_request, reasoning_count, split_thinking
from providerone.vision.images import DEFAULT_LIMITS, ImageLimits


# -- requests --------------------------------------------------------------------------------

_MADE = threading.Lock()                # guards the lazily made per-app ``Turns``

_SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "seed")


@dataclass(slots=True, weakref_slot=True)
class PreparedRequest:
    prompt: list[int] | tuple[int, ...]   # a tuple where ``prompt_ids`` is set: immutable, so it is never copied
    max_tokens: int
    tools: list[dict[str, Any]]
    thinking: bool
    sampling: Any          # the engine's ``Sampling``, or None for greedy decoding
    ignore_eos: bool = False
    stop: tuple[str, ...] = ()
    vision: Any = None
    grammar: Any = None     # (spec, compiled grammar) of the request's response_format or strict tools, or None
    think_budget: int = 0   # reply tokens before the server closes a think block the reply leaves open (0: no limit)
    thinking_loop_guard: bool = False   # close the think block when its text starts repeating (engine.thought_loop)
    calls: Any = None       # strict tools' call grammar and reader (server.strict_tools.Plan), or None
    thought_open: bool = False   # the Gemma prompt ends inside the thought channel it opened: the reply begins in it
    penalties: Any = None   # active presence/frequency/repetition penalties (engine.penalties.Penalties), or None
    conversation: bytes | None = None  # the template's reasoning-recall digest of the rendered text messages, or None
    # ``prompt`` compact (``array('i')``, the same ids; the encoder made both) where the engine takes ``prompt_ids``
    # (``App.compact_prompts``): it validates and hashes this instead of a pass over the list. Never mutated.
    prompt_ids: Any = None
    effort: Any = None      # the reasoning effort the prompt was rendered with (None: the template's own; no thinking: False)

    profile_binding: Any = None
    _profile_finalizer: Any = None
    _profile_use: Any = None
    _admission: Any = None
    _media_release: Any = None
    _metadata_failed: Any = None
    _metadata_retire: Any = None
    _metadata_retired: bool = False
    count_only: bool = False  # Validation/count preparation never authorizes model execution (sampling is None).
    canonical: Any = None  # Immutable frontend render authority; never the caller-owned body.
    _canonical_retired: bool = False
    _canonical_mode: str = "frontend"

    def release_media(self):
        """Retire optional metadata only after the original media owner is done.

        Base native/legacy generation plans remain unchanged and reusable under
        their existing contracts. Shared optional owners clear every alias.
        """
        owner = getattr(self.vision, "cache_metadata_owner", None)
        if self._media_release is None and (owner is None or self._metadata_retired):
            return
        from providerone.cleanup import raise_failures
        errors = [None, None]
        registration = getattr(self.vision, "cache_metadata_registration", None)
        metadata_attempted = False
        try:
            if self._media_release is not None and self._media_release(self.vision):
                self._media_release = None
            if self._media_release is None and owner is not None and not self._metadata_retired:
                if self._metadata_retire is None:
                    raise RuntimeError("prepared cache media has no owning retirement binding")
                metadata_attempted = True
                self._metadata_retire(self.vision)
                self._metadata_retired = True
                self._metadata_retire = self._metadata_failed = None
        except BaseException as primary:
            cause = BaseException.__cause__.__get__(primary)
            context = BaseException.__context__.__get__(primary)
            suppression = BaseException.__suppress_context__.__get__(primary)
            # The shared metadata helper owns its close-failure classification
            # (including close_failed=True) and never retries uncertain credit.
            # This layer notifies only a preceding original replay failure.
            if (not metadata_attempted and owner is not None and registration is not None
                    and self._metadata_failed is not None):
                try:
                    self._metadata_failed(primary, owner)
                except BaseException as error:
                    errors[0] = error
                try:
                    registration.close()
                except BaseException as error:
                    errors[1] = error
            BaseException.__cause__.__set__(primary, cause)
            BaseException.__context__.__set__(primary, context)
            BaseException.__suppress_context__.__set__(primary, suppression)
            try:
                cleanup = [error for error in errors if error is not None]
            except BaseException as transport:
                raise primary from transport
            raise_failures(primary, cleanup)

    def retire_canonical_cache(self):
        """Retire optional input/projection metadata, preserving generation authority.

        Reusing this Prepared remains valid under its original model/media
        contract; App.run defers raw publication and reports nonpublication.
        """
        capture = self.canonical
        credit = capture.credit if capture is not None else None
        if capture is not None:
            if capture.kind != "unfunded":
                self._canonical_mode = "raw_ids" if capture.kind == "ids" else "frontend"
            self._canonical_retired = True
            capture.retire_data()
        self.canonical = None
        capture = None
        if isinstance(credit, _CanonicalCredits):
            credit.close()

    def close(self):
        """Retire an unused/consumed prepared model binding; safe to repeat."""
        self.release_media()
        self.retire_canonical_cache()
        if self._profile_finalizer is not None:
            from providerone.cleanup import finish

            operations = (self.profile_binding.close,) + (() if self._admission is None else (self._admission.close,))
            finish(operations)
            self._profile_finalizer.detach()






def _closed_json_snapshot(value):
    """Avoid JSON roundtrip coercions in optional internal-caller snapshots."""
    pending = [iter((value,))]
    while pending:
        try:
            item = next(pending[-1])
        except StopIteration:
            pending.pop()
            continue
        kind = type(item)
        if kind is dict:
            if any(type(key) is not str for key in item):
                return False
            pending.append(iter(item.values()))
        elif kind is list:
            pending.append(iter(item))
        elif kind not in (str, int, float, bool, type(None)) or kind is float and not math.isfinite(item):
            return False
    return True


def _retire_cache_refusal(error):
    """A contained optional-cache error has no future diagnostic consumer."""
    try:
        clear_frames(BaseException.__traceback__.__get__(error))
        BaseException.__traceback__.__set__(error, None)
    except BaseException as cleanup:
        try:
            _cache_raise_failures(error, [cleanup])
        except BaseException as transport:
            if transport is error:
                raise
            raise error from transport


class _CanonicalCredits:
    """Request-only logical metadata credit from the existing prefix byte budget.

    These are conservative CPython charges, not allocator/RSS bounds. The
    renderer's existing 47*chars working-set term is retained; a prefix-index
    logical node (1024 bytes) covers each simultaneously live container/header
    and its pointer slots. Two prefix token charges cover native IDs plus the
    Python list/tuple handoff. Input wire, decoded tree, rendering and IDs have
    independent high-water roles, since they can coexist.
    """
    def __init__(self, engine):
        from providerone.cleanup import raise_failures
        self.engine = engine
        self.reserve = engine.reserve_cache_metadata
        self.claims = dict.fromkeys(("canonical-input", "render-input", "render", "tokenizer-ids", "segment-cache", "canonical-wire"), 0)
        self.entries = []
        self.raise_failures = raise_failures
        self.closed = False
        self.retained = False
        self.close_failure = None
        self.failure_status = [None, None]
        self.registration = None
        self.registration = engine.register_cache_metadata_owner(self)

    def fail(self, primary, *, close_failed=False):
        # Status/control storage predates registration and data acquisition.
        self.retained = True
        cause = BaseException.__cause__.__get__(primary)
        context = BaseException.__context__.__get__(primary)
        suppression = BaseException.__suppress_context__.__get__(primary)
        try:
            self.engine.cache_metadata_failed(primary, self, close_failed=close_failed)
        except BaseException as notification:
            self.failure_status[0] = notification
        if self.registration.failed:
            try:
                self.registration.close()  # CPU done; no failed-credit refund
            except BaseException as retirement:
                self.failure_status[1] = retirement
        BaseException.__cause__.__set__(primary, cause)
        BaseException.__context__.__set__(primary, context)
        BaseException.__suppress_context__.__set__(primary, suppression)
        try:
            failures = [error for error in self.failure_status if error is not None]
        except BaseException as transport:
            raise primary from transport
        if failures:
            self.raise_failures(primary, failures)

    @staticmethod
    def render_bound(chars, parts):
        from providerone.engine.prefix_blocks import _NODE
        return 47 * chars + _NODE * (parts + 1)

    def set(self, role, amount, *, allow_wait=False):
        if self.closed or allow_wait:
            raise RuntimeError("canonical metadata credit is closed or cannot wait")
        previous = self.claims[role]
        if amount <= previous:
            return
        # Journal/status storage precedes acquisition; no fallible append can
        # lose a successful cache-byte reservation.
        entry = [None, None]
        self.entries.append(entry)
        entry[0] = self.reserve(amount - previous)
        self.claims[role] = amount

    def render(self, chars, parts):
        self.set("render", self.render_bound(chars, parts))

    def render_input(self, value):
        from providerone.server.host_payload import json_wire_bound
        shape = {}
        json_wire_bound(value, maximum=sys.maxsize, shape=shape)
        self.set("render-input", self.render_bound(shape["string_chars"], shape["nodes"]))

    def ids(self, count, *, entries=0, positions=0, metadata_chars=0, metadata_snapshot=False):
        from providerone.engine.prefix_blocks import PrefixCapacity, _NODE, _TOKEN
        if metadata_snapshot:
            # Initial request encoding normally prepared this same tokenizer
            # codec. Do not serialize an unmeasured new native tokenizer graph.
            raise PrefixCapacity("canonical tokenizer metadata was not prepared")
        self.set("tokenizer-ids", 2 * _TOKEN * (count + positions) + _NODE * entries + 47 * metadata_chars)

    def segment_cache(self, limit, entries, text_chars):
        from providerone.engine.prefix_blocks import _NODE
        self.set("segment-cache", 2 * limit + 4 * _NODE * (entries + 1) + 30 * text_chars)

    def close(self):
        if self.closed:
            return
        if self.close_failure is not None:
            raise self.close_failure  # no retry after uncertain owned close
        if self.retained and not self.registration.retiring:
            # CPU consumers are done, but failed metadata remains charged until
            # the archive's positive terminal retirement invokes this owner.
            self.registration.close()
            return
        primary = None
        for entry in self.entries:
            if entry[0] is not None:
                try:
                    entry[0].close()
                except BaseException as error:
                    entry[1] = error
                    if primary is None:
                        primary = error
        if primary is not None:
            self.close_failure = primary
            self.fail(primary, close_failed=True)
            try:
                errors = [entry[1] for entry in self.entries if entry[1] is not None]
            except BaseException as transport:
                raise primary from transport
            self.raise_failures(primary, errors)
        try:
            self.registration.close()
        except BaseException as primary:
            self.close_failure = primary
            self.fail(primary, close_failed=True)
            raise
        self.closed = True


@dataclass(frozen=True)
class _CanonicalInput:
    """Bounded request-owned render inputs, not a retained mutable HTTP body.

    Template/tokenizer identities are held through finalization. JSON freezes
    the normal renderer inputs before generation; literal provenance is rebuilt
    by that same renderer, never by concatenating rendered token IDs.
    """
    kind: str
    payload: str
    template: Any
    tokenizer: Any
    segments: Any
    ceiling: int
    render_time: datetime | None
    stream: bool
    credit: Any
    projection: Any = None  # trusted existing API wrapper, never request JSON
    decline: str = "metadata_unfunded"
    retired: bool = False

    def retire_data(self):
        """End this private snapshot's immutable lifetime before byte refund."""
        if self.retired:
            return
        # Fixed existing fields: no traversal/allocation or user callbacks.
        object.__setattr__(self, "retired", True)
        object.__setattr__(self, "payload", "")
        object.__setattr__(self, "projection", None)
        object.__setattr__(self, "template", None)
        object.__setattr__(self, "tokenizer", None)
        object.__setattr__(self, "segments", None)
        object.__setattr__(self, "credit", None)
        object.__setattr__(self, "render_time", None)

    @classmethod
    def capture(cls, app, kind, value, *, stream=False):
        from providerone.server.prompt_literals import MAX_RENDER_BYTES

        ceiling = getattr(app, "render_budget_bytes", MAX_RENDER_BYTES)
        from providerone.server.host_payload import json_wire_bound

        from providerone.server.errors import CapacityError
        from providerone.engine.prefix_blocks import PrefixCapacity

        shape = {}
        credit = app._host_credits() if getattr(app, "host_payload_pool", None) is not None else None
        if credit is None:
            if not callable(getattr(app.engine, "reserve_cache_metadata", None)):
                return cls("unfunded", "", app.template, app.tok, getattr(app, "segments", None),
                           ceiling, datetime.now(), stream, None)
            try:
                credit = _CanonicalCredits(app.engine)
            except PrefixCapacity as refusal:
                _retire_cache_refusal(refusal)
                return cls("unfunded", "", app.template, app.tok, getattr(app, "segments", None),
                           ceiling, datetime.now(), stream, None)
        try:
            # Optional metadata has its own byte funding. Omitted tools/kwargs
            # need not fit the renderer-output ceiling to remain valid input.
            try:
                wire = json_wire_bound(value, maximum=(
                    sys.maxsize if isinstance(credit, _CanonicalCredits) else
                    credit.pool.capacity if credit is not None else ceiling), shape=shape)
            except TypeError as unsupported:
                _retire_cache_refusal(unsupported)
                return cls("unfunded", "", app.template, app.tok, getattr(app, "segments", None),
                           ceiling, datetime.now(), stream, credit, decline="snapshot_representation_unsupported")
            if not _closed_json_snapshot(value):
                return cls("unfunded", "", app.template, app.tok, getattr(app, "segments", None),
                           ceiling, datetime.now(), stream, credit, decline="snapshot_representation_unsupported")
            if isinstance(credit, _CanonicalCredits):
                from providerone.engine.prefix_blocks import _NODE
                credit.set("canonical-input", 8 * wire + _NODE * shape["nodes"])
            elif credit is not None:
                credit.set("canonical-input", credit.pool.render_bound(
                    shape["string_chars"], shape["nodes"]), allow_wait=False)
        except (CapacityError, PrefixCapacity) as refusal:
            _retire_cache_refusal(refusal)
            # Still defer every raw postpass. An unfunded canonical snapshot
            # is a cache miss, never a narrower generation/input contract.
            return cls("unfunded", "", app.template, app.tok, getattr(app, "segments", None),
                       ceiling, datetime.now(), stream, credit)
        except BaseException as primary:
            if isinstance(credit, _CanonicalCredits):
                credit.fail(primary)
            raise
        try:
            payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            return cls(kind, payload, app.template, app.tok, getattr(app, "segments", None),
                       ceiling, datetime.now(), stream, credit)
        except BaseException as primary:
            if isinstance(credit, _CanonicalCredits):
                credit.fail(primary)
            raise

    def encode(self, app, prepared, content, calls, out, *, reasoning="", finish="length"):
        from providerone.engine.prefix_blocks import PrefixCapacity
        if self.retired:
            raise RuntimeError("canonical input metadata has retired")
        if app.template is not self.template or app.tok is not self.tokenizer or getattr(app, "segments", None) is not self.segments:
            raise RuntimeError("canonical publication frontend authority changed")
        value = json.loads(self.payload)
        credit = self.credit
        if self.kind == "ids":
            if credit is not None:
                credit.ids(len(prepared.prompt) + len(out))
            return [*prepared.prompt, *out], None
        if self.kind == "text":
            if len(value["prompt"]) + len(content) > self.ceiling:
                raise PrefixCapacity("canonical completion exceeds the admitted render budget")
            if credit is not None:
                credit.render(len(value["prompt"]) + len(content), 2)
            text = value["prompt"] + content
            if len(text.encode("utf-8")) > self.ceiling:
                raise PrefixCapacity("canonical completion exceeds the admitted render budget")
            encoded = self.tokenizer.encode(text, add_special_tokens=value["add_special_tokens"])
            if credit is not None:
                credit.ids(len(encoded))
            return encoded.ids, None
        assistant = {"role": "assistant", "content": content or None}
        if reasoning:
            assistant["reasoning_content"] = reasoning
        if calls:
            assistant["tool_calls"] = calls
        # Existing API wrappers own their actual next-turn item conversion.
        completed = ([assistant] if self.projection is None else self.projection(assistant, finish, credit))
        # The real template decides whether its policy retains wire reasoning.
        messages = [*value["messages"], *completed]
        if credit is not None:
            credit.render_input({"messages": messages, "tools": value["tools"], "extra": value["kwargs"]})
        text = self.template.render(messages, tools=value["tools"],
            enable_thinking=value["thinking"], extra=value["kwargs"], add_generation_prompt=False,
            max_render_bytes=self.ceiling, render_time=self.render_time,
            **({"render_credit": credit.render} if credit is not None else {}), **value["media"])
        if prepared.vision is not None:
            if getattr(prepared.vision, "cache_metadata_complete", True) is False:
                raise PrefixCapacity("prepared media canonical metadata is unfunded")
            tokens = app.vision.canonical_tokens(prepared.vision, text)
            return tokens, app.vision.rebind_prepared(prepared.vision, tokens)
        return self.template.encode(self.tokenizer, text, segments=self.segments,
            **({"ids_credit": credit.ids, "cache_credit": credit.segment_cache} if credit is not None else {})), None


def _accepted_tool_delta(calls, delta):
    """Retain the IDs/argument bytes actually accepted by the stream sink."""
    for part in delta.get("tool_calls", ()):
        index = part["index"]
        if type(index) is not int or index < 0 or index > len(calls):
            raise RuntimeError("tool stream lost ordered call authority")
        if index == len(calls):
            if "id" not in part or "name" not in part.get("function", {}):
                raise RuntimeError("tool stream arguments preceded their call head")
            calls.append({"id": part["id"], "type": "function",
                          **({"namespace": part["namespace"]} if "namespace" in part else {}),
                          "function": {"name": part["function"]["name"], "arguments": []}})
        function = part.get("function", {})
        fragment = function.get("arguments", "")
        if fragment:
            calls[index]["function"]["arguments"].append(fragment)


def _finished_wire_calls(calls):
    return [{**call, "function": {
        "name": call["function"]["name"], "arguments": "".join(call["function"]["arguments"])}}
        for call in calls]


def applies_penalties(engine: Any) -> bool:
    """Whether ``engine`` applies presence/frequency/repetition penalties: a ``penalties`` keyword, not refused."""

    return ("penalties" in inspect.signature(engine.generate).parameters
            and bool(getattr(engine, "penalties_supported", True)))


def unapplied_penalties(engine: Any, sampling: dict[str, Any]) -> dict[str, Any]:
    """Drop unsupported penalty defaults and return the active ones for the startup diagnostic.

    Requests that explicitly ask for an unsupported active penalty receive HTTP 400.
    """

    if not any(k in sampling for k in PENALTY_FIELDS) or applies_penalties(engine):
        return {}
    return drop_penalties(sampling)


def _native_context(model_dir: Path) -> int:
    path = model_dir / "config.json"
    if not path.exists():
        return 0
    config = json.loads(path.read_text())
    text = config.get("text_config") or config
    limit = text.get("max_position_embeddings") or config.get("max_position_embeddings")
    return int(limit) if isinstance(limit, int) and limit > 0 else 0


def _segment_encoder(tok, template) -> SegmentEncoder | None:
    """Use the template's proved split, or discover a raw opener shared by its messages."""

    opener = getattr(template, "segment_opener", None)
    if opener is not None:
        try:
            return SegmentEncoder(tok, opener, identity_normalized=True)
        except UnsupportedSegmentOpener:
            pass

    from providerone.cuda.markers import TemplateTokens
    from providerone.engine.prefill_plan import message_markers

    openers, _ = message_markers(TemplateTokens(tok, template))
    opener = tok.id_to_token(int(openers[0])) if len(openers) == 1 else None
    return SegmentEncoder(tok, opener) if opener is not None and SegmentEncoder.qualifies(tok, opener) else None


class App:
    """Serve one engine with sampling and reply-length defaults for requests that omit them."""

    reads_ignore_eos = False            # True where the engine reads ``ignore_eos`` itself; a ``stop_eos`` engine is given it
    segments: SegmentEncoder | None = None   # chat prompts a message at a time (None: encoded whole)
    compact_prompts = False             # chat prompts also encoded compact (``PreparedRequest.prompt_ids``)

    def __init__(self, engine, model_dir: Path, served: str, *, default_thinking: bool = False,
                 sampling: dict[str, Any] | None = None, max_tokens: int = 4096,
                 context_window: int | None = None, reasoning_effort: str | None = None, thinking_budget: int = 0,
                 thinking_loop_guard: bool = False,
                 aliases: tuple[str, ...] | list[str] = (), vision_max_images: int | None = None,
                 vision_image_tokens: int | None = None,
                 background_ids: tuple[str, ...] | frozenset[str] = (),
                 max_pending_requests: int | None = None, max_pending_requests_per_principal: int | None = None,
                 max_http_connections: int | None = None, max_http_body_bytes: int | None = None,
                 logical_api_limits=None, startup_owner=None,
                 chat_template_file=None, chat_template_name=None):
        self.engine = engine
        self._http_payload_failure = None
        self.max_http_connections = optional_limit(max_http_connections, "max_http_connections")
        from providerone.cuda.http import GENERATION_BODY_LIMIT

        body_limit = optional_limit(max_http_body_bytes, "max_http_body_bytes")
        self.max_http_body_bytes = (GENERATION_BODY_LIMIT if body_limit is None
                                    else max(GENERATION_BODY_LIMIT, body_limit))
        if logical_api_limits is not None:
            from providerone.server.api_records import ApiRecordLimits

            if type(logical_api_limits) is not ApiRecordLimits:
                raise TypeError("logical_api_limits must be the actual parsed ApiRecordLimits")
            self.max_http_body_bytes = max(self.max_http_body_bytes, logical_api_limits.max_operation_bytes)
        self.logical_api_limits = logical_api_limits
        if startup_owner is not None:
            if not callable(startup_owner):
                raise TypeError("startup_owner must register the partial App")
            startup_owner(self)
        self.max_pending_requests = optional_limit(max_pending_requests, "max_pending_requests")
        self.max_pending_requests_per_principal = optional_limit(
            max_pending_requests_per_principal, "max_pending_requests_per_principal")
        if self.max_pending_requests_per_principal is not None and self.max_pending_requests is None:
            raise ValueError("max_pending_requests_per_principal requires max_pending_requests")
        self._request_limit = (RequestLimit(max_pending_requests, per_principal=max_pending_requests_per_principal)
                               if max_pending_requests is not None else None)
        from providerone.token_metadata import load_tokenizer

        self.vision = getattr(engine, "vision", None)
        if (self.vision is not None and getattr(engine, "supports_canonical_prefix_archive", False) is True
                and callable(getattr(engine, "reserve_cache_metadata", None))):
            for name, method in (("metadata_credit", "reserve_cache_metadata"),
                                 ("metadata_register", "register_cache_metadata_owner"),
                                 ("metadata_failed", "cache_metadata_failed")):
                callback = getattr(engine, method)
                existing = getattr(self.vision, name, None)
                if existing is not None and existing != callback:
                    raise ValueError("prepared media belongs to another cache metadata owner")
                setattr(self.vision, name, callback)
        self.vision_image_tokens = vision_image_tokens
        work = getattr(engine, "companion_work", None)
        self.companions = None                          # /v1/embeddings and /v1/rerank, where models for them are served
        if work is not None:
            from providerone.companions.frontend import Frontend

            self.companions = Frontend(work.companions.config, work)
        self.image_limits = DEFAULT_LIMITS if vision_max_images is None and vision_image_tokens is None else \
            ImageLimits(**({} if vision_max_images is None else {"max_images": vision_max_images}),
                        **({} if vision_image_tokens is None else {"max_visual_tokens": vision_image_tokens}))
        self.served = served
        self.aliases = tuple(str(alias).strip() for alias in aliases if str(alias).strip())
        self.background_ids = frozenset(background_ids)   # --name-priority ID=background: a default for this id
        self.model_dir = Path(model_dir)
        if getattr(self.vision, "is_media_runtime", False):
            self.tok = self.vision.tokenizer
            if self.tok is None:
                raise ValueError("the media server requires its adopted leader tokenizer")
        else:
            self.tok = load_tokenizer(model_dir)
        self.template = getattr(engine, "chat_template", None)
        options = (None if chat_template_file is None else str(Path(chat_template_file).expanduser().resolve()), chat_template_name)
        if self.template is None:
            self.template = load_chat_template(model_dir, template_file=chat_template_file,
                                               template_name=chat_template_name)
        elif options != (None, None) and options != self.template.options:
            raise ValueError("engine and server must use the same captured chat template selection")
        self.segments = _segment_encoder(self.tok, self.template)
        self.compact_prompts = ("prompt_ids" in inspect.signature(engine.generate).parameters
                                and "compact" in inspect.signature(self.template.encode).parameters)
        bind = getattr(self.vision, "bind_encoder", None)
        if callable(bind):          # a vision frontend encoding image prompts as this App encodes text prompts
            bind(self.template, self.tok, self.segments)
        self.default_thinking = default_thinking
        fixed = self._fixed_thinking(False)
        if fixed is not None:
            self.default_thinking = fixed
        self.reasoning_effort, self.thinking_budget = reasoning_effort, int(thinking_budget)
        self.thinking_loop_guard = bool(thinking_loop_guard)     # --thinking-loop-guard: a request's default
        # Checkpoint and launch defaults arrive together from the CLI.
        self.sampling = {"temperature": getattr(self.template, "default_temperature", 0.0),
                         "top_k": 0, "top_p": 1.0, **(sampling or {})}
        unapplied = unapplied_penalties(engine, self.sampling)
        if unapplied:
            print(f"[providerone] this engine does not apply penalties; not applying defaults {unapplied}",
                  file=sys.stderr, flush=True)
        self.max_tokens = int(max_tokens)
        self.native_context_window = _native_context(model_dir)
        self.context_window = self.native_context_window if context_window is None else int(context_window)
        if self.context_window < 0:
            raise ValueError("context_window must be 0 or a positive token count")
        self.turns = Turns()                # one request at a time where the engine decodes one
        self._prompt_reuse = PromptReuse()  # /v1/tokenize -> chat of the same conversation renders once
        # counts of prompts that stop matching and of invented tool calls, for a renderer whose prompts grow by appending
        self._reply_audit = (ReplyAudit(lambda ids: self.tok.decode(ids, skip_special_tokens=False))
                             if callable(getattr(self.template, "continues", None)) else None)
        self._finalize_retention_resources()
        profiles = getattr(engine, "serving_profiles", None)
        # The endpoint's actual tokenizer, context and host commitments must
        # exist before the scheduler can accept this logical request owner.
        if self._request_limit is not None:
            scheduler = getattr(engine, "scheduler", None)
            if scheduler is not None:
                scheduler.configure_requests(self._request_limit)
            if profiles is None:
                self.run = self._request_limit.wrap(self.run)
            self.decisions = self._request_limit.wrap(self.decisions)
        if profiles is not None:
            from providerone.cuda.profile_app import AppProfiles

            self._profiles = AppProfiles(self, profiles)
        self._warm()

    def _warm(self):
        """Startup work the first request would otherwise pay: the reserved-token codec (~1.75 s for DeepSeek-V4.1,
        mostly GIL-held), the capabilities probe ``/tokenize`` reports and, where structured output is served, the
        grammar compiler's tokenizer tables (~1.5-3 s for DeepSeek-V4.1) with the ``json_object`` grammar every such
        request shares. Per-schema grammars still compile per request (and stay in the compiler's cache)."""
        from providerone.server.prompt_literals import PromptLiterals

        literals = getattr(self.template, "literals", None)
        if isinstance(literals, PromptLiterals):
            literals.warm(self.tok)
        if self._tokenizer_capabilities.get("structured_output"):
            try:
                self._grammars().compile(grammar.Spec("json"))
            except RequestError:
                pass  # not kept: each structured request still raises the same refusal (as before warming)

    def _fatal_http_payload(self, primary):
        """Irrecoverable native encoder allocation failure retires the cohort."""
        if self._http_payload_failure is not None:
            return
        self._http_payload_failure = primary
        self.engine._abort_comm = True
        from providerone.cuda.cohort import notify_failure

        notify_failure()  # Borrowed launcher capability; no communicator destruction here.

    def _finalize_retention_resources(self):
        catalog = getattr(self.engine, "retention_catalog", None)
        if catalog is None:
            return None
        from providerone.families.qwen4_exp.cuda.retention_resources import finalize_retention_resources

        scheduler = getattr(self.engine, "scheduler", None)
        # The HTTP class outlives profile publication. Keep managed endpoints
        # conservative until their encoder hook can follow that lifetime.
        fixed_profile = getattr(self.engine, "serving_profiles", None) is None
        serialized_chars = 0
        static_metadata = None
        if (fixed_profile and catalog.world == 8 and catalog.policy is None
                and callable(getattr(self.tok, "to_str", None))):
            serialized_chars = len(self.tok.to_str())
            from providerone.server import stats
            static_metadata = stats._fixed(self)
        result = finalize_retention_resources(catalog, tokenizer=self.tok,
            max_pending_requests=None if self._request_limit is None else self._request_limit.maximum,
            max_waiting_input_bytes=getattr(scheduler, "max_waiting_input_bytes", None),
            output_queue_tokens=getattr(scheduler, "output_queue_tokens", None),
            max_http_connections=self.max_http_connections, max_http_body_bytes=self.max_http_body_bytes,
            logical_api_limits=self.logical_api_limits, scheduler=scheduler if fixed_profile else None,
            request_limit=self._request_limit if fixed_profile else None,
            segment_encoder=getattr(self, "segments", None), tokenizer_serialized_chars=serialized_chars,
            static_http_metadata=static_metadata)
        self.host_payload_pool = getattr(catalog, "_http_payload_pool", None)
        if self.host_payload_pool is not None:
            self.engine.host_payload_pool = self.host_payload_pool
            scheduler.host_payload_pool = self.host_payload_pool
        return result

    def _host_credits(self):
        from providerone.server.host_payload import current

        owner = current()
        if owner is not None and owner.pool is not self.host_payload_pool:
            raise ValueError("HTTP tokenizer belongs to a different host payload pool")
        return owner

    def _retained_constraint_refusal(self):
        catalog = getattr(self.engine, "retention_catalog", None)
        if catalog is None:
            return None
        from providerone.families.qwen4_exp.cuda.retention_resources import retained_constraint_reason
        from providerone.server.api_records import current_operation

        operation = current_operation()
        return retained_constraint_reason(catalog,
            logical_retained=operation is not None and operation.logical_retained)

    @property
    def thinking_markers(self):
        """Checkpoint channel tokens select Gemma's reasoning boundary once."""
        if not hasattr(self, "_thinking_markers"):
            self._thinking_markers = CHANNEL_MARKERS if self.tok.token_to_id(CHANNEL_MARKERS[1]) is not None else THINK_MARKERS
        return self._thinking_markers

    def _kv_reading(self, context_tokens: int):
        """Shared KV-pool figures for a finished reply's usage (a harness manages each lane's compaction from them):
        this conversation's context, the pool, what a request can reserve now and the largest request that fits.
        None when the engine's decoder publishes no KV usage (``kv_usage``: usage()'s kv record alone)."""
        decoder = getattr(getattr(self.engine, "scheduler", None), "decoder", None)
        reader = getattr(decoder, "kv_usage", None)
        kv = reader() if callable(reader) else None
        if not kv or "available_tokens" not in kv:
            return None
        return {"context_tokens": context_tokens, "pool_tokens": kv["pool_tokens"],
                "reserved_tokens": kv["reserved_tokens"], "available_tokens": kv["available_tokens"],
                "max_request_tokens": kv["max_request_tokens"]}

    def _fixed_thinking(self, tools):
        """The selected immutable template's unconditional switch, cached by route."""
        if self.thinking_markers != CHANNEL_MARKERS:
            return None
        cache = self.__dict__.setdefault("_thinking_fixed", {})
        route = bool(tools)
        if route not in cache:
            source = self.template.selected(tools=tools).source.source
            if (getattr(self.template, "options", (None, None)) != (None, None)
                    and ("<think>" in source or "</think>" in source)
                    and CHANNEL_MARKERS[0] not in source and CHANNEL_MARKERS[1] not in source):
                raise RequestError("the selected chat template uses Qwen thinking markers with a Gemma tokenizer; "
                                   "select a template with Gemma's native thought channels")
            cache[route] = fixed_thinking(source)
        return cache[route]

    @property
    def pending_requests(self) -> int | None:
        return self._request_limit.used if self._request_limit is not None else None

    @property
    def model_ids(self) -> list[str]:
        """The endpoint's model IDs, with ``--name`` first and then each ``--alias``."""

        ids: list[str] = []
        for model_id in (self.served, *getattr(self, "aliases", ())):
            if model_id and model_id not in ids:
                ids.append(model_id)
        return ids

    def reply_model(self, body: Any) -> str:
        """The id ``--name-priority`` keys a request's default priority by: the one it asked for when this endpoint
        answers to it, else ``--name``. (The id a reply names is ``server.http.requested_model``'s.)"""

        asked = body.get("model") if isinstance(body, dict) else None
        if isinstance(asked, str) and getattr(self, "model_policies", False):     # GLM's ID@POLICY names ID
            asked = asked.split("@", 1)[0]
        return asked if isinstance(asked, str) and asked in self.model_ids else self.served

    def _check_fields(self, body: dict[str, Any]) -> str | None:
        if not isinstance(body, dict):
            return "the request body must be a JSON object"
        try:
            probability_options(body, supported=bool(getattr(self.engine, "supports_logprobs", False)))
        except RequestError as exc:
            return str(exc)
        if body.get("draft", True) is False and "draft" not in inspect.signature(self.engine.generate).parameters:
            return "this model's CUDA engine has no serial switch (\"draft\": false)"
        if not isinstance(body.get("messages", []), list):
            return "messages must be a list"
        problem = grammar.refusal(body)                 # a malformed grammar field, or one beside a required call
        if problem is None and grammar.request_spec(body) and "constraint" not in inspect.signature(
                self.engine.generate).parameters:
            problem = "this model's engine does not enforce structured output"
        if problem is None and grammar.request_spec(body) and getattr(self.engine, "refuses_structured_output", None):
            problem = self.engine.refuses_structured_output       # e.g. Flash Next on two ranks with --parallel
        return problem

    def _grammars(self) -> grammar.Grammars:
        return grammar.compiler(self, getattr(self, "model_dir", None), self.engine.eos)

    def _engine_capacity(self) -> int | None:
        capacities = []
        for name in ("context_window", "limit"):
            limit = getattr(self.engine, name, None)
            if isinstance(limit, int):
                capacities.append(max(0, limit))
        return min(capacities) if capacities else None

    def _restart(self, need: int, ranks: str = "") -> str:
        """A larger ``--context`` to restart with, only where the startup admission would accept it."""

        largest = (getattr(self.engine, "capacity_plan", None) or {}).get("largest_window")
        if largest is None or need > largest:
            return ""
        if getattr(self.engine, "serving_profiles", None) is not None:
            return f", or select a prepared serving profile with context {need} or more through /v1/runtime"
        return f", or restart{ranks} with --context {need} or more (this memory admits up to {largest})"

    def _context_limit(self) -> int | None:
        limits = [self.context_window] if self.context_window > 0 else []
        capacity = self._engine_capacity()
        if capacity is not None:
            limits.append(capacity)
        return min(limits) if limits else None

    @property
    def effective_context_window(self) -> int | None:
        """Safe prompt-plus-reply capacity; None is unlimited, while zero refuses every prompt."""

        return self._context_limit()

    @property
    def max_model_len(self) -> int | None:
        """The context length /v1/models and /stats report: the effective window, else the checkpoint's own (None
        when neither is known)."""

        limit = self._context_limit()
        return limit if limit is not None else (self.native_context_window or None)

    def decisions(self, body: dict[str, Any]) -> dict[str, Any]:
        """Answer typed questions from next-token label logits. No text is generated."""

        from jinja2.exceptions import TemplateError

        from providerone.server.decisions import DecisionError, build_response, prompts_for
        from providerone.server.prompt_literals import PromptEncodingError

        if not hasattr(self.engine, "score_labels"):
            raise RequestError("this model's CUDA engine does not score decision labels")
        credit = self._host_credits() if getattr(self, "host_payload_pool", None) is not None else None
        held_ids = 0
        if credit is not None:
            credit.render_input(body)

        def render(content: str) -> str:
            try:
                return self.template.render([{"role": "user", "content": content}], tools=None, enable_thinking=False,
                    **({"render_credit": credit.render} if credit is not None else {}))
            except TemplateError as exc:
                raise DecisionError(f"the chat template failed: {exc}") from exc

        def encode(text: str) -> list[int]:
            nonlocal held_ids
            try:
                if credit is None:
                    return [int(token) for token in self.template.encode(self.tok, text, segments=self.segments)]
                def reserve(count, **kwargs):
                    credit.ids(held_ids + count, **kwargs)
                values = self.template.encode(self.tok, text, segments=self.segments,
                    ids_credit=reserve, cache_credit=credit.segment_cache)
                held_ids += len(values)
                credit.ids(held_ids + len(values))  # Source IDs and the caller's typed copy coexist.
                return [int(token) for token in values]
            except PromptEncodingError as exc:
                raise DecisionError(f"the chat template could not encode literal content: {exc}") from exc

        try:
            prepared = prompts_for(body, render, encode, context_len=self.effective_context_window)
        except DecisionError as exc:
            raise RequestError(str(exc)) from exc
        turns = self._turns()
        turns.take(False)
        try:
            scored = []
            for item in prepared:
                try:
                    scored.append(self.engine.score_labels(item.prompt_ids, item.label_ids))
                except ValueError as exc:
                    raise RequestError(f"question {item.id!r}: {exc}") from exc
            return build_response(body, prepared, scored)
        finally:
            turns.give()

    def teacher_score(self, body: dict[str, Any]) -> dict[str, Any]:
        """Private ``POST /v1/providerone/score`` (only with PROVIDERONE_PRIVATE_SCORE=1): teacher-forced target log
        probabilities of a caller's token sequence through the serving engine's own paths.

        ``prompt`` (token IDs) is computed by prompt passes, each row scored for the next prompt token;
        ``continuation`` is emitted as if sampled (MTP drafts are verified against it), each decode/verify row
        scored for its forced token. ``top_logprobs`` (0-20) adds the most likely alternatives per row.
        """

        from providerone.engine.exact_sampling import Sampling
        from providerone.engine.probabilities import TeacherForcing

        if not getattr(self.engine, "supports_teacher_forcing", False):
            raise RequestError("this engine does not support teacher-forced scoring")
        prompt = self.token_ids(body.get("prompt"), "prompt")
        reply = self.token_ids(body.get("continuation"), "continuation")
        top = body.get("top_logprobs", 0)
        if type(top) is not int or not 0 <= top <= 20:
            raise RequestError("top_logprobs must be an integer between 0 and 20")
        draft = body.get("draft", True)
        if type(draft) is not bool:
            raise RequestError("draft must be a boolean")
        reuse = body.get("reuse", False)
        if type(reuse) is not bool:
            raise RequestError("reuse must be a boolean")
        if len(prompt) < 2 or not reply:
            raise RequestError("score needs at least two prompt tokens and one continuation token")
        sink = TeacherForcing(top, prompt, reply)
        sink.reuse = reuse
        emitted: list[int] = []
        result = self.engine.generate(prompt, len(reply), Sampling(seed=0, temperature=0.0),
                                      lambda new: emitted.extend(new), draft=draft, stop_eos=False,
                                      probabilities=sink)
        if emitted != reply:
            raise RequestError(f"the engine emitted {len(emitted)} of {len(reply)} forced tokens (context room?)")
        # ``reuse``: rows the engine borrowed from a kept prefix were not computed here.
        cached = int(result.get("cached") or 0) if reuse and isinstance(result, dict) else 0
        missing = [pos for pos in range(cached + 1, len(prompt)) if pos not in sink.prompt_rows]
        if missing:
            raise RuntimeError(f"{len(missing)} prompt rows were not scored (first position {missing[0]})")

        def row(pos, value):
            return {"position": pos, "id": int(value["id"]), "logprob": float(value["logprob"]),
                    "top": [[int(token), float(score)] for token, score in value["top"]]}

        def origin(value):
            return list(value) if isinstance(value, tuple) else value   # (verify row, window rows) or "prompt-end"

        continuation = [{**row(pos, value), "origin": origin(sink.where.get(pos))}
                        for pos, value in zip(range(len(prompt), len(prompt) + len(reply)), sink.emitted(reply))]
        stats = {key: result[key] for key in ("rounds", "drafted", "accepted", "prefill_s", "decode_s")
                 if isinstance(result, dict) and type(result.get(key)) in (int, float)}
        return {"object": "providerone.score", "prompt": [row(pos, sink.prompt_rows[pos]) for pos in range(1, len(prompt))
                                                         if pos > cached or pos in sink.prompt_rows],
                "continuation": continuation, "stats": stats, "cached_tokens": cached}

    def _requested_tokens(self, body: dict[str, Any]) -> int:
        for name in ("max_tokens", "max_completion_tokens"):
            value = body.get(name)
            if value is not None:
                try:
                    int(value)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise RequestError(f"{name} must be an integer token count") from exc
        return max(1, int(body.get("max_tokens") or body.get("max_completion_tokens") or self.max_tokens))

    def chat_body(self, raw: bytes) -> Any:
        """A chat's or ``/tokenize``'s request body, parsed (``LongChats``; host payload credits pay for a whole parse)."""
        return loads(raw) if getattr(self, "host_payload_pool", None) is not None else self._prompt_reuse.chats.loads(raw)

    def _prepare(self, body: dict[str, Any], chat: bool, *, for_generation=True,
                 add_generation_prompt: bool = True) -> PreparedRequest:
        holder = [None]
        try:
            return self._prepare_impl(body, chat, for_generation=for_generation,
                                      add_generation_prompt=add_generation_prompt, _canonical_holder=holder)
        except BaseException as primary:
            capture = holder[0]
            if capture is not None and isinstance(capture.credit, _CanonicalCredits):
                if isinstance(primary, (RequestError, RequestCancelled)):
                    credit = capture.credit
                    capture.retire_data()
                    holder[0] = None
                    capture = None
                    try:
                        credit.close()
                    except BaseException as cleanup:
                        credit.raise_failures(primary, [cleanup])
                elif not capture.credit.retained:
                    capture.credit.fail(primary)
            raise

    def _prepare_impl(self, body: dict[str, Any], chat: bool, *, for_generation=True,
                      add_generation_prompt: bool = True, _canonical_holder) -> PreparedRequest:
        from jinja2.exceptions import TemplateError

        credit = self._host_credits() if getattr(self, "host_payload_pool", None) is not None else None
        if credit is not None:
            credit.render_input(body)
        if type(add_generation_prompt) is not bool:
            raise RequestError("add_generation_prompt must be a boolean")
        validate_modalities(body)
        policy = ToolCallPolicy(body)
        ignore_eos, stop = stop_options(body)
        max_tokens = self._requested_tokens(body)
        try:
            tool_name = getattr(getattr(self.template, "calls", None), "tool_name", tool_spec_name)
            tools = active_tool_specs(body.get("tools"), body.get("tool_choice"), tool_name=tool_name)
        except ValueError as exc:
            raise RequestError(str(exc)) from None
        kwargs = body.get("chat_template_kwargs")
        if kwargs is None:                   # absent or null: the server's defaults
            kwargs = {}
        elif not isinstance(kwargs, dict):   # [], "", false and 0 included
            raise RequestError("chat_template_kwargs must be a JSON object or null")
        kwargs = dict(kwargs)
        # The selected template determines the accepted reasoning levels.
        route = self.template.selected(tools=tools)
        levels = route.efforts
        fields = thinking_fields(body, levels, numeric=getattr(route, "numeric_efforts", False))
        fixed = self._fixed_thinking(tools)
        if fixed is not None:
            if "enable_thinking" in fields and fields["enable_thinking"] is not fixed:
                raise RequestError(f"the selected chat template fixes enable_thinking={str(fixed).lower()}; "
                                   "select a chat template that supports the requested thinking switch")
            fields["enable_thinking"] = fixed
        kwargs.pop("enable_thinking", None)
        kwargs.pop("reasoning_effort", None)
        thinking = bool(fields.get("enable_thinking", self.default_thinking))
        effort = heard_effort(fields.get("reasoning_effort"), getattr(self, "reasoning_effort", None), levels)
        if thinking and effort:
            kwargs["reasoning_effort"] = effort
        budget = parse_numbers({"thinking_budget": body.get("thinking_budget")})["thinking_budget"]
        penalties = self.penalties_for(body)
        budget = thinking_budget(budget, getattr(self, "thinking_budget", 0)) if chat and thinking else 0
        loop_guard = thinking_loop_guard(body.get("thinking_loop_guard"), getattr(self, "thinking_loop_guard", False))
        loop_guard = loop_guard and chat and thinking
        spec = grammar.request_spec(body)
        if getattr(self.template, "shows_response_format", False):
            shown = grammar.shown_format(body)
            kwargs.pop("response_format", None)     # the request's own field, never a template argument
            if shown is not None:
                kwargs["response_format"] = shown
        if for_generation and (spec is not None or tools and strict_tools.wanted(tools)):
            reason = self._retained_constraint_refusal()
            if reason is not None:
                raise RequestError(reason)
        calls = self._strict_calls(body, tools, spec, policy, for_generation=for_generation)
        spec = calls.spec if calls is not None else spec
        grammar.check_stopping(body, spec)
        top = probability_options(body, supported=bool(getattr(self.engine, "supports_logprobs", False)))
        if top is not None:
            if not chat or body.get("stream") or thinking or tools or stop or spec is not None or budget:
                raise RequestError("logprobs support nonstreamed text chat with thinking off, without tools, "
                                   "stop strings or structured output")
            if not hasattr(self, "_probability_decoder"):
                self._probability_decoder = TokenBytes(self.tok)
        compiled = (spec, self._grammars().compile(spec)) if spec is not None and for_generation else None
        thought_open = False
        canonical = None
        conversation = None
        prompt_ids = None
        capture = (for_generation and getattr(self.engine, "supports_canonical_prefix_archive", False) is True
                   and callable(getattr(self.engine, "cache_publication_intent", None)))
        if chat:
            if not isinstance(body.get("messages"), list):
                raise RequestError("messages must be a list")
            from providerone.server.prompts import has_images, prepare_images

            seen = None

            def remembered(digest: bytes) -> None:
                nonlocal seen
                seen = digest

            def render(messages: list[dict[str, Any]], looked: list | None = None, digest: bool = False,
                       **images: bool) -> str:           # text renders as it always has
                nonlocal thought_open, canonical
                if capture:
                    canonical = _CanonicalInput.capture(self, "chat", {
                        "messages": messages, "tools": tools, "thinking": thinking,
                        "kwargs": kwargs, "media": images}, stream=bool(body.get("stream")))
                    _canonical_holder[0] = canonical
                # Input is caller-owned and stable for synchronous prepare.
                # Only later publication replays the immutable snapshot.
                try:
                    ceiling = getattr(self, "render_budget_bytes", None)
                    text = self.template.render(messages,
                                                tools=tools,
                                                enable_thinking=thinking,
                                                extra=kwargs,
                                                **({"render_time": canonical.render_time} if canonical is not None else {}),
                                                **({"render_credit": credit.render} if credit is not None else {}),
                                                **({"max_render_bytes": ceiling} if ceiling is not None else {}),
                                                **({"add_generation_prompt": False} if not add_generation_prompt else {}),
                                                # the digest ``remember_reply`` keys the reply by
                                                **({"conversation": remembered} if memory and (remember or digest)
                                                   else {}),
                                                **({"looked": looked} if looked is not None else {}),
                                                **images)
                except TemplateError as exc:     # the checkpoint's template refuses the request (``raise_exception``)
                    raise RequestError(f"the chat template rejected the request: {exc}") from exc
                if self.thinking_markers == CHANNEL_MARKERS:
                    from providerone.server.gemma_values import prompt_opens_thought

                    from providerone.server.prompt_literals import trusted_prompt_text
                    thought_open = prompt_opens_thought(trusted_prompt_text(text))
                return text

            memory = getattr(self.template, "remember_reply", None) is not None   # a reasoning-recall renderer
            remember = for_generation and memory
            images = has_images(body["messages"])

            def whole(messages, looked, digest, **flags):
                return render(messages, looked, digest, **flags), seen, thought_open

            chat_ids = functools.partial(self._chat_ids, whole, tools=tools, thinking=thinking, kwargs=kwargs,
                                         add_generation_prompt=add_generation_prompt)

            def image_ids(messages):
                nonlocal seen
                made = chat_ids(messages, allow_images=True)
                seen = made.conversation
                return made.compact

            continues = getattr(self.template, "continues", None)       # such a template's ``encode`` takes ids too
            if images:
                retire = (self.vision.requests.close_if_unclaimed
                          if getattr(self.vision, "is_media_runtime", False) else None)
                in_order = getattr(self.template, "prompt_order", None)     # a renderer that moves tool results
                rendered = prepare_images(self.vision, body["messages"] if in_order is None else in_order(body["messages"]),
                                          image_ids if continues is not None and credit is None and not capture else
                                          (lambda messages: render(messages, allow_images=True,
                                                                   allow_audio=bool(getattr(self.vision, 'audio', False)))),
                                          context_limit=self._context_limit() if for_generation else None,
                                          limits=getattr(self, "image_limits", DEFAULT_LIMITS),
                                          max_visual_tokens=getattr(self, "vision_image_tokens", None),
                                          count_only=not for_generation)
                try:
                    return PreparedRequest(rendered.tokens, max_tokens, tools, thinking,
                                           self.sampling_for(body, for_generation=for_generation),
                                           prompt_ids=rendered.compact if self.compact_prompts else None,
                                           ignore_eos=ignore_eos, stop=stop,
                                           vision=rendered.vision, grammar=compiled, think_budget=budget, calls=calls,
                                           thinking_loop_guard=loop_guard,
                                           thought_open=thought_open, penalties=penalties, _media_release=retire,
                                           _metadata_failed=getattr(self.engine, "cache_metadata_failed", None),
                                           _metadata_retire=getattr(self.vision, "retire_cache_metadata", None),
                                           count_only=not for_generation, canonical=canonical,
                                           conversation=seen if remember else None, effort=thinking and effort)
                except BaseException as primary:
                    if retire is not None:
                        from providerone.cleanup import rollback

                        rollback(rendered.vision, primary, lambda: retire(rendered.vision))
                    raise
            made = chat_ids(body["messages"], credit=credit, keep=credit is None and not capture)
            # a compact entry's tuple is handed out as it is (immutable), and so is the list of one that nothing keeps
            # (host credits pay for each copy of the ids); a kept list form gets its own copy
            prompt = made.ids if made.compact is not None or type(made.ids) is list else list(made.ids)
            seen, thought_open, prompt_ids = made.conversation, made.thought_open, made.compact
            if remember:
                conversation = seen
        elif isinstance(body.get("prompt"), list):       # token ids (vLLM's and OpenAI's form): served as given
            prompt = self.token_ids(body["prompt"])
            if capture:
                canonical = _CanonicalInput.capture(self, "ids", None, stream=bool(body.get("stream")))
                _canonical_holder[0] = canonical
        else:
            text = body.get("prompt")
            if not isinstance(text, str):
                raise RequestError("prompt must be a string or a list of token ids")
            if capture:
                canonical = _CanonicalInput.capture(self, "text", {
                    "prompt": text, "add_special_tokens": flag(body, "add_special_tokens", False)},
                    stream=bool(body.get("stream")))
                _canonical_holder[0] = canonical
            if credit is None:
                prompt = self.tok.encode(text, add_special_tokens=flag(body, "add_special_tokens", False)).ids
            else:
                encoded = self.tok.encode(text, add_special_tokens=flag(body, "add_special_tokens", False))
                credit.ids(len(encoded))
                prompt = encoded.ids
                del encoded
        if not prompt:
            raise RequestError("rendered prompt is empty")
        if not chat and self.thinking_markers == CHANNEL_MARKERS:
            # A raw prompt is not template-framed: only a prompt that itself ends inside an opened native channel
            # starts its reply in that channel (and keeps the answer boundary's holdback).
            from providerone.server.gemma_values import prompt_ids_open_thought
            thought_open = prompt_ids_open_thought(self.tok, prompt)
        # sampling is resolved here, so a malformed control is refused before a stream opens
        return PreparedRequest(prompt, max_tokens, tools, thinking, self.sampling_for(body, for_generation=for_generation),
                               ignore_eos=ignore_eos, stop=stop, grammar=compiled, think_budget=budget, calls=calls,
                               thinking_loop_guard=loop_guard,
                               thought_open=thought_open, penalties=penalties, count_only=not for_generation, canonical=canonical,
                               conversation=conversation, prompt_ids=prompt_ids, effort=thinking and effort)

    def _chat_ids(self, render, messages, *, tools, thinking, kwargs, add_generation_prompt, credit=None, keep=True,
                  **images: bool) -> Prepared:
        """A chat prompt's ids: those of the identical render made just before (a chat after its own /v1/tokenize), the
        conversation's last prompt and what follows it (``continues``), or ``render``'s text encoded. ``keep``: look
        for the first two and leave this one for later prompts."""
        from providerone.server.prompt_literals import PromptEncodingError

        store, key, state, looked = self._prompt_reuse, None, None, None
        owners = (self.tok, self.template, self.segments)
        if keep:
            key, state = PromptReuse.key(self.template, messages=messages, tools=tools, thinking=thinking,
                                         kwargs=[kwargs, images] if images else kwargs,
                                         add_generation_prompt=add_generation_prompt,
                                         max_render_bytes=getattr(self, "render_budget_bytes", None),
                                         chats=store.chats)
        if key is not None:
            made = store.get(key, owners)
            if made is not None:
                return made
            continues = getattr(self.template, "continues", None)
            if continues is not None and continues(self.tok, tools=tools, enable_thinking=thinking):
                longer = self._continued(key, owners, messages, thinking, kwargs, add_generation_prompt, images)
                if longer is not None:
                    ids, seen, prompt = longer
                    made = Prepared(prompt, seen, False, owners, ids if self.compact_prompts or images else None)
                    if self.template.render_state() == state:
                        store.put(key, made, continued=True)
                    return made
                looked = []
        text, seen, thought_open = render(messages, looked, key is not None, **images)
        try:
            prompt_ids = None
            if credit is None and (self.compact_prompts or images):
                # one array from the encoder and one tuple of its ids: no prompt list is kept, so nothing the
                # cyclic collector walks, and no copy downstream (generate_gated, Scheduler.submit). The
                # tuple is built from a list: of ints only, it is then born untracked (tuple(array) is not)
                prompt_ids = self.template.encode(self.tok, text, segments=self.segments, compact=True)
                prompt = tuple(prompt_ids.tolist())
            elif credit is None:
                prompt = self.template.encode(self.tok, text, segments=self.segments)
            else:
                prompt = self.template.encode(self.tok, text, segments=self.segments,
                                              ids_credit=credit.ids, cache_credit=credit.segment_cache)
        except PromptEncodingError as exc:
            raise RequestError(f"the chat template could not encode literal content: {exc}") from exc
        made = Prepared(prompt if key is None else tuple(prompt), seen, thought_open, owners, prompt_ids)
        # kept only when the template's state did not change while it rendered
        if key is not None and prompt and self.template.render_state() == state:
            store.put(key, made)
        if looked is not None and prompt and add_generation_prompt:
            store.begin(key, len(messages), Start(prompt_ids if prompt_ids is not None else array("i", prompt), seen,
                                                  tuple(looked), len(str.__str__(text).encode("utf-8")), owners),
                        made.ids)
        return made

    def _continued(self, key, owners, messages, thinking, kwargs, add_generation_prompt, images):
        """(ids, recall digest, ids as a tuple) of a chat prompt that starts with one prepared before
        (``PromptReuse.start``), or None: it starts with none, or it needs a whole render (which also words every
        refusal)."""
        from jinja2.exceptions import TemplateError

        from providerone.server.prompt_literals import MAX_RENDER_BYTES, PromptEncodingError
        from providerone.server.prompt_origin import MAX_ORIGIN_CHARS

        found = self._prompt_reuse.start(key, owners, self.template.reasoning.unchanged)
        if found is None or found[0] == len(messages) and not add_generation_prompt:
            return None
        n, start, prompt = found
        budget = getattr(self, "render_budget_bytes", None)
        budget = min(MAX_ORIGIN_CHARS, MAX_RENDER_BYTES if budget is None else budget)
        if n == len(messages):                          # the same prompt again after some reply was remembered
            return start.ids, start.conversation, tuple(start.ids.tolist()) if prompt is None else prompt
        try:
            text, seen, looked = self.template.render_rest(messages[n:], after=start.conversation,
                                                           enable_thinking=thinking, extra=kwargs,
                                                           add_generation_prompt=add_generation_prompt, **images)
            looked = (*start.looked, *looked)
            rendered = start.rendered + len(str.__str__(text).encode("utf-8"))
            # a render refuses request values past the budget too (``PromptLiterals.protect``): at most the request's
            # JSON, its reasoning once more (sent under another field's name) and what was recalled
            values = 2 * key.size + sum(len(found.encode()) for _, found in looked if found)
            if max(values, rendered) > budget:
                return None
            more = self.template.encode(self.tok, text, segments=self.segments, compact=True)
        except (RequestError, TemplateError, PromptEncodingError, ValueError, AssertionError, NotImplementedError,
                KeyError):
            return None
        ids = start.ids + more
        prompt = tuple(ids.tolist()) if prompt is None else prompt + tuple(more.tolist())
        if add_generation_prompt:
            self._prompt_reuse.begin(key, len(messages), Start(ids, seen, looked, rendered, owners), prompt, start)
        return ids, seen, prompt

    def _strict_calls(self, body: dict[str, Any], tools: list[dict[str, Any]], spec: Any,
                      policy: ToolCallPolicy, *, for_generation: bool = True) -> "strict_tools.Plan | None":
        """The call grammar of a request whose active tools ask for strict arguments, or that must call a tool in markup
        only a renderer's own plan writes (``_call_gate`` writes the others'), else None (RequestError: 400)."""

        native_plan = getattr(self.template, "strict_tool_plan", None)
        if not tools or not strict_tools.wanted(tools) and (
                native_plan is None or spec is not None or not tool_choice_requires_call(body.get("tool_choice"))
                or "constraint" not in inspect.signature(self.engine.generate).parameters):
            return None
        if spec is not None:
            raise RequestError(f"{spec.field} cannot be combined with strict function tools: send one")
        if for_generation and "constraint" not in inspect.signature(self.engine.generate).parameters:
            raise RequestError("this model's engine does not enforce strict function tools: send strict false")
        if for_generation and getattr(self.engine, "refuses_structured_output", None):
            raise RequestError(self.engine.refuses_structured_output)
        if native_plan is not None:
            return native_plan(tools, required=tool_choice_requires_call(body.get("tool_choice")),
                               parallel=not policy.single, offered=body.get("tools"))
        if getattr(self, "_strict_markup", None) is None:          # (plan factory, why not), read once
            try:
                rendered = self.template.render(strict_tools.PROBE, tools=strict_tools.PROBE_TOOLS, enable_thinking=False)
            except Exception as exc:  # noqa: BLE001 - a template that renders no calls cannot be held to them
                self._strict_markup = (False, f"could not render a call ({exc})")
            else:
                why = "writes calls otherwise"
                if strict_tools.template_supported(rendered):
                    plan = strict_tools.Plan
                else:
                    from providerone.server import strict_scalar_tools

                    messages = strict_scalar_tools.false_probe()
                    plan = None
                    try:
                        rendered_false = self.template.render(messages, tools=strict_tools.PROBE_TOOLS,
                                                              enable_thinking=False)
                    except Exception as exc:  # noqa: BLE001 - the actual false-value template route must render too
                        why = f"could not render a call ({exc})"
                    else:
                        if strict_scalar_tools.template_supported(rendered, rendered_false):
                            plan = strict_scalar_tools.Plan
                        else:
                            from providerone.server import strict_gemma_tools

                            try:
                                rendered = self.template.render(strict_gemma_tools.PROBE,
                                                                tools=strict_gemma_tools.PROBE_TOOLS, enable_thinking=False)
                                rendered_false = self.template.render(strict_gemma_tools.false_probe(),
                                                                      tools=strict_gemma_tools.PROBE_TOOLS,
                                                                      enable_thinking=False)
                            except Exception as exc:  # noqa: BLE001 - discovery failure is an explicit refusal
                                why = f"could not render a call ({exc})"
                            else:
                                null = strict_gemma_tools.template_null(rendered, rendered_false)
                                if null is not None:
                                    plan = functools.partial(strict_gemma_tools.Plan, null=null)
                self._strict_markup = (plan, why)
        if not self._strict_markup[0]:
            raise RequestError("strict function tools require exact supported Qwen XML or Gemma call markup, "
                               f"and this model's chat template {self._strict_markup[1]}: send strict false")
        return self._strict_markup[0](tools, required=tool_choice_requires_call(body.get("tool_choice")),
                                      parallel=not policy.single, offered=body.get("tools"))

    def token_ids(self, value: Any, field: str = "prompt") -> list[int]:
        """Token ids as a request gives them (a list, or a list holding one list); RequestError outside the
        vocabulary."""

        from providerone.token_metadata import tokenizer_vocab_size

        if getattr(self, "host_payload_pool", None) is not None:
            credit = self._host_credits()
            if credit is not None:
                items = value[0] if type(value) is list and len(value) == 1 and type(value[0]) is list else value
                if type(items) is list:
                    credit.ids(len(items))
        size = tokenizer_vocab_size(self.tok) if hasattr(self.tok, "get_vocab_size") else None
        return token_ids(value, size, field)

    @functools.cached_property
    def _tokenizer_capabilities(self):
        from importlib.util import find_spec

        from providerone.chat_capabilities import discover_chat_capabilities

        fixed = tuple(self._fixed_thinking(tools) for tools in (False, True))
        observed, _ = discover_chat_capabilities(
            self.template.render, fixed=fixed,
            reasoning_replay_routes=getattr(self.template, "reasoning_replay_routes", None),
        )
        observed.update(
            structured_output=(find_spec("xgrammar") is not None
                               and "constraint" in inspect.signature(self.engine.generate).parameters
                               and not getattr(self.engine, "refuses_structured_output", None)),
            vision=self.vision is not None,
            video=bool(getattr(self.vision, "videos", False)),
        )
        if "thinking_control" in observed:
            observed["default_thinking"] = self.default_thinking
        if bool(getattr(self.vision, "audio", False)):
            observed["audio"] = True
        return observed

    def tokenize(self, body: dict[str, Any], *, model: str | None = None) -> dict[str, Any]:
        """vLLM's ``/tokenize`` (``server.token_routes``): a prompt's ids (``add_special_tokens``, default true, as
        vLLM's), or ``messages``' as the chat route renders them (``add_generation_prompt``, default true)."""

        from providerone.cleanup import rollback

        if not isinstance(body, dict):
            raise RequestError("the request body must be a JSON object")
        strings = flag(body, "return_token_strs", False)
        tokens = flag(body, "return_tokens", True)
        rendered = flag(body, "return_prompt", False)
        credit = self._host_credits() if getattr(self, "host_payload_pool", None) is not None else None
        if credit is not None:
            credit.tokenization_reply, credit.lexical_output = tokens or strings or rendered, strings or rendered
        chat = "messages" in body
        if chat:
            fields = dict(body)
            def release_prepared_media():
                prepared.release_media()

            prepared = self._prepare(fields, True, for_generation=False,
                                     add_generation_prompt=flag(body, "add_generation_prompt", True))
            try:
                ids = prepared.prompt
                tools = bool(prepared.tools)
            except BaseException as primary:
                rollback(prepared, primary, release_prepared_media)
            release_prepared_media()
        else:
            text = body.get("prompt")
            if not isinstance(text, str):
                raise RequestError("prompt must be a string (or send messages)")
            if credit is None:
                ids = self.tok.encode(text, add_special_tokens=flag(body, "add_special_tokens", True)).ids
            else:
                encoded = self.tok.encode(text, add_special_tokens=flag(body, "add_special_tokens", True))
                credit.ids(len(encoded))
                ids = encoded.ids
                del encoded
        count = len(ids)
        if credit is not None:
            # Count-only chat can still own expanded media IDs. Pay their
            # extent and any requested reply copies before publishing.
            credit.ids(count)
        limit = self._context_limit()
        context = limit if limit is not None else self.native_context_window
        reply: dict[str, Any] = {"count": count, "max_model_len": context}
        if tokens:
            # JSON needs exact ints: a list of them (the tokenizer's and the prompt encoders') is sent as it is,
            # anything else is converted (an identity count of element types costs a third of the copy)
            exact = type(ids) in (list, tuple) and operator.countOf(map(type, ids), int) == count
            reply["tokens"] = ids if exact else [int(t) for t in ids]
        if strings:
            unused = getattr(self.tok, "unused_token_ids", ())
            reply["token_strs"] = ["" if t in unused else self.tok.id_to_token(t) for t in ids]
        if rendered:
            from providerone.server.prompt_literals import MAX_RENDER_BYTES

            prompt = self.tok.decode(ids, skip_special_tokens=False)
            escaped = 2
            for start in range(0, len(prompt), 4096):
                escaped += len(json.dumps(prompt[start:start + 4096], ensure_ascii=True)) - 2
                if escaped > MAX_RENDER_BYTES:
                    raise RequestError("rendered prompt exceeds the inspection response budget; request only the count")
            reply["prompt"] = prompt
        if chat:
            from providerone.server.http import requested_model

            route = self.template.selected(tools=tools)
            capabilities = {**self._tokenizer_capabilities, "reasoning_efforts": sorted(route.efforts),
                            "reasoning_effort_aliases": effort_aliases(route.efforts)}
            if self.reasoning_effort is not None:
                effort = heard_effort(None, self.reasoning_effort, route.efforts)
                if effort in route.efforts:
                    capabilities["default_reasoning_effort"] = effort
            reply.update(model=requested_model(self, body) if model is None else model, context_length=context,
                         harness_tokenizer_version=1, capabilities=capabilities, chat_template_sha256=route.sha256)
        return reply

    def detokenize(self, body: dict[str, Any]) -> dict[str, Any]:
        """vLLM's ``/detokenize``: the text of ``tokens``, special tokens included."""

        if not isinstance(body, dict):
            raise RequestError("the request body must be a JSON object")
        return {"prompt": self.tok.decode(self.token_ids(body.get("tokens"), "tokens"), skip_special_tokens=False)}

    def check(self, body: dict[str, Any], *, prepared: PreparedRequest | None = None) -> str | None:
        """Why the request cannot run, or None; rendered before a stream's headers are sent."""

        problem = self._check_fields(body)
        if problem:
            return problem
        if prepared is None:
            try:
                prepared = self._prepare(body, "messages" in body)
            except RequestError as exc:
                return str(exc)
        limit = self._context_limit()
        if limit is not None and len(prepared.prompt) >= limit:
            kind = "safe cache capacity" if limit == self._engine_capacity() else "context window"
            native = f" (model window: {self.native_context_window} tokens)" if self.native_context_window else ""
            return (f"{CONTEXT_LIMIT} {limit} tokens: the rendered prompt has {len(prepared.prompt)} tokens and leaves "
                    f"no room for a reply in the server's {limit}-token {kind}{native}, which exceeds the context "
                    f"window; shorten the prompt"
                    f"{self._restart(len(prepared.prompt) + 1)}")
        asked = body.get("max_tokens") or body.get("max_completion_tokens")
        if limit is not None and asked and len(prepared.prompt) + prepared.max_tokens > limit:
            kind = "safe cache capacity" if limit == self._engine_capacity() else "context window"
            return (f"{CONTEXT_LIMIT} {limit} tokens: the rendered prompt has {len(prepared.prompt)} tokens and "
                    f"requests {prepared.max_tokens} reply tokens, which exceeds the context window (the server's "
                    f"{limit}-token {kind}); reduce the prompt or reply length"
                    f"{self._restart(len(prepared.prompt) + prepared.max_tokens)}")
        return None

    def prepare_for_count(self, body: dict[str, Any], chat: bool) -> PreparedRequest:
        """Existing prompt/constraint validation without a generation-tier promise."""
        return self.prepare(body, chat, _for_generation=False)

    def prepare(self, body: dict[str, Any], chat: bool, *, _for_generation=True,
                _canonical_projection=None) -> PreparedRequest:
        from providerone.cleanup import finish, rollback

        def release_prepared_media():
            prepared.release_media()

        prepare_primary = None

        def notify_prepared_failure():
            capture = prepared.canonical
            if (capture is not None and isinstance(capture.credit, _CanonicalCredits)
                    and not isinstance(prepare_primary, (RequestError, RequestCancelled))):
                capture.credit.fail(prepare_primary)

        def release_prepared_canonical():
            prepared.retire_canonical_cache()

        operations = (notify_prepared_failure, release_prepared_media, release_prepared_canonical)

        def retire_prepared():
            finish(operations)

        if _canonical_projection is not None and not callable(_canonical_projection):
            raise TypeError("canonical API projection must be a trusted callable")
        problem = self._check_fields(body)
        if problem:
            raise refusal(problem)
        prepared = self._prepare(body, chat, for_generation=_for_generation)
        try:
            if prepared.canonical is not None:
                prepared._canonical_mode = "raw_ids" if not chat and isinstance(body.get("prompt"), list) else "frontend"
                if _canonical_projection is not None:
                    prepared.canonical = replace(prepared.canonical, projection=_canonical_projection)
            problem = self.check(body, prepared=prepared)
            if problem:
                raise refusal(problem)
            limit = self._context_limit()
            if limit is not None:
                prepared.max_tokens = min(prepared.max_tokens, limit - len(prepared.prompt))
            return prepared
        except BaseException as primary:
            prepare_primary = primary
            rollback(prepared, primary, retire_prepared)

    def sampling_for(self, body: dict[str, Any], *, for_generation: bool = True):
        """Keyed sampling, or None for greedy; RequestError if malformed. The request's ``seed`` keys its draws;
        without one each request draws a fresh random seed, so retries are independent (OpenAI's semantics).
        Count-only preparation (``for_generation`` False) checks the same fields but samples nothing: None, no seed."""

        from providerone.engine.exact_sampling import Sampling, fresh_seed

        fields = parse_numbers({k: body[k] for k in _SAMPLING_FIELDS if body.get(k) is not None})
        temp = float(fields.get("temperature", self.sampling["temperature"]))
        if temp <= 0:
            return None
        top_p = fields.get("top_p", self.sampling["top_p"])
        if top_p == 0:                                  # top_p 0 keeps only the likeliest token (HF): greedy
            return None
        seed = fields.get("seed")
        top_k = fields.get("top_k", self.sampling["top_k"])
        min_p = fields.get("min_p", self.sampling.get("min_p", 0.0))
        if not for_generation:
            return None
        return Sampling(int(seed) if seed is not None else fresh_seed(), temp, int(top_k), float(top_p),
                        float(min_p))

    def penalties_for(self, body: dict[str, Any]):
        """The request's active penalties over the server's defaults, None when off; RequestError if malformed or
        the engine has no penalty path (penalties apply under greedy decoding too, as in vLLM)."""

        from providerone.engine.penalties import Penalties
        from providerone.server.request_options import parse_logit_bias
        from providerone.server.token_routes import _vocab

        fields = parse_numbers({k: body[k] for k in PENALTY_FIELDS if body.get(k) is not None})
        value = {k: float(fields.get(k, self.sampling.get(k, off))) for k, off in PENALTY_FIELDS.items()}
        raw_bias = body.get("logit_bias")
        vocab = None
        if isinstance(raw_bias, dict) and raw_bias:
            config = getattr(getattr(self.engine, "target", None), "config", None)
            if config is None:
                config = getattr(getattr(self.engine, "w", None), "config", None)
            vocab = getattr(config, "vocab", None)
            if type(vocab) is not int or vocab <= 0:
                vocab = _vocab(self.tok)
            if type(vocab) is not int or vocab <= 0:
                raise RequestError("logit_bias requires the model's output vocabulary metadata")
        bias = parse_logit_bias(raw_bias, vocab)
        penalties = Penalties(value["presence_penalty"], value["frequency_penalty"], value["repetition_penalty"], bias=bias)
        if not penalties.active:
            return None
        if not applies_penalties(self.engine):
            if bias:
                raise RequestError("this model's engine does not apply logit_bias; omit active bias")
            raise RequestError("this model's engine does not apply presence, frequency or repetition penalties: "
                               "send them as 0, 0 and 1 (or omit them)")
        return penalties

    def _http_generation_owner(self, cancelled):
        """The HTTP payload owner a generation will pay, bound to its cancellation first."""
        pool = getattr(self, "host_payload_pool", None)
        if pool is None:
            return None
        from providerone.server.host_payload import current

        owner = current()
        if owner is None:
            # A direct, non-HTTP caller cannot borrow socket/phase authority.
            # Preserve its original conservative commitment check unchanged.
            from providerone.cuda.capacity import admit_host_commitment
            record = self.engine.retention_catalog.host_resource_envelope["static_maximum_projection"]
            admit_host_commitment(record["global_host_commitment_bytes"],
                                  materialized_owned_bytes=record["materialized_owned_bytes"])
            return None
        if owner.pool is not pool:
            raise ValueError("HTTP generation belongs to a different host payload pool")
        if cancelled is not None:
            owner.cancelled = cancelled
        return owner

    def _reserve_http_generation(self, owner, prepared):
        """Pay the prepared request's generation before any Stream/RPC owner exists.

        Its token extent is the actual prompt plus the output it may append:
        thinking/tool/grammar/gating regions keep the full context envelope;
        only a plain no-thinking operation has no legal forced/gated
        continuation beyond its effective requested token cap.
        """
        context = owner.pool.context_tokens
        output = context
        if (not prepared.thinking and not prepared.tools and prepared.grammar is None
                and prepared.calls is None):
            output = min(context, max(1, prepared.max_tokens))
        extent = min(context, len(prepared.prompt) + output)
        # An engine whose scheduler holds each reply to its paid ceiling lets the token-proportional owners grow
        # with the reply (fund_output) instead of paying the whole extent before the first token.
        incremental = getattr(getattr(self, "engine", None), "supports_output_funding", False) is True
        owner.generation(body_bytes=owner.body_bytes, output_tokens=output, extent_tokens=extent,
                         **({"prompt_tokens": len(prepared.prompt)} if incremental else {}))

    def run(self, body: dict[str, Any], chat: bool, emit: Callable[[dict[str, Any]], bool], *,
            prepared: PreparedRequest | None = None, cancelled: Callable[[], bool] | None = None,
            request_id: str | None = None, arrived: float | None = None,
            progress: Callable[[dict[str, Any]], bool] | None = None,
            delivery: health.Delivery | None = None, _canonical_projection=None) -> dict[str, Any]:
        """One reply; once ``cancelled()`` holds, a waiting request raises ``RequestCancelled`` unstarted, a running one stops at its next round and raises it after ``generate``.

        ``request_id`` names the request in its ``providerone`` block and ``done`` line (one is made if None);
        ``arrived`` is the handler's clock when the request came (perf_counter): its timings start there.
        ``progress`` receives llama.cpp's ``prompt_progress`` (total, cache, processed, time_ms) while the prompt
        prefills, where the engine reports it, and returns False once the client has gone. ``delivery`` (the HTTP
        owner's ``health.Delivery``) counts the request when its reply was written, not when it was made."""

        if prepared is not None and getattr(prepared, "count_only", False):
            raise RequestError("count-only preparation cannot be used for generation; prepare the request for generation")
        from providerone.cleanup import error_name, raise_failures
        from jinja2.exceptions import TemplateError

        # Prepay status/transport storage before internal preparation can own
        # optional metadata. A caller-supplied Prepared is still caller-owned
        # if admission fails before this operation begins.
        cleanup_errors = [None, None, None, None, None, None, None]
        cleanup_order = (6, 2, 4, 5, 0, 1, 3)
        _media_primary = None
        publication_intent = None
        canonical_capture = None
        cache_frontend = False
        host_owner = self._http_generation_owner(cancelled)
        # The same owner funds this reply's decoded presentation as it grows.
        presentation_owner = host_owner
        if host_owner is not None and prepared is not None:
            # A refused caller-supplied Prepared stays caller-owned.
            self._reserve_http_generation(host_owner, prepared)
            host_owner = None
        entered = time.perf_counter()
        request_id = request_id or new_request_id()
        arrived = entered if arrived is None else float(arrived)
        try:
            if prepared is None:            # admitted before preparing; that wait is queued
                prepared = self.prepare(body, chat,
                    **({"_canonical_projection": _canonical_projection} if _canonical_projection is not None else {}))
                prepare_s, admitted_s = time.perf_counter() - entered, entered - arrived
                if host_owner is not None:
                    # Its token extent exists only now; this operation owns the refusal cleanup.
                    self._reserve_http_generation(host_owner, prepared)
            else:
                prepare_s, admitted_s = entered - arrived, 0.0
            cache_frontend = prepared.canonical is not None or prepared._canonical_retired
            if prepared.grammar is not None or prepared.calls is not None:
                reason = self._retained_constraint_refusal()
                if reason is not None:
                    raise RequestError(reason)
            prompt, max_tokens = prepared.prompt, prepared.max_tokens
            tools, thinking = prepared.tools, prepared.thinking
            wire_capture = False
            wire_declined = cache_frontend
            wire_calls = wire_text = None
            wire_chars = wire_parts = 0
            original_emit = emit

            if cache_frontend and tools:
                from providerone.engine.prefix_blocks import PrefixCapacity
                from providerone.server.errors import CapacityError

                def emit(delta):
                    nonlocal wire_capture, wire_declined, wire_chars, wire_parts
                    accepted = original_emit(delta)
                    if accepted and delta is not None and wire_capture and delta.get("tool_calls"):
                        chars, parts = wire_chars, wire_parts
                        for call in delta["tool_calls"]:
                            function = call.get("function", {})
                            chars += (len(call.get("id", "")) + len(call.get("namespace", ""))
                                      + len(function.get("name", "")) + len(function.get("arguments", "")))
                            parts += 8 + len(call) + len(function)
                        credit = canonical_capture.credit
                        bound = (_CanonicalCredits.render_bound(chars, parts) if isinstance(credit, _CanonicalCredits)
                                 else credit.pool.render_bound(chars, parts))
                        try:
                            credit.set("canonical-wire", bound, allow_wait=False)
                        except (PrefixCapacity, CapacityError) as refusal:
                            _retire_cache_refusal(refusal)
                            # The wire has accepted this frame, so ordinary
                            # generation continues. No unpaid duplicate survives.
                            wire_capture, wire_declined = False, True
                            wire_calls.clear()
                            wire_text["content"] = wire_text["reasoning_content"] = ""
                        else:
                            _accepted_tool_delta(wire_calls, delta)
                            wire_chars, wire_parts = chars, parts
                    return accepted

            markers = self.thinking_markers
            split_reasoning = chat and (thinking or markers == CHANNEL_MARKERS)
            gemma = markers == CHANNEL_MARKERS
            policy = ToolCallPolicy(body)
            sampling = prepared.sampling
            # end tokens end the reply and stay out of its text, unless it asks ignore_eos of an engine that reads it
            takes_stop_eos = "stop_eos" in inspect.signature(self.engine.generate).parameters
            ends = () if prepared.ignore_eos and (self.reads_ignore_eos or takes_stop_eos) else tuple(self.engine.eos)
            stops = StopStrings(prepared.stop, self.tok, ends)
            out: list[int] = []
            sent = {"reasoning": 0, "content": 0}
            stopped = {"client": False, "stop": False}
            failed: list[Exception | None] = [None]  # preallocated callback failure cell; no append on exhaustion
            # Parallel calls stream argument deltas. Single-call requests parse the final text.
            strict = prepared.calls
            family_calls = getattr(self.template, "calls", None)   # a renderer's own call grammar (DeepSeek-V4.1 DSML)
            # tools the client has but forbids for this request (Responses' allowed_tools): never read as calls
            withheld = body.get("_withheld_tools")
            withheld = frozenset(str(name).lower() for name in withheld) if isinstance(withheld, list) else ()
            controls = (() if strict is not None or prepared.grammar is not None or not (split_reasoning or tools)
                        else getattr(family_calls, "controls", ()))
            stream = StreamDecoder(self.tok, ends, literal=gemma and split_reasoning, controls=controls)
            calls_stream = ((strict.reader() if strict is not None else
                             family_calls.streamer(tools, withheld) if family_calls is not None else
                             ToolCallStreamer(tools))
                            if tools and not policy.single and body.get("stream")
                            and (prepared.grammar is None or strict is not None)
                            and (strict is not None or not gemma) else None)
            answer_raw = [""]
            answer_positions = [()]
            # the family's incremental frame reader: each round reads only what the last round's answer left open
            frames = family_calls.frames() if controls else None
            if gemma:                            # Gemma's channel split and call hiding, read a round at a time
                from providerone.server.gemma_values import GemmaCallHider, GemmaThinkingReader
                gemma_split = GemmaThinkingReader(opened=prepared.thought_open, expect_thinking=thinking,
                                                  allow_tool_calls=bool(tools))
                gemma_hide = GemmaCallHider()
            native_starts = tuple(t for t in (self.tok.token_to_id("<|channel>"), self.tok.token_to_id("<|think|>"))
                                  if t is not None) if gemma else ()
            grammar_state = [None]  # request-owned boundary, independent of producer/rank matcher copies
            def answer_boundary():
                return grammar.AnswerBoundary(None, think_end=self.tok.token_to_id(markers[1]),
                    think_starts=native_starts, thought_open=prepared.thought_open, decode=self.tok.decode,
                    answer_headers=tuple("<|tool_call>call:" + tool_spec_name(t) + "{" for t in tools))
            # Raw completions have no template framing: they stream visible text directly unless their prompt
            # left a channel open. A native channel/think start in such a reply starts the same boundary there
            # (lazy_base/lazy_prefix): text already emitted stays; the rest is routed exactly as before.
            lazy_raw = gemma and prepared.grammar is None and not chat and not prepared.thought_open
            lazy_base, lazy_prefix = [0], [""]
            if gemma and prepared.grammar is None and (chat or prepared.thought_open):
                grammar_state[0] = answer_boundary()
            forced_close = [None]  # at most one explicit budget event in this logical reply
            loop_closed = [None]   # the thinking loop guard's close of this reply's thought, once it closes it
            answer_stream = (StreamDecoder(self.tok, ends, literal=prepared.grammar is not None)
                             if not (gemma and split_reasoning) and (prepared.grammar is not None or gemma) else None)
            answer_fed = [0]

            def normal_tool_end() -> bool:
                return not stopped["stop"] and bool(out and out[-1] in ends)

            def visible(finished: bool) -> tuple[str, str]:
                raw = stream.final() if finished else stream.text
                # Match stop strings before splitting reasoning from answer text.
                # (streaming: ``stream.text`` only grows, so stops are looked for in its new characters)
                raw = stops.visible(raw, partial=not finished, extends=not finished) if stops.strings else raw
                if gemma and split_reasoning:
                    boundary = grammar_state[0]
                    call_start = None
                    if (tools and boundary is not None and boundary.answer_offset is not None
                            and boundary.thinking_close_offset is None):
                        # The matcher can prove a native call even when its
                        # preceding thought omitted the close. Keep that intent
                        # without independently parsing/rejoining text phases.
                        call_start = len(self.tok.decode(
                            [token for token in out[:boundary.answer_offset] if token not in ends],
                            skip_special_tokens=False))
                        if call_start > len(raw):
                            call_start = None  # a user stop cut precedes that intent
                    reasoning, answer = gemma_split(raw, finished=finished, answer_start=call_start)
                elif grammar_state[0] is not None:
                    from providerone.token_metadata import decode_presentation
                    toks = out[lazy_base[0]:] if lazy_base[0] else out
                    offset = grammar_state[0].answer_offset
                    if offset is None:
                        pending = grammar_state[0].pending_answer_offset
                        prefix = (decode_presentation(self.tok, [t for t in toks[:pending] if t not in ends])
                                  if pending is not None and not finished else raw)
                        answer = ""
                        if gemma and not grammar_state[0].opened_thought:
                            # An ambiguous prefix stays buffered until a real
                            # close or normal finality proves direct content.
                            prefix = ""
                            if finished:
                                answer_stream.add(toks[answer_fed[0]:])
                                answer_fed[0] = len(toks)
                                answer = answer_stream.final()
                    else:
                        close_at = grammar_state[0].thinking_close_offset
                        prefix_end = close_at if close_at is not None else offset
                        prefix = decode_presentation(self.tok, [t for t in toks[:prefix_end] if t not in ends])
                        answer_stream.add(toks[offset + answer_fed[0]:])
                        answer_fed[0] = max(0, len(toks) - offset)
                        answer = answer_stream.final() if finished else answer_stream.text
                    if gemma and not split_reasoning and prepared.grammar is None and answer:
                        from providerone.server.gemma_values import _clean_controls
                        answer = _clean_controls(answer, finished=finished)
                    if lazy_base[0]:
                        answer = lazy_prefix[0] + answer
                    if split_reasoning:
                        reasoning = split_thinking(prefix, finished=finished, markers=markers)[0]
                        # Preserve the legacy unframed prefix for other model
                        # families; Gemma is routed as one complete text above.
                        if offset is None and not reasoning:
                            reasoning = prefix
                    else:
                        reasoning = ""
                elif controls:
                    reasoning, answer, answer_positions[0] = family_calls.reply_parts(
                        raw, thinking=split_reasoning, finished=finished, controls=stream.control_offsets,
                        normal_end=finished and normal_tool_end(), allow_calls=bool(tools))
                elif split_reasoning:
                    reasoning, answer = split_thinking(raw, finished=finished, markers=markers)
                    if finished and tools and not gemma and not answer:
                        # the end parser's split (below): a call missing only its closer, in a block that never closed,
                        # ends the reasoning where it starts, so its markup is the call and never reasoning_content
                        fixed = split_thinking(normalize_qwen_tool_markup(raw, finished=normal_tool_end()), finished=True, markers=markers)
                        if fixed[1]:
                            reasoning, answer = fixed
                else:
                    reasoning, answer = "", raw
                answer_raw[0] = answer
                if strict is not None:
                    answer = strict.content(answer, finished=finished)
                elif tools and gemma and prepared.grammar is None:
                    answer = gemma_hide(answer, finished=finished)
                elif tools and prepared.grammar is None:
                    answer = (family_calls.hide(answer, finished=finished, positions=answer_positions[0], frames=frames)
                              if controls else
                              policy.content(answer, finished=finished) if policy.single else
                              family_calls.hide(answer, finished=finished) if family_calls is not None
                              else hide_tool_calls(answer, finished=finished))
                if tools and (prepared.grammar is None or strict is not None):
                    answer = visible_tool_prose(answer)
                return reasoning, answer

            serving: list[Any] = [None]

            def client_alive() -> bool:
                """A host-payload growth wait's ~1 s tick: keepalive, and False once the client left."""
                return bool(emit(None)) and not (cancelled is not None and cancelled())

            def on_tokens(new: list[int]) -> bool:
                # True stops the engine after this round; engines that finish on both ranks keep calling and get True
                if stopped["client"] or stopped["stop"] or failed[0] is not None:
                    return True
                try:
                    if not new:                # a tick while the request waits or its prompt fills: keepalive, client check
                        if not emit(None) or (cancelled is not None and cancelled()):
                            stopped["client"] = True
                        elif presentation_owner is not None:
                            presentation_owner.fund_output(len(out), tick=client_alive)
                        return stopped["client"]
                    if presentation_owner is not None:
                        # Before ``out`` or any string grows: keep the paid reply ceiling (and its
                        # token-proportional owners) ahead of these tokens -- a gate's fix tokens are
                        # not scheduler-produced and may pass the old ceiling -- then pay their
                        # decoded text/reply/encoder bytes. A bounded wait then fails this request.
                        presentation_owner.fund_output(len(out) + len(new), tick=client_alive)
                        presentation_owner.present(new, tick=client_alive)
                    if stops.strings:
                        kept = []
                        for token in new:             # token by token: the round's width cannot move the cut
                            kept.append(token)
                            out.append(token)
                            if token not in stops.skip and stops.hit(out):
                                stopped["stop"] = True
                                break
                        new = kept
                    else:
                        out.extend(new)
                    fed = new
                    if lazy_raw and grammar_state[0] is None:
                        start = next((index for index, token in enumerate(new) if token in native_starts), None)
                        if start is not None:
                            stream.add(new[:start])
                            # The text before the opener is final: no held-back partial stop/character
                            # end (token-level stop cuts already applied to these tokens).
                            lazy_prefix[0] = visible(True)[1]
                            lazy_base[0] = len(out) - len(new) + start
                            grammar_state[0] = answer_boundary()
                            new = new[start:]
                    if grammar_state[0] is not None:
                        for token in new:
                            if grammar_state[0].observed == forced_close[0]:
                                grammar_state[0].force_think_close(token)
                            else:
                                grammar_state[0].advance([token])
                    stream.add(new)
                    new = fed
                    reasoning, answer = visible(False)
                    delta: dict[str, Any] = {}
                    if len(reasoning) > sent["reasoning"]:
                        delta["reasoning_content"] = reasoning[sent["reasoning"]:]
                    if len(answer) > sent["content"]:
                        delta["content"] = answer[sent["content"]:]
                    if delta:
                        if not emit(delta):
                            stopped["client"] = True
                        else:
                            # Callback acceptance follows canonical token commit.
                            # HTTP's callback includes write+flush, not peer receipt.
                            sent["reasoning"], sent["content"] = len(reasoning), len(answer)
                            if wire_capture and canonical_capture.stream:
                                # Retain existing immutable parser strings, not a
                                # second repeatedly concatenated streaming copy.
                                if "content" in delta:
                                    wire_text["content"] = answer
                                if "reasoning_content" in delta:
                                    wire_text["reasoning_content"] = reasoning
                    if (not delta and body.get("stream")
                            and time.perf_counter() - last_ping[0] >= 1.0):
                        last_ping[0] = time.perf_counter()
                        if not emit(None):
                            stopped["client"] = True
                    if calls_stream is not None and not stopped["client"]:
                        call_deltas = (calls_stream.feed(answer_raw[0], positions=answer_positions[0], frames=frames)
                                       if controls else calls_stream.feed(answer_raw[0]))
                        for call_delta in call_deltas:   # never the reasoning
                            if not emit(call_delta):
                                stopped["client"] = True
                                break
                    if not stopped["client"] and cancelled is not None and cancelled():   # every round, text or not
                        stopped["client"] = True
                    if serving[0] is not None:
                        serving[0].saw()
                except Exception as exc:        # noqa: BLE001  raised after generate returns, never into the engine
                    if failed[0] is None:
                        failed[0] = exc
                    return True
                return stopped["client"] or stopped["stop"]

            last_ping = [time.perf_counter()]

            def pulse() -> bool:
                """Existing SSE comments only; no new bytes/protocol for nonstream replies."""
                now = time.perf_counter()
                if body.get("stream") and now - last_ping[0] >= 1.0:
                    last_ping[0] = now
                    stopped_here = on_tokens([])
                    if failed[0] is not None:
                        raise failed[0]  # queue callback has no active engine/native frame
                    return stopped_here
                return stopped["client"]

            draft = body.get("draft", True) is not False
            required = tools and strict is None and tool_choice_requires_call(body.get("tool_choice"))
            gate = self._call_gate(prompt, tools, thinking=thinking) if required else None      # strict calls: the grammar requires them

            options: dict[str, Any] = {} if draft else {"draft": False}
            probabilities = None
            if body.get("logprobs"):
                from providerone.engine.probabilities import Probabilities

                probabilities = Probabilities(body.get("top_logprobs") or 0, len(prompt), max_tokens)
                options["probabilities"] = probabilities
            if takes_stop_eos:
                options["stop_eos"] = not prepared.ignore_eos
            shaped = prepared.grammar is not None or prepared.think_budget > 0 or prepared.thinking_loop_guard
            think_end = self.tok.token_to_id(markers[1]) if chat and thinking and shaped else None
            budget = self._think_budget(prepared, think_end)
            if gemma and grammar_state[0] is not None:
                if budget is not None:
                    budget.intent = grammar_state[0]
                if gate is not None:
                    gate.intent = grammar_state[0]
            # background: the request's own priority (OpenAI's service_tier "flex" when it sends none), else
            # --name-priority's default for its id; title requests always
            if "priority" in body:
                priority = body["priority"]
            elif body.get("service_tier") == "flex":
                priority = "background"
            else:
                priority = "background" if self.reply_model(body) in getattr(self, "background_ids", ()) else None
            background = priority == "background" or (chat and is_title_request(body.get("messages"), tools))
            concurrent = getattr(self.engine, "concurrent", False)
            turns = None if concurrent else self._turns()
            if concurrent and background and "background" in inspect.signature(self.engine.generate).parameters:
                options["background"] = True            # the engine's scheduler orders its lanes and prompts
            session = body.get("user")                  # OpenAI's end-user id (X-Session-Id sets it): prefix pins
            if isinstance(session, str) and session and "session" in inspect.signature(self.engine.generate).parameters:
                options["session"] = session
            # one engine at a time: a background reply yields between rounds (not on two ranks, which decode to the end)
            yielding = background and turns is not None and getattr(self.engine, "tp", 1) == 1
            gates = [g for g in (gate, budget, Yield(turns) if yielding else None) if g is not None]

            cached: list[int] = []              # the prompt tokens the first run found cached (usage's cached_tokens)
            queued = [admitted_s]               # seconds waiting for the engine's turn (and for admission)

            def filled(total: int, cache: int, processed: int, elapsed_ms: float) -> bool:
                """The first run's prompt progress, until its first token; True: the client has gone."""
                if out or stopped["client"]:
                    return stopped["client"]
                if cancelled is not None and cancelled():
                    stopped["client"] = True
                    return True
                # Empty callback is already the SSE keepalive contract. Poll it
                # independently of opt-in progress frames, and never throw IO
                # into a running engine: on_tokens retains that failure.
                if body.get("stream") and time.perf_counter() - last_ping[0] >= 1.0:
                    last_ping[0] = time.perf_counter()
                    if on_tokens([]):
                        return True
                if progress is not None and not progress({"total": total, "cache": cache, "processed": processed,
                                                          "time_ms": int(elapsed_ms)}):
                    stopped["client"] = True
                return stopped["client"]

            # Nonstream clients have no progress writer, but still need the
            # supported engine's chunk-boundary disconnect poll during prefill.
            reports = ((progress is not None or cancelled is not None or body.get("stream"))
                       and "progress" in inspect.signature(self.engine.generate).parameters)

            generation_started = False

            def generate(ids: list[int], count: int, feed: Callable[[list[int]], bool]) -> Any:
                nonlocal released, generation_started
                if yielding and cached:                 # a run after a cut: foreground requests waiting go first
                    release()
                    waited = time.perf_counter()
                    try:
                        turns.take(True, cancelled, **({"tick": pulse} if body.get("stream") else {}))
                        released = False                # ownership returns only after take succeeds
                    finally:
                        queued[0] += time.perf_counter() - waited
                extra = dict(options)
                if publication_intent is not None:
                    extra["_cache_publication"] = publication_intent
                if cached and "cache_prompt" in inspect.signature(self.engine.generate).parameters:
                    # Budget/call continuations are the SAME logical request.
                    # Do not replace its reusable original prompt checkpoints
                    # with a prompt containing generated/forced reply tokens.
                    extra["cache_prompt"] = False
                if stops.strings and "token_limit" in inspect.signature(self.engine.generate).parameters:
                    # A verified block can contain a stop before its final token.
                    # Resolve that boundary before any recurrent/KV commit. This
                    # pure worker callback owns neither output IO nor caller state;
                    # continuations include their already generated target prefix.
                    from providerone.cuda.reply_text import stop_prefix_limit

                    baseline = tuple(stops.tail_ids(ids, start=len(prompt)))
                    extra["token_limit"] = lambda new, prefix: stop_prefix_limit(stops, baseline, prefix, new)
                if prepared.grammar is not None:    # response_format: a fresh grammar state, after </think> when thinking
                    spec, compiled = prepared.grammar
                    # Reconstruct exactly this subrun's already committed reply,
                    # not merely whether a close occurred. Partial structured
                    # answers and forced tool prefixes must keep matcher state.
                    opener = (self.tok.token_to_id(strict.opener) if strict is not None and think_end is not None else None)
                    constraint = self._grammars().constraint(compiled, think_end=think_end, spec=spec,
                        decode=self.tok.decode,
                        **({"think_starts": native_starts, "thought_open": prepared.thought_open,
                            "stop_ids": self.engine.eos} if gemma and think_end is not None else {}),
                        **({"answer_start": opener, "answer_opener": strict.opener,
                            "answer_headers": strict.thinking_headers} if opener is not None else {}))
                    if grammar_state[0] is None:
                        grammar_state[0] = constraint.fresh_boundary()
                    if budget is not None:
                        budget.intent = grammar_state[0]
                    prior = ids[len(prompt):]
                    for index, token in enumerate(prior):
                        if index == forced_close[0]:
                            constraint.force_think_close(token)
                        else:
                            constraint.advance([token])
                    if prior and constraint.answer_offset == len(prior):
                        # A budget continuation starts at the empty answer root.
                        # Preserve that established active-root rank wire contract.
                        constraint = self._grammars().constraint(compiled, spec=spec)
                    extra["constraint"] = constraint
                if prepared.vision is not None:          # a gate's continuation keeps the images, positions extended
                    media = prepared.vision.token_ids
                    same = ids is media or list(ids) == list(media)
                    if same:
                        extra["vision"] = prepared.vision
                    elif getattr(self.vision, "is_media_runtime", False) or callable(getattr(self.vision, "continued", None)):
                        extra["vision"] = self.vision.continued(prepared.vision, ids)
                    elif hasattr(self.vision.frontend, "continued"):
                        extra["vision"] = self.vision.frontend.continued(prepared.vision, ids)
                    else:
                        from providerone.vision.qwen_processing import continued

                        extra["vision"] = continued(prepared.vision, ids, self.vision.frontend.config)
                if reports and not cached:              # the first run's prompt only: a later run's prompt is the reply's
                    extra["progress"] = filled
                if prepared.penalties is not None:      # a gate's continuation re-reads reply tokens as prompt: count them
                    extra["penalties"] = replace(prepared.penalties, prompt_length=len(prompt))
                if prepared.prompt_ids is not None and len(ids) == len(prompt):
                    # generate_gated's every run starts with the prompt, so a run as long as it is the prompt
                    extra["prompt_ids"] = prepared.prompt_ids
                funding = None if presentation_owner is None else presentation_owner.output_funding
                if funding is not None:
                    funding.start(len(out))             # this call's mailbox gets the paid remainder
                    extra["output_funding"] = funding
                generation_started = True
                stats = self.engine.generate(ids, count, sampling, feed, **extra)
                if not cached:
                    cached.append(int((stats or {}).get("cached") or 0))
                return stats

            # an engine that decodes concurrent requests together (``concurrent``) takes them as they come
            if turns is not None:
                waited = time.perf_counter()
                try:
                    turns.take(background, cancelled, **({"tick": pulse} if body.get("stream") else {}))
                except RequestCancelled:
                    # No engine turn was acquired, but this admitted request still has an outcome and queue time.
                    with health.of(self).running(len(prompt), out, arrived, delivery) as request:
                        request.stats = {"queue_s": round(queued[0] + time.perf_counter() - waited, 4)}
                        raise
                queued[0] += time.perf_counter() - waited
            released = turns is None
            settlement_started = None

            def release() -> None:              # the engine's turn goes back once, as soon as generation ends
                nonlocal released
                if not released:
                    released = True
                    turns.give()

            @contextmanager
            def retire_cancelled_native():
                try:
                    yield
                except (RequestCancelled, GeneratorExit):
                    # generate_gated is synchronous: the producer has stopped.
                    # Retire before Health/Turns/metadata lose request ownership,
                    # including a consumer close during final reply processing.
                    if generation_started and getattr(self.engine, "supports_canonical_prefix_archive", False) is True:
                        try:
                            self.engine.drain()
                        except BaseException as retirement:
                            cleanup_errors[6] = retirement
                    raise

            try:
                # running until its reply is made, then counted with how it ended; /health reads ``out``; rounds never call in
                with health.of(self).running(len(prompt), out, arrived, delivery) as request, retire_cancelled_native():
                    generation_primary = None
                    try:
                        if cancelled is not None and cancelled():            # the client left while this request waited
                            raise RequestCancelled("the client left before the request started")
                        if cache_frontend:
                            # Transfer optional metadata under the existing
                            # frontend turn. A reused Prepared can still generate
                            # but cannot borrow another run's retired snapshot.
                            canonical_capture = prepared.canonical
                            if canonical_capture is not None:
                                if canonical_capture.kind != "unfunded":
                                    prepared._canonical_mode = "raw_ids" if canonical_capture.kind == "ids" else "frontend"
                                prepared._canonical_retired = True
                                prepared.canonical = None
                            canonical_eligible = canonical_capture is not None and canonical_capture.kind != "unfunded"
                            wire_declined = not canonical_eligible
                            wire_capture = canonical_eligible and canonical_capture.stream
                            if wire_capture:
                                wire_calls = [] if tools else None
                                wire_text = {"content": "", "reasoning_content": ""}
                            publication_intent = self.engine.cache_publication_intent(prepared._canonical_mode)
                        serving[0] = request
                        try:
                            def forced(index):
                                if forced_close[0] is not None:
                                    raise RuntimeError("a logical reply cannot force its thinking close twice")
                                forced_close[0] = index
                                rule = budget.loop_rule if budget is not None else None
                                if rule is not None:    # the guard's close, not the count's (ThinkBudget.cut)
                                    loop_closed[0] = {"closed": True, "rule": rule, "at": index}
                            stats = request.stats = generate_gated(generate, prompt, max_tokens, gates, on_tokens,
                                                                    on_think_close=forced)
                            # counted and logged once the engine has returned: no IO or lock inside its round
                            if loop_closed[0] is not None and loop_closed[0]["at"] >= len(out):
                                loop_closed[0] = None      # a stop string ended the reply before the forced close
                            if loop_closed[0] is not None:
                                metrics.of(self).thinking_loop_closed(loop_closed[0]["rule"])
                                print(thinking_loop_note(request_id, loop_closed[0]["at"], loop_closed[0]["rule"]),
                                      flush=True)
                        finally:
                            serving[0] = None
                    except BaseException as generation_error:
                        generation_primary = generation_error
                        raise
                    finally:
                        if cache_frontend:
                            settlement_started = time.perf_counter()
                        callback_primary = failed[0] if failed[0] is not None else generation_primary
                        if stopped["client"] and callback_primary is None:
                            callback_primary = RequestCancelled("the client left during the reply")
                        _callback_native_cause = (BaseException.__cause__.__get__(callback_primary)
                                                  if callback_primary is not None else None)
                        _callback_native_context = (BaseException.__context__.__get__(callback_primary)
                                                    if callback_primary is not None else None)
                        try:
                            cancel_pending = (generation_started
                                and getattr(self.engine, "supports_canonical_prefix_archive", False) is True
                                and isinstance(callback_primary, (RequestCancelled, GeneratorExit)))
                            if publication_intent is None and not cancel_pending:
                                release()
                            request.stats = {**(request.stats or {}),
                                             **timings(request.stats or {}, len(out), queued[0], prepare_s, arrived,
                                                       request.first)}
                            request.stats.pop("_first_token_at", None)      # a clock reading, not a timing
                        except BaseException as bookkeeping:
                            if callback_primary is not None and bookkeeping is not callback_primary:
                                raise callback_primary from bookkeeping
                            raise
                    if failed[0] is not None:
                        raise failed[0]
                    if stopped["client"]:
                        raise callback_primary
                    reasoning, answer = visible(True)
                    if calls_stream is not None and strict is None and normal_tool_end():
                        # Only a normal actual terminal resolves malformed-JSON
                        # raw fallback. Never finalize on cancel/error/reply cap
                        # or a user stop that can cut a still-valid call short.
                        call_deltas = (calls_stream.feed(answer_raw[0], finished=True, positions=answer_positions[0])
                                       if controls else calls_stream.feed(answer_raw[0], finished=True))
                        for call_delta in call_deltas:
                            if not emit(call_delta):
                                stopped["client"] = True
                                raise RequestCancelled("the client left during the terminal tool reply")
                    final: dict[str, Any] = {}
                    if len(reasoning) > sent["reasoning"]:
                        final["reasoning_content"] = reasoning[sent["reasoning"]:]
                    from providerone.token_metadata import decode_presentation

                    raw_text = (stream.final() if controls or (gemma and split_reasoning) else
                                decode_presentation(self.tok, [t for t in out if t not in ends]))
                    text = stops.visible(raw_text)
                    calls_complete = True
                    if strict is not None:          # a strict reply's calls follow its grammar exactly: read as written
                        raw_answer = answer_raw[0] if prepared.grammar is not None or (gemma and split_reasoning) else text
                        content, calls, calls_complete = strict.parse_finished(raw_answer, max_calls=policy.max_calls)
                    elif tools and controls:
                        content, calls = family_calls.parse(answer_raw[0], tools, max_calls=policy.max_calls,
                                                            finished=normal_tool_end(), positions=answer_positions[0],
                                                            withheld=withheld)
                        calls_complete = family_calls.complete(answer_raw[0], answer_positions[0],
                                                               finished=normal_tool_end())
                        if family_calls.opener in content:      # the reason only: never the reply's words
                            reason = family_calls.text_reason(answer_raw[0], tools, answer_positions[0],
                                                              finished=normal_tool_end(), withheld=withheld)
                            print(f"[providerone] {request_id} kept a tool-call block as text: {reason}", flush=True)
                        if unoffered := family_calls.unoffered(calls, tools):
                            print(f"[providerone] {request_id} called tools the request does not offer: {unoffered}", flush=True)
                    elif tools and prepared.grammar is None:
                        if not gemma:
                            text = normalize_qwen_tool_markup(text, finished=normal_tool_end())
                        if split_reasoning and gemma:
                            raw_answer = answer_raw[0]
                        else:
                            raw_answer = split_thinking(text, finished=True, markers=markers)[1] if split_reasoning else text
                        if family_calls is not None:
                            content, calls = family_calls.parse(raw_answer, tools, max_calls=policy.max_calls,
                                                                finished=normal_tool_end(), withheld=withheld)
                        elif gemma:
                            content, calls = parse_tool_calls_from_content(
                                raw_answer, tools, max_calls=policy.max_calls, finished=normal_tool_end(),
                                verbatim_prose=True)
                        else:
                            content, calls = parse_tool_calls(raw_answer, tools, max_calls=policy.max_calls,
                                                              finished=normal_tool_end())
                        calls_complete = tool_calls_complete(raw_answer, tools, finished=normal_tool_end())
                        shown = policy.content(content)
                        # a one-call request whose only call could not be parsed shows its markup rather than an empty reply
                        content = shown if calls or shown.strip() else content
                    else:
                        content, calls = answer, None
                    if tools and (prepared.grammar is None or strict is not None):
                        if not calls and not content and answer_raw[0].isspace():
                            content = answer_raw[0]  # restore held model-only whitespace after no-call proof
                        content = visible_tool_prose(content, calls=bool(calls))
                    # the calls already sent as deltas; the handler sends the rest (a call the streamer could not follow)
                    streamed = calls_stream.index + 1 if calls_stream is not None and calls_stream.streamed else 0
                    if not controls and streamed > len(calls or ()):
                        hide = family_calls.hide if family_calls is not None else hide_tool_calls
                        content = hide(content, finished=True).strip()   # those calls are the streamed deltas
                    sent_text = answer[:sent["content"]]
                    lead = sent_text if content.startswith(sent_text) else sent_text.lstrip()
                    tail = content[len(lead):] if content.startswith(lead) else ""
                    if tail:
                        final["content"] = tail
                    ended = stopped["stop"] or bool(out and out[-1] in ends)
                    # An emitted head is not a completed strict call. Retain all
                    # prior calls/partial deltas, but report the actual stop/budget
                    # outcome when any opened strict call remained unfinished.
                    stream_complete = calls_stream is None or strict is not None or calls_stream.complete
                    finished_calls = bool(calls or (streamed and ended)) and calls_complete and stream_complete
                    finish = request.outcome = "tool_calls" if finished_calls else ("stop" if ended else "length")
                    if publication_intent is not None and wire_declined:
                        request.stats = {**(request.stats or {}), "cache_publication": {
                            "schema": "providerone.frontend-canonical-publication-v1",
                            "status": "canonical_metadata_retired" if canonical_capture is None else canonical_capture.decline,
                            "complete": False}}
                    elif publication_intent is not None and (not tools or (calls_complete and stream_complete)):
                        # Streamed heads/arguments already have wire identity;
                        # never publish fresh UUIDs from the terminal parser.
                        if canonical_capture.stream:
                            # Flush precisely the handler's existing final deltas
                            # before publication; return no duplicate final frame.
                            if final and not emit(final):
                                raise RequestCancelled("the client left during canonical finalization")
                            for index, call in enumerate(calls or ()):
                                if index >= streamed:
                                    if not emit({"tool_calls": [{"index": index, **call}]}):
                                        raise RequestCancelled("the client left during canonical tool finalization")
                            if wire_capture:
                                calls = _finished_wire_calls(wire_calls) if wire_calls else calls
                            visible_content = wire_text["content"] + final.get("content", "")
                            visible_reasoning = wire_text["reasoning_content"] + final.get("reasoning_content", "")
                            final = {}
                            streamed = len(calls or ())
                        else:
                            visible_content, visible_reasoning = content, reasoning
                        from providerone.engine.prefix_blocks import PrefixCapacity
                        from providerone.server.errors import CapacityError
                        try:
                            if wire_declined:
                                raise PrefixCapacity("wire canonical metadata is unfunded")
                            tokens, media = canonical_capture.encode(
                                self, prepared, visible_content, calls, out, reasoning=visible_reasoning, finish=finish)
                        except (PrefixCapacity, CapacityError) as refusal:
                            _retire_cache_refusal(refusal)
                            request.stats = {**(request.stats or {}), "cache_publication": {
                                "schema": "providerone.frontend-canonical-publication-v1",
                                "status": "metadata_unfunded", "complete": False}}
                        except TemplateError as refusal:
                            if (BaseException.__cause__.__get__(refusal) is not None
                                    or BaseException.__context__.__get__(refusal) is not None):
                                raise  # never hide a wrapped resource/native failure
                            try:
                                kind = error_name(refusal)
                                _retire_cache_refusal(refusal)
                                request.stats = {**(request.stats or {}), "cache_publication": {
                                    "schema": "providerone.frontend-canonical-publication-v1",
                                    "status": "canonical_template_refused", "error_type": kind, "complete": False}}
                            except BaseException as cleanup:
                                try:
                                    raise_failures(refusal, [cleanup])
                                except BaseException as transport:
                                    if transport is refusal:
                                        raise
                                    raise refusal from transport
                        else:
                            publication = self.engine.publish_canonical(
                                tokens, media, intent=publication_intent, cancelled=cancelled)
                            publication_intent = None
                            request.stats = {**(request.stats or {}), "cache_publication": publication}
                    elif publication_intent is not None:
                        request.stats = {**(request.stats or {}), "cache_publication": {
                            "schema": "providerone.frontend-canonical-publication-v1",
                            "status": "incomplete_tool_call", "complete": False}}

            finally:
                if publication_intent is not None or cache_frontend:
                    try:
                        release()
                    except BaseException as error:
                        cleanup_errors[2] = error
                else:
                    release()
            if cleanup_errors[2] is not None:
                raise cleanup_errors[2]
            if cache_frontend:
                request.stats = {**(request.stats or {}),
                    "frontend_settlement_s": max(0.0, time.perf_counter() - settlement_started),
                    "request_wall_s": max(0.0, time.perf_counter() - arrived)}
            stats = {"stats_version": STATS_VERSION, "request_id": request_id, **(request.stats or {}),
                     "token_sha": token_sha(out), **({"thinking_loop": loop_closed[0]} if loop_closed[0] else {})}
            warning = unanswered(finish, chat and thinking, content, calls,
                                 can_disable=self._fixed_thinking(tools) is not True)
            if warning:
                print(warning, flush=True)
            self._ended_thinking(request_id, body, prompt, out, finish, chat and thinking, content, calls, reasoning,
                                 raw_text, stopped["stop"], ends, stats)
            remember = getattr(self.template, "remember_reply", None)
            if chat and reasoning and remember is not None:
                remember(body.get("messages"), content, calls, reasoning, conversation=prepared.conversation)
            thought = (min(len(out), grammar_state[0].answer_offset)
                       if chat and thinking and grammar_state[0] is not None and grammar_state[0].answer_offset is not None
                       else 0 if gemma and grammar_state[0] is not None and not grammar_state[0].opened_thought
                       else reasoning_count(out, self.tok.token_to_id(markers[1]) if chat and thinking else None))
            print_done(request_id, len(prompt), (cached or [0])[0], thinking, out, finish, stats, request, thought)
            audit = getattr(self, "_reply_audit", None)
            if audit is not None and chat and getattr(self, "host_payload_pool", None) is None:
                uncalled = tools and not calls and strict is None and prepared.grammar is None
                audit.finished(Finished(
                    request_id, prompt if prepared.prompt_ids is None else prepared.prompt_ids, (cached or [0])[0], out,
                    body["messages"], tools, prepared.effort, answer_raw[0] if uncalled else None,
                    tuple(tool_spec_name(tool) for tool in tools) if uncalled else ()))
            if body.get("return_token_ids"):              # the reply's ids in the "providerone" block, for exactness checks
                stats = {**(stats or {}), "token_ids": [int(t) for t in out]}
            logprobs = (self._probability_decoder.format(probabilities.emitted(out), ends)
                        if probabilities is not None else None)
            return {"final": final, "calls": calls, "finish": finish, "content": content, "reasoning": reasoning,
                    "stop_sequence": matched_stop(raw_text, stops.strings),
                    **({"logprobs": logprobs} if logprobs is not None else {}),
                    "prompt_tokens": len(prompt), "completion_tokens": len(out), "cached_tokens": (cached or [0])[0],
                    "reasoning_tokens": thought,
                    "stats": stats, "calls_streamed": streamed,
                    **({"kv": kv} if (kv := self._kv_reading(len(prompt) + len(out))) is not None else {})}
        except BaseException as error:
            _media_primary = error
            capture = canonical_capture if canonical_capture is not None else getattr(prepared, "canonical", None)
            if not isinstance(error, (RequestError, RequestCancelled, GeneratorExit)):
                if capture is not None and isinstance(capture.credit, _CanonicalCredits) and not capture.credit.retained:
                    try:
                        capture.credit.fail(error)
                    except BaseException as notification:
                        cleanup_errors[4] = notification
                media_owner = getattr(getattr(prepared, "vision", None), "cache_metadata_owner", None)
                media_registration = getattr(getattr(prepared, "vision", None), "cache_metadata_registration", None)
                if media_owner is not None and media_registration is not None and not media_registration.failed:
                    try:
                        self.engine.cache_metadata_failed(error, media_owner)
                    except BaseException as notification:
                        cleanup_errors[5] = notification
            raise
        finally:
            # Rebound views and canonical native/Python IDs have no consumers
            # after synchronous publication/containment; drop before refund.
            tokens = media = capture = _canonical_projection = None
            if _media_primary is None or isinstance(_media_primary, (RequestError, RequestCancelled, GeneratorExit)):
                wire_calls = wire_text = None
            # Status slots and neutral transport are resolved before generation.
            # Both independent owners are retired even if one callback fails.
            if publication_intent is not None:
                try:
                    self.engine.cancel_cache_publication(publication_intent)
                except BaseException as error:
                    cleanup_errors[0] = error
            if (getattr(prepared, "_media_release", None) is not None
                    or getattr(getattr(prepared, "vision", None), "cache_metadata_owner", None) is not None
                    or getattr(getattr(prepared, "vision", None), "cache_metadata_registration", None) is not None):
                try:
                    prepared.release_media()
                except BaseException as error:
                    cleanup_errors[1] = error
            try:
                # Clear this operation's descriptor/projection before refund.
                credit = canonical_capture.credit if canonical_capture is not None else None
                if canonical_capture is not None:
                    canonical_capture.retire_data()
                canonical_capture = None
                if isinstance(credit, _CanonicalCredits):
                    credit.close()
                if prepared is not None:
                    prepared.retire_canonical_cache()
            except BaseException as error:
                cleanup_errors[3] = error
            # Failed registered owners declare CPU completion but keep credit
            # pinned until the cache's positive terminal retirement.
            cleanup_primary = _media_primary
            if cleanup_primary is None:
                for index in cleanup_order:
                    if cleanup_errors[index] is not None:
                        cleanup_primary = cleanup_errors[index]
                        break
            try:
                cleanup = [cleanup_errors[index] for index in cleanup_order if cleanup_errors[index] is not None]
            except BaseException as transport:
                if cleanup_primary is not None:
                    raise cleanup_primary from transport
                raise
            if cleanup:
                raise_failures(cleanup_primary, cleanup)

    def _ended_thinking(self, request_id: str, body: dict[str, Any], prompt: list[int], out: list[int], finish: str,
                        thinking: bool, content: str, calls: Any, reasoning: str, raw_text: str, stop_string: bool,
                        ends: tuple[int, ...], stats: dict[str, Any]) -> None:
        """A reply that ended at an end token inside its think block (no answer, no call): one warning line, and with
        PROVIDERONE_FAILURE_CAPTURE_DIR set the request, its token ids and stats captured (``failure_capture``). The
        reply is not changed."""

        end = out[-1] if out and out[-1] in ends and not stop_string else None
        if not thinking or end is None or finish != "stop":         # the common replies: nothing to look up
            return
        marker = self.thinking_markers[1]
        close = self.tok.token_to_id(marker)
        closed = close in out if close is not None else marker in raw_text
        if not ended_thinking(finish, thinking, content, calls, reasoning, True, closed):
            return
        text = self.tok.id_to_token(end)
        print(ended_thinking_note(request_id, len(prompt), len(out), end, text), flush=True)
        if failure_capture.directory() is None:                    # capture off: no record is built
            return
        failure_capture.capture("ended_in_think", request_id, body, {
            "finish": finish, "prompt_tokens": len(prompt), "end_token": {"id": int(end), "text": text},
            "token_ids": [int(t) for t in out], "stats": stats})

    def _turns(self) -> Turns:
        """The engine's turns (one request at a time, background ones last), made on first use."""

        with _MADE:
            return self.__dict__.setdefault("turns", Turns())

    def _think_budget(self, prepared: PreparedRequest, think_end: int | None) -> ThinkBudget | None:
        """Build the forced thought close (the budget's and the loop guard's), omitting trailing newlines under a
        grammar."""

        if think_end is None or (prepared.think_budget <= 0 and not prepared.thinking_loop_guard):
            return None
        close = [*self.tok.encode("\n", add_special_tokens=False).ids, think_end]
        if prepared.grammar is None:
            close += self.tok.encode("\n\n", add_special_tokens=False).ids
        loop = None
        if prepared.thinking_loop_guard:
            with _MADE:    # one newline table per App tokenizer, shared by its replies (thought_loop.NewlineTokens)
                newline = self.__dict__.get("_newline_tokens")
                if newline is None:
                    tok = self.tok
                    newline = self._newline_tokens = NewlineTokens(
                        lambda ids: tok.decode(ids, skip_special_tokens=True))
            loop = ThoughtLoop(newline.decode, newline)
        return ThinkBudget(prepared.think_budget, close, think_end, stop_ids=self.engine.eos,
                           decode=self.tok.decode, loop=loop)

    def _call_gate(self, prompt: list[int], tools: list[dict[str, Any]], *, thinking: bool = False) -> CallGate:
        """The gate a required tool call needs, from this template's call markup and the rendered prompt."""

        if not hasattr(self, "_form"):
            probe = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "tfprobe_fn", "arguments": {}}}]}]
            try:
                text = self.template.render(probe, tools=[{"type": "function", "function": {
                    "name": "tfprobe_fn", "parameters": {"type": "object", "properties": {}}}}],
                    enable_thinking=False)
            except Exception:  # noqa: BLE001 - a template that renders no calls: the opener alone
                text = ""
            openers = [o for o in ("<tool_call>", "<|tool_call>") if self.tok.token_to_id(o) is not None]
            self._form = call_format(text, "tfprobe_fn", openers) or ((openers[0], None, None) if openers else None)
        if self._form is None:
            raise RequestError('tool_choice "required" or a named function needs a chat template that marks tool calls '
                               '(<tool_call> or <|tool_call>), and this one does not: send "auto"')
        opener, lead, tail = self._form
        eos = set(self.engine.eos)

        def text(token: int) -> str:
            return self.tok.decode([token], skip_special_tokens=False)

        def blank(token: int) -> bool:
            return token not in eos and not text(token).strip()

        opens, closes = self.thinking_markers
        opening = self.tok.encode(opens, add_special_tokens=False).ids if opens else ()
        think = [opening[0] if opening else self.tok.token_to_id("<think>"), self.tok.token_to_id(closes)]
        think = [-1 if token is None else token for token in think]
        names = [tool_spec_name(t) for t in tools] if lead is not None else []
        return CallGate.after_prompt(prompt, self.tok.token_to_id(opener), blank, think_open=think[0],
                                     thinking=thinking, decode=self.tok.decode,
                                     think_end=think[1], text=text, lead=lead or "", names=names, tail=tail or "",
                                     encode=lambda t: list(self.tok.encode(t, add_special_tokens=False).ids))


# The ``providerone`` block's keys: 2 adds request_id, queue_s, prepare_s, ttft_s and decode_tps; 3 adds the TTFT
# decomposition (admit_s, fill_wait_s, prefill_wall_s, prefill_device_s, first_token_s, deliver_s), makes queue_s
# waiting alone (admission work is admit_s) and starts decode_s (so decode_tps) after the first token is taken.
STATS_VERSION = 3


def timings(stats: dict[str, Any], tokens: int, queued: float, prepare_s: float, arrived: float,
            first: float | None) -> dict[str, float]:
    """A reply's ``providerone`` timings past its engine's own: ``queue_s`` (waiting for a lane or the engine's turn,
    and for admission), ``prepare_s`` (arrival to a prepared prompt: template, tokens, images), ``ttft_s`` (arrival to
    the first generated token), ``deliver_s`` (the engine taking the first token to this thread handing it on: written
    to a stream, or kept for a whole reply) and ``decode_tps`` (tokens after the first over the engine's ``decode_s``,
    which starts once the first token is taken). A time the request did not have (no token, no decode time) is left
    out."""

    engine_queue = stats.get("queue_s")
    out = {"queue_s": round(queued + (engine_queue if isinstance(engine_queue, (int, float)) else 0.0), 4),
           "prepare_s": round(max(0.0, prepare_s), 4)}
    if first is not None:
        out["ttft_s"] = round(max(0.0, first - arrived), 4)
        taken = stats.get("_first_token_at")
        if isinstance(taken, float):
            out["deliver_s"] = round(max(0.0, first - taken), 4)
    decode = stats.get("decode_s")
    if isinstance(decode, (int, float)) and not isinstance(decode, bool) and decode > 0 and tokens > 1:
        out["decode_tps"] = round((tokens - 1) / decode, 2)
    return out


def print_done(request_id: str, prompt: int, cached: int, thinking: bool, out: list[int], finish: str,
               stats: dict[str, Any], request: Any, reasoning: int = 0) -> None:
    """Log the request: its ID, how many of its tokens were ``reasoning`` (a thinking reply's), the reply's ``decode_tps``
    (tokens after the first over the engine's decode time, which starts once the first token is taken; 0 without one), time
    to first token from arrival and that time's parts (``timings`` and the engine's: prepare, queue, admit, fill wait,
    prefill wall and GPU, first token, delivery; a part the engine does not report is left out)."""

    first, started = getattr(request, "first", None), getattr(request, "started", None)
    rate = stats.get("decode_tps") or 0.0
    parts = " ".join(f"{name}={stats[key]:.3f}s" for name, key in DONE_PARTS
                     if isinstance(stats.get(key), (int, float)))
    if isinstance(image := stats.get("image"), bool):      # what an admission walked (``streams.ADMISSION``)
        parts += f" image={image}"
        if (entries := stats.get("host_entries")) is not None:
            parts += f" host_entries={entries} host_scan={stats['host_scan_s']:.4f}s"
    draft_trace = ""
    if (admission := stats.get("dspark_admission")) is not None:
        eligibility = ",".join(admission) or "eligible"
        phase = "shadow" if stats.get("dspark_shadow") else "active"
        draft_trace = f" dspark_mode={phase} dspark_admission={eligibility}"
        if (fallback := stats.get("dspark_fallback")) is not None:
            draft_trace += f" dspark_fallback={fallback}"
    if isinstance(detail := stats.get("draft_detail"), dict):
        draft_trace += "".join(f" {name}={value}" for name, value in detail.items())
    print(f"[providerone] done {request_id} prompt={prompt} cached={cached} thinking={thinking} "
          f"tokens={len(out)}{f' reasoning={reasoning}' if thinking else ''} sha={token_sha(out)} finish={finish} tok/s={rate:.1f} "
          f"ttft={(first - started) if first is not None and started is not None else -1:.2f}s {parts} "
          f"prefill={stats.get('prefill_s', -1):.2f}s "
          f"rounds={stats.get('rounds', 0)} accepted={stats.get('accepted', 0)}/{stats.get('drafted', 0)}{draft_trace}",
          flush=True)


# The done line's TTFT parts: (its name there, the stats key).
DONE_PARTS = (("prepare", "prepare_s"), ("queue", "queue_s"), ("admit", "admit_s"), ("fill_wait", "fill_wait_s"),
              ("prefill_wall", "prefill_wall_s"), ("prefill_gpu", "prefill_device_s"),
              ("first_token", "first_token_s"), ("deliver", "deliver_s"))


from providerone.cuda.http import Server, make_handler, serve  # noqa: F401  (the HTTP side)
