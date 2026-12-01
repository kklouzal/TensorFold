"""Private fixed-history scoring through the native PP2 dispatch and FIFO worker."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from struct import Struct
from threading import current_thread, local
from types import SimpleNamespace


TOKENS_SHA256 = "e1a6e26654da494e6f2e56db0d0904fd41e1c3e6222887b640c9228bb1cb3605"
PHASE_COUNTS = (4522, 2645)
DOCUMENT_COUNT = 16
SHORT64_TOKENS_SHA256 = "8fc6b30ae2927755e3c7472b1c8cad5c83c1a050398410fe2bd14576935ff290"
VOCABULARY = 129_280
TOP = 20
MAX_REPLY = 512
MAX_DOCUMENT = 688
LONG_PROMPT = 8192
LONG_DOCUMENTS = 128
LONG_FILE_LIMIT = 8 * 1024 * 1024
HEAD_DIGEST_ROWS = 64
MAX_LANES = 32
_SEAL_PREFIX = b"\x00PP2FIFO-TEACHER\x01"
_SELECTOR_PARITY_SEAL = b"\x00DUAL-SELECTOR\x01"
_HEAD_WITNESS_SEAL = b"\x00PP2-8K-HEAD-WITNESS\x01"
_COUNT = Struct("<H")
_ROW = Struct("<HIIQIQI")
_FP32 = Struct("<f")


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    kind: str
    prompt: tuple[int, ...]
    continuation: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CorpusSpec:
    tokens_sha256: str
    file_limit: int
    document_count: int
    phase_counts: tuple[int, int]
    minimum_reply: int
    exact_prompt_tokens: int | None = None
    tokenizer_sha256: str | None = None
    tokenizer_config_sha256: str | None = None
    template_sha256: str | None = None
    tokenizers: str | None = None

    @property
    def frame_limit(self):
        # Each document contributes one terminal-prefill frame. Each later
        # frame contains at least one of the remaining scored decode rows.
        return self.document_count + self.phase_counts[1]


def corpus_spec(short64=False):
    if type(short64) is not bool:
        raise ValueError("PP2 FIFO teacher corpus selection must be boolean")
    if short64:
        return CorpusSpec(SHORT64_TOKENS_SHA256, 159336, 64, (9984, 22764), 2)
    return CorpusSpec(TOKENS_SHA256, 65536, DOCUMENT_COUNT, PHASE_COUNTS, 1)


def teacher_seed(document_id):
    return int.from_bytes(sha256(document_id.encode()).digest()[:8], "little")


def _frozen_corpus(path, file_limit, tokens_sha256):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > file_limit:
        raise ValueError("PP2 FIFO teacher needs the bounded frozen DS41 token file")
    with path.open("rb") as stream:
        data = stream.read(file_limit + 1)
    if len(data) > file_limit or sha256(data).hexdigest() != tokens_sha256:
        raise ValueError("PP2 FIFO teacher uses the exact official DS41 tokens")
    raw = json.loads(data)
    if (raw.get("schema"), raw.get("version")) != ("tensorfold.quality-corpus-tokens", 1):
        raise ValueError("unexpected DS41 corpus token schema")
    return raw


def _documents(raw):
    return tuple(Document(doc["id"], doc["kind"], tuple(doc["prompt"]), tuple(doc["continuation"]))
                 for doc in raw["documents"])


def frozen_documents(path, *, short64=False):
    spec = corpus_spec(short64)
    documents = _documents(_frozen_corpus(path, spec.file_limit, spec.tokens_sha256))
    _check_documents(documents, spec)
    return documents


def frozen_8k_documents(path, tokens_sha256):
    """Read the separately sealed exact-8K corpus without changing either short corpus."""
    if not re.fullmatch("[0-9a-f]{64}", tokens_sha256):
        raise ValueError("PP2 FIFO exact-8K needs the sealed token fixture SHA-256")
    raw = _frozen_corpus(path, LONG_FILE_LIMIT, tokens_sha256)
    provenance = raw["provenance"]
    model_digests = tuple(raw[key] for key in ("tokenizer_sha256", "tokenizer_config_sha256", "template_sha256"))
    tokenizers = provenance["native_tokenizers"]
    counts = provenance["phase_rows"]
    if (provenance["selection"] != "exact8k-long-s1"
            or any(type(value) is not str or not re.fullmatch("[0-9a-f]{64}", value) for value in model_digests)
            or type(tokenizers) is not str or not tokenizers
            or not 2 <= len(raw["documents"]) <= LONG_DOCUMENTS
            or any(type(counts[phase]) is not int for phase in ("prefill", "decode"))):
        raise ValueError("PP2 FIFO exact-8K fixture has an unsupported producer or corpus extent")
    documents = _documents(raw)
    spec = CorpusSpec(tokens_sha256, LONG_FILE_LIMIT, len(documents), (counts["prefill"], counts["decode"]),
                      2, LONG_PROMPT, *model_digests, tokenizers)
    _check_documents(documents, spec)
    return spec, documents


def _check_documents(documents, spec):
    def valid_prompt(doc):
        if spec.exact_prompt_tokens is None:
            return 2 <= len(doc.prompt) and len(doc.prompt) + len(doc.continuation) <= MAX_DOCUMENT
        return len(doc.prompt) == spec.exact_prompt_tokens

    if (type(documents) is not tuple or len(documents) != spec.document_count
            or any(type(doc) is not Document or type(doc.id) is not str or not doc.id
                   or type(doc.kind) is not str or not doc.kind for doc in documents)
            or len({doc.id for doc in documents}) != spec.document_count
            or len({doc.prompt for doc in documents}) != spec.document_count
            or (sum(len(doc.prompt) for doc in documents),
                sum(len(doc.continuation) - 1 for doc in documents)) != spec.phase_counts
            or any(not valid_prompt(doc) or not spec.minimum_reply <= len(doc.continuation) <= MAX_REPLY
                   or any(type(token) is not int or not 0 <= token < VOCABULARY
                          for token in (*doc.prompt, *doc.continuation)) for doc in documents)):
        raise ValueError("PP2 FIFO teacher requires the full exact corpus with distinct prompts")


@dataclass(frozen=True, slots=True)
class _Forced:
    index: int
    document: int
    slot: int
    generation: int
    source: int
    position: int
    token: int
    seed: int | None

    def packed(self):
        return _ROW.pack(self.index, self.document, self.slot, self.generation,
                         self.source, self.position, self.token)


@dataclass(slots=True)
class _Frame:
    sequence: int
    command_sha256: str
    forced: tuple[_Forced, ...]
    prompt: Document | None
    seal: bytes
    width: int
    rows: int
    stamp: bytes | None = None
    prompt_scores: list = field(default_factory=list)
    scores: list = field(default_factory=list)
    forced_feedback: list = field(default_factory=list)


@contextmanager
def _replace(owner, name, replacement):
    attributes = vars(owner)
    missing = object()
    old = attributes.get(name, missing)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if old is missing:
            delattr(owner, name)
        else:
            setattr(owner, name, old)


def _unfiltered(policy):
    return (policy is not None and policy.temperature == 1.0 and policy.top_p == 1.0
            and policy.top_k == 0 and policy.min_p == 0.0)


def _token_score(position, token, logprob, top_ids, top, origin=None):
    if (not isfinite(logprob) or logprob > 0 or len(top_ids) != TOP or len(top) != TOP or len(set(top_ids)) != TOP
            or any(type(value) is not int or not 0 <= value < VOCABULARY for value in top_ids)
            or any(not isfinite(value) or value > 0 for value in top)):
        raise ValueError("PP2 FIFO teacher received an invalid normalized FP32 score")
    return {"position": position, "id": token, "logprob": logprob,
            "top": [list(item) for item in zip(top_ids, top, strict=True)],
            **({"origin": origin} if origin is not None else {})}


class FifoTeacher:
    """Attach one private witness per rank around its existing dispatch lifecycle.

    An initial exact frozen prompt owns its slot generation. Submit those
    prompts with the exact frozen reply count and stop_eos=False through the
    original scheduler. Other prompts use unmodified decode. Read receipt()
    only once the handlers, scheduler, and native ranks have drained.

    Selector parity is a sampled all-gather diagnostic. It runs both selectors
    on one host copy of the forced rows after the normal chooser has returned.
    """

    def __init__(self, dispatch, documents, *, mode, selector_parity=False, short64=False, exact_8k=None,
                 head_witness=None):
        self.corpus = corpus_spec(short64) if exact_8k is None else exact_8k
        if exact_8k is not None and (short64 or selector_parity or exact_8k.exact_prompt_tokens != LONG_PROMPT):
            raise ValueError("PP2 FIFO exact-8K requires a separate ordinary teacher corpus")
        _check_documents(documents, self.corpus)
        if head_witness is not None and (head_witness not in ("reference", "candidate") or exact_8k is None
                                         or mode != "greedy" or len(documents) != 2
                                         or {doc.kind for doc in documents} != {"code", "prose"}):
            raise ValueError("PP2 FIFO head witness requires two exact-8K greedy documents, one per kind")
        self.head_witness = head_witness
        self._head_rows = []
        self._seal_prefix = _SEAL_PREFIX + bytes.fromhex(self.corpus.tokens_sha256)
        self._frame_limit = self.corpus.frame_limit
        # The public capacity property belongs to rank zero. Followers own
        # the same validated physical limits through dispatch construction.
        if (mode not in ("greedy", "sampled") or dispatch._vocabulary != VOCABULARY
                or not 1 <= dispatch._slot_count <= MAX_LANES
                or dispatch._max_tokens < max(len(doc.prompt) for doc in documents)):
            raise ValueError("PP2 FIFO teacher requires a real D0 mode and a one-chunk frozen prompt")
        if type(selector_parity) is not bool:
            raise ValueError("PP2 FIFO teacher selector parity flag must be boolean")
        if short64 or exact_8k is not None:
            decode = dispatch._decode
            if ((short64 and mode != "sampled") or selector_parity or decode._leader_only_sampling
                    or not decode._ordered_unfiltered_sampling or decode._unsorted_unfiltered_sampling):
                raise ValueError("PP2 FIFO credit teacher requires ordered all-gather without selector parity")
        if selector_parity:
            decode = dispatch._decode
            if (mode != "sampled" or decode._leader_only_sampling
                    or decode._ordered_unfiltered_sampling == decode._unsorted_unfiltered_sampling):
                raise ValueError("PP2 FIFO teacher selector parity requires one sampled unfiltered all-gather route")
        self.dispatch, self.documents, self.mode = dispatch, documents, mode
        self.selector_parity = selector_parity
        self._parity_thread = None
        self._parity_ids = None
        self._prompts = {doc.prompt: index for index, doc in enumerate(documents)}
        self._scoped = local()
        self._handles = {}
        self._started = set()
        self._frames = []
        self._installed = False
        self._used = False
        self._retained_hooks = None

    def _teacher_frame(self, wire, inputs, prepared):
        _, rows, ends, tokens = prepared
        forced = []
        prompt = None
        for index, (entry, end) in enumerate(zip(inputs, ends, strict=True)):
            handle = entry.handle
            live = self.dispatch._live[handle]
            doc_index = self._handles.get(handle)
            if doc_index is None and live.cursor == 0 and not live.prefill_done:
                doc_index = self._prompts.get(entry.ids)
                if doc_index is not None:
                    if doc_index in self._started:
                        raise ValueError("PP2 FIFO teacher received the same frozen document twice")
                    self._started.add(doc_index)
                    self._handles[handle] = doc_index
            if doc_index is None:
                continue
            doc = self.documents[doc_index]
            offset = end - len(doc.prompt)
            if (live.capacity != len(doc.prompt) + len(doc.continuation) or len(rows) != len(inputs)
                    or not 0 <= offset < len(doc.continuation)):
                raise ValueError("PP2 FIFO teacher lost its frozen request grant or output frontier")
            row = rows[index]
            if row.position != end or row.source != sum(len(item.ids) for item in inputs[:index + 1]) - 1:
                raise ValueError("PP2 FIFO teacher row does not name the voted input row and next-token position")
            if live.prefill_done:
                if offset < 1 or entry.ids != (doc.continuation[offset - 1],):
                    raise ValueError("PP2 FIFO teacher continuation differs from the previously forced token")
            elif (offset != 0 or live.cursor != 0 or entry.ids != doc.prompt or tokens != len(doc.prompt)
                  or len(inputs) != 1):
                raise ValueError("PP2 FIFO teacher prompt must be the exact complete, single-lane chunk")
            else:
                prompt = doc
            policy = row.sampling
            if self.mode == "greedy" and policy is not None:
                raise ValueError("PP2 FIFO teacher expected the ordinary greedy selector")
            if self.mode == "sampled" and (not _unfiltered(policy) or policy.seed != teacher_seed(doc.id)):
                raise ValueError("PP2 FIFO teacher expected the frozen seed and unfiltered sampled policy")
            forced.append(_Forced(index, doc_index, handle.slot, handle.generation, row.source, end,
                                  doc.continuation[offset], policy.seed if policy is not None else None))
        if not forced:
            return None
        if self.mode == "sampled" and any(row.sampling is not None and row.sampling.temperature > 0
                                          and not _unfiltered(row.sampling) for row in rows):
            raise ValueError("PP2 FIFO teacher sampled load would silently switch the native selector")
        seal = (self._seal_prefix + self.mode.encode("ascii") + _COUNT.pack(len(forced))
                + b"".join(row.packed() for row in forced))
        if self.selector_parity:
            seal += _SELECTOR_PARITY_SEAL
        if self.head_witness is not None:
            # The reference and candidate enter different stage collectives.
            # Vote on the arm before any rank starts its projection callback.
            seal += _HEAD_WITNESS_SEAL + self.head_witness.encode("ascii")
        return _Frame(self.dispatch._step_sequence, sha256(wire).hexdigest(), tuple(forced), prompt, seal,
                      len(inputs), tokens)

    def _end(self, original, state, logits_rows):
        frame = getattr(self._scoped, "frame", None)
        if frame is None or frame.prompt is None:
            return original(state, logits_rows)
        exact_8k = self.corpus.exact_prompt_tokens is not None
        if not exact_8k:
            terminal = original(state, logits_rows)

        import torch
        from tensorfold.families.deepseek_v4.cuda.engine import DS41Engine

        target = self.dispatch._target
        count = len(frame.prompt.prompt)
        if logits_rows is None or logits_rows.shape != (1,) or int(logits_rows[0]) != count - 1:
            raise ValueError("PP2 FIFO teacher would change the ordinary prompt-end score row")
        if target.w.rank != target.c.world.rank:
            raise ValueError("PP2 FIFO teacher needs the original stage-local vocabulary rank order")
        # Keep the full prompt projection and the separate M1 serving head.
        if self.head_witness is not None:
            terminal, scores = self._witness_prompt_heads(torch, original, target, state, logits_rows, frame)
        elif exact_8k:
            terminal, scores = self._long_prompt_heads(original, target, state, logits_rows, count)
        else:
            scores = original(state, torch.arange(count, device=target.device))
        if (scores.dtype != torch.float32 or scores.shape != (count, VOCABULARY // target.c.size)
                or scores.device != target.device):
            raise ValueError("PP2 FIFO teacher requires stage-owned prompt FP32 vocabulary shards")
        peer = SimpleNamespace(rank=target.w.rank, world=target.c.size, comm=target.c.world)
        targets = (*frame.prompt.prompt[1:], frame.prompt.continuation[0])
        values, top, ids = DS41Engine._score_rows(peer, scores, targets)
        if target.c.world.rank == 0:
            frame.prompt_scores = [_token_score(pos, token, value, row_ids, row_top)
                                   for pos, (token, value, row_ids, row_top) in enumerate(
                                       zip(targets, values, ids, top, strict=True), start=1)][:-1]
        return terminal

    @staticmethod
    def _prompt_shard(target, state, count):
        shard = state["shard"]
        if (state["next"] != target.units or shard is None or shard.tokens != count
                or shard.world != target.c.size or shard.rows != shard.size
                or shard.size * shard.world != count or shard.first != target.w.rank * shard.size):
            raise ValueError("PP2 FIFO exact-8K requires complete unpadded output-stage shards")
        return shard

    @classmethod
    def _long_prompt_heads(cls, original, target, state, logits_rows, count):
        # All four output-stage ranks reuse the same exact row order for the
        # serving M1 head and the auxiliary full-prompt head.
        shard = cls._prompt_shard(target, state, count)
        result = target.c.gather_rows(state["result"], shard)
        if result.shape != (count, target.g.hidden) or not result.is_contiguous():
            raise ValueError("PP2 FIFO exact-8K needs contiguous rank-ordered prompt head rows")
        terminal = original({"next": state["next"], "result": result, "shard": None}, logits_rows)
        return terminal, target._linear(result, target.w.head).float()

    @staticmethod
    def _head_digest(torch, tensor, shape, dtype, device):
        if (tensor.shape != shape or tensor.dtype != dtype or tensor.device != device
                or not tensor.is_contiguous()):
            raise ValueError("PP2 FIFO head witness requires the complete native contiguous matrix")
        digest = sha256()
        for start in range(0, shape[0], HEAD_DIGEST_ROWS):
            # This blocking CPU copy preserves all payload bits and bounds
            # staging without keeping a second full vocabulary tensor.
            chunk = tensor[start:start + HEAD_DIGEST_ROWS].view(torch.uint8).cpu()
            digest.update(memoryview(chunk.numpy()).cast("B"))
        return digest.hexdigest()

    def _witness_prompt_heads(self, torch, original, target, state, logits_rows, frame):
        if len(self._head_rows) >= len(self.documents):
            raise RuntimeError("PP2 FIFO head witness exceeded its two-document bound")
        count = len(frame.prompt.prompt)
        shard = self._prompt_shard(target, state, count)
        digest_input = self._head_digest(torch, state["result"], (shard.rows, target.g.hidden),
                                         torch.float16, target.device)
        if self.head_witness == "reference":
            terminal = original(state, logits_rows)
            scores = original(state, torch.arange(count, device=target.device))
        else:
            terminal, scores = self._long_prompt_heads(original, target, state, logits_rows, count)
        width = VOCABULARY // target.c.size
        self._head_rows.append({
            "document": frame.prompt.id,
            "sequence": frame.sequence,
            "shard": [shard.first, shard.rows, shard.world, target.g.hidden],
            "hidden_fp16_sha256": digest_input,
            "terminal_fp32_sha256": self._head_digest(torch, terminal, (1, width), torch.float32, target.device),
            "prefill_fp32_sha256": self._head_digest(torch, scores, (count, width), torch.float32, target.device),
        })
        return terminal, scores

    def _same_gather(self, decode_module, full, rows, indices, selected):
        if self.dispatch._world.rank != 4:
            raise RuntimeError("PP2 FIFO teacher selector parity belongs to global rank four")
        thread = current_thread()
        if self._parity_thread is None:
            self._parity_ids = decode_module._bound_unsorted_ids()
            self._parity_thread = thread
        elif self._parity_thread is not thread:
            raise RuntimeError("PP2 FIFO teacher selector parity moved off the bound chooser thread")

        host = full.detach().cpu()
        if not host.is_contiguous():
            raise ValueError("PP2 FIFO teacher selector parity needs one contiguous FP32 host copy")
        host_rows = host.numpy()
        keys = tuple(rows[index] for index in indices)
        ordered = decode_module._ordered_unfiltered_rows(host, keys)
        sort_free = decode_module._unsorted_unfiltered_rows(host, keys, self._parity_ids)
        use_sort_free = self.dispatch._decode._unsorted_unfiltered_sampling
        result = []
        for index, raw, order_choice, sort_free_choice in zip(indices, host_rows, ordered, sort_free, strict=True):
            choices = []
            for choice in (order_choice, sort_free_choice):
                if (not 0 <= choice.token < VOCABULARY or not isfinite(choice.score)
                        or _FP32.pack(choice.score) != _FP32.pack(float(raw[choice.token]))):
                    raise RuntimeError("PP2 FIFO teacher selector parity lost the shared raw FP32 logit")
                choices.append({"token": choice.token, "raw_fp32": _FP32.pack(choice.score).hex()})
            order_record, sort_free_record = choices
            primary = sort_free_record if use_sort_free else order_record
            proposal = selected[index]
            if (primary["token"], primary["raw_fp32"]) != (proposal.token, _FP32.pack(proposal.score).hex()):
                raise RuntimeError("PP2 FIFO teacher could not replay the actual primary selector on the shared row")
            result.append({"shared_logits_sha256": sha256(memoryview(raw)).hexdigest(),
                           "ordered": order_record, "sort_free": sort_free_record,
                           "primary_replay_exact": True, "exact": order_record == sort_free_record})
        return result

    def _choose(self, original, decode_module, local_scores, rows, group, *args, **kwargs):
        selected = original(local_scores, rows, group, *args, **kwargs)
        frame = getattr(self._scoped, "frame", None)
        if frame is None:
            return selected

        import torch

        # The real selector above consumed the original local rows and mode.
        # The extra collective covers forced rows only, in agreed row order.
        indices = [row.index for row in frame.forced]
        full = group.gather(local_scores[indices])
        if full.dtype != torch.float32 or full.shape != (len(indices), VOCABULARY):
            raise ValueError("PP2 FIFO teacher normalization requires the full ordered vocabulary")
        if group.world.rank != 0:
            return selected
        parity = self._same_gather(decode_module, full, rows, indices, selected) if self.selector_parity else None
        choices = list(selected)
        for index, (logits, row) in enumerate(zip(full, frame.forced, strict=True)):
            proposal = choices[row.index]
            raw = float(logits[row.token])
            if (_FP32.pack(proposal.score) != _FP32.pack(float(logits[proposal.token]))
                    or not isfinite(raw)):
                raise ValueError("PP2 FIFO teacher scoring and selector refer to different FP32 rows")
            normalized = torch.log_softmax(logits, -1)
            top, ids = torch.topk(normalized, TOP)
            score = _token_score(row.position, row.token, float(normalized[row.token]), ids.tolist(), top.tolist(),
                                 "prompt-end" if frame.prompt is not None else [0, 1])
            frame.scores.append({"row_index": row.index, "selector_token": proposal.token,
                                 "selector_raw_fp32": _FP32.pack(proposal.score).hex(),
                                 "forced_raw_fp32": _FP32.pack(raw).hex(), "score": score,
                                 **({"selector_parity": parity[index]} if parity is not None else {})})
            # _CHOICE is a token with a RAW FP32 logit. Do not put logprob in that wire field.
            choices[row.index] = decode_module.DecodeChoice(row.token, raw)
        return tuple(choices)

    def _record(self, frame):
        if frame.stamp is None:
            raise RuntimeError("PP2 FIFO teacher frame did not complete its native transport")
        if len(self._frames) >= self._frame_limit:
            raise RuntimeError("PP2 FIFO teacher exceeded its sealed corpus frame budget")
        rank = self.dispatch._world.rank
        row = {"step_sequence": frame.sequence, "command_sha256": frame.command_sha256,
               "frame_sha256": frame.stamp.hex(), "width": frame.width, "input_rows": frame.rows,
               "forced": [{"index": item.index, "doc": self.documents[item.document].id,
                           "slot": item.slot, "generation": item.generation, "source": item.source,
                           "position": item.position, "id": item.token, "seed": item.seed} for item in frame.forced]}
        if rank == 0:
            row["feedback"] = frame.forced_feedback
            self._scoped.pending = row
        else:
            if rank == 4:
                row.update(prompt_scores=frame.prompt_scores, scores=frame.scores)
            self._frames.append(row)

    @contextmanager
    def install(self, *, safe_to_restore=None):
        """On failure, keep the hooks owned until a live scheduler can no longer use them."""
        from tensorfold.families.deepseek_v4.cuda import pipeline_decode as decode_module

        if self._used or getattr(decode_module._choose, "_fifo_teacher", False):
            raise RuntimeError("PP2 FIFO teacher needs exclusive, single-use rank ownership")
        self._used = True
        dispatch = self.dispatch
        target, transport = dispatch._target, dispatch._decode
        forward, execute, complete, exchange = dispatch._forward, transport.execute, transport._complete, dispatch._exchange
        choose, end = decode_module._choose, target.end

        def forward_hook(wire, inputs, prepared):
            frame = self._teacher_frame(wire, inputs, prepared)
            if frame is None:
                return forward(wire, inputs, prepared)
            if getattr(self._scoped, "frame", None) is not None:
                raise RuntimeError("PP2 FIFO teacher frame cannot be nested")
            self._scoped.frame = frame
            try:
                result = forward(wire, inputs, prepared)
                if dispatch._world.rank == 0 and any(dispatch._live[inputs[row.index].handle].owed != row.token
                                                     for row in frame.forced):
                    raise RuntimeError("PP2 FIFO teacher forced feedback did not become the normal owed token")
                self._record(frame)
                return result
            finally:
                del self._scoped.frame

        def execute_hook(sequence, tokens, logical_frame, rows, compute, *, observe=None):
            frame = getattr(self._scoped, "frame", None)
            if frame is not None:
                if ((sequence, tokens, len(rows)) != (frame.sequence, frame.rows, frame.width)
                        or sha256(logical_frame).hexdigest() != frame.command_sha256):
                    raise ValueError("PP2 FIFO teacher seal belongs to another dispatch command")
                logical_frame += frame.seal
                agreement = decode_module._agree_frame(logical_frame, rows, tokens, VOCABULARY)
                frame.stamp = sha256(agreement + transport._sampling_wire).digest()
            return execute(sequence, tokens, logical_frame, rows, compute, observe=observe)

        def complete_hook(sequence, stamp, count, result):
            frame = getattr(self._scoped, "frame", None)
            if frame is not None and (sequence, stamp, count) != (frame.sequence, frame.stamp, frame.width):
                raise ValueError("PP2 FIFO teacher feedback lacks its exact voted frame")
            committed = complete(sequence, stamp, count, result)
            if frame is not None and dispatch._world.rank == 0:
                for row in frame.forced:
                    item = committed[row.index]
                    if item.token != row.token:
                        raise RuntimeError("PP2 FIFO teacher rank-zero feedback differs from its exact forced IDs")
                    frame.forced_feedback.append({"index": row.index, "id": item.token,
                                                  "raw_fp32": _FP32.pack(item.score).hex()})
            return committed

        def exchange_hook(opcode, payload, apply):
            try:
                result = exchange(opcode, payload, apply)
                pending = getattr(self._scoped, "pending", None)
                if pending is not None:
                    pending["command_acknowledged"] = True
                    self._frames.append(pending)
                return result
            finally:
                self._scoped.pending = None

        def choose_hook(*args, **kwargs):
            return self._choose(choose, decode_module, *args, **kwargs)

        choose_hook._fifo_teacher = True
        with ExitStack() as hooks:
            for owner, name, hook in ((dispatch, "_forward", forward_hook), (transport, "execute", execute_hook),
                                      (transport, "_complete", complete_hook), (dispatch, "_exchange", exchange_hook),
                                      (decode_module, "_choose", choose_hook),
                                      (target, "end", lambda *args, **kwargs: self._end(end, *args, **kwargs))):
                hooks.enter_context(_replace(owner, name, hook))
            self._installed = True
            restore = True
            try:
                yield self
            except BaseException as primary:
                if safe_to_restore is not None:
                    try:
                        restore = safe_to_restore() is True
                    except BaseException as cleanup:
                        restore = False
                        raise BaseExceptionGroup("PP2 FIFO teacher could not prove hook retirement",
                                                 [primary, cleanup]) from None
                raise
            finally:
                if restore:
                    self._installed = False
                else:
                    # Generator-backed hook contexts restore attributes even
                    # on collection. Keep them alive until process containment.
                    self._retained_hooks = hooks.pop_all()

    def receipt(self):
        if self._installed or not self._used or not self.dispatch._stopped or self.dispatch._live:
            raise RuntimeError("PP2 FIFO teacher receipts require the drained native dispatcher")
        decode = self.dispatch._decode
        return {"schema": 1, "rank": self.dispatch._world.rank, "mode": self.mode,
                **({"selector_parity": True} if self.selector_parity else {}),
                **({"head_witness": {"arm": self.head_witness, "prompts": self._head_rows.copy()}}
                   if self.head_witness is not None else {}),
                "tokens_sha256": self.corpus.tokens_sha256, "phase_counts": list(self.corpus.phase_counts),
                "selector": {"leader_only": decode._leader_only_sampling,
                             "ordered_unfiltered": decode._ordered_unfiltered_sampling,
                             "unsorted_unfiltered": decode._unsorted_unfiltered_sampling},
                "documents": [self.documents[index].id for index in sorted(self._started)],
                "frames": self._frames.copy()}
