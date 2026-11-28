"""Two-rank decode matches serial bits through fixed-order fp32 rank sums and rank-zero broadcasts of proposals and accepted paths."""

from __future__ import annotations

import struct
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.distributed as dist

from tensorfold.cuda.sampling import (
    ShardSampler,
    _stacked,
    dist_gather,
    sample_rows,
    sample_shards,
    valid_scores,
    validate_policy,
    validate_rows,
)
from tensorfold.engine.exact_sampling import MARGIN, Sampling, choose_rows

from .decode import CopyIndex, DecodeResult, clone_state
from .forward import State, _paths, commit, tree_forward
from .weights import Weights

_FIRST = 256        # ints in a share's first broadcast: the length, then up to 255 values


def _share(values: Sequence[int] | None, rank: int, device: torch.device) -> list[int]:
    """Broadcast an int list from rank zero, with an empty list signaling stop and lists over 255 values using a second broadcast."""

    head = torch.zeros((_FIRST,), dtype=torch.int32, device=device)
    if rank == 0:
        first = list(values[:_FIRST - 1])
        head[:1 + len(first)] = torch.tensor([len(values)] + first, dtype=torch.int32)
    dist.broadcast(head, 0)
    got = head.tolist()
    n = got[0]
    if n == 0:
        return []
    if n <= _FIRST - 1:
        return list(values) if rank == 0 else got[1:1 + n]
    rest = (torch.tensor(list(values[_FIRST - 1:]), dtype=torch.int32, device=device) if rank == 0
            else torch.empty((n - (_FIRST - 1),), dtype=torch.int32, device=device))
    dist.broadcast(rest, 0)
    return list(values) if rank == 0 else got[1:] + rest.tolist()


def _words(value: int) -> list[int]:
    return [(value >> (16 * i)) & 0xFFFF for i in range(4)]


def _value(words: Sequence[int]) -> int:
    return sum(int(w) << (16 * i) for i, w in enumerate(words))


SAMPLING_WORDS = 18          # pack_sampling's length: a header's fields after it start this far on


def pack_sampling(sampling: Sampling | None) -> list[int]:
    """18 ints for a share: the seed and the float settings cross as their exact bits (16-bit words)."""

    if sampling is None:
        return [0] * SAMPLING_WORDS
    bits = [struct.unpack("<Q", struct.pack("<d", float(x)))[0]
            for x in (sampling.temperature, sampling.top_p, sampling.min_p)]
    return [1, int(sampling.top_k), *_words(int(sampling.seed)), *(w for b in bits for w in _words(b))]


def unpack_sampling(words: Sequence[int]) -> Sampling | None:
    if not words[0]:
        return None
    temperature, top_p, min_p = (struct.unpack("<d", struct.pack("<Q", _value(words[i:i + 4])))[0]
                                 for i in (6, 10, 14))
    return Sampling(_value(words[2:6]), temperature, int(words[1]), top_p, min_p)


def split_candidates(logits: torch.Tensor, sampling: Sampling | None, offset: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Standalone exact candidate extraction; distributed decode uses the shared bounded repair protocol.

    The input score domain is validated by the operation owning these logits.
    Stable column order resolves every tied boundary, including a tie wider
    than the readback margin. This helper is also an independent test oracle.
    """

    scores = logits.float()
    if sampling is None or sampling.temperature <= 0:
        values, ids = scores.max(dim=-1)
        return values[:, None].contiguous(), (ids + offset)[:, None].contiguous()
    count = min(logits.shape[1], int(sampling.top_k) + MARGIN) if sampling.top_k else logits.shape[1]
    ids = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :count]
    return scores.gather(1, ids).contiguous(), (ids + offset).contiguous()


def choose_merged(values, ids, positions: Sequence[int], sampling: Sampling | None) -> list[int]:
    """Choose from a complete exact candidate union, with greedy ties resolved by global ID."""

    validate_policy(positions, sampling)
    if values.shape != ids.shape or len(positions) != values.shape[0]:
        raise ValueError("one global-ID candidate table and position per row required")
    valid_scores(values)
    if sampling is None or sampling.temperature <= 0:
        order = np.lexsort((ids, -values), axis=-1)
        return [int(ids[row, order[row, 0]]) for row in range(ids.shape[0])]
    return choose_rows(values, ids, np.asarray(positions, dtype=np.uint64), sampling)


def split_sampling_plan(width: int, device: torch.device, rank: int) -> ShardSampler:
    """Create the two-rank vocabulary owner outside token work; global columns follow prefix shard widths."""

    if rank not in (0, 1) or dist.get_world_size() != 2:
        raise ValueError("Qwen27 split sampling requires its declared two-rank process group")
    widths = _stacked(dist_gather, torch.tensor([width], dtype=torch.int64, device=device)).cpu().numpy()[:, 0]
    offset = sum(int(part) for part in widths[:rank])
    return ShardSampler(width, device, gather=dist_gather, world=2, offset=offset,
                        native_greedy=False, identity=dist.group.WORLD)


def _sample_split(logits: torch.Tensor, positions: Sequence[int], sampling: Sampling | None,
                  rank: int, *, plan: ShardSampler | None = None) -> list[int] | None:
    """Both ranks finish exact source sampling; rank zero returns tokens and rank one returns None."""

    if plan is None:
        validate_rows(logits, positions, sampling)
        plan = split_sampling_plan(logits.shape[1], logits.device, rank)
    plan.check(logits, identity=dist.group.WORLD)
    tokens = sample_shards(logits, positions, sampling, plan=plan)
    return tokens if rank == 0 else None


def _tokens(ids: Sequence[int], device: torch.device) -> torch.Tensor:
    return torch.tensor(list(ids), dtype=torch.int32, device=device)


def first_token(w: Weights, normed: torch.Tensor, n: int, sampling: Sampling | None, rank: int = 0,
                world: int = 1, constraint=None, *, plan: ShardSampler | None = None, history=None) -> int:
    """The token after an ``n``-token prompt from its last row's normed state; two ranks share rank 0's draw.

    ``history`` (tensorfold.engine.penalties.History; one GPU only) penalizes the scores and records the token."""

    from .forward import _mm

    if world == 1:
        logits = _mm(normed, w.head)
        if constraint is not None:              # a reply's grammar (tensorfold.engine.grammar): masked, then followed
            constraint.mask(logits)
        if history is not None:
            logits = history.apply(logits)
        first = sample_rows(logits, [n], sampling)[0]
        if constraint is not None:
            constraint.advance([first])
        if history is not None:
            history.extend([first])
        return first
    if history is not None:
        raise ValueError("penalties require one GPU")
    split = 2 * w.head.n == w.config.vocab          # split_weights(..., split_head=True)
    last = _mm(normed, w.head) if split or rank == 0 else None
    if constraint is not None and last is not None:  # each rank masks the vocabulary columns it holds
        constraint.mask(last, None, rank * w.head.n if split else 0)
    if split:
        first = _sample_split(last, [n], sampling, rank, plan=plan)
    else:
        first = [sample_rows(last, [n], sampling)[0]] if rank == 0 else None
    first = _share(first, rank, w.norm.device)[0]
    if constraint is not None:
        constraint.advance([first])
    return first


@torch.no_grad()
def prefill_tp(w: Weights, prompt: Sequence[int], sampling: Sampling | None, rank: int,
               draft=None, *, state: State | None = None, limit: int = 0, stops: Sequence[int] = (),
               keep: Callable | None = None, keep_at: int | None = None, vision=None, constraint=None):
    """Both ranks prefill, from a kept ``state`` with a fresh prefill's bits; rank 0 shares the first token (``keep_at``: a third item, as ``decode.prefill``'s; the split chains are each rank's own)."""

    from .decode import prefill_stops

    st = clone_state(state) if state is not None else State(w)
    if state is None:
        st.limit = limit                    # a fresh state's attention caches stop here; a resumed one keeps its own
    taps = draft is not None and (rank == 0 or getattr(draft, "world", 1) == 2)
    out = prefill_stops(w, prompt, st, draft if taps else None, stops=stops, keep=keep, tp=True, keep_at=keep_at,
                        vision=vision)
    first = first_token(w, out if keep_at is None else out[0], len(prompt), sampling, rank, 2, constraint)
    return (st, first) if keep_at is None else (st, first, out[1])


def _accept(tokens: list[int], parents: list[int], sampled: list[int], room: int,
            eos: tuple[int, ...], stop_eos: bool) -> tuple[list[int], int]:
    children: dict[tuple[int, int], int] = {}
    for row in range(1, len(tokens)):
        children.setdefault((parents[row], tokens[row]), row)
    path = [0]
    terminal = sampled[0]
    while len(path) < room:
        if stop_eos and terminal in eos:
            break
        child = children.get((path[-1], terminal))
        if child is None:
            break
        path.append(child)
        terminal = sampled[child]
    return path, terminal


@torch.no_grad()
def decode_tp(w: Weights, st: State, prompt: Sequence[int], pending: int, count: int,
              sampling: Sampling | None, rank: int, draft=None, *, max_rows: int = 16,
              allow_copy: bool = False, stop_eos: bool = True,
              on_tokens: Callable[[list[int]], bool | None] | None = None,
              inplace: bool = False, constraint=None) -> DecodeResult | None:
    """Draft on rank zero or jointly with a two-rank drafter, then verify and commit on both ranks, whose ``prompt + tokens[:-1]`` agree despite rank one storing -1 for the uncommitted last token (``inplace``: as ``draft_decode``'s)."""

    device = w.norm.device
    split = 2 * w.head.n == w.config.vocab          # split_weights(..., split_head=True)
    sampling_plan = split_sampling_plan(int(w.head.n), device, rank) if split else None
    st = st if inplace else clone_state(st)
    out = [pending]
    context = list(prompt) + out
    committed: list[int] = []
    copies = CopyIndex() if allow_copy and rank == 0 else None
    tp_draft = draft is not None and getattr(draft, "world", 1) == 2
    last, length = pending, len(context)      # rank 1's view of the pending token and context length
    stages = {"draft": 0.0, "verify": 0.0, "sample": 0.0, "commit": 0.0}
    rounds = drafted_rows = accepted = 0
    widths: list[int] = []
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    eos = tuple(w.config.eos)
    stopped = False
    behind = False                  # rank 1 learns a round's last token as the next window's first
    kept = None
    stochastic = sampling is not None and sampling.temperature > 0
    logical_nodes = min(draft.trained if draft is not None else max_rows, max_rows) - 1 if stochastic else 0
    # A rank-zero-only companion is absent on its follower. Agree once before selecting per-round collectives.
    rejecting = bool(_share([int(stochastic and draft is not None)] if rank == 0 else None, rank, device)[0])
    while True:
        stage = time.perf_counter()
        window: list[int] | None = None
        parents: list[int] = []
        chain = None
        if rank == 0:
            if len(out) >= count or (stop_eos and out[-1] in eos) or stopped:
                window = []
            else:
                guesses, gparents = [], []
                if draft is not None:
                    copied = copies.propose(context, logical_nodes if stochastic else max_rows - 1) \
                        if copies is not None else []
                    if tp_draft:
                        _share([0 if copied else 1, out[-1], len(context)], rank, device)
                    if copied:
                        guesses, gparents = copied, list(range(-1, len(copied) - 1))
                        if stochastic:
                            from .draft_tree import copy_packet

                            chain = copy_packet(guesses, len(context))
                    else:
                        if stochastic:
                            chain = draft.propose_chain(out[-1], len(context), logical_nodes, sampling)
                            guesses, gparents = list(chain.tokens), list(range(-1, len(chain.tokens) - 1))
                        else:
                            guesses, gparents = draft.propose_tree(out[-1], len(context), max_rows - 1, sampling)
                window = [out[-1]] + list(guesses)
                parents = [-1] + [0 if p < 0 else p + 1 for p in gparents]
                if chain is not None:
                    window = window[:count - len(out)]
                    parents = parents[:len(window)]
                if constraint is not None:          # the drafts no accepted path can hold are cut before the share
                    kept = constraint.window(window, parents)
                    window, parents = kept.tokens, kept.parents
            if tp_draft and not window:
                _share([2, 0, 0], rank, device)                     # stop
        elif tp_draft:
            mode, last, length = _share(None, rank, device)
            if mode == 1:
                if stochastic:
                    draft.propose_chain(last, length, logical_nodes, sampling)
                else:
                    draft.propose_tree(last, length, max_rows - 1, sampling)
        packed = _share((window + parents if window else []) if rank == 0 else None, rank, device)
        if not packed:
            break
        window, parents = packed[:len(packed) // 2], packed[len(packed) // 2:]
        if constraint is not None and rank != 0 and behind:
            constraint.advance(window[:1])
        masks = (kept if rank == 0 else constraint.window(window, parents)) if constraint is not None and (
            split or rank == 0) else None
        stages["draft"] += time.perf_counter() - stage
        stage = time.perf_counter()
        taps_wanted = draft is not None and (rank == 0 or tp_draft)
        result = tree_forward(w, _tokens(window, device), parents, st, tp=True,
                              full_logits=split or rank == 0, capture_taps=taps_wanted)
        if taps_wanted:
            logits, record, taps = result
        else:
            logits, record = result
        path: list[int] | None = None
        terminal = -1
        if masks is not None:                       # each rank masks the vocabulary columns it holds
            constraint.mask(logits, masks, rank * w.head.n if split else 0)
        depths, _ = _paths(parents)
        positions = [st.pos + d + 1 for d in depths]
        if rejecting:
            from .draft_tree import chain_probabilities

            probability = chain_probabilities(logits, sampling, len(chain.tokens) + 1 if chain is not None else
                                               len(window), plan=sampling_plan) if split or rank == 0 else None
            sampled = None
        else:
            sampled = _sample_split(logits, positions, sampling, rank, plan=sampling_plan) if split else None
        if rank == 0:
            torch.cuda.synchronize()
            stages["verify"] += time.perf_counter() - stage
            stage = time.perf_counter()
            if rejecting:
                from tensorfold.engine.rejection import verify

                path, terminal = verify(chain, probability, sampling.seed, room=count - len(out),
                                        eos=eos if stop_eos else ())
            else:
                if sampled is None:
                    sampled = sample_rows(logits, positions, sampling)
                path, terminal = _accept(window, parents, sampled, count - len(out), eos, stop_eos)
            stages["sample"] += time.perf_counter() - stage
            stage = time.perf_counter()
        if rejecting:
            del probability                    # followers completed their collective; only path/terminal survive
        path = _share(path, rank, device)
        if constraint is not None:                  # rank 1 knows the kept drafts now, the last token next round
            constraint.advance([window[r] for r in path[1:]] + ([terminal] if rank == 0 else []))
            behind = rank != 0
        commit(st, record, path)
        committed.extend(window[row] for row in path)
        if taps_wanted:
            draft.add_taps(taps[path])
        if rank == 0:
            new = [window[row] for row in path[1:]] + [terminal]
            out.extend(new)
            context.extend(new)
            torch.cuda.synchronize()
            stages["commit"] += time.perf_counter() - stage
            rounds += 1
            drafted_rows += len(window) - 1
            accepted += len(path) - 1
            widths.append(len(window))
            if on_tokens is not None:
                stopped = bool(on_tokens(new))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    if rank != 0:
        return DecodeResult(committed + [-1], seconds, 0, 0, 0)
    return DecodeResult(out, seconds, rounds, drafted_rows, accepted, stages["draft"], stages["verify"],
                        stages["sample"], stages["commit"], widths)
