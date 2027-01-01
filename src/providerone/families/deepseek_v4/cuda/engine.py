"""DeepSeek-V4.1-Flash on eight V100s with TP8 attention/dense and selectable expert tensor parallelism.

Rank 0 drives; ranks 1-7 run ``follow``. Every model operation is announced to the followers through the
same-host control pipes as one small frame before rank 0 issues its own identical kernels and collectives
(the Gemma 4 SM70 provider's protocol), so all ranks submit the same NCCL sequence. Rank 0 samples on the host; keyed device draws
(``device_sampling``: decode graph rounds and sampled DSpark verify rows) run on every rank alike.

Per-stream state lives in slots (patch 85's SlotTable semantics): KV pages, the window rings, the Engram n-gram
history and the ratio-2 compressor partials. A slot is reset when a stream takes it; the last slot is scratch.

Serving (``serve=True``, the family's ``cuda_engine``): rank 0 owns the shared CUDA Scheduler and this provider's
``Decoder`` (the Gemma 4 SM70 Decoder's round structure): one batched decode forward over every decoding stream a
round, and between rounds a group of a filling stream's prompt chunk: units (each layer's attention, then its
experts) cut every round from measured costs, so a decoding stream waits about ``DECODE_GAP_MS`` (160 ms), not a
chunk, and a prompt that arrives waits for the groups launched, not for the prompts before it (``PromptTurns``); where
none is, its first group goes before the next decode batch (``Decoder._lead``).
"""

from __future__ import annotations

import array
import os
import re
import struct
import time
import zlib
from collections import deque
from functools import partial
from itertools import chain, islice
from pathlib import Path
from typing import Any, Callable

from providerone.cuda.prompt_ids import vocabulary_ids

from .prefix import OPS as PREFIX_OPS, PrefixOwner, chunk_end
from .schedule import BACKGROUND_GROUP_MS, GROUP_MS, GROUPS_AHEAD, ChunkCosts, PromptTurns, RoundCosts

# The Gemma 4 SM70 operation codes (the prefix owner announces them; prefix.SlotState runs the prefix ones); OP_STEP
# (this provider's batched forward) takes Gemma's OP_FORWARD code.
from providerone.families.gemma4.sm70.ops import (OP_ATTACH, OP_COPY, OP_DETACH, OP_FORWARD as OP_STEP, OP_GROW, OP_HRESTORE,
                                               OP_LAYERS, OP_RESTORE, OP_STOP)
_HEAD = struct.Struct("<qqqqq")
PIPE_TIMEOUT = 600.0
# An idle follower with outstanding RotorQuant work must surface a device trap
# even while the leader is blocked on a cross-rank GPU operation.
ROTOR_ERROR_POLL_S = 1.0
F_GAP = 1 << 18            # OP_STEP: a prompt chunk behind one that left rows out of the decoder layers (``Step.gap``)
F_SCORE, F_LAST = 1 << 20, 1 << 21  # OP_STEP d flags (low bits: the stop layer): score every row; and the last row
# graph decode flags: return the compact greedy packet (``round_sampling``); and also gather the full rows
F_COMPACT, F_FULL = 1 << 22, 1 << 23
F_DRAFT_ROWS = F_LAST      # with F_COMPACT, whose rounds score no prompt: the rows' draft context is stored (``DecodeGraphs.run``)
F_IMAGE = 1 << 24          # a prompt chunk with image rows: their features are every rank's staged tower rows
F_AHEAD = 1 << 25          # run-ahead round: token ids from the previous replay's device greedy tokens (graphs.py)
EXPERT_SAMPLE_SHIFT = 26   # OP_STEP: 0 off, 1 prefill, 2 decode, visible only to the rank-zero observer
F_W576_FP32 = 1 << 28      # experimental continuation math, independent of output packet format
F_PROMPT = 1 << 29         # OP_STEP appends a prompt chunk's first row to tap and rows after it (``_step``; -1: None)
F_SAMPLE = 1 << 30         # OP_STEP appends every row's device_sampling words (a compact decode graph round)
# The TP8 vision tower's operations (``OP_TOWER``, kind in a; every rank runs its shard, ``DS41Engine._tower``)
OP_TOWER = 32
OP_EXPERT_PLACEMENT = 33
OP_DRAFT_VERIFY_BATCH, OP_DRAFT_COMMIT_BATCH = 35, 36
OP_DRAFT_WINDOW = 37       # ids: (slot, start) pairs; each rank's draft head masks ring rows before start (a resume)
# The pending vector decided on each rank's device (``SpecShape.accept``): a=sequence, b=lanes, c=end tokens; ids:
# (room, stop) per lane, then the end tokens. AHEAD verifies the same lanes' next blocks (committing the decided
# counts in that run) at the index class covering d, their furthest row end (``FixedVerifyOwner.ahead_end``);
# COMMIT_DEVICE (d=0) commits them and is acknowledged like OP_DRAFT_COMMIT_BATCH.
OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_COMMIT_DEVICE = 40, 41
# Before the pending vector (a=sequence, b=lanes) is decided: its grammars' masks (``FixedVerifyOwner.mask``). ids: which
# of the c masks each row of each lane has (-1: none), then each rank's own part of the masks, its tokens' bits.
OP_DRAFT_MASK = 43
DRAFT_VECTOR_OPS = (OP_DRAFT_VERIFY_BATCH, OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_COMMIT_DEVICE,
                    OP_DRAFT_MASK)
# ids: the tokens that may follow slot a's text from position b on (``copy_ahead.CopySource``), none to forget them; the
# text's last c tokens stand before them in the place they are from. Later verify frames draft from them
# (``FixedVerifyOwner.stage_copy``). Leaves a pending vector as it is.
OP_DRAFT_COPY = 42
# One operation of the embedding model or the reranker beside this one (``companions.worker.Companions.run``: its op,
# part, handle, x, then ids). Touches nothing of this model, so a pending vector stays as it is.
OP_COMPANION = 44
_OPS = (OP_STOP, OP_ATTACH, OP_DETACH, OP_STEP, OP_LAYERS, OP_TOWER, OP_EXPERT_PLACEMENT, OP_DRAFT_WINDOW,
        OP_DRAFT_COPY, OP_COMPANION, *DRAFT_VECTOR_OPS, *PREFIX_OPS)
if len(set(_OPS)) != len(_OPS):
    raise ImportError("DeepSeek-V4.1 control operation codes must be distinct")
_EXPERT_EPOCH = struct.Struct("<q")
T_BEGIN, T_RUN, T_SPAN, T_STAGE, T_FREE = range(5)
SCORE_ROWS = 2048          # rows per scored chunk (private teacher-forced score; bounds its temporaries)
MAX_TOKENS = 8192          # tokens per forward (the friend's --max-num-batched-tokens); also the prompt chunk
MAX_STREAMS = 32
# bytes left free per rank for prompt transients after the KV pool, per ETP degree (measured worst cases below)
RESERVE = {4: 1856 << 20, 2: 1984 << 20, 1: 2208 << 20}
H64_TEXT_RESERVE = 5 << 29
# Decode graph memory per captured key (sizing bound, per expert tensor parallel size), and the graphs' shared torch pool:
# 548 MiB at ETP4 for the 42 keys of 16 lanes. Measured there on 8x V100 (kv.memory.graph_measured_bytes): 490 MiB
# 2026-11-29, 50 to 245 since 2026-12-08. ETP2 and ETP1 keep the older bounds: their worst case has not run since.
GRAPH_EACH_BYTES = {4: 10 << 20, 2: 16 << 20, 1: 16 << 20}
GRAPH_BYTES = 128 << 20
# DSpark verify captures (sizing bound, per expert tensor parallel size): bytes in all, per verify row of the widest frame, and
# per captured forward (one row count of a width at one index class). A forward keeps its own static inputs, output buffers and
# graph nodes; all share one capture pool, whose size the widest frame at the widest class sets (captured first; the others'
# temporaries reuse it). Most measured at ETP4 on 8x V100 at classes of 64K and 1M positions (kv.memory.draft_graph_measured_bytes),
# 2026-12-31: 60, 68 and 72 forwards to 40 rows 544, 600 and 624 MiB, 80 to 32 rows 638; the first capture took 8 MiB in some
# runs and 86 in others of the same table. 2026-12-22, wider tables: 24 forwards to 48 rows 422 MiB, 32 to 64 rows 664, 46-48 to
# 64 rows 838-868. Narrower frames than DRAFT_GRAPH_ROWS were not measured and are sized as if they had these. ETP2 and ETP1 keep
# the older bounds: their worst case has not run since.
DRAFT_GRAPH_BYTES = {4: (0, 10 << 20, 6 << 20), 2: (632 << 20, 0, 16 << 20), 1: (632 << 20, 0, 16 << 20)}
DRAFT_GRAPH_ROWS = 24


def draft_graph_bytes(shapes, context, etp):
    """The verify-capture allowance for ``shapes`` ((width, depth, rows, row menu or None), ...), each captured at every
    index class of a vector (``graphs.verify_classes``) with a forward per row count; a width with counts only copied drafts
    can fill is captured without them too (``dspark_serving.own_rows``)."""
    from .dspark_serving import own_rows
    from .graphs import verify_classes

    counts = lambda menu: 1 + len(menu[0] if menu else ())
    forwards = sum(counts(menu) + (counts(own[1]) if (own := own_rows(width, depth, rows, menu)) else 0)
                   for width, depth, rows, menu in shapes)
    fixed, each_row, each_forward = DRAFT_GRAPH_BYTES[etp]
    widest = max(DRAFT_GRAPH_ROWS, *(rows for _, _, rows, _ in shapes))
    from . import ab    # experiment only: each variant's captures and buffers
    return (fixed + each_row * widest + each_forward * forwards * len(verify_classes(context))
            + ab.VARIANT_BYTES * (len(ab.VARIANTS) - 1))


def prompt_room_bytes() -> int:
    """Device memory a prompt forward can still take: the device's free memory plus the inactive blocks of torch's
    default pool on the current stream (prompt transients reuse those first). A CUDA graph pool's free blocks are
    left out (the graph keeps them for its replays; no eager allocation takes them), as are another stream's cached
    blocks. Startup reporting only (/stats kv.memory.startup_spare_bytes): it synchronizes and walks the allocator's
    segments (each rank's process allocates on its one visible device)."""
    import torch
    torch.cuda.synchronize()                # settled: no block still awaits a stream's free
    stream = torch.cuda.current_stream().cuda_stream
    cached = sum(s["total_size"] - s["active_size"] for s in torch.cuda.memory_snapshot(include_traces=False)
                 if tuple(s["segment_pool_id"]) == (0, 0) and s["stream"] == stream)
    return int(torch.cuda.mem_get_info()[0]) + cached


# RESERVE was 2.25 GiB (3 GiB before, sized 2026-11-29 / 12-05 when prompt transients peaked near 2.5-2.9 GiB). Measured
# 2026-12-07 on 8x V100 (worst case: two cold 1.04M-token prompts at ETP4 or one at ETP2/ETP1, two 65K decoding
# sessions, 4-image vision, prefix resume, 131K teacher-forced score; per-GPU free memory is a low watermark: no
# runtime empty_cache): transients 1.44-1.98 GiB at ETP4 over six runs, 1.86-1.90 GiB at ETP2, 1.74-1.80 GiB at
# ETP1. With this reserve the lowest free memory on any GPU was 833 / 1,263 MiB (ETP4, one run with a live expert
# placement), 931 MiB (ETP2) and 973 MiB (ETP1), above the 512 MiB floor. Those runs still allocated the Target's
# 96 MiB Engram rows buffer after sizing; prompt rows now lie in the prompt scratch (sized before the pool) and the
# remaining buffer is 1.5 MiB, so the reserve dropped by 96 MiB (2026-12-08). The same worst case at 2,208 MiB left
# at least 953 (ETP4), 1,013 (ETP2) and 1,077 MiB (ETP1) free on every GPU. The worst case's largest transient was
# then the private teacher-forced score's full-size log-sum-exp / top-k temporaries; scored 2,048 rows at a time
# (2026-12-08) the same worst case at 2,208 MiB left 1,408-1,428 (ETP4), 1,272 (ETP2) and 1,016 MiB (ETP1): the
# reserve drops by the smaller gain against every earlier run, rounded down to 32 MiB (ETP4 -384, ETP2 -224 MiB;
# ETP1, bound elsewhere, unchanged). 2026-12-30: 1,838 MiB at ETP4 with both embedding and rerank models beside a like worst case
# (680 MiB of a GPU stayed free, 1,736 MiB before their packed batches): 1,824 -> 1,856.
# DSpark drafting (--mtp-drafts 5 or omitted): the verify rows of a vector of 1, 2, ... streams in ``verify_shapes``'
# notation (more ready streams than widths decode ordinarily in the same turn), and the admitted width from which rounds
# run ordinarily (``LoadAdaptiveDraftDecoder``). Every stream drafts five tokens, and the drafts the checkpoint's
# confidence head thinks likeliest to be kept share the rows. Where a menu won, the device picks its count each round.
# Each width has the counts that decoded fastest at ETP4 (8x V100, 200 W; docs/records/deepseek-v41-v100-diary.md, "Rows
# by confidence" and "Longer copies and smaller rounds"). A round's time follows its rows (2026-12-31): one stream takes
# 10.1, 11.0, 11.3, 16.7 and 24.7 ms at 3, 5, 6, 16 and 32 (2 rows take longer than 3); more streams .42 to .48 ms a
# row, 1.5 to 1.7 more where a tile of 8 rows begins (9, 17), .13 a stream and .04 a count of the menu. Hence the
# multiples of 8. Tokens a second against the counts before, greedy / sampled (standard error about 1%):
#   1     3, 5, 6 over 6 alone: essays +4.6%, questions +3.3%, agent turns +.4 / +.4%. 16 and 32 are for copied drafts, up to 31
#         instead of 15 of them: agent turns +3.7 / +.6%, file rewrites +29%
#   2     6, 8, 12 over 8, 12: +.3 / +1.9%; 24 is for copied drafts, which from 3 streams on compete for the same counts
#   3     8, 14, 16; 8/16/24 made -1.0 / +2.8%
#   4, 5  8, 16, 24 over 16: +2.6 / +1.3%; over 16, 24: +1.3 / +2.1%
#   6     16, 24 over 24 (2026-12-29): +.8 / +1.5%
#   7, 8  16, 24, 32 over 24, 32: +3.2 / +1.3%; over 32 (2026-12-24): +2.4%
#   9-12  32 at 9 to 11, where 24/32 made +.6 / -.7% at ten; 24, 32 over 40 at 12: +2.8 / -.4%
# At 14 and 16 streams drafted rounds decode 6-17% faster in steady state, yet 16 closed-loop sessions took 2% longer than with
# ordinary rounds (2026-12-22): the bypass width.
# While a prompt fills long, drafting stops at 6 admitted requests (2026-12-22, "Drafting beside a long prompt"): a
# drafted round takes more of each decode gap from the prompt than an ordinary one. Up to four streams beside a fill
# decode up to twice as fast for a prompt 5-12% slower, and closed-loop sessions take no longer; at eight and twelve
# sessions the later prompts wait so long that the sessions take longer in all.
DRAFT_ROWS = ("3/5/6/16/32@.10,6/8/12/24@.20,8/14/16@.24,8/16/24@.36,8/16/24@.36,16/24@.36,"
              "16/24/32@.40,16/24/32@.42,32,32,32,24/32@.50")
DRAFT_BYPASS_WIDTH = 13
DRAFT_FILL_BYPASS_WIDTH = 6
# --dspark-fixed-depth calibration verifies one depth in vectors of up to five streams and 12 rows, without a bypass
# width; the adopted values above were not measured there.
FIXED_WIDTH, FIXED_ROWS = 5, 12
# Copy-ahead (``copy_ahead.CopySource``): where a stream's last COPY_MATCH tokens occurred before in its prompt or
# reply, what followed them there may follow again. In vectors of at most COPY_WIDTH streams, a stream whose five
# drafts agree with that text has up to COPY_DEPTH drafts, the rest from it (0: off; at most COPY_DEPTH_MAX).
COPY_MATCH, COPY_WIDTH, COPY_DEPTH, COPY_DEPTH_MAX = 8, 4, 31, 31
COPY_LONGEST = 512      # tokens a copy is followed back for, to judge how far it goes on (``dspark_graph.COPY_BREAK``)
# The most rows of a menu's counts: its forwards run in conditional graph nodes, which refuse the event waits of NCCL's
# collectives, and up to 32 rows every exchange of a verify forward goes through the NVLink mailboxes instead
# (``kernels.index_shard.select_rank_local``; ``collectives.HIER_MAX``).
MENU_ROWS = 32
DRAFT_ROWS_ENV = "PROVIDERONE_DS41_EXPERIMENT_DRAFT_ROWS"
DRAFT_BYPASS_WIDTH_ENV = "PROVIDERONE_DS41_EXPERIMENT_DRAFT_BYPASS_WIDTH"
COPY_DEPTH_ENV = "PROVIDERONE_DS41_EXPERIMENT_COPY_DEPTH"
DRAFT_FILL_BYPASS_WIDTH_ENV = "PROVIDERONE_DS41_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH"


def _experiment_count(name, low, high):
    """The integer experiment variable ``name`` (``low`` to ``high``), or None when unset."""
    value = os.environ.get(name)
    if value is None:
        return None
    if not (value.isascii() and value.isdecimal()) or not low <= int(value) <= high:
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return int(value)


def verify_shapes(table, copies):
    """(streams, most drafts per stream, verify rows, row menu or None) of each vector width of a row table
    "r1,r2,...": the verify rows of a vector of 1, 2, ... streams (1 to 16 values; one row more than the streams up to
    6 a stream, or in a menu up to every draft of its streams and ``MENU_ROWS``). Every stream has five drafts, up to
    ``COPY_WIDTH`` streams ``copies`` (0: five) with copied ones, and the likeliest drafts share the rows
    (``dspark_graph.shared_rows``). A value may be a menu "r/s/t@p": 2 to 8 ascending row counts, one of which the
    device runs each round, at a price of p tokens a row (``dspark_graph.chosen_size``); its record is (the smaller
    counts, p)."""
    from .dspark_weights import BLOCK as DRAFT_BLOCK
    shapes = []
    for width, part in enumerate(table.split(","), 1):
        match = re.fullmatch(r"([0-9]{1,3}(?:/[0-9]{1,3}){0,7})(?:@(0?\.[0-9]{1,4}))?", part, re.ASCII)
        rows = [int(count) for count in match[1].split("/")] if match else []
        price = float(match[2] or 0) if match else 0.0
        depth = copies if copies and width <= COPY_WIDTH else DRAFT_BLOCK
        most = min(MENU_ROWS, (depth + 1) * width) if price else (DRAFT_BLOCK + 1) * width    # rows the streams fill
        if (not match or (len(rows) > 1) != (price > 0) or match[2] and not price or width > 16 or rows[0] <= width
                or rows[-1] > most or any(a >= b for a, b in zip(rows, rows[1:]))):
            raise ValueError(f"{DRAFT_ROWS_ENV} must list 1 to 16 row counts, comma-separated: for a vector of w "
                             f"streams, from w + 1 to 6 w, or an ascending menu of them, at most {MENU_ROWS}, and a "
                             "row's price in tokens, such as 3/4/6@0.24")
        depth = max(DRAFT_BLOCK, min(depth, rows[-1] - width))      # the others have their anchors at least
        shapes.append((width, depth, rows[-1], (tuple(rows[:-1]), price) if price else None))
    return tuple(shapes)


# Experimental compact ETP4 allowance for these exact, ordered 128K H64 keys.
# Keep the catalogue independent of shape_keys so edits use the generic allowance
# until requalified. See docs/recipes/deepseek-v41-v100.md.
H64_128K_GRAPH_KEYS = (
    *((bucket, 131_072) for bucket in range(1, 4)),
    *((bucket, context) for bucket in (*range(4, 17), 24, 32) for context in (8_192, 32_768, 131_072)),
)
H64_128K_GRAPH_BYTES = 1536 << 20
TRACE = bool(os.environ.get("PROVIDERONE_DS41_SCHED_TRACE"))   # diagnostic: the Decoder's group plans and costs
TRACE_DRAFT = os.environ.get("PROVIDERONE_DS41_DRAFT_TRACE") == "1"


def draft_schedule(fixed_depth: int | None):
    """(shapes, bypass): the DSpark verify shapes (``verify_shapes``) of each vector width and the (steady, filling)
    admitted widths from which rounds run ordinarily (None: the vector's excess streams decode ordinarily instead).
    Resolved once at startup from the built-in values (``DRAFT_ROWS``, ``COPY_DEPTH``, ``DRAFT_BYPASS_WIDTH``,
    ``DRAFT_FILL_BYPASS_WIDTH``), each overridden by its experiment variable when set. ``fixed_depth`` verifies that
    depth at every width (``FIXED_WIDTH``, ``FIXED_ROWS``) instead of a row table with copies and has no bypass of its
    own. The filling width (while a prompt fills long) needs a steady one, which bounds the built-in value."""
    if fixed_depth is None:
        shapes = verify_shapes(os.environ.get(DRAFT_ROWS_ENV, DRAFT_ROWS), copy_depth())
        steady = DRAFT_BYPASS_WIDTH
    else:
        for name in (DRAFT_ROWS_ENV, COPY_DEPTH_ENV):
            if name in os.environ:
                raise ValueError(f"{name} does not apply to --dspark-fixed-depth")
        rows = fixed_depth + 1
        shapes = tuple((width, fixed_depth, width * rows, None)
                       for width in range(1, min(FIXED_WIDTH, FIXED_ROWS // rows) + 1))
        steady = None
    steady = _experiment_count(DRAFT_BYPASS_WIDTH_ENV, 1, MAX_STREAMS) or steady
    filling = _experiment_count(DRAFT_FILL_BYPASS_WIDTH_ENV, 1, MAX_STREAMS)
    if steady is None:
        if filling is not None:
            raise ValueError(f"{DRAFT_FILL_BYPASS_WIDTH_ENV} requires {DRAFT_BYPASS_WIDTH_ENV} "
                             "with --dspark-fixed-depth")
        return shapes, None
    return shapes, (steady, filling or min(steady, DRAFT_FILL_BYPASS_WIDTH))


def copy_depth() -> int:
    """The most drafts of a stream that copies (0: off): ``COPY_DEPTH`` or its experiment variable, more than the
    drafter's five, resolved once at startup."""
    from .dspark_weights import BLOCK as DRAFT_BLOCK
    depth = _experiment_count(COPY_DEPTH_ENV, 0, COPY_DEPTH_MAX)
    if depth is not None and 0 < depth <= DRAFT_BLOCK:
        raise ValueError(f"{COPY_DEPTH_ENV} must be 0 or from {DRAFT_BLOCK + 1} to {COPY_DEPTH_MAX}")
    return COPY_DEPTH if depth is None else depth


def draft_blockers(s) -> tuple[str, ...]:
    """Request-local reasons D3 cannot draft this request. A cached resume whose slot ring lacks the rows before
    the uncached tail still drafts, from a restarted window (``FixedDraftDecoder._admitted``)."""
    from .dspark_serving import sampled_draftable

    return tuple(reason for blocked, reason in (
        (not s.draft, "draft_disabled"),
        (s.token_limit is not None, "token_limit"),
        (s.forced is not None, "forced_tokens"),
        (s.constraint is not None and not s.stop_eos, "grammar_without_eos"),
        (s.constraint is not None and not callable(getattr(s.constraint, "window", None)), "grammar_without_window"),
        (s.history is not None, "penalties"),
        (s.probabilities is not None, "probabilities"),
        (s.sampling is not None and not sampled_draftable(s.sampling), "sampling"),
    ) if blocked)


class DS41Engine:
    tp = 8
    concurrent = True                # serving: the shared Scheduler runs concurrent streams
    supports_canonical_prefix_archive = False
    supports_teacher_forcing = True      # /v1/providerone/score (tools/quality_eval: the lane's perplexity gate)
    penalties_supported = True

    def __init__(self, model_dir: Path, *, rank: int, tp: int, master: str = "", master_port: int = 29551,
                 context: int | None = None, slots: int = 4, parallel: int | None = None,
                 serve: bool = False, queue_timeout_s: float | None = None, graphs: bool = True,
                 prefix_host_bytes: int | None = None,
                 prefix_value_halflife: float | None = None,
                 prefix_pin_ttl: float | None = None, prefix_pin_slots: int | None = None,
                 prefix_pin_fraction: float | None = None, vision: bool = False,
                 vision_urls: bool = False, vision_offload: bool = False, yarn_factor: float | None = None,
                 kv_dtype: str = "bf16", expert_tensor_parallel_size: int | None = None,
                 expert_placement: Path | None = None, expert_balance_state: Path | None = None,
                 expert_balance_sample_every: int = 64, expert_balance_half_life: int = 1_572_864,
                 no_expert_balance: bool = False,
                 kv_full_windows: str | None = None,
                 draft_root: Path | None = None, dspark_fixed_depth: int | None = None,
                 kv_persist_dir: Path | None = None, kv_persist_max_bytes: int | None = None,
                 prefix_host_shared: bool = False, companions=None, **_options) -> None:
        from .. import ROTOR_KV_DTYPE, check_cuda_dspark_depth

        from providerone.families.qwen4_exp.cuda.prefix_index import checked_halflife
        self.prefix_value_halflife = checked_halflife(prefix_value_halflife)     # prefix retention (rank 0 decides)
        from providerone.families.qwen4_exp.cuda.prefix_pins import checked_pins
        self.prefix_pin = checked_pins(prefix_pin_ttl, prefix_pin_slots, prefix_pin_fraction)   # session pins
        if type(prefix_host_shared) is not bool or prefix_host_shared and (tp != 8 or not serve
                                                                           or prefix_host_bytes == 0):
            raise ValueError("--prefix-host-shared requires DeepSeek-V4.1 serving on eight V100s (--tp 8) with the "
                             "host prefix tier")
        expert_balance_live = serve and not no_expert_balance
        if kv_full_windows is not None and (not serve or kv_full_windows != "auto" and (
                type(kv_full_windows) is not int or kv_full_windows < 1)):
            raise ValueError("DeepSeek-V4.1 supports --kv-full-windows auto or N >= 1 in CUDA serving")
        # Planned capacity: "auto" funds a full context window for every lane; N guarantees N concurrent full windows
        # and lets the other lanes share the pool (pages for a reply are taken as it grows: ``reply_pages``).
        full_windows_auto = kv_full_windows is not None
        guaranteed_windows = None if kv_full_windows in (None, "auto") else kv_full_windows
        if dspark_fixed_depth is not None:
            check_cuda_dspark_depth(None, dspark_fixed_depth)
        if (draft_root is None and dspark_fixed_depth is not None
                or draft_root is not None and not full_windows_auto):
            raise ValueError("DeepSeek DSpark requires a draft (FT bundle or DSpark GGUF) and --kv-full-windows")
        # The container may also serve the native codec. Its execution must
        # skip the experiments scoped to the compact RotorQuant profile.
        rotorquant = kv_dtype == ROTOR_KV_DTYPE
        if draft_root is not None:      # (DSpark implies RotorQuant Q4 serving: --kv-full-windows)
            draft_shapes, draft_bypass_width = draft_schedule(dspark_fixed_depth)
        elif any(name in os.environ for name in (DRAFT_BYPASS_WIDTH_ENV, DRAFT_FILL_BYPASS_WIDTH_ENV)):
            raise ValueError("experimental DeepSeek DSpark draft bypass requires RotorQuant Q4 CUDA serving with DSpark")
        else:
            draft_shapes, draft_bypass_width = (), None
        w576_fp32 = rotorquant and os.environ.get("PROVIDERONE_DS41_EXPERIMENT_W576_FP32") == "1"
        sp_fp32 = rotorquant and os.environ.get("PROVIDERONE_DS41_EXPERIMENT_SP_FP32") == "1"
        if no_expert_balance and (expert_placement is not None or expert_balance_state is not None):
            raise ValueError("disabled expert balancing cannot accept a placement or history file")
        if not expert_balance_live and expert_balance_state is not None:
            raise ValueError("expert balance history requires live serving")
        if expert_balance_live and expert_balance_state is None:
            # Route history is ETP-agnostic; the sidecar keeps each ETP's committed placement inside it.
            model_path = Path(model_dir).resolve(strict=True)
            name = "expert-balance.json"
            expert_balance_state = model_path / name if model_path.is_dir() else model_path.with_name(f"{model_path.name}.{name}")
        options = dict(rank=rank, tp=tp, master=master, master_port=master_port, context=context, slots=slots,
                       parallel=parallel, serve=serve, queue_timeout_s=queue_timeout_s,
                       graphs=graphs, prefix_host_bytes=prefix_host_bytes, vision=vision,
                       vision_urls=vision_urls, vision_offload=vision_offload, yarn_factor=yarn_factor,
                       kv_dtype=kv_dtype, expert_tensor_parallel_size=expert_tensor_parallel_size,
                       expert_placement=expert_placement, expert_balance_state=expert_balance_state,
                       expert_balance_sample_every=expert_balance_sample_every,
                       expert_balance_half_life=expert_balance_half_life, expert_balance_live=expert_balance_live,
                       w576_fp32=w576_fp32, sp_fp32=sp_fp32, full_windows_auto=full_windows_auto,
                       guaranteed_windows=guaranteed_windows,
                       draft_root=draft_root, dspark_fixed_depth=dspark_fixed_depth, kv_persist_dir=kv_persist_dir,
                       kv_persist_max_bytes=kv_persist_max_bytes, draft_shapes=draft_shapes,
                       draft_bypass_width=draft_bypass_width, prefix_host_shared=prefix_host_shared,
                       companions=companions)
        if expert_placement is None and expert_balance_state is None and not (w576_fp32 or sp_fp32 or full_windows_auto):
            self._initialize(model_dir, startup=None, **options)
            return

        from providerone.cleanup import rollback
        from .startup import ExpertStartup

        startup = ExpertStartup()
        try:
            self._initialize(model_dir, startup=startup, **options)
        except BaseException as primary:
            rollback(startup, primary, lambda: startup.abort(self, primary))

    def _initialize(self, model_dir, *, rank, tp, master, master_port, context, slots, parallel,
                    serve, queue_timeout_s, graphs, prefix_host_bytes, vision, vision_urls,
                    vision_offload, yarn_factor, kv_dtype, expert_tensor_parallel_size, expert_placement,
                    expert_balance_state, expert_balance_sample_every, expert_balance_half_life, expert_balance_live,
                    w576_fp32, sp_fp32, full_windows_auto, guaranteed_windows, draft_root, dspark_fixed_depth,
                    kv_persist_dir, kv_persist_max_bytes, draft_shapes, draft_bypass_width, prefix_host_shared,
                    companions, startup):
        import torch
        from providerone.checkpoint_metadata import read_config
        from providerone.cuda.comm import open_comm
        from providerone.cuda.control_pipes import ControlPipes
        from .. import CUDA_KV_DTYPES, NATIVE_KV_DTYPE, ROTOR_KV_DTYPE
        from . import expert_copies, weights as W
        from .engram import HostEngram
        from .collectives import Collectives
        from .target import Target
        from .startup import Timeline

        if tp != W.WORLD or not 0 <= rank < tp:
            raise ValueError("DeepSeek-V4.1 SM70 serving requires --tp 8")
        etp = W.checked_etp(expert_tensor_parallel_size)
        self._experimental_w576_fp32 = w576_fp32
        experiment = w576_fp32 or sp_fp32
        if vision_offload:
            raise ValueError("DeepSeek-V4.1 SM70 keeps its vision tower in VRAM: --vision-offload is unsupported")
        if expert_balance_state is not None:
            # (__init__ admits a history file only with live serving)
            if (type(expert_balance_sample_every) is not int or not 1 <= expert_balance_sample_every <= 1 << 20
                    or type(expert_balance_half_life) is not int or not 1 <= expert_balance_half_life <= 1 << 52):
                raise ValueError("DeepSeek expert balancing requires serving and positive bounded sampling settings")
        self.expert_tensor_parallel_size = etp
        model_dir = Path(model_dir)
        if parallel is not None:
            if type(parallel) is not int or not 1 <= parallel <= MAX_STREAMS:
                raise ValueError(f"DeepSeek-V4.1 SM70 serves --parallel 1 to {MAX_STREAMS}")
            slots = parallel
        elif full_windows_auto:
            slots = MAX_STREAMS
        self.streams = slots
        raw = read_config(model_dir)
        self.geometry = g = W.Geometry.from_config(raw)
        if kv_dtype not in CUDA_KV_DTYPES:
            raise ValueError(f"DeepSeek-V4.1 does not support --kv-dtype {kv_dtype!r}")
        rotorquant = kv_dtype == ROTOR_KV_DTYPE
        self.model_kv_dtype = ROTOR_KV_DTYPE if rotorquant else NATIVE_KV_DTYPE
        rope = g.rope_parameters(yarn_factor)
        self.yarn_factor = rope.factor
        self.context = self.context_window = int(context or rope.context_limit)
        if not 1 <= self.context <= rope.context_limit:
            raise ValueError(f"DeepSeek-V4.1 context must be within the {rope.context_limit}-token YaRN window")
        if full_windows_auto and (not rotorquant or not graphs or yarn_factor is not None
                                  or self.context != rope.context_limit or experiment):
            raise ValueError("DeepSeek-V4.1 --kv-full-windows requires RotorQuant Q4 at native context "
                             "with decode graphs and native YaRN")
        self.rank, self.world = rank, tp
        self.vocab = g.vocab
        if rank == 0:              # metadata errors fail before the weights load
            from providerone.token_metadata import resolve_eos
            self.eos = resolve_eos(model_dir, g.eos, vocab_size=self.vocab)
        torch.cuda.set_device(0)
        # Growable segments before the first device allocation: with fixed segments the loader's small persistent tensors
        # pin split 20 MiB segments (51 MB stranded at the KV sizing sample at ETP4, 94 MB with the prefill2 load order);
        # growable ones strand nothing: +1,157 KV pages at ETP4, +1.4% at ETP2/ETP1, matrix speed unchanged (window P7).
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
        # Before the prebuild/Engram/staging threads start and before any host allocation: keep this rank's launches
        # and first-touch host memory on its GPU's NUMA node (the UPI link between the sockets is not on the path).
        from providerone.cuda.numa_memory import bind_rank_to_gpu_node
        bind_rank_to_gpu_node(tp)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        device = torch.device("cuda", 0)
        started = time.perf_counter()
        self.timeline = clock = Timeline(rank)
        clock.add("init", started, 0.0)
        # The Flash Next / Gemma 4 NVLink small all-gather mailbox (collectives.py: small gathers and the LL row
        # all-reduce); every rank sets the same value before the communicator opens (its open checks they agree).
        from providerone.cuda import small_gather
        os.environ.setdefault(small_gather.ENV, str(small_gather.MAX_CAPACITY))
        from .startup import Prebuild
        prebuild = Prebuild(clock)         # every native extension, built/loaded in parallel beside the startup
        prebuild.wait(small_gather.__name__)
        with clock.phase("comm"):
            from providerone.cuda.sm70 import ds41_query, ds41_route
            from providerone.cuda.sm70.ds41_draft_tokens import MAILBOX_LINES

            from .kernels.index_shard import GATHER_BYTES
            self.comm = open_comm(rank, tp, master or "127.0.0.1", master_port,
                                  hier128=(80, 5120) if etp == W.ETP else None,
                                  lines=MAILBOX_LINES if draft_root is not None else 0, gather128=GATHER_BYTES,
                                  half128=max(ds41_query.MAILBOX_LINES, ds41_route.MAILBOX_LINES))
            self.coll = Collectives(self.comm, etp=etp)
            mode = (int(expert_balance_live) | (int(w576_fp32) << 1) | (int(sp_fp32) << 2)
                    | (int(rotorquant) << 3) | (int(full_windows_auto) << 4) | (int(draft_root is not None) << 5)
                    | (int(vision) << 6))
            from .dspark_serving import block_rejection, proposal_law, record_every
            law = proposal_law() if block_rejection() else (1.0, 0.0)
            settings = [etp, int(expert_placement is not None), mode, dspark_fixed_depth or 0,
                        zlib.crc32(repr(draft_shapes).encode()) if draft_shapes else 0,
                        int(block_rejection()), record_every(), zlib.crc32(repr(law).encode())]
            local = torch.tensor(settings, dtype=torch.int64, device=device)
            agreed = torch.empty(tp * len(settings), dtype=torch.int64, device=device)
            self.comm.all_gather(local, agreed)
            if agreed.tolist() != settings * tp:
                raise ValueError("DeepSeek-V4.1 ranks must agree on KV storage, full-window, draft and vision modes, "
                                 "ETP degree, expert placement and experimental math")
            del local, agreed
        # Prompt-prefix reuse (prefix.py): ``keep_slots`` more slots keep idle conversations' chains.
        from .prefix import HostSlab, default_host_bytes, default_keep_slots
        keep_slots = default_keep_slots(slots)
        self.keep_slots = keep_slots
        # Development smoke runs load only the first N decoder layers.
        smoke = int(os.environ.get("PROVIDERONE_DS41_SMOKE_LAYERS") or 0)
        if smoke > 0 and expert_balance_state is not None:
            raise ValueError("DeepSeek expert balancing requires all model layers")
        capture = graphs and not os.environ.get("PROVIDERONE_DS41_ENGRAM_TRACE")
        if full_windows_auto and (not capture or smoke > 0):
            raise ValueError("DeepSeek-V4.1 --kv-full-windows requires all decoder layers and CUDA graph capture")
        h64_text = rotorquant and not vision and capture and self.context <= 131_072
        from .graphs import shape_keys
        graph_keys = shape_keys(slots, self.context) if capture else ()
        compact_profile = (etp == W.ETP and h64_text and tuple(graph_keys) == H64_128K_GRAPH_KEYS
                           and self.context == 131_072 and slots == MAX_STREAMS
                           and yarn_factor is None and self.yarn_factor == 16.0 and smoke <= 0
                           and prefix_host_bytes == 16 << 30)
        # After rank mode agreement, reject unsupported experiments before opening the checkpoint.
        if w576_fp32 and not (serve and compact_profile):
            raise ValueError("experimental W576 FP32 requires the native compact 128K H64 text serving profile")
        if sp_fp32 and not compact_profile:
            raise ValueError("experimental SP FP32 requires the native compact 128K H64 text profile")
        entry = raw.get("gguf_file") or raw.get("gguf_entrypoint")
        engram_file = raw.get("engram_file")
        if not entry or not engram_file:
            raise ValueError("the DeepSeek-V4.1 model directory's config.json must name gguf_file (the backbone's "
                             "first shard) and engram_file (the llama.cpp Engram GGUF, or one of the backbone's own "
                             "shards when it carries the Engram table)")
        resolve = lambda p: Path(p) if Path(p).is_absolute() else model_dir / p
        bind_files = startup is not None
        shards = W.Shards(resolve(entry), resolve(engram_file), bind_files=bind_files)
        placement_options = {}
        if bind_files:
            startup.shards = shards
            from .expert_placement import agree_placement, placement_identity

            checkpoint = placement_identity(shards.placement_files(), raw)
            identity = list(bytes.fromhex(checkpoint))
            local = torch.tensor(identity, dtype=torch.int32, device=device)
            agreed = torch.empty(tp * len(identity), dtype=torch.int32, device=device)
            self.comm.all_gather(local, agreed)
            if agreed.tolist() != identity * tp:
                raise ValueError("DeepSeek-V4.1 ranks loaded different expert-balance checkpoint inputs")
            del local, agreed
        if expert_placement is not None:
            placement_options["expert_placement"] = agree_placement(
                Path(expert_placement), store=self.comm.store, rank=rank, checkpoint=checkpoint,
                layers=g.layers, experts=g.experts, etp=etp,
            )
        self.expert_observer = None
        self.expert_live = None
        self._expert_startup_commits = 0
        self._draft_verify = None
        if expert_balance_state is not None:
            key = "deepseek-v41/expert-history-startup-v1"
            if rank == 0:
                from .expert_balance_state import fresh_routes, open_startup_history
                from .expert_observer import ExpertObserver

                try:
                    # Balance from the saved routes before any expert bank loads; an explicit plan is kept as given.
                    history, committed = open_startup_history(
                        Path(expert_balance_state), checkpoint=checkpoint, etp=etp, layers=g.layers, experts=g.experts,
                        half_life_routes=expert_balance_half_life, explicit=placement_options.get("expert_placement"))
                    startup.history = history
                    if committed is not None:
                        previous, epoch, changed = committed
                        self._expert_startup_commits = 1
                        print(f"[providerone] DeepSeek expert startup rebalance from epoch {previous}: "
                              f"{changed} layers changed; placement epoch {epoch} committed", flush=True)
                    self.expert_observer = ExpertObserver(device, history, sample_every=expert_balance_sample_every,
                                                          minimum_routes=fresh_routes(expert_balance_half_life))
                    startup.observer = self.expert_observer
                except (OSError, ValueError, RuntimeError, OverflowError) as exc:
                    from providerone.cleanup import rollback

                    error = str(exc).encode(errors="replace")[:1024]
                    rollback(self, exc, lambda: self.comm.store.set(key, b"!" + error))
                from .expert_placement import encode_placement

                active_epoch, active_placement = history.placement_snapshot()
                status = b"+" + _EXPERT_EPOCH.pack(active_epoch) + encode_placement(
                    active_placement, checkpoint=checkpoint, etp=etp)
                self.comm.store.set(key, status)
            else:
                status = self.comm.store.get(key)
                if status.startswith(b"!"):
                    error = status[1:].decode(errors="replace")
                    raise RuntimeError(f"DeepSeek expert history initialization failed on rank zero: {error}")
                from .expert_placement import decode_placement

                if not status.startswith(b"+") or len(status) <= 1 + _EXPERT_EPOCH.size:
                    raise RuntimeError("DeepSeek ranks received an incomplete live expert history")
                active_epoch, = _EXPERT_EPOCH.unpack_from(status, 1)
                if active_epoch < 0:
                    raise RuntimeError("DeepSeek expert history contains an invalid active epoch")
                active_placement = decode_placement(status[1 + _EXPERT_EPOCH.size:], checkpoint=checkpoint,
                                                    layers=g.layers, experts=g.experts, etp=etp,
                                                    source="DeepSeek live expert history on rank 0")
            # Every layer loads a route map, canonical slots included: captures read the maps in place, so a live
            # placement rewrites them instead of recapturing (``LiveExpertPlacement._apply_prepared``).
            placement_options.update(expert_placement=active_placement, canonical_maps=True)
        # The persisted KV image's identity (kv_persist) names the checkpoint (every shard and the Engram file), not
        # the expert placement: KV computed under another placement differs only by reduction order, so prefixes
        # survive placement changes.
        if bind_files:
            self._kv_checkpoint = checkpoint
        else:
            from .expert_placement import placement_identity
            self._kv_checkpoint = placement_identity(shards.placement_files(), raw)
        self._kv_dspark = draft_root is not None
        layers = range(min(smoke, g.layers)) if smoke > 0 else None
        self.engram = None
        mapping = None
        if layers is None or len(layers) > min(g.engram_layers):
            # The Engram mapping (page tables, ordered registrations: host and driver work, no device memory) runs on
            # its own thread while this one loads the weights; the forward first reads it in _warm, after the join.
            # The page-table populate (and, from a cold page cache, the file reads) overlap the load; the driver
            # serializes the registration itself with the load's CUDA calls (start/diag loadprof: W.load alone 8-10 s,
            # 20-28 s beside a 7-16 s registration).
            from concurrent.futures import ThreadPoolExecutor
            rows = W.engram_split(shards, g)
            engram_path, engram_offset = shards.engram.path, shards.engram.offset

            def map_engram(open_fd=None):
                with clock.phase("engram") as note:
                    options = {} if open_fd is None else {"open_fd": open_fd}
                    e = HostEngram(engram_path, engram_offset, rows, rank, self.comm.store, **options)
                    if startup is not None:
                        startup.engram = e
                    note[0] = f"fill {e.fill_seconds:.1f} wait {e.wait_seconds:.1f} register {e.register_seconds:.1f}"
                return e
            if startup is None:
                mapping = ThreadPoolExecutor(1, thread_name_prefix="ds41-engram")
                engram = mapping.submit(map_engram)
                mapping.shutdown(wait=False)
            else:
                engram = startup.map_engram(shards.duplicate_file(engram_path), map_engram)
        if layers is not None:
            print(f"[providerone] rank {rank}: DEVELOPMENT SMOKE: {len(layers)} of {g.layers} layers loaded", flush=True)
        prebuild.wait()
        with clock.phase("weights"):
            # The balancer's history says which experts are worth a second copy.
            if etp == W.ETP and expert_balance_state is not None:
                placement_options["expert_copies"] = expert_copies.choose(self, active_placement)
            self.w = W.load(shards, g, rank, device, layers=layers, expert_tensor_parallel_size=etp, **placement_options)
            torch.cuda.synchronize()
        if mapping is not None or (startup is not None and startup.mapper is not None):
            self.engram = engram.result()
            if startup is not None:
                startup.retire_mapper()
            print(f"[providerone] rank {rank}: Engram table mapped and registered in {self.engram.seconds:.0f} s", flush=True)
        if bind_files:
            shards.verify_placement_files()
        shards.close()
        if startup is not None:
            startup.shards = None
        # Image input (--vision): the vision router bias and a TP8 part of the mmproj tower on every rank (each rank
        # reads only its part). Every rank encodes in step (``_tower``), so each ends with the same span and a prompt
        # chunk's image rows need no broadcast. Loaded before the KV pool is sized, so the pool pays for it; the pool
        # is sized by the smallest rank, which with the tower split is every rank's 1/8.
        self.tower = self.vision = None
        self.bias_vl = None
        self.tower_states, self.tower_spans = {}, {}     # handle -> paused encode / finished span (every rank)
        if vision:
            from . import vision as V
            V.check_config(raw)
            mmproj, bias_file = raw.get("mmproj_file"), raw.get("vision_bias_file")
            if not mmproj or not bias_file:
                raise ValueError("--vision needs config.json mmproj_file (the deepseek41v mmproj GGUF) and "
                                 "vision_bias_file (exp_probs_b_vl.f32, 40 x 384 F32)")
            table, digest = V.read_bias_vl(resolve(bias_file))
            if table.shape[0] != g.layers:
                raise ValueError(f"the vision router bias has {table.shape[0]} layers; the model has {g.layers}")
            self.bias_vl = torch.from_numpy(table).to(device)
            mmproj = resolve(mmproj).resolve(strict=True)

            def stamp():
                st = mmproj.stat()
                return struct.pack("<QQQqq", st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

            # TP shards must use the same stable local checkpoint incarnation. The deployment keeps its files
            # immutable while loading. Check for ordinary path/file changes across the inventory and data reads.
            before = stamp()
            tensors = V.read_mmproj(mmproj, rank, tp)
            if stamp() != before:
                raise ValueError("the DeepSeek-V4.1 mmproj changed during startup")
            fingerprint = torch.tensor(list(before + bytes.fromhex(digest)), dtype=torch.uint8, device=device)
            fingerprints = torch.empty((tp, fingerprint.numel()), dtype=torch.uint8, device=device)
            self.comm.all_gather(fingerprint, fingerprints)
            if not bool((fingerprints == fingerprint).all()):
                raise ValueError("the DeepSeek-V4.1 ranks loaded different vision checkpoints")
            self.tower = V.VisionTower(tensors, device, rank=rank, world=tp, comm=self.coll)
            del tensors
            if rank == 0:
                self.vision = V.Frontend(context_window=self.context, allow_urls=vision_urls)
                print(f"[providerone] DeepSeek-V4.1 SM70: vision tower TP{tp}, {self.tower.nbytes() / 2**30:.3f} GiB "
                      f"per rank (FP16 GEMMs, FP32 residual, feature gathers); vision router bias "
                      f"sha256 {'matches' if digest == V.BIAS_VL_SHA256 else 'DIFFERS from'} upstream's", flush=True)
        # The embedding model and the reranker (--embedding-model, --rerank-model): a TP8 part on every rank, before the KV
        # pool is sized, as the tower's. Their working memory is the prompt reserve's, checked at warm-up.
        self.companions = self.companion_work = None
        if companions is not None:
            from providerone.companions.worker import Companions

            with clock.phase("companions"):
                self.companions = Companions(companions, rank=rank, world=tp, device=device,
                                             reduce=self.coll.sum_parts,
                                             broadcast=lambda tensor: self.comm.broadcast(tensor, 0))
        with clock.phase("barrier"):
            self._barrier()
        if self.companions is not None:         # after the barrier: a sum's kernels would spin until the last rank has loaded
            with clock.phase("companion-graphs"):
                self.companions.record()
        # The host tier's capacity (on by default: ``default_host_bytes``); a serving engine pins all of it at startup,
        # after the KV pool and any persisted image's restore (the host-pin phase below). --prefix-host-shared: one
        # copy of the tier every rank maps (host_arena.HostArena(shared=...)); the requested bytes are that copy's.
        if prefix_host_bytes is None:
            prefix_host_bytes = default_host_bytes(0 if self.engram is None else self.engram.size)
        slab = HostSlab(self.comm, tp, prefix_host_bytes,
                        required_per_rank=2 << 30 if experiment else None,
                        shared=(rank, self._gather_ints) if prefix_host_shared else None)
        from providerone.cuda.sm70 import ds41_lattice_moe
        from .target import scratch_bytes
        with clock.phase("expert-check"):
            # The prompt's scratch exists before the KV pool is sized, so it does not come out of RESERVE.
            scratch = torch.empty(scratch_bytes(MAX_TOKENS), dtype=torch.uint8, device=device)
            # The prompt's expert GEMMs decode the loaded GGUF fields; validate them once.
            ds41_lattice_moe.check_banks(
                gate_up=[(ly.exp_gate, ly.exp_up, ly.gate_up_type) for ly in self.w.layers],
                down=[(ly.exp_down, ly.down_type, ly.down_left, g.moe_inter // etp) for ly in self.w.layers])
        draft_weights = None
        if draft_root is not None:
            from .dspark_fused import Weights as PackedDraft
            from .dspark_weights import load_ft

            with clock.phase("dspark-weights"):
                # The drafter keeps its own ETP4 placement; target ETP changes no TP head or tap ownership.
                draft_weights = load_ft(draft_root, g, rank=rank, world=tp, vocab_first=self.w.embed_first,
                                        device=device)
                draft_weights.packed = PackedDraft(draft_weights, self.w.dense_scratch)
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        # Sample after both optional model companions are resident. Tower warm-up uses the prompt reserve, and so does the code
        # that loads at first use: what the embedding model and the reranker have loaded of it already is the reserve's too.
        free = torch.cuda.mem_get_info()[0] + (self.companions.loaded_bytes if self.companions is not None else 0)
        sizing_inputs = []
        if full_windows_auto:
            sizing_inputs = [self.context, slots, -1 if guaranteed_windows is None else guaranteed_windows]
        mine = torch.tensor([free, *sizing_inputs], dtype=torch.int64, device=device)
        every = torch.empty(tp * mine.numel(), dtype=torch.int64, device=device)
        self.comm.all_gather(mine, every)
        from .target import BLOCK, window_ring_bytes
        from .kernels.mu_packed import PackedLayout
        layout = PackedLayout({l: g.compress_ratios[l] for l in g.kv_sources}, BLOCK, rotorquant=rotorquant)
        page_bytes = layout.page_bytes
        ring_bytes_per_slot = g.layers * window_ring_bytes(rotorquant)
        # The decode graphs are captured after the KV pool exists, so their memory comes out of the free memory too
        # (GRAPH_BYTES + GRAPH_EACH_BYTES[etp] per captured key; see their measurements).
        compact_128k = compact_profile and slab.per_rank == 2 << 30
        graph_bytes = GRAPH_BYTES + GRAPH_EACH_BYTES[etp] * len(graph_keys) if capture else 0
        prompt_reserve = RESERVE[etp]
        funding = None
        draft_budget = {}
        c2_sources = sum(g.compress_ratios[layer] == 2 for layer in g.kv_sources)
        if draft_weights is not None:
            from .dspark_weights import RING, STAGES
            from .kernels.kv_pack import WINDOW_ROW
            from .speculation import MAX_ROWS, Speculation

            def draft_state(physical_slots):
                ring = physical_slots * STAGES * RING * g.head_dim * 2
                return ring + Speculation.state_bytes(physical_slots - 1, g.layers, c2_sources, WINDOW_ROW,
                                                      max(MAX_ROWS, *(depth + 1 for _, depth, *_ in draft_shapes)))

            draft_budget = dict(draft_state_bytes=draft_state,      # no vector is wider than the funded lanes
                                draft_graph_bytes=lambda lanes: draft_graph_bytes(draft_shapes[:lanes], self.context, etp))
        if full_windows_auto:
            from . import ab    # experiment only: the variants' ordinary captures
            from .prefix import full_window_plan

            records = every.view(tp, mine.numel()).tolist()
            if any(row[1:] != sizing_inputs for row in records):
                raise ValueError("DeepSeek-V4.1 ranks must agree on full-window sizing inputs")
            funding = full_window_plan(min(row[0] for row in records), self.context, slots, None,
                                       layout, ring_bytes_per_slot, c2_sources,
                                       prompt_reserve=prompt_reserve, graph_fixed=GRAPH_BYTES + ab.batch_bytes(),
                                       graph_each=GRAPH_EACH_BYTES[etp],
                                       windows=guaranteed_windows, **draft_budget)
            slots, keep_slots = funding["funded_lanes"], funding["keep_slots"]
            self.streams, self.keep_slots = slots, keep_slots
            graph_keys, graph_bytes, pages = funding["graph_keys"], funding["graph_allowance_bytes"], funding["pool_pages"]
        else:
            if etp == W.ETP and h64_text:
                prompt_reserve = H64_TEXT_RESERVE
                if compact_128k:
                    graph_bytes = H64_128K_GRAPH_BYTES
            ring_bytes = (slots + keep_slots + 1) * ring_bytes_per_slot
            pages = max(1, (int(every.min()) - prompt_reserve - graph_bytes - ring_bytes) // page_bytes)
        self.slots = slots + keep_slots + 1          # streams, kept chains, the scratch slot
        target_started = time.perf_counter()
        self.target = Target(self.w, self.coll, slots=self.slots, pages=pages, max_tokens=MAX_TOKENS,
                             context=self.context, engram=self.engram, device=device, scratch=scratch,
                             bias_vl=self.bias_vl, rope=rope, layout=layout, fp32_sp=sp_fp32)
        if self.expert_observer is not None:
            self.target.expert_usage = self.expert_observer.usage
        clock.add("target", target_started, time.perf_counter() - target_started)
        self.image_features = None          # every rank: the next F_IMAGE step's image rows [n, 5120] FP16
        self.units = self.target.units      # pause points of a prompt forward (attention, experts per layer)
        from .prefix import SlotState
        self.prefix = SlotState(self.target, rank=rank, shared=prefix_host_shared)
        if funding is not None:
            pool = self.target.pool
            if (pool.cache.nbytes != pages * page_bytes
                    or sum(ring.nbytes for ring in pool.rings) != funding["ring_bytes"]
                    or self.prefix.pages != funding["snapshot_pages_each"]
                    or self.prefix.raw != funding["snapshot_raw_bytes"]
                    or sum(part.nbytes for part in self.prefix._parts(0)) != self.prefix.raw):
                raise RuntimeError("DeepSeek-V4.1 actual KV rings or snapshot layout differs from the full-window plan")
        self.layout = self.target.pool.layout
        self.token_bytes = self.layout.bytes_per_token
        self.snap_bytes = self.prefix.snap_bytes
        self.budget = pages * page_bytes            # the prefix owner's ledger: slot pages and snapshot pages
        # Prompt chunks split at most prompt_rows apart and at the prompt's wanted message points
        # (prefix.chunk_splits), independent of load; the message points among them and every POINT_ROWS rows keep a
        # prefix point (PrefixOwner._stops).
        self.prompt_rows = MAX_TOKENS
        self.parts = {}                     # slot -> its paused prompt forward (state, logits rows), same on all ranks
        self.layer_marks = None             # rank 0: per-unit CUDA events of the prompt forward being timed
        from providerone.cuda.device_sampling import DeviceSampler
        from .dspark_graph import Readback
        from .graphs import DecodeGraphs, SlotPages
        self.sampler = DeviceSampler(self.comm, rank=rank, world=tp, shard=self.vocab // tp, device=device)
        # rank 0: keyed draws of complete rows (first tokens, masked or penalized rows, eager rounds)
        self.full_sampler = DeviceSampler(None, rank=0, world=1, shard=self.vocab, device=device) if rank == 0 else None
        self.readback = Readback(device) if rank == 0 else None
        self.slot_pages = SlotPages(self.slots, -(-self.target.hash_state.max_context // BLOCK), device)
        self.graphs = None
        self.graph_measured_bytes = self.startup_spare_bytes = self.draft_graph_measured_bytes = None
        self._warm()
        self.host_per_rank, self.host_slab = slab.finish()
        if prefix_host_shared and not self.host_per_rank:
            raise ValueError("--prefix-host-shared needs the host prefix tier (its default size is 0 here)")
        self.prefix.slab = self.host_slab
        self.prefix.gather = self._gather_ints
        self.kv_restored = None
        self._kv_persist = None
        if kv_persist_dir is not None:
            # Before any graph capture: restoring pins arena chunks (no pinned allocation during a capture).
            from providerone.cuda.kv_persist import restore

            from .prefix import open_persist
            if not self.host_per_rank or not serve:
                raise ValueError("--kv-persist-dir requires serving with the host prefix tier (--prefix-host-bytes)")
            limit = self.host_per_rank if kv_persist_max_bytes is None else min(kv_persist_max_bytes, self.host_per_rank)
            self._kv_persist = self.prefix.persist = open_persist(kv_persist_dir, self._kv_identity(), rank, tp, limit,
                                                                  shared=prefix_host_shared)
            with clock.phase("kv-restore"):
                self.kv_restored = restore(self._kv_persist, self.host_slab,
                                           (self.prefix.host_layout, self.prefix.host_extents), self._gather_ints,
                                           self.prefix.decode_tables)
        refused = False
        if serve and self.host_slab is not None:
            # The rest of the arena, every rank alike, before any graph capture: pinning lazily while serving (inline
            # on the scheduler thread, every rank at once) froze all serving for 2.5-44 s on one 1 GiB/rank chunk
            # on 8x V100. A refused pin lowers every rank's capacity to what is pinned (prefix.SlotState.hpin);
            # the rank-0 tier is built later from host_per_rank.
            with clock.phase("host-pin") as note:
                refused = not self.prefix.hpin()
                self.host_per_rank = self.host_slab.cap
                note[0] = f"{len(self.host_slab.chunks)} chunks, {self.host_per_rank >> 20} MiB"
        if rank == 0:
            pinned = ("off" if self.host_slab is None else "not pinned: not serving" if not serve else
                      f"{len(self.host_slab.chunks)} chunks pinned at startup")
            per = " (one copy every rank maps)" if prefix_host_shared else "/rank"
            print(f"[providerone] DeepSeek-V4.1 SM70: host prefix tier {self.host_per_rank >> 20} MiB{per} ({pinned})",
                  flush=True)
            if refused:
                print(f"[providerone] DeepSeek-V4.1 SM70: WARNING: pinning a host prefix chunk failed on a rank; the "
                      f"host prefix tier is {self.host_per_rank >> 20} MiB{per} of the "
                      f"{slab.per_rank >> 20} MiB{per} requested", flush=True)
            if slab.shortfall():
                print(f"[providerone] DeepSeek-V4.1 SM70: WARNING: the host prefix tier's agreed size is "
                      f"{slab.per_rank >> 20} MiB{per}, {slab.shortfall() >> 20} MiB{per} below the requested "
                      f"{slab.requested_per_rank >> 20} MiB{per} (the smallest rank's share)", flush=True)
        # Decode forwards replay startup CUDA graphs (every rank, same order, no control frames; never lazily).
        # The Engram lookup trace (rank 0) reads ids on the host every forward, so tracing keeps the eager decode;
        # every rank decides from the same environment (all ranks capture, or none).
        if capture:
            free_before = torch.cuda.mem_get_info()[0]
            with clock.phase("graphs") as note:
                self.draft_rows = draft_weights is not None
                self.graphs = DecodeGraphs(self, slots)
                note[0] = f"{len(self.graphs.keys)}, warm-up runs {self.graphs.warm_seconds:.1f}"
            # Measured, for sizing the allowances from evidence (/stats kv.memory): the device memory the capture
            # took (torch pool and graph/NCCL resources outside it).
            self.graph_measured_bytes = free_before - torch.cuda.mem_get_info()[0]
            # The reserve checks count torch's whole cache, graph pools' free blocks included (prompt forwards cannot
            # take those: startup_spare_bytes below counts only what they can).
            spare = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if self.graphs.bytes > graph_bytes or spare < prompt_reserve:
                raise RuntimeError(f"DeepSeek-V4.1 SM70 rank {rank}: decode graphs took {self.graphs.bytes >> 20} MiB "
                                   f"(sized {graph_bytes >> 20} MiB); {spare >> 20} MiB left for prompt transients, "
                                   f"{prompt_reserve >> 20} MiB required")
            if funding is not None:
                if self.graphs.keys != graph_keys:
                    raise RuntimeError("DeepSeek-V4.1 actual graph catalogue differs from the full-window plan")
                self.capacity_plan = funding
        elif rank == 0:
            print("[providerone] DeepSeek-V4.1 SM70: eager decode (" +
                  ("graphs disabled)" if not graphs else "PROVIDERONE_DS41_ENGRAM_TRACE set)"), flush=True)
        if draft_weights is not None:
            from .dspark_serving import block_rejection, prepare_verifier

            self.draft_rejection = block_rejection()

            self._draft_graph_budget = funding["draft_graph_allowance_bytes"]
            with clock.phase("dspark-capture"):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                before = torch.cuda.mem_get_info()[0]
                self._draft_verify = prepare_verifier(self, draft_weights, draft_shapes[:slots])
                spec = self._draft_verify.shape.spec
                state = self._draft_verify.head.ring.nbytes + spec.nbytes
                if state != funding["draft_state_bytes"]:
                    raise RuntimeError("DeepSeek DSpark state differs from the full-window plan")
                self._capture_draft_graphs(prompt_reserve, before, state)
            self.depth = self._draft_verify.depth
        if capture:
            # After the last startup capture: the room every rank leaves prompt transients, at its smallest (one
            # collective; the capture decision is the same on every rank).
            self.startup_spare_bytes = min(row[0] for row in self._gather_ints([prompt_room_bytes()]))
        with clock.phase("full-chunks"):
            self._warm_full_chunks()
        if expert_balance_live:
            from .expert_live import LiveExpertPlacement

            self.expert_live = LiveExpertPlacement(self, epoch=active_epoch, placement=active_placement,
                                                   operation=OP_EXPERT_PLACEMENT)
            self._expert_graph_keys = tuple(self.graphs.keys) if self.graphs is not None else None
            self._expert_graph_bytes = graph_bytes
            self._expert_prompt_reserve = prompt_reserve
        with clock.phase("pipes"):
            self.pipes = ControlPipes(self.comm.store, rank, tp, timeout_s=PIPE_TIMEOUT)
        if rank == 0 and sorted(self.pipes.piped()) != list(range(1, tp)):
            raise RuntimeError("DeepSeek-V4.1 SM70 requires all eight ranks on one host (control pipes)")
        self.load_seconds = time.perf_counter() - started
        self.pages = pages
        self.page_bytes = page_bytes
        self.decoder = self.scheduler = None
        self._closed = False
        if rank == 0:
            print(f"[providerone] DeepSeek-V4.1 SM70: routed experts ETP{etp} x EP{tp // etp}", flush=True)
            if self.graphs is not None:
                print(f"[providerone] DeepSeek-V4.1 SM70: decode graphs for batches {list(self.graphs.sizes)} "
                      f"(index classes {self.graphs.classes[self.graphs.sizes[-1]]}; {len(self.graphs.keys)} graphs) "
                      f"captured in {self.graphs.seconds:.1f} s, {self.graphs.bytes / 2**20:.0f} MiB", flush=True)
            engram = ("not mapped (development smoke)" if self.engram is None else
                      f"{self.engram.size / 2**30:.1f} GiB in {self.engram.seconds:.0f} s, host RAM only: VRAM residency "
                      f"{self.engram.device_bytes} B")
            print(f"[providerone] DeepSeek-V4.1 SM70: loaded in {self.load_seconds:.0f} s (Engram table {engram} + per-step working buffer "
                  f"{self.target.engram_rows.numel() * 2 / 2**20:.1f} MiB; prompt rows in the prompt scratch); "
                  f"KV pool {pages} pages of "
                  f"{page_bytes} B ({pages * 64} tokens), {slots} streams", flush=True)
        if rank == 0 and serve:
            # The V4.1 encoder's message boundaries of a prompt's ids (kept-point and chunk-split candidates).
            from providerone.token_metadata import load_tokenizer
            from ..prompts_v41 import message_points, rerendered_header
            # after "loaded": the decoder's prefix owner loads the restored host tier's entries here (rank 0 only)
            with clock.phase("decoder"):
                token_id = load_tokenizer(model_dir).token_to_id
                self.points, self.rerendered = message_points(token_id), rerendered_header(token_id)
                if draft_bypass_width is not None:
                    self.decoder = LoadAdaptiveDraftDecoder(self, *draft_bypass_width)
                    rows = ",".join("/".join(map(str, (*(menu[0] if menu else ()), most)))
                                    for _, _, most, menu in draft_shapes[:slots])
                    print(f"[providerone] DeepSeek-V4.1 SM70: DSpark verify rows {rows}, up to {self.depth} drafts a stream; "
                          f"ordinary rounds at admitted width {draft_bypass_width[0]} or higher "
                          f"({draft_bypass_width[1]} while a prompt fills)", flush=True)
                else:
                    self.decoder = FixedDraftDecoder(self) if self._draft_verify is not None else Decoder(self)
        print(clock.line(), flush=True)
        if rank == 0 and serve:
            from providerone.cuda.scheduler import Scheduler
            # Requests beyond --parallel wait in the scheduler's queue; --queue-timeout-s bounds that wait (503 after).
            options = {}
            if self.expert_live is not None:
                from threading import Lock

                self._expert_proposal_lock = Lock()
                self._expert_proposal = None
                self._expert_refused = None
                self._expert_held_at = None             # when the pending proposal began holding admissions
                self._expert_events = {"proposed": 0, "committed": 0, "refused": 0, "superseded": 0,
                                       "startup_committed": self._expert_startup_commits}
                options["worker_maintenance"] = self._expert_maintenance
                self.expert_observer.publish_live = self._publish_expert_proposal
            self.scheduler = Scheduler(self.decoder, max_streams=slots, queue_timeout_s=queue_timeout_s, **options)
            if self.companions is not None:
                from providerone.companions.worker import Work, over_pipes

                self.companion_work = self.scheduler.companions = Work(
                    self.companions, over_pipes(self.companions, self.pipes, _HEAD, OP_COMPANION),
                    share=companions.share, wake=self.scheduler.waiting.wake)
                self.decoder.companion_ms = self.companion_work.slice_ms
            try:
                self.scheduler.start()
            except BaseException as primary:
                if startup is None:
                    try:
                        self.scheduler.close()
                    except BaseException as cleanup:
                        raise primary from cleanup
                raise
            if self.expert_observer is not None:
                self.expert_observer.active = True

    def _warm(self):
        """Startup, every rank, no control frames: build the native extensions and compile the forward's Triton
        kernels on slot 0 (a prompt chunk past the grouped-experts and prefill-indexer thresholds, then one decode
        row), so the first request builds nothing. Slot 0 is reset by its next attach.

        The Decoder's first per-unit cost sample is timed on a second identical chunk: the first one's units carry
        the process's first-use host stalls (kernel loads and compiles, library handles, allocator growth; seconds
        on layer 0's units), and that sample stays the small cost anchor, so a chunk planned from it ran unit 0 and
        unit 1 alone and then, its measured progress scaled by those inflated predictions, every other unit in one
        group (``Decoder._stop``): a whole 4096-row chunk between two decode rounds."""
        import torch
        from providerone.cuda.sm70 import (ds41_gate, ds41_hc, ds41_hc_prompt, ds41_hc_quarter, ds41_index_scan,
                                          ds41_index_scores, ds41_lattice_moe, ds41_pool_scores, ds41_route,
                                          ds41_sparse_attention, onecat_ds41)
        from .kernels.attention_ops import warm_rank_in_blocks
        from .target import DECODE_MAX
        clock = self.timeline
        with clock.phase("warm-ext"):
            ds41_gate.prepare()
            ds41_hc.prepare()
            ds41_hc_prompt.prepare()
            ds41_hc_quarter.prepare()
            ds41_index_scan.prepare()
            ds41_index_scores.prepare()
            ds41_lattice_moe.prepare()
            ds41_pool_scores.prepare()
            ds41_route.prepare()
            ds41_sparse_attention.prepare()
            onecat_ds41.prepare()
        warm_started = time.perf_counter()
        rows = max(ds41_lattice_moe.MIN_TOKENS, DECODE_MAX + 1) * 2
        with torch.inference_mode():
            warm_rank_in_blocks(self.target.device)
            self._attach(0, rows + 1)
            self._step([(0, 0, rows)], [self.geometry.bos] * rows, [rows - 1])
            self._attach(0, rows + 1)
            self.layer_marks = [] if self.rank == 0 else None
            self._step([(0, 0, rows)], [self.geometry.bos] * rows, [rows - 1])
            if self.rank == 0:          # the Decoder's first per-unit prompt cost sample (ms at ``rows`` rows)
                torch.cuda.synchronize()
                (_, events), = self.layer_marks
                self.warm_unit_ms = (rows, [events[j - 1].elapsed_time(events[j]) for j in range(1, len(events))])
            self.layer_marks = None
            self._step([(0, rows, 1)], [self.geometry.bos], [0])
            self._detach(0)
            self._warm_draws()
            if self.tower is not None:
                self._warm_tower()
            if self.companions is not None:
                # Between slices they keep up to about 200 MiB beside a prompt's transient, whose worst case leaves about
                # 1 GiB free (RESERVE). Beside a slice lie the paused prompt chunks: at most PAUSED_MAX of about 80 MiB.
                peak = self.companions.warm()
                if self.rank == 0:
                    print(f"[providerone] DeepSeek-V4.1 SM70: {self.companions.summary(peak)}", flush=True)
                if peak > RESERVE[self.expert_tensor_parallel_size]:
                    raise RuntimeError("the embedding and rerank models' working memory exceeds the prompt reserve")
        torch.cuda.synchronize()
        clock.add("warm-forward", warm_started, time.perf_counter() - warm_started)

    def _warm_full_chunks(self):
        """Every rank, at startup: the largest prompt chunk, at a prompt's start and behind another one. The first ones load
        kernels and map up to 1.5 GiB of working memory, which stopped the replies beside the first long prompt for 0.4 to
        0.7 s. After the last capture, which gives unused memory back to the device; from here on it stays mapped."""
        import torch

        rows = min(self.prompt_rows, self.context // 2)
        with torch.inference_mode():
            self._attach(0, 2 * rows)
            for first in (0, rows):
                self._step([(0, first, rows)], [self.geometry.bos] * rows, [rows - 1])
            self._detach(0)
        torch.cuda.synchronize()

    def _warm_tower(self):
        """Every rank warms the tower at the supported patch-count bound through the full serving path.

        The Decoder scales rank 0's largest observed block cost by patch count for smaller frames.
        """
        import numpy as np
        import torch
        from . import vision as V
        height, width = V.MAX_PATCH_GRID
        patches = height * width
        frame = V.ImageFrame(np.zeros((patches, 3, V.PATCH, V.PATCH), np.uint8), height, width, "warm")
        free = torch.cuda.mem_get_info()[0]
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(V.LAYERS + 1)]
        self._tower(T_BEGIN, -1, height, width, (), V.pinned_patches(frame) if self.rank == 0 else None)
        events[0].record()
        for b in range(V.LAYERS):
            self._tower(T_RUN, -1, b + 1)
            events[b + 1].record()
        self._tower(T_SPAN, -1)
        self._tower(T_STAGE, 0, 0, 0, [-1, 0, frame.tokens, 1])
        span, self.image_features = self.image_features, None
        torch.cuda.synchronize()
        if span.shape != (frame.tokens, V.OUT_DIM) or not bool(torch.isfinite(span).all()) or self.tower_spans:
            raise RuntimeError("DeepSeek-V4.1 vision tower warm-up produced an invalid span")
        self.tower_patches = patches
        ms = [events[b].elapsed_time(events[b + 1]) for b in range(V.LAYERS)]
        self.tower_block_ms = max(ms)
        peak = torch.cuda.max_memory_allocated() - before
        del span
        print(f"[providerone] DeepSeek-V4.1 SM70: vision tower warm ({frame.tokens}-token image): rank {self.rank}, "
              f"blocks {sum(ms):.0f} ms ({self.tower_block_ms:.1f} ms max), "
              f"transient peak {peak >> 20} MiB of {free >> 20} MiB free", flush=True)
        if peak > RESERVE[self.expert_tensor_parallel_size]:
            raise RuntimeError("the DeepSeek-V4.1 vision tower's transients exceed the prompt reserve")

    def _tower(self, kind, handle, x=0, y=0, ids=(), pixels=None):
        """One vision tower operation on this rank's TP part (every rank, same order: the collectives pair up).
        T_BEGIN: encode ``handle`` of an x * y patch grid; rank 0's uint8 ``pixels`` (pinned CPU) are broadcast
        from GPU 0 to every rank. T_RUN: its blocks up to x. T_SPAN: finish it into its span. T_STAGE: ``ids`` =
        (handle, first, end, release) quadruples: the next F_IMAGE step's rows are those span rows in order;
        released spans are dropped. T_FREE: drop the encodes and spans of handles ``ids``."""
        import torch
        from .vision import PATCH
        if kind == T_BEGIN:
            if handle in self.tower_states or handle in self.tower_spans:
                raise RuntimeError(f"vision encode {handle} already exists")
            device = self.target.device
            if self.rank == 0:
                patches = pixels.to(device, non_blocking=True)
            else:
                patches = torch.empty((x * y, 3, PATCH, PATCH), dtype=torch.uint8, device=device)
            self.comm.broadcast(patches, 0)
            self.tower_states[handle] = self.tower.begin(patches, x, y)
        elif kind == T_RUN:
            self.tower.run(self.tower_states[handle], x)
        elif kind == T_SPAN:
            self.tower_spans[handle] = self.tower.span(self.tower_states.pop(handle))
        elif kind == T_STAGE:
            rows = []
            for i in range(0, len(ids), 4):
                h, first, end, release = ids[i:i + 4]
                rows.append(self.tower_spans[h][first:end])
                if release:
                    del self.tower_spans[h]
            self.image_features = torch.cat(rows).contiguous()
        elif kind == T_FREE:
            for h in ids:
                self.tower_states.pop(h, None)
                self.tower_spans.pop(h, None)
        else:
            raise RuntimeError(f"unknown DeepSeek-V4.1 vision tower operation {kind}")

    def _barrier(self):
        import torch
        x = torch.zeros(1, dtype=torch.int64, device="cuda")
        y = torch.empty(self.world, dtype=torch.int64, device="cuda")
        self.comm.all_gather(x, y)
        torch.cuda.synchronize()

    # ---------------------------------------------------------------------------------------- operations
    def _attach(self, slot, tokens):
        self.target.pool.detach(slot)
        self.slot_pages.set(slot, self.target.pool.attach(slot, tokens))
        self.target.reset_slot(slot)
        if self._draft_verify is not None:
            self._draft_verify.head.reset_slot(slot)

    def _detach(self, slot):
        self.target.pool.detach(slot)
        self.slot_pages.set(slot, ())

    def free_device_bytes(self) -> int:
        """Free device memory now (cudaMemGetInfo: a host query, no device synchronization)."""
        import torch
        return torch.cuda.mem_get_info()[0]

    def slot_bytes(self, capacity: int) -> int:
        """Ledger bytes of a slot holding ``capacity`` positions: its pages."""
        return -(-capacity // 64) * self.page_bytes

    def _step(self, entries, ids, logits_rows, stop=0, tap_from=None, sample=None, after=None):
        """entries: [(slot, start, count)] in row order; ids: the tokens; logits_rows: token rows to score (with
        ``F_SCORE``: each row's next token). Returns rank 0's full-vocabulary FP32 logits [len(logits_rows), vocab]
        (None elsewhere). With 0 < ``stop`` < units the forward pauses after unit ``stop`` (``Target.layers``:
        attention and experts of each layer; ``_layers`` continues it) and returns None; the pause changes no kernel
        or row. One row per entry, every row's logits returned, no ``F_SCORE`` and ``stop`` 0 (a decode batch, or a
        one-token prompt chunk) replays the batch's startup graph; ``stop`` = units runs the same forward eagerly.
        ``tap_from``: a prompt chunk's first row for the drafter. ``after``: its rows until the next position the slot's
        state must serve (``Target.begin``; None: unknown, every row runs every layer)."""
        flags, stop = stop & ~0xFFFF, stop & 0xFFFF
        import torch
        from .target import Step, DECODE_MAX
        if tap_from is not None:
            from .dspark_head import WINDOW

            if (self._draft_verify is None or len(entries) != 1
                    or entries[0][2] != len(ids) or not 0 <= tap_from < len(ids)
                    or len(ids) - tap_from > WINDOW or flags & (F_SCORE | F_COMPACT | F_FULL | F_AHEAD)):
                # Image chunks qualify: their span rows enter the layers with the tower features and are tapped
                # at layers 37-39 like text rows.
                raise ValueError("DeepSeek DSpark taps require an eager prompt tail")
        device = self.target.device
        pool = self.target.pool
        positions, token_req, qsl = [], [], [0]
        for slot, start, count in entries:
            if start + count > len(pool.owned.get(slot, ())) * 64:
                raise RuntimeError(f"slot {slot}: positions up to {start + count} exceed its KV pages")
        observer = self.expert_observer
        expert_sample = (flags >> EXPERT_SAMPLE_SHIFT) & 3 if observer is not None else 0
        retain_routed = bool(flags & F_W576_FP32)
        if retain_routed and (not self._experimental_w576_fp32 or flags & (F_SCORE | F_IMAGE)
                              or flags & F_LAST and not flags & F_COMPACT):         # with F_COMPACT: F_DRAFT_ROWS
            raise ValueError("experimental W576 FP32 is only for continuation frames")
        # A scored chunk's logits_rows are tokens, not rows: a one-row chunk scored against token 0 is not a
        # decode row (the graph returns no prompt scores).
        if (tap_from is None and stop == 0 and not flags & (F_IMAGE | F_SCORE) and self.graphs is not None
                and len(entries) <= self.graphs.sizes[-1]
                and all(count == 1 for _, _, count in entries) and list(logits_rows) == list(range(len(entries)))):
            compact = bool(flags & F_COMPACT)
            return self.graphs.run(entries, ids, compact, full=not compact or bool(flags & F_FULL),
                                   ahead=bool(flags & F_AHEAD), expert_sample=expert_sample, retain_routed=retain_routed,
                                   sample=sample if compact else None, draft_rows=compact and bool(flags & F_DRAFT_ROWS))
        # The experiment applies only to graph continuations. Eager and prompt forwards keep stock arithmetic.
        if retain_routed:
            raise RuntimeError("experimental W576 FP32 continuation must replay a startup graph")
        if flags & F_AHEAD:
            raise RuntimeError("a run-ahead decode round must replay a startup graph")
        for r, (slot, start, count) in enumerate(entries):
            positions.extend(range(start, start + count))
            token_req.extend([r] * count)
            qsl.append(qsl[-1] + count)
        width = max(len(pool.owned[slot]) for slot, _, _ in entries)
        table = [pool.owned[slot] + [0] * (width - len(pool.owned[slot])) for slot, _, _ in entries]
        req_slot = [slot for slot, _, _ in entries] + [self.slots - 1] * 8
        t = lambda v, dt: torch.tensor(v, dtype=dt).to(device, non_blocking=True)
        prefill = [(r, qsl[r], qsl[r + 1], entries[r][1] + entries[r][2] - 1) for r in range(len(entries))
                   if qsl[r + 1] - qsl[r] > DECODE_MAX]
        decode_index = None
        if prefill:
            inside = set()
            for _, s0, s1, _ in prefill:
                inside.update(range(s0, s1))
            rest = [i for i in range(qsl[-1]) if i not in inside]
            decode_index = t(rest, torch.long) if rest else torch.empty(0, dtype=torch.long, device=device)
        image = image_rows = features = None
        if flags & F_IMAGE:          # image rows carry prompt-cache ids >= vocab (``vision.prefix_ids``)
            from .vision import IMAGE_TOKEN_ID, OUT_DIM
            rows_at = [i for i, token in enumerate(ids) if token >= self.vocab]
            if not rows_at:
                raise RuntimeError("an image step without image rows")
            ids = [IMAGE_TOKEN_ID if token >= self.vocab else token for token in ids]
            features, self.image_features = self.image_features, None       # staged by T_STAGE on every rank
            if features is None or features.shape != (len(rows_at), OUT_DIM) or features.dtype != torch.float16:
                raise RuntimeError("the image step's features do not match its image rows")
            image_rows = t(rows_at, torch.long)
            image = torch.zeros(len(ids), dtype=torch.bool, device=device)
            image[image_rows] = True
        step = Step(ids=t(ids, torch.long), positions=t(positions, torch.long),
                    valid=torch.ones(len(ids), dtype=torch.bool, device=device), token_req=t(token_req, torch.int32),
                    qsl=t(qsl, torch.int32), qsl_cpu=qsl, num_reqs=len(entries), req_slot=t(req_slot, torch.int32),
                    block_table=t(table, torch.int32), prefill=prefill, decode_index=decode_index,
                    image=image, image_rows=image_rows, features=features, gap=bool(flags & F_GAP))
        if expert_sample:
            step.expert_sample = observer.eager_flags[expert_sample]
            step.expert_prefill_phase = expert_sample - 1
        state = self.target.begin(step, after if len(ids) > 64 else None)
        if tap_from is not None:
            from .target import DRAFT_TAP_LAYERS

            indices = torch.arange(tap_from, len(ids), dtype=torch.long, device=device)
            taps = torch.empty((len(indices), len(DRAFT_TAP_LAYERS) * self.geometry.hidden), dtype=torch.float16,
                               device=device)
            # (their positions from here: the step of a chunk that leaves rows out keeps only the rest's)
            state["draft_context"] = (entries[0][0], step.positions[tap_from:], indices, taps)
            self._draft_verify.head.note_rows(entries[0][0], entries[0][1] + tap_from, entries[0][1] + len(ids))
        if flags & F_SCORE:                # logits_rows carries each row's next token: score all rows
            rows = (logits_rows, bool(flags & F_LAST))
        else:
            rows = t(logits_rows, torch.long) if logits_rows else None
        marks = self.layer_marks if qsl[-1] > len(entries) else None     # prompt chunks only, never decode rows
        if 0 < stop < self.units:
            (slot, _, _), = entries
            if slot in self.parts:
                raise RuntimeError("a DeepSeek-V4.1 prompt forward began while its slot's last one is paused")
            self.parts[slot] = (state, rows)
            self._advance_layers(state, stop, marks)
            return None
        self._advance_layers(state, self.units, marks)
        return self._end(state, rows)

    def _advance_layers(self, state, stop, marks):
        context = state.get("draft_context") if self._draft_verify is not None else None
        if context is None:
            self.target.layers(state, stop, marks)
            return
        import torch

        slot, positions, indices, taps = context
        self.target.layers_with_draft_taps(state, stop, indices, taps, marks)
        if stop == self.units:
            self._draft_verify.head.insert_context(torch.full_like(positions, slot), taps, positions)

    def _layers(self, stop, slot):
        """Advance ``slot``'s paused prompt forward to unit ``stop`` (< 0: drop it); at the last unit finish it.
        Decode forwards and other prompt forwards may run between its units (other slots; ``Target.begin``)."""
        if stop < 0:
            del self.parts[slot]
            return None
        state, rows = self.parts[slot]
        self._advance_layers(state, stop, self.layer_marks)
        if stop < self.units:
            return None
        del self.parts[slot]
        return self._end(state, rows)

    def _end(self, state, rows):
        import torch
        if isinstance(rows, tuple):                 # F_SCORE: (targets, last)
            targets, last = rows
            local = self.target.end(state, torch.arange(len(targets), device=self.target.device))
            scores = self._score_rows(local, targets)
            if not last:
                return scores
            # the last row's logits as an unscored chunk computes them (a one-row head GEMM), so a scored request
            # and a prefix-cached repeat of an unscored one start their replies from the same bits
            last_row = torch.tensor([len(targets) - 1], dtype=torch.long, device=self.target.device)
            full = self.coll.gather(self.target.end(state, last_row))
            return (scores, full) if self.rank == 0 else None
        local = self.target.end(state, rows)
        if local is None:
            return None
        full = self.coll.gather(local)
        return full if self.rank == 0 else None

    def _score_rows(self, local, targets):
        """Per row: (target log probability, top log probabilities, top ids) merged across the vocabulary shards
        (``tp_rows.score_rows``, the packet the Gemma 4 SM70 provider shares). Scored SCORE_ROWS rows at a time
        (every rank alike: one packet gather per chunk): the per-row results are the same, and the log-sum-exp /
        top-k temporaries of an 8,192-row prompt step stay ~1/4 of the logits' size instead of their full size (the
        worst case's largest prompt transient)."""
        from providerone.cuda.tp_rows import score_rows
        if local.shape[0] <= SCORE_ROWS:
            return score_rows(self.comm, self.rank, self.world, local, targets)
        scores = ([], [], [])
        for start in range(0, local.shape[0], SCORE_ROWS):
            part = score_rows(self.comm, self.rank, self.world, local[start:start + SCORE_ROWS],
                              targets[start:start + SCORE_ROWS])
            for acc, got in zip(scores, part):
                acc.extend(got)
        return scores

    def _run(self, op, a, b, c, d, ids):
        if op == OP_COMPANION:
            return self.companions.run(a, b, c, d, ids)
        verifier = getattr(self, "_draft_verify", None)
        if verifier is not None and verifier.pending is not None and op not in (
                *DRAFT_VECTOR_OPS, OP_DRAFT_COPY):
            raise RuntimeError("DeepSeek DSpark must settle its pending vector before another control operation")
        if op == OP_ATTACH:
            return self._attach(a, b)
        if op == OP_DETACH:
            return self._detach(a)
        if op == OP_STEP:
            n = 3 * a
            entries = [tuple(ids[i:i + 3]) for i in range(0, n, 3)]
            tokens = ids[n:n + b]
            rows = ids[n + b:n + b + c]
            if d & F_PROMPT:
                if len(ids) != n + b + c + 2 or d & F_SAMPLE:
                    raise ValueError("invalid DeepSeek prompt chunk frame")
                tap_from, after = (None if v < 0 else v for v in ids[-2:])
                return self._step(entries, tokens, rows, d & ~F_PROMPT, tap_from, after=after)
            if d & F_SAMPLE:
                from providerone.cuda.device_sampling import WORDS

                if len(ids) != n + b + c + WORDS * a:
                    raise ValueError("invalid DeepSeek sampled decode frame")
                return self._step(entries, tokens, rows, d & ~F_SAMPLE, sample=list(ids[n + b + c:]))
            return self._step(entries, tokens, rows, d)
        if op == OP_LAYERS:
            return self._layers(a, b)
        if op == OP_TOWER:
            return self._tower(a, b, c, d, ids)
        if op == OP_EXPERT_PLACEMENT and self.expert_live is not None:
            receipt = self.expert_live.handle(a, b, c, d, ids)
            if self.rank != 0:
                self.pipes.acknowledge(receipt)
            return receipt
        if op in DRAFT_VECTOR_OPS:
            return self._run_draft_vector(op, a, b, c, d, ids)
        if op == OP_DRAFT_COPY:
            return verifier.stage_copy(a, b, c, ids)
        if op == OP_DRAFT_WINDOW:
            if (verifier is None or a < 1 or len(ids) != 2 * a
                    or any(not 0 <= ids[i] < verifier.shape.scratch or ids[i + 1] < 0 for i in range(0, 2 * a, 2))):
                raise ValueError("invalid DeepSeek DSpark window frame")
            verifier.head.restart_window(list(ids[0::2]), list(ids[1::2]))
            return None
        if op in PREFIX_OPS:
            out = self.prefix.run(op, a, b, c, d, ids)
            if self._draft_verify is not None:
                # A slot that receives another conversation's rows drops its previous occupant's draft window
                # restart, as OP_ATTACH does; otherwise drafts would mask that conversation's ring rows.
                target = {OP_RESTORE: a, OP_COPY: b, OP_HRESTORE: b}.get(op)
                if op == OP_RESTORE and c:
                    # the slot's own chain rewound to the snapshot's position: rows below it stay valid
                    self._draft_verify.head.truncate(a, out)
                elif target is not None:
                    self._draft_verify.head.reset_slot(target)
            if op == OP_GROW:                   # the slot gained pages: the graphs' device page table follows
                self.slot_pages.set(a, self.target.pool.owned[a])
            return out
        raise RuntimeError(f"unknown DeepSeek-V4.1 control operation {op}")

    def _check_draft_vector(self, op, sequence, count, c, d, ids):
        """c: lanes whose full rows rank 0 gathers (a policy only the host draws); d: lanes drawing keyed tokens on the
        device, whose ``device_sampling`` words follow the entries in lane order (verification only; disjoint from c).
        A verify after a pending vector ends with that vector's (slot, count) commits in its frame order. Device-decision
        frames carry c end tokens and, for OP_DRAFT_VERIFY_AHEAD, d = the rows' furthest end (``ahead_shape``);
        OP_DRAFT_MASK's c masks."""
        from providerone.cuda.device_sampling import WORDS

        verifier = getattr(self, "_draft_verify", None)
        width = 3 if op == OP_DRAFT_VERIFY_BATCH else 2
        verify = op == OP_DRAFT_VERIFY_BATCH
        if op in (OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_COMMIT_DEVICE):
            if (verifier is None or verifier.pending is None or count != len(verifier.pending[1])
                    or op == OP_DRAFT_COMMIT_DEVICE and d != 0 or not 0 <= c <= 16 or len(ids) != 2 * count + c):
                raise ValueError("invalid DeepSeek DSpark device-decision frame")
            if op == OP_DRAFT_VERIFY_AHEAD:
                verifier.ahead_shape(d)   # d: the rows' furthest end; rank 0 checks it before sending the frame
            return verifier, width
        if op == OP_DRAFT_MASK:
            if verifier is None or verifier.pending is None or count != len(verifier.pending[1]):
                raise ValueError("invalid DeepSeek DSpark mask frame")
            rows, words = count * verifier.pending_shape.rows, self.vocab // self.world // 32
            if d != 0 or not 1 <= c <= rows or len(ids) != rows + c * words or not all(-1 <= i < c for i in ids[:rows]):
                raise ValueError("invalid DeepSeek DSpark mask frame")
            return verifier, rows
        if (verifier is None or not 1 <= count <= verifier.bucket or sequence < 0
                or (not (0 <= c < (1 << count) and 0 <= d < (1 << count) and not c & d) if verify
                    else c != 0 or d != 0)
                or len(ids) != count * width + (WORDS * d.bit_count() if verify else 0)
                + (2 * len(verifier.pending[1]) if verify and verifier.pending is not None else 0)):
            raise ValueError("invalid DeepSeek DSpark control frame")
        if verify and self.parts:
            # A paused forward owns its activations and the KV/history
            # of these slots. The other slots' verify and commit may run
            # between groups on the same stream, as ordinary decode does.
            # Only the entries' slot fields: the device-sampling words that
            # follow them are not slots (top_p 1.0 puts a 0 in every row).
            if any(ids[i] in self.parts for i in range(0, count * width, width)):
                raise RuntimeError("DeepSeek DSpark verification overlaps a paused prompt slot")
        return verifier, width

    def _run_draft_vector(self, op, sequence, count, c, d, ids):
        from .dspark_graph import VerifyEntry

        verifier, width = self._check_draft_vector(op, sequence, count, c, d, ids)
        if op == OP_DRAFT_MASK:
            return self._redraw_draft_rows(verifier.mask(sequence, ids[:width], ids[width:]), verifier, count)
        rows = tuple(tuple(ids[i:i + width]) for i in range(0, count * width, width))
        if op == OP_DRAFT_VERIFY_BATCH:
            from providerone.cuda.device_sampling import WORDS, lane_noise
            from .dspark_serving import rejects

            end = count * width + WORDS * d.bit_count()
            words, tail = ids[count * width:end], ids[end:]
            lanes = [i for i in range(count) if d >> i & 1]
            noise = {i: lane_noise(words[k * WORDS:(k + 1) * WORDS]) for k, i in enumerate(lanes)}
            carried = {}
            if tail:
                decisions = tuple(tuple(tail[i:i + 2]) for i in range(0, len(tail), 2))
                verifier._check_decisions(verifier.pending[0], decisions)
                carried = verifier.carried(decisions, {row[0]: row[1] for row in rows})
            tested = ({i: rejects(words[k * WORDS:(k + 1) * WORDS]) for k, i in enumerate(lanes)}
                      if getattr(self, "draft_rejection", False) else {})
            output = verifier.verify_batch(sequence, tuple(VerifyEntry(*row, pending=carried.get(row[0]),
                                                                       noise=noise.get(i), reject=tested.get(i, 0))
                                                           for i, row in enumerate(rows)))
            if d:
                output = self._sample_draft_rows(output, verifier, count, d, words)
                verifier.note_draws((d, tuple(words)), output.sampled)
            if c:
                full = self.coll.gather(output.lane_logits([i for i in range(count) if c >> i & 1],
                                                           verifier.depth_for(count) + 1))
                if self.rank == 0:
                    output = output._replace(full_logits=full)
            return output
        if op == OP_DRAFT_VERIFY_AHEAD:
            rooms, stops, eos = ids[0:2 * count:2], ids[1:2 * count:2], ids[2 * count:]
            return self._redraw_draft_rows(verifier.verify_ahead(sequence, rooms, stops, eos, d, snapshot=self.readback),
                                           verifier, count)
        if op == OP_DRAFT_COMMIT_DEVICE:
            verifier.commit_device(sequence, ids[0:2 * count:2], ids[1:2 * count:2], ids[2 * count:])
        else:
            verifier.commit_batch(sequence, rows)
        # commit_batch fences the local device and checks sticky errors first.
        if self.rank != 0:
            self.pipes.acknowledge(_HEAD.pack(op, sequence, count, c, d) + array.array("i", ids).tobytes())
        return None

    def _redraw_draft_rows(self, output, verifier, count):
        """Every rank: the draws after the frame (``_sample_draft_rows``) of the lanes that have them, for new rows."""
        lanes, words = verifier.draws
        if lanes:
            output = self._sample_draft_rows(output, verifier, count, lanes, list(words))
            verifier.note_draws((lanes, words), output.sampled)
        return output

    def _sample_draft_rows(self, output, verifier, count, lanes, words):
        """Every rank: the keyed draw of each row of the ``lanes`` bitmask's lanes that have a nucleus or min-p cut (the
        frame drew the others'; row j of a lane at position p samples p + 1 + j, the serial decoder's key; p as staged on
        the device, a run-ahead lane's included), from the vector's local logits and gathered packets."""
        from providerone.cuda.device_sampling import WORDS, Policy, lane_rows, nucleus_cut, policy_values, whole_row

        shape = verifier.pending_shape
        width = shape.rows
        lane_words = zip((i for i in range(count) if lanes >> i & 1),
                         (words[at:at + WORDS] for at in range(0, len(words), WORDS)), strict=True)
        cut = [(i, own) for i, own in lane_words if not whole_row(own)]
        if not cut:
            return output
        chosen = [i for i, _ in cut]
        k, rows = len(cut), len(cut) * width
        per_row = [w for _, own in cut for _ in range(width) for w in own]
        staged = self.sampler.upload([*chosen, *policy_values(per_row, rows)])     # one copy: lanes, policy
        positions, top, index = lane_rows(shape._staged[1], staged[:k], output.compact, width)
        local = output.local_logits
        if output.row_of is not None:
            local = local.index_select(0, output.row_of.index_select(0, index))
        else:       # lane-major: already contiguous when the lanes are the vector's first k
            local = local[:rows] if chosen[-1] == k - 1 else local.index_select(0, index)
        tokens = self.sampler.sample(local, top, positions, Policy(staged[k:].view(rows, 5), nucleus_cut(per_row)))
        return output._replace(sampled=tokens)

    def settle_draft(self) -> None:
        """Rank 0: announce the pending vector's commit (and join its acknowledgments) now: the decided counts, or
        a run-ahead vector's device decision under its registered rooms. Refuses a pending vector with neither
        (a run-ahead vector whose predecessor was not collected), before any other operation is sent."""
        verifier = getattr(self, "_draft_verify", None)
        if verifier is None:
            return
        if verifier.decided is not None:
            sequence, decisions = verifier.decided
            self.announce(OP_DRAFT_COMMIT_BATCH, sequence, len(decisions), ids=[v for row in decisions for v in row])
        elif verifier.settle_rooms is not None:
            sequence, rooms, stops, ends = verifier.settle_rooms()
            self.announce(OP_DRAFT_COMMIT_DEVICE, sequence, len(rooms), len(ends),
                          ids=[*(v for pair in zip(rooms, stops) for v in pair), *ends])
        if verifier.pending is not None:
            raise RuntimeError("DeepSeek DSpark must settle its pending vector before another control operation")

    def announce(self, op, a=0, b=0, c=0, d=0, ids=(), masks=None):
        """Send an operation to every rank and run it here. ``masks`` (OP_DRAFT_MASK): INT32 [c, vocabulary / 32] behind
        ``ids``, of which each rank gets its own tokens' words."""
        verifier = getattr(self, "_draft_verify", None)
        tail = ()
        if verifier is not None and verifier.pending is not None and op not in (
                OP_DRAFT_COMMIT_BATCH, OP_DRAFT_VERIFY_AHEAD, OP_DRAFT_COMMIT_DEVICE, OP_DRAFT_COPY, OP_DRAFT_MASK):
            # A decided vector settles inside the next verify when every slot continues there; otherwise its
            # acknowledged commit precedes this operation.
            if op == OP_DRAFT_VERIFY_BATCH:
                ids = list(ids)
                if verifier.carries((ids[i], ids[i + 1]) for i in range(0, 3 * b, 3)):
                    tail = [v for row in verifier.decided[1] for v in row]
            if not tail:
                self.settle_draft()
        if op in DRAFT_VECTOR_OPS:
            payload = array.array("i", ids)
            payload.extend(tail)
            frame = _HEAD.pack(op, a, b, c, d) + payload.tobytes()
            if masks is not None:
                shares = masks.reshape(c, self.world, -1).swapaxes(0, 1)
                frame = {rank: frame + shares[rank].tobytes() for rank in range(1, self.world)}
                payload.frombytes(shares[0].tobytes())
            self._check_draft_vector(op, a, b, c, d, payload)
            observer = getattr(self, "expert_observer", None)
            if observer is not None and op in (OP_DRAFT_VERIFY_BATCH, OP_DRAFT_VERIFY_AHEAD):
                # As ``step``: polling history can fail, so the decode sample is chosen before peers enter the frame.
                # Only rank 0 counts routes; the flag travels in no frame: the verifier stages it in the frame's own
                # upload (no extra copy or launch).
                verifier.stage_expert_sample(observer.sample(1))
            try:
                self.pipes.send(frame)
                result = self._run(op, a, b, c, d, payload)
                if op in (OP_DRAFT_COMMIT_BATCH, OP_DRAFT_COMMIT_DEVICE):
                    # Any later operation (and a vector's slot reuse) waits for all
                    # seven followers to echo the exact commit frame.
                    if self.pipes.acknowledgments() != [frame] * (self.world - 1):
                        raise RuntimeError("invalid DeepSeek DSpark commit acknowledgment")
                return result
            except BaseException as primary:
                from providerone.cuda.cohort import notify_failure
                from providerone.cleanup import raise_failures

                self.pipes.broken = True
                try:
                    notify_failure()
                except BaseException as cleanup:
                    raise_failures(primary, [cleanup])
                raise
        self.pipes.send(_HEAD.pack(op, a, b, c, d) + array.array("i", ids).tobytes())
        return self._run(op, a, b, c, d, list(ids))

    def follow(self) -> None:
        import torch

        watch = self.target.rotor_cache is not None
        pending = False
        try:
            with torch.inference_mode():
                while True:
                    try:
                        frame = self.pipes.receive(ROTOR_ERROR_POLL_S if pending else PIPE_TIMEOUT)
                    except TimeoutError:
                        if pending:
                            pending = not torch.cuda.current_stream().query()
                        continue
                    if frame is None:
                        verifier = getattr(self, "_draft_verify", None)
                        if verifier is not None and verifier.pending is not None:
                            raise RuntimeError("DeepSeek DSpark control peer departed with an unsettled vector")
                        return
                    op, a, b, c, d = _HEAD.unpack_from(frame)
                    if op == OP_STOP:
                        verifier = getattr(self, "_draft_verify", None)
                        if verifier is not None and verifier.pending is not None:
                            raise RuntimeError("DeepSeek DSpark stopped with an unsettled verification vector")
                        return
                    payload = array.array("i")
                    payload.frombytes(frame[_HEAD.size:])
                    self._run(op, a, b, c, d, payload if op == OP_DRAFT_MASK else list(payload))
                    verifier = getattr(self, "_draft_verify", None)
                    pending = watch or (verifier is not None and verifier.pending is not None)
        except BaseException as primary:
            if watch or getattr(self, "expert_live", None) is not None or getattr(self, "_draft_verify", None) is not None:
                from providerone.cuda.cohort import notify_failure
                from providerone.cleanup import raise_failures

                try:
                    notify_failure()
                except BaseException as cleanup:
                    raise_failures(primary, [cleanup])
            raise

    # ---------------------------------------------------------------------------------------- leader
    def _publish_expert_proposal(self, proposal):
        def publish():
            with self._expert_proposal_lock:
                epoch, plan = proposal
                if self._expert_refused != (epoch, plan.proposed):
                    if self._expert_proposal is None:
                        self._expert_events["proposed"] += 1
                        moved = sum(len(step) for step in plan.rounds)
                        print(f"[providerone] DeepSeek expert rebalance proposed from epoch {epoch}: "
                              f"{moved} swaps in {len(plan.rounds)} rounds; applies at the next round boundary",
                              flush=True)
                    self._expert_proposal = proposal

        if not self._closed:
            try:
                self.scheduler.request_runtime(publish)
            except RuntimeError:
                if not self._closed:
                    raise

    def _expert_maintenance(self, closing, occupied):
        from .expert_rebalance_wire import PeerRefusal

        decoder = self.decoder
        with self._expert_proposal_lock:
            if closing:
                self._expert_proposal = None
                decoder.fencing = False
                return False
            if self._expert_proposal is None:
                return False
            if occupied and not decoder.quiescent():
                # New admissions wait at the worker boundary; the next round fences the live streams (finishes the
                # work in flight, starts none: ``Decoder.fence``), and the placement applies at the boundary after
                # it. The streams continue once it is applied instead of having to finish first.
                if not decoder.fencing:
                    decoder.fencing, self._expert_held_at = True, time.perf_counter()
                return True
            proposal, self._expert_proposal = self._expert_proposal, None
        held = self._expert_held_at if decoder.fencing else time.perf_counter()   # admissions held since
        decoder.fencing = False
        epoch, plan = proposal
        if self.expert_live.epoch != epoch or self.expert_live.placement != plan.current:
            with self._expert_proposal_lock:
                self._expert_events["superseded"] += 1
            return False        # A previous successful application superseded this queued proposal.

        try:
            decoder.drain_idle_work("expert placement", live=bool(occupied))
            self.expert_observer.pause_for_placement()
            try:
                applied = self.expert_live.apply(plan, expected_epoch=epoch, history=self.expert_observer.history)
            except PeerRefusal as refusal:
                with self._expert_proposal_lock:
                    self._expert_refused = (epoch, plan.proposed)
                    self._expert_events["refused"] += 1
                print(f"[providerone] {refusal}", flush=True)
            else:
                if applied:
                    with self._expert_proposal_lock:
                        self._expert_events["committed"] += 1
                    moved, captured = self.expert_live.timing
                    print(f"[providerone] DeepSeek live expert placement epoch {self.expert_live.epoch} committed "
                          f"{time.perf_counter() - held:.1f} s after admissions were held (experts moved in "
                          f"{moved:.1f} s; " + ("captures kept" if captured is None else
                                                f"recaptured in {captured:.1f} s")
                          + f"; {decoder.live()} live requests resume)", flush=True)
            self.expert_observer.resume_after_placement()
        except BaseException as error:
            self.decoder.broken = error
            raise
        return False

    def expert_balance_stats(self):
        """Live expert-balance gate, imbalance and event counts for /stats; None when balancing is off."""
        observer = getattr(self, "expert_observer", None)
        if observer is None:
            return None
        report = observer.history.report(minimum_routes=observer.minimum_routes)
        report["live"] = self.expert_live is not None
        lock = getattr(self, "_expert_proposal_lock", None)
        if lock is not None:
            with lock:
                report["pending"] = self._expert_proposal is not None
                report["events"] = dict(self._expert_events)
        return report

    def recapture_expert_graphs(self):
        """Rebuild the same optional decode catalogue while scheduler admission is held (the experimental W576
        combine only, which never serves beside DSpark: other captures read a placement in place)."""
        if self.graphs is not None:
            raise RuntimeError("expert placement still owns the previous graph catalogue")
        if self._expert_graph_keys is None:
            return
        import torch
        from .graphs import DecodeGraphs

        self.graphs = DecodeGraphs(self, self.streams)
        spare = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if (tuple(self.graphs.keys) != self._expert_graph_keys or self.graphs.bytes > self._expert_graph_bytes
                or spare < self._expert_prompt_reserve):
            raise RuntimeError("rebuilt expert graphs do not meet the original catalogue and memory budget")

    def _capture_draft_graphs(self, prompt_reserve, before, state):
        """Capture the DSpark verify shapes at startup (``before``: free device memory before the verifier was
        prepared; ``state``: its funded state bytes). The allowance check charges ``draft_graph_measured_bytes``: the
        verifier's buffers, captures and eager warm-up, less ``state``."""
        import torch

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        captured_from = torch.cuda.mem_get_info()[0]
        self._draft_verify.capture()
        self._warm_draft_eager()
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info()[0]
        used = self.draft_graph_measured_bytes = before - free - state
        if self.rank == 0:
            shapes = self._draft_verify.shapes
            print("[providerone] DeepSeek DSpark verify captures: " + ", ".join(
                f"width {shape.bucket} depth {shape.depth} "
                f"rows {'/'.join(map(str, shape.sizes))} index {shape.index_context} {taken >> 20} MiB"
                for shape, taken in zip(shapes, self._draft_verify.capture_bytes, strict=True))
                + f"; captures and warm-up {(captured_from - free) >> 20} MiB; {used >> 20} MiB in all", flush=True)
        # Prompt transients allocate from torch's cached blocks before the device's free memory, so the reserve check
        # counts both, as the decode-graph check does.
        spare = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if used > self._draft_graph_budget or spare < prompt_reserve:
            raise RuntimeError(f"DeepSeek DSpark rank {self.rank}: verify captures took {used >> 20} MiB "
                               f"(sized {self._draft_graph_budget >> 20} MiB); {spare >> 20} MiB left, "
                               f"{prompt_reserve >> 20} MiB required for prompt transients")

    def _warm_draft_eager(self):
        """Every rank, at startup: compile the eager Triton work between verify replays (each shape's draft-row gather,
        ``SpecShape.warm_eager``), so the first drafted rounds compile nothing."""
        import torch

        for shape in self._draft_verify.shapes:
            shape.warm_eager()
        torch.cuda.synchronize()

    def _warm_draws(self):
        """Every rank, at startup, with drafting or without: compile the keyed draws with and without a nucleus cut,
        so no first sampled reply or top_p < 1 round compiles anything: the vocabulary-shard sampler (its collectives
        run alike on every rank) and rank 0's full-row sampler (one rank, no collectives)."""
        import torch
        from providerone.engine.exact_sampling import Sampling
        from providerone.cuda.device_sampling import Policy, policy_values, row_words

        dev = self.target.device
        # the policy rows follow the keyed lanes in one upload (``_sample_draft_rows``): 16-byte aligned or not.
        # Without a cut: an unsampled (zero) row; with one: a sampled row at top_p 0.5.
        cut = policy_values(row_words(Sampling(0, 1.0, 0, 0.5)), 1)
        with torch.inference_mode():
            plain = torch.zeros(6, dtype=torch.int64, device=dev)
            nucleus = torch.tensor([*cut, *cut], dtype=torch.int64, device=dev)
            policies = [Policy(rows.view(1, 5), False) for rows in (plain[:5], plain[1:])]
            policies += [Policy(rows.view(1, 5), True) for rows in (nucleus[:5], nucleus[5:])]
            for sampler in (self.sampler, self.full_sampler):
                if sampler is None:
                    continue
                local = torch.zeros((1, sampler.shard), dtype=torch.float32, device=dev)
                top = torch.zeros(1, dtype=torch.float32, device=dev)
                positions = torch.zeros(1, dtype=torch.int64, device=dev)
                for policy in policies:
                    sampler.sample(local, top, positions, policy)

    def step(self, entries, ids, logits_rows, stop=0, *, tap_from=None, sample=None, after=None):
        payload = [v for e in entries for v in e] + list(ids) + list(logits_rows)
        chunk = (tap_from, after) != (None, None)
        if chunk:
            stop |= F_PROMPT
            payload += [-1 if v is None else v for v in (tap_from, after)]
        if sample is not None:
            if chunk:
                raise ValueError("a sampled decode round is no prompt chunk")
            stop |= F_SAMPLE
            payload.extend(sample)
        observer = self.expert_observer
        if observer is not None:
            # Polling history can fail. Prepare the sample before notifying peers to enter the TP8 forward.
            phase = int(bool(stop & F_COMPACT))
            stop |= observer.sample(phase) << EXPERT_SAMPLE_SHIFT
        return self.announce(OP_STEP, len(entries), len(ids), len(logits_rows), stop, payload)

    # the vision tower (every rank runs its TP part; ``_tower``); handles are rank 0's
    def tower_begin(self, frame) -> int:
        from .vision import pinned_patches
        # The same handle travels in T_STAGE/T_FREE's signed int32 payload. The leader can reuse a retired
        # handle because every rank applies tower operations in control-pipe order on its serving stream.
        live = len(self.tower_states) + len(self.tower_spans)
        handle = next(i for i in range(live + 1) if i not in self.tower_states and i not in self.tower_spans)
        if handle >= (1 << 31):
            raise OverflowError("DeepSeek-V4.1 vision exhausted control-frame tower handles")
        pixels = pinned_patches(frame)
        self.settle_draft()
        self.pipes.send(_HEAD.pack(OP_TOWER, T_BEGIN, handle, frame.n_vit_h, frame.n_vit_w))
        self._tower(T_BEGIN, handle, frame.n_vit_h, frame.n_vit_w, (), pixels)
        return handle

    def tower_run(self, handle: int, stop: int):
        """Launch encode ``handle``'s blocks up to ``stop``; returns the CUDA event that completes with them."""
        import torch
        self.announce(OP_TOWER, T_RUN, handle, stop)
        ended = torch.cuda.Event()
        ended.record()
        return ended

    def tower_span(self, handle: int) -> None:
        self.announce(OP_TOWER, T_SPAN, handle)

    def tower_stage(self, pieces) -> None:
        """pieces: [(handle, first, end, release)] -> every rank's ``image_features`` for the next F_IMAGE step."""
        self.announce(OP_TOWER, T_STAGE, ids=[v for piece in pieces for v in piece])

    def tower_free(self, handles) -> None:
        if handles:
            self.announce(OP_TOWER, T_FREE, ids=list(handles))

    def generate(self, prompt: list[int], max_tokens: int, sampling, on_tokens: Callable[[list[int]], Any],
                 draft: bool = True, stop_eos: bool = True, *, vision=None, constraint=None,
                 background: bool = False, progress=None, penalties=None, cache_prompt: bool = True,
                 probabilities=None, session: str | None = None, prompt_ids=None, **_ignored) -> dict[str, Any]:
        """``prompt_ids``: ``prompt`` as one ``array('i')`` its maker guarantees equal (the server's
        ``PreparedRequest.prompt_ids``), validated and hashed in place of the list (``vocabulary_ids``)."""
        if self.rank != 0:
            raise RuntimeError("only rank 0 generates")
        if vision is not None:
            from .vision import PreparedVision
            if self.tower is None:
                raise ValueError("image input requires the server started with --vision")
            if type(vision) is not PreparedVision or prompt is not vision.token_ids and tuple(prompt) != vision.token_ids:
                raise ValueError("DeepSeek-V4.1 image prompts must be the vision frontend's prepared prompt")
        values = vocabulary_ids(prompt, self.vocab, prompt_ids)
        if values is None:
            raise ValueError("DeepSeek-V4.1 needs a nonempty list of in-vocabulary prompt token IDs")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if len(prompt) + max_tokens > self.context:
            raise ValueError(f"prompt and reply exceed the {self.context}-token admitted context")
        if self._closed or self.scheduler is None:
            raise RuntimeError("DeepSeek-V4.1 SM70 engine is not serving")
        options = {"background": True} if background else {}
        if session is not None:
            options["session"] = session                 # prefix pins (prefix_pins)
        if penalties is not None and penalties.active:
            options["penalties"] = penalties
        # ``draft`` carries both draft and prompt reuse eligibility in the CUDA scheduler; ``cache_prompt`` False (a
        # gated continuation of one request: its prompt is the request's prompt + reply so far) resumes the kept
        # prefix and drafts as any request, but keeps no prompt point of its own (``publish``).
        # the Stream holds the prompt as one tuple (submit copies a list): rank 0 keeps no prompt list, which every
        # garbage collection reaching it would walk (~4 ms per 600K tokens)
        prompt = prompt if type(prompt) is tuple else tuple(prompt)
        return self.scheduler.submit(prompt, max_tokens, sampling, bool(draft), on_tokens,
                                     stop_eos=stop_eos, vision=vision,
                                     constraint=constraint, probabilities=probabilities, progress=progress,
                                     prompt_values=values, publish=bool(cache_prompt), **options)

    def drain(self) -> None:
        """Requests retire inside the scheduler; nothing to fence for a caller."""

    def _gather_ints(self, values):
        """One collective (every rank, same order): this rank's list of ints -> every rank's."""
        import torch
        from providerone.cuda.capacity import gather_ints
        return gather_ints(torch, self.comm.all_gather, values, self.world)

    def _kv_identity(self) -> dict:
        """What a persisted KV image must match (kv_persist): checkpoint, KV writer format (target.KV_FORMAT), KV
        dtype and geometry, TP/ETP, C2 sources, Engram and DSpark. Not the expert placement: KV computed under any
        placement is numerically equivalent (only the expert reduction order differs)."""
        from providerone.families.qwen4_exp.cuda.prefix_host import BLOCK_BYTES
        from .target import KV_FORMAT
        layout, target = self.target.pool.layout, self.target
        return {"checkpoint": self._kv_checkpoint, "kv_format": KV_FORMAT, "kv_dtype": self.model_kv_dtype,
                "tp": self.world, "etp": self.expert_tensor_parallel_size, "context": self.context,
                "page_bytes": layout.page_bytes, "block_size": layout.block_size,
                "compressed_row_bytes": layout.compressed_row_bytes,
                "regions": {str(k): list(v) for k, v in sorted(layout.regions.items())},
                "snapshot_raw": self.prefix.raw, "snapshot_bytes": self.prefix.snap_bytes,
                "c2": sorted(target.c2), "engram": [list(self.geometry.engram_layers),
                                                    int(target.hash_state.history.shape[-1]),
                                                    int(target.hash_state.max_context)],
                "dspark": self._kv_dspark, "block_bytes": BLOCK_BYTES}

    def before_close(self) -> bool:
        """Rank 0, after the scheduler stopped and before the ranks stop: persist the retained prefix KV
        (``--kv-persist-dir``; kv_persist). Returns whether an image was published."""
        persist, decoder = getattr(self, "_kv_persist", None), getattr(self, "decoder", None)   # a partial startup
        if persist is None or decoder is None:
            return False
        if decoder.broken is not None or self.pipes.broken or not decoder.idle():
            print("[providerone] DeepSeek-V4.1 SM70: KV image not persisted (the decoder is not idle)", flush=True)
            return False
        # The last reply's run-ahead successor can still be in flight after it ended on EOS: fence it rather than
        # skip the image (the scheduler stopped, so no later round would collect it).
        decoder.drain_idle_work("persisting the KV image")
        started = time.perf_counter()
        published = decoder.persist_prefixes(persist)
        if published:
            print(f"[providerone] DeepSeek-V4.1 SM70: KV image persisted in {time.perf_counter() - started:.1f} s",
                  flush=True)
        return published

    def close(self) -> None:
        import torch
        from providerone.cleanup import finish

        if self._closed:
            return
        self._closed = True

        def retire_device():
            # A run-ahead graph can still be queued after the scheduler stops. Fence readers before releasing
            # graphs, pinned history snapshots, or the Engram map. A failed fence retains their owners.
            torch.cuda.synchronize()
            self.graphs = None
            self._draft_verify = None
            operations = []
            if self.expert_observer is not None:
                operations.append(self.expert_observer.finish)
            if self.engram is not None:
                operations.append(self.engram.close)
            finish(operations)

        if self.rank != 0:
            retire_device()
            return

        scheduler = self.scheduler
        joined = scheduler is None
        stopped = False

        def join():
            nonlocal joined
            scheduler.close()
            joined = True

        def persist():
            if joined:
                self.before_close()

        def stop():
            nonlocal stopped
            verifier = getattr(self, "_draft_verify", None)
            if verifier is not None and not self.pipes.broken:
                self.settle_draft()
            if verifier is not None and verifier.pending is not None:
                raise RuntimeError("cannot stop DeepSeek DSpark with an unsettled verification")
            self.pipes.send(_HEAD.pack(OP_STOP, 0, 0, 0, 0))
            stopped = True

        def retire_if_quiescent():
            # Scheduler.close can report an earlier request failure after verified worker retirement.
            if not joined and self.expert_observer is not None:
                if scheduler._worker_done.is_set() and scheduler._cleanup_failure is None:
                    with scheduler._worker_lease:
                        pass
                else:
                    return
            elif not joined:
                return
            if stopped:
                self.scheduler = None
                retire_device()

        finish((lambda: finish((join, persist, stop) if scheduler is not None else (stop,)), retire_if_quiescent))


class Decoder(PrefixOwner):
    """The shared Scheduler's decoder on rank 0: slots, prompt chunks and batched decode rounds.

    A round decides the batch in flight, launches the next batch over every decoding stream (one row each), then
    delivers the decided tokens and runs one group of a filling request's prompt chunk (chunks split at most
    ``prompt_rows`` apart and at the prompt's kept message boundaries: a prompt's arithmetic never depends on load).
    So the device runs groups and batches in turn, and where no group is behind the last batch, the group of a prompt that
    arrived meanwhile goes before the next one (``_lead``).
    A group is some of the chunk's units (a unit is a layer's attention or its experts, half a layer, so the groups
    fit the gap where whole layers of an 8192-row chunk do not), cut when it starts from the measured costs
    (``schedule``), so a decoding stream waits one group plus its round (about ``GAP_MS``), not the whole chunk (the
    Gemma 4 SM70 Decoder's schedule). ``turns`` picks the request each group belongs to: the chunks set aside stay
    paused (``paused``) and continue in any order.

    Slots and their pages come from the prompt-prefix owner (``prefix.PrefixOwner``, the Gemma 4 SM70 / Flash Next
    policy): admission places a request in a kept chain (resume in place, fork, host tier) or cold; a prompt keeps
    points at some of its chunks' boundaries (``prefix.kept_splits``) and at its exact end; a finished stream's slot
    stays idle while it keeps points.

    ``fencing`` (an expert placement waits: ``DS41Engine._expert_maintenance``): the next round is a fence
    (``fence``) instead, and none runs until the placement clears it."""

    COHORT = "DeepSeek-V4.1 SM70"   # the fail-closed log line's lane (``PrefixOwner.broken``)
    fencing = False
    grouped = False                 # a prompt group was launched behind the last decode batch
    companion_ms = staticmethod(lambda: 0.0)    # ``companions.worker.Work.slice_ms``: a gap holds that slice too
    draft_room = 0                  # rows past a reply's last token its pages also hold (the deepest verify frame's)

    def __init__(self, engine: DS41Engine):
        import torch
        from providerone.cuda.geometry import DECODE_GAP_MS
        self.e = engine
        self.decode_math = F_W576_FP32 if getattr(engine, "_experimental_w576_fp32", False) else 0
        self.GAP_MS = DECODE_GAP_MS
        self.streams: dict = {}
        self.filling: list = []
        self.next_id = 0
        self.memory_waits = 0                        # admissions refused for KV pages (usage())
        self.device_free_min = None                  # rank 0's lowest free device bytes after a prompt chunk
        self._broken = None
        self.eos = tuple(engine.eos)
        self.inflight = None                         # the launched decode batch (``_launch``), oldest first
        self.ahead = None                            # a run-ahead batch launched behind ``inflight`` (``_launch_ahead``)
        self.turns = PromptTurns()                   # which filling stream's group runs next
        self.paused: dict = {}                       # sid -> (stream, chunk, next unit, timing) of a paused chunk;
                                                     # its timing: (rows, per-group marks, stream)
        self.groups = deque(maxlen=GROUPS_AHEAD)     # the last launched prompt groups' end events
        self.finishing = None                        # (stream, chunk, result) of a chunk whose last unit was launched
                                                     # (None, None, None) keeps only that round's launch ordering
        self.costs = ChunkCosts(*engine.warm_unit_ms)  # per-unit prompt cost model (CUDA events of past chunks)
        self.rounds = RoundCosts()                   # GPU time of a decode round per batch bucket (CUDA events)
        self.timed = []                              # the timings of finished chunks, oldest first, until read
        # round timing events, alternating (two decode batches in flight under run-ahead)
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(2)]
        self.flip = 0
        self._init_prefix(engine, engine.points, engine.rerendered)

    def live(self) -> int:
        return len(self.streams) + len(self.filling)

    def decoding(self) -> list:
        """The streams that the next rounds decode: not those paused for pages (``_lengthen_replies``)."""
        return [s for s in self.streams.values() if not s.done and not s.waiting]

    def idle(self) -> bool:
        """No prompt, decode or image work remains. The decode batch in flight may still be set: the run-ahead
        successor of a stream that an EOS or cancellation retired (drain_idle_work fences it)."""
        engine = self.e
        return not (self.live() or self.ahead is not None or self.paused or engine.parts
                    or engine.layer_marks is not None
                    or engine.image_features is not None or engine.tower_states or engine.tower_spans
                    or self.finishing not in (None, (None, None, None)))

    def quiescent(self) -> bool:
        """No device work is in flight or paused: no decode batch launched and undecided, no prompt chunk part-way
        or unread, no staged image rows. Live streams may remain, between their rounds or chunks (``fence``)."""
        engine = self.e
        return not (self.inflight is not None or self.ahead is not None or self.paused
                    or engine.parts or engine.layer_marks is not None
                    or engine.image_features is not None or self.finishing not in (None, (None, None, None)))

    def fence(self) -> list:
        """A round that finishes the work in flight and starts none (``fencing``): the decode batch in flight is
        collected and its tokens delivered, each paused prompt chunk runs its remaining units and its result is read
        (its stream then decodes, or waits for its next chunk), and the device is waited for. Leaves the decoder
        ``quiescent`` with its live streams: a decoding stream continues from its last delivered token and a
        filling stream from its next chunk, as after any round that launched nothing. Returns the streams that
        ended."""
        import torch

        self._check()
        done = []
        with torch.inference_mode():
            try:
                if self.inflight is not None:
                    for s, chosen in self._collect():
                        if chosen is not None:
                            s.take(chosen, self._ends(s))
                        if s.done:
                            done.append(s)
                done += self._read_finishing()           # a chunk launched to its end last round
                while self.paused:
                    self._fill(next(iter(self.paused.values()))[0])      # its chunk's next group, never a new chunk
                    done += self._read_finishing()
                torch.cuda.current_stream(self.e.target.device).synchronize()
                self._absorb()
            except BaseException as error:
                self.broken = error
                raise
        return done

    def _read_finishing(self) -> list:
        finishing, self.finishing = self.finishing, None
        if finishing is None or finishing[0] is None:
            return []
        return self._filled(*finishing)

    def drain_idle_work(self, purpose: str, *, live: bool = False) -> None:
        """Fence the last DeepSeek graph and retire its metadata at a maintenance boundary (expert placement, the
        shutdown KV image); ``purpose`` names it in the refusal. ``live``: streams may remain, fenced
        (``quiescent``: an expert placement); otherwise none may."""
        import torch

        self._check()
        if not (self.quiescent() if live else self.idle()):
            raise RuntimeError(f"{purpose} requires drained prompt, decode, and image work")
        # An EOS/cancellation can retire the last logical stream after its successor was already submitted.
        # The scheduler cannot rely on another decoding round to observe that successor's completion.
        if self.inflight is not None and self._collect():
            raise RuntimeError(f"{purpose} found a live decision at the drained decode boundary")
        torch.cuda.current_stream(self.e.target.device).synchronize()
        self.finishing = None
        self._absorb()
        if self.timed:
            raise RuntimeError(f"{purpose} found unread prompt events after the device fence")

    def memory_reading(self) -> dict:
        """``kv.memory`` (``PrefixOwner.kv_usage``; docs/api.md): rank 0's startup graph captures, every
        rank's smallest prompt room after startup, and rank 0's lowest free memory after any prompt chunk since."""
        e = self.e
        return {"graph_measured_bytes": e.graph_measured_bytes,
                "draft_graph_measured_bytes": e.draft_graph_measured_bytes,
                "startup_spare_bytes": e.startup_spare_bytes,
                "device_free_min_bytes": self.device_free_min}

    def _check(self):
        if self._broken is not None:
            raise RuntimeError("DeepSeek-V4.1 SM70 ranks may be out of step after an error; restart the server") \
                from self._broken

    def _ends(self, s):
        return self.eos if s.stop_eos else ()

    # ------------------------------------------------------------------------------------------ admission
    def prepare_prompt(self, s, values=None):
        """``PrefixOwner.prepare_prompt``; an image prompt is keyed first (``_image_key``), then hashed and its message
        points and header found like a text prompt's (the markers are text, below the span ids). On the submitting
        thread: it reads the request's own prepared image prompt and the engine's vocabulary size, and writes only
        the stream, which no other thread holds before it is queued."""
        if s.vision is None:
            values = super().prepare_prompt(s, values)
            s.prompt_hash.blocks()              # the index reads it at the admission (``TierIndex``)
            return values
        import numpy as np

        from providerone.families.qwen4_exp.cuda.prefix_index import PromptHash
        self._image_key(s)
        values = np.frombuffer(s.prompt, dtype=np.int32).astype(np.int64)
        s.prompt_hash = PromptHash(s.prompt, values)
        s.prompt_hash.blocks()
        s.message_points = self.points(values) if self.points is not None else []
        s.header_point = self.rerendered(values) if self.rerendered is not None else None
        return None

    def _image_key(self, s) -> None:
        """``s.prompt`` as the prefix cache keys it and the forwards carry it: image spans hold content-derived ids >=
        vocab (``vision.prefix_ids``), so a kept point covers its images' pixels, not just their token count."""
        from .vision import prefix_ids
        s.prompt = s.keyed = prefix_ids(s.vision, self.e.vocab)

    def admit(self, s) -> None:
        from providerone.cuda.memory_gate import NoRoom
        from providerone.engine.penalties import History
        self._check()
        e = self.e
        if s.vision is not None:
            if e.tower is None:
                raise ValueError("image input requires the server started with --vision")
            if hasattr(s.probabilities, "add_prompt"):
                raise ValueError("DeepSeek-V4.1 SM70 scores text prompts only")
            if getattr(s, "keyed", None) is not s.prompt:       # prepare_prompt keys it on the submitting thread
                self._image_key(s)
            s.encoded = {}                 # frame index -> its span, while a later chunk still needs rows of it
            s.encoding = None              # (frame index, the tower's paused encode)
        if len(s.prompt) + s.count > e.context:
            raise ValueError(f"prompt and reply exceed the {e.context}-token admitted context")
        # with the pages for a whole verify frame at the reply's last tokens (within the context)
        claim = self._cap(len(s.prompt) + s.count + self.draft_room)
        if e.slot_bytes(claim) > e.budget:
            raise ValueError(f"a {len(s.prompt)}-token prompt with {s.count} reply tokens needs "
                             f"{-(-claim // 64)} KV pages per GPU; {e.pages} exist")
        # Prompt reuse: eligible requests, image prompts included (their content-derived span ids key the cache);
        # a teacher-forcing sink only when it asks to borrow (it
        # scores the rows it computes). Sampling does not change prompt state.
        reuse = bool(s.draft)
        if hasattr(s.probabilities, "add_prompt") and not getattr(s.probabilities, "reuse", False):
            reuse = False
        try:
            self.place(s, claim, reuse, publish=s.publish)
        except NoRoom:
            self.memory_waits += 1
            raise
        except BaseException as error:
            self.broken = error
            raise
        s.sid, self.next_id = self.next_id, self.next_id + 1
        s.history = (History(s.penalties, list(s.prompt if s.vision is None else s.vision.token_ids))
                     if s.penalties is not None and s.penalties.active else None)
        s.forced = getattr(s.probabilities, "forced", None)
        self._admitted(s)
        self.filling.append(s)

    def _admitted(self, s):
        if TRACE_DRAFT:
            s.dspark_admission = draft_blockers(s)
            s.dspark_shadow = True

    def cancel(self, gone) -> list:
        """Filling requests whose clients left end now (their slots retire in ``finish``)."""
        out = []
        for s in gone:
            if self.paused.pop(getattr(s, "sid", None), None) is not None:
                self.e.announce(OP_LAYERS, -1, s.slot)
            if self.finishing is not None and self.finishing[0] is s:
                # A one-row prompt may have replayed a graph after the decode batch in flight. Keep the launch
                # barrier for that batch, but release the cancelled prompt's result and skip its completion.
                self.finishing = (None, None, None) if self.inflight is not None else None
            if s in self.filling:
                self._release_tower_handles(s)
                out.append(s)
        # Fallible cohort operations precede retirement. On failure drop() still finds every cancelled request.
        for s in out:
            self.filling.remove(s)
            s.done, s.finished = True, time.perf_counter()
        return out

    def finish(self, done) -> None:
        """Finished streams leave the rounds; their slots stay held until ``retain_finished``."""
        for s in done:
            self.streams.pop(getattr(s, "sid", None), None)
            if s in self.filling:
                if self._broken is None:
                    try:
                        self._release_tower_handles(s)
                    except BaseException as error:
                        self.broken = error
                        raise
                self.filling.remove(s)
            if getattr(s, "st", None) is not None:
                s.slot = None

    def drop(self, error=None) -> list:
        """After an error in a round: forget every live stream; the ranks can no longer be trusted to agree."""
        live = [s for s in self.streams.values() if not s.done] + self.filling
        self.streams, self.filling, self.inflight, self.ahead, self.paused = {}, [], None, None, {}
        self.finishing = self.e.layer_marks = None
        self.timed = []
        if self._broken is None:
            self.broken = error or RuntimeError("a DeepSeek-V4.1 SM70 round failed")
        return live

    # ------------------------------------------------------------------------------------------ rounds
    def round(self) -> list:
        """One turn of the Scheduler: pages for the replies that need more (``_lengthen_replies``), a prompt group that goes
        first (``_lead``), then the decode batches and the next group (``_round``); under ``fencing`` a ``fence`` instead.
        Returns the streams that ended."""
        if self.fencing:
            return self.fence()
        self._check()
        return self._lengthen_replies() + self._lead() + self._round()

    def _lengthen_replies(self) -> list:
        """The next pages for each reply that could pass its last one this round, the oldest request's first
        (``PrefixOwner.lengthen``). Where they stay with older requests, the reply pauses: rounds already launched are
        collected, but none starts with it (``decoding``) until the pages are there, tried again every round. Its slot
        keeps its state. Returns the paused streams whose clients left."""
        # Rows a round can feed past the tokens known now: what is in flight, the next launch and its run-ahead successor.
        reach = 3 * (self.draft_room + 1)
        short = [s for s in self.streams.values() if (rows := s.st.capacity) < s.claim
                 and rows - len(s.prompt) - len(s.out) < reach]
        left = []
        try:
            for s in sorted(short, key=lambda s: s.sid):
                if s.waiting and s.cancel is not None and s.cancel.is_set():
                    s.done, s.finished = True, time.perf_counter()
                    left.append(s)
                    continue
                waits = not self.lengthen(s)
                self.pauses += waits and not s.waiting
                s.waiting = waits
        except BaseException as error:
            self.broken = error
            raise
        return left

    def _leads(self) -> bool:
        """Whether a prompt's group goes before the next decode batch: a prompt waits, streams decode, and no group is
        behind their last batch. So at most one group runs between two batches, whatever arrives."""
        return not self.grouped and bool(self.filling) and bool(self.decoding()) and not self._held()

    def _lead(self) -> list:
        """Launch the group that the last round would have ended with, had its prompt been here (``_leads``): it does not
        wait for one more batch. ``_round`` then goes on as after any round that ended with a group."""
        if not self._leads():
            return []
        import torch
        try:
            with torch.inference_mode():
                return self._fill()
        except BaseException as error:
            self.broken = error
            raise

    def _round(self) -> list:
        """Wait for the batch in flight and decide its tokens, launch the next batch at once, then (while it runs)
        deliver the decided tokens and run the next prompt group (``_fill``). Run-ahead: when the batch in flight
        can only continue unchanged (``_can_run_ahead``), its successor is launched before the wait, its token ids
        taken on the device from the batch in flight (graphs ``ahead``), so the GPU never idles on this host work.

        A prompt chunk whose last unit the previous round launched finishes here (``finishing``), after this round's
        decided tokens are delivered: reading its result waits for that unit, which runs behind the batch just
        decided, so a decoding stream's token never waits for the chunk's last group as well (two groups and a
        round). The next batch launches after it, with the stream that just filled."""
        import torch
        done = []
        with torch.inference_mode():
            try:
                finishing, self.finishing = self.finishing, None
                if self.inflight is not None and finishing is None and self._can_run_ahead():
                    self._launch_ahead()
                decided = self._collect() if self.inflight is not None else []
                self.inflight, self.ahead = self.ahead, None
                ending = {id(s) for s, chosen in decided if chosen is None or self._ends_after(s, chosen)}
                live = [s for s in self.decoding() if id(s) not in ending]
                if live and self.inflight is None and finishing is None:
                    self._launch(live, {id(s): chosen for s, chosen in decided if chosen is not None})
                for s, chosen in decided:
                    if chosen is not None:
                        s.take(chosen, self._ends(s))
                    if s.done:
                        done.append(s)
                if finishing is not None:
                    if finishing[0] is not None:
                        done += self._filled(*finishing)
                    live = [s for s in self.decoding() if id(s) not in ending]
                    if live and self.inflight is None:
                        self._launch(live, {})          # every decided token is delivered: none pending
                self.grouped = False
                if self.filling:
                    done += self._fill()
            except BaseException as error:
                self.broken = error
                raise
        return done

    def _ends_after(self, s, chosen):
        return len(s.out) + len(chosen) >= s.count or (s.stop_eos and chosen[-1] in self.eos)

    def _held(self) -> bool:
        """Every waiting prompt is a background one that foreground streams hold back this round."""
        return self.turns.held(self.filling, self.decoding())

    def _fill(self, s=None) -> list:
        """Run one group of prompt work: of ``s`` (default: the stream whose turn it is), continuing its paused chunk
        or beginning its next one. At most ``GROUPS_AHEAD`` groups are launched ahead of the device, so the next
        choice, and a request admitted meanwhile, never waits for more than those."""
        e = self.e
        if s is None:
            s = self.turns.next(self.filling, self.decoding(), self.paused)
            if s is None:                           # background prompts, held back by foreground streams
                return []
        if len(self.groups) == GROUPS_AHEAD:
            self.groups[0].synchronize()
        held = self.paused.pop(s.sid, None)
        if held is not None:
            _, chunk, at, timing = held
            stop = self._stop(s, timing[0], at, timing[1])
            e.layer_marks = timing[1]
            t0 = time.perf_counter()
            out = e.announce(OP_LAYERS, stop, s.slot)
            s.prefill_s += time.perf_counter() - t0
            self._launched(s, chunk, at, stop, timing, out)
            return []
        n, start = len(s.prompt), s.pos
        if not s.fill_started:                     # its prefill wall clock starts (Stream.stats), once a stream
            s.fill_started, s.prefill_marks = time.perf_counter(), []
        if s.head is not None:                     # an exact repeat: the kept prompt end's own last-row logits
            logits, s.head = s.head, None
            return self._filled(s, (start, n, True, None, False), logits)
        stop = chunk_end(s.bounds, start, n)       # the splits placement chose (prefix.chunk_splits)
        last = stop == n
        image = 0
        if s.vision is not None:
            t0 = time.perf_counter()
            ready = self._encode(s, start, stop)
            s.prefill_s += time.perf_counter() - t0
            if not ready:                          # an encode group ran this round; the chunk waits for the rest
                return []
            image = F_IMAGE if any(a < stop and b > start for a, b in s.vision.blocks) else 0
        self.keep_before(s, start)
        self._absorb()
        sink = s.probabilities if hasattr(s.probabilities, "add_prompt") else None
        # the rows up to the next state that is read: a kept point's or the prompt end's (scores read every row)
        from .target import unit_rows
        after = None if sink is not None else next((p for p in s.whole if p >= stop), n) - stop
        gap = 0 if start == s.cached or start in s.whole else F_GAP     # the state there need not serve: rows are missing
        timing = (unit_rows(stop - start, after, e.units), [], s)
        e.layer_marks = timing[1]
        s.prefill_marks.append(timing[1])          # its GPU prompt time, read from these marks (Stream.prefill_chunk)
        unit = self._stop(s, timing[0], 0, timing[1])
        layer = unit if unit < e.units else 0
        t0 = time.perf_counter()
        if sink is not None:
            # every row scored for its next prompt token (a last chunk's final row against the first forced token,
            # unused) in the serving chunk's own forward; a last chunk also returns its last row
            following = s.prompt[stop] if not last else (s.forced[0] if s.forced is not None else 0)
            out = e.step([(s.slot, start, stop - start)], s.prompt[start:stop], [*s.prompt[start + 1:stop], following],
                         layer | F_SCORE | (F_LAST if last else 0))
        else:
            out = self._text_chunk(s, start, stop, last, layer | image | gap, after=after)
        s.prefill_s += time.perf_counter() - t0
        self._launched(s, (start, stop, last, sink, True), 0, unit, timing, out)
        return []

    def _launched(self, s, chunk, at, stop, timing, out) -> None:
        """Units [at, stop) of ``s``'s ``chunk`` were launched: it pauses there, or (its last unit) its result ``out``
        is read in the next ``_round``, after the tokens that one decides first."""
        self.e.layer_marks = None
        self.grouped = True
        if timing[1]:
            self.groups.append(timing[1][-1][1][-1])
        self.turns.ran(s, sum(self.costs.predict(timing[0])[at:stop]), self.filling, self.decoding())
        if stop < self.e.units:
            self.paused[s.sid] = (s, chunk, stop, timing)
        else:
            self._timed(timing)
            self.finishing = (s, chunk, out)

    def _text_chunk(self, s, start, stop, last, flags, **options):
        return self.e.step([(s.slot, start, stop - start)], s.prompt[start:stop],
                           [stop - start - 1] if last else [], flags, **options)

    def _filled(self, s, chunk, out) -> list:
        """Prompt chunk ``chunk`` (start, stop, last, scoring sink, computed: False for an exact repeat's kept
        logits) of ``s`` is done (``out``: its result)."""
        start, stop, last, sink, computed = chunk
        self.note_device_free()                    # the prompt reserve's low watermark (usage())
        n = len(s.prompt)
        logits = out
        if sink is not None:                   # scored chunk: scores, or (scores, last row) for a last chunk
            (tl, tv, ti), logits = out if last else (out, None)
            for r in range(stop - start - (1 if last else 0)):
                pos = start + r + 1
                sink.add_prompt([pos], [s.prompt[pos]], [tl[r]], [ti[r][:sink.top]], [tv[r][:sink.top]])
        if last and computed and s.keep_end:
            self.keep_end(s, logits)
        s.pos = s.fed = stop                           # ``fed``: positions the slot's state holds (keep_reply)
        self.filling.remove(s)
        if s.on_fill is not None:
            s.on_fill(stop)
        if not last:
            self.filling.append(s)                     # behind the others in a tie (``PromptTurns``)
            return []
        s.started = time.perf_counter()
        self.streams[s.sid] = s
        try:
            first = self._choose(s, logits[-1:], n)
        except Exception as error:          # noqa: BLE001  (this request fails alone)
            s.error, s.done, s.finished = error, True, time.perf_counter()
            return [s]
        s.take([first], self._ends(s))
        return [s] if s.done else []

    def _encode(self, s, start: int, stop: int) -> bool:
        """The image rows of prompt chunk [start, stop) of ``s`` into every rank's ``e.image_features`` (None: no
        image row in it). Frames are encoded (every rank its TP part of the tower) in groups of tower blocks, one a
        round, each group's predicted cost at most ``_group_ms`` as a chunk's groups are. Returns False while an
        encode is unfinished. Only spans a later chunk still reads stay (``s.encoded``: frame index -> span handle)."""
        from .vision import LAYERS
        e = self.e
        need = [i for i, (a, b) in enumerate(s.vision.blocks) if a < stop and b > start]
        for i in need:
            if i in s.encoded:
                continue
            frame = s.vision.frames[i]
            if s.encoding is None or s.encoding[0] != i:
                if s.encoding is not None:
                    e.tower_free([s.encoding[1]])
                s.encoding = (i, e.tower_begin(frame), 0)
            _, handle, done = s.encoding
            block = e.tower_block_ms * (frame.n_vit_h * frame.n_vit_w) / e.tower_patches
            end = min(LAYERS, done + max(1, int(self._group_ms(s) // max(block, 1e-3))))
            self.groups.append(e.tower_run(handle, end))
            self.grouped = True
            self.turns.ran(s, block * (end - done), self.filling, self.decoding())
            if end < LAYERS:
                s.encoding = (i, handle, end)
            else:                                  # the aligner closes this group
                e.tower_span(handle)
                s.encoded[i], s.encoding = handle, None
            return False
        pieces = []
        for i in need:
            a, b = s.vision.blocks[i]
            pieces.append((s.encoded[i], max(a, start) - a, min(b, stop) - a, int(b <= stop)))
            if b <= stop:
                del s.encoded[i]
        if pieces:
            e.tower_stage(pieces)
        return True

    def _release_tower_handles(self, s) -> None:
        """Drop the tower encodes and spans an unfinished image request still holds (every rank)."""
        if getattr(s, "vision", None) is None:
            return
        handles = list(s.encoded.values()) + ([s.encoding[1]] if s.encoding is not None else [])
        self.e.tower_free(handles)
        s.encoded, s.encoding = {}, None

    def _group_ms(self, s) -> float:
        """The GPU time one group of ``s``'s prompt work may take: ``GROUP_MS`` with no stream decoding (another prompt
        may arrive), a gap less the next decode round beside decoding streams, and ``BACKGROUND_GROUP_MS`` for a
        background prompt beside foreground ones."""
        from providerone.cuda.geometry import group_target
        if not self.streams:
            return GROUP_MS
        if s.background and self.turns.foreground(self.decoding()):
            return BACKGROUND_GROUP_MS
        return group_target(self.GAP_MS - self.companion_ms(), self._prefill_round_ms())

    def _stop(self, s, rows, at, marks) -> int:
        """The unit after which ``s``'s prompt chunk of ``rows`` rows a unit, now at unit ``at``, pauses next: the first of
        equal-cost groups of the rest (``layer_groups``), each at most ``_group_ms``. Planned again every round from
        the measured costs, this chunk's measured progress (``marks``) and the batch now decoding. The pause changes no
        kernel, so it may follow load."""
        from providerone.cuda.geometry import layer_groups
        cost = self.costs.predict(rows)
        done = [(first, events) for first, events in marks if events[-1].query()]
        if done:                                    # this chunk so far: measured / predicted (context, load)
            spent = sum(events[0].elapsed_time(events[-1]) for _, events in done)
            planned = sum(sum(cost[first:first + len(events) - 1]) for first, events in done)
            if planned > 0:
                cost = [c * spent / planned for c in cost]
        target = self._group_ms(s)
        stop = at + layer_groups(cost[at:], target)[0]
        while stop < len(cost) and not cost[stop]:      # units without a row (``prompt_rows``) end the chunk
            stop += 1
        if TRACE:
            print(f"[ds41 sched] rows {rows[0]} units {at}-{stop} predicted {sum(cost[at:stop]):.1f} ms target "
                  f"{target:.1f} ms streams {len(self.streams)}", flush=True)
        return stop

    def _prefill_round_ms(self):
        return self.rounds.estimate(self._bucket(len(self.streams)))

    def _timed(self, timing) -> None:
        """A chunk was launched to its end: its marks wait for ``_absorb`` (never waits on the GPU) behind any earlier
        chunk's unread ones. ``_fill`` waits for all but the last groups, and the next chunk to begin reads the rest."""
        self.timed.append(timing)

    def _absorb(self) -> None:
        """Per-unit costs of the finished chunks whose events completed, oldest first (never waits; the rest stay
        queued). No measurement is dropped: a chunk's last group is often still running when the next chunk begins."""
        while self.timed and all(events[-1].query() for _, events in self.timed[0][1]):
            self._sample(*self.timed.pop(0))

    def _sample(self, rows, marks, s=None) -> None:
        ms = [None] * self.e.units
        for first, events in marks:
            for j in range(1, len(events)):
                ms[first + j - 1] = events[j - 1].elapsed_time(events[j])
        if s is not None:                          # this read (as ever, when its events completed) also settles
            s.prefill_chunk(marks)                 # the stream's share; it changes no cost-model timing
        if None not in ms:
            self.costs.add(rows, ms)
            if TRACE:
                print(f"[ds41 sched] chunk rows {rows[0]}-{rows[-1]} groups {len(marks)} {sum(ms):.1f} ms "
                      f"(attention {sum(ms[0::2]):.1f}, experts {sum(ms[1::2]):.1f})", flush=True)

    def _bucket(self, count) -> int:
        """The decode batch a round over ``count`` streams runs as (its graph bucket; eager: ``count``)."""
        graphs = self.e.graphs
        if graphs is None or count > graphs.sizes[-1]:
            return count
        return next(b for b in graphs.sizes if b >= count)

    def _launch(self, live, pending):
        """Launch one decode forward over ``live`` (row order = stream order); ``pending``: decided, undelivered
        tokens. Plain greedy streams decide from the graph's compact packet; the full rows are gathered only for the
        others, whose sampling work is queued behind the forward (``round_sampling``): the round's one host wait
        (``_collect``) covers every stream."""
        from .round_sampling import RowSampling, needs_row
        e = self.e
        entries, ids = [], []
        for s in live:
            extra = pending.get(id(s), ())
            token = extra[-1] if extra else s.out[-1]
            entries.append((s.slot, len(s.prompt) + len(s.out) + len(extra) - 1, 1))
            ids.append(token)
            s.fed = entries[-1][1] + 1
        graph = e.graphs is not None and len(entries) <= e.graphs.sizes[-1]
        need = [g for g, s in enumerate(live) if needs_row(s, graph)]
        started, done = self._events()
        started.record()
        t0 = time.perf_counter()
        out = e.step(entries, ids, list(range(len(entries))), F_COMPACT | (F_FULL if need else 0) | self.decode_math
                     | self._draft_rows(live), sample=self._sample_words(live) if graph else None)
        compact, rows, tokens = out if isinstance(out, tuple) else (None, out, None)   # eager: full rows only
        if compact is None:
            need = list(range(len(live)))
        positions = [entry[1] + 1 for entry in entries]
        sampled = RowSampling(live, positions, rows, need, e.full_sampler) if need else None
        done.record()
        self.inflight = (live, positions, compact, rows, sampled, t0, (started, done, self._bucket(len(entries))),
                         entries, tokens)

    def _draft_rows(self, live) -> int:
        """``F_DRAFT_ROWS`` when the round over ``live`` also stores its rows for the drafter (``FixedDraftDecoder``)."""
        return 0

    @staticmethod
    def _sample_words(live):
        """Every row's device_sampling words when a row draws on the device, else None (no sampler work)."""
        from providerone.cuda.device_sampling import row_words
        from .round_sampling import device_sampled

        chosen = [s.sampling if device_sampled(s) else None for s in live]
        if all(c is None for c in chosen):
            return None
        return [w for c in chosen for w in row_words(c)]

    def _events(self):
        pair = self.events[self.flip]
        self.flip ^= 1
        return pair

    def _can_run_ahead(self) -> bool:
        """The batch in flight continues unchanged one more round whatever tokens it decides: every stream plain
        greedy (its token is the packet's argmax: ``round_sampling.plain``), still decoding, with at least two reply
        tokens left (no count-based end after this batch), the batch a graph replay and no stream added since its
        launch. A stream that ends on an end token in the batch in flight wastes its run-ahead row: that row writes the
        stream's state one position past its reply, inside its pages (``_lengthen_replies``), as a reply token would (the
        slot is retired behind it in stream order; ``s.fed`` counts that row, so ``keep_reply`` keeps the state there
        exactly)."""
        from .round_sampling import device_decided
        live, compact = self.inflight[0], self.inflight[2]
        if compact is None or self.e.graphs is None:
            return False
        current = self.decoding()
        if len(current) != len(live) or any(a is not b for a, b in zip(current, live)):
            return False
        return all(device_decided(s) and s.constraint is None and len(s.out) + 2 <= s.count for s in live)

    def _launch_ahead(self) -> None:
        """Launch the run-ahead successor of the batch in flight: same streams and rows, one position on, token ids
        on the device (F_AHEAD)."""
        e = self.e
        live, positions, old_entries = self.inflight[0], self.inflight[1], self.inflight[7]
        entries = [(slot, position, 1) for (slot, _, _), position in zip(old_entries, positions)]
        for s, (_, position, _) in zip(live, entries):
            s.fed = position + 1
        started, done = self._events()
        started.record()
        t0 = time.perf_counter()
        compact, rows, tokens = e.step(entries, [0] * len(entries), list(range(len(entries))),
                                       F_COMPACT | F_AHEAD | self.decode_math | self._draft_rows(live),
                                       sample=self._sample_words(live))
        done.record()
        self.ahead = (live, [entry[1] + 1 for entry in entries], compact, rows, None, t0,
                      (started, done, self._bucket(len(entries))), entries, tokens)

    def _collect(self):
        """Wait for the batch in flight; decide each stream's token: [(stream, [token] | None)]."""
        from providerone.cuda.tp_rows import greedy_tokens

        from .round_sampling import device_sampled
        live, positions, compact, rows, sampled, t0, (started, done, bucket), _, tokens = self.inflight
        self.inflight = None
        done.synchronize()
        self.rounds.add(bucket, started.elapsed_time(done))
        greedy = greedy_tokens(compact, len(live)) if compact is not None else None
        chosen_rows = sampled.choose() if sampled is not None else {}
        decided = []
        for g, s in enumerate(live):
            if s.done or self.streams.get(s.sid) is not s:
                continue                                    # ended/cancelled/yielded after this launch
            try:
                if s.forced is not None:
                    token = s.forced[len(s.out)]
                elif g in chosen_rows:
                    token = chosen_rows[g]
                else:
                    token, error = greedy[g]            # the packet's NaN/+inf/finite checks cover every row
                    if error is not None:
                        raise error
                    if device_sampled(s):
                        token = int(tokens[g])
                if isinstance(token, Exception):
                    raise token
                if s.probabilities is not None:
                    self._score(s, sampled.scored[g], positions[g] - 1, token)
                if s.constraint is not None:
                    s.constraint.advance([token])
                if s.history is not None:
                    s.history.extend([token])
                s.counted(1)
            except Exception as error:          # noqa: BLE001  (this request fails alone)
                s.error, s.done, s.finished = error, True, time.perf_counter()
                decided.append((s, None))
                continue
            decided.append((s, [token]))
        return decided

    def _choose(self, s, row, position) -> int:
        """Sample (or force) a reply's first token, at ``position``, from one full-vocabulary row; advance
        grammar/penalties. Every decoding stream waits here too: a keyed policy draws on the device
        (``DeviceSampler.packet``: ``sample_rows``' token without its whole-vocabulary sort on the host)."""
        from providerone.cuda.device_sampling import drawn, eligible
        from providerone.cuda.sampling import sample_rows, validate_rows
        if s.forced is not None:
            token = s.forced[0]
        else:
            if s.constraint is not None:
                row = row.clone()
                s.constraint.mask(row)
            if s.history is not None:
                row = s.history.apply(row, copy=s.constraint is None)
            if eligible(s.sampling):
                validate_rows(row, [position], s.sampling)
                (token, error), = drawn(self.e.full_sampler.packet(row, [position], [s.sampling]))
                if error is not None:
                    raise error
            else:
                token = sample_rows(row, [position], s.sampling)[0]
        if s.probabilities is not None:
            self._score(s, row, position - 1, token)
        if s.constraint is not None:
            s.constraint.advance([token])
        if s.history is not None:
            s.history.extend([token])
        return token

    @staticmethod
    def _score(s, logits, position, token):
        """Probabilities sink: log probability of ``token`` after ``position`` (+ top); a decode row's origin."""
        from providerone.cuda.tp_rows import score_token
        score_token(s, logits, position, token, "prompt-end" if position + 1 == len(s.prompt) else (0, 1))


class _Vector:
    """Rank 0's record of one verify vector from its launch to its collection. ``entries``: (slot, position, anchor)
    per lane (a run-ahead vector's: set when its predecessor is collected); ``device``: the lanes decided on the device
    with keyed draws; ``cut``: those of them drawn after the frame (``FixedVerifyOwner.note_draws``); ``logits``: the
    gathered rows of the ``full`` lanes; ``host``/``event``: its packets, proposals and those draws copied to pinned memory
    by ``readback``, again (``land``) once masks change them; ``accepted``: its device-decided counts, when its run-ahead
    successor committed them (``VerifyOutput.accepted``); ``kept``: by lane with a grammar, how many of its rows that keeps
    (``FixedDraftDecoder._mask``), or its error."""

    def __init__(self, live, entries, sequence, depth, device, full, cut, output, readback):
        self.live, self.entries, self.sequence = live, entries, sequence
        self.depth, self.width = depth, depth + 1
        self.device, self.full, self.cut, self.logits = device, full, cut, output.full_logits
        self.accepted, self.kept = None, {}
        self.masked = 0            # bit per lane whose rows a grammar masked (``draft_detail`` only)
        self.staged = None         # by lane, the copy its frame drafts from (``DraftDetail.staged``; None: not counted)
        self.land(output, readback)

    def land(self, output, readback):
        self.host, self.event = readback(output.packets, output.drafts[:len(self.live)],
                                         *((output.sampled,) if output.sampled is not None else ()))


class FixedDraftDecoder(Decoder):
    """D3 serving: one verify vector per scheduler turn, collected in that turn or, under run-ahead, in the next
    one while its successor (decided on the device) verifies."""

    vector = None              # the run-ahead vector in flight (``_Vector``), collected next turn
    copied_slots = None        # the verifier's ``copying``: slots with staged tokens; None: copy-ahead is off
    draft_detail = None        # ``draft_detail.DraftDetail`` under PROVIDERONE_DS41_DRAFT_DETAIL=1
    draft_record = None        # ``ds41_reject.Recorder`` under PROVIDERONE_DS41_DRAFT_RECORD

    def __init__(self, engine):
        super().__init__(engine)
        owner = engine._draft_verify
        self.draft_room = owner.depth
        self.verify_rounds_by_active = [0] * (owner.bucket + 1)
        # [width][k]: streams in vectors of ``width`` streams whose first k drafts were accepted (k <= that depth)
        self.accepted_by_active = [[]] + [[0] * (owner.depth_for(w) + 1) for w in range(1, owner.bucket + 1)]
        self.copied_slots = None if getattr(owner, "copies", None) is None else owner.copying
        self._draft_round_ms = None
        self.verifies = RoundCosts()        # GPU time of a verify vector per width (CUDA events)
        # Host counters for /stats: request admissions by outcome (full window, partial window, undrafted), lanes
        # of drafting requests that decoded in ordinary rounds, and window restarts announced to the ranks.
        self.draft_counts = {"admitted_full": 0, "admitted_partial_window": 0, "admitted_undrafted": 0,
                             "ordinary_lane_rounds": 0, "window_restarts": 0}
        from . import draft_detail
        if draft_detail.ENABLED:
            self.draft_detail = draft_detail.DraftDetail()
        self.draft_record = getattr(owner, "recorder", None)

    def _count(self, key, n=1):
        counts = getattr(self, "draft_counts", None)
        if counts is not None:
            counts[key] += n

    def _admitted(self, s):
        # The draft window reads the target's tapped hidden rows of the WINDOW positions before each anchor, which
        # neither KV pages nor prefix snapshots hold (refilling them would take a forward over those rows from an
        # exact earlier state). This prompt's own forward taps from ``fresh`` on: the uncached tail, nothing for an
        # exact repeat served from kept logits. A resume in place of the slot's own chain may still hold the rows
        # before it. Otherwise the window restarts at ``fresh``, as a stream resuming after rounds that stored no
        # rows restarts at its anchor, and refills as the reply drafts. A full window restarts at its first row when the slot's
        # window was restarted past it (the anchor of a continuation this resume rewinds), which would mask it.
        from .dspark_head import WINDOW

        n = len(s.prompt)
        blockers = draft_blockers(s)
        s.draft_seed = not blockers
        s.draft_stale, s.draft_window_from = False, None
        if self.draft_detail is not None:
            self.draft_detail.admitted(s)
        if s.draft_seed:
            lo, fresh = max(0, n - WINDOW), n if s.head is not None else s.pos
            if fresh > lo and not self.e._draft_verify.head.covers(s.slot, lo, fresh, n):
                s.draft_stale, s.draft_window_from = True, fresh
                if TRACE_DRAFT:
                    s.dspark_fallback = "partial_window"
            elif fresh and self.e._draft_verify.head.masks(s.slot, lo):    # a cold prompt's slot was just reset
                s.draft_window_from = lo
        self._count("admitted_undrafted" if blockers else
                    "admitted_partial_window" if s.draft_stale else "admitted_full")
        if s.draft_seed and self.copied_slots is not None:
            from threading import Thread

            from providerone.cuda.copy_ahead import CopySource
            from providerone.families.gemma4.sm70.prefix import compact

            # An image prompt's spans hold cache ids past the vocabulary (``vision.prefix_ids``), which no verify row
            # takes: its own tokens. ``place`` made a text prompt's compact ids unless it keeps no prompt point.
            ids = getattr(s, "prompt_ids", None) if s.vision is None else s.vision.compact or compact(s.vision.token_ids)
            s.copies = CopySource(compact(s.prompt) if ids is None else ids, s.count, COPY_MATCH)
            s.copied = None                     # (position, tokens) staged last (``_stage_copies``)
            # numpy work outside the GIL, about 0.13 us per token; until it returns the stream copies nothing
            Thread(target=s.copies.index, name="copy-index", daemon=True).start()
        if TRACE_DRAFT:
            s.dspark_admission = blockers

    def _text_chunk(self, s, start, stop, last, flags, **options):
        if s.draft_seed:
            from .dspark_head import WINDOW

            first = max(start, len(s.prompt) - WINDOW)
            if first < stop:
                options["tap_from"] = first - start
        return super()._text_chunk(s, start, stop, last, flags, **options)

    def _draft_entry(self, s):
        from .dspark_weights import BLOCK as DRAFT_BLOCK
        from .target import BLOCK

        e = self.e
        at = len(s.prompt) + len(s.out) - 1
        verify_end = at + e._draft_verify.depth + 1
        if (max(at + DRAFT_BLOCK, verify_end) > e.context
                or verify_end > len(e.target.pool.owned[s.slot]) * BLOCK):
            if TRACE_DRAFT:
                s.dspark_fallback = "insufficient_draft_room"
            return None
        return s.slot, at, s.out[-1]

    def _decode_groups(self):
        ready, ordinary, cancelled = [], [], []
        for s in self.decoding():
            if s.cancel is not None and s.cancel.is_set():
                s.done, s.finished = True, time.perf_counter()
                cancelled.append(s)
                continue
            entry = None
            if s.draft_seed and s.out:
                entry = self._draft_entry(s)
                if entry is None:
                    s.draft_seed = False            # its claim has no room for a whole frame more: target-only from here
            if entry is None:
                ordinary.append(s)
            else:
                ready.append((s, entry))
        bucket = self.e._draft_verify.bucket
        if len(ready) > bucket:
            # One verify vector holds ``bucket`` streams. Foreground streams draft first, then streams whose draft
            # window is current, in stream order; the others decode in this turn's ordinary batch and stay eligible.
            def rank(i):
                s = ready[i][0]
                return s.background, getattr(s, "draft_stale", False), i

            order = sorted(range(len(ready)), key=rank)
            chosen = set(order[:bucket])
            ordinary.extend(s for i, (s, _) in enumerate(ready) if i not in chosen)
            ready = [r for i, r in enumerate(ready) if i in chosen]
        return ready, ordinary, cancelled

    def _launch(self, live, pending):
        stored = self._draft_rows(live)
        for s in live:
            if s.draft_seed:
                if TRACE_DRAFT and getattr(s, "dspark_fallback", None) in (None, "partial_window"):
                    s.dspark_fallback = "ordinary_decode"
                if not stored:
                    # A round that writes no draft ring rows: the stream's next proposal restarts its window.
                    s.draft_stale, s.draft_window_from = True, None
                self._count("ordinary_lane_rounds")
        super()._launch(live, pending)
        if stored:
            self._stored(live)

    def _launch_ahead(self):
        live = self.inflight[0]
        stored = self._draft_rows(live)
        super()._launch_ahead()
        if stored:
            self._stored(live)
        else:
            for s in live:
                if s.draft_seed:
                    s.draft_stale, s.draft_window_from = True, None

    def _draft_rows(self, live) -> int:
        graphs = self.e.graphs
        return F_DRAFT_ROWS if graphs is not None and graphs.tapped(len(live)) and any(s.draft_seed for s in live) else 0

    def _stored(self, live) -> None:
        """The ordinary round just launched put its rows into the draft ring, each at its stream's newest position. A window
        that an earlier round left behind starts again at the first of them."""
        head = self.e._draft_verify.head
        for s in live:
            head.note_rows(s.slot, s.fed - 1, s.fed)        # an undrafted stream's too: they may have wrapped onto older rows
            if s.draft_seed and getattr(s, "draft_stale", False) and s.draft_window_from is None:
                s.draft_window_from = s.fed - 1

    def _restart_windows(self, ready):
        """Before a vector: streams resuming after rounds that stored no draft rows read only ring rows from
        their anchor (or the first row stored since) on; a newly admitted stream reads from the start ``_admitted`` chose (its
        uncached tail, or its full window)."""
        stale = []
        for s, entry in ready:
            start = getattr(s, "draft_window_from", None)
            if start is not None or getattr(s, "draft_stale", False):
                stale.append((s.slot, entry[1] if start is None else start))
                if self.draft_detail is not None:
                    self.draft_detail.restarted(s, entry[1], stale[-1][1])
        if stale:
            self._count("window_restarts", len(stale))
            self.e.announce(OP_DRAFT_WINDOW, len(stale), ids=[value for pair in stale for value in pair])
            for s, _ in ready:
                s.draft_stale, s.draft_window_from = False, None

    def _next_round_ms(self) -> float:
        """The device time to expect of a round over the streams that decode now."""
        live = self.decoding()
        drafted = min(sum(s.draft_seed for s in live), self.e._draft_verify.bucket)
        ordinary = len(live) - drafted
        return ((self.verifies.estimate(drafted) if drafted else 0.0)
                + (self.rounds.estimate(self._bucket(ordinary)) if ordinary else 0.0))

    def _lead(self) -> list:
        """``Decoder._lead`` behind the collection of a run-ahead vector still in flight: its tokens never wait for the
        group. The group leaves room for the round that follows it (``_group_ms``), which has not run yet."""
        if not self._leads():
            return []
        done = self._settle()
        self._draft_round_ms = self._next_round_ms()
        try:
            return done + super()._lead()
        finally:
            self._draft_round_ms = None

    def _round(self):
        finishing = self.finishing
        joining = finishing[0] if finishing is not None else None
        if self.vector is None and not ((joining is not None and joining.draft_seed)
                                        or any(s.draft_seed for s in self.decoding())):
            # Preserve the target-only run-ahead path when no draft lane can
            # join this turn.
            done = self._settle()
            return done + super()._round()
        import torch

        try:
            with torch.inference_mode():
                done = []
                if self.inflight is not None:
                    for s, chosen in self._collect():
                        if chosen is not None:
                            s.take(chosen, self._ends(s))
                        if s.done:
                            done.append(s)
                if finishing is not None:
                    self.finishing = None
                    if joining is not None:
                        done += self._filled(*finishing)
                vector, self.vector = self.vector, None
                if vector is not None:
                    done += self._continue(vector)
                    if self.vector is not None:
                        return done             # steady run-ahead: these lanes alone, no prompt work
                ready, ordinary, cancelled = self._decode_groups()
                done.extend(cancelled)
                if not ready:
                    self.e.settle_draft()
                filling = bool(self.filling) and not self._held()
                if ready:
                    self._restart_windows(ready)
                    live, entries = zip(*ready, strict=True)
                    started, ended = self._draft_events()
                    started.record()
                    # The round's own device time, as ordinary rounds measure theirs (``_collect``'s events
                    # bracket the step's launch): its verify queues behind the prompt group launched last turn, so
                    # host time around it would count that group too and shrink the next one (``_stop``), cutting
                    # prefill throughput by about a fifth. Its end is recorded at the launch (``_fixed_round``), not
                    # after the collect's host decisions, which the device idles through.
                    done += self._fixed_round(live, entries, ended)
                    ended.synchronize()             # the forward ended before the copies the collect waited for
                    self._draft_round_ms = started.elapsed_time(ended)
                    self.verifies.add(len(live), self._draft_round_ms)
                    if ordinary:
                        self._draft_round_ms += self.rounds.estimate(self._bucket(len(ordinary)))
                if ordinary:
                    self._launch(ordinary, {})
                self.grouped = False
                if filling:
                    done += self._fill()
                return done
        except BaseException as error:
            self.broken = error
            raise
        finally:
            self._draft_round_ms = None

    def drain_idle_work(self, purpose: str, *, live: bool = False) -> None:
        if self._settle():
            raise RuntimeError(f"{purpose} found a live decision at the drained verify boundary")
        super().drain_idle_work(purpose, live=live)

    def quiescent(self) -> bool:
        return self.vector is None and super().quiescent()

    def fence(self) -> list:
        """The run-ahead vector in flight is collected and the last vector's commit announced (``_settle``) before
        the ordinary fence."""
        done = self._settle()
        return done + super().fence()

    def drop(self, error=None) -> list:
        self.vector = None
        return super().drop(error)

    def _settle(self) -> list:
        """Before an ordinary turn or a drain: collect a run-ahead vector still in flight, then announce the last
        vector's commit if still pending (fails the cohort closed). Returns the streams that collection ended."""
        import torch

        self._check()
        try:
            done = []
            vector, self.vector = self.vector, None
            if vector is not None:
                with torch.inference_mode():
                    self._mask(vector)
                    done = self._collect_vector(vector)
            self.e.settle_draft()
            return done
        except BaseException as error:
            self.broken = error
            raise

    def _draft_events(self):
        events = getattr(self, "_draft_round_events", None)
        if events is None:
            import torch

            events = self._draft_round_events = (torch.cuda.Event(enable_timing=True),
                                                 torch.cuda.Event(enable_timing=True))
        return events

    def _prefill_round_ms(self):
        if self._draft_round_ms is not None:
            return self._draft_round_ms
        return super()._prefill_round_ms()

    def _stage_copies(self, live):
        """Before a vector of ``live``: on every rank, stage what may follow each stream's text (OP_DRAFT_COPY) where
        its last ``COPY_MATCH`` tokens occurred before (``CopySource``), unless the reply still follows the tokens
        staged last and these reach past every draft of the next two vectors. Tokens the reply no longer follows, or
        an earlier stream's, are forgotten: vectors without any take the verifier's shapes without copies."""
        if self.copied_slots is None:           # copy-ahead is off
            return
        from .dspark_graph import COPY_TOKENS

        reach = 3 * (self.e._draft_verify.depth + 1)
        for s in live:
            source = getattr(s, "copies", None)
            if source is None:
                continue
            base, staged = s.copied if s.copied is not None else (source.n, ())
            start = source.n - base
            source.extend(s.out[source.n - len(s.prompt):])
            at = source.n - base
            if staged and staged[start:at] == source.ids[base + start:base + at].tolist() and len(staged) - at >= reach:
                continue
            found = source.drafts(COPY_TOKENS)
            if found is None:
                if s.slot not in self.copied_slots:
                    s.copied = source.n, ()
                    continue
                found = ()
            s.copied, s.copy_matched = (source.n, found), source.matched(COPY_LONGEST) if found else 0
            self.e.announce(OP_DRAFT_COPY, s.slot, source.n, s.copy_matched, ids=found)       # updates ``copied_slots``

    def _fixed_round(self, live, entries, end):
        """Verify ``live`` at ``entries`` (slot, position, anchor), then collect the vector (``_continue``). ``end``,
        a timing event, is recorded behind the vector's device work (its results are copied beside the forward's
        stream, ``Readback``), before the collect."""
        self._stage_copies(live)
        vector = self._launch_vector(live, entries)
        end.record()
        return self._continue(vector)

    def _launch_vector(self, live, entries):
        from providerone.cuda.device_sampling import eligible, whole_row
        from .dspark_serving import sampled_draftable, verify_words

        e = self.e
        owner = e._draft_verify
        sequence, depth = owner.next_sequence, owner.depth_for(len(entries))
        count = len(entries)
        # Lanes choose on the device, under an active grammar's masks too (``_mask``): sampled lanes draw keyed tokens
        # (``device_sampling``), greedy lanes read the compact packet. Lanes of other sampling policies read their full
        # rows (gathered in vector order).
        device = [eligible(s.sampling) for s in live]
        full = sum(1 << i for i, s in enumerate(live) if not device[i] and sampled_draftable(s.sampling))
        sampled = sum(1 << i for i in range(count) if device[i])
        words = [verify_words(s) if on else () for s, on in zip(live, device)]
        output = e.announce(OP_DRAFT_VERIFY_BATCH, sequence, count, full, sampled,
                            ids=[*(value for entry in entries for value in entry), *(w for row in words for w in row)])
        cut = tuple(bool(row) and not whole_row(row) for row in words)
        return self._record(_Vector(tuple(live), tuple(entries), sequence, depth, device, full, cut, output, e.readback))

    def _tested(self, s, device) -> int:
        """How ``s``'s drafts are verified by rejection (``_run_draft_vector``'s rule; 0: they are not)."""
        from .dspark_serving import rejects, verify_words

        return rejects(verify_words(s)) if device and getattr(self.e, "draft_rejection", False) else 0

    def _record(self, vector):
        """``vector``, whose outputs the next frame may not overwrite before its copies have landed."""
        self.e._draft_verify.readback = vector.event
        if self.draft_detail is not None and vector.staged is None and self.copied_slots is not None:
            vector.staged = self.draft_detail.staged(vector.live, self.copied_slots)
        return vector

    def _continue(self, vector):
        """Launch ``vector``'s run-ahead successor when its lanes can only continue, then collect ``vector``."""
        self._mask(vector)
        if self._can_run_ahead_vector(vector):
            self._stage_copies(vector.live)
            self.vector = self._launch_vector_ahead(vector)
        return self._collect_vector(vector)

    def _mask(self, vector):
        """Before ``vector``, whose predecessor is collected, is decided: on every rank, the masks of its lanes' rows that a
        grammar constrains go onto them (OP_DRAFT_MASK), after which the device decides these lanes as any other, over the
        rows their grammars keep (``vector.kept``). The masks need the drafts alone, which the frame posts at its start
        (``FixedVerifyOwner.drafts``): the host works beside the forward."""
        import numpy as np

        e, count, width = self.e, len(vector.live), vector.width
        owner = e._draft_verify
        lanes = [i for i, s in enumerate(vector.live) if not (s.constraint is None or vector.full >> i & 1 or s.done
                                                              or s.cancel is not None and s.cancel.is_set())]
        pending = getattr(owner, "pending", None)
        if not lanes or pending is None or pending[0] != vector.sequence:
            return                                  # none, or settled by another operation, under its masks
        proposals = owner.drafts(vector.event)
        if proposals is None:
            if vector.event is not None:
                vector.event.synchronize()
            proposals = vector.host[1].tolist()
        index, masks = [-1] * (count * width), []
        for i in lanes:
            drafts = proposals[i]
            if drafts[-1] < 0:                      # the drafts this frame verifies (``shared_rows``)
                del drafts[drafts.index(-1):]
            try:
                window = vector.live[i].constraint.window([vector.entries[i][2], *drafts], range(-1, len(drafts)))
            except Exception as failed:             # this stream's alone, raised as it is decided
                vector.kept[i] = failed
                continue
            # A linear chain loses only a suffix: drafts the grammar refuses, or past its end.
            vector.kept[i] = len(window.tokens)
            if window.rows:
                vector.masked |= 1 << i
            for row, bits in zip(window.rows, window.bits if window.rows else (), strict=True):
                index[i * width + row] = len(masks)
                masks.append(bits)
        if masks:
            rows = np.zeros((len(masks), e.vocab // 32), dtype=np.int32)        # past the grammar's tokens: never allowed
            words = min(rows.shape[1], len(masks[0]))
            rows[:, :words] = np.stack(masks)[:, :words]
            vector.land(e.announce(OP_DRAFT_MASK, vector.sequence, count, len(rows), ids=index, masks=rows), e.readback)
            self._record(vector)

    def _can_run_ahead_vector(self, vector) -> bool:
        """``vector`` (uncollected, after ``_mask``) is the only work and each lane can only continue whatever it decides:
        every live stream is one of its lanes, each decided on the device (greedy or keyed draws, no failed grammar), not
        cancelled, with more room than a block and draft room for the successor's block; no prompt runs (background ones
        may wait, ``_held``)."""
        from .dspark_graph import MAX_END_TOKENS
        from .dspark_weights import BLOCK as DRAFT_BLOCK
        from .target import BLOCK

        e = self.e
        owner = e._draft_verify
        pending = getattr(owner, "pending", None)
        if (vector.full or pending is None or pending[0] != vector.sequence or owner.decided is not None
                or self.finishing is not None or self.inflight is not None or len(self.eos) > MAX_END_TOKENS
                or self.filling and not self._held()):
            return False
        lanes = {id(s) for s in vector.live}
        if any(id(s) not in lanes for s in self.decoding()):
            return False
        for i, (s, (slot, at, _)) in enumerate(zip(vector.live, vector.entries, strict=True)):
            end = at + vector.width                  # the successor's furthest anchor position
            if (s.done or s.waiting or (s.cancel is not None and s.cancel.is_set()) or not s.draft_seed
                    or isinstance(vector.kept.get(i), Exception) or s.count - len(s.out) <= vector.width
                    or max(end + DRAFT_BLOCK, end + owner.depth + 1) > e.context
                    or end + owner.depth + 1 > len(e.target.pool.owned[slot]) * BLOCK):
                return False
        return True

    def _device_rule(self, vector):
        """(rooms, stops, end tokens) of a device decision of ``vector`` after ``_mask`` (``FixedVerifyOwner._accept``).
        Nothing is committed of a lane that ended, was cancelled or whose grammar failed."""
        def room(i, s):
            left = s.count - len(s.out)
            kept = vector.kept.get(i, left)
            if s.done or s.cancel is not None and s.cancel.is_set() or isinstance(kept, Exception):
                return 0
            return min(kept, left)

        every = (1 << len(self.eos)) - 1
        return (tuple(room(i, s) for i, s in enumerate(vector.live)),
                tuple(every if s.stop_eos else 0 for s in vector.live), self.eos)

    def _settle_rule(self, vector):
        """What settles the run-ahead ``vector`` before another operation (``DS41Engine.settle_draft``): its device
        decision, under its masks."""
        import torch

        with torch.inference_mode():
            self._mask(vector)
        return (vector.sequence, *self._device_rule(vector))

    def _launch_vector_ahead(self, vector):
        """Every rank decides ``vector`` on the device and verifies its lanes' next blocks (OP_DRAFT_VERIFY_AHEAD)."""
        e = self.e
        rooms, stops, ends = self._device_rule(vector)
        # Its rows are staged on the device: every rank replays the index class for the furthest rows the lanes can
        # reach from their located positions (``FixedVerifyOwner.ahead_end``).
        end = e._draft_verify.ahead_end()
        if end is None:
            raise RuntimeError("a DSpark run-ahead verify needs the located positions of the vector in flight")
        output = e.announce(OP_DRAFT_VERIFY_AHEAD, vector.sequence + 1, len(vector.live), len(ends), end,
                            ids=[*(v for pair in zip(rooms, stops) for v in pair), *ends])
        vector.accepted = output.accepted
        return self._record(_Vector(vector.live, None, vector.sequence + 1, vector.depth, vector.device, 0, vector.cut,
                                    output, e.readback))

    def _collect_vector(self, vector):
        """Wait for ``vector``'s landed results, decide each lane on the host and publish. A vector whose commit
        ran on the device (its run-ahead successor, or ``OP_DRAFT_COMMIT_DEVICE``) must have decided every
        uncancelled lane exactly so; otherwise the counts commit in the next verify or an acknowledged commit."""
        from .dspark_graph import packet_draws, packet_rows, refuse_poisoned
        from .dspark_serving import decide, decide_sampled
        from providerone.cuda.sm70.ds41_reject import resolve_block
        from providerone.cuda.tp_rows import greedy_tokens

        e = self.e
        owner = e._draft_verify
        live, entries, count, depth, width = vector.live, vector.entries, len(vector.live), vector.depth, vector.width
        if vector.event is not None:
            vector.event.synchronize()
        compact, proposals = packet_rows(vector.host[0]), vector.host[1].tolist()
        refuse_poisoned(compact)               # every rank's status after this vector and its carried commit
        choices = greedy_tokens(compact[:, :count * width], count * width)
        draws = packet_draws(vector.host[0].numpy()).tolist() if any(vector.device) else None
        later = iter(vector.host[2].tolist()) if any(vector.cut) else None
        ended = [s.done for s in live]         # a lane that ended before this run-ahead vector was collected
        resolved = []
        full_at = 0
        for i, (s, (_, at, anchor), drafts) in enumerate(zip(live, entries, proposals, strict=True)):
            chosen = error = None
            rows = choices[i * width:(i + 1) * width]
            if vector.device[i]:                # the packet's NaN/+inf/finite errors stay with each row
                own, broken = ((islice(later, width), [False] * width) if vector.cut[i] else
                               resolve_block(draws[i * width:(i + 1) * width], drafts))
                rows = [(token, RuntimeError("DeepSeek DSpark block verification picked no token") if bad else error)
                        for token, bad, (_, error) in zip(own, broken, rows, strict=True)]
            logits = None
            if vector.full >> i & 1:
                logits = vector.logits[full_at:full_at + width]
                full_at += width
            if drafts[-1] < 0:                  # the drafts this frame verified (``shared_rows``), and their rows
                del drafts[drafts.index(-1):]
                rows = rows[:len(drafts) + 1]
                logits = None if logits is None else logits[:len(drafts) + 1]
            if not ended[i] and (s.cancel is None or not s.cancel.is_set()):
                try:
                    room, eos = s.count - len(s.out), self._ends(s)
                    if logits is None:
                        kept = vector.kept.get(i, len(rows))
                        if isinstance(kept, Exception):
                            raise kept
                        chosen = decide(rows[:kept], anchor, drafts[:kept - 1], room, eos)
                    else:
                        chosen = decide_sampled(s.sampling, logits, anchor, drafts, at, room, eos, s.constraint)
                    if s.constraint is not None and (s.cancel is None or not s.cancel.is_set()):
                        s.constraint.advance(chosen)
                except Exception as failed:  # Fail this stream alone and settle the rest of the vector.
                    error = failed
            resolved.append((chosen, error))
        cancelled = [not ended[i] and s.cancel is not None and s.cancel.is_set() for i, s in enumerate(live)]
        for i in range(count):
            if cancelled[i]:
                resolved[i] = (None, None)
        counts = [len(chosen) if chosen is not None else 0 for chosen, _ in resolved]
        committed = None                       # the device's counts, when the device committed this vector
        if vector.accepted is not None:
            host, event = vector.accepted
            if event is not None:
                event.synchronize()
            committed = host.tolist()
        elif owner.device_settled is not None and owner.device_settled[0] == vector.sequence:
            committed, owner.device_settled = list(owner.device_settled[1]), None
        if committed is not None:
            if any(c != n and not cancelled[i] for i, (c, n) in enumerate(zip(committed, counts))):
                raise RuntimeError(f"DeepSeek DSpark device decisions {committed} differ from the host's {counts}")
            counts = committed                 # a cancelled lane keeps what the device committed (s.fed below)
        else:
            # The counts commit inside the next verify of these slots, or in an acknowledged commit before any
            # other operation (``DS41Engine.announce``); publication needs only this vector's clean status rows.
            owner.decide(vector.sequence, tuple((slot, n) for (slot, _, _), n in zip(entries, counts, strict=True)))
        for s, (slot, at, _), n, gone in zip(live, entries, counts, ended, strict=True):
            if not gone:
                s.fed = at + n                 # the anchor and accepted drafts are committed
                owner.head.note_rows(slot, at, s.fed)   # their ring rows (the verify block's kept rows)
        self.verify_rounds_by_active[count] += 1
        histogram = self.accepted_by_active[count]

        finished = []
        for i, (s, (chosen, error), drafts, gone) in enumerate(zip(live, resolved, proposals, ended, strict=True)):
            if gone:
                continue
            if chosen is None or error is not None:     # an error past the choice (its grammar's): nothing is published
                s.error, s.done, s.finished = error, True, time.perf_counter()
            else:
                kept = 0
                while kept < min(len(chosen), len(drafts)) and chosen[kept] == drafts[kept]:
                    kept += 1
                histogram[kept] += 1
                if self.draft_detail is not None:
                    masked = s.constraint is not None and bool((vector.masked | vector.full) >> i & 1)
                    tested = self._tested(s, vector.device[i])
                    self.draft_detail.collected(s, count, entries[i][1], len(chosen), len(drafts), kept, masked, tested=tested)
                if len(chosen) <= len(drafts) and chosen[-1] == drafts[len(chosen) - 1]:
                    s.accepted += 1
                s.counted(len(drafts) + 1)
                s.take(chosen, self._ends(s))
                if vector.staged is not None:
                    self.draft_detail.copied(s, count, entries[i][1], len(chosen), drafts, kept, depth, vector.staged[i],
                                             masked, tested=tested)
            if s.done:
                finished.append(s)
        successor = self.vector
        if successor is not None and successor.sequence == vector.sequence + 1:
            # The successor verifies each lane where the device committed this vector: its anchor is the last
            # chosen token (an uncancelled lane's host choice equals the device's).
            successor.entries = tuple((slot, at + n, chosen[-1] if chosen else anchor)
                                      for (slot, at, anchor), n, (chosen, _) in zip(entries, counts, resolved))
            owner.locate({slot: at for slot, at, _ in successor.entries})
            # Another operation before its collection settles it by the device's decision.
            owner.settle_rooms = partial(self._settle_rule, successor)
        if any(chosen is None for chosen, _ in resolved) or finished:
            e.settle_draft()                # an ending slot is read, kept or reused before any later verify
        return finished


class LoadAdaptiveDraftDecoder(FixedDraftDecoder):
    """Use the ordinary scheduler for a loaded cohort while retaining its DSpark state."""

    def __init__(self, engine, bypass_width, fill_bypass_width=None):
        super().__init__(engine)
        self.draft_bypass_width = bypass_width
        self.draft_fill_bypass_width = bypass_width if fill_bypass_width is None else fill_bypass_width
        self.draft_bypass_rounds = 0

    def _bypasses(self) -> bool:
        """Whether the round over the streams and prompts here now runs without drafts."""
        # The width counts filling prompts (the paused/finishing one included), so a cold wave counts from
        # admission; background prompts beside a foreground stream count as none: their few short groups leave the
        # rounds as they are. The scheduler owns both collections, with no pending verify across turns.
        # The fill width applies to a long fill: a prompt chunk paused across turns (``_stop``), or a prompt with
        # more than a chunk cap of rows left (its chunk boundaries too). A prompt whose chunk runs within one turn
        # (a cached resume's short tail) leaves the decoding streams drafting.
        decoding = self.decoding()
        beside = self.turns.foreground(decoding)
        filling = [s for s in self.filling if not (beside and s.background)]
        long_fill = any(s.sid in self.paused or len(s.prompt) - s.pos > self.e.prompt_rows for s in filling)
        limit = self.draft_fill_bypass_width if long_fill else self.draft_bypass_width
        return limit <= sum(s.cancel is None or not s.cancel.is_set() for s in chain(decoding, filling))

    def _next_round_ms(self) -> float:
        return Decoder._prefill_round_ms(self) if self._bypasses() else super()._next_round_ms()

    def _round(self):
        if self._bypasses():
            # Their rows go into the draft ring (``_stored``): the windows go on. Run-ahead uses those same lanes.
            done = self._settle()
            done += Decoder._round(self)
            self.draft_bypass_rounds += 1
            return done
        # The fixed scheduler collects any ordinary replay before restarting windows and verifying.
        return super()._round()
