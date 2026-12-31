"""Gemma 4 26B-A4B on eight V100s: TP8/ETP4 ranks driven by rank 0, up to ``--parallel`` streams together.

Rank 0 owns the HTTP App, the shared CUDA Scheduler (providerone.cuda.scheduler: admission queue, cancellation,
per-request delivery on the caller's thread) and this provider's ``Decoder``: KV slots, prompt chunks and
batched decode rounds. Ranks 1-7 run ``follow``. Every model operation is announced to the followers through
the same-host control pipes as one small frame before rank 0 issues its own identical kernels and collectives,
so all ranks submit the same NCCL sequence. Followers never sample.

Memory: every slot has sliding-window rings from startup; a stream's full-attention caches (target and drafter)
are attached at admission with the capacity its prompt and reply may reach, and detached when it finishes.
Admission takes a slot and its bytes from a ledger whose budget is the smallest free memory over the ranks after
warm-up, graph capture and the measured prompt transient; a request that does not fit waits (``NoRoom``) until
a stream finishes.
"""

from __future__ import annotations

import array
import os
import struct
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from providerone.cuda.geometry import DECODE_GAP_MS, UnitCosts, group_target, layer_groups
from providerone.engine.draft_acceptance import accepted_prefix as _accepted

from .ops import (
    OP_AHEAD,
    OP_ATTACH,
    OP_BATCH,
    OP_COMPANION,
    OP_COPY,
    OP_DETACH,
    OP_DROP,
    OP_FORWARD,
    OP_GROW,
    OP_HPERSIST,
    OP_HRESTORE,
    OP_HSPILL,
    OP_LAYERS,
    OP_RESTORE,
    OP_SNAP,
    OP_STOP,
    OP_TOWER,
    T_ENCODE,
    T_FREE,
)
from .prefix import PrefixOwner
from .prefix_host import BLOCK_BYTES, _to_slab

F_LOGITS_LAST, F_APPEND, F_SCORE = 2, 4, 16
# OP_FORWARD: the chunk holds whole visual blocks; the payload's ids are followed by (tower handle, chunk row) pairs
# whose features replace those rows (``_forward``), and its rows >= the vocabulary are their prompt-cache ids.
F_VISION = 32
STOP_SHIFT = 8                  # OP_FORWARD flags >> STOP_SHIFT: the layer a split prompt forward pauses at (0: all)
# Most rows one teacher-forced head + score block takes (Decoder scored chunks; near-equal blocks of a chunk): bounds
# the persistent vocabulary-shard logits scratch (128 KiB per row) and the scoring temporaries to this many rows
# instead of --prefill-rows (DeepSeek-V4.1's chunked score, SCC aa21d91d, at this lane's step size).
SCORE_ROWS = 256
MAX_STREAMS = 32
SAFETY = 1 << 30                # bytes left free per rank beyond the measured prompt transient
RING_SHARE = (1, 16)            # default keep_slots: all slots' target rings in this share of the free memory
_HEAD = struct.Struct("<qqqqq")  # op, a, b, c, d
PIPE_TIMEOUT = 600.0
TRACE = os.environ.get("P1_GEMMA_ROUND_TRACE") == "1"     # diagnostic: per-shape round timing lines on rank 0
# OP_BATCH device draw records: segment, kind, the policy's 9 control words (device_sampling WORDS / TOP_K_WORDS)
DRAW_KEYED, DRAW_TOP_K = 0, 1
DRAW_RECORD = 11
LANE = "Gemma 4 SM70: "         # log prefix (pin_agreed, kv_persist)
# Drafting bypass while a prompt fills long (DeepSeek-V4.1's rule until 2026-12-22): from this
# many admitted requests (decoding and filling), drafting streams take serial rounds (their taps keep the drafter
# context) while a prompt chunk is paused across rounds or a prompt has more than ``--prefill-rows`` rows left, so the
# cheaper serial round leaves the layer groups more of the decode gap. DeepSeek-V4.1 measured its value on DSpark
# (removing it cost 2.2% matrix prefill, C2/C4 4-8%, TTFT +10%); Gemma 4 V100 screen (2026-12-09): C2/4/8 16K newcomers
# decode +2.4%, TTFT 3.92 -> 3.71 s.
DRAFT_FILL_BYPASS_WIDTH = 2
DRAFT_FILL_BYPASS_WIDTH_ENV = "PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_FILL_BYPASS_WIDTH"


# Verify rows by batch width (DeepSeek-V4.1's per-width DSpark depth, ``depth_for``): a DFlash round over a bucket of at
# least WIDE_DRAFT_BUCKET streams verifies at most WIDE_DRAFT_ROWS rows per stream (one draft), a bucket of at least
# MID_DRAFT_BUCKET at most MID_DRAFT_ROWS, and narrower buckets --draft-rows (default 6: these buckets choose 3 to 6 rows
# per round, ``Decoder._depth``). Gemma 4 V100 screen (2026-12-09, --parallel 32, one session per arm against two at 3
# rows): 2 rows decoded 4-8% faster at 16K from C8 to C32 (C1 -10%), 4 rows lost from C8 up; a bucket of 8 at 2 rows is
# one 16-row tile, which always drafts. D11 (2026-12-19, sampled, A B B A against 3 rows everywhere): adaptive 3/4 rows
# decoded C1 +4.2% and C2 +6.9% but C4 -0.5% and C6 -2.8%, so buckets of 3 to 6 keep 3 rows.
WIDE_DRAFT_BUCKET, WIDE_DRAFT_ROWS = 8, 2
MID_DRAFT_BUCKET, MID_DRAFT_ROWS = 3, 3
# D11b screen (2026-12-19, 8x V100, image of 5f03c950, sampled C1/C2 against 4 rows, one session each): 5 rows
# 1.030/1.032, 6 1.031/1.049, 7 1.025/1.041, 8 1.026/1.028.
DEFAULT_DRAFT_ROWS = 6
DRAFT_ROWS_ENV = "PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_ROWS"


def draft_rows(block: int, widths) -> dict[int, int]:
    """Verify rows of a DFlash round by bucket width (``widths``), at most ``block`` (--draft-rows): the built-in
    rule, or PROVIDERONE_GEMMA_EXPERIMENT_DRAFT_ROWS="r1,r2,...", the rows of a bucket of 1, 2, ... streams (the last
    entry for every wider bucket), each 2..block. Read once at startup."""
    value = os.environ.get(DRAFT_ROWS_ENV)
    if value is None:
        return {w: block if w < MID_DRAFT_BUCKET else min(block, MID_DRAFT_ROWS if w < WIDE_DRAFT_BUCKET
                                                         else WIDE_DRAFT_ROWS) for w in widths}
    parts = value.split(",")
    if not 1 <= len(parts) <= MAX_STREAMS or any(part not in map(str, range(2, block + 1)) for part in parts):
        raise ValueError(f"{DRAFT_ROWS_ENV} must list 1 to {MAX_STREAMS} row counts from 2 to --draft-rows {block}, "
                         "comma-separated (the rows of a bucket of 1, 2, ... streams)")
    return {w: int(parts[min(w, len(parts)) - 1]) for w in widths}


# Adaptive DFlash depth (``Decoder._depth``): a stream's draft acceptance as decayed counts of drafts kept and
# rejected, from a prior of 2 kept to 1 rejected (2/3, production's measured conditional acceptance on 2026-12-19),
# each round's counts weighted 1 and earlier ones decayed by ACCEPT_DECAY (about the last 10 rounds).
ACCEPT_PRIOR = (2.0, 1.0)
ACCEPT_DECAY = 0.9
MIN_DEPTH_ROWS = 3                  # the shallowest adaptive depth: buckets of more verify rows adapt from it up
# Lookup rounds (prompt lookup decoding, ``Decoder._depth``): buckets whose rows fit one 16-row tile also verify
# LOOKUP_ROWS rows of host-staged copy proposals (``lookup.CopyLookup``: what followed the last LOOKUP_MATCH tokens'
# most recent earlier occurrence in the prompt and reply). A stream's copy acceptance is learned at every round
# collected, DFlash and run-ahead rounds included (decayed counts like ``acceptance``, from LOOKUP_PRIOR): the
# proposal at the round's anchor against the tokens the round chose, so a copy run is found while DFlash rounds
# decode it. A 16-row round attends in two 8-row parts (``target.Layout`` split): its rows' scores are bitwise a
# serial step's (the unsplit 16-row tiling, 256-key chunks, differed by up to 1e-3 and changed a reply); it decoded a
# copy-heavy reply 1.28x faster than 8-row rounds alone (2026-12-19).
LOOKUP_ROWS = (8, 16)
LOOKUP_MATCH = 5
LOOKUP_PRIOR = (1.0, 1.0)


def fill_bypass_width() -> int:
    """The fill bypass width: DRAFT_FILL_BYPASS_WIDTH, or its experiment override (1 to MAX_STREAMS; a width above
    ``--parallel`` never bypasses), read once at startup."""
    value = os.environ.get(DRAFT_FILL_BYPASS_WIDTH_ENV)
    if value is None:
        return DRAFT_FILL_BYPASS_WIDTH
    if value not in map(str, range(1, MAX_STREAMS + 1)):
        raise ValueError(f"{DRAFT_FILL_BYPASS_WIDTH_ENV} must be an integer from 1 to {MAX_STREAMS}")
    return int(value)


class Gemma4SM70Engine:
    tp = 8
    concurrent = True
    supports_canonical_prefix_archive = False
    supports_teacher_forcing = True
    penalties_supported = True

    def __init__(self, model_dir: Path, *, rank: int, tp: int, master: str, master_port: int,
                 context: int | None = None, context_explicit: bool | None = None, drafter: str = "",
                 drafter_bits: int = 8, depth: int | None = None, no_drafts: bool = False, streams: int = 1,
                 eos_token_ids=None, chat_template_file=None, chat_template_name=None, graphs: bool = True,
                 keep_slots: int | None = None, prefix_host_bytes: int | None = None,
                 prefix_value_halflife: float | None = None,
                 prefix_pin_ttl: float | None = None, prefix_pin_slots: int | None = None,
                 prefix_pin_fraction: float | None = None,
                 queue_timeout_s: float | None = None, kv_format: str = "fp16",
                 kv_persist_dir: Path | None = None, kv_persist_max_bytes: int | None = None,
                 vision: bool = False, companions=None) -> None:
        import torch

        from providerone.checkpoint_metadata import read_config
        from providerone.cuda.comm import open_comm
        from providerone.token_metadata import resolve_eos

        from . import weights as W
        from .graphs import (
            MODE_DEPTH,
            MODE_ROUND,
            MODE_SERIAL,
            MODE_SERIAL_TAPS,
            Shape,
            buckets,
            depth_mode,
            looks_up,
            lookup_mode,
        )
        from .target import CHUNK, DECODE_ROWS, Target, prompt_rows

        if tp != W.WORLD or not 0 <= rank < tp:
            raise ValueError("Gemma 4 SM70 serving requires --tp 8 (TP8 attention/dense, ETP4 experts)")
        if type(streams) is not int or not 1 <= streams <= MAX_STREAMS:
            raise ValueError(f"Gemma 4 SM70 serves --parallel 1 to {MAX_STREAMS}")
        raw = read_config(model_dir)
        text = raw.get("text_config") or raw
        native = int(text["max_position_embeddings"])
        self.context_window = native if not context else min(int(context), native)
        self.rank, self.world = rank, tp
        self.streams = streams
        self.prompt_rows = PROMPT_ROWS = prompt_rows()     # --prefill-rows (identical environment on every rank)
        frontend = None
        if vision:
            # Image/video input: the CPU processor (rank 0's server frontend; it needs the media stack, so a missing
            # TorchVision fails here, before any collective) and every visual block within one prompt chunk.
            from ..cuda.vision import GemmaVisionProcessor, processor_geometry
            from .vision import longest_block
            if PROMPT_ROWS < longest_block(processor_geometry(model_dir)):
                raise ValueError(f"Gemma 4 SM70 --vision needs --prefill-rows of at least "
                                 f"{longest_block(processor_geometry(model_dir))} (one visual block per prompt chunk)")
            if rank == 0:
                frontend = GemmaVisionProcessor.from_directory(model_dir)
        torch.cuda.set_device(0)
        # Growable allocator segments from the first device allocation, as DeepSeek-V4.1 (1fd9a672): with fixed
        # segments small persistent tensors pin split segments whose free remainder the KV budget's free-memory sample
        # cannot use (DS41: 51-94 MB per GPU stranded; growable: none, +1.0-1.4% KV, speed unchanged), and this lane's
        # full-attention caches of many sizes attach and detach at admission (Qwen 3.5's reason for the same setting).
        # The small-gather/bulk mailboxes and NCCL buffers are outside the PyTorch allocator; the pinned host slab is
        # host memory.
        torch._C._accelerator_setAllocatorSettings("expandable_segments:True")
        # The NVLink small all-gather for the per-layer FP32 decode partials is this provider's measured default
        # (6.2 -> 5.0 ms per serial step); every rank sets the same value before the communicator opens.
        os.environ.setdefault("P1_SMALL_GATHER_BYTES", "262144")
        # row_reduce/fp32_rows: the bulk mailbox of the decode rows' FP32 all-reduce (Target._reduce)
        self.comm = open_comm(rank, tp, master or "127.0.0.1", master_port, row_reduce=True, fp32_rows=True)
        self.w = W.load(model_dir, rank, vision=bool(vision))
        self.snaps = {}                           # prefix snapshot id -> (target rings, drafter rings) on this rank
        # Host prefix tier (prefix_host.py, on by default; --prefix-host-bytes 0 disables): one pinned slab per rank,
        # allocated before the KV budget and the HTTP host pool are measured; host entry id -> its tensors' slab
        # regions on this rank. Unset: Flash Next's default (prefix_host.default_bytes: 64 GiB across the ranks, at
        # most a quarter of the host's MemAvailable), agreed as the smallest rank's choice (every rank must lay out
        # identical blocks).
        if prefix_host_bytes is not None and (type(prefix_host_bytes) is not int or prefix_host_bytes < 0):
            raise ValueError("prefix_host_bytes must be a nonnegative byte count")
        from providerone.families.qwen4_exp.cuda.prefix_index import checked_halflife
        self.prefix_value_halflife = checked_halflife(prefix_value_halflife)     # prefix retention (rank 0 decides)
        from providerone.families.qwen4_exp.cuda.prefix_pins import checked_pins
        self.prefix_pin = checked_pins(prefix_pin_ttl, prefix_pin_slots, prefix_pin_fraction)   # session pins
        # Per rank, a power of two (pinned_slab_bytes: the pinned allocator rounds up to one, so this is the bytes
        # actually pinned) of at least one 2 MiB block.
        from providerone.families.qwen4_exp.cuda.prefix_host import default_bytes, pin_agreed, pinned_slab_bytes
        explicit = prefix_host_bytes is not None
        if not explicit:
            prefix_host_bytes = default_bytes()
        mine = torch.tensor([pinned_slab_bytes(prefix_host_bytes // tp)], dtype=torch.int64, device="cuda")
        agreed = torch.empty(tp, dtype=torch.int64, device="cuda")
        self.comm.all_gather(mine, agreed)
        self.host_per_rank = int(agreed.min())
        self.host_slab = None
        if self.host_per_rank:                    # rank-agreed, so every rank takes this branch and its all-gather
            def every_rank(ok):
                return [row[0] for row in self._gather_ints([ok])]

            slab = pin_agreed(lambda: torch.empty(self.host_per_rank, dtype=torch.uint8, pin_memory=True),
                              every_rank, self.host_per_rank, explicit=explicit, requested=prefix_host_bytes,
                              rank=rank, lane=LANE)
            if slab is None:
                self.host_per_rank = 0
            else:                                 # one fixed pinned chunk (cuda.host_arena; kv_persist restores in it)
                from providerone.cuda.host_arena import HostArena
                self.host_slab = HostArena.of(slab)
        self.host_layout, self.host_extents = {}, {}    # prefix_host entries' snapshots, row extents
        # Slots: the live streams', ``keep_slots`` more for kept prefix chains (idle conversations, resumed in place
        # from VRAM), and the last one pads graph batches. Each slot's rings exist from startup, while a kept chain's
        # full caches come from the KV budget, so the slot count, not the budget, caps how many conversations stay
        # hot. Unset: as many slots as fit their target rings into RING_SHARE of the device memory free after the
        # weights (the smallest rank's count; at least max(8, streams) kept; rings stay FP16 for every --kv-dtype).
        if keep_slots is None:
            from .target import ring_slot_bytes
            free = torch.tensor([torch.cuda.mem_get_info()[0]], dtype=torch.int64, device="cuda")
            every = torch.empty(tp, dtype=torch.int64, device="cuda")
            self.comm.all_gather(free, every)
            fit = int(every.min()) * RING_SHARE[0] // RING_SHARE[1] // ring_slot_bytes(self.w, PROMPT_ROWS)
            keep_slots = max(8, streams, fit - streams - 1)
        if type(keep_slots) is not int or keep_slots < 0:
            raise ValueError("keep_slots must be a nonnegative integer")
        self.keep_slots = keep_slots
        slots = streams + keep_slots + 1
        self.pad = slots - 1
        self.target = Target(self.w, self.comm, context=self.context_window, slots=slots, kv_format=kv_format,
                             prompt_rows=PROMPT_ROWS)
        # --vision: this rank's TP8 part of the tower (vision.py: heads/intermediate rows sharded, FP16 operands, FP32
        # all-reduce through the target's prompt collective), loaded before the KV budget is measured, so the budget
        # pays for it. Every rank encodes each frame in step (``_tower``) and holds the same features.
        self.vision = None
        self.tower_spans = {}                 # tower handle -> one frame's features (every rank) until its chunk
        self.next_handle = 0                  # rank 0
        self._pixels = None                   # rank 0: the frame ``_tower`` broadcasts next
        if vision:
            from ..cuda.vision import processor_geometry
            from . import vision as V
            tensors, projector = self.w.vision
            self.w.vision = None
            self.vision = V.TPGemmaVision(raw, tensors, projector, rank=rank, world=tp,
                                          reduce=self.target.all_reduce, frontend=frontend,
                                          geometry=processor_geometry(model_dir))
        # The embedding model and the reranker (--embedding-model, --rerank-model): a TP8 part on every rank, paid by the
        # KV budget as the tower.
        self.companions = self.companion_work = None
        if companions is not None:
            from providerone.companions.worker import Companions

            self.companions = Companions(companions, rank=rank, world=tp, device=self.target.device,
                                         reduce=self._companion_sum,
                                         broadcast=lambda tensor: self.comm.broadcast(tensor, 0))
            self.comm.ready("companion-weights")        # a sum's kernels would spin until the last rank has
            self.companions.record()
        self.vocab = self.w.config.vocab
        self.head = None
        self.block = 1
        if drafter and not no_drafts:
            from .dflash import DFlash
            block = DEFAULT_DRAFT_ROWS if depth is None else depth + 1
            self.head = DFlash(drafter, self.target, context=self.context_window, block=block, bits=drafter_bits,
                               slots=slots)
            self.block = block
        self.layer_count = len(self.w.layers)
        self.part = None                # a paused prompt forward (_forward/_layers), identical on every rank
        self.layer_marks = None         # rank 0: per-layer CUDA events of prompt forwards (Decoder part sizing)
        self.max_rows = self.block
        self.max_draft = self.block - 1
        # DFlash verify rows by bucket width (``draft_rows``); ``block`` stays the widest (capacity, rings, snapshots)
        self.round_rows = draft_rows(self.block, buckets(streams)) if self.head is not None else {}
        self._gather = torch.empty(tp * 16 * self.target.shard, dtype=torch.float32, device="cuda")
        from providerone.cuda.control_pipes import ControlPipes
        self.pipes = ControlPipes(self.comm.store, rank, tp, timeout_s=PIPE_TIMEOUT)
        if rank == 0:
            from providerone.cuda.chat_template import prepare_chat_template
            self.chat_template = prepare_chat_template(model_dir, template_file=chat_template_file,
                                                       template_name=chat_template_name)
            self.eos = resolve_eos(model_dir, text.get("eos_token_id"), vocab_size=self.vocab,
                                   override=eos_token_ids)
            if sorted(self.pipes.piped()) != list(range(1, tp)):
                raise RuntimeError("Gemma 4 SM70 requires all eight ranks on one host (control pipes)")
        # Startup runs identically on every rank (collectives), without control frames.
        self._attach(self.pad, PROMPT_ROWS + CHUNK)
        self.shapes = {}
        # Per shape, its last round (every rank): (streams, compact packet, proposals, device draws), the device
        # source of a run-ahead successor (``_ahead``). Valid until the shape's next replay, which only that successor
        # or a later host-staged round of the shape issues (prompt forwards and tails never replay a shape).
        self.last = {}
        modes = (MODE_SERIAL, MODE_ROUND, MODE_SERIAL_TAPS) if self.head is not None else (MODE_SERIAL,)
        for mode in modes:
            for count in buckets(streams):
                self.shapes[(mode, count)] = Shape(self, mode, count)
        # Shallower rounds (adaptive depth, ``Decoder._depth``): buckets of more than MIN_DEPTH_ROWS verify rows also
        # hold every depth from MIN_DEPTH_ROWS up (D11: adaptive 2/3 rows at C1 measured 0.997 against static 3, so
        # 3-row buckets stay static)
        for count in buckets(streams) if self.head is not None else ():
            for rows in range(MIN_DEPTH_ROWS, self.round_rows[count]):
                self.shapes[(depth_mode(rows), count)] = Shape(self, depth_mode(rows), count)
        # Lookup rounds (``Decoder._depth``): buckets whose lookup rows fit one tile
        for count in buckets(streams) if self.head is not None else ():
            for rows in LOOKUP_ROWS:
                if count * rows <= DECODE_ROWS:
                    self.shapes[(lookup_mode(rows), count)] = Shape(self, lookup_mode(rows), count)
        modes = sorted({mode for mode, _ in self.shapes})
        # Every prompt scratch at its admitted maximum and the measured prompt transient (_warm_prompt), then every
        # decode scratch at its largest shape.
        transient = self._warm_prompt()
        if self.vision is not None:
            # A frame encodes between prompt forwards; up to two streams' next chunks of features (a foreground and
            # a background fill) stay resident through a prompt forward (``Decoder._encode``).
            features = 2 * PROMPT_ROWS * self.vision.hidden_size * 4
            transient = max(transient, self._warm_tower()) + features
        if self.companions is not None:
            # A slice of theirs runs between the main model's forwards. What they keep from one slice to the next (about
            # 200 MiB for the longest rerank pair, less for the others) lies beside a prompt's transient, in SAFETY.
            peak = self.companions.warm()
            transient = max(transient, peak)
            if rank == 0:
                print(f"[providerone] Gemma 4 SM70: {self.companions.summary(peak)}", flush=True)
        # Prompt tails of at most DECODE_ROWS rows (a prompt's last chunk, or a resumed prompt's suffix) take the
        # decode arithmetic eagerly: size their scratch too (graph shapes may be narrower than DECODE_ROWS rows).
        self._forward(self.pad, 0, DECODE_ROWS, F_SCORE | (F_APPEND if self.head is not None else 0),
                      [0] * (DECODE_ROWS + 1))
        for mode in modes:      # the widest bucket, and the most rows (per-width DFlash rows: maybe a narrower one)
            mine = [sh for (m, _), sh in self.shapes.items() if m == mode]
            widest = max(mine, key=lambda sh: sh.count)
            most = max(mine, key=lambda sh: sh.lay.rows)
            for shape in {id(sh): sh for sh in (widest, most)}.values():
                shape.stage([self.pad] * shape.count, [0] * shape.count, [0] * shape.count)
                shape.run()
        self.graphs = graphs
        if graphs:
            pool = torch.cuda.graph_pool_handle()
            for key in sorted(self.shapes, key=lambda k: (-k[1], k[0])):
                shape = self.shapes[key]
                shape.stage([self.pad] * shape.count, [0] * shape.count, [0] * shape.count)
                shape.capture(pool)
            self.target.frozen = True
        # Calibrated round costs (ms) per shape: the leader's prior for choosing DFlash or serial rounds.
        self.costs = {}
        for key, shape in self.shapes.items():
            # lookup rows: distinct tokens (copied text routes to many experts, not one token's)
            rows = [list(range(1000, 1000 + shape.n - 1))] * shape.count if looks_up(key[0]) else None
            shape.stage([self.pad] * shape.count, [0] * shape.count, [0] * shape.count, rows)
            shape.run()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(3):
                shape.run()
            torch.cuda.synchronize()
            self.costs[key] = (time.perf_counter() - t0) * 1000 / 3
        # Keyed device sampling of sampled streams' decode rows (``_draw``): every rank on its vocabulary shard, and
        # rank 0 alone over the complete rows a plain serial graph already gathered. Every kernel variant compiles
        # here, so no request compiles at serving time.
        from providerone.cuda.device_sampling import DeviceSampler
        self.sampler = DeviceSampler(self.comm, rank=rank, world=tp, shard=self.target.shard,
                                     device=self.target.device)
        self.full_sampler = (DeviceSampler(None, rank=0, world=1, shard=self.vocab, device=self.target.device)
                             if rank == 0 and any(shape.gather_all for shape in self.shapes.values()) else None)
        self._warm_sampling()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()            # graph pools keep their blocks; free cached ones count as device free
        free, _total = torch.cuda.mem_get_info()
        own = free - transient - SAFETY
        mine = torch.tensor([own], dtype=torch.int64, device="cuda")
        every = torch.empty(tp, dtype=torch.int64, device="cuda")
        self.comm.all_gather(mine, every)
        self.budget = max(0, int(every.min()))
        self.token_bytes = self.target.pool.token_bytes() + (self.head.token_bytes() if self.head else 0)
        # --kv-persist-dir: the host tier's image of the last graceful shutdown, every rank, after the calibration
        # (its disk reads and checksums run on CPU threads) and before the rank-0 Decoder adopts the restored table.
        self.kv_restored = self._kv_persist = None
        if kv_persist_dir is not None:
            self._kv_persist = self._open_persist(kv_persist_dir, kv_persist_max_bytes, model_dir, drafter)
        self._closed = False
        self.decoder = self.scheduler = None
        if rank == 0:
            fits = self.budget // self.slot_bytes(self.target.alloc)
            print(f"[providerone] Gemma 4 SM70: --parallel {streams}, KV budget {self.budget / 2**30:.2f} GiB/rank "
                  f"({self.token_bytes} B/token, full-attention KV {kv_format}, + FP16 rings): {fits} streams of "
                  f"{self.context_window} tokens fit at once; longer admissions wait for memory; {self.keep_slots} "
                  "slots keep idle conversations", flush=True)
            if self.vision is not None:
                patches, ms = self.tower_ms
                print(f"[providerone] Gemma 4 SM70: vision tower TP{tp}, {self.vision.nbytes() / 2**20:.0f} MiB per "
                      f"rank (FP16 GEMM operands, FP32 residual/attention/features); {patches}-patch frame "
                      f"{ms:.1f} ms; transient peak {self.tower_peak >> 20} MiB", flush=True)
            def label(m, b):
                if m < MODE_DEPTH:
                    return f"{'?SRT'[m]}{b}"
                return f"{'L' if looks_up(m) else 'R'}{b}/{self.shapes[(m, b)].n}"
            curve = ", ".join(f"{label(m, b)}: {ms:.1f}" for (m, b), ms in sorted(self.costs.items()))
            print(f"[providerone] round ms by shape (calibration, position 0; S serial, R DFlash, T serial with taps, "
                  f"Rb/r DFlash of r rows, Lb/r lookup of r rows): {curve}", flush=True)
            if self.round_rows:
                rows = ", ".join(f"{b}: {n}" for b, n in sorted(self.round_rows.items()))
                print(f"[providerone] Gemma 4 SM70: DFlash verify rows by bucket {rows}", flush=True)
            from providerone.cuda.markers import resume_points
            from providerone.cuda.scheduler import Scheduler
            self.points = resume_points(model_dir, turn=True, template=self.chat_template)
            from providerone.token_metadata import load_tokenizer

            from .prefix import renders_reasoning_verbatim, turn_marks
            self.rerendered, self.reply_rerendered = turn_marks(
                load_tokenizer(model_dir), reasoning_verbatim=renders_reasoning_verbatim(self.chat_template))
            self.decoder = Decoder(self)
            # Requests beyond --parallel wait in the scheduler's queue; --queue-timeout-s bounds that wait (503 after).
            self.scheduler = Scheduler(self.decoder, max_streams=streams, queue_timeout_s=queue_timeout_s)
            if self.companions is not None:
                from providerone.companions.worker import Work, over_pipes

                self.companion_work = self.scheduler.companions = Work(
                    self.companions, over_pipes(self.companions, self.pipes, _HEAD, OP_COMPANION),
                    share=companions.share, wake=self.scheduler.waiting.wake)
                self.decoder.companion_ms = self.companion_work.slice_ms
            try:
                self.scheduler.start()
            except BaseException as primary:
                try:
                    self.scheduler.close()
                except BaseException as cleanup:
                    raise primary from cleanup
                raise
        torch.cuda.synchronize()

    # ---------------------------------------------------------------------------------------------- memory
    def slot_bytes(self, capacity: int) -> int:
        """Ledger bytes of one admitted slot: its full-attention caches, each allocation rounded to 2 MiB."""
        from .target import CHUNK
        capacity = -(-capacity // CHUNK) * CHUNK
        granule = 2 << 20
        rows = [self.target.pool.token_bytes()] + ([self.head.token_bytes()] if self.head is not None else [])
        return sum(-(-capacity * b // granule) * granule for b in rows)

    def free_device_bytes(self) -> int:
        """Free device memory now (cudaMemGetInfo: a host query, no device synchronization)."""
        import torch
        return torch.cuda.mem_get_info()[0]

    def _attach(self, slot, capacity):
        """A new sequence in ``slot``: full caches of ``capacity`` rows (kept when already that size), empty rings."""
        pool = self.target.pool
        if pool.capacity[slot] != capacity:
            self._detach(slot)
            pool.attach(slot, capacity)
            if self.head is not None:
                self.head.attach(slot, capacity)
        else:
            pool.ring_p[:, slot].fill_(-1)
            if self.head is not None:
                self.head.ring_p[:, slot].fill_(-1)

    def _detach(self, slot):
        self.target.pool.detach(slot)
        if self.head is not None:
            self.head.detach(slot)

    def _prefix_op(self, op, a, b, c):
        """Prefix-cache operations (identical on every rank; rank 0 decides, prefix.py)."""
        pool, head = self.target.pool, self.head
        if op == OP_SNAP:                      # slot a, position b -> snapshot id c
            self.snaps[c] = (pool.snapshot(a, b), head.snapshot(a, b) if head is not None else None)
        elif op == OP_RESTORE:                 # snapshot b into slot a's rings
            target, drafter = self.snaps[b]
            pool.restore(a, target)
            if head is not None:
                head.restore(a, drafter)
        elif op == OP_DROP:
            del self.snaps[a]
        elif op == OP_COPY:                    # full-cache rows [0, c) of slot a into slot b
            pool.copy_rows(a, b, c)
            if head is not None:
                head.copy_rows(a, b, c)
        elif op == OP_GROW:                    # slot a to capacity b keeping rows [0, c)
            pool.grow(a, b, c)
            if head is not None:
                head.grow(a, b, c)

    def _host_op(self, op, a, b, c, d, ids):
        """Host prefix tier copies (prefix_host.py), ordered on the device stream; slab offsets follow from the
        copied tensors' shapes, identical on every rank. A row extent stores rows [first, end) row-major (row, layer,
        k/v, width), so any row range of it is one contiguous host span."""
        import torch
        pool, head, slab = self.target.pool, self.head, self.host_slab
        caches = (pool,) if head is None else (pool, head)
        if op == OP_HSPILL:                    # entry a <- slot b: extent rows [first, c) from its block, snapshots
            n = ids[0]                         # from block d; ids: n, sids, extent id (-1: none), first, block, gone
            sids, (xid, first, xblock), gone = ids[1:1 + n], ids[1 + n:4 + n], ids[4 + n:]
            for hid in gone:
                self.host_layout.pop(hid, None)
                self.host_extents.pop(hid, None)
            at = 0

            def put(t):
                nonlocal at
                _to_slab(slab, at, t)
                region = (at, t.dtype, tuple(t.shape))
                at += t.numel() * t.element_size()
                return region

            if xid >= 0:
                at = xblock * BLOCK_BYTES
                self.host_extents[xid] = (first, [put(cache.full[b][:, :, first:c].permute(2, 0, 1, 3))
                                                  for cache in caches])
            at = d * BLOCK_BYTES
            regions, snaps = [], []
            for sid in sids:
                target, drafter = self.snaps[sid]
                snaps.append((target[:2], None if drafter is None else drafter[:2]))
                for t in (target[2], target[3]) + (() if drafter is None else (drafter[2], drafter[3])):
                    regions.append(put(t))
            self.host_layout[a] = (regions, snaps)
        else:                                  # OP_HRESTORE: entry a -> slot b; ids: d (entry snapshot index, new
            #                                    snapshot id) pairs, then c (extent id, first row, end row) copies
            regions, snaps = self.host_layout[a]

            def get(region):
                at, dtype, shape = region
                size = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
                return slab[at:at + size].view(dtype).view(shape)

            def rows_of(region, lo, hi):        # rows [lo, hi) of an extent region (row-major: contiguous)
                at, dtype, shape = region
                row = torch.Size(shape[1:]).numel() * torch.empty((), dtype=dtype).element_size()
                return slab[at + lo * row:at + hi * row].view(dtype).view((hi - lo, *shape[1:]))

            for xid, lo, hi in zip(ids[2 * d::3], ids[2 * d + 1::3], ids[2 * d + 2::3]):
                first, rows = self.host_extents[xid]
                for cache, region in zip(caches, rows):
                    cache.full[b][:, :, lo:hi].permute(2, 0, 1, 3).copy_(rows_of(region, lo - first, hi - first),
                                                                          non_blocking=True)
            device = pool.full[b].device
            per = 2 if head is None else 4
            dev = lambda i: get(regions[i]).to(device, non_blocking=True)
            for k, sid in zip(ids[0:2 * d:2], ids[1:2 * d:2]):
                base = per * k
                target, drafter = snaps[k]
                self.snaps[sid] = ((*target, dev(base), dev(base + 1)),
                                   None if drafter is None else (*drafter, dev(base + 2), dev(base + 3)))

    def _warm_prompt(self) -> int:
        """Startup, every rank, no control frames: grow every prompt scratch to its admitted maximum (the scoring op
        sizes the logits scratch: SCORE_ROWS rows) in one PROMPT_ROWS chunk at position 0 on the pad slot, and return
        the transient peak (bytes) it adds. Rank 0 then times the Decoder's first prompt cost anchor
        (``warm_unit_ms``: per-layer ms of PROMPT_ROWS rows at position 0; serving refines it, ``UnitCosts``) on a
        second such chunk with a serving chunk's flags: the first one is the process's first prompt forward, whose
        layers carry first-use costs (lazy initialisation, allocator growth, library handles), and that sample stays
        the full-chunk anchor until a serving chunk of comparable rows replaces it, so the first long prompt was cut
        into one group per layer (live L18, 8x V100). DeepSeek-V4.1 times its sample the same way
        (``DS41Engine._warm``). The second chunk costs one PROMPT_ROWS forward of startup and leaves the measured
        transient as it was."""
        import torch
        warm, append = self.prompt_rows, F_APPEND if self.head is not None else 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self._forward(self.pad, 0, warm, F_SCORE | append, [0] * (warm + 1))
        torch.cuda.synchronize()
        transient = torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()
        self.layer_marks = [] if self.rank == 0 else None
        self._forward(self.pad, 0, warm, append, [0] * warm)
        if self.rank == 0:
            torch.cuda.synchronize()
            (_, events), = self.layer_marks
            self.warm_unit_ms = (warm, [events[j - 1].elapsed_time(events[j]) for j in range(1, len(events))])
        self.layer_marks = None
        return transient

    def _warm_tower(self) -> int:
        """Startup, every rank, no control frames: encode the largest frame the processor makes (its image patch
        bound on a pooling-aligned grid; attention is quadratic in patches, so no frame costs more) twice through the
        serving operation, and return its transient peak (bytes beyond the memory allocated before it). Rank 0 times
        the second encode (the first carries first-use costs): ``tower_ms`` = (patches, ms), the Decoder's per-frame
        cost model (scaled by patches)."""
        import numpy as np
        import torch

        from .vision import widest_grid
        k = self.vision.config["pooling_kernel_size"]
        width, height = widest_grid(self.vision.geometry)
        pixels = np.zeros((width * height, 3 * self.vision.config["patch_size"] ** 2), dtype=np.float32)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for warm in range(2):
            if self.rank == 0:
                self._pixels = torch.from_numpy(pixels)
            if warm:
                start.record()
            self._tower(T_ENCODE, -1, width, height)
            if warm:
                end.record()
            features = self.tower_spans.pop(-1)
            torch.cuda.synchronize()
            if tuple(features.shape) != (width * height // k ** 2, self.vision.hidden_size) or \
                    not bool(torch.isfinite(features).all()):
                raise RuntimeError("Gemma 4 vision tower warm-up produced invalid features")
            del features
        self.tower_peak = torch.cuda.max_memory_allocated() - before
        self.tower_ms = (width * height, start.elapsed_time(end))
        return self.tower_peak

    def _tower(self, kind, handle, width=0, height=0, ids=()):
        """One vision tower operation (every rank, same order: the tower's all-reduces pair up). T_ENCODE: frame
        ``handle`` of a ``width`` x ``height`` patch grid; rank 0's FP32 patches (``_pixels``, valid rows in grid
        order) are broadcast from GPU 0, and every rank keeps the same features in ``tower_spans`` until the prompt
        chunk holding the frame's block consumes them (``_forward``). T_FREE: drop the handles ``ids`` (a request
        that left before its chunk)."""
        import torch
        if kind == T_ENCODE:
            if self.vision is None or handle in self.tower_spans:
                raise RuntimeError(f"Gemma 4 vision encode {handle} is not admissible")
            shape = (width * height, 3 * self.vision.config["patch_size"] ** 2)
            if self.rank == 0:
                pixels, self._pixels = self._pixels, None
                if pixels is None or tuple(pixels.shape) != shape or pixels.dtype != torch.float32:
                    raise RuntimeError("Gemma 4 vision encode without its frame's patches")
                patches = pixels.to(self.target.device, non_blocking=True)
            else:
                patches = torch.empty(shape, dtype=torch.float32, device=self.target.device)
            self.comm.broadcast(patches, 0)
            self.tower_spans[handle] = self.vision.encode(patches, width, height)
        elif kind == T_FREE:
            for h in ids:
                self.tower_spans.pop(h, None)
        else:
            raise RuntimeError(f"unknown Gemma 4 SM70 vision tower operation {kind}")

    # rank 0: tower operations for the Decoder (handles are rank 0's)
    def tower_encode(self, frame) -> int:
        import torch

        from .vision import check_frame
        n, width, height = check_frame(frame, self.vision.rows)
        handle, self.next_handle = self.next_handle, self.next_handle + 1
        if handle >= (1 << 31) - 1:                # handles travel in the int32 OP_FORWARD payload
            raise OverflowError("Gemma 4 vision exhausted tower handles")
        # a pinned copy (frames stay immutable): ``_tower``'s upload is then stream-ordered without a host wait
        self._pixels = torch.tensor(frame.pixels[:n], dtype=torch.float32).pin_memory()
        self.announce(OP_TOWER, T_ENCODE, handle, width, height)
        return handle

    def tower_free(self, handles) -> None:
        if handles:
            self.announce(OP_TOWER, T_FREE, ids=list(handles))

    # ---------------------------------------------------------------------------------------------- shared ops
    def _forward(self, slot, start, rows, flags, ids):
        """One stream's prompt chunk at ``start``; returns its gathered last-row logits, scores or None. A prompt
        chunk may pause after layer ``flags >> STOP_SHIFT`` (``_layers`` continues it; decode rounds run between):
        it then returns None. The pause changes no kernel or row, so the chunk's arithmetic is the same."""
        from .target import DECODE_ROWS, Layout
        if self.part is not None:
            raise RuntimeError("a Gemma 4 prompt forward began while another one is paused")
        score = visual = None
        if flags & F_VISION:
            ids, visual = self._visual(start, rows, ids, rows + (1 if flags & F_SCORE else 0))
        if flags & F_SCORE:                 # payload carries one extra id: the token after the last row
            ids, score = ids[:rows], ids[1:rows + 1]
        # <= 16-row tails keep the decode arithmetic; visual rows (bidirectional blocks) take the prompt's
        prompt = rows > DECODE_ROWS or visual is not None
        heads = (2, self.head.heads) if self.head is not None else (2,)
        lay = Layout(self.target.device, rows, 1, heads)
        lay.stage([slot], [start], ids)
        lay.upload()
        tokens = lay.ids32.long()
        mode = "last" if flags & F_LOGITS_LAST and score is None else "none"     # scored: the head runs in _score
        append = bool(flags & F_APPEND) and self.head is not None
        state = self.target.begin(tokens, lay, prompt=prompt, logits=mode, taps=append, visual=visual)
        self.part = (state, lay, flags, score, append)
        stop = flags >> STOP_SHIFT
        return self._layers(stop if prompt and 0 < stop < self.layer_count else self.layer_count)

    def _visual(self, start, rows, payload, count):
        """An F_VISION chunk's payload -> (its ``count`` ids with every visual row's prompt-cache id replaced by the
        image token (the row's embedding is replaced anyway), the target's ``visual`` triple). The (handle, row)
        pairs after the ids name whole frames: their features (taken from ``tower_spans``) fill rows [row, row +
        soft tokens), whose sliding attention sees up to the block's last row (qhi); exactly the rows whose ids are
        >= the vocabulary must be covered."""
        import torch
        ids, pairs = payload[:count], payload[count:]
        if not pairs or len(pairs) % 2:
            raise RuntimeError("a Gemma 4 visual chunk without whole (handle, row) pairs")
        top = list(range(start, start + rows))
        parts, covered = [], []
        for k in range(0, len(pairs), 2):
            features = self.tower_spans.pop(pairs[k])
            row, n = pairs[k + 1], features.shape[0]
            if not 0 <= row <= rows - n or (covered and row < covered[-1]):
                raise RuntimeError("a Gemma 4 visual block lies outside its chunk")
            covered.extend(range(row, row + n))
            top[row:row + n] = [start + row + n - 1] * n
            parts.append(features)
        marked = [r for r in range(rows) if ids[r] >= self.vocab]
        if covered != marked:
            raise RuntimeError("Gemma 4 visual rows differ from the chunk's media cache ids")
        token = self.vision.image_token
        ids = [token if v >= self.vocab else v for v in ids]
        device = self.target.device
        at = torch.tensor(covered, dtype=torch.int64).to(device, non_blocking=True)
        qhi = torch.tensor(top, dtype=torch.int32).to(device, non_blocking=True)
        return ids, (at, torch.cat(parts) if len(parts) > 1 else parts[0], qhi)

    def _layers(self, stop):
        """Advance the paused prompt forward to layer ``stop``; at the last layer finish it (``_forward``'s result)."""
        if stop < 0:                         # the request left: drop the paused forward
            self.part = None
            return None
        state, lay, flags, score, append = self.part
        self.target.layers(state, stop, self.layer_marks)
        if stop < self.layer_count:
            return None
        self.part = None
        local, taps = self.target.end(state)
        if append:
            self.head.append(taps, lay, prompt=state["prompt"])
        if score is not None:
            # F_LOGITS_LAST too: a scored prompt's last chunk also returns its last row (same forward, so the
            # scorer's prompt arithmetic is the serving path's).
            return self._score(state["x"], score, bool(flags & F_LOGITS_LAST))
        return self._gathered(local)

    def _score(self, x, targets, last):
        """Scores of a finished forward's final rows ``x`` against ``targets`` (``tp_rows.score_rows`` per row), and
        with ``last`` its last row's complete logits. The head and the scores run in near-equal blocks of at most
        SCORE_ROWS rows (every rank alike: one packet gather per block), so the logits scratch and the scoring
        temporaries stay SCORE_ROWS rows. Per-row results are those of one whole-forward block: the head is
        row-count invariant (bf16_rows), and a forward of 16 rows or more takes no block below 16 rows (from 16 rows
        the launch configuration of PyTorch's CUDA row reductions no longer depends on the row count)."""
        from providerone.cuda.tp_rows import score_rows
        rows = x.shape[0]
        blocks = -(-rows // SCORE_ROWS)
        scores = ([], [], [])
        for b in range(blocks):
            start, stop = b * rows // blocks, (b + 1) * rows // blocks
            local = self.target.head(x, start, stop)
            for acc, got in zip(scores, score_rows(self.comm, self.rank, self.world, local, targets[start:stop])):
                acc.extend(got)
        return (scores, self._gathered(local[-1:])) if last else scores

    def _gathered(self, local):
        """Complete vocabulary rows [n, vocab], owned by the caller (never a view of the shared receive buffer:
        a pipelined round reads its rows after the next prompt chunk has gathered)."""
        import torch
        if local is None:
            return None
        n = local.shape[0]
        recv = (self._gather[:self.world * n * local.shape[1]].view(self.world, n, local.shape[1]) if n <= 16
                else torch.empty((self.world, n, local.shape[1]), device="cuda"))
        self.comm.all_gather(local.contiguous(), recv)
        out = recv.permute(1, 0, 2).reshape(n, -1)
        return out.clone() if out.data_ptr() == recv.data_ptr() else out

    def _batch(self, mode, count, entries, full, drawn=(), proposals=None):
        """One decode round over ``entries`` [(slot, start, anchor)] padded to the ``count`` shape. Returns the
        device compact maxima, proposals, the gathered complete rows of the ``full`` segments (or None), whether
        those rows are indexed by segment (every segment gathered) rather than by position in ``full``, and the
        device draws of the ``drawn`` segments (``_draw``; None without any). ``proposals`` (a lookup round): each
        entry's ``n - 1`` copy rows. The round becomes the shape's last (``self.last``: a run-ahead successor's
        source)."""
        import torch
        shape = self.shapes[(mode, count)]
        pad = count - len(entries)
        slots = [e[0] for e in entries] + [self.pad] * pad
        starts = [e[1] for e in entries] + [0] * pad
        anchors = [e[2] for e in entries] + [0] * pad
        if TRACE:
            self.marks = [time.perf_counter()]
        if proposals is not None:
            proposals = list(proposals) + [[0] * (shape.n - 1)] * pad
        shape.stage(slots, starts, anchors, proposals)
        if TRACE:
            self.marks.append(time.perf_counter())
        compact, proposals = shape.run()
        if TRACE:
            self.marks.append(time.perf_counter())
        draws = self._draw(shape, compact, drawn, [e[1] for e in entries]) if drawn else None
        self.last[(mode, count)] = (len(entries), compact, proposals, draws)
        rows = None
        if shape.gather_all:                           # every row gathered inside the graph (graph-owned)
            return compact, proposals, shape.full_rows, True, draws
        if full:
            n = shape.n
            if full == list(range(len(full))):          # a prefix of the segments: a view, no index upload
                local = shape.local[:len(full) * n]
            else:                                       # pageable non-blocking upload: never waits for the GPU
                index = torch.tensor([g * n + r for g in full for r in range(n)], dtype=torch.int64)
                local = shape.local.index_select(0, index.to("cuda", non_blocking=True))
            rows = self._gathered(local)
        return compact, proposals, rows, False, draws

    def _warm_sampling(self):
        """One row of every device draw on zeros: the sharded draw with and without a top-p cut and the top-k draw
        on every rank (the same collectives), and the same on rank 0's complete-row sampler; then the run-ahead
        staging kernel's variants."""
        import torch

        from providerone.cuda.device_sampling import row_words, top_k_words
        from providerone.engine.exact_sampling import Sampling

        from .graphs import looks_up
        nucleus = [Sampling(0, temperature=1.0, top_k=0, top_p=top_p) for top_p in (1.0, 0.5)]
        top_k = Sampling(0, temperature=1.0, top_k=1, top_p=0.5)
        for sampler in (self.sampler, self.full_sampler):
            if sampler is None:
                continue
            local = torch.zeros((1, sampler.shard), dtype=torch.float32, device=self.target.device)
            top = torch.zeros(1, dtype=torch.float32, device=self.target.device)
            positions = torch.zeros(1, dtype=torch.int64, device=self.target.device)
            for policy in nucleus:
                sampler.sample(local, top, positions, sampler.words(row_words(policy), 1))
            sampler.top_k(local, positions, sampler.top_k_policy(top_k_words(top_k, self.vocab), 1))
        # the run-ahead staging kernel (``Shape.advance``: one variant with device draws, one without; serving
        # restages a shape's tables before its first run-ahead round)
        shape = next((sh for (mode, _), sh in self.shapes.items() if not sh.gather_all and not looks_up(mode)), None)
        if shape is not None:
            dev = self.target.device
            compact = torch.zeros((self.target.world, shape.lay.rows, 3), dtype=torch.float32, device=dev)
            proposals = torch.zeros(shape.count * (shape.n - 1), dtype=torch.int64, device=dev) if shape.n > 1 else None
            index = torch.arange(shape.lay.rows, dtype=torch.int64, device=dev)
            for drawn in (None, (index, torch.zeros_like(index))):
                shape.advance(shape.count, compact, proposals, drawn, self.vocab)
        torch.cuda.synchronize()

    def _ahead(self, mode, count, k, drawn):
        """OP_AHEAD (every rank): the run-ahead successor of shape (mode, count)'s last round over the same ``k``
        streams, staged on the device (``Shape.advance``: no host decision, so the leader launches it before
        collecting that round), replayed, and drawn for ``drawn`` (the same records) at the device positions.
        Returns ``_batch``'s values (no complete rows) and the staged (starts, anchors), which rank 0 checks against
        its own decision when it collects this round."""
        from .graphs import looks_up
        shape = self.shapes[(mode, count)]
        last = self.last.get((mode, count))
        # a lookup round's rows are host-staged and its split layout's attention entries are parts (Shape.advance
        # moves one entry a segment): a run-ahead never continues one (``Decoder._can_run_ahead``)
        if shape.gather_all or looks_up(mode) or last is None or last[0] != k:
            raise RuntimeError("a Gemma 4 SM70 run-ahead round needs the previous round of the same rows")
        _, compact, proposals, draws = last
        if TRACE:
            self.marks = [time.perf_counter()]
        starts, anchors = shape.advance(k, compact, proposals, None if draws is None else (draws[2], draws[0]),
                                        self.vocab)
        if TRACE:
            self.marks.append(time.perf_counter())
        compact, proposals = shape.run()
        if TRACE:
            self.marks.append(time.perf_counter())
        draws = self._draw(shape, compact, drawn, starts) if drawn else None
        self.last[(mode, count)] = (k, compact, proposals, draws)
        return compact, proposals, None, False, draws, (starts, anchors)

    def _draw(self, shape, compact, drawn, starts):
        """The device draws of ``drawn`` [(segment, kind, words)] (keyed rows first, then top-k rows; ``Decoder``
        orders them) in one round: every verify row of a segment at its token's position (``starts``: the segments'
        first positions, a host list or, for a run-ahead round, a device int64 tensor). -> (int64 tokens [rows],
        their rows' FP32 compact packets [world, rows, 3] for the NaN/+inf/no-finite checks, the rows' int64 index
        in the shape), or None on ranks that draw nothing (complete gathered rows are drawn on rank 0 alone)."""
        import torch

        n = shape.n
        if shape.gather_all:
            sampler, rows = self.full_sampler, shape.full_rows
            if sampler is None:
                return None
        else:
            sampler, rows = self.sampler, shape.local
        m = len(drawn) * n
        if [g for g, _, _ in drawn] == list(range(len(drawn))):     # a prefix of the segments: views, no upload
            index, local = shape.row_index[:m], rows[:m]
            checks = None if shape.gather_all else compact if m == compact.shape[1] else compact[:, :m].contiguous()
        else:
            index = sampler.upload([g * n + r for g, _, _ in drawn for r in range(n)])
            local = rows.index_select(0, index)
            checks = None if shape.gather_all else compact.index_select(1, index)
        if checks is None:              # complete rows (rank 0): their own packets
            checks = torch.empty((1, m, 3), dtype=torch.float32, device=local.device)
            self.target.ext.row_packet(local, m, local.shape[1], 0, checks[0])
        keyed = [words for _, kind, words in drawn if kind == DRAW_KEYED]
        split = len(keyed) * n

        # Each kind takes its own positions tensor: a slice at an odd row offset is an 8-byte-aligned pointer, which
        # Triton keys as another specialization than the warmed 16-byte-aligned one (a compile in a serving round).
        # A run-ahead round's starts are on the device: consecutive segments read them as a view (no upload).
        def positions(kind):
            segments = [g for g, k, _ in drawn if k == kind]
            if isinstance(starts, list):
                return sampler.upload([starts[g] + 1 + r for g in segments for r in range(n)])
            if segments == list(range(segments[0], segments[0] + len(segments))):
                at = starts[segments[0]:segments[0] + len(segments)]
            else:
                at = starts.index_select(0, sampler.upload(segments))
            return (at[:, None] + shape.offsets).reshape(-1)

        tokens = []
        if keyed:
            top = checks[:, :split, 0].max(0).values    # the rows' maxima (NaN propagates: those rows fail on rank 0)
            words = [w for row in keyed for _ in range(n) for w in row]
            tokens.append(sampler.sample(local[:split], top, positions(DRAW_KEYED), sampler.words(words, split)))
        if split < local.shape[0]:
            words = [w for _, kind, row in drawn if kind == DRAW_TOP_K for _ in range(n) for w in row]
            tokens.append(sampler.top_k(local[split:], positions(DRAW_TOP_K),
                                        sampler.top_k_policy(words, local.shape[0] - split))[0])
        return (tokens[0] if len(tokens) == 1 else torch.cat(tokens)), checks, index

    def _run(self, op, a, b, c, d, ids):
        if op == OP_ATTACH:
            return self._attach(a, b)
        if OP_SNAP <= op <= OP_GROW:
            return self._prefix_op(op, a, b, c)
        if op in (OP_HSPILL, OP_HRESTORE):
            return self._host_op(op, a, b, c, d, ids)
        if op == OP_HPERSIST:                  # every rank writes its image of generation a (kv_persist)
            from providerone.cuda.kv_persist import persist_rank
            return persist_rank(self._kv_persist, self.host_slab, a, ids, self._tables, self._gather_ints, LANE)
        if op == OP_DETACH:
            return self._detach(a)
        if op == OP_FORWARD:
            return self._forward(a, b, c, d, ids)
        if op == OP_LAYERS:
            return self._layers(a)
        if op == OP_TOWER:
            return self._tower(a, b, c, d, ids)
        if op == OP_COMPANION:
            return self.companions.run(a, b, c, d, ids)
        if op == OP_BATCH:  # ids: entries (3 each), d full-row segments, lookup rows (n - 1 each), device draw records
            from .graphs import looks_up, verify_rows
            n = 3 * c
            entries = [tuple(ids[i:i + 3]) for i in range(0, n, 3)]
            records = ids[n + d:]
            proposals = None
            if looks_up(a):
                k = verify_rows(self.round_rows, a, b) - 1
                proposals = [list(records[i * k:(i + 1) * k]) for i in range(c)]
                records = records[c * k:]
            drawn = [(records[i], records[i + 1], list(records[i + 2:i + DRAW_RECORD]))
                     for i in range(0, len(records), DRAW_RECORD)]
            return self._batch(a, b, entries, list(ids[n:n + d]), drawn, proposals)
        if op == OP_AHEAD:                    # ids: device draw records
            return self._ahead(a, b, c, [(ids[i], ids[i + 1], list(ids[i + 2:i + DRAW_RECORD]))
                                         for i in range(0, len(ids), DRAW_RECORD)])
        raise RuntimeError(f"unknown Gemma 4 SM70 control operation {op}")

    def _companion_sum(self, partial, _dtype):
        """In FP32, whatever a model could do with."""
        partial = partial.contiguous()
        self.target.all_reduce(partial)
        return partial

    def announce(self, op, a=0, b=0, c=0, d=0, ids=()):
        self.pipes.send(_HEAD.pack(op, a, b, c, d) + array.array("i", ids).tobytes())
        return self._run(op, a, b, c, d, ids)

    def follow(self) -> None:
        import torch
        with torch.inference_mode():
            while True:
                try:
                    frame = self.pipes.receive(PIPE_TIMEOUT)
                except TimeoutError:
                    continue
                if frame is None:
                    return
                op, a, b, c, d = _HEAD.unpack_from(frame)
                if op == OP_STOP:
                    return
                ids = array.array("i")
                ids.frombytes(frame[_HEAD.size:])
                self._run(op, a, b, c, d, list(ids))

    # ---------------------------------------------------------------------------------------------- leader
    def generate(self, prompt: list[int], max_tokens: int, sampling, on_tokens: Callable[[list[int]], Any],
                 draft: bool = True, stop_eos: bool = True, *, vision=None, constraint=None,
                 background: bool = False, progress=None, penalties=None, cache_prompt: bool = True,
                 probabilities=None, session: str | None = None, prompt_ids=None, **_ignored) -> dict[str, Any]:
        """``prompt_ids``: ``prompt`` as one ``array('i')`` its maker guarantees equal (the server's
        ``PreparedRequest.prompt_ids``), validated and hashed in place of the list (``vocabulary_ids``)."""
        from providerone.cuda.prompt_ids import vocabulary_ids
        if self.rank != 0:
            raise RuntimeError("only rank 0 generates")
        if vision is not None:
            from ..cuda.vision import PreparedGemmaVision
            if self.vision is None:
                raise ValueError("image/video input requires the server started with --vision")
            if type(vision) is not PreparedGemmaVision or tuple(prompt[:len(vision.token_ids)]) != vision.token_ids:
                raise ValueError("Gemma 4 image/video prompts must start with the vision frontend's prepared prompt")
        values = vocabulary_ids(prompt, self.vocab, prompt_ids)
        if values is None:
            raise ValueError("Gemma 4 needs a nonempty list of in-vocabulary prompt token IDs")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if len(prompt) + max_tokens > self.context_window:
            raise ValueError(f"prompt and reply exceed the {self.context_window}-token admitted context")
        if self._closed or self.scheduler is None:
            raise RuntimeError("Gemma 4 SM70 engine is closed")
        options = {"background": True} if background else {}
        if session is not None:
            options["session"] = session                 # prefix pins (prefix_pins)
        if penalties is not None and penalties.active:
            options["penalties"] = penalties
        # ``cache_prompt`` False (a gated continuation of one request: its prompt is the request's prompt + reply so
        # far) resumes the kept prefix and drafts as any request, but keeps no prompt point of its own (``publish``).
        # The Stream holds the prompt as one tuple (submit copies a list), which no garbage collection walks.
        prompt = prompt if type(prompt) is tuple else tuple(prompt)
        return self.scheduler.submit(prompt, max_tokens, sampling, draft, on_tokens, stop_eos=stop_eos, vision=vision,
                                     constraint=constraint, probabilities=probabilities, progress=progress,
                                     prompt_values=values, publish=bool(cache_prompt), **options)

    def drain(self) -> None:
        """Requests retire inside the scheduler; nothing to fence for a caller."""

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.rank == 0:
            try:
                if self.scheduler is not None:
                    self.scheduler.close()
                    self.scheduler = None
                    self.before_close()          # the scheduler stopped: persist, then stop the ranks
            finally:
                self.pipes.send(_HEAD.pack(OP_STOP, 0, 0, 0, 0))

    # ---------------------------------------------------------------------------------------------- KV persistence
    def _gather_ints(self, values):
        """One collective (every rank, same order): this rank's list of ints -> every rank's."""
        import torch
        from providerone.cuda.capacity import gather_ints
        return gather_ints(torch, self.comm.all_gather, values, self.world)

    def _open_persist(self, root, max_bytes, model_dir, drafter):
        """The image directory (``cuda.kv_persist``) and the restore of its newest image (every rank)."""
        from providerone.cuda.kv_persist import Persist, restore
        if not self.host_per_rank:
            raise ValueError("--kv-persist-dir requires the host prefix tier (--prefix-host-bytes)")
        limit = self.host_per_rank if max_bytes is None else min(max_bytes, self.host_per_rank)
        persist = Persist(root, self._kv_identity(model_dir, drafter), self.rank, self.world, limit, lane=LANE)
        self.kv_restored = restore(persist, self.host_slab, (self.host_layout, self.host_extents), self._gather_ints,
                                   self._decode_tables)
        return persist

    def _kv_identity(self, model_dir, drafter) -> dict:
        """What a persisted KV image must match (cuda.kv_persist; Persist adds the format and world size): this
        family, the KV writer format (target.KV_FORMAT), the checkpoint and the drafter's (their files and
        configurations, and its weight bits: its context K/V come from the target taps through them), --kv-dtype,
        --prefill-rows (where aligned points lie), the context, and every geometry a stored row, snapshot or logits row
        depends on. Not --draft-rows, --parallel or the host tier's size (an image's runs must fit the slab:
        checked)."""
        from providerone.checkpoint_metadata import read_json
        from providerone.cuda.kv_persist import checkpoint_stamp
        from providerone.tensor_file import checkpoint_path

        from .prefix_host import ALIGN
        from .target import KV_FORMAT
        target, pool, c, head = self.target, self.target.pool, self.target.c, self.head
        identity = {"family": "gemma4-sm70", "kv_format": KV_FORMAT,
                    "checkpoint": checkpoint_stamp(self.w.files, self.w.raw_config),
                    "kv_dtype": target.kv_format, "prompt_rows": self.prompt_rows, "context": self.context_window,
                    "alloc": target.alloc, "window": c.window, "sliding_layers": int(pool.ring_k.shape[0]),
                    "full_layers": pool.full_layers, "head_dim": c.head_dim, "global_head_dim": c.global_head_dim,
                    "full_row_bytes": pool.row, "token_bytes": self.token_bytes,
                    "snapshot_bytes": pool.snapshot_bytes(), "vocab": self.vocab, "shard": target.shard,
                    "block_bytes": BLOCK_BYTES, "align": ALIGN, "drafter": None}
        if head is not None:
            root = Path(drafter)
            identity["drafter"] = {
                "checkpoint": checkpoint_stamp([checkpoint_path(root, "model.safetensors")],
                                               read_json(root, "config.json", required=True)),
                "bits": head.bits, "window": head.window, "sliding_layers": int(head.ring_k.shape[0]),
                "full_layers": sum(ring is None for ring in head.rings), "head_dim": head.d,
                "snapshot_bytes": head.snapshot_bytes()}
        return identity

    def _tables(self, keep):
        """This rank's host tables of the kept entry and extent ids as the image stores them (JSON):
        layout {hid: [[[offset, dtype, shape] per region], [[[lo, pos], [lo, pos] or None] per snapshot]]},
        extents {xid: (first row, [[offset, dtype, shape] per cache])}."""
        region = lambda r: [r[0], str(r[1]).removeprefix("torch."), list(r[2])]
        layout = {hid: [[region(r) for r in regions], [[list(t), None if d is None else list(d)] for t, d in snaps]]
                  for hid, (regions, snaps) in self.host_layout.items() if hid in keep}
        extents = {xid: (first, [region(r) for r in rows])
                   for xid, (first, rows) in self.host_extents.items() if xid in keep}
        return layout, extents

    def _decode_tables(self, tables, meta):
        """A restored image's rank tables (``_tables``) as ``host_layout``/``host_extents`` hold them, every region
        checked against this engine before it is adopted (``kv_persist.restore``: a ValueError discards the image on
        every rank): the dtype and shape a snapshot or row extent of this geometry has, inside one restored run.
        Rank 0 also checks its host-tier table ``meta`` (``prefix_host.check_table``)."""
        try:
            return self._decoded_tables(tables, meta)
        except (AttributeError, IndexError, KeyError, TypeError) as error:    # a malformed table joins the vote
            raise ValueError(f"a persisted KV rank table is malformed ({type(error).__name__})") from error

    def _decoded_tables(self, tables, meta):
        import torch

        from .prefix_host import check_table
        pool, head, c, alloc = self.target.pool, self.head, self.target.c, self.target.alloc
        runs = [(first * BLOCK_BYTES, (first + blocks) * BLOCK_BYTES) for first, blocks in tables["runs"]]
        full = (torch.uint8, pool.full_layers, pool.row) if pool.fmt else (torch.float16, pool.full_layers,
                                                                             c.global_head_dim)
        caches = [full] + ([(torch.float16, sum(r is None for r in head.rings), head.d)] if head is not None else [])
        rings = [(int(pool.ring_k.shape[0]), c.window, c.head_dim)]
        if head is not None:
            rings.append((int(head.ring_k.shape[0]), head.window, head.d))

        def region(value, dtype, shape):
            at, name, got = value
            if (type(at) is not int or at < 0 or name != str(dtype).removeprefix("torch.") or len(got) != len(shape)
                    or any(type(n) is not int or n < 0 or want is not None and n != want
                           for want, n in zip(shape, got))):
                raise ValueError("a persisted KV region's dtype or shape does not match this engine")
            size = dtype.itemsize
            for n in got:
                size *= n
            if size and not any(lo <= at and at + size <= hi for lo, hi in runs):
                raise ValueError("a persisted KV region lies outside the image's runs")
            return at, dtype, tuple(got)

        def span(pair, window):
            lo, pos = pair
            if type(lo) is not int or type(pos) is not int or lo != max(0, pos - window - 1) or not 0 <= pos <= alloc:
                raise ValueError("a persisted KV snapshot's positions are malformed")
            return lo, pos

        layout = {}
        for key, (regions, snaps) in tables["layout"].items():
            out_regions, out_snaps = [], []
            if len(regions) != len(rings) * 2 * len(snaps):
                raise ValueError("a persisted KV entry's regions do not match its snapshots")
            for j, (target, drafter) in enumerate(snaps):
                pairs = [span(target, c.window)]
                if (drafter is None) != (head is None):
                    raise ValueError("a persisted KV snapshot's drafter state does not match this engine")
                if head is not None:
                    pairs.append(span(drafter, head.window))
                for (layers, _window, d), (lo, pos), k in zip(rings, pairs, range(0, 2 * len(rings), 2)):
                    for i in (k, k + 1):
                        out_regions.append(region(regions[j * 2 * len(rings) + i], torch.float16,
                                                  (layers, pos - lo, d)))
                out_snaps.append((pairs[0], pairs[1] if head is not None else None))
            layout[int(key)] = (out_regions, out_snaps)
        extents = {}
        for key, (first, rows) in tables["extents"].items():
            if type(first) is not int or first < 0 or len(rows) != len(caches):
                raise ValueError("a persisted KV row extent is malformed")
            decoded = [region(value, dtype, (None, layers, 2, width)) for value, (dtype, layers, width)
                       in zip(rows, caches)]
            if len({shape[0] for _at, _dtype, shape in decoded}) != 1 or first + decoded[0][2][0] > alloc:
                raise ValueError("a persisted KV row extent's rows do not match this engine")
            extents[int(key)] = (first, decoded)
        if meta is not None:
            check_table(meta, tables["runs"], alloc, {hid: len(snaps) for hid, (_r, snaps) in layout.items()},
                        set(extents))
        return layout, extents

    def before_close(self) -> bool:
        """Rank 0, after the scheduler stopped and before the ranks stop: persist the retained prefix KV
        (``--kv-persist-dir``; cuda.kv_persist). Returns whether an image was published."""
        persist, decoder = self._kv_persist, self.decoder
        if persist is None or decoder is None:
            return False
        if decoder.broken is not None or self.pipes.broken or not decoder.idle():
            print(f"[providerone] {LANE}KV image not persisted (the decoder is not idle)", flush=True)
            return False
        decoder.fence_idle()
        started = time.perf_counter()
        published = decoder.persist_prefixes(persist)
        if published:
            print(f"[providerone] {LANE}KV image persisted in {time.perf_counter() - started:.1f} s", flush=True)
        return published


def draw_record(sampling, vocab: int):
    """A sampled stream's device draw record (kind, 9 control words), or None for a policy the host samples: keyed
    draws for top_k off (``device_sampling.eligible``), top-k draws for 1 <= min(top_k, vocab) <= KMAX."""
    from providerone.cuda.device_sampling import eligible, row_words, top_k_eligible, top_k_words
    if eligible(sampling):
        return [DRAW_KEYED, *row_words(sampling)]
    if top_k_eligible(sampling, vocab):
        return [DRAW_TOP_K, *top_k_words(sampling, vocab)]
    return None


class Decoder(PrefixOwner):
    """The shared Scheduler's decoder on rank 0: slots, prompt chunks and batched decode rounds.

    A round runs at most one prompt chunk (the next foreground filling request's next prompt_rows rows, round-robin;
    fixed boundaries, so a prompt's numerics never depend on load), or while streams decode one layer group of it, and
    one batched round over every decoding stream (decode interleaves by scheduling: one round between chunks or
    layer groups). Requests without penalties (greedy, sampled or grammar) draft with DFlash (the bucket's
    ``round_rows`` verify rows a stream, or a shallower depth: ``_depth``) when the measured round costs and
    acceptance favour it over serial steps;
    other requests take one row a round. All decoding streams of a mode share one batched forward (graph shape padded
    to a bucket)."""

    COHORT = "Gemma 4 SM70"   # the fail-closed log line's lane (``PrefixOwner.broken``)
    PROBE = 32          # serial rounds of drafting streams before one DFlash round refreshes the acceptance rate
    # Run-ahead (DeepSeek-V4.1 6f956666/3042b8b0): a batch that can only continue unchanged launches its successor
    # before the host waits for it (``_launch_ahead``). False holds every round host-staged: the reference order the
    # run-ahead tests compare with.
    RUN_AHEAD = True
    draft_stats_key = "dflash"      # /stats block of the drafting counters (server.stats; DeepSeek-V4.1: dspark)
    # Target decode gap while a prompt fills (ms): one layer group of the prompt chunk plus one decode round. The
    # user's budget is a live-stream gap p99 <= 200 ms; the margin covers cost-estimate error and the p99 spread.
    GAP_MS = DECODE_GAP_MS
    companion_ms = staticmethod(lambda: 0.0)        # ``companions.worker.Work.slice_ms``: a gap holds that slice too

    def __init__(self, engine: Gemma4SM70Engine):
        self.e = engine
        self.streams: dict = {}
        self.filling: list = []
        self.next_id = 0
        self._broken = None                             # fail closed (``PrefixOwner.broken``)
        self.eos = tuple(engine.eos)
        # DFlash tokens a stream gains per round (EMA), by verify rows (``round_rows``): fewer rows accept less
        self.tokens_per_round = {n: float(n) for n in range(2, max(engine.round_rows.values(), default=1) + 1)}
        self.serial_rounds = 0
        self.costs = dict(engine.costs)                 # measured ms per (mode, bucket), EMA
        # buckets of several verifying rounds (DFlash depths, lookup rounds): their (mode, bucket) keys (``_collect``
        # scales them together)
        from .graphs import looks_up, verifies
        depth_keys = {}
        for mode, bucket in self.costs:
            if verifies(mode):
                depth_keys.setdefault(bucket, []).append((mode, bucket))
        self.depth_keys = {b: keys for b, keys in depth_keys.items() if len(keys) > 1}
        self.lookup_buckets = frozenset(bucket for mode, bucket in self.costs if looks_up(mode))   # lookup rounds
        self.trace = {}
        engine.marks = [0.0, 0.0, 0.0]
        self.inflight = []                              # launched groups whose tokens are not decided yet
        self.split = None                               # (stream, chunk, remaining layer stops) of a paused chunk
        self.finishing = None                           # (stream, chunk, result) of a last chunk launched to its end
        self.round_ms = max(engine.costs.values())      # GPU time of a recent decode round (EMA; CUDA events)
        self.decide_ms = 0.0                            # host time deciding a collected round (EMA, ``_collect``)
        self.prompt_costs = UnitCosts(*engine.warm_unit_ms)     # per-layer prompt chunk ms by rows (two anchors)
        self.timing = None                              # (rows, marks, stream) of the chunk being launched
        self.timed = []                                 # launched chunks' marks not read yet, oldest first
        self.memory_waits = 0                           # admissions refused for KV room (usage())
        self.device_free_min = None                     # rank 0's lowest free device bytes after a prompt chunk
        # Drafting by batch width (/stats ``dflash``): DFlash rounds of ``width`` streams, and [width][k] the streams
        # in them whose first k drafts were accepted (k < that width's bucket's ``round_rows``).
        self.verify_rounds_by_active = self.accepted_by_active = None
        self.draft_fill_bypass_width = fill_bypass_width()     # /stats ``dflash``: the width and the rounds it bypassed
        self.draft_bypass_rounds = 0
        # /stats ``dflash``: lookup stream-rounds, their tokens, and run-ahead rounds ended to take one
        self.draft_counts = {"lookup_rounds": 0, "lookup_tokens": 0, "lookup_breaks": 0}
        if engine.head is not None:
            self.verify_rounds_by_active = [0] * (engine.streams + 1)
            from .graphs import buckets
            rows = [engine.round_rows[next(b for b in buckets(engine.streams) if b >= w)]
                    for w in range(1, engine.streams + 1)]
            self.accepted_by_active = [[]] + [[0] * n for n in rows]
        import torch
        # A batch's CUDA events: before its first group and after each group (at most two: DFlash and serial). Its
        # groups' own GPU times update ``costs`` and its start to done ``round_ms``: launch-to-done host time would
        # include the prompt group queued ahead of it (the whole gap), which would shrink the next groups and skew
        # the DFlash-versus-serial comparison during and after fills (DeepSeek-V4.1 RoundCosts, D-ST10).
        # Two sets, alternating: a run-ahead successor is launched before its predecessor is collected.
        self.events = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(2)]
        self.flip = 0
        self._init_prefix(engine, engine.points, engine.rerendered, engine.reply_rerendered)
        if engine.host_per_rank:
            from .prefix_host import HostTier
            self.host_tier = HostTier(self, engine.host_per_rank)
            self._load_restored(engine)

    def live(self) -> int:
        return len(self.streams) + len(self.filling)

    def idle(self) -> bool:
        """No prompt or decode work remains (the shutdown KV image). The decode batch in flight may still be set: the
        launched successor of a stream that ended or was cancelled meanwhile (``fence_idle`` collects it)."""
        return not (self.streams or self.filling or self.split is not None or self.finishing is not None
                    or self.e.part is not None)

    def fence_idle(self) -> None:
        """Collect an idle decoder's batch in flight (no live stream takes its tokens), wait for the device and read
        every queued chunk measurement."""
        import torch
        if self.inflight and self._collect():
            raise RuntimeError("an idle Gemma 4 SM70 decoder found a live decision in flight")
        torch.cuda.synchronize()
        self._absorb()
        if self.timed:
            raise RuntimeError("an idle Gemma 4 SM70 decoder found unread prompt events after the device fence")

    def _check(self):
        if self.broken is not None:
            raise RuntimeError("Gemma 4 SM70 ranks may be out of step after an error; restart the server") \
                from self.broken

    def _ends(self, s):
        return self.eos if s.stop_eos else ()

    # ------------------------------------------------------------------------------------------ admission
    def admit(self, s) -> None:
        from providerone.cuda.memory_gate import NoRoom
        from providerone.engine.penalties import History
        self._check()
        e = self.e
        if s.vision is not None:
            if hasattr(s.probabilities, "add_prompt"):
                raise ValueError("Gemma 4 SM70 scores text prompts only")
            if getattr(s, "token_ids", None) is None:      # prepare_prompt keys it on the submitting thread
                self._media_key(s)
            s.encoded = {}                  # frame index -> tower handle, until the chunk holding its block runs
        if len(s.prompt) + s.count > e.context_window:
            raise ValueError(f"prompt and reply exceed the {e.context_window}-token admitted context")
        capacity = self._cap(len(s.prompt) + s.count + e.block)
        need = e.slot_bytes(capacity)
        if need > e.budget:
            raise ValueError(f"a {len(s.prompt)}-token prompt with {s.count} reply tokens needs {need >> 20} MiB of "
                             f"KV per GPU; {e.budget >> 20} MiB is available")
        # Prompt reuse: drafting-eligible requests, media included (their blocks' content-derived ids key the cache:
        # ``_media_key``); a teacher-forcing sink only when it asks to borrow (it scores the rows it computes).
        # Sampling does not change prompt state (positive temperature reuses).
        reuse = bool(s.draft)
        if hasattr(s.probabilities, "add_prompt") and not getattr(s.probabilities, "reuse", False):
            reuse = False
        try:
            self.place(s, capacity, reuse, publish=s.publish)
        except NoRoom:
            self.memory_waits += 1
            raise
        except BaseException as error:
            self.broken = error
            raise
        s.sid, self.next_id = self.next_id, self.next_id + 1
        s.history = (History(s.penalties, s.prompt if s.vision is None else s.token_ids)
                     if s.penalties is not None and s.penalties.active else None)
        s.forced = getattr(s.probabilities, "forced", None)
        s.greedy = s.sampling is None or s.sampling.temperature <= 0 or s.forced is not None
        # Sampled requests draft too: every verify row is sampled from the target with the request's position-keyed
        # sampler and a proposal survives only if it equals that token (accepted_prefix), so the reply is the serial
        # sampler's reply. Grammar requests draft as well (DeepSeek-V4.1 decide_sampled): the grammar keeps the
        # proposals some path can take and masks each kept row along its path (``_verify_rows``), the serial masked
        # sampler's choice at every row.
        s.drafts = bool(s.draft and e.head is not None and s.history is None)
        s.acceptance = ACCEPT_PRIOR                 # (drafts kept, drafts rejected), decayed: ``_accepted_rate``
        # copy proposals (lookup rounds): the context, made at the first proposal; acceptance as (kept, rejected)
        s.lookup, s.copied, s.proposal, s.staged, s.anchor = None, LOOKUP_PRIOR, (None, []), [], None
        s.full = not (s.greedy and s.constraint is None and s.history is None and s.probabilities is None)
        s.draw = None
        if s.full and not s.greedy and s.history is None and s.probabilities is None:
            # a grammar stream draws on the device only while its grammar is idle (``_records``)
            s.draw = draw_record(s.sampling, e.vocab)
        self.filling.append(s)

    def cancel(self, gone) -> list:
        """Filling requests whose clients left end now (their slots retire in ``retain_finished``)."""
        out = []
        for s in gone:
            if self.split is not None and self.split[0] is s:
                # its paused chunk is abandoned on every rank: rows at or past the chunk start are rewritten before
                # any read (kept points lie at or before it and carry their own ring snapshots)
                self.split = self.timing = self.e.layer_marks = None
                self.e.announce(OP_LAYERS, -1)
            if self.finishing is not None and self.finishing[0] is s:
                self.finishing = None              # its last chunk ran on every rank; its result is not read
            if s in self.filling:
                out.append(s)
                self._release_tower(s)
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
                self.filling.remove(s)
            if getattr(s, "st", None) is not None:
                s.slot = None

    def drop(self, error=None) -> list:
        """After an error in a round: forget every live stream; the ranks can no longer be trusted to agree."""
        live = [s for s in self.streams.values() if not s.done] + self.filling
        self.streams, self.filling, self.inflight, self.split = {}, [], [], None
        self.finishing = self.timing = self.e.layer_marks = None
        self.timed = []
        if self.broken is None:
            self.broken = error or RuntimeError("a Gemma 4 SM70 round failed")
        return live

    # ------------------------------------------------------------------------------------------ rounds
    def round(self) -> list:
        """One pipelined step: wait for the batch in flight and decide its tokens, launch the next batch at once,
        then (while it runs) deliver the decided tokens and run the next prompt chunk. A stream that ends or is
        cancelled during delivery may have one more launched row block; its results are ignored, and its slot
        detaches after that work in stream order.

        A prompt's last chunk, launched to its end in the previous round (``finishing``), finishes here after this
        round's decided tokens are delivered: reading its logits waits for that chunk, which runs behind the batch
        just decided, so a decoding stream's token never waits for the chunk's last group as well (two groups and a
        round). The next batch then launches with the stream that just filled. It is the batch the read in the
        previous round would have launched: the same streams in the same order (the new stream last), the same rows
        (its anchor is the token just delivered instead of a pending one), and the device runs the same operations in
        the same order, so no computed value or token changes; only the host's read moves.

        Run-ahead (DeepSeek-V4.1): when the batch in flight can only continue unchanged whatever it decides
        (``_can_run_ahead``), its successor is launched before the wait, staged on the device from the batch's own
        outputs (``OP_AHEAD``), so the GPU does not idle while the host decides, delivers and stages. A stream that
        ends on an end token (or is stopped or yielded) in the batch in flight wastes its successor's rows; they lie
        past its reply, inside its admitted capacity, and its slot retires behind them in stream order."""
        import torch
        self._check()
        done = []
        with torch.inference_mode():
            try:
                finishing, self.finishing = self.finishing, None
                before = self.inflight
                ahead = self._launch_ahead() if before and finishing is None else None
                decided = self._collect(ahead is not None) if before else []
                if ahead is not None:
                    self.inflight = self._followed(before, ahead, decided)
                ending = {id(s) for s, chosen in decided if chosen is None or self._ends_after(s, chosen)}
                live = [s for s in self.streams.values() if not s.done and id(s) not in ending]
                if live and ahead is None and finishing is None:
                    self._launch(live, {id(s): chosen for s, chosen in decided if chosen is not None})
                for s, chosen in decided:
                    if chosen is not None:
                        s.take(chosen, self._ends(s))
                    if s.done:
                        done.append(s)
                if finishing is not None:
                    filled = finishing[0]
                    done += self._filled(*finishing)
                    if not filled.done:
                        live.append(filled)
                    if live:
                        self._launch(live, {})          # every decided token is delivered: none pending
                if self.filling:
                    done += self._fill()
            except BaseException as error:
                self.broken = error
                raise
        return done

    def _ends_after(self, s, chosen):
        return len(s.out) + len(chosen) >= s.count or (s.stop_eos and chosen[-1] in self.eos)

    def _fill(self) -> list:
        """The next ``prompt_rows``-aligned chunk (``--prefill-rows``) of the next filling request, round-robin:
        concurrent prompts finish together, so their decode batches stay full. While streams decode, a chunk runs in
        layer groups, one per round (``_plan``), so each decode round waits for one group instead of the whole
        chunk."""
        e = self.e
        if self.split is not None:                  # the paused chunk continues first (one paused forward at most)
            s, chunk, plan = self.split
            stop = plan.pop(0) if self.streams and plan else e.layer_count
            t0 = time.perf_counter()
            out = e.announce(OP_LAYERS, stop)
            s.prefill_s += time.perf_counter() - t0
            if stop < e.layer_count:
                return []
            self.split = None
            return self._launched(s, chunk, out)
        foreground = [x for x in self.filling if not x.background]
        s = (foreground or self.filling)[0]
        prompt, n, start = s.prompt, len(s.prompt), s.pos
        if not s.fill_started:                     # its prefill wall clock starts (Stream.stats), once a stream
            s.fill_started, s.prefill_marks = time.perf_counter(), []
        # Load-invariant chunk boundaries at multiples of prompt_rows (a prompt's arithmetic never depends on what
        # else the server is doing): a resume between two (an exact end, a reply-start boundary or a reply end) first
        # computes up to the next, so the chunks after it and their kept boundaries are a cold prefill's.
        stop = min(n, (start // e.prompt_rows + 1) * e.prompt_rows)
        pairs = []
        if s.vision is not None and s.head is None:
            # Every visual block lies wholly in one chunk (bidirectional sliding attention inside it): the boundary
            # moves before a block it would cut, or past it when the chunk starts on it; a function of the prompt
            # and ``start`` only, so cold and resumed prefills cut the same chunks. The chunk's frames are encoded
            # first, in groups between decode rounds.
            from .vision import chunk_end
            stop = chunk_end(start, stop, s.vision.blocks)
            t0 = time.perf_counter()
            ready = self._encode(s, start, stop)
            s.prefill_s += time.perf_counter() - t0
            if not ready:
                return []
            for i, (begin, end) in enumerate(s.vision.blocks):
                if start <= begin < stop:
                    pairs += [s.encoded.pop(i), begin - start]
        last = stop == n
        # Every prompt row feeds the drafter (a kept point serves later drafting requests too).
        flags = (F_LOGITS_LAST if last else 0) | (F_APPEND if e.head is not None else 0)
        t0 = time.perf_counter()
        sink = s.probabilities if hasattr(s.probabilities, "add_prompt") else None
        if s.head is not None:                     # an exact repeat: the kept prompt end's own last-row logits
            logits, s.head = s.head, None
            return self._filled(s, (start, n, True, None, False), logits)
        self.keep_before(s, start)
        plan = self._plan(stop - start)
        self.timing = (stop - start, [], s)
        e.layer_marks = self.timing[1]
        s.prefill_marks.append(self.timing[1])     # its GPU prompt time, read from these marks (Stream.prefill_chunk)
        flags |= plan[0] << STOP_SHIFT if plan[0] < e.layer_count else 0
        if sink is not None:
            # One forward per chunk, as unscored prompts: every row whose next token is a prompt token is
            # scored; a last chunk's final row (scored against the first forced token, unused) also returns
            # its logits.
            after = prompt[stop] if not last else (s.forced[0] if s.forced is not None else 0)
            out = e.announce(OP_FORWARD, s.slot, start, stop - start, flags | F_SCORE, [*prompt[start:stop], after])
        else:                                      # a list, as the followers' (the prompt is a tuple)
            out = e.announce(OP_FORWARD, s.slot, start, stop - start, flags | (F_VISION if pairs else 0),
                             [*prompt[start:stop], *pairs])
        s.prefill_s += time.perf_counter() - t0
        if plan[0] < e.layer_count:
            self.split = (s, (start, stop, last, sink, True), plan[1:])
            return []
        return self._launched(s, (start, stop, last, sink, True), out)

    def _encode(self, s, start: int, stop: int) -> bool:
        """Encode the frames of the visual blocks in prompt chunk [start, stop) of ``s`` (every rank its tower part:
        ``tower_encode``) that are not encoded yet. While streams decode, one group of frames a round whose predicted
        cost (the warm frame's ms scaled by patches) stays within the decode gap less a round, as prompt layer groups
        are cut, and the chunk waits for the next round; a frame is never split. Returns whether the chunk may run.
        Features stay only from their encode to their chunk (``s.encoded``), so a stream holds at most one chunk's."""
        from .vision import frame_grid
        e = self.e
        todo = [i for i, (begin, _end) in enumerate(s.vision.blocks) if start <= begin < stop and i not in s.encoded]
        if not todo:
            return True
        patches, ms = e.tower_ms
        target = group_target(self.GAP_MS - self.companion_ms(), self.round_ms) if self.streams else float("inf")
        spent = 0.0
        for i in todo:
            frame = s.vision.frames[i]
            cost = ms * frame_grid(frame)[0] / patches
            if spent and spent + cost > target:
                return False
            s.encoded[i] = e.tower_encode(frame)
            spent += cost
        return not self.streams

    def _release_tower(self, s) -> None:
        """Drop the features an unfinished media request still holds (every rank)."""
        handles = list(getattr(s, "encoded", {}).values())
        if handles:
            s.encoded = {}
            self.e.tower_free(handles)

    def prepare_prompt(self, s, values=None):
        """``PrefixOwner.prepare_prompt``; a media prompt is first re-keyed (``_media_key``), then hashed, its message
        points and reply-start boundary found from its own tokens (the markers are text, outside visual blocks)."""
        if s.vision is None:
            return super().prepare_prompt(s, values)
        import numpy as np

        from providerone.families.qwen4_exp.cuda.prefix_index import PromptHash
        self._media_key(s)
        s.prompt_hash = PromptHash(s.prompt, np.asarray(s.prompt, dtype=np.int64))
        tokens = np.asarray(s.token_ids, dtype=np.int64)
        s.message_points = self.points(tokens) if self.points is not None else []
        s.header_point = self.rerendered(tokens) if self.rerendered is not None else None
        return None

    def _media_key(self, s) -> None:
        """A media request's prompt as the prefix cache keys it and the prompt forwards carry it: every visual block's
        positions hold its frame's content-derived ids >= the vocabulary (``vision.prefix_ids``), so a kept point
        covers its media's pixels, not just their placeholder count. ``s.token_ids``: the prompt's own token ids
        (penalties history). Validates the prepared media against the prompt and the tower's bounds."""
        from ..cuda.vision import media_blocks
        from .vision import check_frame, prefix_ids
        e, prepared = self.e, s.vision
        if e.vision is None:
            raise ValueError("image/video input requires the server started with --vision")
        tokens = tuple(s.prompt)
        n = len(prepared.token_ids)
        if tokens[:n] != prepared.token_ids or media_blocks(
                tokens, e.vision.image_token, e.vision.video_token,
                [(f.kind, f.soft_tokens) for f in prepared.frames]) != prepared.blocks:
            raise ValueError("Gemma 4 prepared media does not belong to this prompt")
        # HF Gemma 4 makes one bidirectional group of adjacent visual tokens; the processor always separates frames
        # by text (begin/end-of-image markers), which the per-block masks here rely on
        if any(a[1] == b[0] for a, b in zip(prepared.blocks, prepared.blocks[1:])):
            raise ValueError("Gemma 4 visual blocks must be separated by text")
        for frame in prepared.frames:
            check_frame(frame, e.vision.rows)
        s.token_ids = tokens
        s.prompt = prefix_ids(prepared, e.vocab) + tokens[n:]

    def _stops(self, s) -> list[int]:
        """``PrefixOwner._stops``; for a media prompt a boundary inside a visual block moves to the block's start
        (no state is kept inside a block; the chunk before the block ends there: ``_fill``)."""
        stops = super()._stops(s)
        if s.vision is None:
            return stops
        from .vision import block_start
        return sorted({b for b in (block_start(p, s.vision.blocks) for p in stops) if b > s.cached})

    def _launched(self, s, chunk, out) -> list:
        """Chunk ``chunk`` of ``s`` was launched to its end: its marks queue for ``_absorb``; a last chunk's result
        is read in the next round (``round``: ``finishing``), any other at once (it holds no logits to wait for)."""
        self._timed()
        if chunk[2]:
            self.finishing = (s, chunk, out)
            return []
        return self._filled(s, chunk, out)

    def _filled(self, s, chunk, out) -> list:
        """A prompt chunk ``chunk`` (start, stop, last, scoring sink, computed: False for an exact repeat's kept
        logits) of ``s`` is done (``out``: its result)."""
        start, stop, last, sink, computed = chunk
        self.note_device_free()                    # the prompt reserve's low watermark (usage())
        prompt, n = s.prompt, len(s.prompt)
        logits = out
        if sink is not None:                   # scored chunk: (scores) or, for a last chunk, (scores, last row)
            (tl, tv, ti), logits = out if last else (out, None)
            for r in range(stop - start - (1 if last else 0)):
                pos = start + r + 1
                sink.add_prompt([pos], [prompt[pos]], [tl[r]], [ti[r][:sink.top]], [tv[r][:sink.top]])
        if last and computed and s.keep_end:
            self.keep_end(s, logits)
        s.pos = stop
        self.filling.remove(s)
        if s.on_fill is not None:
            s.on_fill(stop)
        if not last:
            self.filling.append(s)                     # round-robin: back of the line
            return []
        s.started = time.perf_counter()
        self.streams[s.sid] = s
        try:
            if s.forced is not None:
                first = s.forced[0]
            else:
                from providerone.cuda.sampling import sample_rows
                first = sample_rows(self._shape(s, logits), [n], s.sampling)[0]
            if s.probabilities is not None:
                from providerone.cuda.tp_rows import score_token
                score_token(s, logits, n - 1, first, "prompt-end")
            if s.constraint is not None:
                s.constraint.advance([first])
            if s.history is not None:
                s.history.extend([first])
        except Exception as error:          # noqa: BLE001  (this request fails alone)
            s.error, s.done, s.finished = error, True, time.perf_counter()
            return [s]
        s.take([first], self._ends(s))
        return [s] if s.done else []

    def _plan(self, rows) -> list:
        """Layer stops of the next prompt chunk (the last is every layer). With no stream decoding: one forward.
        Otherwise groups of about equal predicted cost (``prompt_costs``: DeepSeek-V4.1's two-anchor model of
        measured chunks, so a short resumed suffix's cost no longer scales up to a full chunk's), so that a group
        plus a decode round stays near GAP_MS: a decoding stream then waits one group, not the whole chunk, for its
        next round. The grouping changes no kernel (bitwise the same chunk), so it may follow the load. A tail of at
        most DECODE_ROWS rows runs whole (the engine never pauses decode arithmetic: ``_forward``), so it is one group
        whatever its predicted cost."""
        from .target import DECODE_ROWS
        L = self.e.layer_count
        self._absorb()
        if not self.streams or rows <= DECODE_ROWS:
            return [L]
        return layer_groups(self.prompt_costs.predict(rows), group_target(self.GAP_MS - self.companion_ms(), self.round_ms))

    def _timed(self) -> None:
        """The chunk in flight was launched to its end: its marks wait for ``_absorb`` (never waits on the GPU)
        behind any earlier chunk's still unread ones. While streams decode, each round's wait on its decode batch
        completes every chunk launched before that batch, so at most the last two chunks stay unread; with no stream
        decoding, the chunks of the filling prompts until a last chunk's result read (at most the admitted prompts'
        context over ``prompt_rows``)."""
        self.timed.append(self.timing)
        self.timing = self.e.layer_marks = None

    def _absorb(self) -> None:
        """Read the queued chunks whose events completed, oldest first (never waits; the rest stay queued). No
        measurement is dropped: one that had not completed when the next chunk began would otherwise be lost, and
        under load every chunk run whole is still running then."""
        while self.timed and all(events[-1].query() for _, events in self.timed[0][1]):
            self._sample(*self.timed.pop(0))

    def _sample(self, rows, marks, s) -> None:
        """One completed chunk: the stream's GPU prompt time (``Stream.prefill_chunk``) and, for a chunk of prompt
        arithmetic (more than DECODE_ROWS rows: short tails decode eagerly at another per-row cost), its per-layer
        times as a cost anchor of its rows (``prompt_costs``)."""
        from .target import DECODE_ROWS
        s.prefill_chunk(marks)
        if rows <= DECODE_ROWS:
            return
        ms = [None] * self.e.layer_count
        for first, events in marks:
            for j in range(1, len(events)):
                ms[first + j - 1] = events[j - 1].elapsed_time(events[j])
        if None not in ms:
            self.prompt_costs.add(rows, ms)

    def _fill_bypass(self) -> bool:
        """Drafting streams decode serially this round: a long fill (a prompt chunk paused across rounds, or a prompt
        with more than ``prompt_rows`` rows left) with at least ``draft_fill_bypass_width`` admitted requests, filling
        ones included (DeepSeek-V4.1 ``LoadAdaptiveDraftDecoder``). A prompt whose chunk runs within one round (a
        cached resume's short tail) leaves the decoding streams drafting."""
        limit = self.draft_fill_bypass_width
        if self.live() < limit:
            return False
        if self.split is None and not any(len(s.prompt) - s.pos > self.e.prompt_rows for s in self.filling):
            return False
        width = sum(not s.done and (s.cancel is None or not s.cancel.is_set())
                    for s in (*self.streams.values(), *self.filling))
        return width >= limit

    def _mode(self, drafting, commit=True, current=None):
        """The mode of the ``drafting`` streams' round: serial rounds (taps kept) during a long fill
        (``_fill_bypass``); otherwise a DFlash round of the depth ``_depth`` picks, always for latency-bound batches
        (padded rows within one tile: the C1 policy), and for wider batches when the measured tokens per ms beat
        serial steps at this batch size (periodic probe). ``commit``: count the choice (a launch makes it; a run-ahead
        check only asks; ``current``: the mode of the batch in flight, which a run-ahead would keep)."""
        from .graphs import MODE_SERIAL_TAPS, buckets, looks_up, verify_rows
        from .target import DECODE_ROWS
        if self._fill_bypass():
            self.draft_bypass_rounds += commit
            return MODE_SERIAL_TAPS
        bucket = next(b for b in buckets(self.e.streams) if b >= len(drafting))
        mode = self._depth(drafting, bucket, current)
        if bucket * self.e.round_rows[bucket] <= DECODE_ROWS or looks_up(mode):
            return mode
        n = verify_rows(self.e.round_rows, mode, bucket)
        round_ms, serial_ms = self.costs[(mode, bucket)], self.costs[(MODE_SERIAL_TAPS, bucket)]
        if self.tokens_per_round[n] * serial_ms >= round_ms or self.serial_rounds >= self.PROBE:
            if commit:
                self.serial_rounds = 0
            return mode
        self.serial_rounds += commit
        return MODE_SERIAL_TAPS

    def _depth(self, drafting, bucket, current=None):
        """MODE_ROUND, or a shallower round MODE_DEPTH + r where the bucket has them, whichever expects the most
        tokens per measured ms (the deeper on a tie): each stream's tokens a round of n verify rows are
        1 + a + ... + a^(n-1) with a its drafts' acceptance (``_accepted_rate``), and the shapes' costs are the
        round costs (``costs``: calibrated at startup, the bucket's depths and lookup rounds scaled together by its
        GPU-timed rounds, ``_collect``). With ``current`` (a run-ahead check: the batch in flight would continue at that depth) every
        other depth also pays the host decision a run-ahead hides (``decide_ms``): switching depth ends the
        run-ahead. A lookup round of r rows (where the bucket has them and every stream's rows fit its capacity)
        expects 1 + c + ... + c^L tokens a stream, c its copy acceptance and L its staged proposals (at most r - 1),
        and is taken only when strictly better in total and no slower for any stream (in a run-ahead check, from the
        proposals the round in flight leaves; host-staged, from the proposals at the round's anchor, or full ones
        where they are not made yet): a stream without a copy run
        sharing the round with one keeps its DFlash pace (each stream's expected tokens per ms at least those of the
        chosen DFlash depth)."""
        from .graphs import MODE_ROUND, depth_mode, lookup_mode
        n = self.e.round_rows[bucket]
        switch = self.decide_ms if current is not None else 0.0
        rates = [self._accepted_rate(s) for s in drafting]
        best, mode, pace = -1.0, MODE_ROUND, []
        tokens = [0.0] * len(rates)
        ahead = [0.0] * len(rates)
        for rows in range(1, n + 1):
            tokens = [t + a ** (rows - 1) for t, a in zip(tokens, rates)]
            key = (MODE_ROUND if rows == n else depth_mode(rows), bucket)
            if key not in self.costs:
                continue
            if key[0] == current:
                ahead = tokens
            cost = self.costs[key] + (switch if key[0] != current else 0.0)
            if (value := sum(tokens) / cost) >= best:
                best, mode, pace = value, key[0], [t / cost for t in tokens]
        if not any((lookup_mode(rows), bucket) in self.costs for rows in LOOKUP_ROWS):
            return mode
        if current is None:
            # host-staged: the round's anchor (``_launch``); a proposal made at an earlier anchor counts as full, and
            # ``_launch`` makes it current and decides again when a lookup round wins with it
            starts = [s.anchor for s in drafting]
            lengths = [len(s.proposal[1]) if s.proposal[0] == s.anchor else max(LOOKUP_ROWS) for s in drafting]
        else:
            # run-ahead check: the proposal is the round in flight's, continued after its expected tokens
            starts = [s.proposal[0] for s in drafting]
            lengths = [max(0, round(len(s.proposal[1]) - used)) for s, used in zip(drafting, ahead)]
        for rows in LOOKUP_ROWS:
            key = (lookup_mode(rows), bucket)
            if key not in self.costs or not all(self._fits(s, start, rows) for s, start in zip(drafting, starts)):
                continue
            cost = self.costs[key] + switch
            copied = [self._copy_tokens(s, rows, length) / cost for s, length in zip(drafting, lengths)]
            if sum(copied) > best and all(c >= p for c, p in zip(copied, pace)):
                best, mode = sum(copied), key[0]
        return mode

    def _fits(self, s, start, rows) -> bool:
        """A lookup round of ``rows`` rows from anchor position ``start`` writes inside the stream's admitted
        capacity (prompt + count + block positions)."""
        return start is not None and start + rows <= len(s.prompt) + s.count + self.e.block

    @staticmethod
    def _copy_tokens(s, rows, length) -> float:
        """A stream's expected tokens from a lookup round of ``rows`` rows with ``length`` proposals:
        1 + c + ... + c^L, L = min(rows - 1, length) (``_depth``)."""
        kept, missed = s.copied
        c = kept / (kept + missed)
        return sum(c ** k for k in range(min(rows - 1, length) + 1))

    def _propose(self, s, extra) -> None:
        """The stream's copy proposal at its next round (``s.proposal``: (anchor position, tokens)), unless it holds
        it already: its context made current with its decided reply and ``extra`` (decided, undelivered) tokens."""
        from .lookup import CopyLookup
        anchor = len(s.prompt) + len(s.out) + len(extra) - 1
        if s.proposal[0] == anchor:
            return
        if s.lookup is None:
            # a media prompt's own tokens (``_media_key``): its visual blocks' cache ids >= the vocabulary are no
            # embeddable proposals; the placeholder token is, and has the same length
            s.lookup = CopyLookup(s.prompt if s.vision is None else s.token_ids, LOOKUP_MATCH)
        known = s.lookup.n - len(s.prompt)
        if known < len(s.out):
            s.lookup.extend(s.out[known:])
            known = len(s.out)
        extra = list(extra)
        if known - len(s.out) < len(extra):
            s.lookup.extend(extra[known - len(s.out):])
        s.proposal = (anchor, s.lookup.propose(max(LOOKUP_ROWS)))

    @staticmethod
    def _accepted_rate(s):
        """A drafting stream's recent conditional draft acceptance: its drafts kept over kept plus rejected (decayed
        counts: ``ACCEPT_DECAY`` per round from the ``ACCEPT_PRIOR`` counts at admission)."""
        kept, missed = s.acceptance
        return kept / (kept + missed)

    def _launch(self, live, pending):
        """Launch the next batch: one forward per mode group; ``pending`` holds decided, undelivered tokens."""
        from .graphs import MODE_SERIAL, MODE_SERIAL_TAPS, buckets, looks_up, verifies, verify_rows
        e = self.e
        drafting = [s for s in live if s.drafts]
        serial = [s for s in live if not s.drafts]
        groups = []
        copying = bool(drafting) and next(b for b in buckets(e.streams) if b >= len(drafting)) in self.lookup_buckets
        if copying:
            for s in drafting:
                s.anchor = len(s.prompt) + len(s.out) + len(pending.get(id(s), ())) - 1
        mode = self._mode(drafting) if drafting else None
        if copying and looks_up(mode) and any(s.proposal[0] != s.anchor for s in drafting):
            # Copy proposals where the bucket has lookup rounds: those at this round's anchors are made behind the
            # launch (below) or at a run-ahead collection; one an earlier anchor made counts as full in the choice,
            # so only a lookup round that wins with them pays for current proposals before the launch (a lookup
            # choice commits nothing: ``_mode``).
            for s in drafting:
                self._propose(s, pending.get(id(s), ()))
            mode = self._mode(drafting)
        if mode is not None and verifies(mode):
            groups.append((mode, drafting))
        elif drafting:
            serial = drafting + serial              # one forward; their taps keep the drafter context
        if serial:
            groups.append((MODE_SERIAL_TAPS if drafting and not groups else MODE_SERIAL, serial))
        self.inflight = []
        events = self._events()
        events[0].record()
        for i, (mode, group) in enumerate(groups):
            bucket = next(b for b in buckets(e.streams) if b >= len(group))
            entries = []
            for s in group:
                extra = pending.get(id(s), ())
                last = extra[-1] if extra else s.out[-1]
                entries.append((s.slot, len(s.prompt) + len(s.out) + len(extra) - 1, last))
            full, drawn = self._records(group)
            rows = []
            if looks_up(mode):                          # each stream's staged proposals, padded with its anchor
                k = verify_rows(e.round_rows, mode, bucket) - 1
                for s, entry in zip(group, entries):
                    s.staged = s.proposal[1][:k]
                    rows += s.staged + [entry[2]] * (k - len(s.staged))
                self.draft_counts["lookup_rounds"] += len(group)
            t0 = time.perf_counter()
            out = e.announce(OP_BATCH, mode, bucket, len(entries), len(full),
                             [x for entry in entries for x in entry] + full + rows + [x for r in drawn for x in r])
            self.inflight.append((mode, bucket, group, entries, full, [r[0] for r in drawn], self._landing(out), t0,
                                  (events[i], events[i + 1]), list(e.marks)))
            events[i + 1].record()
        if copying:                     # behind the launch: the proposals at its anchors (copy acceptance, next choice)
            for s in drafting:
                self._propose(s, pending.get(id(s), ()))

    @staticmethod
    def _records(group):
        """A group's segments that need complete rows, and its device draw records (keyed draws first, then top-k:
        ``_draw``). A grammar stream whose grammar is idle (its next row unconstrained: thinking, before the answer
        starts) is decided on the device like a stream without one, by its draw or the compact greedy packet;
        ``_idle_rows`` stops its chain at the first row the grammar then constrains."""
        full, drawn = [], []
        for g, s in enumerate(group):
            idle = s.constraint is not None and s.constraint.idle()
            if s.draw is not None and (s.constraint is None or idle):
                drawn.append([g, *s.draw])
            elif s.full and not (idle and s.greedy and s.history is None and s.probabilities is None):
                full.append(g)
        drawn.sort(key=lambda record: record[1])
        return full, drawn

    def _events(self):
        events = self.events[self.flip]
        self.flip ^= 1
        return events

    @staticmethod
    def _landing(out):
        """Rank 0's copies of a launched group's outputs: the compact packet, proposals, device draws and a run-ahead
        round's staged (starts, anchors) go to pinned host memory behind the group (non-blocking device-to-host
        copies; the group's done event follows them), so collecting it reads them with no other device wait: not
        behind work launched after it (prompt layer groups, a run-ahead successor that replays the same graph and
        overwrites its outputs). Complete rows stay on the device for the host sampler."""
        compact, proposals, rows, aligned, draws, *ahead = out
        host = lambda t: None if t is None else t.to("cpu", non_blocking=True)
        landed = host(compact)
        if draws is not None:           # checks that are the whole compact packet (``_draw``) land once
            draws = (host(draws[0]), landed if draws[1] is compact else host(draws[1]))
        return (landed, host(proposals), rows, aligned, draws, tuple(map(host, ahead[0])) if ahead else None)

    def _can_run_ahead(self) -> bool:
        """The batch in flight continues unchanged one more round whatever tokens it decides: the same streams are
        decoding (none ended, added or yielded since its launch), each decided on the device (plain greedy from the
        compact packet, or a device draw: no grammar, penalties, probabilities, forced reply or complete rows), each
        with more reply tokens left than its rows this round (no count-based end), no group of a shape that gathers
        complete rows, and the drafting streams' mode unchanged (``_mode``, uncommitted). The rows of a stream that
        ends on an end token anyway lie inside its admitted capacity: prompt + count + block rows."""
        from .graphs import gathers_all, looks_up, verify_rows
        batch = self.inflight
        members = [s for record in batch for s in record[2]]
        current = [s for s in self.streams.values() if not s.done]
        if len(current) != len(members) or {id(s) for s in current} != {id(s) for s in members}:
            return False
        for mode, bucket, group, *_ in batch:
            n = verify_rows(self.e.round_rows, mode, bucket)
            if gathers_all(mode, bucket) or looks_up(mode) or any(
                    (s.full and s.draw is None) or s.constraint is not None or s.count - len(s.out) <= n
                    for s in group):
                return False
        drafting = [s for s in members if s.drafts]
        if not drafting:
            return True
        mode = self._mode(drafting, commit=False, current=batch[0][0])
        self.draft_counts["lookup_breaks"] += looks_up(mode)     # run-ahead ended for a lookup round
        return mode == batch[0][0]

    def _launch_ahead(self):
        """Launch the run-ahead successor of the batch in flight (``_can_run_ahead``) or return None: each group
        again, staged on the device (``OP_AHEAD``). Its rows' (start, anchor) entries are filled in from the batch
        in flight once that is collected (``_followed``)."""
        if not self.RUN_AHEAD or not self._can_run_ahead():
            return None
        e = self.e
        drafting = [s for record in self.inflight for s in record[2] if s.drafts]
        if drafting:
            self._mode(drafting, current=self.inflight[0][0])    # the launch's mode choice (its probe count)
        batch = []
        events = self._events()
        events[0].record()
        for i, (mode, bucket, group, *_) in enumerate(self.inflight):
            _, drawn = self._records(group)
            t0 = time.perf_counter()
            out = e.announce(OP_AHEAD, mode, bucket, len(group), 0, [x for r in drawn for x in r])
            batch.append((mode, bucket, group, [None] * len(group), [], [r[0] for r in drawn], self._landing(out), t0,
                          (events[i], events[i + 1]), list(e.marks)))
            events[i + 1].record()
        return batch

    @staticmethod
    def _followed(before, ahead, decided):
        """The run-ahead batch ``ahead`` with each stream's (slot, start, anchor) as the host decided them in its
        predecessor ``before``: the anchor's position moved on by the tokens chosen, the last of them the anchor.
        A stream that failed has none (it ended)."""
        chosen = {id(s): c for s, c in decided if c is not None}
        for previous, record in zip(before, ahead):
            for g, s in enumerate(record[2]):
                c = chosen.get(id(s))
                if c is not None:
                    slot, start, _ = previous[3][g]
                    record[3][g] = (slot, start + len(c), c[-1])
        return ahead

    def _collect(self, ahead=False):
        """Wait (GIL released) for the batch in flight; decide each live stream's tokens: [(stream, chosen | None)]
        (None: the request failed alone, its error set). ``ahead``: its run-ahead successor is launched, so the copy
        proposals at the successor's anchors are made here (a host-staged next round makes them behind its launch)."""
        from providerone.cuda.sampling import sample_rows
        from providerone.cuda.tp_rows import greedy_tokens, score_token

        from .graphs import drafts, looks_up, verifies, verify_rows
        e = self.e
        waited = time.perf_counter()
        first, last = self.inflight[0][8][0], self.inflight[-1][8][1]
        last.synchronize()                              # the batch and its host copies (``_landing``)
        now = time.perf_counter()
        self.round_ms = 0.8 * self.round_ms + 0.2 * first.elapsed_time(last)
        decided = []
        for (mode, bucket, group, entries, full, drawn, (compact, proposals, rows, aligned, draws, staged), t0,
             (started, done), marks) in self.inflight:
            n = verify_rows(e.round_rows, mode, bucket)
            key = (mode, bucket)
            measured = self.costs[key]
            self.costs[key] = 0.9 * measured + 0.1 * started.elapsed_time(done)
            if verifies(mode):
                # The bucket's other DFlash depths and lookup rounds, not timed while not taken, scale with this one,
                # so a stale (cheaper) shape is not chosen as the context grows. Their cost ratios therefore stay those
                # of the startup calibration (position 0); timed rounds move only their common scale.
                for other in self.depth_keys.get(bucket, ()):
                    if other != key:
                        self.costs[other] *= self.costs[key] / measured
            proposed = proposals.view(bucket, n - 1).tolist() if proposals is not None else None
            if staged is not None:                      # a run-ahead round: the device's (start, anchor) per stream
                staged = list(zip(*(t.tolist() for t in staged)))
            if compact is not None:
                greedy = greedy_tokens(compact, compact.shape[1])     # [world, rows, 3] (landed on the host)
                fullrow = {g: g if aligned else i for i, g in enumerate(full)}
            else:                                              # complete rows for every segment
                fullrow = {g: g for g in range(len(group))}
            drawrow = {}
            if drawn:                                          # device draws: tokens and their rows' checks
                tokens, checks = draws
                drawn_tokens = tokens.tolist()
                drawn_checks = greedy_tokens(checks, len(drawn_tokens))
                drawrow = {g: i for i, g in enumerate(drawn)}
            gained = drafted = 0
            histogram = None
            if drafts(mode):                                   # every member drafts (``_launch``)
                self.verify_rounds_by_active[len(group)] += 1
                histogram = self.accepted_by_active[len(group)]
            for g, s in enumerate(group):
                if s.done or self.streams.get(s.sid) is not s:
                    continue                                    # ended/cancelled/yielded after this launch
                if staged is not None and (entries[g] is None or tuple(entries[g][1:]) != staged[g]):
                    # every rank ran rows the host did not choose: replies would leave their serial chains
                    raise RuntimeError("a Gemma 4 SM70 run-ahead round diverged from the host's decision "
                                       f"(stream {s.sid}: host {entries[g]}, device {staged[g]})")
                start, anchor = entries[g][1], entries[g][2]
                inputs = [anchor] + (proposed[g] if proposed is not None else s.staged if looks_up(mode) else [])
                emitted = len(s.out)                    # the launch-time pending tokens were delivered since
                room = s.count - emitted
                try:
                    logits = rows[fullrow[g] * n:(fullrow[g] + 1) * n] if g in fullrow else None
                    if s.forced is not None:
                        sampled = s.forced[emitted:emitted + n]
                    elif g in drawrow:
                        i = drawrow[g] * n
                        if any(error is not None for _, error in drawn_checks[i:i + n]):
                            raise ValueError("sampling scores contain NaN or positive infinity, or no finite score")
                        sampled = drawn_tokens[i:i + n]
                    elif logits is None:
                        if any(error is not None for _, error in greedy[g * n:(g + 1) * n]):
                            raise ValueError("sampling scores contain NaN or positive infinity, or no finite score")
                        sampled = [token for token, _ in greedy[g * n:(g + 1) * n]]
                    elif verifies(mode):
                        inputs, masked = self._verify_rows(s, inputs, logits)
                        sampled = sample_rows(masked, list(range(start + 1, start + len(inputs) + 1)), s.sampling)
                    else:
                        sampled = sample_rows(self._shape(s, logits), [start + 1], s.sampling)
                    if logits is None and s.constraint is not None and len(inputs) > 1:
                        # a device-decided chain (any DFlash depth) of an idle grammar: cut where it constrains
                        inputs, sampled = self._idle_rows(s, inputs, sampled)
                    chosen = _accepted(sampled, inputs, room, self._ends(s)) if verifies(mode) else sampled[:1]
                    if s.probabilities is not None:
                        for row in range(len(chosen)):
                            score_token(s, logits[row:row + 1], start + row, chosen[row], (row, n))
                    if s.constraint is not None:
                        s.constraint.advance(chosen)
                    if s.history is not None:
                        s.history.extend(chosen)
                except Exception as error:          # noqa: BLE001  (this request fails alone)
                    s.error, s.done, s.finished = error, True, time.perf_counter()
                    decided.append((s, None))
                    continue
                s.counted(1 + len(s.staged) if looks_up(mode) else n)     # a lookup round's padding is no draft
                if looks_up(mode):
                    self.draft_counts["lookup_tokens"] += len(chosen)
                if s.drafts and bucket in self.lookup_buckets:
                    # Copy acceptance, whatever round this was (run-ahead DFlash rounds included): the copy proposal
                    # at this round's anchor (made behind its launch, or when the round before it was collected)
                    # against the tokens it chose (censored where the chain ended first); with a run-ahead
                    # successor launched, then the proposal at its anchor.
                    if s.proposal[0] == start and s.proposal[1]:
                        proposal, kept = s.proposal[1], 0
                        compared = min(len(proposal), len(chosen))
                        while kept < compared and proposal[kept] == chosen[kept]:
                            kept += 1
                        held, lost = s.copied
                        s.copied = (ACCEPT_DECAY * held + kept, ACCEPT_DECAY * lost + (kept < compared))
                    if ahead:
                        self._propose(s, chosen)
                if histogram is not None:
                    gained += len(chosen)
                    drafted += 1
                    kept = 0                                    # leading drafts this round accepted
                    while kept < min(len(chosen), len(inputs) - 1) and chosen[kept] == inputs[kept + 1]:
                        kept += 1
                    histogram[kept] += 1
                    # a draft is rejected where a chosen token differs from it (not where room, an end or the
                    # grammar cut the chain)
                    missed = kept < min(len(chosen), len(inputs) - 1)
                    held, lost = s.acceptance
                    s.acceptance = (ACCEPT_DECAY * held + kept, ACCEPT_DECAY * lost + missed)
                decided.append((s, chosen))
            if drafted:
                self.tokens_per_round[n] = 0.8 * self.tokens_per_round[n] + 0.2 * (gained / drafted)
            if TRACE:
                k = self.trace.setdefault(key, [0] + [0.0] * 7)
                m = marks
                k[0] += 1
                for i, dt in enumerate((now - t0, time.perf_counter() - now, m[0] - t0, m[1] - m[0], m[2] - m[1],
                                        waited - m[2], now - waited)):
                    k[1 + i] += dt * 1000
                if k[0] % 200 == 0:
                    f = [round(v / k[0], 3) for v in k[1:]]
                    print(f"[trace] {key}: {k[0]} rounds, launch-to-done {f[0]} decide {f[1]} | send {f[2]} stage "
                          f"{f[3]} replay-call {f[4]} until-wait {f[5]} wait {f[6]} ms, DFlash tokens/round "
                          f"{self.tokens_per_round.get(n if drafts(mode) else e.round_rows.get(bucket), 0.0):.2f}",
                          flush=True)
        self.inflight = []
        # the host decision a round without run-ahead leaves the GPU idle for (``_depth``; a lower bound of that
        # gap, which also holds the wake-up and the next launch)
        self.decide_ms = 0.8 * self.decide_ms + 0.2 * (time.perf_counter() - now) * 1000
        return decided

    @staticmethod
    def _idle_rows(s, inputs, sampled):
        """A grammar stream's chain decided on the device while its grammar was idle (``_records``): its unmasked
        rows are the serial masked sampler's choices up to the first row the grammar constrains (a proposed think end
        or answer start reaches it), whose token needed the mask: the chain stops there (and where the grammar keeps
        no later proposal)."""
        window = s.constraint.window(inputs, list(range(-1, len(inputs) - 1)))
        stop = min(window.rows, default=len(window.tokens))
        return inputs[:stop], sampled[:stop]

    @staticmethod
    def _verify_rows(s, inputs, logits):
        """A drafting stream's verify chain and its rows to sample: without a grammar, ``inputs`` (anchor, proposals)
        and their complete rows. With one, the leading proposals a grammar path can take (a chain loses only a suffix)
        and their rows, each constrained row masked along its path (a copy: ``logits`` stay the target's scores for
        ``score_token``); the first proposal it cannot keep is resampled from its parent's masked row."""
        if s.constraint is None:
            return inputs, logits
        window = s.constraint.window(inputs, list(range(-1, len(inputs) - 1)))
        rows = logits[:len(window.tokens)]
        if window.rows:
            rows = s.constraint.mask(rows.clone(), window)
        return window.tokens, rows

    @staticmethod
    def _shape(s, logits):
        if s.constraint is not None:
            logits = logits.clone()
            s.constraint.mask(logits)
        if s.history is not None:
            logits = s.history.apply(logits, copy=s.constraint is None)
        return logits

