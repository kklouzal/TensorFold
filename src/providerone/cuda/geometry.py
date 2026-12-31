"""Cache and loader geometry shared by CUDA family constructors."""

from __future__ import annotations

import math
import re

from .capacity import Geometry, Weights, headers, itemsize

PREFILL_ROWS = 2048     # a prompt chunk's rows: Flash Next and GLM keep buffers of this many rows
PROMPT_SHARE = 32       # a dense prompt chunk's arrays take at most this fraction of the GPU's memory
PREFILL_ATT_ROWS = 256  # Flash Next's prompt attention block
# Flash Next's multi-CTA block select scratch: rows, tile, slices (attention's MULTI_ROWS - 1, SELECT_TB, SELECT_SLICES)
QSA_SELECT_ROWS, QSA_SELECT_TILE, QSA_SELECT_SLICES = 31, 2048, 64
CENTROID_TABLE_BYTES = 1536  # each Flash Next attention scratch's 64 + 256 float32 centroids (caching-allocator blocks)
THRESHOLD_TABLE_BYTES = 1024  # and its 255 float32 eight-bit lifting thresholds
MULTI_GRAPH_ENV = "PROVIDERONE_MULTI_GRAPH_MIB"   # Flash Next's captured concurrent rounds: their memory budget (MiB)
MLA_PROMPT_ATT_ROWS = 512   # GLM's prompt-chunk rows one dense latent attention call takes (forward.PROMPT_ATT_ROWS)
MLA_SELECT_ROWS = 512       # GLM's prompt-chunk rows whose pool scores are held at once (sparse.SELECT_ROWS)


def multi_graph_request() -> int | None:
    """Captured-round request: None selects remaining service memory; numeric MiB are exact ceilings."""

    import os

    value = os.environ.get(MULTI_GRAPH_ENV, "").strip()
    if not value:
        return None
    digits = value.lstrip("0") or "0"                    # bounded before int(): any length is refused by name
    if not (value.isascii() and value.isdecimal()) or len(digits) > 5 or int(digits) > 65536:
        raise ValueError(f"{MULTI_GRAPH_ENV}: 0 to 65,536 MiB, not {value[:32]!r}")
    return int(digits) << 20


def multi_static_bytes(t: dict, streams: int, each: int, mtp: bool, *, gdn_pointer_fields: int = 2) -> int:
    """Flash Next's concurrent decoder's static round tables, each a device array and its pinned mirror
    (``gdn_multi.RoundTables``; ``attn_multi.StepTables`` for the verify and, with ``mtp``, the MTP steps), and its
    pinned codec status words (``MultiDecoder.kv_host``), in bytes."""

    device, host = multi_static_domains(t, streams, each, mtp, gdn_pointer_fields=gdn_pointer_fields)
    return device + host


def multi_static_domains(t: dict, streams: int, each: int, mtp: bool, *, gdn_pointer_fields: int = 2) -> tuple[int, int]:
    """Actual device slabs and pinned host mirrors; neither is an extra copy of the other domain."""
    if type(gdn_pointer_fields) is not int or gdn_pointer_fields not in (2, 8):
        raise ValueError("GDN pointer fields must select the ordinary or native-Half ABI")
    linear, attention = layer_counts(t)
    rows = streams * each
    tables = ((8 * rows + 2 * streams + 1 + rows) * 4 + gdn_pointer_fields * linear * streams * 8
              + (1 + mtp) * (2 * rows + 2 * streams) * 4 + (attention * 6 + 4 + mtp * 10) * streams * 8)
    return tables, tables + 8 * streams


PREFILL_ROWS_ENV = "PROVIDERONE_PREFILL_ROWS"   # `serve --prefill-rows` sets it; the engine reads only this
SM70_PREFILL_ROWS = 1024  # Flash Next on V100 without an explicit setting (see indexed_prefill_rows)


def prefill_rows_value(text: str, source: str = PREFILL_ROWS_ENV) -> int:
    """A prompt-piece row count: a decimal 256 to 16,384."""

    value = str(text).strip()
    if not value.isdecimal() or not 256 <= int(value) <= 16384:
        raise ValueError(f"{source}: 256 to 16,384 rows, not {text!r}")
    return int(value)


def indexed_prefill_rows(capability: tuple[int, int] | None = None) -> int | None:
    """Flash Next prompt-piece rows: PROVIDERONE_PREFILL_ROWS (`serve --prefill-rows` overrides it) if set; else
    1,024 on SM70 (capability (7, 0)), where the measured 2,048-row pieces trade per-stream decode at C>=8 for
    prefill and TTFT (README); else None, the engine's own plan."""

    import os

    value = os.environ.get(PREFILL_ROWS_ENV, "").strip()
    if value:
        return prefill_rows_value(value)
    return SM70_PREFILL_ROWS if capability == (7, 0) else None


# While replies decode, a prompt pass runs in layer groups with a decode round after each, so a reply waits about one
# group plus one round (ms) instead of the whole pass (Flash Next TP merged targets, Gemma 4 SM70 and DeepSeek-V4.1
# SM70). User decisions: the prompt throughput this costs while prompts and replies overlap is the intended trade
# (2026-11-20, 175 ms); 120 ms (2026-12-05), after DeepSeek-V4.1 agent replies overlapping another session's fresh
# 21-30K-token prompt decoded at 15-52 tok/s (one round per ~200 ms); then 160 ms (2026-12-05, after testing 120).
DECODE_GAP_MS = 160.0


def group_target(gap_ms: float, round_ms: float) -> float:
    """A layer group's cost target (ms): the gap less one decode round, but at least a quarter of the gap."""
    return max(gap_ms - round_ms, gap_ms / 4)


def layer_groups(cost: list[float], target: float) -> list[int]:
    """Layer stops (exclusive ends, the last = every layer) of a prompt pass run in groups between decode rounds:
    groups of about equal ``cost`` (per layer, any unit), each at most ``target``. A layer that exceeds it by itself is
    its own group, and the layers before and after it are planned as if they were passes of their own: one such layer
    otherwise pushed every other cut toward single layers (DeepSeek-V4.1 past 250K context: about 75 groups for 12)."""

    L = len(cost)
    stops, first = [], 0
    for over in [*(i for i, ms in enumerate(cost) if ms > target), L]:
        if first < over:
            stops += [first + stop for stop in _even_groups(cost[first:over], target)]
        if over < L:
            stops.append(over + 1)
        first = over + 1
    return stops


def _even_groups(cost: list[float], target: float) -> list[int]:
    """``layer_groups`` of layers that each cost at most ``target``. Cuts fall at the nearest layer boundary; since one
    may overshoot by half a layer, groups are added until none exceeds the target or as many as layers were tried (with
    layers near the target, a group of two may then still exceed it a little)."""

    L = len(cost)
    total = sum(cost)
    parts = min(L, math.ceil(total / target))
    if parts <= 1:
        return [L]
    while True:
        stops, done = [], 0.0
        for i, ms in enumerate(cost):
            if done + ms / 2 >= total * (len(stops) + 1) / parts:     # cut at the nearest layer boundary
                stops.append(i)
            done += ms
        stops = sorted({x for x in stops if 0 < x < L}) + [L]
        edges = [0] + stops
        if parts >= L or max(sum(cost[a:b]) for a, b in zip(edges, edges[1:])) <= target:
            return stops
        parts += 1


class UnitCosts:
    """Per-unit GPU time (ms) of a prompt chunk (units: DeepSeek-V4.1 SM70 half-layers, Gemma 4 SM70 layers) as a
    function of its rows, from two measured anchors: a small chunk (first the startup warm-up) and a large one, at
    least twice its rows. Between them, linear; beyond them, the
    bound the measurement gives (a unit's time never falls with more rows, and per row never rises, a part of it
    being fixed per launch): below the small anchor its time, above the large one its time scaled by the rows.
    The anchors' slope is never extrapolated: from two small chunks (fixed launch cost dominates, so their times
    are flat within noise) it would put a large chunk near the small one's cost and run it in one group."""

    def __init__(self, rows: int, ms: list[float]):
        if rows < 1 or not ms:
            raise ValueError("a unit cost sample needs rows >= 1 and one time per unit")
        self.small = (rows, list(ms))
        self.large = None

    def add(self, rows: int, ms: list[float]) -> None:
        """A completed chunk's per-unit times replace the anchor of its size: the large one for a chunk of at least
        half its rows (and twice the small one's), the small one for a chunk of at most twice its rows (and half the
        large one's). Without a large anchor, a chunk at least twice the small anchor's rows becomes it, and one at
        most half of them becomes the small anchor, the old one the large. Chunks in between change neither."""
        if rows < 1 or len(ms) != len(self.small[1]):
            raise ValueError("a unit cost sample must time every unit")
        r0 = self.small[0]
        if self.large is None:
            if rows >= 2 * r0:
                self.large = (rows, list(ms))
            elif 2 * rows <= r0:
                self.large, self.small = self.small, (rows, list(ms))
            else:
                self.small = (rows, list(ms))
            return
        r1 = self.large[0]
        if 2 * rows >= r1 and rows >= 2 * r0:
            self.large = (rows, list(ms))
        elif rows <= 2 * r0 and 2 * rows <= r1:
            self.small = (rows, list(ms))

    def predict(self, rows: int) -> list[float]:
        r0, m0 = self.small
        if rows <= r0:
            return list(m0)
        if self.large is None or rows >= self.large[0]:
            r1, m1 = self.large or self.small
            return [ms * rows / r1 for ms in m1]
        r1, m1 = self.large
        return [a + max(0.0, b - a) * (rows - r0) / (r1 - r0) for a, b in zip(m0, m1)]


def size(info: dict, name: str = "tensor") -> int:
    return math.prod(info["shape"]) * itemsize(info, name)


def padded(info: dict, shape: list[int], *, float32: bool = False, name: str = "tensor") -> int:
    dims = list(shape)
    if info["dtype"] in ("U32", "I32") and len(dims) >= 2:
        dims[-2] = ((dims[-2] + 63) // 64) * 64
    return math.prod(dims) * (4 if float32 else itemsize(info, name))


def linear_weights(name: str, info: dict) -> tuple[int, int]:
    if name.startswith("vision_tower") or ".mtp." in name or name.startswith("mtp."):
        return 0, 0
    amount = padded(info, info["shape"], float32=name.endswith((".A_log", ".dt_bias")), name=name)
    return amount * (2 if "lm_head." in name else 1), 0


def exl3_weights(name: str, info: dict) -> tuple[int, int]:
    """A 27B EXL3 pack as loaded: tensors as stored, the head's words and svh once more for the drafter's slice; vision and MTP skipped."""

    if ".visual." in name or name.startswith(("model.visual.", "vision_tower", "mtp.")) or ".mtp." in name:
        return 0, 0
    amount = padded(info, info["shape"], float32=name.endswith((".A_log", ".dt_bias")), name=name)
    return (amount * 7 // 5 if name in ("lm_head.trellis", "lm_head.svh") else amount), 0


def exl3_workspace(largest: int, rows: int, width: int) -> int:
    """The EXL3 prompt matmul's decoded W_q (``largest`` weights) and rotated inputs (``rows`` of ``width``), fp16."""

    return 2 * (largest + rows * width)


def exl3_indexed_scratch(t: dict, window: int, rows: int) -> int:
    """Flash Next's EXL3 buffers: routed windows of ``window`` rows, prompt matmul workspace and n-gram staging for ``rows``."""

    d, hc, slots = int(t["hidden_size"]), int(t.get("hc_count", 1)), int(t.get("num_experts_per_tok", 1)) + 1
    width = int(t.get("moe_intermediate_size", d))
    heads, hd = int(t["num_attention_heads"]), int(t.get("head_dim") or d // int(t["num_attention_heads"]))
    conv = 2 * int(t["linear_num_key_heads"]) * int(t["linear_key_head_dim"]) + \
        int(t["linear_num_value_heads"]) * int(t["linear_value_head_dim"])
    pairs = window * slots
    unique = min(pairs, int(t["num_experts"]) + 1)
    moe = pairs * (4 * d + 2 * width + 4 * max(8 * width, 2 * d) + 4 * d)
    moe += unique * (window + 1) * 4 + 4  # IDs, member rows and the unique-expert count
    largest = d * max(2 * heads * hd, conv, hc * d)
    ple = rows * (4 * 81 * 2 * int(t.get("heads_per_ngram", 8)) + 2 * int(t.get("ple_embed_dim") or d))
    return moe + exl3_workspace(largest, rows * hc, max(d, heads * hd)) + ple


def with_fixed(geometry: Geometry, extra: int, *, label: str = "additional_workspace") -> Geometry:
    """``geometry`` plus ``extra`` bytes that do not grow with the cache."""

    def breakdown(slots):
        values = dict(geometry.breakdown_at(slots))
        values[label] = values.get(label, 0) + extra
        return values
    return Geometry(lambda slots: geometry.bytes_at(slots) + extra, geometry.reserve, geometry.minimum_slots,
                    breakdown if geometry.breakdown_at is not None else None,
                    maximum_slots=geometry.maximum_slots)


def indexed_weights(world: int, mtp: bool, mapped_tables: bool = True):
    def transform(name: str, info: dict) -> tuple[int, int]:
        if "vision" in name or ".visual." in name or (not mtp and (name.startswith("mtp.") or ".mtp." in name)):
            return 0, 0
        if ".ngram_embedding.shard_" in name or name.endswith(".ngram_embedding.trellis"):     # host pages if mapped
            return 0, size(info, name) if mapped_tables else 0
        shape = list(info["shape"])
        if world > 1 and not info.get("split"):
            if ".switch_mlp." in name or ".shared_expert." in name:
                axis = -1 if ".down_proj." in name else -2
                shape[axis] //= world
            elif ".indexer." not in name and (".self_attn." in name or ".linear_attn." in name):
                if any(f".{part}." in name for part in ("q_proj", "k_proj", "v_proj", "in_proj_qkv", "in_proj_z",
                                                        "in_proj_a", "in_proj_b", "conv1d")):
                    shape[0] //= world
                elif any(f".{part}." in name for part in ("o_proj", "out_proj")):
                    shape[-1] //= world
                elif name.endswith((".A_log", ".dt_bias")):
                    shape[0] //= world
            elif name.endswith(("lm_head.weight", "lm_head.scales", "lm_head.biases")):
                shape[0] //= world
        cast = name.endswith((".A_log", ".dt_bias", ".q_norm.weight", ".k_norm.weight", ".hc_norm.weight"))
        amount = padded(info, shape, float32=cast, name=name)
        if mtp and "lm_head." in name:
            amount *= 2  # the additional vocabulary-subset draft head
        return amount, 0
    return transform


def split_weights(rule, world: int = 2):
    def transform(name: str, info: dict) -> tuple[int, int]:
        kind = rule(name)
        if kind == "drop":
            return 0, 0
        shape = list(info["shape"])
        if not info.get("split") and kind != "rep":
            axis = {"row": 0, "col": -1, "dim1": 1}[kind]
            if shape[axis] % world:
                raise ValueError(f"checkpoint tensor does not split evenly: {name}")
            shape[axis] //= world
        if name.startswith("lm_head."):
            shape[0] //= world
        cast = name.endswith((".A_log", ".dt_bias", ".hc_attn_base", ".hc_attn_scale", ".hc_ffn_base",
                              ".hc_ffn_scale", ".e_score_correction_bias"))
        total = padded(info, shape, float32=cast, name=name)
        if name == "lm_head.weight" and info["dtype"] in ("BF16", "F16", "F32"):
            total += math.prod(shape) * 9 // 16  # the additional 4-bit draft head
        return total, 0
    return transform


def kv_bytes(head_dim: int, bits: int = 16, *, group: int = 32, scale_bytes: int = 2) -> int:
    """One position's keys (or values) for one KV head: bf16, or codes plus an fp16 scale per 32 values."""

    if any(type(value) is not int for value in (head_dim, bits, group, scale_bytes)):
        raise ValueError("KV geometry dimensions, bits and metadata sizes must be integers")
    if head_dim <= 0 or not 1 <= bits <= 16 or group <= 0 or scale_bytes <= 0:
        raise ValueError("KV geometry requires positive dimensions/metadata and 1..16 bits")
    if bits == 16:
        return 2 * head_dim
    if head_dim % group or head_dim * bits % 8:
        raise ValueError(f"a quantized KV cache needs a positive head dim that is a multiple of {group}, "
                         f"not {head_dim}, and positive scale bytes")
    return head_dim * bits // 8 + head_dim // group * scale_bytes


def _kv_pair_bytes(head_dim: int, bits: int, group: int, scale_bytes: int,
                   pair: tuple[tuple[int, int, int], tuple[int, int, int]] | None) -> tuple[int, int]:
    """Per-head K+V row bytes and per-cache dummy scale bytes, independent of row count."""

    sides = ((bits, group, scale_bytes),) * 2 if pair is None else pair
    if len(sides) != 2 or any(len(side) != 3 for side in sides):
        raise ValueError("KV geometry requires ordered key/value (bits, group, scale_bytes) triples")
    row = sum(kv_bytes(head_dim, side[0], group=side[1], scale_bytes=side[2]) for side in sides)
    return row, sum(2 for side in sides if side[0] == 16)


def layer_counts(t: dict) -> tuple[int, int]:
    if "layer_types" in t:
        linear = sum(kind == "linear_attention" for kind in t["layer_types"])
        return linear, len(t["layer_types"]) - linear
    layers, interval = int(t["num_hidden_layers"]), int(t.get("full_attention_interval", 4))
    return layers - layers // interval, layers // interval


def prompt_row_bytes(t: dict, world: int = 1) -> int:
    """Bytes one dense prompt row's arrays hold at once, drafter taps included (the 27B measured 306-315 KiB)."""

    return 16 * (int(t["hidden_size"]) + int(t["intermediate_size"]) // world)


def prompt_rows(total: int, row_bytes: int, most: int = 4096) -> int:
    """Prompt chunk rows: a multiple of 512 up to ``most`` whose arrays fit a PROMPT_SHARE-th of ``total``."""

    return max(512, min(most, total // PROMPT_SHARE // row_bytes // 512 * 512))


ARENA_GRANULE = 2 << 20     # conservative admission granule; the actual VMM mapping granule must divide this
                            # (``kv_arena``: 2 MiB on the qualified GPUs)


def arena_kv_bytes(attention: int, kv_heads: int, head_dim: int, window: int) -> int:
    """Mapped-cache bound from prepared per-rank dimensions: each layer's BF16 K/V side rounds independently."""

    tensor = max(0, window) * kv_heads * head_dim * 2
    return attention * 2 * (-(-tensor // ARENA_GRANULE) * ARENA_GRANULE)


def live_kv(t: dict, world: int, window: int) -> int:
    """A dense stream's attention caches at ``window`` rows: each layer's keys and values an arena mapped in place
    (no growth copy), rounded up to ``ARENA_GRANULE``."""

    _, attention = layer_counts(t)
    hd = int(t.get("head_dim") or int(t["hidden_size"]) // int(t["num_attention_heads"]))
    return arena_kv_bytes(attention, int(t["num_key_value_heads"]) // world, hd, window)


def routed_expert_width(t: dict, world: int, expert_tensor_parallel_size=None) -> int:
    """Prepared routed width only; nonexpert and shared dimensions retain TP."""
    divisor = world if expert_tensor_parallel_size is None else expert_tensor_parallel_size
    if (type(divisor) is not int or divisor <= 0 or expert_tensor_parallel_size is not None
            and (world != 8 or divisor not in (2, 4, 8))):
        raise ValueError("explicit routed expert geometry requires TP8 with ETP8/4/2")
    full = int(t.get("moe_intermediate_size", t.get("intermediate_size", t["hidden_size"])))
    if full % divisor:
        raise ValueError("routed expert width must divide its prepared ETP")
    return full // divisor


def gdn_geometry(t: dict, world: int, reserve: int, *, indexed: bool = False, mtp: bool = False,
                 kv_bits: int = 16, rows: int | None = None, prompt: int = 0, evicts: bool = False,
                 kept: int = 2, prefill_rows: int = PREFILL_ROWS, kv_status: bool = False,
                 kv_pair: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None,
                 indexer_raw_device_bytes: int | None = None, expert_tensor_parallel_size=None) -> Geometry:
    """``rows``: widest verify; ``prompt``: chunk rows sharing its scratch; ``kept``: retained prefix states.
    Non-indexed attention uses arenas: ``evicts`` charges one live lineage, otherwise ``kept`` plus the current one.
    Non-indexed ``mtp`` also retains the MoE decoder's separate graph state and ordinary MTP head caches.
    ``indexer_raw_device_bytes`` replaces each indexed raw-history allocation
    with its owner's bounded persistent bytes; pooled keys remain on device."""

    if indexer_raw_device_bytes is not None and (
            type(indexer_raw_device_bytes) is not int or indexer_raw_device_bytes < 0 or not indexed):
        raise ValueError("bounded raw indexer device bytes require nonnegative integer bytes and indexed attention")
    linear, attention = layer_counts(t)
    d, h = int(t["hidden_size"]), int(t["num_attention_heads"]) // world
    hk = local_kv_heads(t, world)
    hd = int(t.get("head_dim") or d // int(t["num_attention_heads"]))
    nk, nv = int(t["linear_num_key_heads"]) // world, int(t["linear_num_value_heads"]) // world
    dk, dv = int(t["linear_key_head_dim"]), int(t["linear_value_head_dim"])
    conv = int(t["linear_conv_kernel_dim"])
    streams = int(t.get("hc_count", 1))
    index_dim, ratio = int(t.get("indexer_head_dim", 128)), int(t.get("indexer_compress_ratio", 4))
    width = 2 * nk * dk + 2 * nv * dv + 2 * nv
    # Persistent state, retained recurrent prefixes, rollback and row replay inputs.
    # A commit publishes the new recurrent state before the old one goes; MoE MTP graphs own one more state.
    retained = kept + 2 + int(mtp)
    fixed = linear * ((4 + kept if indexed else retained) * nv * dk * dv * 4 +
                      (2 + kept if indexed else retained) * (conv - 1) * (2 * nk * dk + nv * dv) * 2)
    rows = rows or (64 if indexed else 128)
    fixed += linear * rows * (width * 2 + nk * dk * 4 + nv * dv * 4 + nv * 8)
    # Bound the concurrent activation arrays, MoE expert rows, logits and split-K scratch.
    slots = int(t.get("num_experts_per_tok", 1)) + 1
    intermediate = routed_expert_width(t, world, expert_tensor_parallel_size)
    extent = d * streams + int(t["vocab_size"]) // world + slots * (intermediate + d) + width + h * hd
    fixed += max(16 * rows * extent * 4, prompt * prompt_row_bytes(t, world) if prompt else 0)
    fixed += (2 if mtp else 1) * 32 * rows * 2560 * 4
    if kv_status:
        fixed += 2 * (8 + (world * 8 if world > 1 else 0))  # current state and serial-reference twin
    if indexed:
        fixed += ((2 + kept) * (int(t.get("ple_conv_kernel_size", 4)) - 1) * int(t.get("ngram_size", 3))
                  * streams * d * 2)
        fixed += int(mtp) * kept * streams * d * 2
        fixed += prefill_rows * _indexed_prefill_row(t, world, h, hk, hd, nv, dv, width, slots, intermediate)
    count = attention + int(mtp)
    budget = int(t.get("indexer_budget", 2048))
    row, dummies = _kv_pair_bytes(hd, kv_bits, 32, 2, kv_pair)
    def bytes_at(capacity: int) -> int:
        if indexed:
            # Separate K/V arrays in both the main state and the lazy serial-reference twin.
            cache = 2 * count * (capacity * hk * row + dummies)
            raw = capacity * index_dim * 2 if indexer_raw_device_bytes is None else indexer_raw_device_bytes
            cache += 2 * count * (raw + (capacity + ratio - 1) // ratio * index_dim * 2)
            # chunk partials cover the keys a row reads (at most the indexer budget and a block's tail)
            chunks = (min(capacity, budget + ratio - 1) + 511) // 512
            blocks = (capacity + ratio - 1) // ratio
            scratch = (2 if mtp else 1) * (rows * (h * (hd + 2) * chunks + blocks) * 4 + qsa_select_bytes(rows, blocks))
            scratch += PREFILL_ATT_ROWS * (h * (hd + 2) * chunks + blocks) * 4
            scratch += qsa_select_bytes(PREFILL_ATT_ROWS, blocks)
            scratch += (2 + int(mtp)) * (CENTROID_TABLE_BYTES + THRESHOLD_TABLE_BYTES)
        else:
            # Clones share their lineage's arenas. Independent kept prompts retain their own rounded mappings;
            # in-place growth copies nothing. Graph buffers and MTP Cache's ordinary tensors have separate owners.
            cache = (1 if evicts else kept + 1) * arena_kv_bytes(attention, hk, hd, capacity - reserve)
            if mtp:
                cache += arena_kv_bytes(attention, hk, hd, capacity) + (kept + 2) * capacity * hk * hd * 4
                # MTP Cache.view still uses Torch cat: one new K/V-side suffix coexists with its result.
                cache += capacity * hk * hd * 2
            scratch = rows * h * (hd + 2) * ((capacity + 511) // 512) * 4
        return fixed + cache + scratch
    return Geometry(bytes_at, reserve)


def qsa_select_bytes(rows: int, blocks: int) -> int:
    """Flash Next's multi-CTA select scratch of an ``AttnScratch`` of ``rows`` rows and ``blocks`` blocks: four
    256-bin radix histograms a row and 257 placement counts a slice."""

    slices = min(QSA_SELECT_SLICES, 1 << (-(-blocks // QSA_SELECT_TILE) - 1).bit_length())
    return min(rows, QSA_SELECT_ROWS) * (4 * 256 + slices * 257) * 4


def _indexed_prefill_row(t: dict, world: int, h: int, hk: int, hd: int, nv: int, dv: int, width: int, slots: int,
                         moe: int) -> int:
    """Bytes a row of Flash Next's prompt-chunk buffers holds, rounded up by group (``state.Buffers``)."""

    d, streams = int(t["hidden_size"]), int(t.get("hc_count", 1))
    heads, dim = int(t.get("indexer_n_heads", 4)), int(t.get("indexer_head_dim", 128))
    experts, low = int(t.get("num_experts", 1)), int(t.get("hc_lowrank", 320))
    ple = int(t.get("ple_embed_dim") or d)
    return (21 * streams * d + (12 + 12 * world) * d + 4 * ple + 12 * h * hd + 4 * hk * hd + 6 * heads * dim
            + 4 * experts + slots * (2 * moe + 2 * d + 24 + experts // 256) + 2 * width + 3 * nv * dv + 8 * low
            + 12 * streams + 64)


def indexed_prompt_bytes(t: dict, rows: int, world: int = 1, *, expert_tensor_parallel_size=None) -> int:
    """Flash Next prompt activations and workspace for a piece, using the startup geometry's row bound."""

    _, h, hk, hd, _, nv, _, dv, width = _gdn_dims(t, world)
    slots = int(t.get("num_experts_per_tok", 1)) + 1
    moe = routed_expert_width(t, world, expert_tensor_parallel_size)
    return rows * _indexed_prefill_row(t, world, h, hk, hd, nv, dv, width, slots, moe)


def exl3_expert_scratch(rows: int, slots: int, d: int, width: int) -> int:
    """EXL3 expert scratch for ``rows`` x ``slots`` pairs, sized as GLM's ``exl3_mm.Scratch`` oracle (fp16 rotated
    inputs, fp32 split-K sums at 4 splits of the wider side). GLM serves through ``exl3.experts.Scratch``, whose sums
    (the GLM configs' 4 gate/up and 1 down splits), output rows and expert lists this exceeds while the hidden size is
    well above the per-rank expert width, as in GLM's checkpoints."""

    pairs = rows * slots
    return 2 * pairs * d * 2 + pairs * width * 2 + 2 * 4 * pairs * max(width, d) * 4


def mla_geometry(t: dict, world: int, reserve: int, *, minimum_slots: int = 2560,
                 mtp: bool | None = None) -> Geometry:
    """GLM's engine; ``mtp``: whether it holds the MTP head's caches and buffers (None: when the checkpoint has one)."""
    linear, attention = layer_counts(t)
    lin = t.get("linear_attn_config") or {}
    heads = int(t["num_attention_heads"]) // world
    lh = int(lin.get("num_heads", t.get("linear_num_heads", 64))) // world
    ld = int(lin.get("head_dim", t.get("linear_head_dim", 128)))
    conv = int(lin.get("short_conv_kernel_size", t.get("linear_conv_kernel_dim", 4)))
    kd = int(t["qk_nope_head_dim"]) + int(t.get("qk_rope_head_dim", 0))
    vd, index = int(t["v_head_dim"]), int(t.get("index_head_dim", 128))
    mtp = int(t.get("num_nextn_predict_layers", 0)) > 0 if mtp is None else bool(mtp)
    rows, d, streams = 64, int(t["hidden_size"]), int(t.get("hc_mult", 4))
    fixed = linear * (4 * lh * ld * ld * 4 + 3 * (conv - 1) * 3 * lh * ld * 2)
    fixed += linear * rows * (3 * lh * ld + 2 * ld + lh) * 2
    fixed += linear * rows * lh * (12 * ld + 4)
    slots = int(t["num_experts_per_tok"]) + 1
    width = int(t["moe_intermediate_size"]) // world
    extent = d * streams + int(t["vocab_size"]) // world + slots * (d + width) + heads * (2 * kd + vd)
    extent += int(t.get("q_lora_rank", d)) * 2 + int(t.get("kv_lora_rank", d)) * 2
    extent += int(t.get("intermediate_size", width)) * 3 // world + int(t.get("index_n_heads", 32)) * index
    fixed += (2 if mtp else 1) * (16 * rows * extent * 4 + 8 * rows * 16384 * 4)
    # prompt-chunk buffers: at most 5 row extents a row without the head
    fixed += PREFILL_ROWS * 5 * (extent - int(t["vocab_size"]) // world)
    if (t.get("_quantization") or {}).get("quant_method") == "exl3":
        # EXL3 experts' scratch (decode windows, the MTP head's, a prompt chunk) and the prompt's BF16 split-K partials
        fixed += (2 if mtp else 1) * exl3_expert_scratch(rows, slots, d, width)
        fixed += exl3_expert_scratch(PREFILL_ROWS, slots, d, width) + 8 * PREFILL_ROWS * 16384 * 4
    count = attention + int(mtp)
    lw = int(t.get("kv_lora_rank", 512))
    def bytes_at(capacity: int) -> int:
        # latent cache; a prompt chunk's partials (MLA_PROMPT_ATT_ROWS rows at a time) and absorbed rows (MTP's too)
        cache = count * capacity * lw * 2
        dense = min(capacity, minimum_slots) + PREFILL_ROWS
        scratch = mla_chunk_scratch(t, world, capacity)
        scratch += (((dense + 511) // 512) * min(PREFILL_ROWS, MLA_PROMPT_ATT_ROWS) * heads * (lw + 2) * 4
                    + 4 * PREFILL_ROWS * heads * lw)
        cache += count * (2 * capacity + capacity // 4 + 2) * index * 2
        return fixed + cache + scratch
    return Geometry(bytes_at, reserve, minimum_slots)


def mla_chunk_scratch(t: dict, world: int, capacity: int) -> int:
    """A prompt chunk's transient bytes: token selection (fp32 pool scores, chosen pools, token lists), then sparse attention's partials."""

    heads, topk = int(t["num_attention_heads"]) // world, int(t.get("index_topk", 2048))
    # the fp32 pool scores of at most MLA_SELECT_ROWS rows at once, the chosen pools and token lists of the chunk's
    select = min(PREFILL_ROWS, MLA_SELECT_ROWS) * 4 * ((capacity + 3) // 4) + PREFILL_ROWS * 16 * (topk + 3)
    return select + ((topk + 515) // 512) * PREFILL_ROWS * heads * (int(t.get("kv_lora_rank", 512)) + 2) * 4


def draft_ring_rows(window: int, block: int, tile: int = 64) -> int:
    """Rows of GLM's DFlash2 context ring: window + block + a tile in whole tiles (a kept state's window fits too)."""

    return -(-(window + block + tile - 1) // tile) * tile


def draft_geometry(t: dict, world: int, reserve: int, *, bounded: bool = False, streams: int = 1,
                   kept: int = 0) -> Geometry:
    layers = int(t["num_hidden_layers"])
    heads = int(t["num_key_value_heads"]) // world
    hd = int(t["head_dim"])
    block = int((t.get("dflash_config") or {}).get("block_size", 16))
    window = int(t.get("sliding_window", 0))
    hidden = int(t["hidden_size"])
    fixed = 16 * max(64, streams * block) * (hidden + int(t["intermediate_size"])) * 4
    copies = 2 * streams + kept      # a stream's context and the one its taps replace it with; each kept prompt end
    def bytes_at(capacity: int) -> int:
        slots = min(capacity, window) if bounded and window > 0 else capacity
        return fixed + copies * 2 * layers * heads * hd * (slots + block) * 2
    return Geometry(bytes_at, reserve)


def dflash2_geometry(t: dict, world: int, reserve: int, *, ring: bool) -> Geometry:
    """GLM's DFlash2 drafter on each rank: one context (a ring, or capacity + block rows) and a block pass."""

    layers = int(t["num_hidden_layers"])
    heads = int(t["num_key_value_heads"]) // world
    hd = int(t["head_dim"])
    block = int((t.get("dflash_config") or {}).get("block_size", 16))
    window = int(t.get("sliding_window", 0))
    fixed = 16 * max(64, block) * (int(t["hidden_size"]) + int(t["intermediate_size"])) * 4
    rows = draft_ring_rows(window - 1, block) if ring and window > 0 else 0

    def bytes_at(capacity: int) -> int:
        slots = capacity + block if not rows else min(rows, capacity + block)
        return fixed + 2 * layers * heads * hd * slots * 2
    return Geometry(bytes_at, reserve)


def dflash2_weights(draft_dir, world: int) -> Weights:
    """GLM's DFlash2 drafter as held on each rank (4-bit copies, bf16 norms, fp32 codebooks), and its staging."""

    h = headers(draft_dir)
    shape = {name: [int(x) for x in info["shape"]] for name, info in h.items()}

    def q4(n: int, k: int) -> int:
        return -(-n // 128) * 128 * k * 9 // 16

    mats = [tuple(shape["fc.weight"])]
    quantized = {"fc.weight"}
    for i in sorted({int(m.group(1)) for m in map(re.compile(r"layers\.(\d+)\.").match, shape) if m}):
        p = f"layers.{i}."
        q, k, v = (shape[p + f"self_attn.{x}_proj.weight"] for x in "qkv")
        o, gate, up, down = (shape[p + x] for x in ("self_attn.o_proj.weight", "mlp.gate_proj.weight",
                                                      "mlp.up_proj.weight", "mlp.down_proj.weight"))
        d = q[1]
        mats += [((q[0] + k[0] + v[0]) // world, d), ((k[0] + v[0]) // world, d), (o[0], o[1] // world),
                 ((gate[0] + up[0]) // world, d), (down[0], down[1] // world)]
        quantized |= {p + x for x in ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                                      "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
                                      "mlp.down_proj.weight")}
        for conv in ("attention_conv", "mlp_conv"):
            name = p + conv + ".kernel_projection.weight"
            mats.append(tuple(shape[name]))
            quantized.add(name)
    resident = sum(q4(n, k) for n, k in mats)
    for name, dims in shape.items():
        if name not in quantized:
            resident += math.prod(dims) * (4 if name.endswith("_codebook") else 2)
    staging = max(4 * n * k + 24 * min(n, 8192) * k for n, k in mats)
    return Weights(resident, staging, 0)


def local_kv_heads(t: dict, world: int) -> int:
    """GGUF GQA may replicate KV heads when tensor ranks outnumber them."""
    heads = int(t["num_key_value_heads"])
    if t.get("_replicate_kv_heads") and world > heads:
        if heads <= 0 or world % heads:
            raise ValueError("tensor ranks must form complete replicated KV-head groups")
        return 1
    return heads // world


def _gdn_dims(t: dict, world: int) -> tuple:
    d, heads = int(t["hidden_size"]), int(t["num_attention_heads"])
    nk, nv = int(t["linear_num_key_heads"]) // world, int(t["linear_num_value_heads"]) // world
    dk, dv = int(t["linear_key_head_dim"]), int(t["linear_value_head_dim"])
    return (d, heads // world, local_kv_heads(t, world), int(t.get("head_dim") or d // heads),
            nk, nv, dk, dv, 2 * nk * dk + 2 * nv * dv + 2 * nv)


def stream_geometry(t: dict, world: int, streams: int, keep: int, *, first: int | None = None) -> Geometry:
    """The 27B's concurrent decoder: live streams, ``keep`` kept prompt ends, windows; ``first``: growth on one GPU."""

    linear, attention = layer_counts(t)
    d, h, hk, hd, nk, nv, dk, dv, width = _gdn_dims(t, world)
    rows = 16 * streams
    state = linear * (nv * dk * dv * 4 + (int(t["linear_conv_kernel_dim"]) - 1) * (2 * nk * dk + nv * dv) * 2)
    # a commit writes a stream's new states before its old ones go; a cached end is added before the oldest leaves
    fixed = (2 * streams + keep + 2) * state + linear * rows * (width * 2 + nk * dk * 4 + nv * dv * 4 + nv * 8)
    slots = int(t.get("num_experts_per_tok", 1)) + 1
    intermediate = int(t.get("moe_intermediate_size", t.get("intermediate_size", d))) // world
    extent = d + int(t["vocab_size"]) // world + slots * (intermediate + d) + width + h * hd
    fixed += 16 * max(128, rows) * extent * 4 + 32 * rows * 2560 * 4
    def bytes_at(capacity: int) -> int:
        kv = attention * capacity * hk * hd * 2 * 2
        caches = (streams + keep + 1) * kv if first is None else \
            kv + (streams + keep) * attention * min(first, capacity) * hk * hd * 2 * 2
        scratch = rows * h * (hd + 2) * ((capacity + 511) // 512) * 4
        # each arena's mapped tail (no growth copy); no rows map nothing
        granules = (streams + keep + 1) * 2 * attention * ARENA_GRANULE if capacity > 0 else 0
        return fixed + caches + granules + scratch
    return Geometry(bytes_at, 1)


def indexed_stream_geometry(t: dict, streams: int, each: int, keep: int, *, mtp: bool, kv_bits: int = 16,
                            first: int = 256, prefill_rows: int = PREFILL_ROWS, kv_status: bool = False,
                            kv_pair: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None,
                            world: int = 1, points: int = 1, graph_bytes: int = 0,
                            full_windows: int | None = None, workspace_bytes: int = 0,
                            indexer_raw_device_bytes: int | None = None,
                            execution_rows: int | None = None, history_placement=None, rank: int = 0,
                            device_metadata_only: bool = False, expert_tensor_parallel_size=None, gdn_pointer_fields: int = 2,
                            short_slots: int | None = None) -> Geometry:
    """Flash Next's concurrent decoder per rank, including each rank's windows and retained snapshots (``keep``, and
    the ``points`` each stream's prompt piece copies out before they are kept), its rounds' static tables and the
    budget of its captured rounds (``graph_bytes``: ``multi_graph_request() or 0``, 0 without graphs).
    A bounded raw-history owner persists through KV resize; its exact per-layer
    device bytes replace full raw rows and do not join the copy overlap."""

    if full_windows is not None and (type(full_windows) is not int or full_windows < 1):
        raise ValueError("full KV windows must be a positive integer")
    if type(workspace_bytes) is not int or workspace_bytes < 0:
        raise ValueError("full-window workspace must be nonnegative integer bytes")
    if indexer_raw_device_bytes is not None and (
            type(indexer_raw_device_bytes) is not int or indexer_raw_device_bytes < 0):
        raise ValueError("bounded raw indexer device bytes must be nonnegative integer bytes")
    if execution_rows is not None and (type(execution_rows) is not int or execution_rows < each):
        raise ValueError("execution row envelope must fit one complete verification window")
    if history_placement is not None and (indexer_raw_device_bytes is not None or world != history_placement.world):
        raise ValueError("unique history geometry requires the matching GPU-history rank inventory")
    windows = 1 if full_windows is None else min(streams, full_windows)
    # Mixed resident windows: slots past the full ones own a materialized
    # shorter window of ``short_slots`` cache rows (never grown or resized).
    if short_slots is not None and (type(short_slots) is not int or short_slots < 1 or full_windows is None
                                    or windows >= streams or history_placement is None):
        raise ValueError("short resident windows require unique GPU histories and fewer full windows than slots")
    linear, attention = layer_counts(t)
    d, h, hk, hd, nk, nv, dk, dv, width = _gdn_dims(t, world)
    hc = int(t.get("hc_count", 1))
    index_dim, ratio = int(t.get("indexer_head_dim", 128)), int(t.get("indexer_compress_ratio", 4))
    budget, rows = int(t.get("indexer_budget", 2048)), streams * each if execution_rows is None else execution_rows
    rec = linear * nv * dk * dv * 4
    conv = linear * (int(t["linear_conv_kernel_dim"]) - 1) * (2 * nk * dk + nv * dv) * 2
    tail = (int(t.get("ple_conv_kernel_size", 4)) - 1) * int(t.get("ngram_size", 3)) * hc * d * 2
    state_bytes = streams * (2 * rec + conv + tail + linear * each * (nk * dk * 4 + nv * dv * 4 + nv * 8))
    if history_placement is not None:
        from providerone.cuda.sm70.paged_attention import generation_bytes

        state_bytes += generation_bytes(streams)  # one slot-generation word per full-window State
    recovery_bytes = (keep + streams * points) * (rec + conv + tail + int(mtp) * hc * d * 2)
    fixed = state_bytes + recovery_bytes  # retained plus a pass's points
    slots = int(t.get("num_experts_per_tok", 1)) + 1
    moe = routed_expert_width(t, world, expert_tensor_parallel_size)
    extent = d * hc + int(t["vocab_size"]) // world + slots * (moe + d) + width + h * hd
    fixed += (1 + mtp) * (linear * rows * width * 2 + 32 * max(rows, 4) * 2560 * 4) + 16 * max(64, rows) * extent * 4
    fixed += prefill_rows * _indexed_prefill_row(t, world, h, hk, hd, nv, dv, width, slots, moe)
    if kv_status:
        # Each State owns two local words and, with TP, an independent peer
        # packet. The cohort's send/receive/host arrays are charged separately.
        fixed += 8 * streams * (1 + (world if world > 1 else 0))
    static_bytes = (multi_static_domains(t, streams, each, mtp, gdn_pointer_fields=gdn_pointer_fields)[0] if device_metadata_only else
                    multi_static_bytes(t, streams, each, mtp, gdn_pointer_fields=gdn_pointer_fields))
    fixed += static_bytes + graph_bytes     # slot metadata still covers every resident slot
    count = attention + int(mtp)
    if history_placement is not None:
        from providerone.families.qwen4_exp.cuda.history_placement import compact_stage_bytes as stage_bytes

        fixed += stage_bytes(rows, count, mtp=False) + stage_bytes(prefill_rows, count, mtp=bool(mtp))
        if mtp:
            fixed += stage_bytes(rows, count, mtp=True, mtp_only=True)
        extra_snapshots = (keep + streams * points) * ((count + world - 1) // world) * 4 * (index_dim * 2 + 3 * 8)
        recovery_bytes += extra_snapshots
        fixed += extra_snapshots
    row, dummies = _kv_pair_bytes(hd, kv_bits, 32, 2, kv_pair)
    def caches(rows: int) -> int:
        raw = rows * index_dim * 2 if indexer_raw_device_bytes is None else indexer_raw_device_bytes
        return count * (rows * hk * row + dummies + raw + (rows + ratio - 1) // ratio * index_dim * 2)

    def breakdown_at(capacity: int) -> dict[str, int]:
        blocks = (capacity + ratio - 1) // ratio
        other = min(first, capacity) if short_slots is None else min(short_slots, capacity)
        if history_placement is None:
            cache = windows * caches(capacity) + (streams - windows) * caches(other)
        else:
            cache = sum(history_placement.rank_bytes(slot, capacity if slot < windows else other,
                        rank, row, dummies, index_dim=index_dim, ratio=ratio, include_mtp=mtp, proposal_rows=each)
                        for slot in range(streams))
        replacement = 0
        if full_windows is not None:
            # Resizes replace one target attention layer at a time. All full
            # slot windows coexist with the replacement and serving workspace.
            # Unique full-window arenas never resize; restore and page moves
            # reuse that storage under independently charged bounded staging.
            replacement = (caches(capacity) // count if count else 0) if history_placement is None else 0
            if count and indexer_raw_device_bytes is not None:
                # The bounded owner keeps its ring/staging through a KV resize;
                # only the main KV and pooled history acquire replacements.
                replacement -= indexer_raw_device_bytes
        chunks = (min(capacity, budget + ratio - 1) + 511) // 512
        legacy_partials = h * (hd + 2) * chunks if history_placement is None else 0
        scratch = ((1 + mtp) * rows + PREFILL_ATT_ROWS) * (legacy_partials + blocks + budget + ratio) * 4
        if history_placement is None:
            scratch += (1 + mtp) * qsa_select_bytes(rows, blocks) + qsa_select_bytes(PREFILL_ATT_ROWS, blocks)
            scratch += (2 + mtp) * (CENTROID_TABLE_BYTES + THRESHOLD_TABLE_BYTES)
        return {"session_state": state_bytes, "retained_recovery": recovery_bytes,
                "execution_arenas": fixed - state_bytes - recovery_bytes - static_bytes - graph_bytes,
                "slot_metadata": static_bytes, "history": cache, "replacement_overlap": replacement,
                "serving_workspace": workspace_bytes if full_windows is not None else 0,
                "graphs": graph_bytes, "attention_scratch": scratch}

    return Geometry(lambda capacity: sum(breakdown_at(capacity).values()), each, breakdown_at=breakdown_at)


def _pattern(t: dict) -> str:
    if t.get("hybrid_override_pattern"):
        return "".join(t["hybrid_override_pattern"])
    return "".join({"mamba": "M", "attention": "*", "moe": "E", "mlp": "-"}[k] for k in t["layers_block_type"])


def hybrid_geometry(t: dict, world: int, reserve: int, *, rows: int, chunk: int, drafts: bool,
                    draft: int) -> Geometry:
    """Nemotron-H: the engine and its serial twin, the MTP head, three prompt-end snapshots and the row buffers."""

    pattern = _pattern(t)
    nm, na = pattern.count("M"), pattern.count("*")
    d, vocab, hd = int(t["hidden_size"]), int(t["vocab_size"]), int(t.get("head_dim") or 128)
    heads, kv = int(t["num_attention_heads"]) // world, int(t["num_key_value_heads"]) // world
    mh, mhd, ms = int(t["mamba_num_heads"]) // world, int(t["mamba_head_dim"]), int(t["ssm_state_size"])
    cd = mh * mhd + 2 * (int(t["n_groups"]) // world) * ms
    proj, qkv, experts = mh * mhd + cd + mh, (heads + 2 * kv) * hd, int(t["n_routed_experts"]) + 2
    slots, width = int(t["num_experts_per_tok"]) + 2, int(t["moe_intermediate_size"])
    extent = d + proj + qkv + slots * (width + d) + experts
    state = nm * (mh * mhd * ms * 4 + (int(t["conv_kernel"]) - 1) * cd * 2 + 2 * rows * (2 * cd * 2 + mh * 4))
    buffers = rows * (vocab * 2 + 4 * extent * 4) + PREFILL_ROWS * (2 * d + cd + slots * (width + d) + 8 * slots) * 2
    fixed = 2 * buffers + 5 * state                  # the engine and its twin; three snapshots clone the state
    fixed += 8 * max(rows, 64) * extent * 4 + PREFILL_ROWS * (d + proj + qkv + experts) * 4 * 4
    row = d // 2 + d // 64 * 4                       # a 4-bit head row with its scales and biases
    if world > 1:                                    # the rank's vocabulary scales and biases, and the partials
        fixed += vocab // world * (d // 64) * 4 + 4 * PREFILL_ROWS * d * 4
    if drafts:                                       # a draft list's rows, cut from the untiled head (24 B a weight)
        fixed += rows * d * 2 + ((draft // world) * row + 24 * vocab * d if draft else 0)
    def bytes_at(capacity: int) -> int:
        length = -(-capacity // chunk) * chunk
        cache = (2 + 3) * 2 * na * length * kv * hd * 2
        cache += (1 + 3) * 2 * length * kv * hd * 2 if drafts else 0
        scratch = (2 + int(drafts)) * rows * (length // chunk) * heads * (hd + 2) * 4
        return fixed + cache + scratch
    return Geometry(bytes_at, reserve)


def hybrid_weights(world: int):
    def transform(name: str, info: dict) -> tuple[int, int]:
        shape = list(info["shape"])
        if world > 1 and not info.get("split"):
            tiles = ".switch_mlp." in name or ".shared_experts." in name
            if tiles and (".fc1." in name or ".up_proj." in name):
                halves = 1 if ".switch_mlp." in name else 2      # the shared expert folds in as two experts
                shape[-2] = (shape[-2] // (64 * halves) + 1) // 2 * 64 * halves   # rank 0's larger tile share
            elif tiles:                                   # the down projection's input columns, by the same tiles
                unit, halves = (8 if info["dtype"] in ("U32", "I32") else 1), 1 if ".switch_mlp." in name else 2
                shape[-1] = (shape[-1] // (unit * halves) + 1) // 2 * unit * halves
            elif any(f".{p}." in name for p in ("q_proj", "k_proj", "v_proj", "in_proj", "conv1d")):
                shape[0] //= world
            elif any(f".{p}." in name for p in ("o_proj", "out_proj")):
                shape[-1] //= world
            elif name.endswith((".A_log", ".D", ".dt_bias", ".mixer.norm.weight")):
                shape[0] //= world
        cast = name.endswith((".A_log", ".D", ".dt_bias", ".e_score_correction_bias")) or ".conv1d." in name
        amount = padded(info, shape, float32=cast, name=name)
        if world > 1 and name.startswith("layers.") and shape != list(info["shape"]):
            amount += padded(info, list(info["shape"]), float32=cast, name=name)   # the MTP head is kept whole beside its split
        return amount, 0
    return transform
