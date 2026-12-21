"""DeepSeek-V4.1-Flash GGUF weights for one rank of the eight-GPU SM70 engine.

TP8 attention/dense (the Flash Next / Gemma 4 lane layout): rank r owns slice r of every sharded projection (8
query heads, one output group, 4 indexer heads, 288 shared-expert rows, 1/8 of the Engram value projection and
the vocabulary). Routed experts use one, two or four tensor-parallel lanes per group. Expert group g = r // ETP owns
an equal, contiguous range of expert IDs, and lane r % ETP owns its contiguous intermediate slice.
Routed and shared partials meet in one eight-rank sum.

Names follow the ISTA-branch GGUF layout the 1Cat adapter (gguf_adapters/deepseek_v41.py at 1Cat-vLLM 4d57473d)
was qualified on; the uncensored AtomicChat backbone uses it unchanged. The Engram table is the llama.cpp file
(one ``per_layer_token_embd.weight``), split by the backbone's per-layer bucket sums (the friend's patch 221).

The upstream llama.cpp ``deepseek41`` layout (ggml-org/llama.cpp#31086, merged as 74bca395) is read too, as the
AtomicChat Flash 1214 GSQ-RCO builds ship it: the Engram table is a tensor of the backbone, the hash constants are
metadata (``deepseek41.ple.*``, ``deepseek41.engram.token_map``), ``engram_wkv`` is ``engram_kv``,
``engram_q``/``engram_k`` are folded into the F32 ``engram_gate`` = q * k (exact), and ``attn_output_a`` is 2-D (the
same row bytes: rows are the product of the leading dimensions). ``Shards.upstream`` tells them apart; the ISTA path
is unchanged. Only one consistent shard set is read (``GGUFCheckpoint`` refuses shards that repeat a non-split
metadata key with another value, such as a separately converted Engram shard's ``general.name``), and only an IQ4_NL
table (the 1214 ``Engram-Q2_K``/``Engram-Q3_K`` builds are refused).

Projections are decoded once to FP16 on the GPU (the upstream "original dense storage" restore that its prefill
GEMMs use). Routed experts keep their original IQ1_M/IQ2_XXS/IQ2_XS bytes.
Each down row retains the complete 256-column blocks covering its assigned slice and its in-block offset.
"""

from __future__ import annotations

import math
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from functools import partial

import numpy as np

from tensorfold.cleanup import finish, raise_failures
from tensorfold.gguf_file import FORMATS, GGUFCheckpoint, PackedTensor, _shard

TP = 8                                   # attention/dense ranks
ETP = 4                                  # default expert tensor-parallel ranks per expert group
EXPERT_TP_SIZES = (1, 2, ETP)
WORLD = TP
EXPERT_TYPES = (16, 17, 29)              # IQ2_XXS, IQ2_XS, IQ1_M
IQ4_NL = 20
ENGRAM_TABLE = "per_layer_token_embd.weight"
ENGRAM_CONSTANTS = ("engram_token_map.weight", "engram_primes.weight", "engram_offsets.weight",
                    "engram_multipliers.weight")


def upstream_engram_constants(metadata) -> dict:
    """The ISTA layout's four Engram constant tensors (NumPy, torch-order shapes) from upstream llama.cpp metadata:
    ``ple.head_vocab_sizes`` are the per-head bucket counts (engram_primes, layer-major), ``ple.head_offsets`` their
    absolute row offsets into the one table (engram_offsets holds the per-layer local ones), ``ple.layer_multipliers``
    the hash multipliers and ``engram.token_map`` the compressed-vocabulary map (the inverse of ISTA's
    convert_ds41_upstream.py convert_metadata)."""
    A = "deepseek41."
    get = lambda k: metadata.get(A + k)
    layers, ngram, heads = get("ple.layers"), get("ple.ngram_size"), get("ple.heads_per_ngram")
    sizes, offsets = get("ple.head_vocab_sizes"), get("ple.head_offsets")
    multipliers, token_map = get("ple.layer_multipliers"), get("engram.token_map")
    if any(v is None for v in (layers, ngram, heads, sizes, offsets, multipliers, token_map)):
        raise ValueError("upstream DeepSeek-V4.1 GGUF lacks the deepseek41.ple.* / engram.token_map Engram metadata")
    n, cols = len(layers), (int(ngram) - 1) * int(heads)
    primes = np.asarray(sizes, dtype=np.int64)
    absolute = np.asarray(offsets, dtype=np.int64)
    mult = np.asarray(multipliers, dtype=np.int64)
    if primes.size != n * cols or absolute.size != n * cols or mult.size != n * int(ngram):
        raise ValueError(f"Engram metadata does not match {n} layers x {cols} heads")
    if (absolute != np.concatenate(([0], np.cumsum(primes)[:-1]))).any():
        raise ValueError("Engram head offsets are not the running sums of the head vocabulary sizes")
    if (mult <= 0).any() or not (mult % 2).all():
        raise ValueError("Engram multipliers must be odd and positive")
    primes, absolute = primes.reshape(n, cols), absolute.reshape(n, cols)
    return {"engram_token_map.weight": np.asarray(token_map, dtype=np.int32),
            "engram_primes.weight": primes,
            "engram_offsets.weight": absolute - absolute[:, :1],
            "engram_multipliers.weight": mult.reshape(n, int(ngram))}


def checked_etp(degree: int | None) -> int:
    if degree is None:
        return ETP
    if type(degree) is not int or degree not in EXPERT_TP_SIZES:
        raise ValueError("DeepSeek-V4.1 CUDA expert tensor parallelism requires degree 1, 2 or 4")
    return degree


@dataclass(frozen=True)
class RopeParameters:
    factor: float
    context_limit: int
    original_context: int
    beta_fast: float
    beta_slow: float
    window_theta: float
    compressed_theta: float
    rope_type = "yarn"


@dataclass(frozen=True)
class Geometry:
    """The checkpoint geometry the ported kernels admit (upstream contract.py and the adapter's checks)."""

    hidden: int = 5120
    layers: int = 40
    vocab: int = 129280
    heads: int = 64
    head_dim: int = 512
    rope_dim: int = 64
    q_lora: int = 1280
    o_groups: int = 8
    o_lora: int = 1024
    experts: int = 384
    top_k: int = 6
    moe_inter: int = 2304
    index_heads: int = 32
    index_dim: int = 128
    index_topk: int = 512
    window: int = 128
    hc: int = 4
    routed_scale: float = 1.5
    swiglu_limit: float = 10.0
    eps: float = 1e-20
    hc_eps: float = 1e-6
    hc_iters: int = 20
    compress_ratios: tuple = ()
    kv_sources: tuple = (2, 8, 14, 20)
    index_sources: tuple = (2, 8, 14, 20, 24, 28, 32, 36)
    engram_layers: tuple = (1, 14)
    engram_rows: tuple = ()
    engram_pad: int = 2
    candidate_source: int = 20
    candidate_blocks: int = 2048
    candidate_block: int = 8
    max_positions: int = 1048576
    rope_theta: float = 10000.0
    compress_rope_theta: float = 160000.0
    rope_scaling: dict = field(default_factory=dict)
    bos: int = 0
    eos: int = 1
    dspark_layers: tuple = (37, 38, 39)

    @classmethod
    def from_config(cls, raw: dict) -> "Geometry":
        c = raw.get("text_config") or raw
        if c.get("model_type") not in ("deepseek_v41_text", "deepseek_v41"):
            raise ValueError(f"DeepSeek-V4.1 CUDA lane reads model_type deepseek_v41, not {c.get('model_type')!r}")
        g = cls(hidden=c["hidden_size"], layers=c["num_hidden_layers"], vocab=c["vocab_size"],
                heads=c["num_attention_heads"], head_dim=c["head_dim"], rope_dim=c["qk_rope_head_dim"],
                q_lora=c["q_lora_rank"], o_groups=c["o_groups"], o_lora=c["o_lora_rank"],
                experts=c["n_routed_experts"], top_k=c["num_experts_per_tok"], moe_inter=c["moe_intermediate_size"],
                index_heads=c["index_n_heads"], index_dim=c["index_head_dim"], index_topk=c["index_topk"],
                window=c["sliding_window"], hc=c["hc_mult"], routed_scale=float(c["routed_scaling_factor"]),
                swiglu_limit=float(c["swiglu_limit"]), eps=float(c["rms_norm_eps"]), hc_eps=float(c["hc_eps"]),
                hc_iters=int(c["hc_sinkhorn_iters"]),
                compress_ratios=tuple(int(r) for r in c["compress_ratios"][:c["num_hidden_layers"]]),
                kv_sources=tuple(c["kv_source_layer_ids"]), index_sources=tuple(c["index_source_layer_ids"]),
                engram_layers=tuple(c["engram_layer_ids"]), engram_rows=tuple(c["engram_num_embeddings"]),
                engram_pad=int(c["engram_pad_token_id"]),
                candidate_source=int(c.get("candidate_source_layer_id", -1)),
                candidate_blocks=int(c.get("candidate_topk_blocks", 0)),
                candidate_block=int(c.get("candidate_block_size", 0)),
                max_positions=int(c["max_position_embeddings"]), rope_theta=float(c["rope_theta"]),
                compress_rope_theta=float(c["compress_rope_theta"]), rope_scaling=dict(c.get("rope_scaling") or {}),
                bos=int(raw.get("bos_token_id", c.get("bos_token_id", 0))),
                eos=int(raw.get("eos_token_id", c.get("eos_token_id", 1))),
                dspark_layers=tuple(c.get("dspark_target_layer_ids", ())))
        expected = (5120, 40, 384, 2304, 6, 4, 64, 512, 1280, 8, 1024, 32, 128, 512, 128)
        actual = (g.hidden, g.layers, g.experts, g.moe_inter, g.top_k, g.hc, g.heads, g.head_dim, g.q_lora,
                  g.o_groups, g.o_lora, g.index_heads, g.index_dim, g.index_topk, g.window)
        if (actual != expected or g.kv_sources != (2, 8, 14, 20) or g.index_sources != (2, 8, 14, 20, 24, 28, 32, 36)
                or g.engram_layers != (1, 14) or g.swiglu_limit != 10.0 or len(g.compress_ratios) != 40):
            raise ValueError("DeepSeek-V4.1 CUDA lane admits the V4.1 Flash geometry only (the ported 1Cat kernels' "
                             f"contract); this checkpoint has {actual}")
        # the kernels fix the 64-dim RoPE tail (quant_rope, the KV row layout) and the hyper-connection Sinkhorn
        # (kernels.mhc/mhc_fused, DSpark: eps 1e-6, 20 iterations); another checkpoint value would be ignored
        if (g.rope_dim, g.hc_eps, g.hc_iters) != (64, 1e-6, 20):
            raise ValueError("DeepSeek-V4.1 CUDA requires a 64-dim RoPE tail and hyper-connection Sinkhorn eps 1e-6 "
                             f"over 20 iterations; this checkpoint has {(g.rope_dim, g.hc_eps, g.hc_iters)}")
        if (g.candidate_source, g.candidate_blocks, g.candidate_block) not in ((-1, 0, 0), (20, 2048, 8)):
            raise ValueError("DeepSeek-V4.1 CUDA requires the released hierarchical index geometry")
        if g.candidate_source == 20 and any(g.compress_ratios[i] != 1 for i in g.index_sources if i >= 20):
            raise ValueError("DeepSeek-V4.1 decoder candidate blocks require ratio-one index sources")
        return g

    def rope_parameters(self, yarn_factor: float | None = None) -> RopeParameters:
        """YaRN scales the compressed layers. The window-only layers keep plain RoPE."""
        scaling = self.rope_scaling
        kind = scaling.get("rope_type", scaling.get("type", "yarn"))
        if kind != "yarn" or scaling.get("type", kind) != kind:
            raise ValueError("DeepSeek-V4.1 compressed layers require static YaRN")
        original = scaling.get("original_max_position_embeddings", 65_536)
        if type(original) is not int or not 0 < original <= self.max_positions:
            raise ValueError("DeepSeek-V4.1 YaRN original context must be within the checkpoint's context")
        native = scaling.get("factor", 16.0)
        factor = native if yarn_factor is None else yarn_factor
        fast, slow = scaling.get("beta_fast", 32), scaling.get("beta_slow", 1)
        floats = np.finfo(np.float32)
        least, most = float(floats.smallest_subnormal), float(floats.max)
        for value, name in ((factor, "YaRN factor"), (fast, "beta_fast"), (slow, "beta_slow"),
                            (self.rope_theta, "rope_theta"), (self.compress_rope_theta, "compress_rope_theta")):
            if type(value) not in (int, float) or not least <= value <= most:
                raise ValueError(f"DeepSeek-V4.1 {name} must be positive in the finite FP32 range")
        if factor < 1:
            raise ValueError("DeepSeek-V4.1 requires YaRN factor >= 1")
        if np.float32(min(self.rope_theta, self.compress_rope_theta)) <= 1:
            raise ValueError("DeepSeek-V4.1 RoPE bases must exceed 1 in FP32")
        if slow > fast:
            raise ValueError("DeepSeek-V4.1 YaRN beta_slow cannot exceed beta_fast")
        context = self.max_positions if factor >= self.max_positions / original else math.floor(original * factor)
        return RopeParameters(float(factor), context, original, float(fast), float(slow), self.rope_theta,
                              self.compress_rope_theta)

    def source_of(self, layer: int) -> int:
        """The KV source layer a compressed layer reads (the last source at or below it)."""
        return max((i for i in self.kv_sources if i <= layer), default=-1)


# --------------------------------------------------------------------------------------------- GGUF reading
class Shards:
    """Read-only maps of the checkpoint files; slices are copied out (never retained views of the map)."""

    def __init__(self, entry: Path, engram: Path, *, bind_files=False):
        self._files = {} if bind_files else None
        self._maps: dict[Path, np.memmap] = {}
        try:
            self._inventory(entry, engram)
        except BaseException as primary:
            try:
                self.close()
            except BaseException as cleanup:
                raise_failures(primary, [cleanup])
            raise

    def _inventory(self, entry: Path, engram: Path):
        opener = self._open_inventory if self._files is not None else None
        self.ck = GGUFCheckpoint.open(entry, opener=opener)
        self.tensors = dict(self.ck.tensors)
        self.constants = {}
        self.upstream = ENGRAM_TABLE in self.tensors and "deepseek41.ple.layers" in self.ck.metadata
        if self.upstream:
            # upstream llama.cpp layout: the table is the backbone's own tensor; ``engram`` (config engram_file) must
            # then name a shard of this backbone
            if Path(engram).resolve(strict=True) not in {Path(q).resolve(strict=True) for q in self.ck.paths}:
                raise ValueError("this backbone carries the Engram table; config engram_file must name one of its "
                                 "own shards")
            if any(name in self.tensors for name in ENGRAM_CONSTANTS):
                raise ValueError("upstream DeepSeek-V4.1 GGUF with ISTA Engram constant tensors")
            self.engram = self.tensors.pop(ENGRAM_TABLE)
            self.constants = upstream_engram_constants(self.ck.metadata)
            if self.engram.ggml_type != IQ4_NL or self.engram.shape[-1] != 256:
                raise ValueError("the Engram table must be IQ4_NL rows of 256 values")
            return
        if ENGRAM_TABLE in self.tensors:
            raise ValueError("this backbone carries the Engram table as a shard; pass the backbone only")
        # the llama.cpp file is shard 6 of ISTA's 6-shard set (its split metadata counts that set's tensors), read
        # here as one standalone shard
        path = Path(engram).resolve(strict=True)
        _, entries = _shard(path, opener=opener)
        if [t.name for t in entries] != [ENGRAM_TABLE]:
            raise ValueError(f"{engram}: the llama.cpp Engram file holds exactly {ENGRAM_TABLE}")
        self.engram = entries[0]
        if self.engram.ggml_type != IQ4_NL or self.engram.shape[-1] != 256:
            raise ValueError("the Engram table must be IQ4_NL rows of 256 values")

    @staticmethod
    def _file_stamp(fd):
        return Shards._stamp(os.fstat(fd))

    @staticmethod
    def _stamp(info):
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("DeepSeek checkpoint data must be a regular file")
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def _open_inventory(self, path):
        if path in self._files:
            raise ValueError(f"{path}: duplicate DeepSeek checkpoint file")
        resolved = path.resolve(strict=True)
        fd = os.open(resolved, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK)
        try:
            self._files[path] = fd, str(resolved), self._file_stamp(fd)
        except BaseException as primary:
            try:
                os.close(fd)
            except BaseException as cleanup:
                raise_failures(primary, [cleanup])
            raise
        return self._file_stream(path)

    def _file_stream(self, path):
        fd = self.duplicate_file(path)
        try:
            return os.fdopen(fd, "rb")
        except BaseException as primary:
            try:
                os.close(fd)
            except BaseException as cleanup:
                raise_failures(primary, [cleanup])
            raise

    @property
    def bound_files(self) -> bool:
        return self._files is not None

    def duplicate_file(self, path):
        """Give a consumer its own descriptor for the already parsed inode."""
        fd, _, stamp = self._files[path]
        if self._file_stamp(fd) != stamp:
            raise ValueError(f"{path}: the bound DeepSeek checkpoint changed during startup")
        return os.dup(fd)

    def verify_placement_files(self):
        for path, (fd, _, stamp) in self._files.items():
            if self._file_stamp(fd) != stamp:
                raise ValueError(f"{path}: the bound DeepSeek checkpoint changed during startup")

    def placement_files(self):
        """(resolved path, dev, inode, size, mtime_ns, ctime_ns) of every backbone shard and the Engram file, in
        inventory order: the checkpoint's file identity (expert placement/balance state and the persisted KV image's
        ``checkpoint``). Bound files are stamped through their parsed descriptors; unbound ones by path."""
        if self._files is None:
            extra = () if self.upstream else (self.engram.path,)
            return tuple((str(path.resolve(strict=True)), *self._stamp(os.stat(path)))
                         for path in (*self.ck.paths, *extra))
        self.verify_placement_files()
        return tuple((resolved, *stamp) for _, resolved, stamp in self._files.values())

    def _map(self, path: Path) -> np.memmap:
        found = self._maps.get(path)
        if found is None:
            if self._files is None:
                found = np.memmap(path, dtype=np.uint8, mode="r")
            else:
                with self._file_stream(path) as stream:
                    found = np.memmap(stream, dtype=np.uint8, mode="r")
            self._maps[path] = found
        return found

    def constant(self, name: str) -> np.ndarray:
        """An Engram constant (ISTA: a backbone tensor; upstream: derived from metadata) as a NumPy array; the ISTA
        one is a view of the map, so callers copy what they keep."""
        if name in self.constants:
            return self.constants[name]
        t, data = self.raw(name)
        kind = {26: np.int32, 27: np.int64}.get(t.ggml_type)
        if kind is None:
            raise ValueError(f"{name}: expected an integer tensor")
        return np.frombuffer(data, dtype=kind).reshape(t.shape)

    def raw(self, name: str) -> tuple[PackedTensor, np.ndarray]:
        t = self.tensors[name]
        return t, self._map(t.path)[t.offset:t.offset + t.nbytes]

    def rows(self, name: str) -> tuple[PackedTensor, np.ndarray]:
        """[rows, row_bytes] bytes of a 2-D (or flattened leading-dims) tensor."""
        t, data = self.raw(name)
        return t, data.reshape(t.rows, t.row_bytes)

    def close(self) -> None:
        self._maps.clear()
        if self._files:
            descriptors = [fd for fd, _, _ in self._files.values()]
            self._files.clear()
            finish(partial(os.close, fd) for fd in descriptors)


def _check_finite(name, tensor, limit=65504.0):
    import torch
    bad = ~torch.isfinite(tensor)
    if bool(bad.any()) or float(tensor.abs().max()) > limit:
        raise ValueError(f"{name}: decoded values exceed FP16")


def _expert_runs(experts):
    """Consecutive source runs in the requested physical-slot order."""
    start = previous = experts[0]
    for current in experts[1:]:
        if current != previous + 1:
            yield start, previous - start + 1
            start = current
        previous = current
    yield start, previous - start + 1


class Loader:
    """Per-rank device tensors from the shards (every projection decoded once, in bounded row chunks)."""

    CHUNK_BYTES = 64 << 20

    def __init__(self, shards: Shards, rank: int, device, staging, *,
                 expert_tensor_parallel_size: int | None = None, compact_expert_down: bool = False):
        import torch
        self.s, self.rank, self.device = shards, rank, device
        self.etp = checked_etp(expert_tensor_parallel_size)
        self.compact_expert_down = compact_expert_down and self.etp == ETP
        self.t, self.e, self.g = rank, rank % self.etp, rank // self.etp
        self.torch = torch
        self.staging = staging          # staging.Staging: pinned-buffer uploads of the large byte ranges

    def _rows(self, t, first, count):
        """Original bytes uint8 [count, row_bytes] of rows [first, first + count) of ``t``, on the device."""
        out = self.torch.empty((count, t.row_bytes), dtype=self.torch.uint8, device=self.device)
        return self.staging.copy(t.path, [t.row_span(first, count)], out)

    # --- primitives
    def floating(self, name, dtype):
        torch = self.torch
        t, data = self.s.raw(name)
        if t.ggml_type == 0:
            value = torch.from_numpy(np.frombuffer(data, dtype=np.float32).copy())
        elif t.ggml_type == 30:
            value = torch.from_numpy(np.frombuffer(data, dtype=np.uint16).astype(np.int32) << 16).view(torch.float32)
        elif t.ggml_type == 1:
            value = torch.from_numpy(np.frombuffer(data, dtype=np.float16).copy()).float()
        else:
            raise ValueError(f"{name}: expected a floating tensor, found {FORMATS[t.ggml_type][0]}")
        value = value.reshape(t.shape).to(self.device)
        if dtype == torch.float16:
            _check_finite(name, value)
        return value.to(dtype).contiguous()

    def integers(self, name):
        return self.torch.from_numpy(self.s.constant(name).copy()).to(self.device)

    def dense(self, name, rows=None, cols=None, dtype=None):
        """FP16 (or ``dtype``) [rows, cols] of a 2-D projection; ``rows``/``cols`` select a (start, count) slice."""
        torch = self.torch
        dtype = dtype or torch.float16
        t = self.s.tensors[name]
        if t.ggml_type in (0, 1, 30):
            full = self.floating(name, torch.float32).reshape(t.rows, t.shape[-1])
            out = full
        else:
            from tensorfold.cuda.sm70 import onecat_ds41 as native
            first, count = rows if rows is not None else (0, t.rows)
            out = torch.empty(count, t.shape[-1], dtype=torch.float16, device=self.device)
            step = max(1, self.CHUNK_BYTES // t.row_bytes)
            for at in range(0, count, step):
                n = min(step, count - at)
                packed = self._rows(t, first + at, n)
                native.dequantize(packed, t.ggml_type, t.shape[-1], out=out[at:at + n])
            _check_finite(name, out)
            rows = None
        if rows is not None:
            out = out[rows[0]:rows[0] + rows[1]]
        if cols is not None:
            out = out[:, cols[0]:cols[0] + cols[1]]
        return out.to(dtype).contiguous()

    def planes(self, name, rows=None, cols=None):
        """dmv13 planes (``ds41_dense.Planes``) of a Q8_0 / Q5_K [rows, cols] slice, packed on the GPU from the
        original row bytes in bounded chunks; the only resident copy of the projection."""
        from tensorfold.cuda.sm70 import ds41_dense as dense
        t = self.s.tensors[name]
        if t.ggml_type not in dense.FORMAT:
            raise ValueError(f"{name}: dmv13 planes take Q8_0 / Q5_K, found {FORMATS[t.ggml_type][0]}")
        first, count = rows if rows is not None else (0, t.rows)
        c0, width = cols if cols is not None else (0, t.shape[-1])
        if c0 % 32 or width % 32:
            raise ValueError(f"{name}: column window must align to the 32-value quantization steps")
        out = dense.Planes(dense.FORMAT[t.ggml_type], count, width, self.device)
        step = max(32, self.CHUNK_BYTES // t.row_bytes // 32 * 32)
        for at in range(0, count, step):
            n = min(step, count - at)
            out.pack(self._rows(t, first + at, n), t.ggml_type, c0 // 32, tile0=at // 32)
        return out

    def column_planes(self, name, parts=TP):
        t = self.s.tensors[name]
        n = t.rows // parts
        return self.planes(name, rows=(self.t * n, n))

    def row_planes(self, name, parts=TP):
        t = self.s.tensors[name]
        n = t.shape[-1] // parts
        return self.planes(name, cols=(self.t * n, n))

    def pair_column_planes(self, name, partner, parts=TP):
        """Planes of the ColumnParallel rows of this rank's and ``partner``'s slices, the lower rank's first: the
        shared-expert pair window (``Target.moe``), alike on both ranks."""
        from tensorfold.cuda.sm70 import ds41_dense as dense
        t = self.s.tensors[name]
        n = t.rows // parts
        if n % 32 or t.ggml_type not in dense.FORMAT:
            raise ValueError(f"{name}: a pair window takes Q8_0 / Q5_K slices of whole 32-row tiles")
        out = dense.Planes(dense.FORMAT[t.ggml_type], 2 * n, t.shape[-1], self.device)
        step = max(32, self.CHUNK_BYTES // t.row_bytes // 32 * 32)
        for j, slice_ in enumerate(sorted((self.t, partner))):
            for at in range(0, n, step):
                count = min(step, n - at)
                out.pack(self._rows(t, slice_ * n + at, count), t.ggml_type, 0, tile0=(j * n + at) // 32)
        return out

    def pair_row_planes(self, name, partner, parts=TP):
        """Planes of the RowParallel columns of this rank's and ``partner``'s slices, the lower rank's first, as one
        K (column windows; dense_rows only): the shared-expert pair window's down projection."""
        from tensorfold.cuda.sm70 import ds41_dense as dense
        t = self.s.tensors[name]
        width = t.shape[-1] // parts
        if width % 32 or t.ggml_type not in dense.FORMAT:
            raise ValueError(f"{name}: a pair window takes Q8_0 / Q5_K slices of whole 32-column steps")
        out = dense.Planes(dense.FORMAT[t.ggml_type], t.rows, 2 * width, self.device)
        step = max(32, self.CHUNK_BYTES // t.row_bytes // 32 * 32)
        for at in range(0, t.rows, step):
            count = min(step, t.rows - at)
            raw = self._rows(t, at, count)
            for j, slice_ in enumerate(sorted((self.t, partner))):
                out.pack_window(raw, t.ggml_type, slice_ * width // 32, width // 32, j * width // 32,
                                tile0=at // 32)
        return out

    def fp32_coefficients(self, name):
        """FP32 projection coefficients (router gate, ratio-2 compressor) in BF16 when that is exact (the GGUF
        stores them as BF16, so FP32 values widen from it); otherwise FP32. fp32_projection widens BF16 to the
        same FP32 operands."""
        torch = self.torch
        value = self.floating(name, torch.float32)
        narrow = value.to(torch.bfloat16)
        if self.s.tensors[name].ggml_type == 30 or torch.equal(narrow.float(), value):
            return narrow.contiguous()
        return value

    def column(self, name, parts=TP):
        """This rank's ColumnParallel rows (output features)."""
        t = self.s.tensors[name]
        n = t.rows // parts
        return self.dense(name, rows=(self.t * n, n))

    def row(self, name, parts=TP):
        """This rank's RowParallel columns (input features)."""
        t = self.s.tensors[name]
        n = t.shape[-1] // parts
        return self.dense(name, cols=(self.t * n, n))

    # --- routed experts
    def expert_bank(self, name, geometry: Geometry, *, down: bool, expert_ids=None):
        """Original bytes of this rank's gate/up rows and the whole down blocks covering its input columns."""
        torch = self.torch
        t = self.s.tensors[name]
        kind = t.ggml_type
        if kind not in EXPERT_TYPES:
            raise ValueError(f"{name}: routed experts must be IQ2_XXS, IQ2_XS or IQ1_M, found {FORMATS[kind][0]}")
        _, block, size = FORMATS[kind]
        rows = (geometry.hidden, geometry.moe_inter) if down else (geometry.moe_inter, geometry.hidden)
        if t.shape != (geometry.experts, *rows):
            raise ValueError(f"{name}: expert tensor shape {t.shape} does not match {(geometry.experts, *rows)}")
        experts, out_rows, k = t.shape
        local = experts // (TP // self.etp)
        first = self.g * local
        row = k // block * size                     # bytes of one output row of one expert
        if down:
            inter = k
            share = inter // self.etp
            b0 = self.e * share // block
            left = self.e * share - b0 * block
            blocks = -(-(left + share) // block)
            if (b0 + blocks) * block > inter:
                raise ValueError("down carrier does not cover the rank's input columns")
            expert_bytes = out_rows * row
            runs = ((first, local),) if expert_ids is None else _expert_runs(expert_ids)
            if self.compact_expert_down:
                from tensorfold.cuda.sm70 import ds41_decode_moe

                if (inter, block, share) != (2304, 256, 576):
                    raise ValueError("compact ETP4 down rows require nine source blocks and a 576-column slice")
                ext = ds41_decode_moe.extension()
                width = ext.compact_down_row_bytes(kind)
                start_group = self.e * share // 32
                out = torch.empty((local, out_rows, width), dtype=torch.uint8, device=self.device)

                def pack(source, destination):
                    ext.pack_down_fragments(source, destination, kind, start_group)

                if expert_ids is None:
                    self.staging.copy_packed_rows(t.path, t.offset + first * expert_bytes, row, out, pack)
                else:
                    slot = 0
                    for source, count in runs:
                        self.staging.copy_packed_rows(t.path, t.offset + source * expert_bytes, row,
                                                      out[slot:slot + count], pack)
                        slot += count
            else:
                whole = torch.empty((local, out_rows, row), dtype=torch.uint8, device=self.device)
                spans = [(t.offset + source * expert_bytes, count * expert_bytes) for source, count in runs]
                self.staging.copy(t.path, spans, whole)
                out = whole[:, :, b0 * size:(b0 + blocks) * size].contiguous()
        else:
            share = out_rows // self.etp
            out = torch.empty((local, share, row), dtype=torch.uint8, device=self.device)
            if share == out_rows:
                runs = ((first, local),) if expert_ids is None else _expert_runs(expert_ids)
                spans = [(t.offset + source * out_rows * row, count * out_rows * row) for source, count in runs]
            else:
                experts = range(first, first + local) if expert_ids is None else expert_ids
                spans = [(t.offset + (e * out_rows + self.e * share) * row, share * row) for e in experts]
            self.staging.copy(t.path, spans, out)
            left = 0
        return out, kind, left


@dataclass
class Layer:
    index: int
    ratio: int
    attn_norm: object = None
    ffn_norm: object = None
    wq_a: object = None
    wkv: object = None
    q_norm: object = None
    kv_norm: object = None
    wq_b: object = None
    wo_a: object = None            # dmv13 group of this rank's [1024, 4096] output group
    wo_b: object = None            # [5120, 1024]
    sink: object = None            # [8] fp32
    comp_wkv: object = None        # ratio 2: [512, 5120] BF16 when exact, else FP32 (fp32_coefficients); ratio 1: fp16
    comp_wgate: object = None
    comp_shifts: tuple = ()        # ratio 2: ds41_gate.fp16_shift of (comp_wkv, comp_wgate) (tensor-core prompt rows)
    comp_norm: object = None
    idx_wq_b: object = None        # [512, 1280]
    idx_proj: object = None        # [4, 5120]: this rank's rows of idx_proj_all
    idx_proj_all: object = None    # [32, 5120]: every rank's heads (sequence-parallel prompt rows, Target._prompt_rows)
    idx_wk: object = None          # [128, 512]
    idx_k_norm: object = None
    gate: object = None            # [384, 5120] BF16 when exact, else FP32 (Loader.fp32_coefficients)
    gate_shift: int | None = None  # ds41_gate.fp16_shift(gate): exact FP16 scaling for tensor-core prompt rows
    gate_bias: object = None
    gate_up_type: int = 0
    down_type: int = 0
    down_left: int = 0
    exp_gate: object = None
    exp_up: object = None
    exp_down: object = None
    sh_gate: object = None
    sh_up: object = None
    sh_down: object = None         # [5120, 288]
    hc: dict = field(default_factory=dict)
    engram_wkv: object = None      # [3200, 6144]
    qa_kv: object = None           # dmv13 group (wq_a, wkv): one launch for both same-input outputs
    sh_gu: object = None           # dmv13 group (sh_gate, sh_up)
    # Shared-expert pair window (load(shared_pairs=True)): this rank's and its partner's (rank +- TP / 2, the other
    # EP2 group) slices, the lower rank's first: dmv13 group (gate, up) [576, 5120] with sh_gu's split (its rows'
    # bits) and the down planes [5120, 576]; Target.moe splits the window per round by the groups' routed loads.
    sh_pair_gu: object = None
    sh_pair_down: object = None
    engram_q: object = None        # fp32 [4, 5120]
    engram_k: object = None
    source: int = -1
    owns_kv: bool = False
    has_indexer: bool = False
    expert_to_local: object = None   # optional int32[E], -1 for a global expert owned by another group
    expert_groups_changed: bool = False   # cohort-wide canonical ownership, independent of this rank's slot order


@dataclass
class Weights:
    geometry: Geometry
    rank: int
    layers: list
    embed: object                  # Q5_K bytes of this rank's vocabulary rows [vocab / 8, row_bytes]
    embed_first: int               # first vocabulary row of ``embed``
    head: object                   # dmv13 group of the head's [vocab / 8, 5120] rows
    norm: object
    engram_token_map: object
    engram_primes: object
    engram_offsets: object
    engram_multipliers: object
    expert_tensor_parallel_size: int = ETP
    compact_expert_down: bool = False
    dense_scratch: object = None   # ds41_dense.Scratch of every dmv13 group; its restore chunk is borrowed (Target)

    @property
    def group(self):
        return self.rank // self.expert_tensor_parallel_size

    @property
    def local_experts(self) -> range:
        count = self.geometry.experts // (TP // self.expert_tensor_parallel_size)
        first = self.group * count
        return range(first, first + count)


def load(shards: Shards, geometry: Geometry, rank: int, device, layers: range | None = None, *,
         expert_tensor_parallel_size: int | None = None, compact_expert_down: bool = False,
         expert_placement: tuple[tuple[int, ...], ...] | None = None, shared_pairs: bool = False) -> Weights:
    """``shared_pairs``: also load each layer's shared-expert pair window (Layer.sh_pair_gu / sh_pair_down; ETP4)."""
    from .staging import Staging

    if expert_placement is not None:
        expected = list(range(geometry.experts))
        if (type(expert_placement) is not tuple or len(expert_placement) != geometry.layers
                or any(type(row) is not tuple or len(row) != geometry.experts
                       or any(type(e) is not int for e in row) or sorted(row) != expected
                       for row in expert_placement)):
            raise ValueError("DeepSeek expert placement requires one global expert permutation per layer")
    staging = Staging(open_fd=shards.duplicate_file) if shards.bound_files else Staging()
    try:
        loader = Loader(shards, rank, device, staging, expert_tensor_parallel_size=expert_tensor_parallel_size,
                        compact_expert_down=compact_expert_down)
        if shared_pairs and loader.etp != ETP:
            raise ValueError("shared-expert pair windows pair the two EP groups of ETP4")
        return _load(loader, shards, geometry, rank, device, layers, expert_placement, shared_pairs)
    finally:
        staging.close()


def _load(L, shards, geometry, rank, device, layers, expert_placement=None, shared_pairs=False):
    import torch
    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.cuda.sm70.ds41_gate import fp16_shift
    g = geometry
    f32 = torch.float32
    # Every dmv13 group of this rank shares one Scratch. Its GEMM-band restore chunk is not allocated here: Target
    # borrows it from the lattice prefill workspace (no persistent 40 MiB of its own before the KV pool is sized).
    scratch = dense.Scratch(device, restore_bytes=0)
    group = lambda *members: dense.Group(members, scratch)
    if expert_placement is not None:
        from .expert_transfer import expert_groups_changed, local_expert_layout

        group_slots = g.experts // (TP // L.etp)
    out = []
    for i in (layers if layers is not None else range(g.layers)):
        p = f"blk.{i}."
        ly = Layer(index=i, ratio=g.compress_ratios[i])
        ly.attn_norm, ly.ffn_norm = L.floating(p + "attn_norm.weight", f32), L.floating(p + "ffn_norm.weight", f32)
        wq_a, wkv = L.planes(p + "attn_q_a.weight"), L.planes(p + "attn_kv.weight")
        ly.wq_a, ly.wkv, ly.qa_kv = group(wq_a), group(wkv), group(wq_a, wkv)
        ly.q_norm, ly.kv_norm = L.floating(p + "attn_q_a_norm.weight", f32), L.floating(p + "attn_kv_a_norm.weight", f32)
        ly.wq_b = group(L.column_planes(p + "attn_q_b.weight"))
        groups = g.o_groups // TP
        t = shards.tensors[p + "attn_output_a.weight"]
        width = g.heads * g.head_dim // g.o_groups
        if t.shape != (g.o_groups, g.o_lora, width) and not (
                shards.upstream and t.shape == (g.o_groups * g.o_lora, width)):  # upstream: the same bytes in 2-D
            raise ValueError(f"{p}attn_output_a: unexpected shape {t.shape}")
        if groups != 1:
            raise ValueError("TP8 holds exactly one output group per rank")
        ly.wo_a = group(L.planes(p + "attn_output_a.weight", rows=(L.t * g.o_lora, g.o_lora)))
        ly.wo_b = group(L.row_planes(p + "attn_output_b.weight"))
        heads = g.heads // TP
        ly.sink = L.floating(p + "attn_sinks.weight", f32)[L.t * heads:(L.t + 1) * heads].contiguous()
        ly.owns_kv = i in g.kv_sources
        ly.has_indexer = i in g.index_sources
        ly.source = g.source_of(i)
        if ly.owns_kv:
            if ly.ratio == 2:
                ly.comp_wkv = L.fp32_coefficients(p + "attn_compressor_kv.weight")
                ly.comp_wgate = L.fp32_coefficients(p + "attn_compressor_gate.weight")
                ly.comp_shifts = (fp16_shift(ly.comp_wkv), fp16_shift(ly.comp_wgate))
            else:
                ly.comp_wkv = L.dense(p + "attn_compressor_kv.weight")
            ly.comp_norm = L.floating(p + "attn_compressor_norm.weight", f32)
            ly.idx_wk = L.dense(p + "indexer.attn_k.weight")
            ly.idx_k_norm = L.floating(p + "indexer.k_norm.weight", f32)
        if ly.has_indexer:
            ly.idx_wq_b = L.column(p + "indexer.attn_q_b.weight")
            # Loader.column's rows, as a view of the whole projection (+28 x 5120 FP16 per indexer layer)
            ly.idx_proj_all = L.dense(p + "indexer.proj.weight")
            heads = ly.idx_proj_all.shape[0] // TP
            ly.idx_proj = ly.idx_proj_all[L.t * heads:(L.t + 1) * heads]
        ly.gate = L.fp32_coefficients(p + "ffn_gate_inp.weight")
        ly.gate_shift = fp16_shift(ly.gate)
        ly.gate_bias = L.floating(p + "exp_probs_b.bias", f32)
        placement = {}
        if expert_placement is not None:
            row = expert_placement[i]
            ly.expert_groups_changed = expert_groups_changed(row, group_slots=group_slots)
            layout = local_expert_layout(row, owner=L.g, group_slots=group_slots)
            if layout is not None:
                placement["expert_ids"], local = layout
                ly.expert_to_local = torch.tensor(local, dtype=torch.int32, device=device)
        ly.exp_gate, ly.gate_up_type, _ = L.expert_bank(p + "ffn_gate_exps.weight", g, down=False, **placement)
        ly.exp_up, up_type, _ = L.expert_bank(p + "ffn_up_exps.weight", g, down=False, **placement)
        if up_type != ly.gate_up_type:
            raise ValueError(f"{p}: gate/up expert formats differ")
        ly.exp_down, ly.down_type, ly.down_left = L.expert_bank(p + "ffn_down_exps.weight", g, down=True, **placement)
        sh_gate, sh_up = L.column_planes(p + "ffn_gate_shexp.weight"), L.column_planes(p + "ffn_up_shexp.weight")
        ly.sh_gate, ly.sh_up, ly.sh_gu = group(sh_gate), group(sh_up), group(sh_gate, sh_up)
        ly.sh_down = group(L.row_planes(p + "ffn_down_shexp.weight"))
        if shared_pairs:
            partner = (L.t + TP // 2) % TP
            ly.sh_pair_gu = dense.Group([L.pair_column_planes(p + "ffn_gate_shexp.weight", partner),
                                         L.pair_column_planes(p + "ffn_up_shexp.weight", partner)], scratch,
                                        split=ly.sh_gu.split)
            ly.sh_pair_down = group(L.pair_row_planes(p + "ffn_down_shexp.weight", partner))
        for branch in ("attn", "ffn"):
            for part in ("fn", "base", "scale"):
                ly.hc[f"{branch}_{part}"] = L.floating(p + f"hc_{branch}_{part}.weight", f32)
        if i in g.engram_layers:
            if shards.upstream:
                # engram_gate = q * k in F32 (exact product of the BF16 pair); the gate kernel multiplies q by k in
                # FP32 again, and gate * 1.0 is the same value
                ly.engram_wkv = group(L.column_planes(p + "engram_kv.weight"))
                ly.engram_q = L.floating(p + "engram_gate.weight", f32)
                ly.engram_k = torch.ones_like(ly.engram_q)
            else:
                ly.engram_wkv = group(L.column_planes(p + "engram_wkv.weight"))
                ly.engram_q = L.floating(p + "engram_q.weight", f32)
                ly.engram_k = L.floating(p + "engram_k.weight", f32)
        out.append(ly)
        torch.cuda.empty_cache()
    vocab = g.vocab // TP
    embed = _embedding_shard(shards, L.t * vocab, vocab, device)
    head = group(L.planes("output.weight", rows=(L.t * vocab, vocab)))
    return Weights(geometry=g, rank=rank, layers=out, embed=embed,
                   expert_tensor_parallel_size=L.etp, compact_expert_down=L.compact_expert_down,
                   embed_first=L.t * vocab, head=head, dense_scratch=scratch,
                   norm=L.floating("output_norm.weight", f32),
                   engram_token_map=L.integers("engram_token_map.weight"),
                   engram_primes=L.integers("engram_primes.weight"),
                   engram_offsets=L.integers("engram_offsets.weight"),
                   engram_multipliers=L.integers("engram_multipliers.weight"))


def _embedding_shard(shards: Shards, first: int, count: int, device):
    """Q5_K bytes of vocabulary rows [first, first + count) (the TP8 vocabulary shard of the embedding)."""
    import torch
    t, data = shards.rows("token_embd.weight")
    if t.ggml_type != 13 or t.rows % TP:
        raise ValueError("token_embd must be a Q5_K table whose rows divide over the 8 ranks")
    return torch.from_numpy(np.array(data[first:first + count])).to(device)


def engram_split(shards: Shards, geometry: Geometry) -> tuple[int, int]:
    """Rows of the two per-layer tables in the concatenated llama.cpp file (the backbone's bucket sums)."""
    primes = shards.constant("engram_primes.weight")
    rows = tuple(int(x) for x in primes.sum(axis=1))
    if geometry.engram_rows and rows != tuple(geometry.engram_rows):
        raise ValueError(f"Engram buckets {rows} differ from config engram_num_embeddings {geometry.engram_rows}")
    if sum(rows) != shards.engram.rows:
        raise ValueError(f"the Engram table has {shards.engram.rows} rows, the backbone's buckets sum to {sum(rows)}")
    return rows
