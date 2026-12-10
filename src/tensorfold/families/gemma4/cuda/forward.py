"""Layer-major Gemma 4 verification with fixed per-row arithmetic.

The quantized projections, RMS reductions and attention tile order do not depend
on the number of verification rows. A token-at-a-time scan remains an independent
execution oracle. Taps are raw outputs after zero-based target layer IDs; final
hidden rows have the target's final norm applied exactly once.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from tensorfold.cuda.nvfp4 import checkpoint
from tensorfold.families.qwen3_5.cuda import b16

from . import attention, glue, rotor_attention
from .state import ROTOR_PREPARED, State, check_global_cache, full_format, sliding_slots
from .weights import TAP_LAYERS, Gemma4Weights


@triton.jit
def _rms(X, W, Y, D: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr, B: tl.constexpr,
         ROUND_NORMALIZED: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, B)
    x = tl.load(X + row * D + d, d < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    y = x * inv
    if ROUND_NORMALIZED:
        # Actual MLX RMSNorm rounds before scale; the CT contract keeps FP32.
        y = y.to(tl.bfloat16).to(tl.float32)
    if SCALE:
        weight = tl.load(W + d, d < D, 0).to(tl.float32)
        y = y * weight
    tl.store(Y + row * D + d, y.to(tl.bfloat16), d < D)


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, *,
             round_normalized: bool = True) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    out = torch.empty_like(x)
    d = x.shape[-1]
    _rms[(x.numel() // d,)](x, weight if weight is not None else x, out, D=d, EPS=eps,
                           SCALE=weight is not None, B=triton.next_power_of_2(d), ROUND_NORMALIZED=round_normalized,
                           num_warps=4 if d <= 1024 else 8, enable_fp_fusion=False)
    return out


def ct_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """CT learned RMS: FP32 normalization and weight product, then one BF16 cast."""
    return rms_norm(x, weight, eps, round_normalized=False)


def _geglu_mlx(gate, up):
    return (torch.nn.functional.gelu(gate.float(), approximate="tanh") * up.float()).to(gate.dtype)


@triton.jit
def _rope(X, INV, Y, BASE, H: tl.constexpr, D: tl.constexpr, B: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, B)
    half = D // 2
    x1 = tl.load(X + (row * H + head) * D + d, d < half, 0).to(tl.float32)
    x2 = tl.load(X + (row * H + head) * D + d + half, d < half, 0).to(tl.float32)
    freq = tl.load(INV + d, d < half, 0)
    angle = (BASE + row).to(tl.float32) * freq
    c, s = tl.cos(angle), tl.sin(angle)
    a, b = x1 * c - x2 * s, x1 * s + x2 * c
    tl.store(Y + (row * H + head) * D + d, a.to(tl.bfloat16), d < half)
    tl.store(Y + (row * H + head) * D + d + half, b.to(tl.bfloat16), d < half)


def apply_rope(x: torch.Tensor, inverse: torch.Tensor, position: int) -> torch.Tensor:
    out = torch.empty_like(x)
    rows, heads, d = x.shape
    _rope[(rows, heads)](x, inverse, out, position, H=heads, D=d, B=triton.next_power_of_2(d // 2),
                         num_warps=4, enable_fp_fusion=False)
    return out


@dataclass
class ForwardResult:
    hidden: torch.Tensor
    logits: torch.Tensor | None
    taps: dict[int, torch.Tensor]
    start_position: int


class Gemma4Target:
    _plain_prompt = False
    _global_prompt_scratch = None
    _global_trig = None
    _global_cache = "none"
    _global_cache_prompt = False
    _rotor = None           # rotor_attention.Rotor of a RotorQuant full-attention KV format
    kv_dtype = "bf16"

    def __init__(self, weights: Gemma4Weights, *, prepare_global_prompt: bool = False,
                 prompt_context: int | None = None, global_trig: bool = False, global_trig_prompt: bool = True, global_cache: str = "none", global_cache_prompt: bool = False, kv_dtype: str = "bf16"):
        check_global_cache(global_cache, prompt=global_cache_prompt,
                           prepared_prompt=prepare_global_prompt, trig=global_trig)
        if full_format(kv_dtype) is not None:
            from .capacity import check_rotor_options
            check_rotor_options(kv_dtype, global_cache=global_cache, global_trig=global_trig)
            rotor_attention.check_geometry(weights.config)
        self._global_cache_prompt = global_cache_prompt
        if global_cache != "none" and weights.numerics != "ct_nvfp4":
            raise ValueError('persistent global cache requires native CT arithmetic')
        self._global_cache = global_cache
        self._global_cache_owner = object() if global_cache != "none" else None
        if type(global_trig_prompt) is not bool:
            raise ValueError("global_trig_prompt must be a bool")
        self._global_trig_prompt = global_trig_prompt
        if type(global_trig) is not bool:
            raise ValueError("global_trig must be a bool")
        if global_trig and (weights.numerics != "ct_nvfp4"
                or type(prompt_context) is not int or not 0 < prompt_context <= weights.config.max_position):
            raise ValueError("global trig requires CT arithmetic and an admitted context")
        if type(prepare_global_prompt) is not bool:
            raise ValueError("prepare_global_prompt must be a bool")
        if prepare_global_prompt and (weights.numerics not in ("ct_nvfp4", "modelopt_nvfp4")
                or type(prompt_context) is not int or not 0 < prompt_context <= weights.config.max_position):
            raise ValueError("prepared prompt KV requires CT or ModelOpt arithmetic and an admitted context")
        self.weights, self.config = weights, weights.config
        attention.check_geometry(self.config)
        # CT native projections: prompt rows on the prompt GEMM, and projections sharing an input quantize it
        # once when their original input multipliers are equal (matmul_group proves it per call, each output
        # keeps its own bits). MLX affine projections have one row-invariant kernel for every row count.
        self._native = weights.numerics == "ct_nvfp4"
        self._plain_prompt = weights.numerics == "modelopt_nvfp4"
        if self._plain_prompt:
            # Explicit equal-width roles only: retain the independent global
            # Q/K route and all CT/MLX projection dispatch. No weight copies.
            self._project_qkv = self._project_modelopt_qkv
            self._project_gate_up = self._project_b16_pair
        self.device = weights.norm.device
        if full_format(kv_dtype) is not None:
            self.kv_dtype, self._rotor = kv_dtype, rotor_attention.Rotor(kv_dtype, self.device)
        policy = weights.numerics
        if policy == "mlx":
            self._norm, self._geglu, self._route = rms_norm, _geglu_mlx, self._route_mlx
            self._embedding = weights.embed.embedding
        elif policy in ("ct_nvfp4", "modelopt_nvfp4"):
            self._norm, self._geglu, self._route = ct_rms_norm, glue.geglu, self._route_ct
            from tensorfold.cuda.b16_delta4 import SCHEMA as DELTA4_SCHEMA
            from tensorfold.cuda.b16_sym8_layout import SCHEMA
            if self._native and getattr(weights.embed, 'layout', None) == DELTA4_SCHEMA:
                from .head import Delta4Table
                if type(weights.embed) is not Delta4Table:
                    raise ValueError('Delta4 target requires its actual owned tied table')
                self._embedding = weights.embed.embedding
            elif self._plain_prompt and getattr(weights.embed, 'layout', None) == SCHEMA:
                from tensorfold.cuda.b16_sym8 import Sym8Table
                if type(weights.embed) is not Sym8Table:
                    raise ValueError('lossless head requires the actual owned Sym8 table')
                self._embedding = weights.embed.embedding
            else:
                self._embedding = lambda ids: torch.nn.functional.embedding(ids, weights.embed.weight)
        else:
            raise ValueError(f"unknown Gemma4 numerical policy: {policy}")
        # The BF16 root's exact value, for the fused CT router (read once at construction).
        self._router_root_value = float(torch.tensor(self.config.hidden**-0.5, dtype=torch.bfloat16))
        # Device-resident once: a per-forward scalar upload would be a host copy inside captured graphs.
        self._embed_scale = torch.tensor(self.config.hidden**0.5, dtype=torch.bfloat16, device=self.device)
        self.tap_layers = tuple(i for i in TAP_LAYERS if i < self.config.layers)
        self._inverse = []
        c = self.config
        for i in range(c.layers):
            _, d = c.attention_geometry(i)
            rotated = d if c.sliding(i) else int(d * c.global_rotary_fraction)
            base = c.rope_theta if c.sliding(i) else c.global_rope_theta
            # Proportional RoPE divides by full head dimension, not rotary width.
            exponent = torch.arange(0, d, 2, dtype=torch.float32, device=self.device) / d
            inv = torch.pow(base, -exponent)
            inv[rotated // 2:] = 0
            self._inverse.append(inv)

        if global_trig:
            # Config defines one immutable theta/dimension/fraction for every global
            # layer. Bind those layers to the same frequency identity and table.
            full = [i for i in range(c.layers) if not c.sliding(i)]
            if not full:
                raise ValueError("global trig requires at least one full-attention layer")
            inverse = self._inverse[full[0]]
            for i in full:
                self._inverse[i] = inverse
            self._global_trig = attention.GlobalTrig(inverse, prompt_context)

        if prepare_global_prompt:
            # Fixed target-owned scratch, shared by ordered global layers and
            # never retained in per-request or prefix snapshots.
            if self._rotor is not None:
                # One rotated-basis BF16 row of the five decoded RotorQuant groups per head and position.
                self._global_prompt_scratch = torch.empty((prompt_context, c.global_kv_heads, ROTOR_PREPARED),
                                                          dtype=torch.bfloat16, device=self.device)
            else:
                shape = (prompt_context, c.global_kv_heads, c.global_head_dim)
                keys = values = None
                try:
                    keys = torch.empty(shape, dtype=torch.bfloat16, device=self.device)
                    values = torch.empty_like(keys)
                    self._global_prompt_scratch = (keys, values)
                finally:
                    keys = values = None

    def make_state(self, context: int, rows: int = 16) -> State:
        """Persistent caches for one sequence whose forwards carry at most ``rows`` rows."""
        if self._global_prompt_scratch is not None and context != self._global_prompt_context():
            raise ValueError("prepared prompt KV state must use the admitted scratch context")
        if self._global_trig is not None and context != self._global_trig.context:
            raise ValueError("global trig state must use the admitted table context")
        if self._global_cache != "none":
            return State(self.config, self.device, context, min(rows, context),
                         global_cache=self._global_cache, cache_owner=self._global_cache_owner)
        return State(self.config, self.device, context, min(rows, context), kv_format=self.kv_dtype)

    def _global_prompt_context(self) -> int:
        scratch = self._global_prompt_scratch
        return (scratch if self._rotor is not None else scratch[0]).shape[0]

    def prepare_global_cache(self, state: State) -> None:
        """Rebuild restored raw authority before eager use or captured replay.

        Called on the exclusive owner stream. Derived arrays never enter raw
        snapshots. No replay/capture may consume an invalid derived prefix.
        """
        if (state.global_cache != self._global_cache or state.cache_owner is not self._global_cache_owner):
            raise ValueError('derived global State belongs to another target preparation contract')
        if state.poisoned:
            raise RuntimeError('cannot prepare a poisoned Gemma4 state; restore or replace it')
        if state.global_cache_ready:
            return
        if self.device.type == 'cuda' and torch.cuda.is_current_stream_capturing():
            raise RuntimeError('prepare restored global caches before starting graph capture')
        try:
            for i, layer in enumerate(self.weights.layers):
                sliding, index = state.slot[i]
                if not sliding:
                    attention.prepare_global_cache(
                        state.raw[index], state.inv[index], layer.k_norm, self._inverse[i],
                        state.derived_keys[index],
                        None if state.derived_values is None else state.derived_values[index], rows=state.position)
            state.global_cache_ready = True
        except BaseException:
            state.poisoned = True
            raise

    def raw_embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        """Unscaled tied embedding rows for the official Torch DFlash contract."""
        return self._embedding(ids)

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        # MLX and HF both downcast the scalar to the embedding dtype first.
        return self.raw_embed_tokens(ids) * self._embed_scale

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.weights.embed(hidden)
        return torch.tanh(logits / self.config.softcap) * self.config.softcap

    def _route_mlx(self, h, layer):
        c = self.config
        router_scale = layer.router_scale * (c.hidden**-0.5)
        scores = layer.router(rms_norm(h, router_scale, c.eps))
        picks = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :c.top_k].contiguous()
        selected = torch.gather(scores, 1, picks)
        probabilities = torch.softmax(selected.float(), -1).to(h.dtype)
        return picks, (probabilities * layer.expert_scale[picks]).to(h.dtype)

    def _route_ct(self, h, layer):
        # Native GateLinear preprocessing is unweighted FP32 RMS norm then BF16 root_size/learned scale, each in
        # BF16; its original BF16 matrix emits FP32 logits. Softmax over every expert, the top-k (stable descending,
        # IDs in 0..E-1 as INT32), renormalized over the selected probabilities, times the per-expert scale. Two fused
        # row-invariant kernels; no intermediate leaves the GPU.
        from tensorfold.cuda import moe

        c = self.config
        rows = h.shape[0]
        logits = torch.empty((rows, c.experts), dtype=torch.float32, device=h.device)
        moe.route_logits(h.contiguous(), layer.router.weight, logits,
                         prenorm=(c.eps, self._router_root_value, layer.router_scale))
        picks = layer.experts.picks_for(rows, c.top_k)       # the expert workspace's rows: no copy before the plan
        routing = torch.empty((rows, c.top_k), dtype=torch.float32, device=h.device)
        moe.route_select(logits, layer.expert_scale, picks, routing)
        return picks, routing

    def _blocks(self, rows: int, position: int, vision_blocks):
        """Per-row visual block bounds on the device and the longest block in this forward (None, None, 0 without)."""
        starts = [-1] * rows
        ends = [-1] * rows
        previous = -1
        longest = 0
        for block in vision_blocks:
            if (not isinstance(block, (tuple, list)) or len(block) != 2
                    or any(type(x) is not int for x in block)):
                raise ValueError("Gemma4 visual blocks require integer half-open absolute spans")
            begin, end = block
            if not 0 <= begin < end or begin < previous:
                raise ValueError("Gemma4 visual blocks must be nonoverlapping ordered spans")
            previous = end
            if end <= position or begin >= position + rows:
                continue
            if begin < position or end > position + rows:
                raise ValueError("Gemma4 forward must contain each complete uncommitted visual block")
            longest = max(longest, end - begin)
            for row in range(begin - position, end - position):
                starts[row], ends[row] = begin, end
        if not longest:
            return None, None, 0
        return (torch.tensor(starts, dtype=torch.int32, device=self.device),
                torch.tensor(ends, dtype=torch.int32, device=self.device), longest)

    @torch.inference_mode()
    def forward(self, tokens, state: State, *, embeddings: torch.Tensor | None = None,
                vision_blocks: Sequence[tuple[int, int]] = (), output_logits: bool = True,
                output_taps: bool = True, trusted_tokens: bool = False, prompt: bool = False) -> ForwardResult:
        """Verify/commit one causal token block; caller rolls back rejected suffix.

        ``prompt`` selects the prompt GEMM for the quantized projections. Its
        rows have their own (row-count invariant) bits, different from the
        decode lane matmul's: the engine runs every prompt row, and only
        prompt rows, through it, so a position's arithmetic never depends on
        whether its prefix came from the cache.

        Embeddings, when supplied, already include text sqrt(hidden) scaling and
        visual replacements. A visual block must fit wholly in this call so its
        bidirectional sliding attention sees every row before the layer commits.
        trusted_tokens is reserved for the engine after its prompt/sampler boundary
        proves IDs in range for this unchanged tensor. Invalid API input leaves
        state untouched; a failed GPU forward poisons it.
        """
        if (state.config != self.config or torch.device(state.device) != self.device
                or state.global_cache != self._global_cache or state.kv_format != self.kv_dtype):
            raise ValueError("Gemma4 state belongs to another target/cache policy")
        if not isinstance(tokens, torch.Tensor):
            tokens = torch.tensor(tokens, dtype=torch.int64, device=self.device)
        if tokens.dtype not in (torch.int32, torch.int64) or tokens.device != self.device or tokens.ndim not in (1, 2):
            raise ValueError("Gemma4 tokens require device-local integer rows")
        if tokens.ndim == 2 and tokens.shape[0] != 1:
            raise ValueError("Gemma4 target forward owns one sequence at a time")
        tokens = tokens.reshape(-1)
        rows = tokens.shape[0]
        state.check(rows)
        if not trusted_tokens and bool(torch.any((tokens < 0) | (tokens >= self.config.vocab)).item()):
            raise ValueError("Gemma4 token ID is outside the target vocabulary")
        if embeddings is not None and (embeddings.shape != (rows, self.config.hidden)
                                       or embeddings.dtype != torch.bfloat16 or embeddings.device != self.device):
            raise ValueError("Gemma4 embedding overrides require BF16[T,hidden] on the target device")
        if vision_blocks and not self.config.vision_bidirectional:
            raise ValueError("Gemma4 checkpoint does not permit visual-block attention")
        start = state.position
        block_starts, block_ends, longest = self._blocks(rows, start, vision_blocks)
        try:
            if self._global_cache != "none":
                self.prepare_global_cache(state)
            h = self.embed_tokens(tokens) if embeddings is None else embeddings
            state.pos.fill_(start)
            chunks = (start + rows - 1) // attention.GLOBAL_CHUNK + 1
            hidden, logits, taps = self._layers(h, state, rows, chunks, block_starts, block_ends, longest,
                                                output_logits, output_taps, prompt)
            state.advance(rows)
            return ForwardResult(hidden, logits, taps, start)
        except BaseException:
            state.poisoned = True
            raise

    def forward_staged(self, tokens: torch.Tensor, state: State, *, chunks: int, output_logits: bool = True,
                       output_taps: bool = True):
        """Text rows from device token IDs at the device position ``state.pos``, without host syncs.

        For CUDA graph capture/replay: ``tokens`` is a fixed device int32/int64
        buffer of trusted IDs, the caller writes the first position into
        ``state.pos`` before each launch and commits rows with
        ``state.advance``/``state.rollback`` afterwards. ``chunks`` is the fixed
        full-attention grid (absolute 512-key chunks of the longest admitted
        position, e.g. a context bucket); programs past a row's keys exit early,
        so any bucket covering the last row computes identical bits.
        This call admits the host position it sees; before every replay the
        caller re-checks ``state.check(rows)`` and that ``chunks`` covers
        ``state.position + rows`` (a short grid would fold unwritten partials).
        A failed launch poisons the state. Returns (hidden, logits or None, taps).
        """
        if (state.config != self.config or torch.device(state.device) != self.device
                or state.global_cache != self._global_cache or state.kv_format != self.kv_dtype
                or not isinstance(tokens, torch.Tensor) or tokens.ndim != 1
                or tokens.dtype not in (torch.int32, torch.int64) or tokens.device != self.device):
            raise ValueError("Gemma4 staged forward needs this target's state and a device-local 1-D token buffer")
        rows = tokens.shape[0]
        state.check(rows)
        if (type(chunks) is not int or chunks <= (state.position + rows - 1) // attention.GLOBAL_CHUNK
                or chunks > -(-state.context // attention.GLOBAL_CHUNK)):
            raise ValueError("Gemma4 staged full-attention grid must cover the last row within the admitted context")
        try:
            if self._global_cache != "none":
                self.prepare_global_cache(state)
            return self._layers(self.embed_tokens(tokens), state, rows, chunks, None, None, 0, output_logits,
                                output_taps, False)
        except BaseException:
            state.poisoned = True
            raise

    def _project(self, x, lins, prompt: bool):
        """Projections of one input: one activation quantization for a group sharing its input scale."""
        if self._native and len(lins) > 1:
            outs = checkpoint.matmul_group(x, lins, prompt_rows=prompt)
            if outs is not None:
                return outs
        if prompt and (self._native or self._plain_prompt):
            return [lin.prefill(x) for lin in lins]
        return [lin(x) for lin in lins]

    # Legacy roles use exactly the same bound implementation as _project.
    # ModelOpt alone replaces these bindings once at construction.
    _project_qkv = _project
    _project_gate_up = _project

    def _project_b16_pair(self, x, lins, prompt: bool):
        """Validated ModelOpt shared gate/up or local K/V, same input/width.

        Plain BF16 metadata is established by the loader; pair outputs retain
        each independent b16 projection's own accumulation/rounding contract.
        """
        pair = b16.prompt_pair if prompt else b16.matmul_pair
        return pair(x, lins[0].weight, lins[1].weight)

    def _project_modelopt_qkv(self, x, lins, prompt: bool):
        q = lins[0].prefill(x) if prompt else lins[0](x)
        k, v = self._project_b16_pair(x, (lins[1], lins[2]), prompt)
        return q, k, v

    def _layers(self, h, state: State, rows: int, chunks: int, block_starts, block_ends, longest: int,
                output_logits: bool, output_taps: bool, prompt: bool):
        c = self.config
        mlx = self.weights.numerics == "mlx"
        slots = sliding_slots(c.window, rows, c.heads // c.kv_heads, longest)
        if not longest:
            # Block bounds are read only when blocks are present; any int32 device pointer stands in.
            block_starts = block_ends = state.pos
        taps = {}
        layers = self.weights.layers
        normed = self._norm(h, layers[0].input_norm, c.eps)
        for i, layer in enumerate(layers):
            sliding, index = state.slot[i]
            if sliding:
                q_raw, k_raw, v_raw = self._project_qkv(normed, (layer.q, layer.k, layer.v), prompt)
                keys, values = state.keys[index], state.values[index]
                q = attention.prep_sliding(q_raw, k_raw, v_raw, layer.q_norm, layer.k_norm,
                                           self._inverse[i], state.pos, keys, values, eps=c.eps,
                                           round_normalized=mlx)
                out = attention.sliding(q, keys, values, state.pos, block_starts, block_ends,
                                        window=c.window, slots=slots, blocks=bool(longest))
            elif self._rotor is not None:
                # RotorQuant full attention (rotor_attention.py): raw/inv hold the coded groups and their scales.
                q_raw, k_raw = self._project(normed, (layer.q, layer.k), prompt)
                codes, scales = state.raw[index], state.inv[index]
                q = rotor_attention.prep(q_raw, k_raw, layer.q_norm, layer.k_norm, self._inverse[i], state.pos,
                                         codes, scales, self._rotor, eps=c.eps, round_normalized=mlx)
                if prompt and self._global_prompt_scratch is not None:
                    out = rotor_attention.full_prepared(q, codes, scales, state.pos, self._rotor, chunks=chunks,
                                                        length=state.position + rows,
                                                        scratch=self._global_prompt_scratch)
                else:
                    out = rotor_attention.full(q, codes, scales, state.pos, self._rotor, chunks=chunks)
            else:
                q_raw, k_raw = self._project(normed, (layer.q, layer.k), prompt)
                raw, inv = state.raw[index], state.inv[index]
                q = attention.prep_full(q_raw, k_raw, layer.q_norm, self._inverse[i], state.pos, raw, inv,
                                        eps=c.eps, round_normalized=mlx)
                if self._global_cache != "none":
                    # Incremental policy: all appends, including media/prompt rows,
                    # publish derived words. Prompt consumption is a separate opt-in.
                    attention.prepare_global_cache(
                        raw, inv, layer.k_norm, self._inverse[i], state.derived_keys[index],
                        None if state.derived_values is None else state.derived_values[index],
                        rows=rows, pos=state.pos)
                if self._global_cache != "none" and (not prompt or self._global_cache_prompt):
                    cached = ({"prepared_keys": state.derived_keys[index]} if self._global_cache == "k"
                              else {"prepared": (state.derived_keys[index], state.derived_values[index])})
                    out = attention.full(q, raw, inv, layer.k_norm, self._inverse[i], state.pos, chunks=chunks,
                                         round_normalized=False, **cached)
                elif prompt and self._global_prompt_scratch is not None:
                    out = attention.full_prepared(
                        q, raw, inv, layer.k_norm, self._inverse[i], state.pos, chunks=chunks,
                        length=state.position + rows, round_normalized=mlx, scratch=self._global_prompt_scratch)
                else:
                    out = attention.full(q, raw, inv, layer.k_norm, self._inverse[i], state.pos, chunks=chunks,
                                         round_normalized=mlx,
                                         **({"trig": self._global_trig}
                                            if self._global_trig is not None and (not prompt or self._global_trig_prompt)
                                            else {}))
            attended = self._project(out.reshape(rows, -1), (layer.o,), prompt)[0]
            # Fused glue (glue.py): the same norms, adds and BF16 boundaries as the unfused chain.
            h, dense_in, expert_in = glue.attention_tail(h, attended, layer.attention_norm, layer.mlp_norm,
                                                         layer.expert_norm, c.eps, mlx)
            gate, up = self._project_gate_up(dense_in, (layer.gate, layer.up), prompt)
            dense = self._project(self._geglu(gate, up), (layer.down,), prompt)[0]
            picks, routing = self._route(h, layer)
            routed = layer.experts.forward(expert_in, picks, routing)
            # The tail also applies the next layer's input norm (the final norm after the last layer).
            following = layers[i + 1].input_norm if i + 1 < len(layers) else self.weights.norm
            h, normed = glue.moe_tail(h, dense, routed, layer.dense_output_norm, layer.expert_output_norm,
                                      layer.output_norm, layer.scalar, following, c.eps, mlx)
            if output_taps and i in self.tap_layers:
                taps[i] = h
        hidden = normed
        logits = self.project_logits(hidden) if output_logits else None
        return hidden, logits, taps
