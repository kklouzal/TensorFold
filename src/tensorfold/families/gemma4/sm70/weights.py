"""Rank shards of the AEON compressed-tensors NVFP4 Gemma 4 checkpoint for the SM70 TP8 provider.

Original FP4 code bytes and E4M3 block-scale bytes are sliced, never re-encoded. Each projection keeps its
own 1/weight_global_scale as an FP32 per-output-row multiplier so projections sharing an input concatenate
into one launch without rescaling. Layout (world 8):
  sliding attention: q heads 2r, 2r+1 and KV head r; full attention: q heads 2r, 2r+1 and KV head r // 4;
  o_proj: the matching input columns; dense MLP: 272 (ranks 0-3) / 256 (ranks 4-7) intermediate rows;
  experts: ETP consecutive ranks share an equal expert group; each lane owns a contiguous slice of its width.
BF16 tensors (tied embedding/head, router, norms, scalars) stay original BF16; the embedding is replicated.

Private local TP4 stages own disjoint sets of 15 original blocks. An expert group spans one, two or four lanes within a stage.
The input stage owns the embedding, replicated by default. The output stage owns its tied shards and final norm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..cuda.weights import Config
from ..cuda.nvfp4_weights import CT_PREFIX, validate_headers

WORLD = 8
DEFAULT_ETP = 4
EXPERT_DEGREES = (1, 2, 4)
LOCAL_PIPELINE_TP = 4
LOCAL_PIPELINE_LAYERS = 15


@dataclass(frozen=True, slots=True)
class LocalPipelineStage:
    """Private model ownership for two TP4 stages on one eight-rank host."""

    index: int

    def __post_init__(self) -> None:
        if type(self.index) is not int or self.index not in (0, 1):
            raise ValueError("Gemma 4 local pipeline stage must be 0 or 1")

    @property
    def layer_ids(self) -> range:
        start = self.index * LOCAL_PIPELINE_LAYERS
        return range(start, start + LOCAL_PIPELINE_LAYERS)

    @property
    def owns_input(self) -> bool:
        return self.index == 0

    @property
    def owns_output(self) -> bool:
        return self.index == 1

    def query_groups(self, sliding: bool) -> tuple[int, ...]:
        """Query heads per packed single-KV group in a layer's local QKV projection."""
        return (2, 2) if sliding else (4,)


def checked_etp(degree: int) -> int:
    if type(degree) is not int or degree not in EXPERT_DEGREES:
        raise ValueError("Gemma 4 SM70 requires ETP1, ETP2 or ETP4")
    return degree


def expert_slice(experts: int, width: int, rank: int, etp: int, *, world: int = WORLD) -> tuple[int, int, int, int]:
    """Return the first expert, expert count, intermediate offset and width for this rank."""
    degree = checked_etp(etp)
    if world not in (WORLD, LOCAL_PIPELINE_TP):
        raise ValueError("Gemma 4 expert slices require TP8 or TP4")
    groups = world // degree
    if experts % groups or width % (etp * 16):
        raise ValueError("Gemma 4 experts must divide evenly into EP groups and NVFP4-aligned ETP slices")
    owner, lane = divmod(rank, etp)
    count, lane_width = experts // groups, width // etp
    return owner * count, count, lane * lane_width, lane_width


def dense_split(intermediate: int, world: int = WORLD) -> list[tuple[int, int]]:
    """16-aligned (offset, width) slices covering the dense intermediate width."""
    groups = intermediate // 16
    if intermediate % 16:
        raise ValueError("Gemma 4 dense intermediate width must be a multiple of the NVFP4 group")
    base, extra = divmod(groups, world)
    out, offset = [], 0
    for r in range(world):
        width = 16 * (base + (1 if r < extra else 0))
        out.append((offset, width))
        offset += width
    return out


@dataclass
class Packed:
    """FP4 codes [.., N, K/2] u8, E4M3 bytes [.., N, K/16] u8 and FP32 row multipliers [.., N]."""
    codes: Any
    scales: Any
    rowmul: Any

    @property
    def n(self):
        return self.codes.shape[-2]

    @property
    def k(self):
        return self.codes.shape[-1] * 2

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.codes, self.scales, self.rowmul))


@dataclass
class Layer:
    sliding: bool
    qkv: Packed           # q rows | k rows (| v rows on sliding layers)
    o: Packed
    gate_up: Packed       # gate rows | up rows (dense, this rank's width)
    down: Packed
    experts_gate_up: Packed   # [local experts, 2*lane width, hidden/2]
    experts_down: Packed      # [local experts, hidden, lane width/2]
    router: Any
    norms: dict = field(default_factory=dict)


@dataclass
class RankWeights:
    config: Config
    rank: int
    world: int
    embed: Any            # BF16 input table, or this rank's vocabulary rows in the private TP4 diagnostic
    head: Any             # this rank's vocabulary rows of the tied embedding
    norm: Any
    layers: list
    dense_width: int
    expert_first: int
    expert_count: int
    expert_width: int
    raw_config: dict
    stage: LocalPipelineStage | None = None
    sharded_input_embedding: bool = False

    def nbytes(self):
        resident_vocabulary = self.embed if self.embed is not None else self.head
        total = resident_vocabulary.numel() * 2
        for layer in self.layers:
            for p in (layer.qkv, layer.o, layer.gate_up, layer.down, layer.experts_gate_up, layer.experts_down):
                total += p.nbytes()
            total += layer.router.numel() * 2
        return total


def _check_scales(tensor, name):
    import torch
    raw = tensor.view(torch.uint8)
    if bool(((raw & 0x7F) == 0x7F).any()):
        raise ValueError(f"{name}: E4M3 block scale is NaN")
    return raw


def load(model_dir: str | Path, rank: int, world: int = WORLD, device="cuda", *,
         expert_tensor_parallel_size: int = DEFAULT_ETP, stage: LocalPipelineStage | None = None,
         _shard_input_embedding: bool = False) -> RankWeights:
    import torch
    from tensorfold.checkpoint_metadata import read_config, read_json
    from tensorfold.cuda.direct_read import SafeTensors
    from tensorfold.tensor_file import checkpoint_path

    if stage is None:
        if world != WORLD or not 0 <= rank < world:
            raise ValueError("Gemma 4 SM70 provider requires TP8 ranks 0..7")
    elif (type(stage) is not LocalPipelineStage or type(world) is not int or world != LOCAL_PIPELINE_TP
          or type(rank) is not int or not 0 <= rank < world):
        raise ValueError("Gemma 4 local pipeline requires one TP4 stage and local rank 0..3")
    if type(_shard_input_embedding) is not bool or (_shard_input_embedding and (stage is None or not stage.owns_input)):
        raise ValueError("sharded input embedding requires the private Gemma 4 TP4 input stage")
    etp = checked_etp(expert_tensor_parallel_size)
    root = Path(model_dir)
    raw = read_config(root)
    index = read_json(root, "model.safetensors.index.json")
    mapping = index.get("weight_map") if stage is not None and index is not None else None
    if stage is not None and index is not None and (
            not isinstance(mapping, dict) or not mapping or
            any(not isinstance(key, str) or not isinstance(name, str) for key, name in mapping.items())):
        raise ValueError("Gemma 4 local pipeline requires a string safetensors weight_map")
    names = ["model.safetensors"] if index is None else sorted(set(index["weight_map"].values()))
    files = {name: checkpoint_path(root, name) for name in names}
    dev = torch.device(device)
    reader = SafeTensors([])
    try:
        for file in files.values():
            shard = SafeTensors([file], reader=reader.reader)
            if stage is not None and set(shard.where).intersection(reader.where):
                raise ValueError("Gemma 4 local pipeline requires unique tensors across checkpoint shards")
            reader.where.update(shard.where)
        if mapping is not None and (reader.where.keys() != mapping.keys() or any(
                reader.where[tensor][0] != files[name] for tensor, name in mapping.items())):
            raise ValueError("Gemma 4 local pipeline index differs from the checkpoint shard inventory")
        headers = {name: {"dtype": v[3], "shape": v[4]} for name, v in reader.where.items()}
        c = validate_headers(raw, headers, vision=False)
        if (c.hidden, c.heads, c.kv_heads, c.global_kv_heads, c.head_dim, c.global_head_dim, c.experts, c.top_k,
                c.moe_width) != (2816, 16, 8, 2, 256, 512, 128, 8, 704):
            layout = "TP8" if stage is None else "local pipeline"
            raise ValueError(f"Gemma 4 SM70 {layout} layout is prepared for the 26B-A4B geometry")
        if stage is not None and (c.layers != 2 * LOCAL_PIPELINE_LAYERS or c.vocab % world):
            raise ValueError("Gemma 4 local pipeline requires 30 layers and four exact vocabulary shards")
        weights = _load_rank(reader, raw, c, rank, world, etp, stage, dev, _shard_input_embedding)
    except BaseException as primary:
        from tensorfold.cleanup import rollback

        rollback(reader, primary, reader.close)
        raise
    reader.close()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return weights


def _load_rank(reader, raw, c, rank, world, etp, stage, dev, shard_input_embedding=False) -> RankWeights:
    import torch
    from tensorfold.cuda.nvfp4.format import calibration

    scalars = {}

    def cpu(name):
        return reader.get(name, "cpu")

    def gscale(name):
        if name not in scalars:
            scalars[name] = calibration(float(cpu(name + ".weight_global_scale").item()), name=name,
                                        reciprocal=True)
        return scalars[name]

    def part(name, rows=None, cols=None):
        """(codes, scales, rowmul) CPU slices; rows/cols are element ranges of the logical [N, K] matrix."""
        codes = cpu(name + ".weight_packed")
        scales = _check_scales(cpu(name + ".weight_scale"), name)
        if rows is not None:
            codes, scales = codes[rows[0]:rows[1]], scales[rows[0]:rows[1]]
        if cols is not None:
            if cols[0] % 16 or cols[1] % 16:
                raise ValueError(f"{name}: input slice must align to the NVFP4 group")
            codes, scales = codes[:, cols[0] // 2:cols[1] // 2], scales[:, cols[0] // 16:cols[1] // 16]
        mul = torch.full((codes.shape[0],), gscale(name), dtype=torch.float32)
        return codes, scales, mul

    def pack(parts, stack=False):
        join = torch.stack if stack else torch.cat
        codes = join([p[0] for p in parts]).contiguous()
        scales = join([p[1] for p in parts]).contiguous()
        mul = join([p[2] for p in parts]).contiguous()
        return Packed(codes.to(dev), scales.to(dev), mul.to(dev))

    split = dense_split(c.intermediate, world)
    d_off, d_width = split[rank]
    first, count, e_off, ew = expert_slice(c.experts, c.moe_width, rank, etp, world=world)
    sliding_groups = (2,) if stage is None else stage.query_groups(True)
    q_heads = c.heads // world
    sliding_kv = len(sliding_groups)
    layers = []
    for i in range(c.layers) if stage is None else stage.layer_ids:
        p = f"{CT_PREFIX}layers.{i}."
        sliding = c.sliding(i)
        if sliding:
            d = c.head_dim
            k_start = rank * sliding_kv * d
            k_rows = (k_start, k_start + sliding_kv * d)
            q = part(p + "self_attn.q_proj", rows=(q_heads * rank * d, q_heads * (rank + 1) * d))
            k = part(p + "self_attn.k_proj", rows=k_rows)
            v = part(p + "self_attn.v_proj", rows=k_rows)
            projections = [q, k, v]
            if sliding_kv > 1:
                # Preserve one-KV native groups inside a single projection: [Q0,Q1,K0,V0 | Q2,Q3,K1,V1].
                projections = [tuple(tensor[group * width:(group + 1) * width] for tensor in projection)
                               for group, heads in enumerate(sliding_groups)
                               for projection, width in ((q, heads * d), (k, d), (v, d))]
            qkv = pack(projections)
        else:
            d = c.global_head_dim
            kv = rank // (world // c.global_kv_heads)
            qkv = pack([part(p + "self_attn.q_proj", rows=(q_heads * rank * d, q_heads * (rank + 1) * d)),
                        part(p + "self_attn.k_proj", rows=(kv * d, kv * d + d))])
        o = pack([part(p + "self_attn.o_proj", cols=(q_heads * rank * d, q_heads * (rank + 1) * d))])
        gate_up = pack([part(p + "mlp.gate_proj", rows=(d_off, d_off + d_width)),
                        part(p + "mlp.up_proj", rows=(d_off, d_off + d_width))])
        down = pack([part(p + "mlp.down_proj", cols=(d_off, d_off + d_width))])
        egu, edown = [], []
        for e in range(first, first + count):
            q = f"{p}experts.{e}."
            g = part(q + "gate_proj", rows=(e_off, e_off + ew))
            u = part(q + "up_proj", rows=(e_off, e_off + ew))
            egu.append(tuple(torch.cat([a, b]) for a, b in zip(g, u)))
            edown.append(part(q + "down_proj", cols=(e_off, e_off + ew)))
        norms = {}
        for key, name in (("input", "input_layernorm.weight"), ("post_attn", "post_attention_layernorm.weight"),
                          ("pre_ff", "pre_feedforward_layernorm.weight"),
                          ("pre_ff2", "pre_feedforward_layernorm_2.weight"),
                          ("post_ff1", "post_feedforward_layernorm_1.weight"),
                          ("post_ff2", "post_feedforward_layernorm_2.weight"),
                          ("post_ff", "post_feedforward_layernorm.weight"), ("q", "self_attn.q_norm.weight"),
                          ("k", "self_attn.k_norm.weight"), ("router_scale", "router.scale"),
                          ("expert_scale", "router.per_expert_scale"), ("scalar", "layer_scalar")):
            norms[key] = cpu(p + name).to(dev).contiguous()
        layers.append(Layer(sliding, qkv, o, gate_up, down, pack(egu, stack=True), pack(edown, stack=True),
                            cpu(p + "router.proj.weight").to(dev).contiguous(), norms))
    tied = CT_PREFIX + "embed_tokens.weight"
    shard = c.vocab // world

    def read_tied_shard():
        path, offset, size, dtype, shape = reader.where[tied]
        row_bytes = c.hidden * 2
        if dtype != "BF16" or tuple(shape) != (c.vocab, c.hidden) or size != c.vocab * row_bytes:
            raise ValueError("Gemma 4 local pipeline tied vocabulary bytes disagree with the checkpoint")
        value = reader.reader.read(path, offset + rank * shard * row_bytes, shard * row_bytes, dev)
        return value.view(torch.bfloat16).reshape(shard, c.hidden)

    embed = None
    if stage is None or stage.owns_input:
        embed = read_tied_shard() if shard_input_embedding else cpu(tied).to(dev).contiguous()
    head = norm = None
    if stage is None or stage.owns_output:
        norm = cpu(CT_PREFIX + "norm.weight").to(dev).contiguous()
        head = embed[rank * shard:(rank + 1) * shard] if stage is None else read_tied_shard()
    return RankWeights(c, rank, world, embed, head, norm, layers, d_width, first, count, ew, raw, stage,
                       sharded_input_embedding=shard_input_embedding)
