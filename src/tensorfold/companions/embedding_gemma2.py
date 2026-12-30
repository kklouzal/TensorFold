"""EmbeddingGemma 2, one rank's part: the bidirectional text model and the image and audio encoders in front of it.

An input is one row of token ids whose image, video-frame and audio placeholders take the encoders' features. Its vector
is the mean of all output rows, projected to 768 dimensions and normalized."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from . import arith as A
from . import fused


def _check(config: dict, expected: dict, what: str) -> None:
    wrong = {k: config.get(k) for k, v in expected.items() if config.get(k) != v}
    if wrong:
        raise ValueError(f"unsupported EmbeddingGemma 2 {what} settings: {wrong}")


class TextModel:
    def __init__(self, c: dict, w: A.Weights, rank: int, world: int, reduce):
        _check(c, dict(model_type="embedding_gemma2_text", hidden_activation="gelu_pytorch_tanh", attention_bias=False), "text")
        self.layers, self.hidden, self.eps = c["num_hidden_layers"], c["hidden_size"], c["rms_norm_eps"]
        self.reduce, self.window = reduce, c["sliding_window"]
        self.dimensions = c["embedding_dim"]
        self.gate_width = c["hidden_size_per_layer_input"]
        mlp = A.share(c["intermediate_size"], rank, world)
        self.blocks = []
        root = "language_model."
        own_config = {int(layer): values for layer, values in (c.get("per_layer_config") or {}).items()}   # "05" or "5"
        for i in range(self.layers):
            p = f"{root}layers.{i}."
            own = {"head_dim": c["head_dim"], "num_key_value_heads": c["num_key_value_heads"],
                   **own_config.get(i, {})}
            kind, dim = c["layer_types"][i], own["head_dim"]
            split = A.HeadSplit.of(c["num_attention_heads"], own["num_key_value_heads"], rank, world)
            heads, groups = A.spread(split.heads, dim), A.spread(split.kv, dim)
            gates = range(i * self.gate_width, (i + 1) * self.gate_width)
            rope = c["rope_parameters"][kind]
            if rope["rope_type"] != "default" or kind not in ("full_attention", "sliding_attention"):
                raise ValueError(f"unsupported EmbeddingGemma 2 layer {i}: {kind}, {rope}")
            self.blocks.append(dict(
                split=split, dim=dim, theta=float(rope["rope_theta"]), window=self.window if kind == "sliding_attention" else None,
                q=w.matrix(p + "self_attn.q_proj.weight", heads), k=w.matrix(p + "self_attn.k_proj.weight", groups),
                v=w.matrix(p + "self_attn.v_proj.weight", groups),
                o=w.matrix(p + "self_attn.o_proj.weight", columns=heads),
                gate=w.matrix(p + "mlp.gate_proj.weight", mlp), up=w.matrix(p + "mlp.up_proj.weight", mlp),
                down=w.matrix(p + "mlp.down_proj.weight", columns=mlp),
                # Whole on every rank: another sum over the ranks costs more time than this small block.
                ple=w.matrix(root + "ple.per_layer_model_projection.weight", gates),
                ple_gate=w.matrix(p + "ple_block.per_layer_input_gate.weight"),
                ple_out=w.matrix(p + "ple_block.per_layer_projection.weight"),
                scalar=w.number(p + "layer_scalar"),
                norms={n: w.vector(f"{p}{n}.weight") for n in (
                    "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
                    "ple_block.post_per_layer_input_norm", "self_attn.q_norm", "self_attn.k_norm")}))
        self.ple_norm = w.vector(root + "ple.per_layer_projection_norm.weight")
        self.norm = w.vector(root + "norm.weight")
        self.projection = w.matrix(root + "embedding_projection.weight")
        self.table = A.TokenTable(w.path, root + "embed_tokens.weight", w.device)
        w.used.add(root + "embed_tokens.weight")

    def embed(self, ids):
        """[B, n, hidden]: the tokens' rows."""
        return self.table.rows(ids).mul_(self.hidden ** 0.5)

    def begin(self, ids, lengths, media=()) -> dict:
        """``ids`` [B, n], right-padded. ``media``: (batch row, first position, features [m, hidden]), the placeholders'
        rows."""
        embedded = self.embed(ids)
        if embedded.ndim != 3 or len(lengths) != len(embedded) or not all(0 < n <= embedded.shape[1] for n in lengths):
            raise ValueError("an embedding batch's lengths do not match its rows")
        for row, first, features in media:
            embedded[row, first:first + len(features)] = features
        # Without padding, attention needs no lengths.
        return self.state(embedded, A.upload(lengths, embedded.device), padded=min(lengths) < embedded.shape[1])

    def state(self, embedded, counts, padded=True) -> dict:
        positions = torch.arange(embedded.shape[1], device=embedded.device)
        ropes = {key: A.rotary(positions, *key) for key in {(b["dim"], b["theta"]) for b in self.blocks}}
        return dict(x=embedded, embedded=embedded.to(A.OPERANDS), ropes=ropes, lengths=counts if padded else None, counts=counts,
                    next=0)

    def run(self, state: dict, stop: int) -> None:
        x, embedded = state["x"], state["embedded"]
        for b in self.blocks[state["next"]:stop]:
            norms, eps, turn = b["norms"], self.eps, state["ropes"][b["dim"], b["theta"]]
            h = fused.norm(x, norms["input_layernorm"], eps=eps, dtype=A.OPERANDS)
            q = fused.heads(A.linear(h, b["q"]), b["dim"], A.OPERANDS, eps=eps, weight=norms["self_attn.q_norm"], turn=turn)
            k = fused.heads(A.linear(h, b["k"]), b["dim"], A.OPERANDS, eps=eps, weight=norms["self_attn.k_norm"], turn=turn)
            v = fused.heads(A.linear(h, b["v"]), b["dim"], A.OPERANDS, eps=eps)
            part = A.split_attention(b["split"], q, k, v, window=b["window"], lengths=state["lengths"])
            x = fused.norm(self.reduce(A.linear(part, b["o"])), norms["post_attention_layernorm"], eps=eps, add=x)
            h = fused.norm(x, norms["pre_feedforward_layernorm"], eps=eps, dtype=A.OPERANDS)
            h = fused.gated(A.linear(h, b["gate"]), A.linear(h, b["up"]), A.OPERANDS)
            x = fused.norm(self.reduce(A.linear(h, b["down"])), norms["post_feedforward_layernorm"], eps=eps, add=x)
            gate = fused.norm(A.linear(embedded, b["ple"]), self.ple_norm, eps=eps, scale=self.hidden ** -0.5)
            h = A.linear(fused.gated(A.linear(x, b["ple_gate"]), gate, A.OPERANDS), b["ple_out"])
            x = fused.norm(h, norms["ple_block.post_per_layer_input_norm"], eps=eps, add=x, after=b["scalar"])
        state["x"], state["next"] = x, max(state["next"], stop)

    def finish(self, state: dict):
        """[B, dimensions]: each input's normalized vector."""
        if state["next"] != self.layers:
            raise RuntimeError("the embedding model's layers have not all run")
        x = A.rms_norm(state["x"], self.norm, self.eps)
        counts = state["counts"][:, None]
        if state["lengths"] is not None:
            x = x * (torch.arange(x.shape[1], device=x.device) < counts)[..., None]
        return F.normalize(A.linear(x.sum(1) / counts, self.projection), dim=-1)


class ImageEncoder:
    """The Gemma 4 vision tower at EmbeddingGemma 2's size. One image or video frame at a time, of at most ``rows``
    placeholder rows."""

    def __init__(self, c: dict, w: A.Weights, rank: int, world: int, reduce, rows: int):
        _check(c, dict(model_type="gemma4_vision", hidden_activation="gelu_pytorch_tanh", attention_bias=False,
                       use_clipped_linears=False, standardize=False), "image")
        self.layers, self.hidden, self.eps = c["num_hidden_layers"], c["hidden_size"], c["rms_norm_eps"]
        self.dim, self.pool, self.reduce = c["head_dim"], c["pooling_kernel_size"], reduce
        self.pixels = 3 * c["patch_size"] ** 2
        self.theta = float(c["rope_parameters"]["rope_theta"])
        self.split = split = A.HeadSplit.of(c["num_attention_heads"], c["num_key_value_heads"], rank, world)
        heads, groups = A.spread(split.heads, self.dim), A.spread(split.kv, self.dim)
        mlp = A.share(c["intermediate_size"], rank, world)
        self.blocks = []
        for i in range(self.layers):
            p = f"vision_tower.encoder.layers.{i}."
            self.blocks.append(dict(
                q=w.matrix(p + "self_attn.q_proj.linear.weight", heads), k=w.matrix(p + "self_attn.k_proj.linear.weight", groups),
                v=w.matrix(p + "self_attn.v_proj.linear.weight", groups),
                o=w.matrix(p + "self_attn.o_proj.linear.weight", columns=heads),
                gate=w.matrix(p + "mlp.gate_proj.linear.weight", mlp), up=w.matrix(p + "mlp.up_proj.linear.weight", mlp),
                down=w.matrix(p + "mlp.down_proj.linear.weight", columns=mlp),
                norms={n: w.vector(f"{p}{n}.weight") for n in (
                    "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
                    "self_attn.q_norm", "self_attn.k_norm")}))
        self.patch = w.matrix("vision_tower.patch_embedder.input_proj.weight")
        # The longest side a frame of ``rows`` can have; kept in the checkpoint's BF16 and widened where it is read.
        self.position = w.table("vision_tower.patch_embedder.position_embedding_table", rows * self.pool)
        self.projection = w.matrix("embed_vision.embedding_projection.weight")

    def begin(self, pixels, width: int, height: int) -> dict:
        """``pixels`` [width x height, 3 x patch^2] in 0..1, patches in reading order; both sides multiples of the pooling
        side."""
        if tuple(pixels.shape) != (width * height, self.pixels) or width % self.pool or height % self.pool \
                or not 0 < max(width, height) <= self.position.shape[1]:
            raise ValueError(f"{tuple(pixels.shape)} pixels for a grid of {width} x {height} patches")
        index = torch.arange(width * height, device=self.patch.device)
        column, row = index % width, index // width
        x = A.linear(2 * (pixels.float() - 0.5), self.patch) + self.position[0, column].float() + self.position[1, row].float()
        half = self.dim // 2
        # The first half of a head turns with the column, the second with the row.
        ropes = [torch.cat(pair, -1) for pair in zip(*(A.rotary(axis, half, self.theta) for axis in (column, row)))]
        return dict(x=x[None], ropes=ropes, width=width, height=height, next=0)

    def run(self, state: dict, stop: int) -> None:
        x, eps, turn = state["x"], self.eps, dict(turn=state["ropes"], axes=2)
        for b in self.blocks[state["next"]:stop]:
            norms = b["norms"]
            h = fused.norm(x, norms["input_layernorm"], eps=eps, dtype=A.OPERANDS)
            q = fused.heads(A.linear(h, b["q"]), self.dim, A.OPERANDS, eps=eps, weight=norms["self_attn.q_norm"], **turn)
            k = fused.heads(A.linear(h, b["k"]), self.dim, A.OPERANDS, eps=eps, weight=norms["self_attn.k_norm"], **turn)
            v = fused.heads(A.linear(h, b["v"]), self.dim, A.OPERANDS, eps=eps)
            part = A.split_attention(self.split, q, k, v)
            x = fused.norm(self.reduce(A.linear(part, b["o"])), norms["post_attention_layernorm"], eps=eps, add=x)
            h = fused.norm(x, norms["pre_feedforward_layernorm"], eps=eps, dtype=A.OPERANDS)
            h = fused.gated(A.linear(h, b["gate"]), A.linear(h, b["up"]), A.OPERANDS)
            x = fused.norm(self.reduce(A.linear(h, b["down"])), norms["post_feedforward_layernorm"], eps=eps, add=x)
        state["x"], state["next"] = x, max(state["next"], stop)

    def finish(self, state: dict):
        """[width x height / pool^2, text hidden]: the placeholders' rows."""
        if state["next"] != self.layers:
            raise RuntimeError("the image encoder's layers have not all run")
        k, width, height = self.pool, state["width"], state["height"]
        x = state["x"].view(height // k, k, width // k, k, self.hidden).mean((1, 3)).view(-1, self.hidden)
        return A.linear(A.rms_norm(x * self.hidden ** 0.5, None, self.eps), self.projection)


class AudioEncoder:
    """The Gemma 4 audio encoder (a conformer) on one segment of at most 30 s."""

    def __init__(self, c: dict, w: A.Weights, rank: int, world: int, reduce):
        _check(c, dict(model_type="gemma4_audio", hidden_act="silu", use_clipped_linears=True, attention_context_right=0), "audio")
        self.layers, self.hidden, self.eps = c["num_hidden_layers"], c["hidden_size"], c["rms_norm_eps"]
        self.heads, self.reduce = c["num_attention_heads"], reduce
        if self.heads % world:
            raise ValueError(f"the audio encoder's {self.heads} heads do not split over {world} GPUs")
        self.dim, self.cap, self.clip = self.hidden // self.heads, c["attention_logit_cap"], c["gradient_clipping"]
        self.chunk, self.past = c["attention_chunk_size"], c["attention_context_left"] - 1
        self.context, self.residual = self.chunk + self.past, c["residual_weight"]
        self.kernel = c["conv_kernel_size"]
        self.query_scale = self.dim ** -0.5 / math.log(2)
        self.key_scale = math.log(1 + math.e) / math.log(2)
        own = A.share(self.hidden, rank, world)
        wide = A.share(4 * self.hidden, rank, world)
        self.own = own

        def clipped(name, rows=None, columns=None):
            limits = [w.number(f"{name}.{n}") for n in ("input_min", "input_max", "output_min", "output_max")]
            return w.matrix(name + ".linear.weight", rows, columns), limits

        self.blocks = []
        for i in range(self.layers):
            p = f"audio_tower.layers.{i}."
            start, limits = clipped(p + "lconv1d.linear_start", own)
            gate = w.matrix(p + "lconv1d.linear_start.linear.weight", range(self.hidden + own.start, self.hidden + own.stop))
            block = dict(
                q=clipped(p + "self_attn.q_proj", own), k=clipped(p + "self_attn.k_proj", own),
                v=clipped(p + "self_attn.v_proj", own), post=clipped(p + "self_attn.post", columns=own),
                relative=w.matrix(p + "self_attn.relative_k_proj.weight", own),
                query_scale=self.query_scale * F.softplus(w.vector(p + "self_attn.per_dim_scale")),
                start=(torch.cat((start, gate)), limits), end=clipped(p + "lconv1d.linear_end", columns=own),
                depthwise=w.vector(p + "lconv1d.depthwise_conv1d.weight")[own.start:own.stop].clone(),
                conv_norm=w.vector(p + "lconv1d.conv_norm.weight")[own.start:own.stop].clone(),
                norms={n: w.vector(f"{p}{n}.weight") for n in (
                    "feed_forward1.pre_layer_norm", "feed_forward1.post_layer_norm", "feed_forward2.pre_layer_norm",
                    "feed_forward2.post_layer_norm", "lconv1d.pre_layer_norm", "norm_pre_attn", "norm_post_attn", "norm_out")})
            for n in ("feed_forward1", "feed_forward2"):
                block[n] = clipped(f"{p}{n}.ffw_layer_1", wide), clipped(f"{p}{n}.ffw_layer_2", columns=wide)
            self.blocks.append(block)
        p = "audio_tower.subsample_conv_projection."
        self.convolutions = [(w.vector(f"{p}layer{i}.conv.weight"), w.vector(f"{p}layer{i}.norm.weight")) for i in (0, 1)]
        self.input = w.matrix(p + "input_proj_linear.weight")
        self.output, self.output_bias = w.matrix("audio_tower.output_proj.weight"), w.vector("audio_tower.output_proj.bias")
        self.projection = w.matrix("embed_audio.embedding_projection.weight")

    @staticmethod
    def rows(frames: int) -> int:
        """Placeholder rows of a segment of ``frames`` mel frames: two convolutions of stride 2."""
        return ((frames + 1) // 2 + 1) // 2

    def begin(self, mel) -> dict:
        """``mel`` [frames, 128]: the segment's valid frames."""
        x = mel.float()[None, None]
        for weight, norm in self.convolutions:
            x = F.conv2d(x, weight, stride=2, padding=1)
            x = F.relu(F.layer_norm(x.permute(0, 2, 3, 1), norm.shape, norm, None, self.eps)).permute(0, 3, 1, 2)
        n = x.shape[2]
        x = A.linear(x.permute(0, 2, 3, 1).reshape(n, -1), self.input)
        back = torch.arange(self.context // 2, -1, -1, device=x.device)
        count = self.hidden // 2
        scales = torch.exp(torch.arange(count, device=x.device) * -(math.log(10000.0) / max(count - 1, 1)))
        angles = back[:, None] * scales
        blocks = -(-n // self.chunk)
        rows = torch.arange(blocks * self.chunk, device=x.device).view(blocks, self.chunk, 1)
        keys = torch.arange(self.context, device=x.device) + torch.arange(blocks, device=x.device)[:, None] * self.chunk - self.past
        distance = rows - keys[:, None]                      # [blocks, chunk, context]
        blocked = (distance < 0) | (distance >= self.past) | (keys[:, None] < 0) | (keys[:, None] >= n)
        return dict(x=x, encoding=torch.cat((angles.sin(), angles.cos()), -1), blocked=blocked, next=0)

    def _clipped(self, x, part, whole=False):
        """A linear of the checkpoint's input and output limits; ``whole``: the ranks' parts are summed first."""
        weight, (low, high, least, most) = part
        y = A.linear(x.clamp(low, high), weight)
        return (self.reduce(y) if whole else y).clamp(least, most)

    def _bounded(self, x):
        return x.clamp(-self.clip, self.clip)

    def _feed_forward(self, x, b, name):
        first, second = b[name]
        h = A.rms_norm(self._bounded(x), b["norms"][name + ".pre_layer_norm"])
        h = self._clipped(F.silu(self._clipped(h, first)), second, whole=True)
        return x + self.residual * A.rms_norm(self._bounded(h), b["norms"][name + ".post_layer_norm"])

    def _attention(self, x, b, state):
        n, blocked = len(x), state["blocked"]
        blocks, heads = len(blocked), len(self.own) // self.dim

        def split(part):
            return self._clipped(x, part).view(n, heads, self.dim)

        def windows(rows):
            rows = F.pad(rows, (0, 0, 0, 0, self.past, blocks * self.chunk - n))
            return rows.unfold(0, self.context, self.chunk).permute(1, 0, 3, 2)          # [heads, blocks, context, dim]

        q = split(b["q"]) * b["query_scale"]
        q = F.pad(q, (0, 0, 0, 0, 0, blocks * self.chunk - n)).view(blocks, self.chunk, heads, self.dim).permute(2, 0, 1, 3)
        k, v = windows(split(b["k"]) * self.key_scale), windows(split(b["v"]))
        flat = lambda t: t.reshape(heads * blocks, -1, t.shape[-1])
        scores = A.product(flat(q), flat(k).transpose(1, 2)).view(heads, blocks, self.chunk, self.context)
        relative = A.linear(state["encoding"], b["relative"]).view(-1, heads, self.dim).permute(1, 2, 0)
        shift = A.product(q.reshape(heads, -1, self.dim), relative).view(heads, blocks, self.chunk, -1)
        shift = F.pad(shift, (0, self.context + 1 - shift.shape[-1])).view(heads, blocks, -1)
        scores = scores + shift[..., :self.chunk * self.context].view(heads, blocks, self.chunk, self.context)
        scores = ((scores / self.cap).tanh() * self.cap).masked_fill(blocked, -1e9)
        weights = scores.softmax(-1) * fused.WEIGHT_SCALE
        out = A.product(flat(weights), flat(v)) / fused.WEIGHT_SCALE
        out = out.view(heads, blocks * self.chunk, self.dim)[:, :n].transpose(0, 1).reshape(n, -1)
        return self._clipped(out, b["post"], whole=True)

    def _convolution(self, x, b):
        h = self._clipped(A.rms_norm(x, b["norms"]["lconv1d.pre_layer_norm"], self.eps), b["start"])
        h = F.glu(h, dim=-1)
        h = F.conv1d(F.pad(h.t(), (self.kernel - 1, 0))[None], b["depthwise"], groups=h.shape[1])[0].t()
        h = self._bounded(h)
        # The norm runs over all channels, of which this rank has its own.
        square = self.reduce(h.square().sum(-1, keepdim=True)) / self.hidden
        h = F.silu(h * (square + self.eps).rsqrt() * b["conv_norm"])
        return x + self._clipped(h, b["end"], whole=True)

    def run(self, state: dict, stop: int) -> None:
        x = state["x"]
        for b in self.blocks[state["next"]:stop]:
            norms = b["norms"]
            x = self._feed_forward(x, b, "feed_forward1")
            h = self._attention(A.rms_norm(self._bounded(x), norms["norm_pre_attn"]), b, state)
            x = x + A.rms_norm(self._bounded(h), norms["norm_post_attn"])
            x = self._feed_forward(self._convolution(x, b), b, "feed_forward2")
            x = A.rms_norm(self._bounded(x), norms["norm_out"])
        state["x"], state["next"] = x, max(state["next"], stop)

    def finish(self, state: dict):
        """[rows, text hidden]: the placeholders' rows."""
        if state["next"] != self.layers:
            raise RuntimeError("the audio encoder's layers have not all run")
        x = A.linear(state["x"], self.output) + self.output_bias
        return A.linear(A.rms_norm(x, None, self.eps), self.projection)


class EmbeddingGemma2:
    """All three parts of one rank. Each has ``begin``, ``run(state, layer)`` and ``finish``."""

    def __init__(self, root, *, rank=0, world=1, reduce=None, device="cpu", image_rows=1120):
        root = Path(root)
        c = json.loads((root / "config.json").read_text())
        _check(c, dict(model_type="embedding_gemma2"), "model")
        pooling = json.loads((root / "1_Pooling" / "config.json").read_text())
        _check(pooling, dict(pooling_mode="mean", include_prompt=True), "pooling")
        if world > 1 and reduce is None:
            raise ValueError("an embedding model split over several GPUs needs their sum")
        reduce = reduce or (lambda partial: partial)
        w = A.Weights(root, device)
        self.config = c
        self.text = TextModel(c["text_config"], w, rank, world, reduce)
        self.image = ImageEncoder(c["vision_config"], w, rank, world, reduce, image_rows)
        self.audio = AudioEncoder(c["audio_config"], w, rank, world, reduce)
        w.check_all_used()
        self.bytes = w.bytes
