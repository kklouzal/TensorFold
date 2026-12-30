"""Qwen3-Reranker, one rank's part: a causal Qwen3 whose answer to "does the document meet the requirements?" is read
from the "yes" and "no" logits of the last token. Score = P(yes) of the two."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from . import arith as A


class Qwen3Reranker:
    def __init__(self, root, *, rank=0, world=1, reduce=None, device="cpu"):
        root = Path(root)
        c = json.loads((root / "config.json").read_text())
        if c.get("model_type") != "qwen3" or c.get("rope_scaling") or c.get("use_sliding_window") or c.get("attention_bias") \
                or c.get("hidden_act") != "silu" or not c.get("tie_word_embeddings"):
            raise ValueError(f"{root} is not a Qwen3 reranker this server knows")
        if world > 1 and reduce is None:
            raise ValueError("a reranker split over several GPUs needs their sum")
        answer = json.loads((root / "1_LogitScore" / "config.json").read_text())
        self.layers, self.hidden, self.head_dim = c["num_hidden_layers"], c["hidden_size"], c["head_dim"]
        self.context, self.theta, self.eps = c["max_position_embeddings"], float(c["rope_theta"]), c["rms_norm_eps"]
        self.reduce = reduce or (lambda partial: partial)
        self.split = split = A.HeadSplit.of(c["num_attention_heads"], c["num_key_value_heads"], rank, world)
        heads, groups = A.spread(split.heads, self.head_dim), A.spread(split.kv, self.head_dim)
        mlp = A.share(c["intermediate_size"], rank, world)
        w = A.Weights(root, device)
        self.blocks = []
        for i in range(self.layers):
            p = f"model.layers.{i}."
            self.blocks.append(dict(
                q=w.matrix(p + "self_attn.q_proj.weight", heads), k=w.matrix(p + "self_attn.k_proj.weight", groups),
                v=w.matrix(p + "self_attn.v_proj.weight", groups),
                o=w.matrix(p + "self_attn.o_proj.weight", columns=heads),
                gate=w.matrix(p + "mlp.gate_proj.weight", mlp), up=w.matrix(p + "mlp.up_proj.weight", mlp),
                down=w.matrix(p + "mlp.down_proj.weight", columns=mlp),
                q_norm=w.vector(p + "self_attn.q_norm.weight"), k_norm=w.vector(p + "self_attn.k_norm.weight"),
                input_norm=w.vector(p + "input_layernorm.weight"), mlp_norm=w.vector(p + "post_attention_layernorm.weight")))
        self.norm = w.vector("model.norm.weight")
        self.table = A.TokenTable(w.path, "model.embed_tokens.weight", device)
        self.answer = self.table.rows([answer["true_token_id"], answer["false_token_id"]])
        w.check_all_used("model.embed_tokens.")
        self.bytes = w.bytes + self.answer.numel() * 4

    def begin(self, ids, lengths) -> dict:
        """``ids`` [B, n], right-padded; ``lengths``: each prompt's tokens. Padding after a causal prompt changes nothing
        in it."""
        x = self.table.rows(ids)
        if x.ndim != 3 or len(lengths) != len(x) or not all(0 < n <= x.shape[1] <= self.context for n in lengths):
            raise ValueError("a rerank batch does not fit the model's context")
        cos, sin = A.rotary(torch.arange(x.shape[1], device=x.device), self.head_dim, self.theta)
        return dict(x=x, cos=cos, sin=sin, last=A.upload([n - 1 for n in lengths], x.device), next=0)

    def run(self, state: dict, stop: int) -> None:
        x, cos, sin = state["x"], state["cos"], state["sin"]
        shape = (*x.shape[:2], -1, self.head_dim)
        for b in self.blocks[state["next"]:stop]:
            h = A.rms_norm(x, b["input_norm"], self.eps)
            q = A.rotate(A.rms_norm(A.linear(h, b["q"]).view(shape), b["q_norm"], self.eps), cos, sin)
            k = A.rotate(A.rms_norm(A.linear(h, b["k"]).view(shape), b["k_norm"], self.eps), cos, sin)
            v = A.linear(h, b["v"]).view(shape)
            del h
            part = A.split_attention(self.split, q, k, v, scale=self.head_dim ** -0.5, causal=True)
            del q, k, v
            x.add_(self.reduce(A.linear(part, b["o"])))
            del part
            x.add_(self.reduce(A.by_rows(lambda rows: self._mlp(b, rows), x)))
        state["x"], state["next"] = x, max(state["next"], stop)

    def _mlp(self, b, x):
        """The rank's part of the MLP block's output."""
        h = A.rms_norm(x, b["mlp_norm"], self.eps)
        return A.linear(F.silu(A.linear(h, b["gate"])) * A.linear(h, b["up"]), b["down"])

    def finish(self, state: dict):
        """[B]: each prompt's P(yes)."""
        if state["next"] != self.layers:
            raise RuntimeError("the reranker's layers have not all run")
        x = state["x"]
        last = A.rms_norm(x[torch.arange(len(x), device=x.device), state["last"]], self.norm, self.eps)
        return (last @ self.answer.t()).softmax(-1)[:, 0]
