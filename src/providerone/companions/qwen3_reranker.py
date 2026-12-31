"""Qwen3-Reranker, one rank's part: a causal Qwen3 whose answer to "does the document meet the requirements?" is read
from the "yes" and "no" logits of the last token. Score = P(yes) of the two."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from . import arith as A
from . import fused
from .packed import POSITION, Batch


class Qwen3Reranker:
    causal = True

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
        self.reduce = reduce or (lambda part, dtype: part)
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

    def embed(self, ids):
        """[B, n, hidden]: the tokens' rows."""
        return self.table.rows(ids)

    def begin(self, batch: Batch) -> dict:
        if batch.table[POSITION].max() >= self.context:
            raise ValueError("a rerank batch does not fit the model's context")
        x = self.embed(batch.ids)
        return self.state(x, A.upload(batch.table, x.device), A.upload(batch.spans, x.device))

    def state(self, x, table, spans) -> dict:
        """Of a ``Batch``'s embedded tokens, table and spans; an empty span's score means nothing."""
        cos, sin = A.rotary(table[POSITION], self.head_dim, self.theta)
        return dict(x=x, cos=cos, sin=sin, table=table, last=(spans[1] - 1).clamp(min=0), next=0)

    def run(self, state: dict, stop: int) -> None:
        x, turn = state["x"], (state["cos"], state["sin"])
        for b in self.blocks[state["next"]:stop]:
            h = fused.norm(x, b["input_norm"], eps=self.eps, dtype=A.OPERANDS)
            q = fused.heads(A.linear(h, b["q"]), self.head_dim, A.OPERANDS, eps=self.eps, weight=b["q_norm"], turn=turn)
            k = fused.heads(A.linear(h, b["k"]), self.head_dim, A.OPERANDS, eps=self.eps, weight=b["k_norm"], turn=turn)
            v = fused.heads(A.linear(h, b["v"]), self.head_dim, A.OPERANDS)
            del h
            part = A.split_attention(self.split, q, k, v, scale=self.head_dim ** -0.5, causal=True, table=state["table"])
            del q, k, v
            x.add_(self.reduce(A.linear(part, b["o"]), A.OPERANDS))
            del part
            x.add_(self.reduce(A.by_rows(lambda rows: self._mlp(b, rows), x), A.OPERANDS))
        state["x"], state["next"] = x, max(state["next"], stop)

    def _mlp(self, b, x):
        """The rank's part of the MLP block's output."""
        h = fused.norm(x, b["mlp_norm"], eps=self.eps, dtype=A.OPERANDS)
        return A.linear(fused.gated(A.linear(h, b["gate"]), A.linear(h, b["up"]), A.OPERANDS, fused.SILU), b["down"])

    def finish(self, state: dict):
        """[B]: each prompt's P(yes)."""
        if state["next"] != self.layers:
            raise RuntimeError("the reranker's layers have not all run")
        last = A.rms_norm(state["x"].view(-1, self.hidden)[state["last"]], self.norm, self.eps)
        return (last @ self.answer.t()).softmax(-1)[:, 0]
