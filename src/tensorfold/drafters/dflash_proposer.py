"""Per-stream DFlash2 proposals over the stream's committed taps."""

from __future__ import annotations

import os
import time
from typing import Any, Sequence

import mlx.core as mx

from .dflash_attention import _dflash_attend, concat_updates
from .dflash_tree import best_first_tree

# TF_DRAFT_PROFILE=1: where the drafter's graph build (host time) goes, printed every 200 lattices
_DRAFT_PROFILE = os.environ.get("TF_DRAFT_PROFILE", "") == "1"
_DRAFT_STAGES: dict[str, dict[str, float]] = {}


class DFlashProposer:
    """A stream's drafter cache and the committed taps the drafter has not read yet."""

    name = "dflash2"

    def __init__(self, drafter: DFlashDrafter, *, sampling: Any = None) -> None:
        self.drafter = drafter
        # Couple draft draws to the target's position-keyed Gumbel noise.
        self.sampling = sampling
        self.cache = concat_updates(drafter.make_cache())
        self.context: mx.array | None = None   # taps the drafter has not read yet
        self.ready = False

    def absorb(self, taps: mx.array) -> None:
        if not self.ready:
            return
        # lazy: the drafter's next forward evaluates it (one host sync fewer per round)
        self.context = taps if self.context is None else mx.concatenate([self.context, taps], axis=1)

    def propose(self, context: Sequence[int], max_draft: int) -> list[int]:
        """A chain of up to ``max_draft`` drafts after ``context``'s pending token."""

        cap = int(max_draft)
        if not self.ready or self.context is None or cap <= 0:
            return []
        block = min(self.drafter.block_size, cap + 1)
        if block < 2:
            return []
        inputs = mx.array([[int(context[-1])] + [self.drafter.mask_id] * (block - 1)])
        if not hasattr(self.drafter.model, "candidate_selector"):
            # DFlash without a selector: each position's most likely token, over the draft vocabulary when it has one
            from .dflash_block import block_chain

            tokens = block_chain(self.drafter, inputs, self.context, self.cache)
        elif self.drafter._sub_head() is None and self.drafter._plain_sub_head() is not None:
            # Use the draft vocabulary and radix top-k when the head is not lane-tiled.
            hidden = self.drafter.model.hidden_states(inputs, self.context, self.cache, 1)
            selector = self.drafter.model.candidate_selector
            logits, vocab_ids = self.drafter.candidate_logits(hidden)
            from tensorfold.engine.topk import topk_rows

            cols, unary = topk_rows(logits[0], int(selector.top_k))
            candidates = (mx.take(vocab_ids, cols) if vocab_ids is not None else cols)[None]    # [1, P, k] token ids
            tokens = self._path(hidden, candidates, unary[None], inputs[:, 0], len(context))
        elif self.sampling is None:
            tokens, _, _ = self.drafter.model.propose(inputs, self.context, self.cache, 0.0, logits_start=1)
        else:
            model = self.drafter.model
            hidden = model.hidden_states(inputs, self.context, self.cache, 1)
            logits = model.compute_logits(hidden)
            k = int(model.candidate_selector.top_k)
            candidates = mx.argpartition(logits, -k, axis=-1)[..., -k:]
            tokens = self._path(hidden, candidates, mx.take_along_axis(logits, candidates, axis=-1), inputs[:, 0],
                                len(context))
        anchor = len(context) - 1           # the pending token's position
        extra = int(self.cache[0].offset) - anchor
        if extra > 0:
            self.drafter._trim(self.cache, extra)
        self.context = None
        return [int(t) for t in tokens[0].tolist()]

    def _path(self, hidden: mx.array, candidates: mx.array, unary: mx.array, anchor: mx.array,
              first_position: int) -> mx.array:
        """[1, positions] token ids: each step the argmax of unary + pairwise scores over ``candidates`` [1, P, k],
        with sampling divided by the temperature and coupled to the target's position-keyed Gumbel noise."""

        import numpy as np

        from tensorfold.engine.exact_sampling import uniform_rows

        selector = self.drafter.model.candidate_selector
        unary = unary.astype(mx.float32)
        projected = selector.hidden_projection(hidden)
        noise = None
        temperature = 1.0
        if self.sampling is not None:
            ids = np.array(candidates[0]).astype(np.int64)
            positions = first_position + np.arange(ids.shape[0])
            noise = mx.array((-np.log(-np.log(uniform_rows(self.sampling.seed, positions, ids)))).astype(np.float32))[None]
            temperature = max(float(self.sampling.temperature), 1e-6)
        predecessor = anchor
        path = []
        for position in range(int(hidden.shape[1])):
            edges = mx.sum(
                selector.predecessor_codebook(predecessor)[:, None]
                * projected[:, position, None]
                * selector.successor_codebook(candidates[:, position]),
                axis=-1,
            )
            scores = unary[:, position] + edges.astype(mx.float32)
            if noise is not None:
                scores = scores / temperature + noise[:, position]
            chosen = mx.argmax(scores, axis=-1)
            predecessor = mx.take_along_axis(candidates[:, position], chosen[:, None], axis=-1)[:, 0]
            path.append(predecessor)
        return mx.stack(path, axis=1)

    # -- draft trees ----------------------------------------------------------------------
    tree_block = 16          # positions drafted per tree (the head's own block is 8; more is allowed)
    tree_children = 4        # candidates expanded under each node
    # Node scores use log-softmax of (unary + tree_edge * pairwise [+ tree_noise * Gumbel]) / tree_tau.
    tree_tau = 1.5
    tree_edge = 0.6
    tree_noise = 0.7
    # Path scores of the last tree, in its pop order; None means no lattice.
    last_scores: list[float] | None = None
    # layers after which the drafter's graph so far is sent to the GPU while Python builds the rest
    async_layers: tuple[int, ...] = (0, 2)

    def _codebooks(self) -> tuple[Any, Any]:
        import numpy as np

        if getattr(self.drafter, "_codes", None) is None:
            selector = self.drafter.model.candidate_selector
            self.drafter._codes = (np.array(selector.predecessor_codebook.weight.astype(mx.float32)),
                                   np.array(selector.successor_codebook.weight.astype(mx.float32)))
        return self.drafter._codes

    def _start_tree(self, context: Sequence[int], max_nodes: int) -> tuple:
        """A tree up to its lattice's submission: ("done", tokens, parents) or the lattice in flight."""

        state = self._tree_prelude(context, max_nodes)
        if state[0] == "done":
            return state
        _, block, max_nodes = state
        return ("lattice", *self._lattice(context, block), max_nodes)       # on its way through the GPU

    def _tree_prelude(self, context: Sequence[int], max_nodes: int) -> tuple:
        """``_start_tree`` before its lattice: ("done", tokens, parents), or ("need", block, max_nodes)."""

        self.last_scores = None
        block = min(int(self.tree_block), int(max_nodes) + 1)
        if max_nodes <= 0 or not self.ready or self.context is None or block < 2:
            return ("done", [], [])
        return ("need", block, int(max_nodes))

    def _finish_tree(self, context: Sequence[int], state: tuple) -> tuple[list[int], list[int]]:
        """Wait for the tree's lattice, then the best-first search: tokens and parents (-1: the pending token)."""

        import numpy as np

        if state[0] == "done":
            return state[1], state[2]
        _, cands, unary, hproj, max_nodes = state
        mx.eval(cands, unary, hproj)
        anchor = len(context) - 1
        extra = int(self.cache[0].offset) - anchor
        if extra > 0:
            self.drafter._trim(self.cache, extra)
        self.context = None
        # Copy evaluated arrays before slicing to avoid another GPU round trip.
        cands_np = np.array(cands).astype(np.int64)
        unary_np = np.array(unary).astype(np.float64)
        hproj_np = np.array(hproj)[0].astype(np.float64)
        noise = None
        temp = 1.0
        if self.sampling is not None:
            from tensorfold.engine.exact_sampling import uniform_rows

            temp = max(float(self.sampling.temperature), 1e-6)
            unary_np = unary_np / temp
            noise = -np.log(-np.log(uniform_rows(self.sampling.seed, len(context) + np.arange(cands_np.shape[0]), cands_np)))
        pred_code, succ_code = self._codebooks()
        scores: list[float] = []
        tokens, parents = best_first_tree(cands_np, unary_np, hproj_np, noise, int(context[-1]), pred_code, succ_code,
                                          temperature=temp, edge=self.tree_edge, noise_weight=self.tree_noise,
                                          tau=self.tree_tau, children=self.tree_children, max_nodes=max_nodes,
                                          node_scores=scores)
        self.last_scores = scores
        return tokens, parents

    def _lattice(self, context: Sequence[int], block: int) -> tuple[mx.array, mx.array, mx.array]:
        """Queue candidate ids [D, K], logits [D, K], and projected hiddens [1, D, R], preserving vendor arithmetic."""

        from tensorfold.engine.topk import topk_rows

        model = self.drafter.model
        selector = model.candidate_selector
        prof = _DRAFT_PROFILE
        t0 = time.perf_counter() if prof else 0.0
        inputs = mx.array([[int(context[-1])] + [self.drafter.mask_id] * (block - 1)])
        h = model.embed_tokens(inputs) * model.embed_scale
        h_ctx = model.hidden_norm(model.fc(self.context))
        t1 = time.perf_counter() if prof else 0.0
        parts = self._compiled_parts()
        masks: dict = {}                            # one attention mask a lattice per layer kind (_dflash_attend)
        for i, (layer, cache) in enumerate(zip(model.layers, self.cache)):
            if parts is None:
                h = layer(h, h_ctx, model.rope, cache)
            else:                                   # DFlash2DecoderLayer.__call__, its fixed-shape parts compiled
                pre, post = parts[i]
                xn, kernel = pre(h)
                attended = _dflash_attend(layer.self_attn, xn, h_ctx, model.rope, cache, masks)
                h = post(h, attended, kernel)
            if i in self.async_layers:
                mx.async_eval(h)
        t2 = time.perf_counter() if prof else 0.0
        hidden = model.norm(h[:, 1:])
        logits, vocab_ids = self.drafter.candidate_logits(hidden)
        cands, unary = topk_rows(logits[0], int(selector.top_k))  # radix select
        if vocab_ids is not None:
            cands = mx.take(vocab_ids, cands)             # columns of the draft vocabulary -> token ids
        hproj = selector.hidden_projection(hidden).astype(mx.float32)
        mx.async_eval(cands, unary, hproj)
        if prof:
            t3 = time.perf_counter()
            acc = _DRAFT_STAGES.setdefault("lean", {})
            for key, value in (("context", t1 - t0), ("layers", t2 - t1), ("head+topk", t3 - t2)):
                acc[key] = acc.get(key, 0.0) + value * 1e3
            acc["n"] = acc.get("n", 0) + 1
            if acc["n"] % 200 == 0:
                print("[lanes] drafter build ms/round (lean attention): "
                      + ", ".join(f"{k} {v / acc['n']:.2f}" for k, v in acc.items() if k != "n"), flush=True)
        return cands, unary, hproj

    def _compiled_parts(self) -> list[Any] | None:
        """Compile fixed-shape block operations once per layer; growing-context attention stays outside."""

        drafter = self.drafter
        if getattr(drafter, "_parts", None) is None:
            layers = drafter.model.layers
            if not layers or not hasattr(layers[0], "attention_conv") or not hasattr(layers[0], "mlp_conv"):
                drafter._parts = False
            else:
                def make(layer: Any) -> tuple[Any, Any]:
                    def pre(x: mx.array) -> Any:
                        return layer.attention_conv.prepare(layer.input_layernorm(x))

                    def post(residual: mx.array, attn: mx.array, kernel: mx.array) -> mx.array:
                        x = residual + layer.attention_conv.finish(attn, kernel)
                        xn, k2 = layer.mlp_conv.prepare(layer.post_attention_layernorm(x))
                        return x + layer.mlp_conv.finish(layer.mlp(xn), k2)

                    return mx.compile(pre), mx.compile(post)

                drafter._parts = [make(layer) for layer in layers]
        return drafter._parts or None


# Import after the proposer class so either module can resolve the shared type.
from .dflash_drafter import DFlashDrafter


__all__ = ["DFlashProposer"]
