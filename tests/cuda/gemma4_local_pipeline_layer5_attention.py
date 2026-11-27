"""One real same-operand H4 versus two H2 attention calls, outside graph capture."""

from hashlib import sha256


LAYER, SLOT, FIRST_POS, POSITION, ROWS, D = 5, 2, 517, 519, 6, 512
CONTEXT_EXTENT, PHYSICAL_ROWS, FMT = 262400, 768, 11
TOKEN, FOLLOWING = 956, 236764
H4_PLAN = (256, 1025, 80)
H2_PLAN = (64, 4100, 160)


def require(test, error):
    if not test:
        raise ValueError(error)


def capture_frame(frame, layout):
    """Join the actual packed layout to the original two runs of six tape tokens."""
    require((frame.label, frame.mode, frame.width, frame.slots, frame.starts, frame.graph) ==
            ("packed-tail", "decode", ROWS, (1, SLOT), (522, FIRST_POS), True),
            "wrong frozen packed-tail frame")
    require((layout.count, layout.n, layout.rows, tuple(layout.slots), tuple(layout.positions)) ==
            (2, ROWS, 2 * ROWS, frame.slots, frame.starts), "wrong live packed-tail layout")
    require(tuple(layout.ids32.tolist()) == frame.tokens, "uploaded packed-tail tokens changed")
    index = ROWS + POSITION - FIRST_POS
    require(frame.scores[index] == (SLOT, POSITION, TOKEN, FOLLOWING)
            and frame.tokens[index] == TOKEN, "wrong frozen tl-06 query")
    return frame.tokens[ROWS:]


class PackedAttentionReplay:
    """Borrow one unchanged local format-11 plane and own the selected eager Q/output."""

    def __init__(self, target, directory, tensor_bytes, write_json):
        require(target.rank == 0 and target.world == 4 and target.stage.owns_input
                and target.w.expert_first == 0 and target.w.expert_count == 64 and target.w.expert_width == 352
                and len(target.w.layers) == 15 and not target.w.layers[LAYER].sliding
                and target.pool.fmt == FMT and target.context == 262144 and target.alloc == CONTEXT_EXTENT,
                "layer-five probe requires physical rank zero of ETP2 TP4 stage zero")
        self.target = target
        self.directory = directory
        self.tensor_bytes = tensor_bytes
        self.write_json = write_json
        self.native = target.ext
        self.layer_bank = target._layer_index[LAYER]
        self.call = None

    def __getattr__(self, name):
        return getattr(self.native, name)

    def first_eager(self, body, frame, layout):
        observed = False

        def invoke():
            nonlocal observed
            if observed:
                return body()
            import torch

            require(not torch.cuda.is_current_stream_capturing(), "observer requires the original eager invocation")
            observed = True
            self.tokens = capture_frame(frame, layout)
            self.layout = layout
            self.target.ext = self
            try:
                result = body()
            finally:
                self.target.ext = self.native
                self.layout = None
            require(self.call is not None, "missing real selected layer-five attention invocation")
            return result

        return invoke

    def digest(self, tensor):
        return sha256(self.tensor_bytes(tensor)).hexdigest()

    def attn(self, q, heads, width, kt, vt, pt, seg, tiles, small, slots, window, noncausal, scale,
             chunks, splits, po, pm, pl, out, fmt):
        import torch

        pool, bank = self.target.pool, self.layer_bank
        if kt.data_ptr() != pool.fk_tab[bank].data_ptr():
            return self.native.attn(q, heads, width, kt, vt, pt, seg, tiles, small, slots, window, noncausal, scale,
                                    chunks, splits, po, pm, pl, out, fmt)
        require(self.call is None and not torch.cuda.is_current_stream_capturing()
                and (heads, width, tiles, small, slots, window, noncausal, scale, chunks, splits, fmt) ==
                (4, D, 4, False, CONTEXT_EXTENT, 0, 0, 1.0, H4_PLAN[1], H4_PLAN[2], FMT)
                and pt is None and vt.data_ptr() == pool.fv_tab[bank].data_ptr()
                and seg.data_ptr() == self.layout.seg(4).data_ptr(),
                "wrong actual native H4 consumer")
        require(seg.tolist() == [[1, SLOT, 0, 0], [522, FIRST_POS, 0, 0], [ROWS, ROWS, 0, 0],
                                 [0, ROWS, 0, 0], [0, 0, 1, 1], [0, 16, 0, 16]],
                "actual packed H4 segment descriptors changed")
        require(q.dtype == torch.float16 and q.shape == (2 * ROWS, 4, D) and q.is_contiguous()
                and out.dtype == torch.float32 and out.shape == (2 * ROWS, 4 * D)
                and out.is_contiguous() and pm.shape == pl.shape == (H4_PLAN[2], 64)
                and pm.dtype == pl.dtype == torch.float32, "wrong native Q, output or split storage")
        k, v = pool.full[SLOT][bank].unbind(0)
        require(pool.capacity[SLOT] == PHYSICAL_ROWS and k.shape == v.shape == (PHYSICAL_ROWS, 272)
                and k.dtype == v.dtype == torch.uint8 and k.is_contiguous() and v.is_contiguous()
                and k.data_ptr() % 16 == v.data_ptr() % 16 == 0 and k.data_ptr() != v.data_ptr()
                and int(kt[SLOT]) == k.data_ptr() and int(vt[SLOT]) == v.data_ptr(),
                "native pointer tables disagree with the retained Q4 planes")
        self.native.attn(q, heads, width, kt, vt, pt, seg, tiles, small, slots, window, noncausal, scale,
                         chunks, splits, po, pm, pl, out, fmt)
        self.call = {"k": k, "v": v, "kt": kt, "vt": vt,
                     "cache_digests": (self.digest(k), self.digest(v)),
                     "q": q[ROWS:].clone(), "out": out[ROWS:].view(ROWS, 4, D).clone(),
                     "pm": pm[:, 32:].clone(), "pl": pl[:, 32:].clone()}

    def replay(self):
        import torch

        from tensorfold.families.gemma4.sm70.target import Layout

        call = self.call
        require(call is not None and not torch.cuda.is_current_stream_capturing(),
                "replay needs the complete earlier stock frames")
        k, v, kt, vt = (call[key] for key in ("k", "v", "kt", "vt"))
        # The packed stock graph rewrites its own six rows on the same stream.
        # Require its complete allocated slot bytes to match the earlier eager
        # consumer before borrowing those same planes for any replay.
        def cache_unchanged():
            require((self.digest(k), self.digest(v)) == call["cache_digests"]
                    and int(kt[SLOT]) == k.data_ptr() and int(vt[SLOT]) == v.data_ptr(),
                    "selected native Q4 cache changed between capture and replay")
        cache_unchanged()
        layout = Layout(self.target.device, ROWS, 1, (2, 4))
        layout.stage([SLOT], [FIRST_POS], self.tokens)
        layout.upload()

        def attention(q, heads, plan):
            ac, chunks, splits = plan
            tiles = layout.tiles[heads]
            require((64 if layout.small[heads] else 256) == ac
                    and chunks == CONTEXT_EXTENT // ac
                    and splits == min(chunks, -(-160 // tiles))
                    and -(-(FIRST_POS + ROWS) // ac) * ac <= PHYSICAL_ROWS,
                    "replay split plan or visited cache extent disagrees with native layout")
            split_rows = (splits, tiles * 16)
            po = torch.empty((*split_rows, D), dtype=torch.float32, device=q.device)
            pm = torch.empty(split_rows, dtype=torch.float32, device=q.device)
            pl = torch.empty_like(pm)
            out = torch.empty((ROWS, heads, D), dtype=torch.float32, device=q.device)
            self.native.attn(q, heads, D, kt, vt, None, layout.seg(heads), tiles, layout.small[heads],
                             CONTEXT_EXTENT, 0, 0, 1.0, chunks, splits, po, pm, pl, out, FMT)
            # This untimed probe owns Q, split scratch and output through
            # completion, even when the caller retains only the result.
            torch.cuda.current_stream(q.device).synchronize()
            return out, pm, pl

        def same(actual, expected):
            return torch.equal(actual.view(torch.int32), expected.view(torch.int32))

        h4, pm, pl = attention(call["q"], 4, H4_PLAN)
        require(same(h4, call["out"]) and same(pm, call["pm"]) and same(pl, call["pl"]),
                "isolated H4 replay did not reproduce actual native output and split normalizers")
        h2 = torch.cat([attention(call["q"][:, start:start + 2].contiguous(), 2, H2_PLAN)[0]
                        for start in (0, 2)], dim=1)
        cache_unchanged()
        require(all(bool(torch.isfinite(value).all()) for value in (call["q"], h4, h2)),
                "nonfinite captured or replayed attention")
        payloads = {}
        for key, tensor in (("q", call["q"]), ("k", k), ("v", v), ("h4", h4), ("h2", h2),
                            ("h4_pm", pm), ("h4_pl", pl)):
            name = f"layer5-etp2-{key}.bin"
            raw = self.tensor_bytes(tensor)
            with (self.directory / name).open("xb") as stream:
                stream.write(raw)
            payloads[key] = {"path": name, "sha256": sha256(raw).hexdigest(), "bytes": raw.nbytes}
        row = POSITION - FIRST_POS
        self.write_json(self.directory / "layer5-etp2-attention.json", {
            "scope": "same rank-local layer-five Q4 operands; original H4 versus two existing H2 plans",
            "rank": 0, "etp": 2, "layer": LAYER, "tape": "tl-06", "slot": SLOT, "position": POSITION,
            "token": TOKEN, "following_token": FOLLOWING, "rows": ROWS, "logical_extent": CONTEXT_EXTENT,
            "physical_cache_rows": PHYSICAL_ROWS, "h4_ac_chunks_splits": list(H4_PLAN),
            "h2_ac_chunks_splits": list(H2_PLAN), "stock_h4_output_and_normalizers_exact": True,
            "cache_regions_exact_after_replay": True, "payloads": payloads,
            "p519_changed_fp32_words_per_head": (h4[row].view(torch.int32) != h2[row].view(torch.int32)).sum(1).tolist(),
            "p519_max_abs_per_head": (h4[row].double() - h2[row].double()).abs().amax(1).tolist(),
        })
