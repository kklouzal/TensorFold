"""Private same-tape TP8/TP4 observations. Called only for the traced eager pass."""

from hashlib import sha256
import json
from math import prod


# Order matches the data dependencies within each original layer. The sums
# are copied native totals, or FP32 left folds of the tail's gathered lanes.
LEADER = ("residual.in", "norm.in", "o.total", "residual.attn", "route.ids",
          "route.weights", "dense.total", "routed.total", "residual.out")
SITES = ("residual.in", "norm.in", "q", "k", "v", "attention", *LEADER[2:])
# 16 selected rows, up to 30 layers, and all FP32 observations even for leaders.
MAX_RANK_BYTES = 48 << 20


class Trace:
    def __init__(self, target, path):
        self.target = target
        self.path = path
        self.offset = 0

    def __enter__(self):
        self.stream = self.path.open("xb")
        return self

    def __exit__(self, _type, error, _traceback):
        try:
            self.stream.close()
        except OSError as cleanup:
            if error is None:
                raise
            error.add_note(f"layer trace close failed: {cleanup}")

    def store(self, name, value):
        selected = value.detach().index_select(0, self.rows).cpu().float()
        self.write_selected(name, selected)

    def qkv_prep(self, projection, *args):
        # The sliding TP4 path makes two ordered calls on disjoint projection
        # slices. Keep their actual wire order and separate full-attention K.
        self.projections.append(projection)
        return self.original_ext.qkv_prep(projection, *args)

    def attn_tail(self, *args):
        result = self.original_ext.attn_tail(*args)
        if self.target.rank == 0:
            self.store("residual.attn", args[4])
        return result

    def __getattr__(self, name):
        return getattr(self.original_ext, name)

    def reduce(self, partial, name, prompt):
        result = self.original_reduce(partial, name, prompt)
        if self.target.rank == 0:
            value, world = result
            if world == 1:
                total = value.index_select(0, self.rows).cpu()
            else:
                # Observation only, never supplied to a CUDA operation. The
                # native parts4 fold starts at rank 0 and adds in FP32 order.
                gathered = value.index_select(1, self.rows).cpu()
                total = gathered[0].clone()
                for lane in gathered[1:]:
                    total.add_(lane)
            if name == "o_parts":
                self.write_selected("o.total", total)
            elif name == "red_parts":
                self.write_selected("dense.total", total[:, 0])
                self.write_selected("routed.total", total[:, 1])
            else:
                raise ValueError(f"unexpected target reduction: {name}")
            self.lanes[name] = world
        return result

    def write_selected(self, name, selected):
        import torch

        if (name in self.site or selected.ndim != 2 or selected.shape[0] != len(self.rows)
                or selected.dtype != torch.float32 or not torch.isfinite(selected).all()):
            raise ValueError(f"invalid selected reduction rows: {name}")
        raw = memoryview(selected.contiguous().numpy()).cast("B")
        if self.offset + raw.nbytes > MAX_RANK_BYTES:
            raise ValueError("PP2 rank trace exceeded its predetermined byte bound")
        self.site[name] = [self.offset, list(selected.shape), sha256(raw).hexdigest()]
        self.stream.write(raw)
        self.offset += raw.nbytes

    def run(self, frame, inputs, layout, prompt, mode, residual):
        import torch

        target = self.target
        segments = {slot: (index, start) for index, (slot, start) in enumerate(zip(frame.slots, frame.starts, strict=True))}
        row_numbers = [segments[slot][0] * frame.width + pos - segments[slot][1] for slot, pos, _, _ in frame.scores]
        if not all(0 <= row < layout.rows for row in row_numbers):
            raise ValueError("frozen score position is outside its submitted row layout")
        self.rows = torch.tensor(row_numbers, device=target.device, dtype=torch.long)
        actual = [value.index_select(0, self.rows).tolist()
                  for value in (layout.row_slot, layout.row_pos, layout.ids32)]
        if list(zip(*actual, strict=True)) != [row[:3] for row in frame.scores]:
            raise ValueError("staged CUDA layout disagrees with the frozen score positions")
        boundary = target.stage is not None and target.stage.owns_input
        state = target.begin(inputs, layout, prompt=prompt, logits="none" if boundary else mode, residual=residual)
        stages = []
        # Instance-private probes are removed before the original graph warm-up
        # and capture. Advancing one original layer at a time is a supported
        # Target operation. No new logits math or cache writes are introduced.
        self.original_ext, self.original_reduce = target.ext, target._reduce
        target.ext, target._reduce = self, self.reduce
        try:
            for i, layer in enumerate(target.w.layers):
                self.site, self.lanes, self.projections = {}, {}, []
                if target.rank == 0:
                    self.store("residual.in", state["h"])
                    self.store("norm.in", state["x"])
                target.layers(state, i + 1)
                if len(self.projections) != (2 if layer.sliding and target.stage is not None else 1):
                    raise ValueError("native QKV group count changed")
                for group, tensor in enumerate(self.projections):
                    self.store(f"qkv.{group}", tensor)
                self.store("attention", target._scratch["att", state["xdt"]][:layout.rows * layer.o.k]
                           .view(layout.rows, layer.o.k))
                if target.rank == 0:
                    for name, scratch, dtype in (("route.ids", "route_ids", torch.int32),
                                                  ("route.weights", "route_w", torch.float32)):
                        num = layout.rows * target.c.top_k
                        self.store(name, target._scratch[scratch, dtype][:num].view(layout.rows, target.c.top_k))
                    self.store("residual.out", state["h"])
                    if i + 1 == len(target.w.layers) and not boundary:
                        self.store("head.in", state["x"])
                heads = 2 if layer.sliding or target.stage is None else 4
                stages.append({"sliding": layer.sliding, "d": target.c.head_dim if layer.sliding
                               else target.c.global_head_dim, "sites": self.site, "reduction_lanes": self.lanes,
                               "attention_layout": {"q_heads": heads, "tiles": layout.tiles[heads],
                                                    "small": layout.small[heads]}})
        finally:
            target.ext = self.original_ext
            del target._reduce
        result = target.boundary(state) if boundary else target.end(state)
        return result[0], stages


def compare(output, workload):
    """Compare global rows and corresponding local head partitions without remapping tokens."""
    import torch

    records = [json.loads((output / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    images = {}
    for rank, row in enumerate(records):
        for role in ("tp8", "pp2"):
            info = row[role]
            path = output / f"{role}-{rank}.layer-trace.f32"
            expected = info["trace_bytes"]
            if (not 0 < expected <= MAX_RANK_BYTES or path.is_symlink() or path.stat().st_size != expected
                    or expected % 4):
                raise ValueError("native layer trace file has invalid extent")
            images[role, rank] = torch.from_file(str(path), size=expected // 4, dtype=torch.float32)

    def tensor(role, rank, frame_idx, layer, site, rows, width):
        view = images[role, rank]
        layers = records[rank][role]["frames"][frame_idx]["layer_trace"]
        origin = 15 * (rank // 4) if role == "pp2" else 0
        index = layer - origin
        if not 0 <= index < len(layers):
            raise ValueError("trace does not own the requested original layer")
        offset, shape, expected = layers[index]["sites"][site]
        start, elements = offset // 4, prod(shape)
        if (not 0 <= offset < view.numel() * 4 or offset % 4
                or shape != [rows, width] or start + elements > view.numel()):
            raise ValueError("trace operand disagrees with its native row/head geometry")
        data = view[start:start + elements].view(shape)
        if sha256(memoryview(data.numpy()).cast("B")).hexdigest() != expected or not data.isfinite().all():
            raise ValueError("trace operand bytes changed")
        return data

    def diff(a, b):
        delta = (a.double() - b.double()).abs()
        l2 = a.double().square().sum(1).sqrt()
        return [{"different_words": different, "max_abs": max_abs,
                 "l2_delta": norm, "reference_l2": ref}
                for different, max_abs, norm, ref in zip(
                    (a.view(torch.int32) != b.view(torch.int32)).sum(1).tolist(),
                    delta.amax(1).tolist(), delta.square().sum(1).sqrt().tolist(), l2.tolist(), strict=True)]

    output_frames = []
    for idx, frame in enumerate(workload):
        n = len(frame.scores)
        sites = [[{} for _ in range(30)] for _ in range(n)]
        paths = []
        for role, before, after in (("tp8", 0, 0), ("pp2", 0, 4)):
            published = tensor(role, before, idx, 14, "residual.out", n, 2816)
            received = tensor(role, after, idx, 15, "residual.in", n, 2816)
            if not torch.equal(published.view(torch.int32), received.view(torch.int32)):
                raise ValueError("residual changed between layers 14 and 15 on the same tape")
        for layer in range(30):
            leader = 4 * (layer // 15)
            stock = records[0]["tp8"]["frames"][idx]["layer_trace"][layer]
            candidate = records[leader]["pp2"]["frames"][idx]["layer_trace"][layer % 15]
            paths.append({role: {"attention": row["attention_layout"], "reduction_lanes": row["reduction_lanes"]}
                          for role, row in (("tp8", stock), ("pp2", candidate))})
            slide, d = stock["sliding"], stock["d"]
            if (candidate["sliding"], candidate["d"]) != (slide, d) or d not in (256, 512):
                raise ValueError("native attention layer classes disagree")

            def local(role, rank, site, width):
                return tensor(role, rank, idx, layer, site, n, width)

            def attach(site, values):
                for row, value in enumerate(values):
                    sites[row][layer].setdefault(site, []).append(value)

            for lane in range(4):
                lo, hi = 2 * lane, 2 * lane + 1
                tp4 = leader + lane
                q0 = local("tp8", lo, "qkv.0", (4 if slide else 3) * d)
                q1 = local("tp8", hi, "qkv.0", (4 if slide else 3) * d)
                if not slide:
                    merged = local("pp2", tp4, "qkv.0", 5 * d)
                for i, pair in enumerate((q0, q1)):
                    if slide:
                        peer = local("pp2", tp4, f"qkv.{i}", 4 * d)
                        attach("q", diff(pair[:, :2 * d], peer[:, :2 * d]))
                        attach("k", diff(pair[:, 2 * d:3 * d], peer[:, 2 * d:3 * d]))
                        attach("v", diff(pair[:, 3 * d:], peer[:, 3 * d:]))
                    else:
                        # The one physical K projection is replicated in both TP8 ranks.
                        attach("q", diff(pair[:, :2 * d], merged[:, 2 * i * d:2 * (i + 1) * d]))
                        attach("k", diff(pair[:, 2 * d:], merged[:, 4 * d:]))
                merged = local("pp2", tp4, "attention", 4 * d)
                for i, rank in enumerate((lo, hi)):
                    attach("attention", diff(local("tp8", rank, "attention", 2 * d),
                                             merged[:, 2 * i * d:2 * (i + 1) * d]))
            for name in (*LEADER, *(("head.in",) if layer == 29 else ())):
                width = stock["sites"][name][1][1]
                attach(name, diff(local("tp8", 0, name, width), local("pp2", leader, name, width)))
        output_rows = []
        for (slot, pos, token, following), row in zip(frame.scores, sites, strict=True):
            first = next(((layer, site) for layer, group in enumerate(row)
                          for site in (*SITES, "head.in")
                          if any(part["different_words"] for part in group.get(site, ()))), None)
            output_rows.append({"frame": frame.label, "slot": slot, "position": pos, "token": token,
                                "target": following, "first_raw_mismatch": first, "layers": row})
        output_frames.append({"frame": frame.label, "paths": paths, "selected_rows": output_rows})
    return output_frames
