"""Same-input stage-0 attention output-B attribution for the native PP2 tape."""

from hashlib import file_digest


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_parts(shards, weights, layer, device):
    """Load the two original TP8 column shards paired on this TP4 rank."""
    from tensorfold.cuda.sm70 import ds41_dense as dense
    from tensorfold.families.deepseek_v4.cuda.staging import Staging
    from tensorfold.families.deepseek_v4.cuda.weights import Loader

    width = weights.geometry.o_lora
    projection = weights.layers[layer].wo_b
    scratch = projection.scratch
    loader_stage = Staging(buffers=1, open_fd=shards.duplicate_file)
    try:
        loader = Loader(shards, weights.rank, device, loader_stage, tp=weights.tp)
        start = 2 * weights.rank * width
        name = f"blk.{layer}.attn_output_b.weight"
        parts = tuple(dense.Group((loader.planes(name, cols=(start + i * width, width)),), scratch)
                      for i in range(2))
    except BaseException as primary:
        from tensorfold.cleanup import rollback

        rollback(loader_stage, primary, loader_stage.close)
    loader_stage.close()
    return parts


def capture(target, step, layer, parts, rows):
    """Run the untouched wide projection and observe the split projections on its input."""
    weight = target.w.layers[layer].wo_b
    width = target.g.o_lora
    linear = target._linear
    observed = []

    def observe(value, operator):
        output = linear(value, operator)
        if operator is weight:
            if observed or value.shape != (step.ids.numel(), 2 * width):
                raise ValueError("unexpected invocation or geometry of the TP4 output-B projection")
            kept_input = value.index_select(0, rows)
            kept_output = output.index_select(0, rows)
            cuts = tuple(linear(piece.contiguous(), group).index_select(0, rows)
                         for piece, group in zip(value.split(width, dim=1), parts, strict=True))
            observed.append((kept_input, kept_output, *cuts))
        return output

    target._linear = observe
    try:
        boundary = target.forward_stage(step)
    finally:
        del target._linear
    if len(observed) != 1:
        raise RuntimeError("native input stage did not execute the observed output-B projection")
    return boundary, observed[0]


def file_name(rank, layer, frame):
    return f"output-b-stage0-{rank}-layer-{layer}-{frame}.npz"


def save(path, observed):
    import numpy as np

    with path.open("xb") as stream:
        np.savez(stream, **{key: tensor.cpu().numpy() for key, tensor in zip(
            ("input", "wide", "left", "right"), observed, strict=True)})
    return _sha(path)


def _difference(a, b):
    import numpy as np

    delta = a.astype(np.float64) - b.astype(np.float64)
    different = int(np.count_nonzero(delta))
    return {"elements": int(delta.size), "different": different, "fraction_different": different / delta.size,
            "mean_abs": float(np.abs(delta).mean()), "max_abs": float(np.abs(delta).max()),
            "rms": float(np.sqrt(np.square(delta).mean()))}


def compare(out, workload, layer, ranks, *, arm):
    """Validate raw operands and summarize pair-wise and stage-wide cast effects."""
    import numpy as np

    result = []
    for index, frame in enumerate(workload):
        count = len(frame.probes)
        pair_receipts, wide, split = [], [], []
        for rank in range(4):
            receipt = ranks[rank][arm]["frames"][index]["output_b"]
            name = file_name(rank, layer, frame.label)
            if (receipt["path"] != name or receipt["probe_rows"] != [row for row, _ in frame.probes]
                    or (out / name).is_symlink() or _sha(out / name) != receipt["sha256"]):
                raise ValueError("output-B attribution operand identity changed")
            with np.load(out / name, allow_pickle=False) as raw:
                if set(raw.files) != {"input", "wide", "left", "right"}:
                    raise ValueError("wrong output-B attribution operand set")
                inputs, joined, left, right = (raw[key] for key in ("input", "wide", "left", "right"))
            if (inputs.shape != (count, 2048) or any(a.shape != (count, 5120) for a in (joined, left, right))
                    or any(a.dtype != np.float16 or not np.isfinite(a).all() for a in (inputs, joined, left, right))):
                raise ValueError("unexpected or nonfinite output-B attribution operands")
            upcast = left.astype(np.float64) + right.astype(np.float64)
            pair_receipts.append({"rank": rank, "original_groups": [2 * rank, 2 * rank + 1],
                                  "wide_vs_split_sum": _difference(joined, upcast), **receipt})
            wide.append(joined.astype(np.float64))
            split.append(upcast)
        for rank, record in enumerate(ranks):
            if any("output_b" in value["frames"][index] for name, value in record.items()
                   if name in ("tp8", "pp2", "pp2-agreed") and (name != arm or rank >= 4)):
                raise ValueError("only the instrumented input stage may record output-B operands")
        # FP64 sums of eight finite FP16 inputs are exact. This isolates local
        # projection grouping from the separate effects of collective order.
        wide_total, split_total = sum(wide), sum(split)
        wide_half, split_half = wide_total.astype(np.float16), split_total.astype(np.float16)
        if not np.isfinite(wide_half).all() or not np.isfinite(split_half).all():
            raise ValueError("output-B attribution sum is outside FP16 range")
        bits_different = wide_half.view(np.uint16) != split_half.view(np.uint16)
        probes = [{"row": row, "forced_token": token,
                   "stage_wide_vs_split_sum": _difference(wide_total[i], split_total[i]),
                   "stage_wide_vs_split_fp16": _difference(wide_half[i], split_half[i]),
                   "stage_fp16_bits_different": int(np.count_nonzero(bits_different[i]))}
                  for i, (row, token) in enumerate(frame.probes)]
        result.append({"frame": frame.label, "rank_pairs": pair_receipts,
                       "stage_wide_vs_split_sum": _difference(wide_total, split_total),
                       "stage_wide_vs_split_fp16": _difference(wide_half, split_half),
                       "stage_fp16_bits_different": int(np.count_nonzero(bits_different)), "probes": probes})
    return {"layer": layer, "arm": arm, "scope": "same stage-0 operands and exact offline sum of each projection layout",
            "frames": result}
