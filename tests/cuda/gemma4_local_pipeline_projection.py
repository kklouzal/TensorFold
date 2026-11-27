"""Compare one- and two-group layer-zero prompt projections on the original operands."""

from contextlib import contextmanager
from hashlib import sha256
import json


PROMPT_ROWS = {"prompt-0": 39, "prompt-1": 522, "prompt-2": 517}
HEAD_GROUP_WIDTH = 1024
HIDDEN = 2816


def fingerprint(tensor):
    import torch

    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": sha256(raw).hexdigest()}


def panel(packed, index):
    from tensorfold.families.gemma4.sm70.weights import Packed

    columns = slice(index * HEAD_GROUP_WIDTH, (index + 1) * HEAD_GROUP_WIDTH)
    return Packed(packed.codes[columns], packed.scales[columns], packed.rowmul[columns])


@contextmanager
def observe(target, path, frame, rank, stage):
    """Inspect the traced prefill only; the ordinary eager and captured runs never enter this hook."""
    if frame not in PROMPT_ROWS or not (stage is None and rank in (0, 1) or stage is not None and rank == 0):
        yield
        return

    import torch

    layer = target.w.layers[0]
    packed = layer.qkv
    rows = PROMPT_ROWS[frame]
    groups = 1 if stage is None else 2
    if not layer.sliding or packed.n != groups * HEAD_GROUP_WIDTH or packed.k != HIDDEN:
        raise ValueError("the authentic layer-zero QKV grouping changed")
    if "_matmul_prompt" in vars(target):
        raise ValueError("projection replay needs the original target method")

    original = target._matmul_prompt
    recorded = None

    def capture(x16, weights, out=None):
        nonlocal recorded
        result = original(x16, weights, out)
        if weights is not packed:
            return result
        if recorded is not None or tuple(x16.shape) != (rows, HIDDEN) or x16.dtype != torch.float16:
            raise ValueError("expected one layer-zero projection over the frozen FP16 rows")
        if tuple(result.shape) != (rows, packed.n) or result.dtype != torch.float32:
            raise ValueError("unexpected layer-zero projection geometry")

        recorded = {"input": fingerprint(x16), "groups": []}
        for index in range(groups):
            part = panel(packed, index)
            columns = slice(index * HEAD_GROUP_WIDTH, (index + 1) * HEAD_GROUP_WIDTH)
            observed = result[:, columns]
            entry = {"weights": [fingerprint(value) for value in (part.codes, part.scales, part.rowmul)],
                     "ordinary": fingerprint(observed)}
            if groups == 2:
                # The original method borrows only dequant scratch and returns a fresh result without out.
                # Replaying it here cannot overwrite the caller's packed projection for QKV preparation.
                narrow = original(x16, part)
                entry["narrow"] = fingerprint(narrow)
                entry["narrow_changed_words"] = (observed.contiguous().view(torch.int32)
                                                 != narrow.view(torch.int32)).count_nonzero().item()
                entry["narrow_max_abs_delta"] = (observed - narrow).abs().max().item()
            recorded["groups"].append(entry)
        return result

    target._matmul_prompt = capture
    try:
        yield
    finally:
        del target._matmul_prompt
    if recorded is None:
        raise ValueError("layer-zero prompt projection was not observed")
    role = "tp8" if stage is None else "pp2"
    with (path / f"projection-{role}-{rank}-{frame}.json").open("x") as stream:
        json.dump(recorded, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")


def compare(path):
    """Join each PP2 group to the same logical rows on its two original TP8 ranks."""
    def read(role, rank, frame):
        return json.loads((path / f"projection-{role}-{rank}-{frame}.json").read_bytes())

    frames = []
    for frame in PROMPT_ROWS:
        candidate = read("pp2", 0, frame)
        base = [read("tp8", rank, frame) for rank in (0, 1)]
        if len(candidate["groups"]) != 2 or any(len(row["groups"]) != 1 for row in base):
            raise ValueError("wrong geometry in the joined projection receipts")
        groups = []
        for rank, (reference, actual) in enumerate(zip(base, candidate["groups"], strict=True)):
            stock = reference["groups"][0]
            groups.append({"reference_rank": rank, "group": rank, "input_equal": reference["input"] == candidate["input"],
                           "weight_panels_equal": stock["weights"] == actual["weights"],
                           "wide_matches_tp8": stock["ordinary"] == actual["ordinary"],
                           "narrow_matches_tp8": stock["ordinary"] == actual["narrow"],
                           "narrow_changed_words": actual["narrow_changed_words"],
                           "narrow_max_abs_delta": actual["narrow_max_abs_delta"]})
        frames.append({"frame": frame, "rows": PROMPT_ROWS[frame], "groups": groups})
    return {"schema": "gemma4.pp2.layer0-projection-replay.v1", "frames": frames}
