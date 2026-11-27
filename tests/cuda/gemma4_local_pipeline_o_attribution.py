"""Private layer-zero O attribution using one common, actual TP8 attention operand."""

from hashlib import sha256
import json
from math import isfinite, sqrt
import os
import re
from stat import S_ISREG
from struct import iter_unpack

from gemma4_local_pipeline_trace import Trace


HIDDEN = 2816
GROUP = 512
MAX_ROWS = 522
MAX_RECORD = 8192
HASH = re.compile(r"[a-f0-9]{64}")
TOTALS = ("tp8", "pp2-live", "pp2-paired", "pp2-wide")


def tensor_bytes(tensor):
    return memoryview(tensor.detach().cpu().contiguous().numpy()).cast("B")


def put(directory, name, data):
    with (directory / name).open("xb") as stream:
        stream.write(data)
    return sha256(data).hexdigest()


def take(directory, name, bound, *, size=None, digest=None):
    with os.fdopen(os.open(directory / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
        before = os.fstat(stream.fileno())
        if not S_ISREG(before.st_mode) or before.st_nlink != 1 or not 0 < before.st_size <= bound:
            raise ValueError(f"invalid O attribution extent: {name}")
        data = stream.read(bound + 1)
        after = os.fstat(stream.fileno())
    if (len(data) != before.st_size or (size is not None and len(data) != size)
            or (after.st_size, after.st_ctime_ns, after.st_mtime_ns)
            != (before.st_size, before.st_ctime_ns, before.st_mtime_ns)
            or (digest is not None and sha256(data).hexdigest() != digest)):
        raise ValueError(f"O attribution bytes changed: {name}")
    return data


def record(directory, name, value):
    data = (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()
    if len(data) > MAX_RECORD:
        raise ValueError("O attribution receipt exceeds its fixed extent")
    put(directory, name, data)


def read_stock(directory, frame, rank):
    leaf = f"tp8-{rank}-{frame.label}"
    row = json.loads(take(directory, leaf + ".json", MAX_RECORD))
    size = len(frame.tokens) * GROUP * (2 if frame.mode == "prompt" else 4)
    dtype = "torch.float16" if frame.mode == "prompt" else "torch.float32"
    if (set(row) != {"rank", "frame", "shape", "dtype", "attention", "weights", "partial", "total", "lanes"}
            or (row["rank"], row["frame"], row["shape"], row["dtype"]) != (
                rank, frame.label, [len(frame.tokens), GROUP], dtype)
            or row["lanes"] != (1 if frame.mode == "prompt" else 8)
            or len(row["weights"]) != 3
            or not all(HASH.fullmatch(value) for value in (
                row["attention"], row["partial"], row["total"], *row["weights"]))):
        raise ValueError(f"wrong original TP8 O producer: {leaf}")
    return row, take(directory, leaf + ".attention", MAX_ROWS * GROUP * 4, size=size, digest=row["attention"])


def weight_identity(packed):
    return [sha256(tensor_bytes(tensor)).hexdigest() for tensor in (packed.codes, packed.scales, packed.rowmul)]


def ordered_total(result, rows, lanes):
    """Use the real reduction buffer and the native tail's literal FP32 rank fold."""
    parts, actual = result
    if actual != lanes:
        raise ValueError("O attribution observed a different native reduce route")
    if lanes == 1:
        return parts.index_select(0, rows)
    selected = parts.index_select(1, rows)
    total = selected[0].clone()
    for rank in range(1, lanes):
        total.add_(selected[rank])
    return total


class OTrace(Trace):
    def __init__(self, target, path, output):
        super().__init__(target, path)
        self.output = output
        self.stock = target.stage is None
        if not self.stock and not target.stage.owns_input:
            raise ValueError("layer zero belongs to the PP2 input stage")

    def run(self, frame, inputs, layout, prompt, mode, residual):
        self.frame = frame
        self.observed = None
        if self.target.w.layers[0].sliding is not True or layout.rows != len(frame.tokens) or not 0 < layout.rows <= MAX_ROWS:
            raise ValueError("wrong layer-zero O attribution geometry")
        value, stages = super().run(frame, inputs, layout, prompt, mode, residual)
        if self.observed is None:
            raise ValueError("missing original layer-zero O projection")
        if not self.stock:
            self.replay(prompt)
        return value, stages

    def reduce(self, partial, name, prompt):
        layer_zero = name == "o_parts" and self.observed is None
        if layer_zero:
            self.capture_input(partial, prompt)
        result = super().reduce(partial, name, prompt)
        if layer_zero:
            role = "tp8" if self.stock else "pp2-live"
            self.observed["total"] = self.capture_total(role, result, prompt)
            self.observed["lanes"] = result[1]
            if self.target.rank == 0 and self.observed["total"] != self.site["o.total"][2]:
                raise ValueError("observed rank fold disagrees with the original layer trace")
            if self.stock:
                record(self.output, f"tp8-{self.target.rank}-{self.frame.label}.json", self.observed)
        return result

    def capture_input(self, partial, prompt):
        import torch

        rows = len(self.frame.tokens)
        width = GROUP if self.stock else 2 * GROUP
        dtype = torch.float16 if prompt else torch.float32
        packed = self.target.w.layers[0].o
        if ((packed.k, packed.n, partial.shape, partial.dtype) != (width, HIDDEN, (rows, HIDDEN), torch.float32)
                or not partial.is_contiguous()):
            raise ValueError("wrong original O projection geometry")
        attention = self.target._scratch["att", dtype][:rows * width].view(rows, width)
        if not attention.is_contiguous() or not bool(attention.isfinite().all()) or not bool(partial.isfinite().all()):
            raise ValueError("nonfinite or noncontiguous O operands")
        self.observed = {"rank": self.target.rank, "frame": self.frame.label,
                         "shape": [rows, width], "dtype": str(dtype),
                         "partial": sha256(tensor_bytes(partial)).hexdigest()}
        if self.stock:
            leaf = f"tp8-{self.target.rank}-{self.frame.label}"
            self.observed["attention"] = put(self.output, leaf + ".attention", tensor_bytes(attention))
            self.observed["weights"] = weight_identity(packed)
        else:
            self.observed["attention"] = [sha256(tensor_bytes(attention[:, start:start + GROUP])).hexdigest()
                                          for start in (0, GROUP)]

    def capture_total(self, role, result, prompt):
        lanes = 1 if prompt else self.target.world
        selected = ordered_total(result, self.rows, lanes)
        if selected.shape != (len(self.frame.scores), HIDDEN) or not bool(selected.isfinite().all()):
            raise ValueError("invalid native O total")
        data = tensor_bytes(selected)
        if self.target.rank == 0:
            return put(self.output, f"{role}-{self.frame.label}.total", data)
        return sha256(data).hexdigest()

    def project(self, activation, packed, prompt):
        import torch

        target = self.target
        rows = len(self.frame.tokens)
        out = torch.empty((rows, HIDDEN), device=target.device, dtype=torch.float32)
        if prompt:
            target._matmul_prompt(activation, packed, out)
        else:
            target._project(activation, rows, packed, HIDDEN, out, HIDDEN, False)
        if not bool(out.isfinite().all()):
            raise ValueError("nonfinite replay O partial")
        return out

    def replay(self, prompt):
        import torch
        from tensorfold.families.gemma4.sm70.weights import Packed

        target = self.target
        frame = self.frame
        packed = target.w.layers[0].o
        local_rank = target.rank
        dtype = torch.float16 if prompt else torch.float32
        rows = len(frame.tokens)
        panels, partials, shared = [], [], []
        for group in range(2):
            rank = 2 * local_rank + group
            stock, raw = read_stock(self.output, frame, rank)
            panel = torch.frombuffer(bytearray(raw), dtype=dtype).view(rows, GROUP).to(target.device)
            lo, hi = group * GROUP, (group + 1) * GROUP
            narrow = Packed(packed.codes[:, lo // 2:hi // 2].contiguous(),
                            packed.scales[:, lo // 16:hi // 16].contiguous(), packed.rowmul)
            if weight_identity(narrow) != stock["weights"]:
                raise ValueError("paired checkpoint O columns differ from the original TP8 slices")
            partial = self.project(panel, narrow, prompt)
            if sha256(tensor_bytes(partial)).hexdigest() != stock["partial"]:
                raise ValueError("shared-input narrow projection differs from original TP8")
            panels.append(panel)
            partials.append(partial)
            shared.append(stock["attention"])

        combined = self.project(torch.cat(panels, dim=1), packed, prompt)
        paired = partials[0].add_(partials[1])
        # The prompt collective overwrites its input, so fingerprint before it.
        values = {"pp2-paired": paired, "pp2-wide": combined}
        replay_partial = {name: sha256(tensor_bytes(partial)).hexdigest() for name, partial in values.items()}
        replay_total = {}
        for name, partial in values.items():
            replay_total[name] = self.capture_total(name, target._reduce(partial, "o_parts", prompt), prompt)
        result = self.observed | {"shared_attention": shared, "replayed_partials": replay_partial,
                                  "replayed_totals": replay_total}
        record(self.output, f"pp2-{local_rank}-{frame.label}.json", result)


def delta(left, right, scores):
    """Selected full hidden rows, with signed-zero differences preserved."""
    output = []
    rows = zip((entry[0] for entry in iter_unpack("<f", left)),
               (entry[0] for entry in iter_unpack("<f", right)), strict=True)
    for slot, position, token, following in scores:
        a = len(output) * HIDDEN * 4
        b = a + HIDDEN * 4
        errors = [abs(x - y) for x, y in (next(rows) for _ in range(HIDDEN))]
        if not all(isfinite(error) for error in errors):
            raise ValueError("sampled O totals must be finite")
        changed = sum(left[i:i + 4] != right[i:i + 4] for i in range(a, b, 4))
        output.append({"slot": slot, "position": position, "token": token, "target": following,
                       "different_words": changed, "max_abs": max(errors),
                       "l2_delta": sqrt(sum(value * value for value in errors))})
    if next(rows, None) is not None:
        raise ValueError("sampled O totals have extra rows")
    return output


def compare(output, workload):
    frames = []
    for frame in workload:
        stock = [read_stock(output, frame, rank)[0] for rank in range(8)]
        pp2 = [json.loads(take(output, f"pp2-{rank}-{frame.label}.json", MAX_RECORD)) for rank in range(4)]
        size = len(frame.scores) * HIDDEN * 4
        observed = [row["total"] for row in stock]
        if len(set(observed)) != 1:
            raise ValueError("TP8 ranks did not agree on the true O total")
        for rank, row in enumerate(pp2):
            if (set(row) != {"rank", "frame", "shape", "dtype", "partial", "attention", "total", "lanes",
                             "shared_attention", "replayed_partials", "replayed_totals"}
                    or (row["rank"], row["frame"], row["shape"], row["dtype"], row["lanes"]) != (
                        rank, frame.label, [len(frame.tokens), 2 * GROUP], stock[0]["dtype"],
                        1 if frame.mode == "prompt" else 4)
                    or row["shared_attention"] != [item["attention"] for item in stock[2 * rank:2 * rank + 2]]
                    or len(row["attention"]) != 2
                    or any(set(row[name]) != set(TOTALS[2:]) for name in ("replayed_partials", "replayed_totals"))
                    or not all(HASH.fullmatch(value) for value in (row["partial"], row["total"], *row["attention"],
                               *row["replayed_partials"].values(), *row["replayed_totals"].values()))):
                raise ValueError("invalid native PP2 O attribution receipt")
        digests = {"tp8": observed[0], "pp2-live": pp2[0]["total"], **pp2[0]["replayed_totals"]}
        if any({"pp2-live": row["total"], **row["replayed_totals"]}
               != {name: digests[name] for name in TOTALS[1:]} for row in pp2):
            raise ValueError("TP4 ranks disagreed on actual or replayed O totals")
        results = {name: take(output, f"{name}-{frame.label}.total", size, size=size, digest=digests[name])
                   for name in TOTALS}
        matches = [[real == shared for real, shared in zip(row["attention"], row["shared_attention"], strict=True)]
                   for row in pp2]
        if all(all(row) for row in matches) and results["pp2-live"] != results["pp2-wide"]:
            raise ValueError("wide O replay differs although the complete real input was shared")
        comparisons = {label: delta(results[left], results[right], frame.scores)
                       for label, left, right in (
                           ("projection_under_same_tp4", "pp2-wide", "pp2-paired"),
                           ("pairing_and_reduction", "pp2-paired", "tp8"),
                           ("shared_input_total", "pp2-wide", "tp8"),
                           ("observed_total", "pp2-live", "tp8"),
                       )}
        frames.append({"frame": frame.label, "rows": len(frame.tokens), "mode": frame.mode,
                       "native_lanes": [stock[0]["lanes"], pp2[0]["lanes"]],
                       "full_live_attention_matches_tp8_by_group": matches,
                       "total_sha256": digests, "deltas": comparisons})
    return {"schema": "gemma4.pp2.layer-zero-o-attribution.v1",
            "scope": "shared-input layer-zero O projection and reduction diagnostic",
            "common_input": "all original TP8 rank-local attention bytes",
            "decode_fold": "actual gathered FP32 lanes; device left fold in native tail rank order",
            "prompt_collective": "actual original NCCL communicator and full row extent",
            "frames": frames, "release_authorized": False}
