"""Private same-operand replay for the two observed Gemma layer-zero head pairs."""
from hashlib import file_digest, sha256
import json
from math import prod
import os
from pathlib import Path
from stat import S_ISREG

GROUPS = (0, 1)  # TP8 ranks 0/1 map to TP4 rank 0 groups 0/1 in stage 0.
DECODE = ("ordinary-c1", "packed-tail")
D, HEADS, SLOTS = 256, 2, 3
BYTE_LIMIT = 32 << 20


def group_lanes(stage, rank):
    if rank == 0 and stage is not None and stage.owns_input:
        return GROUPS
    if stage is None and rank in GROUPS:
        return (rank,)
    return ()


def raw_tensor(tensor, dtype):
    # The selected native shapes are fixed. This copies immediately before the
    # caller can advance a layer, reuse Q/attention scratch or overwrite a slot.
    return memoryview(tensor.detach().to(device="cpu", dtype=dtype).contiguous().numpy()).cast("B")


class KVTrace:
    def __init__(self, target, directory):
        self.target = target
        self.directory = directory
        self.pairs = group_lanes(target.stage, target.rank)
        self.role = "pp2" if target.stage is not None else "tp8"
        self.offset = 0

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def __getattr__(self, name):
        return getattr(self.native, name)

    def write(self, lane, name, value):
        path = self.directory / f"layer0-{self.role}-{lane}-{self.frame.label}-{name}.bin"
        raw = raw_tensor(value, value.dtype)
        if self.offset + raw.nbytes > BYTE_LIMIT:
            raise ValueError("layer-zero native operand traces exceeded their byte budget")
        with path.open("xb") as stream:
            stream.write(raw)
        self.offset += raw.nbytes
        return {"name": path.name, "sha256": sha256(raw).hexdigest(), "bytes": raw.nbytes}

    def attn(self, q, heads, d, kt, vt, pt, seg, tiles, small, ring, window, noncausal, scale,
             chunks, splits, po, pm, pl, out, fmt):
        pool = self.target.pool
        group = len(self.receipts)
        if (group >= len(self.pairs) or (heads, d, small, fmt, noncausal, scale) != (HEADS, D, True, 0, 0, 1.0)
                or (ring, window) != (self.target.ring, self.target.c.window)
                or (kt.data_ptr(), vt.data_ptr(), pt.data_ptr()) != (
                    pool.sk_tab[group].data_ptr(), pool.sv_tab[group].data_ptr(), pool.sp_tab[group].data_ptr())):
            raise ValueError("the actual layer-zero consumer did not use its selected H2 ring binding")
        self.native.attn(q, heads, d, kt, vt, pt, seg, tiles, small, ring, window, noncausal, scale,
                         chunks, splits, po, pm, pl, out, fmt)
        slot = self.slot_index
        lane = self.pairs[group]
        fields = {"q": q, "k": pool.ring_k[group].index_select(0, slot),
                  "v": pool.ring_v[group].index_select(0, slot), "p": pool.ring_p[group].index_select(0, slot),
                  "seg": seg, "attention": out}
        for name in ("q", "k", "v", "attention"):
            if not fields[name].isfinite().all():
                raise ValueError(f"nonfinite layer-zero actual {name}")
        self.receipts.append({"lane": lane, "ring": ring, "window": window,
                              "geometry": [tiles, small, chunks, splits],
                              "fields": {name: self.write(lane, name, value) for name, value in fields.items()}})

    def run(self, frame, inputs, layout, prompt, mode, residual):
        import torch

        target = self.target
        boundary = target.stage is not None and target.stage.owns_input
        state = target.begin(inputs, layout, prompt=prompt, logits="none" if boundary else mode, residual=residual)
        self.receipts = []
        if self.pairs and frame.label in DECODE:
            if not target.w.layers[0].sliding or tuple(layout.slots) != frame.slots:
                raise ValueError("layer-zero replay must use the original sliding slots")
            self.frame = frame
            self.slot_index = torch.tensor(frame.slots, dtype=torch.long, device=target.device)
            self.native, target.ext = target.ext, self
            try:
                target.layers(state, 1)
            finally:
                target.ext = self.native
            if len(self.receipts) != len(self.pairs):
                raise ValueError("layer-zero tracing missed one of the physical head groups")
        target.layers(state, len(target.w.layers))
        value = target.boundary(state) if boundary else target.end(state)
        return value[0], self.receipts


def capture_operand(path, length, digest):
    if type(length) is not int or not 0 < length <= BYTE_LIMIT:
        raise ValueError("invalid native operand extent")

    def opener(name, flags):
        return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    with open(path, "rb", buffering=0, opener=opener) as stream:
        status = os.fstat(stream.fileno())
        if not S_ISREG(status.st_mode) or status.st_size != length:
            raise ValueError("invalid native operand file")
        owned = bytearray(length)
        with memoryview(owned) as view:
            at = 0
            while at < length:
                count = stream.readinto(view[at:])
                if not count:
                    raise ValueError("native operand was truncated during capture")
                at += count
        if stream.read(1):
            raise ValueError("native operand grew during capture")
    if sha256(owned).hexdigest() != digest:
        raise ValueError("native replay operand file disagrees with its receipt")
    return owned


def _load(directory, role, lane, frame, receipt):
    import torch

    ring, window = receipt["ring"], receipt["window"]
    if (receipt["lane"], ring, window) != (lane, 2048, 1024):
        raise ValueError("unexpected original layer-zero ring configuration")
    count = len(frame.slots)
    rows, tiles, chunks = count * frame.width, count, ring // 64
    if receipt["geometry"] != [tiles, True, chunks, chunks]:
        raise ValueError("original layer-zero small attention partition changed")
    shapes = {"q": ((rows, HEADS, D), torch.float16), "k": ((count, ring, D), torch.float16),
              "v": ((count, ring, D), torch.float16), "p": ((count, ring), torch.int32),
              "seg": ((6, count), torch.int32), "attention": ((rows, HEADS * D), torch.float32)}
    fields = receipt["fields"]
    if fields.keys() != shapes.keys():
        raise ValueError("unexpected original native field roster")
    values = {}
    for name, (shape, dtype) in shapes.items():
        path = directory / f"layer0-{role}-{lane}-{frame.label}-{name}.bin"
        size = prod(shape)
        expect = size * (2 if dtype == torch.float16 else 4)
        if path.name != fields[name]["name"] or fields[name]["bytes"] != expect:
            raise ValueError("invalid native operand file receipt")
        owned = capture_operand(path, expect, fields[name]["sha256"])
        # frombuffer retains this private bytearray through the tensor storage.
        # The digest and the replay consume the same bytes, with no file alias.
        values[name] = torch.frombuffer(owned, dtype=dtype, count=size).reshape(shape)
    expected = torch.full_like(values["p"], -1)
    for index, start in enumerate(frame.starts):
        expected[index, :start + frame.width] = torch.arange(start + frame.width, dtype=torch.int32)
    if not torch.equal(values["p"], expected):
        raise ValueError("actual cached slot tags are inconsistent with the frozen tape positions")
    return values


def replay(directory, workload):
    import torch
    from tensorfold.families.gemma4.sm70.target import Layout, extension

    torch.cuda.set_device(0)
    native = extension()
    device = torch.device("cuda:0")
    ranks = [json.loads((directory / f"rank-{rank}.json").read_bytes()) for rank in GROUPS]
    module = Path(native.__file__).resolve(strict=True)
    with module.open("rb") as stream:
        provider = {"file": module.name, "sha256": file_digest(stream, "sha256").hexdigest()}
    if any((row[role]["native_file"], row[role]["native_sha256"]) != (provider["file"], provider["sha256"])
           for row in ranks for role in ("tp8", "pp2")):
        raise ValueError("same-device replay mapped a different native attention provider")
    inode = module.stat().st_ino
    if not any(line.endswith(" " + str(module)) and "x" in line.split()[1] and int(line.split()[4]) == inode
               for line in Path("/proc/self/maps").read_text().splitlines()):
        raise ValueError("replay attention kernel image is not mapped executable")

    def equal(a, b):
        dtype = torch.int16 if a.dtype == torch.float16 else torch.int32
        return torch.equal(a.view(dtype), b.view(dtype))

    def stats(a, b):
        dtype = torch.int16 if a.dtype == torch.float16 else torch.int32
        return {"different_words": (a.view(dtype) != b.view(dtype)).sum().item(),
                "max_abs": (a.float() - b.float()).abs().max().item()}

    results, originals = [], {}
    with torch.inference_mode():
        for index, frame in enumerate(workload):
            if frame.label not in DECODE:
                continue
            layout = Layout(device, frame.width, len(frame.slots), heads=(HEADS,))
            layout.stage(frame.slots, frame.starts, frame.tokens)
            layout.upload()
            seg = layout.seg(HEADS)
            pp = ranks[0]["pp2"]["frames"][index]["layer0_kv"]
            if len(pp) != 2:
                raise ValueError("expected both native PP2 head groups")
            captured_attention = []
            for lane in GROUPS:
                [tp] = ranks[lane]["tp8"]["frames"][index]["layer0_kv"]
                stock = _load(directory, "tp8", lane, frame, tp)
                candidate = _load(directory, "pp2", lane, frame, pp[lane])
                ring, window = tp["ring"], tp["window"]
                tiles, small, chunks, splits = tp["geometry"]
                if any(not torch.equal(data["seg"], seg.cpu()) for data in (stock, candidate)):
                    raise ValueError("original native segment layout differs from the replay")
                rows = layout.rows
                pois = torch.empty((splits, tiles * 16, D), device=device, dtype=torch.float32)
                pm = torch.empty((splits, tiles * 16), device=device, dtype=torch.float32)
                pl = torch.empty_like(pm)
                kbuf = torch.zeros((SLOTS, ring, D), device=device, dtype=torch.float16)
                vbuf = torch.zeros_like(kbuf)
                pbuf = torch.full((SLOTS, ring), -1, device=device, dtype=torch.int32)
                tables = tuple(torch.tensor([value[slot].data_ptr() for slot in range(SLOTS)], dtype=torch.int64,
                                            device=device) for value in (kbuf, vbuf, pbuf))
                out = torch.empty((rows, HEADS * D), device=device, dtype=torch.float32)

                def invoke(q, k, v, pos):
                    for i, slot in enumerate(frame.slots):
                        kbuf[slot].copy_(k[i])
                        vbuf[slot].copy_(v[i])
                        pbuf[slot].copy_(pos[i])
                    q_device = q.to(device)
                    native.attn(q_device, HEADS, D, *tables, seg, tiles, small, ring, window,
                                0, 1.0, chunks, splits, pois, pm, pl, out, 0)
                    return out.cpu()

                def arm(q, cache):
                    return invoke(q, cache["k"], cache["v"], cache["p"])

                a = stock["attention"]
                b = candidate["attention"]
                captured_attention.append(b)
                if not equal(arm(stock["q"], stock), a) or not equal(arm(candidate["q"], candidate), b):
                    raise ValueError("same-device self replay changed an observed native attention result")
                k_graft, v_graft = stock["k"].clone(), stock["v"].clone()
                current, inherited = [], []
                for i, start in enumerate(frame.starts):
                    inherited.append({field: stats(stock[field][i, :start], candidate[field][i, :start])
                                      for field in ("k", "v")})
                    current.append({field: stats(stock[field][i, start:start + frame.width],
                                                 candidate[field][i, start:start + frame.width])
                                    for field in ("k", "v")})
                    k_graft[i, :start].copy_(candidate["k"][i, :start])
                    v_graft[i, :start].copy_(candidate["v"][i, :start])
                sections = {}
                for name, output in (
                    ("candidate_q_stock_cache", arm(candidate["q"], stock)),
                    ("stock_q_candidate_cache", arm(stock["q"], candidate)),
                    ("stock_q_candidate_prefix_k", invoke(stock["q"], k_graft, stock["v"], stock["p"])),
                    ("stock_q_candidate_prefix_v", invoke(stock["q"], stock["k"], v_graft, stock["p"])),
                    ("stock_q_candidate_prefix_kv", invoke(stock["q"], k_graft, v_graft, stock["p"])),
                ):
                    sections[name] = {"against_stock": stats(output, a), "against_pp2": stats(output, b)}
                results.append({"frame": frame.label, "head_pair": lane, "actual_stock_vs_pp2": stats(a, b),
                                "post_prep_q": stats(stock["q"], candidate["q"]),
                                "current_rows_kv": current, "inherited_prefix_kv": inherited,
                                "same_device_self_replays_exact": True,
                                "crossed_operands": sections})
            combined = torch.cat(captured_attention, dim=1)
            originals[frame.label] = {"tp8_groups": [ranks[lane]["tp8"]["frames"][index]["layer0_kv"][0]
                                                      ["fields"]["attention"]["sha256"] for lane in GROUPS],
                                      "pp2_combined": sha256(raw_tensor(combined, torch.float32)).hexdigest()}
    if len(results) != 4:
        raise ValueError("incomplete original C1 and packed replay coverage")
    return {"scope": "two layer-zero head pairs, exact original C1 and packed decode, no serving or quality claim",
            "provider": provider, "original_attention_f32_sha256": originals, "rows": results}
