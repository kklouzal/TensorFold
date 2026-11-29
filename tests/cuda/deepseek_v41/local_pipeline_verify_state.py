"""Typed live-state projection and interventions for the private forced PP2 oracle."""

from hashlib import sha256


WINDOW = 128
INDEX_ROW = 68
ROTOR_ROW = 272


def page_spans(pages, rows_per_page, offset, row_bytes, first, stop):
    """Address consecutive logical rows through the owned table, without a kernel."""
    if (rows_per_page <= 0 or not 0 <= first <= stop <= len(pages) * rows_per_page
            or offset < 0 or row_bytes <= 0):
        raise ValueError("invalid bounded logical packed row range")
    spans = []
    while first < stop:
        page, row = divmod(first, rows_per_page)
        count = min(stop - first, rows_per_page - row)
        spans.append((pages[page], offset + row * row_bytes, count))
        first += count
    return tuple(spans)


def addresses(layout, owned, pages, begin, end):
    """Yield typed latent and index regions for exactly the supplied frontiers."""
    if (layout.block_size != 64 or not layout.rotorquant or layout.compressed_row_bytes != ROTOR_ROW
            or set(owned) != set(range(len(begin))) or len(begin) != len(end)):
        raise ValueError("invalid forced witness packed layout or live slots")
    grants = [page for owner in owned.values() for page in owner]
    if len(set(grants)) != len(grants) or any(type(page) is not int or not 0 <= page < pages for page in grants):
        raise ValueError("packed witness needs unique in-range physical pages")
    previous_end = 0
    for layer, (ratio, rows, compressed, index) in sorted(layout.regions.items()):
        if (ratio not in (1, 2) or rows != layout.block_size // ratio or compressed != previous_end
                or index != compressed + rows * ROTOR_ROW or index + rows * INDEX_ROW > layout.page_bytes):
            raise ValueError("invalid typed plane bounds in packed witness")
        previous_end = index + rows * INDEX_ROW
        for slot, (left, right) in enumerate(zip(begin, end, strict=True)):
            owned_pages = owned[slot]
            if not 0 <= left <= right <= len(owned_pages) * layout.block_size:
                raise ValueError("packed witness frontier exceeds a slot's page grant")
            for label, offset, width in (("latent", compressed, ROTOR_ROW), ("index", index, INDEX_ROW)):
                spans = page_spans(owned_pages, rows, offset, width, left // ratio, right // ratio)
                if spans:
                    yield (label, layer, slot), width, spans
    if previous_end != layout.page_bytes:
        raise ValueError("packed witness sources do not cover the declared page layout")


def historical(frontier):
    return range(max(0, frontier - (WINDOW - 1)), frontier)


def cache_rows(target, begin, end, replacement=None):
    """Read or replace only typed, producer-initialized logical rows."""
    import torch

    pool = target.pool
    if pool.cache.dtype != torch.uint8 or pool.cache.shape != (pool.pages, pool.layout.page_bytes):
        raise ValueError("packed witness expected a uint8 stage-owned cache")
    if not set(pool.layout.regions) <= set(target.w.stage.layer_ids):
        raise ValueError("typed packed source is outside the local PP2 stage")
    plan = tuple(addresses(pool.layout, pool.owned, pool.pages, begin, end))
    if replacement is not None:
        shapes = {key: (sum(count for _, _, count in spans), width) for key, width, spans in plan}
        validate_replacement(replacement, shapes, torch.uint8)
    result = {}
    for key, width, spans in plan:
        pieces = [pool.cache[page, offset:offset + count * width].view(count, width)
                  for page, offset, count in spans]
        if replacement is not None:
            data = replacement[key]
            at = 0
            for piece in pieces:
                count = piece.shape[0]
                piece.copy_(data[at:at + count])
                at += count
        result[key] = torch.cat(pieces).cpu()
    return result


def ring_rows(target, frontiers, *, prefix=None, prefix_cut=None, replacement=None):
    import torch

    rows = {}
    if replacement is not None:
        shapes = expected_groups({}, target.w.stage.layer_ids, frontiers)
        validate_replacement(replacement, shapes, torch.uint8)
    for layer in target.w.stage.layer_ids:
        ring = target.pool.rings[layer]
        if ring.dtype != torch.uint8 or ring.shape != (target.slots, WINDOW, ROTOR_ROW):
            raise ValueError("invalid stage-owned RotorQuant window in typed witness")
        for slot, limit in enumerate(frontiers):
            key = "ring", layer, slot
            positions = historical(limit)
            modulo = [p % WINDOW for p in positions]
            indices = torch.tensor(modulo, dtype=torch.int64, device=ring.device)
            if replacement is not None:
                data = replacement[key]
                ring[slot].index_copy_(0, indices, data.to(ring.device))
            captured = ring[slot].index_select(0, indices).cpu()
            if prefix is not None:
                # Reconstruct the committed ring from independent ordinary
                # pre-pack rows and the actual full-packed accepted writes.
                count = sum(p < prefix_cut for p in positions)
                if count:
                    offset = positions.start - historical(prefix_cut).start
                    captured[:count] = prefix[key][offset:offset + count]
            rows[key] = captured
    return rows


def capture(target, frontiers, *, prefix=None, prefix_cut=None):
    return {**cache_rows(target, (0,) * len(frontiers), frontiers),
            **ring_rows(target, frontiers, prefix=prefix, prefix_cut=prefix_cut)}


def equal_rows(left, right):
    import torch

    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def digest_rows(rows):
    return [{"plane": plane, "source_layer": layer, "slot": slot, "shape": list(value.shape),
             "sha256": sha256(value.contiguous().numpy()).hexdigest()}
            for (plane, layer, slot), value in sorted(rows.items())]


def change_dead(target, frontier, packed_end, live):
    """Write different valid same-format rows only to rejected published candidates."""
    import torch

    stale = cache_rows(target, frontier, packed_end)
    proposed = {}
    for key, value in stale.items():
        source = live[key]
        candidate = value.clone()
        for i, row in enumerate(value):
            different = (source != row).any(1).nonzero().flatten()
            if different.numel() == 0:
                raise ValueError("dead-suffix control lacks a different valid same-plane row")
            candidate[i] = source[int(different[0])]
        proposed[key] = candidate
    if not proposed or not equal_rows(cache_rows(target, frontier, packed_end, proposed), proposed):
        raise ValueError("dead-suffix control did not change the typed rejected writes")
    return {"original": digest_rows(stale), "replacement": digest_rows(proposed)}


def validate_replacement(values, shapes, dtype):
    if values.keys() != shapes.keys() or any(values[key].dtype != dtype or values[key].shape != shape
                                             for key, shape in shapes.items()):
        raise ValueError("replacement is outside the typed stage/slot footprint")


def transplant(target, frontiers, live):
    import torch

    sources = {layer: row[0] for layer, row in target.pool.layout.regions.items()}
    validate_replacement(live, expected_groups(sources, target.w.stage.layer_ids, frontiers), torch.uint8)
    cache = {key: value for key, value in live.items() if key[0] != "ring"}
    ring = {key: value for key, value in live.items() if key[0] == "ring"}
    actual = {**cache_rows(target, (0,) * len(frontiers), frontiers, cache),
              **ring_rows(target, frontiers, replacement=ring)}
    if not equal_rows(actual, live):
        raise ValueError("typed live intervention did not reproduce the accepted-only input bytes")
    return digest_rows(actual)


def write_rank(actor, out, rank, projected, diagnostics, roles):
    typed = {}
    for role, state in projected.items():
        rows = state["live"]
        info = {"prefix": digest_rows(state["prefix"]), "live": digest_rows(rows),
                "temporal": state["temporal"],
                "unchanged_packed_prefix": {
                    f"{plane}/{layer}/{slot}": bool((rows[(plane, layer, slot)][:len(value)] == value).all())
                    for (plane, layer, slot), value in state["prefix"].items() if plane != "ring"}}
        if state["dead"] is not None:
            info["dead"] = digest_rows(state["dead"])
        if role in roles:
            path = out / f"typed-{rank}-{role}.bin"
            with path.open("xb") as stream:
                for key in sorted(rows):
                    stream.write(memoryview(rows[key].contiguous().numpy()).cast("B"))
            info["payload"] = {"file": path.name, "bytes": path.stat().st_size, "sha256": actor.digest(path)}
        else:
            info["changes"] = state["changes"]
        typed[role] = info
    actor.write(out / f"typed-rank-{rank}.json", {"rank": rank, "state": typed, "interventions": diagnostics})


def expected_groups(sources, layers, frontiers):
    shapes = {}
    for name, ratio in sources.items():
        layer = int(name)
        for slot, frontier in enumerate(frontiers):
            for kind, width in (("latent", ROTOR_ROW), ("index", INDEX_ROW)):
                shapes[(kind, layer, slot)] = (frontier // ratio, width)
    for layer in layers:
        for slot, frontier in enumerate(frontiers):
            shapes[("ring", layer, slot)] = (len(historical(frontier)), ROTOR_ROW)
    return shapes


def read_rows(actor, out, rank, role, record, shapes):
    item = record["payload"]
    name = f"typed-{rank}-{role}.bin"
    path = out / name
    expected_bytes = sum(n * width for n, width in shapes.values())
    if (item["file"] != name or path.is_symlink() or not path.is_file()
            or item["bytes"] != expected_bytes or path.stat().st_size != expected_bytes):
        raise ValueError("wrong owned typed live artifact size or path")
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != item["sha256"]:
        raise ValueError("typed live payload checksum differs")
    values = {}
    offset = 0
    for key, receipt in zip(sorted(shapes), record["live"], strict=True):
        n, width = shapes[key]
        data = payload[offset:offset + n * width]
        if ((receipt["plane"], receipt["source_layer"], receipt["slot"]) != key
                or receipt["shape"] != [n, width] or sha256(data).hexdigest() != receipt["sha256"]):
            raise ValueError("typed stage/slot row-group receipt differs")
        values[key] = data
        offset += n * width
    return values


def differing_groups(left, right, shapes, frontiers):
    import numpy as np

    differences = []
    for key, shape in shapes.items():
        if left[key] == right[key]:
            continue
        plane, layer, slot = key
        different = (np.frombuffer(left[key], dtype=np.uint8)
                     != np.frombuffer(right[key], dtype=np.uint8)).reshape(shape)
        row, byte = np.argwhere(different)[0]
        first = historical(frontiers[slot]).start if plane == "ring" else 0
        differences.append({"plane": plane, "source_layer": layer, "slot": slot,
                            "first_logical_row": first + int(row), "first_row_byte": int(byte),
                            "differing_rows": int(different.any(axis=1).sum()),
                            "differing_bytes": int(different.sum())})
    return differences


def compare(actor, read_frame, out, plan, roles):
    import json
    import numpy as np

    prompt, packed, _accepted, continued = plan
    frontiers = tuple(start for _, start, _ in continued.entries)
    original = [json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    typed = [json.loads((out / f"typed-rank-{rank}.json").read_bytes()) for rank in range(8)]
    per_rank = []
    for rank, (base, row) in enumerate(zip(original, typed, strict=True)):
        if row["rank"] != rank or base["rank"] != rank:
            raise ValueError("foreign typed continuation rank receipt")
        a, b, c = roles
        states = row["state"]
        sources, layers = (base[a][key] for key in ("sources", "owned_layers"))
        shapes = expected_groups(sources, layers, frontiers)
        actual, ordinary, accepted = [read_rows(actor, out, rank, role, states[role], shapes) for role in roles]
        if states[a]["temporal"] != base[a]["restore"]["temporal"] or states[c]["temporal"] != base[c]["temporal"]:
            raise ValueError("typed capture did not bind the original temporal receipt")
        for label in ("dead-suffix", "accepted-live"):
            probe = row["interventions"][label]
            if (probe["pages_retired"] is not True
                    or any(probe[key] != base[a][key] for key in (
                        "checkpoint", "checkpoint_files", "model", "owned_layers", "sources",
                        "slot_grants", "source_sha256", "page_bytes", "compact_w576", "engram_owner"))
                    or {key: (value["path"], value["sha256"]) for key, value in probe["native"].items()}
                    != {key: (value["path"], value["sha256"]) for key, value in base[a]["native"].items()}
                    or any(states[label][key] != states[a][key] for key in ("prefix", "live", "dead", "temporal"))):
                raise ValueError("typed intervention did not retain the exact speculative source and replay inputs")
        per_rank.append({"rank": rank,
                         "same_prefix": all(states[r]["prefix"] == states[a]["prefix"] for r in roles),
                         "rollback_live_differs_from_packed": differing_groups(actual, ordinary, shapes, frontiers),
                         "accepted_only_live_differs_from_packed": differing_groups(accepted, ordinary, shapes, frontiers),
                         "temporal_matches_accepted_only": states[a]["temporal"] == states[c]["temporal"],
                         "packed_prefix_unchanged": {role: states[role]["unchanged_packed_prefix"] for role in roles}})
    base_a, base_c = (read_frame(out, original, role, "continued", continued) for role in (roles[0], roles[2]))
    treatments = {}
    for label, reference in (("dead-suffix", base_a), ("accepted-live", base_c)):
        ranks = [{roles[0]: rr["interventions"][label]} for rr in typed]
        directory = out / label
        for phase, frame in (("prefix", prompt), ("packed", packed)):
            truth, _ = read_frame(out, original, roles[0], phase, frame)
            replay, _ = read_frame(directory, ranks, roles[0], phase, frame)
            if replay != truth:
                raise ValueError("typed intervention's pre-treatment native wire or logits changed")
        wire, scores = read_frame(directory, ranks, roles[0], "continued", continued)
        expected_wire, expected_scores = reference
        treatments[label] = {
            "wire_exact": wire[0] == expected_wire[0], "raw_shards_exact": wire[1] == expected_wire[1],
            "slot_max_raw_logit_delta": np.max(np.abs(scores.astype(np.float64) - expected_scores), axis=1).tolist(),
        }
    return {"frontiers": frontiers, "per_rank": per_rank, "interventions": treatments,
            "scope": "typed live row comparison and controlled continuation; selected logits, not perplexity"}
