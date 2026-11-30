"""Fingerprint the active target state immediately before the private C1 replay."""

from hashlib import sha256
import json


ANCHOR = 8223
POST_COMMIT = 8226
MARKER = "[ds41 same-history state] "
SERIAL_MARKER = "[ds41 same-history serial row] "


def _fingerprint(tensor):
    array = tensor.detach().contiguous().cpu().numpy()
    return {"shape": list(array.shape), "dtype": str(array.dtype), "sha256": sha256(array).hexdigest()}


def capture_state(engine, slot, role, *, frontier=ANCHOR):
    """Read one live target slot on its ordered CUDA stream at an exact causal frontier."""
    import torch

    target = engine.target
    pool = target.pool
    block = pool.layout.block_size
    logical_count = (frontier + 63) // 64
    pages = pool.owned.get(slot, ())[:logical_count]
    record = {"schema": 1, "role": role, "rank": engine.rank, "slot": slot, "anchor": ANCHOR,
              "frontier": frontier, "only_visible_packed_rows": frontier == POST_COMMIT,
              "c2_partial_live": frontier % 2 == 1}
    if (role not in ("serial", "grouped") or engine.world != 8 or not 0 <= engine.rank < 8
            or frontier not in (ANCHOR, POST_COMMIT)
            or not 0 <= slot < target.slots - 1 or not pool.layout.rotorquant or block != 64
            or pool.cache.shape != (pool.pages, pool.layout.page_bytes) or pool.cache.dtype != torch.uint8
            or len(pages) != logical_count or len(set(pages)) != logical_count
            or any(page < 0 or page >= pool.pages for page in pages) or not pool.rings or not target.c2):
        # A missing proof is rejected by the collector. Keep the native rank protocol in order.
        record["error"] = "invalid diagnostic slot or pool geometry"
    else:
        state_sources = sorted(target.c2)
        states = [target.c2[layer] for layer in state_sources]
        history = target.hash_state.history[slot].cpu()
        c2_frontiers = torch.stack([state.committed[slot] for state in states]).cpu()
        faults = torch.cat([target.hash_state.err, *(state.err for state in states)]).tolist()
        record.update(c2_sources=state_sources, logical_pages=logical_count, engram_frontier=history[3].item(),
                      c2_committed=c2_frontiers.tolist(), faults=faults)
        if record["engram_frontier"] != frontier or record["c2_committed"] != [frontier] * len(states) or any(faults):
            record["error"] = "different or faulted target frontier"
        else:
            page_ids = torch.tensor(pages, dtype=torch.int64, device=pool.cache.device)
            # The cache and rings start at zero. The probe admits one cold request in each instance.
            # Hash pages in logical order to compare independently allocated target pools.
            logical = pool.cache.index_select(0, page_ids)
            if frontier == POST_COMMIT:
                from .kernels.kv_pack import I_ROW

                # Verification may have written rejected rows. Those rows do not participate until
                # a later forward writes them again. Clear only the diagnostic copy of that suffix.
                tail = logical[-1]
                for ratio, rows, latent_at, index_at in pool.layout.regions.values():
                    live = frontier % block // ratio
                    tail[latent_at + live * pool.layout.compressed_row_bytes:index_at].zero_()
                    tail[index_at + live * I_ROW:index_at + rows * I_ROW].zero_()
            record["fields"] = {
                "logical_pages": _fingerprint(logical),
                "window_rings": _fingerprint(torch.stack([ring[slot] for ring in pool.rings])),
                "c2_partials": _fingerprint(torch.stack([state.partial[slot] for state in states])),
                "c2_frontiers": _fingerprint(c2_frontiers),
                "engram_history": _fingerprint(history),
            }
    print(MARKER + json.dumps(record, separators=(",", ":")), flush=True)
    return record


def capture_logits(engine, local, vocab_first, role, *, input_id, choice, slot):
    """Record the two ordinary target logits as raw FP32 words before graph reuse."""
    import torch

    record = {"role": role, "rank": engine.rank, "slot": slot, "input_position": 8225, "target_position": 8226,
              "input_id": int(input_id), "choice": int(choice), "vocab_first": vocab_first}
    if (role != "serial" or not 0 <= engine.rank < 8 or local.dtype != torch.float32
            or local.shape != (16160,) or vocab_first != engine.rank * 16160
            or record["input_id"] != 41400 or not 0 <= record["choice"] < 129280):
        record["error"] = "different ordinary row or vocabulary shard"
    else:
        words = local.view(torch.int32)
        record["logit_words"] = [[token, int(words[token - vocab_first])]
                                 for token in (260, 26740) if vocab_first <= token < vocab_first + 16160]
    print(SERIAL_MARKER + json.dumps(record, separators=(",", ":")), flush=True)
    return record
