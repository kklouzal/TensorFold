"""Private TP8 full-versus-6+2 D7 differential at one native all-accepted greedy frame."""

from hashlib import sha256
import json

import torch

from .dspark_graph import FixedVerifyOwner, SpecShape, VerifyEntry, VerifyOutput
from .dspark_head import RING, WINDOW
from .dspark_serving import decide
from .kernels.kv_pack import I_ROW
from .round_sampling import greedy_tokens

MARKER = "[ds41 staged verify witness] "
SEQUENCE = 103
POSITION = 8412
ANCHOR = 13580
TAPE = (2885, 603, 15, 2619, 29351, 492, 18586)
CHOICES = (*TAPE, 18445)
PREFIX_ROWS = 6
SUFFIX_ROWS = len(CHOICES) - PREFIX_ROWS
PROMPT_SHA = "c75747d19ddfe3a5a4ba20cae068a6c6f9beed37eaa8f8396d38418154bbd160"
# broad-C1 2304db9e verdict 086dd244…, draft receipt 3bdfeb65…, request a83a4fcf…
OUTPUT_PREFIX_SHA = "4e4a5080fdbba99fbd5fec4568965a1df879c96cfb611fe25a8e269ed502b12a"
OUTPUT_PREFIX_TOKENS = POSITION - 8192 + 1


def _token_digest(ids):
    return sha256(",".join(map(str, ids)).encode()).hexdigest()


def _digest(value):
    raw = value.detach().contiguous().cpu().numpy()
    return sha256(raw).hexdigest()


def _state(engine, slot, frontier, head):
    target = engine.target
    pool = target.pool
    width = pool.layout.block_size
    count = (frontier + width - 1) // width
    pages = pool.owned[slot][:count]
    if width != 64 or len(pages) != count or len(set(pages)) != count or not pool.layout.rotorquant:
        raise ValueError("staged witness has invalid logical pages")
    logical = pool.cache.index_select(0, torch.tensor(pages, device=target.device, dtype=torch.int64))
    if tail := frontier % width:
        for ratio, rows, latent_at, index_at in pool.layout.regions.values():
            live = tail // ratio
            logical[-1, latent_at + live * pool.layout.compressed_row_bytes:index_at].zero_()
            logical[-1, index_at + live * I_ROW:index_at + rows * I_ROW].zero_()
    states = [target.c2[layer] for layer in sorted(target.c2)]
    history = target.hash_state.history[slot]
    c2_committed = [int(state.committed[slot]) for state in states]
    faults = torch.cat([target.hash_state.err, *(state.err for state in states)]).tolist()
    window_start = int(head.window_start[slot])
    first = max(window_start, frontier - WINDOW)
    draft_rows = head.ring[slot].index_select(
        1, torch.arange(first, frontier, device=target.device, dtype=torch.int64).remainder(RING))
    return {"frontier": frontier, "logical_pages": count, "c2_committed": c2_committed,
            "engram_frontier": int(history[3]), "faults": faults, "draft_first": first, "draft_end": frontier,
            "draft_window_start": window_start, "visible": {
                "logical_pages": _digest(logical), "window_rings": _digest(torch.stack([ring[slot] for ring in pool.rings])),
                "c2_partials": _digest(torch.stack([state.partial[slot] for state in states])),
                "engram_history": _digest(history), "draft_ring": _digest(draft_rows),
            }}


def _logits(engine, shape, output, start, expected_ids):
    actual_ids = shape.step.ids.tolist()
    positions = shape.step.positions.tolist()
    vocab_first = engine.w.embed_first
    local = output.local_logits
    if (actual_ids != list(expected_ids) or positions != list(range(start, start + len(expected_ids)))
            or local.shape != (len(expected_ids), 16_160) or local.dtype != torch.float32
            or vocab_first != engine.rank * 16_160):
        raise ValueError("staged witness did not consume the sealed native inputs")
    return {"input_ids": actual_ids, "positions": positions, "sample_positions": [at + 1 for at in positions],
            "vocab_first": vocab_first, "vocab_rows": local.shape[1],
            "fp32_sha256": [_digest(row) for row in local]}


def _condition_across_ranks(engine, condition, message):
    # Agree before another rank enters a replay whose collective order depends on this condition.
    flag = torch.tensor([int(condition)], dtype=torch.int64, device=engine.target.device)
    every = torch.empty(engine.world, dtype=torch.int64, device=flag.device)
    engine.comm.all_gather(flag, every)
    if every.tolist() != [1] * engine.world:
        raise ValueError(message)


def _valid_state(state, frontier):
    return (state["engram_frontier"] == frontier and state["c2_committed"] == [frontier] * 3
            and not any(state["faults"]) and state["draft_end"] - state["draft_first"] == WINDOW)


def _capture_prepared(engine, stock, rows):
    shape = stock.shapes[0]
    prepared = FixedVerifyOwner(SpecShape(engine, stock.head, shape.spec, 1, rows - 1, shape.index_context,
                                           prepared_tape=True))
    prepared.capture()
    return prepared


class StagedVerifyWitness:
    def __init__(self, role):
        self.role = role
        self.admitted = False
        self.slot = None
        self.prepared = None

    @property
    def pending(self):
        return self.prepared is not None and self.prepared.pending is not None

    def admit(self, stream, live):
        if (self.admitted or live or not stream.draft or stream.count != 512 or len(stream.prompt) != 8192
                or stream.vision is not None or stream.background or stream.carry is not None or stream.stop_eos
                or stream.token_limit is not None or stream.constraint is not None or stream.probabilities is not None
                or (stream.sampling is not None and stream.sampling.temperature != 0.0)
                or (stream.penalties is not None and stream.penalties.active)
                or _token_digest(stream.prompt) != PROMPT_SHA):
            raise ValueError("staged witness admits one frozen 8K/512 greedy text request")
        self.admitted = True

    def check_request(self, stream):
        if (stream.cached or stream.fed != POSITION or len(stream.out) != OUTPUT_PREFIX_TOKENS
                or stream.out[-1] != ANCHOR or _token_digest(stream.out) != OUTPUT_PREFIX_SHA or stream.owed
                or stream.forced is not None or stream.count - len(stream.out) < len(CHOICES)):
            raise ValueError("staged witness requires the exact cold C1 prefix and live anchor")

    def _emit(self, engine, phase, **record):
        print(MARKER + json.dumps({"schema": 1, "role": self.role, "rank": engine.rank, "phase": phase,
                                  "slot": self.slot, "sequence": SEQUENCE, **record}, separators=(",", ":")),
              flush=True)

    def verify(self, engine, stock, rows, full, sampled):
        if (self.slot is not None or stock.next_sequence != SEQUENCE or len(rows) != 1
                or rows[0][1:] != (POSITION, ANCHOR) or full or sampled or stock.depth_for(1) != len(TAPE)):
            raise ValueError("staged witness requires the sealed native C1 D7 verify frame")
        slot, at, anchor = rows[0]
        self.slot = slot
        shape = stock.shapes[0]
        initial = _state(engine, slot, at, stock.head)
        self._emit(engine, "before", state=initial)
        _condition_across_ranks(engine, _valid_state(initial, at), "staged witness has a different incoming frontier")
        output = stock.verify_batch(SEQUENCE, (VerifyEntry(slot, at, anchor),))
        tape = tuple(output.drafts[0].tolist())
        scores = _logits(engine, shape, output, at, (anchor, *tape))
        full_choices = decide(greedy_tokens(output.compact.cpu(), len(TAPE) + 1), anchor, tape, 512, ())
        self._emit(engine, "m8", tape=tape, choices=full_choices, scores=scores)
        _condition_across_ranks(engine, tape == TAPE and tuple(full_choices) == CHOICES,
                                "natural M8 did not reproduce the sealed learned tape and decisions")
        if self.role == "full":
            return output

        stock.commit_batch(SEQUENCE, ((slot, 0),))
        prefix = _capture_prepared(engine, stock, PREFIX_ROWS)
        restored = _state(engine, slot, at, stock.head)
        self._emit(engine, "restored", state=restored)
        _condition_across_ranks(engine, restored == initial, "M8 keep-zero changed visible incoming state")
        first_tape = tape[:PREFIX_ROWS - 1]
        first = prefix.verify_batch(0, (VerifyEntry(slot, at, anchor, proposals=first_tape),))
        first_scores = _logits(engine, prefix.shape, first, at, (anchor, *first_tape))
        first_rows = greedy_tokens(first.compact.cpu(), PREFIX_ROWS)
        chosen = tuple(token for token, error in first_rows if error is None)
        self._emit(engine, "m6_prefix", choices=chosen, scores=first_scores)
        prefix_matches = chosen == tape[:PREFIX_ROWS]
        prefix.commit_batch(0, ((slot, PREFIX_ROWS if prefix_matches else 0),))
        _condition_across_ranks(engine, prefix_matches, "M6 prefix did not reach a genuine continuation")
        # Keep the graph-independent results, then retire the prefix capture before allocating the suffix capture.
        first_logits, first_compact = first.local_logits.clone(), first.compact.clone()
        middle_at = at + PREFIX_ROWS
        middle = _state(engine, slot, middle_at, stock.head)
        self._emit(engine, "intermediate", state=middle)
        _condition_across_ranks(engine, _valid_state(middle, middle_at), "M6 prefix commit did not settle six rows")
        del first, prefix
        suffix = _capture_prepared(engine, stock, SUFFIX_ROWS)
        tail_anchor, *tail = tape[PREFIX_ROWS - 1:]
        second = suffix.verify_batch(0, (VerifyEntry(slot, middle_at, tail_anchor, proposals=tuple(tail)),))
        second_scores = _logits(engine, suffix.shape, second, middle_at, (tail_anchor, *tail))
        second_rows = greedy_tokens(second.compact.cpu(), SUFFIX_ROWS)
        choices = decide(first_rows + second_rows, anchor, tape, 512, ())
        self._emit(engine, "m2_suffix", choices=choices, scores=second_scores)
        self.prepared = suffix
        _condition_across_ranks(engine, tuple(choices) == CHOICES, "M2 suffix changed the sealed target decisions")
        return VerifyOutput(torch.cat((first_compact, second.compact), 1), output.drafts,
                            torch.cat((first_logits, second.local_logits)))

    def commit(self, engine, stock, rows):
        if self.slot is None or rows != ((self.slot, len(CHOICES)),):
            raise ValueError("staged witness did not receive the original exact eight-row commit frame")
        if self.role == "full":
            stock.commit_batch(SEQUENCE, rows)
        else:
            self.prepared.commit_batch(0, ((self.slot, SUFFIX_ROWS),))
            self.prepared = None
        state = _state(engine, self.slot, POSITION + len(CHOICES), stock.head)
        self._emit(engine, "committed", state=state)
        _condition_across_ranks(engine, _valid_state(state, POSITION + len(CHOICES)),
                                "staged witness commit did not settle the exact final frontier")
