"""Private TP8 full-versus-split D7 differential at one native greedy frame."""

from hashlib import sha256
import json
import math

import torch

from .dspark_graph import FixedVerifyOwner, SpecShape, VerifyEntry, VerifyOutput
from .dspark_head import RING, WINDOW
from .dspark_serving import decide
from .kernels.kv_pack import I_ROW
from .round_sampling import greedy_tokens

MARKER = "[ds41 staged verify witness] "
SEQUENCE = 11
POSITION = 8211
ANCHOR = 4288
TAPE = (1487, 979, 19, 16, 2619, 66, 343)
CHOICES = (*TAPE[:5], 35)
COST_WARMUP = (4, 5, 6, 8, 8, 6, 5, 4)
COST_BLOCKS = (4, 5, 6, 6, 5, 4) * 2
PROMPT_SHA = "c75747d19ddfe3a5a4ba20cae068a6c6f9beed37eaa8f8396d38418154bbd160"
OUTPUT_PREFIX = (5, 23595, 15239, 271, 372, 37352, 271, 671, 37437, 10888, 1234, 4524, 11295,
                 294, 260, 54186, 69361, 34788, 5252, ANCHOR)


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
                or sha256(",".join(map(str, stream.prompt)).encode()).hexdigest() != PROMPT_SHA):
            raise ValueError("staged witness admits one frozen 8K/512 greedy text request")
        self.admitted = True

    def check_request(self, stream):
        if (stream.cached or stream.fed != POSITION or tuple(stream.out) != OUTPUT_PREFIX or stream.owed
                or stream.forced is not None or stream.count - len(stream.out) < len(TAPE) + 1):
            raise ValueError("staged witness requires the exact cold C1 prefix and live anchor")

    def _emit(self, engine, phase, **record):
        print(MARKER + json.dumps({"schema": 1, "role": self.role, "rank": engine.rank, "phase": phase,
                                  "slot": self.slot, "sequence": SEQUENCE, **record}, separators=(",", ":")),
              flush=True)

    def _cost(self, engine, stock, slot, at, anchor, initial):
        stock_shape = stock.shapes[0]
        owners = {rows: FixedVerifyOwner(SpecShape(engine, stock.head, stock_shape.spec, 1, rows - 1,
                                                  stock_shape.index_context, prepared_tape=True))
                  for rows in dict.fromkeys(COST_WARMUP)}
        for owner in owners.values():
            owner.capture()
        _condition_across_ranks(engine, _state(engine, slot, at, stock.head) == initial,
                                "target-only cost captures changed the live incoming state")

        events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        expected = {}

        def sample(rows):
            owner = self.prepared = owners[rows]
            sequence = owner.next_sequence
            entry = VerifyEntry(slot, at, anchor, proposals=TAPE[:rows - 1])
            output = owner.verify_batch(sequence, (entry,), replay_events=events)
            owner.commit_batch(sequence, ((slot, 0),))
            elapsed = events[0].elapsed_time(events[1])
            restored = _state(engine, slot, at, stock.head)
            scores = _logits(engine, owner.shape, output, at, (anchor, *TAPE[:rows - 1]))
            _condition_across_ranks(engine, restored == initial and scores == expected.setdefault(rows, scores)
                                    and math.isfinite(elapsed) and elapsed > 0,
                                    "target-only cost replay changed live state, logits or event validity")
            return {"rows": rows, "ms": elapsed}

        for rows in COST_WARMUP:
            sample(rows)
        blocks = [[sample(rows) for rows in (peer, 8, 8, peer)] for peer in COST_BLOCKS]
        self.prepared = None
        restored = _state(engine, slot, at, stock.head)
        prefix_exact = {str(rows): expected[rows]["fp32_sha256"] == expected[8]["fp32_sha256"][:rows]
                        for rows in (4, 5, 6)}
        _condition_across_ranks(engine, prefix_exact["4"] and restored == initial
                                and stock.next_sequence == SEQUENCE and stock.pending is None,
                                "target-only cost shapes changed the established M4 prefix or live stock state")
        for block, (peer, samples) in enumerate(zip(COST_BLOCKS, blocks, strict=True)):
            self._emit(engine, "cost_block", block=block, peer=peer, samples=samples)
        self._emit(engine, "cost", warmup=list(COST_WARMUP), blocks=list(COST_BLOCKS), restored=restored,
                   replay_only=True, tap_and_compact_collective_included=True,
                   prefix_exact=prefix_exact,
                   scores={str(rows): value["fp32_sha256"] for rows, value in expected.items()})
        return expected[8]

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
        cost_scores = self._cost(engine, stock, slot, at, anchor, initial) if self.role == "cost" else None
        output = stock.verify_batch(SEQUENCE, (VerifyEntry(slot, at, anchor),))
        tape = tuple(output.drafts[0].tolist())
        scores = _logits(engine, shape, output, at, (anchor, *tape))
        full_choices = decide(greedy_tokens(output.compact.cpu(), len(TAPE) + 1), anchor, tape, 512, ())
        self._emit(engine, "m8", tape=tape, choices=full_choices, scores=scores)
        _condition_across_ranks(engine, tape == TAPE and tuple(full_choices) == CHOICES
                                and (cost_scores is None or cost_scores == scores),
                                "natural M8 did not reproduce the sealed learned tape and decisions")
        if self.role in ("full", "cost"):
            return output

        stock.commit_batch(SEQUENCE, ((slot, 0),))
        staged = FixedVerifyOwner(SpecShape(engine, stock.head, shape.spec, 1, 3, shape.index_context,
                                             prepared_tape=True))
        staged.capture()
        restored = _state(engine, slot, at, stock.head)
        self._emit(engine, "restored", state=restored)
        _condition_across_ranks(engine, restored == initial, "M8 keep-zero changed visible incoming state")
        first = staged.verify_batch(0, (VerifyEntry(slot, at, anchor, proposals=tape[:3]),))
        first_scores = _logits(engine, staged.shape, first, at, (anchor, *tape[:3]))
        first_rows = greedy_tokens(first.compact.cpu(), 4)
        chosen = tuple(token for token, error in first_rows if error is None)
        self._emit(engine, "m4_prefix", choices=chosen, scores=first_scores)
        prefix_matches = chosen == tape[:4]
        staged.commit_batch(0, ((slot, 4 if prefix_matches else 0),))
        _condition_across_ranks(engine, prefix_matches, "M4 prefix did not reach a genuine continuation")
        # The next replay overwrites all views returned by the first.
        first_logits, first_compact = first.local_logits.clone(), first.compact.clone()
        middle = _state(engine, slot, at + 4, stock.head)
        self._emit(engine, "intermediate", state=middle)
        _condition_across_ranks(engine, _valid_state(middle, at + 4), "M4 prefix commit did not settle four rows")
        second = staged.verify_batch(1, (VerifyEntry(slot, at + 4, tape[3], proposals=tape[4:]),))
        second_scores = _logits(engine, staged.shape, second, at + 4, tape[3:])
        second_rows = greedy_tokens(second.compact.cpu(), 4)
        choices = decide(first_rows + second_rows, anchor, tape, 512, ())
        self._emit(engine, "m4_suffix", choices=choices, scores=second_scores)
        self.prepared = staged
        _condition_across_ranks(engine, tuple(choices) == CHOICES, "M4 suffix changed the sealed target decisions")
        return VerifyOutput(torch.cat((first_compact, second.compact), 1), output.drafts,
                            torch.cat((first_logits, second.local_logits)))

    def commit(self, engine, stock, rows):
        if self.slot is None or rows != ((self.slot, len(CHOICES)),):
            raise ValueError("staged witness did not receive the original exact six-row commit frame")
        if self.role in ("full", "cost"):
            stock.commit_batch(SEQUENCE, rows)
        else:
            self.prepared.commit_batch(1, ((self.slot, len(CHOICES) - 4),))
            self.prepared = None
        state = _state(engine, self.slot, POSITION + len(CHOICES), stock.head)
        self._emit(engine, "committed", state=state)
        _condition_across_ranks(engine, _valid_state(state, POSITION + len(CHOICES)),
                                "staged witness commit did not settle the exact final frontier")
