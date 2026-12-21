"""Current-operation DFlash draws, rejection, stop and publication ownership."""

from types import SimpleNamespace as NS

import pytest
import torch

from tensorfold.engine.rejection import ChainPacket, ProbabilityRow
from tensorfold.engine.exact_sampling import Sampling
from tensorfold.families.qwen4_exp.cuda import multi
from tensorfold.families.qwen4_exp.cuda.speculation import MethodGeometry

from test_flashnext_adaptive_controller import decoder_round  # noqa: F401 (pytest fixture)


@pytest.fixture
def dflash_round(request, monkeypatch):
    decoder, executed = request.getfixturevalue("decoder_round")
    events = []
    decoder.depth, decoder.capacity, decoder.logical_context = 2, 1004, 1000
    decoder.buf.rows = 6
    decoder.speculation = MethodGeometry("dflash2", 2)
    decoder._sample_plan = None
    for stream in decoder.streams.values():
        state = stream.st
        state.slot_generation = 3
        state.dflash2 = NS(end=state.pos, generation=3, enabled=True, config=NS(block=3),
                          profile_identity="fixture-only", check=lambda **_kwargs: None)
        state.discard_target_tentative = lambda state=state: events.append(("discard", state))
        take = stream.take

        def publish(tokens, eos, take=take):
            events.append(("publish", list(tokens)))
            return take(tokens, eos)

        stream.take = publish

    def propose(states, anchors, counts, samplings, positions):
        events.append(("draw", list(counts), list(positions), list(anchors)))
        return [ChainPacket(tuple([20, 30][:count]), tuple(ProbabilityRow([token], [1.0])
                   for token in [20, 30][:count]), position) for count, position in zip(counts, positions)]

    def maintain(accepted):
        events.append(("maintain", [(state, count) for state, count in accepted]))
        for state, count in accepted:
            assert state.dflash2.end + count == state.pos
            state.dflash2.end += count

    decoder.w.dflash2 = NS(propose_many=propose, commit_many=maintain)

    def compute(weights, segments, buffers, **kwargs):
        events.append(("forward", [end - begin for _, begin, end in segments]))
        logits = torch.full((segments[-1][2], 64), -torch.inf)
        for _state, begin, end in segments:
            for row, token in enumerate([20, 30, 40][:end - begin]):
                logits[begin + row, token] = 0
        return logits

    def commit(weights, state, buffers, rows, kept, **kwargs):
        assert kwargs["commit_dflash"] is False
        events.append(("target_commit", state, kept))
        state.pos += kept

    monkeypatch.setattr(multi, "compute", compute)
    monkeypatch.setattr(multi, "commit", commit)
    # This suite exercises the coordinator on CPU. Actual CUDA extraction has
    # its own provider tests; keep its shipping CUDA boundary intact.
    monkeypatch.setattr("tensorfold.cuda.sampling.sample_rows",
                        lambda logits, positions, sampling: logits.argmax(-1).tolist())
    monkeypatch.setattr(multi, "launch_streams", lambda *args: pytest.fail("legacy sample matching launched"))
    decoder._draft_all = lambda *args, **kwargs: pytest.fail("a next-round DFlash chain was drawn")
    return decoder, executed, events


def test_draws_use_current_frozen_budget_and_verify_in_the_same_round(dflash_round):
    decoder, executed, events = dflash_round
    decoder.controller.request(proposal_limit=0, row_budget=2)
    decoder.round()
    assert events[0] == ("draw", [0, 0], [2, 2], [10, 10])
    assert events[1] == ("forward", [1, 1])
    assert executed[-1] == [decoder.streams[sid].st for sid in [0, 1]]
    assert all(event[0] != "publish" for event in events[:5])
    assert [kind for kind, *_ in events] == ["draw", "forward", "target_commit", "target_commit",
                                           "maintain", "publish", "publish"]
    assert all(not stream.drafts for stream in decoder.streams.values() if stream.sid in (0, 1))
    assert all(decoder.streams[sid].st.dflash2.end == 2 for sid in (0, 1))


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_stop_limits_all_state_before_any_publication(dflash_round, count):
    decoder, _executed, events = dflash_round
    for stream in decoder.streams.values():
        stream.token_limit = lambda new, prefix: (count, True)
    ended = decoder.round()
    assert [stream.sid for stream in ended] == [0, 1]
    for stream in ended:
        assert stream.out == [10, *[20, 30, 40][:count]]
        assert stream.committed == [10, 20, 30][:count]
        assert stream.st.pos == stream.st.dflash2.end == 1 + count
    kinds = [event[0] for event in events]
    if count:
        assert kinds.index("maintain") < kinds.index("publish")
    else:
        assert "publish" not in kinds and "target_commit" not in kinds


def test_reply_context_and_last_row_remainder_cap_counts_before_drawing(dflash_round):
    decoder, _executed, events = dflash_round
    decoder.controller.request(row_budget=5)
    decoder.streams[0].count = 2  # one output remains after the already emitted anchor
    decoder.logical_context = 4
    decoder.round()
    assert events[0][1] == [0, 1, 1]
    assert events[1] == ("forward", [1, 2, 2])
    assert sum(count + 1 for count in events[0][1]) == 5


def test_request_draft_false_runs_serial_without_proposals_or_conditioning(dflash_round):
    decoder, _executed, events = dflash_round
    for stream in decoder.streams.values():
        stream.draft = False
        stream.st.dflash2.enabled = False
    decoder.round()
    assert all(event[0] not in ("draw", "maintain") for event in events)
    assert all(stream.st.pos == 2 and stream.st.dflash2.end == 1 for stream in decoder.streams.values())


def test_mixed_serial_and_enabled_requests_keep_distinct_method_participation(dflash_round):
    decoder, _executed, events = dflash_round
    serial = decoder.streams[0]
    serial.draft, serial.st.dflash2.enabled = False, False
    decoder.round()
    assert events[0][1] == [2, 1]
    maintained = next(event[1] for event in events if event[0] == "maintain")
    assert all(state is not serial.st for state, _rows in maintained)
    assert serial.st.pos == 2 and serial.st.dflash2.end == 1
    assert decoder.streams[1].st.pos == decoder.streams[1].st.dflash2.end == 4


def test_sampled_rejection_commits_only_anchor_and_publishes_target_residual(dflash_round, monkeypatch):
    decoder, _executed, events = dflash_round
    for stream in decoder.streams.values():
        stream.sampling = Sampling(1234, .7)
    # Independent p assigns zero mass to the proposed20, so first-candidate
    # rejection and the point-mass residual50 are certain for every RNG value.
    monkeypatch.setattr("tensorfold.cuda.sampling.effective_rows",
                        lambda logits, sampling: [ProbabilityRow([50], [1.0]) for _ in logits])
    decoder.round()
    assert events[0][1] == [2, 2]
    for sid in (0, 1):
        stream = decoder.streams[sid]
        assert stream.out == [10, 50] and stream.committed == [10]
        assert stream.st.pos == stream.st.dflash2.end == 2


def test_grammar_pruning_retains_original_q_packet_and_unreachable_tails(dflash_round):
    decoder, _executed, events = dflash_round

    def mask(logits, *args):
        logits.fill_(-torch.inf)
        logits[:, 50] = 0  # independent grammar permits only 50, rejecting q's20
        return logits

    for stream in decoder.streams.values():
        stream.constraint = NS(window=lambda tokens, parents: NS(tokens=tokens[:1]),
                               mask=mask, advance=lambda tokens: None)
    decoder.round()
    assert events[0][1] == [2, 2] and events[1] == ("forward", [1, 1])
    assert decoder.streams[0].out == [10, 50]
    assert decoder.streams[1].out == [10, 50]


def test_yielded_reply_joins_as_a_continuation_prompt_and_draws_at_its_next_position(dflash_round, monkeypatch):
    """A yielded background reply (``Stream.continued``) is an ordinary prompt: the tokens it sent are context, its
    first token is drawn at the next absolute position, and only new tokens are published."""
    decoder, _executed, _events = dflash_round
    source = decoder.streams[0]
    source.out, source.context, source.committed_output_tokens = [10, 5], [*source.prompt, 10, 5], 2
    delivered, positions = [], []
    source.emit = lambda new: delivered.append(list(new))
    continued = source.continued()
    assert continued.prompt == [*source.prompt, 10, 5] and continued.count == source.count - 2
    continued.sid, continued.cached = source.sid, len(continued.prompt) - 1     # resumed at the kept reply end
    continued.st = NS(pos=len(continued.prompt), slot_generation=3, capacity=decoder.capacity, image_positions=None,
                      discard_target_tentative=lambda: None)
    continued.st.dflash2 = NS(end=continued.st.pos, generation=3, enabled=True, config=NS(block=3),
                              profile_identity="fixture-only", check=lambda **_kw: None)
    decoder.streams, decoder.filling = {}, [continued]
    engine = NS(mbuf=None, buf=decoder.buf,
                sample=lambda _logits, at, _sampling, **_k: positions.append(list(at)) or [6])
    decoder.fills = {continued.sid: [engine, False, 0, [], None]}
    monkeypatch.setattr(multi, "_kv_check", lambda *_a, **_k: None)
    monkeypatch.setattr(multi.image_rows, "finish", lambda *_a: None)
    decoder._joined([(continued, 0, len(continued.prompt))], torch.zeros((1, 64)), [torch.zeros((1, 1))], 0.)
    assert positions == [[len(source.prompt) + 2]]
    assert continued.out == [6] and delivered == [[6]] and continued.committed_output_tokens == 3
