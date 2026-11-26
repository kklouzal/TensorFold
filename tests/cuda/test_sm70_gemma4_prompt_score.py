"""Exact raw shard packets and last-head ownership in the wide Gemma score path."""
from types import SimpleNamespace

import pytest
import torch


pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="needs an SM70 GPU")


@pytest.mark.parametrize("rows", [1024, 1025, 4096])
def test_prompt_score_can_consume_wide_logits_without_changing_packets(rows):
    from tensorfold.families.gemma4.sm70.engine import F_LOGITS_LAST, F_SCORE, Gemma4SM70Engine

    shard, rank, world = 32768, 2, 8
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        # Model Target.end's inference scratch with the constructor outside inference mode.
        with torch.inference_mode():
            torch.manual_seed(10321)
            logits = torch.randn((rows, shard), dtype=torch.float32, device="cuda")
            # Include a cutoff tie with both zero signs and entirely masked or infinite local rows.
            logits[0].fill_(-0.0)
            logits[0, ::2].fill_(0.0)
            logits[1].fill_(float("-inf"))
            logits[2, 31] = float("inf")
        assert logits.is_inference() and not torch.is_inference_mode_enabled()
        targets = [rank * shard + i if i % 2 else i for i in range(rows)]
        raw_last = logits[-1:].clone()
        packets = []

        def all_gather(packet, receive):
            assert torch.cuda.current_stream() == stream
            packets.append(packet.clone())
            receive.copy_(packet.unsqueeze(0).expand_as(receive))

        engine = object.__new__(Gemma4SM70Engine)
        engine.rank, engine.world = rank, world
        engine.comm = SimpleNamespace(all_gather=all_gather)
        expected = engine._score_rows(logits, targets)
        assert torch.equal(logits[-1:].view(torch.int32), raw_last.view(torch.int32))

        engine.layer_count, engine.layer_marks = 1, None
        engine.target = SimpleNamespace(layers=lambda *args: None, end=lambda state: (logits, None))
        engine._gathered = lambda row: row  # examine the exact raw row forwarded to the TP gather
        engine.part = ({"prompt": True}, None, F_SCORE | F_LOGITS_LAST, targets, False)
        actual, returned_last = engine._layers(1)

        assert engine.part is None
        assert len(packets) == 2 and torch.equal(packets[0].view(torch.int32), packets[1].view(torch.int32))
        assert torch.equal(returned_last.view(torch.int32), raw_last.view(torch.int32))
        consumes = rows > 1024
        assert (returned_last.data_ptr() != logits[-1:].data_ptr()) is consumes
        assert torch.equal(logits[-1:].view(torch.int32), raw_last.view(torch.int32)) is not consumes
        for before, after, dtype in zip(expected, actual, (torch.float32, torch.float32, torch.int64), strict=True):
            before, after = (torch.tensor(values, dtype=dtype) for values in (before, after))
            if dtype == torch.float32:
                before, after = before.view(torch.int32), after.view(torch.int32)
            assert torch.equal(before, after)
