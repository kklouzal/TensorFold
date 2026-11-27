"""SM70 pageable slot-table uploads followed by a real captured decode gather."""

import numpy as np
import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.graphs import SlotPages


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0), reason="needs native SM70"
)
WIDTH = 16384
SLOTS = 6
PAD = SLOTS - 1
ORDER = (2, PAD, 1, 3, 0, 4, PAD)


def changes(width):
    """Updates and independently specified partial upload column counts."""
    maximum = list(range(80000, 80000 + width))
    return (
        (2, (), 0), (1, [31, 17, 13], 3), (2, [44, 55], 2), (1, [71], 3),
        (3, maximum, width), (4, [91, 84], 2), (2, [55, 32, 61, 77, 204], 5),
        (3, [17, 13], width), (2, (), 5), (2, (), 0), (1, list(range(701, 718)), 17),
        (3, (), 2), (4, [99], 2), (2, [167], 1), (1, (), 17),
        (3, maximum[::-1], width), (3, (), width), (0, [508, 362], 2),
        (3, [931, 319, 610], 3), (4, (), 1), (2, (), 1),
    )


@pytest.mark.parametrize("partial", [pytest.param(False, id="full"), pytest.param(True, id="partial")])
def test_native_slot_publication_preserves_captured_board_after_queued_reuse(monkeypatch, partial):
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=device)
    operations = changes(WIDTH)
    board = np.full((SLOTS, WIDTH), -1, dtype=np.int32)
    expected = [board[list(ORDER)].copy()]
    for slot, live, _ in operations:
        board[slot].fill(-1)
        board[slot, :len(live)] = live
        expected.append(board[list(ORDER)].copy())

    with torch.cuda.stream(stream):
        pages = SlotPages(SLOTS, WIDTH, device, partial_publication=partial)
        staged = torch.tensor(ORDER, dtype=torch.int32, device=device)
        req_slot = torch.empty_like(staged)
        gathered = torch.empty((len(ORDER), WIDTH), dtype=torch.int32, device=device)
        observed = torch.empty((len(expected), len(ORDER), WIDTH), dtype=torch.int32, device=device)
        req_slot.copy_(staged)
        torch.index_select(pages.table, 0, req_slot, out=gathered)
    stream.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        # This is the real device copy and table read at the start of Shape.body.
        req_slot.copy_(staged)
        torch.index_select(pages.table, 0, req_slot, out=gathered)

    admitted = []
    real_copy = torch.Tensor.copy_
    table_storage = pages.table.untyped_storage().data_ptr()

    def note_copy(destination, source, non_blocking=False):
        if source.device.type == "cpu" and destination.device == device:
            assert destination.untyped_storage().data_ptr() == table_storage
            assert non_blocking and not source.is_pinned()
            assert source.data_ptr() == pages._row.ctypes.data
            assert source.dtype == destination.dtype == torch.int32
            assert source.numel() == destination.numel()
            admitted.append(source.numel())
        return real_copy(destination, source, non_blocking=non_blocking)

    with monkeypatch.context() as watch, torch.cuda.stream(stream):
        watch.setattr(torch.Tensor, "copy_", note_copy)
        graph.replay()
        observed[0].copy_(gathered)
        for epoch, (slot, live, _) in enumerate(operations, 1):
            pages.set(slot, live)
            graph.replay()
            observed[epoch].copy_(gathered)
        with pytest.raises(ValueError, match="exceed the .* admitted context"):
            pages.set(1, range(WIDTH + 1))
        graph.replay()
    # The same pageable row was immediately reused through the whole tape.
    # Output snapshots are taken on the native stream before each later replay.
    stream.synchronize()

    assert admitted == ([extent for _, _, extent in operations if extent]
                        if partial else [WIDTH] * len(operations))
    np.testing.assert_array_equal(observed.cpu().numpy(), np.stack(expected))
    np.testing.assert_array_equal(gathered.cpu().numpy(), expected[-1])
    np.testing.assert_array_equal(pages.table.cpu().numpy(), board)
