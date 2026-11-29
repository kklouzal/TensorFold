"""Private PP2 output-stage ring ownership and accepted-prefix rollback."""
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels.kv_pack import ROTOR_ROW
from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import RING
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET
from tensorfold.families.deepseek_v4.cuda.speculation import MAX_ROWS, PipelineWindowRollback
from tensorfold.families.deepseek_v4.cuda.target import BLOCK
from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage


pytestmark = pytest.mark.skipif(not INTERPRET, reason="requires the CPU Triton interpreter")


def output_target():
    stage = LocalPipelineStage(1)
    shape = (3, RING, ROTOR_ROW)
    template = torch.arange(3 * RING * ROTOR_ROW, dtype=torch.int64).reshape(shape).to(torch.uint8)
    rings = [None] * stage.layer_ids.start + [template + i for i in stage.layer_ids]
    return SimpleNamespace(w=SimpleNamespace(stage=stage, tp=4,
                                             layers=[SimpleNamespace(index=i) for i in stage.layer_ids]),
                           device=torch.device("cpu"), slots=3, max_tokens=32, context=1024,
                           hash_state=None, c2={}, rotor_cache=object(),
                           pool=SimpleNamespace(rings=rings, owned={0: [4], 1: [8, 9, 10]},
                                                layout=SimpleNamespace(block_size=BLOCK)))


def step_rows():
    qsl = [0, 3, 5, 6]
    return SimpleNamespace(ids=torch.arange(6), positions=torch.tensor([RING - 1, RING, RING + 1, 20, 21, 0]),
                           token_req=torch.tensor([0, 0, 0, 1, 1, -1], dtype=torch.int32),
                           valid=torch.tensor([True, True, True, True, True, False]),
                           qsl_cpu=qsl, qsl=torch.tensor(qsl, dtype=torch.int32), num_reqs=3,
                           req_slot=torch.tensor([1, 0, 2], dtype=torch.int32),
                           single_token_slots=False, image=None, prefill=[], decode_index=None, spec=None)


def test_output_window_rollback_preserves_accepted_prefix_across_wrap():
    target = output_target()
    rollback = PipelineWindowRollback(target)
    layers = target.w.stage.layer_ids
    step = step_rows()
    assert rollback.nbytes == len(layers) * (8 + 3 * MAX_ROWS * ROTOR_ROW) + 3 * (8 + MAX_ROWS * 8)
    before = {layer: target.pool.rings[layer].clone() for layer in layers}
    with pytest.raises(ValueError, match="pending Step"):
        rollback.backup_ring(20, None)
    rollback.begin(step)
    with pytest.raises(RuntimeError, match="pending PP2 window block"):
        rollback.begin(step)
    with pytest.raises(RuntimeError, match="complete pending block"):
        rollback.commit((2, 0, -1))
    with pytest.raises(ValueError, match="local layer order"):
        rollback.backup_ring(0, step)
    for layer in layers:
        ring = target.pool.rings[layer]
        rollback.backup_ring(layer, step)
        ring[1, [RING - 1, 0, 1]] = layer + 120
        ring[0, [20, 21]] = layer + 100
    for counts in ((3, -1, -1), (4, 0, -1), (2, 0, 0)):
        with pytest.raises(ValueError, match="commit counts"):
            rollback.validate_commit(counts)
        with pytest.raises(ValueError, match="commit counts"):
            rollback.commit(counts)
    recorded = []
    ready = False
    rollback._event = SimpleNamespace(record=recorded.append, query=lambda: ready)
    rollback.validate_commit((2, 0, -1))
    assert recorded == [] and rollback._counts is None
    rollback.commit((2, 0, -1))
    assert recorded == [None] and not rollback.commit_complete() and not rollback.retire()
    with pytest.raises(RuntimeError, match="pending PP2 window block"):
        rollback.begin(step)
    ready = True
    assert rollback.commit_complete()
    with pytest.raises(RuntimeError, match="pending PP2 window block"):
        rollback.begin(step)
    assert rollback.retire()
    for layer in layers:
        before[layer][1, [RING - 1, 0]] = layer + 120
        assert torch.equal(target.pool.rings[layer], before[layer])
    rollback.begin(step)
    rollback.poison()
    with pytest.raises(RuntimeError, match="poisoned"):
        rollback.retire()


@pytest.mark.parametrize("bad", ["offsets", "owners", "slots", "positions", "pages", "scratch"])
def test_window_metadata_requires_a_live_serial_step(bad):
    target = output_target()
    rollback = PipelineWindowRollback(target)
    step = step_rows()
    if bad == "offsets":
        step.qsl[1] = 2
    elif bad == "owners":
        step.token_req[1] = 1
    elif bad == "slots":
        step.req_slot[1] = 1
    elif bad == "positions":
        step.positions[1] += 1
    elif bad == "pages":
        target.pool.owned[1].pop()
    else:
        step.valid[-1] = True
    with pytest.raises(ValueError, match="verify offsets|distinct live slots"):
        rollback.begin(step)
    if bad == "pages":
        target.pool.owned[1].append(10)
    rollback.begin(step_rows())


def test_rollback_refuses_a_foreign_current_device(monkeypatch):
    rollback = PipelineWindowRollback(output_target())
    rollback._device = torch.device("cuda:1")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    with pytest.raises(RuntimeError, match="owning CUDA device to be current"):
        rollback.begin(step_rows())


def test_failed_backup_poisons_the_bound_window_without_releasing_its_step(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import speculation

    class FailedLaunch:
        def __getitem__(self, grid):
            def fail(*args, **kw):
                raise RuntimeError("test backup launch failure")

            return fail

    rollback = PipelineWindowRollback(output_target())
    step = step_rows()
    rollback.begin(step)
    monkeypatch.setattr(speculation, "_ring_backup", FailedLaunch())
    with pytest.raises(RuntimeError, match="backup launch failure"):
        rollback.backup_ring(20, step)
    assert rollback._step is step
    with pytest.raises(RuntimeError, match="poisoned"):
        rollback.begin(step_rows())
