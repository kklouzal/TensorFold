"""Private PP2 output-stage ring ownership and accepted-prefix rollback."""
from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels.kv_pack import ROTOR_ROW
from tensorfold.families.deepseek_v4.cuda.kernels.mu_packed import RING
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET
from tensorfold.families.deepseek_v4.cuda.speculation import MAX_ROWS, PipelineInputSpeculation, PipelineWindowRollback
from tensorfold.families.deepseek_v4.cuda.target import BLOCK, Step, Target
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
                           hash_state=None, c2={}, rotor_cache=SimpleNamespace(status=torch.tensor([0, -2])),
                           pool=SimpleNamespace(rings=rings, owned={0: [4], 1: [8, 9, 10]},
                                                layout=SimpleNamespace(block_size=BLOCK)))


def step_rows():
    qsl = [0, 3, 5, 6]
    return Step(ids=torch.arange(6), positions=torch.tensor([RING - 1, RING, RING + 1, 20, 21, 0]),
                token_req=torch.tensor([0, 0, 0, 1, 1, -1], dtype=torch.int32),
                valid=torch.ones(6, dtype=torch.bool),
                qsl_cpu=qsl, qsl=torch.tensor(qsl, dtype=torch.int32), num_reqs=3,
                req_slot=torch.tensor([1, 0, 2], dtype=torch.int32),
                block_table=torch.tensor([[8, 9, 10], [4, -1, -1], [-1, -1, -1]], dtype=torch.int32),
                prefill=[], decode_index=None)


def test_output_window_rollback_preserves_accepted_prefix_across_wrap():
    target = output_target()
    rollback = PipelineWindowRollback(target)
    layers = target.w.stage.layer_ids
    step = step_rows()
    assert rollback.nbytes == len(layers) * (8 + 3 * MAX_ROWS * ROTOR_ROW) + 3 * (8 + MAX_ROWS * 8)
    before = {layer: target.pool.rings[layer].clone() for layer in layers}
    with pytest.raises(ValueError, match="pending Step"):
        rollback.backup_ring(20, None)
    original = step
    step = rollback.begin(original)
    assert original.valid[-1].item() and not step.valid[-1].item()
    with pytest.raises(ValueError, match="pending Step"):
        rollback.backup_ring(20, original)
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
        step.token_req[-1] = 0  # Scratch span points at an actually live request.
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
    step = rollback.begin(step_rows())
    monkeypatch.setattr(speculation, "_ring_backup", FailedLaunch())
    with pytest.raises(RuntimeError, match="backup launch failure"):
        rollback.backup_ring(20, step)
    assert rollback._step is step
    with pytest.raises(RuntimeError, match="poisoned"):
        rollback.begin(step_rows())


def input_target():
    target = Target.__new__(Target)
    target.__dict__.update(vars(output_target()))
    target.w.stage = LocalPipelineStage(0)
    target.pool.rings = target.pool.rings[20:]

    class Hash:
        slots, max_tokens = 2, target.max_tokens
        history = torch.empty(2, 4, dtype=torch.int64)
        err = torch.zeros(1, dtype=torch.int32)

        def __call__(self, ids, positions, valid, *_meta):
            assert not valid[-1].item()
            return None

    target.hash_state = Hash()
    target.c2 = {layer: SimpleNamespace(err=torch.zeros(1, dtype=torch.int32)) for layer in (2, 8, 14)}
    target.w.layers = [SimpleNamespace(index=i, owns_kv=i in target.c2, ratio=0 if i < 2 else 2)
                       for i in target.w.stage.layer_ids]
    target.g = SimpleNamespace(hc=4)
    target.engram_trace = None
    target.embed = lambda ids: torch.zeros(ids.numel(), 2, dtype=torch.float16)
    target._initial_state = lambda step, *_args: {"step": step}
    return target


@pytest.mark.parametrize("input_stage", [False, True])
@pytest.mark.parametrize("bad", ["foreign", "reordered", "padding", "scratch", "dtype", "short", "rows", "stride"])
def test_verify_page_table_must_match_attached_stage_slots(monkeypatch, input_stage, bad):
    from tensorfold.families.deepseek_v4.cuda import speculation

    if input_stage:
        monkeypatch.setattr(speculation, "Speculation", lambda _target: object())
        owner = PipelineInputSpeculation(input_target())
    else:
        owner = PipelineWindowRollback(output_target())
    step = step_rows()
    if bad == "foreign":
        step.block_table[0, 1] = 4  # Page 4 belongs to the other live slot.
    elif bad == "reordered":
        step.block_table[0] = torch.tensor([9, 8, 10], dtype=torch.int32)
    elif bad == "padding":
        step.block_table[1, 2] = 8
    elif bad == "scratch":
        step.block_table[2, 0] = 4
    elif bad == "dtype":
        step.block_table = step.block_table.to(torch.int64)
    elif bad == "short":
        step.block_table = step.block_table[:, :2].contiguous()
    elif bad == "rows":
        step.block_table = step.block_table[:2]
    else:
        step.block_table = step.block_table.T
    with pytest.raises(ValueError, match="page table"):
        owner.begin(step)
    correct = step_rows()
    assert owner.begin(correct).block_table is correct.block_table


def test_input_speculation_uses_the_existing_temporal_owners_in_layer_order(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import speculation

    target = input_target()
    step = step_rows()
    # The agreed Step can have trailing page-table padding after its request slots.
    step.req_slot = torch.cat((step.req_slot, torch.full((8,), 2, dtype=torch.int32)))
    values = torch.zeros(step.ids.numel(), 512, dtype=torch.float32)
    scores = torch.ones_like(values)
    calls = []

    class StockOwner:
        def __init__(self, actual):
            assert actual is target and actual.hash_state is target.hash_state and actual.c2 is target.c2
            self.nbytes = 42

        def snapshot_hash(self, actual):
            assert actual is step
            calls.append("hash")

        def snapshot_c2(self, layer, actual_values, actual_scores, actual_step):
            assert actual_values is values and actual_scores is scores and actual_step is step
            calls.append(("c2", layer))

        def backup_ring(self, layer, actual):
            assert actual is step
            calls.append(("window", layer))

        def commit(self, slots, counts):
            assert slots.data_ptr() == step.req_slot.data_ptr() and slots.tolist() == [1, 0, 2]
            assert counts.tolist() == [2, 0, -1]
            calls.append("commit")

    monkeypatch.setattr(speculation, "Speculation", StockOwner)
    owner = PipelineInputSpeculation(target)
    assert owner.nbytes == 42
    step.spec = owner
    original = step
    step = owner.begin(original)
    with pytest.raises(RuntimeError, match="PP2 C2 must snapshot"):
        owner.snapshot_c2(2, values, scores, step)
    with pytest.raises(ValueError, match="pending Step"):
        target.begin_pipeline_verify(original)
    with pytest.raises(ValueError, match="requires begin_pipeline_verify"):
        target.begin(step)
    assert target.begin_pipeline_verify(step)["step"] is step
    with pytest.raises(RuntimeError, match="Engram must snapshot once"):
        owner.snapshot_hash(step)
    for layer in target.w.stage.layer_ids:
        if layer in target.c2:
            with pytest.raises(ValueError, match="FP32 values and scores"):
                owner.snapshot_c2(layer, values.half(), scores, step)
            owner.snapshot_c2(layer, values, scores, step)
        owner.backup_ring(layer, step)
    ordered = ["hash"]
    for layer in target.w.stage.layer_ids:
        if layer in target.c2:
            ordered.append(("c2", layer))
        ordered.append(("window", layer))
    owner.validate_commit((2, 0, -1))
    assert calls == ordered
    owner.commit((2, 0, -1))
    assert owner.commit_complete() and owner.retire()
    assert calls == [*ordered, "commit"]


def test_input_window_requires_the_c2_snapshot_before_overwrite(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import speculation

    saved = []

    def backend(target):
        return SimpleNamespace(snapshot_hash=lambda step: None, backup_ring=lambda layer, step: saved.append(layer))

    monkeypatch.setattr(speculation, "Speculation", backend)
    owner = PipelineInputSpeculation(input_target())
    step = owner.begin(step_rows())
    owner.snapshot_hash(step)
    for layer in (0, 1):
        owner.backup_ring(layer, step)
    with pytest.raises(RuntimeError, match="requires its Engram and C2 snapshots"):
        owner.backup_ring(2, step)
    assert saved == [0, 1]
    with pytest.raises(RuntimeError, match="poisoned"):
        owner.validate_commit((2, 0, -1))


@pytest.mark.parametrize("source", ["rotor", "engram", "c2"])
@pytest.mark.parametrize("phase", ["pre-commit", "post-commit"])
def test_sticky_stage_status_blocks_commit_or_completion(monkeypatch, source, phase):
    from tensorfold.families.deepseek_v4.cuda import speculation

    target = input_target()
    flags = {"rotor": target.rotor_cache.status, "engram": target.hash_state.err,
             "c2": target.c2[2].err}[source]
    submitted = []

    def commit(slots, counts):
        submitted.append(counts.tolist())
        if phase == "post-commit":
            flags[0] = 4

    backend = SimpleNamespace(snapshot_hash=lambda step: None, backup_ring=lambda layer, step: None,
                              snapshot_c2=lambda layer, values, scores, step: None, commit=commit)
    monkeypatch.setattr(speculation, "Speculation", lambda target: backend)
    owner = PipelineInputSpeculation(target)
    step = owner.begin(step_rows())
    values = torch.zeros(step.ids.numel(), 512, dtype=torch.float32)
    owner.snapshot_hash(step)
    for layer in target.w.stage.layer_ids:
        if layer in target.c2:
            owner.snapshot_c2(layer, values, values, step)
        owner.backup_ring(layer, step)
    if phase == "pre-commit":
        flags[0] = 4
        with pytest.raises(RuntimeError, match="pre-commit rejected sticky"):
            owner.validate_commit((2, 0, -1))
        assert submitted == []
    else:
        owner.commit((2, 0, -1))
        with pytest.raises(RuntimeError, match="post-commit rejected sticky"):
            owner.commit_complete()
        assert submitted == [[2, 0, -1]]
    assert owner._step is step
    with pytest.raises(RuntimeError, match="poisoned"):
        owner.retire()
