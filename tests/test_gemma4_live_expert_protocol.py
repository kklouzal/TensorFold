from types import SimpleNamespace

import pytest
from torch import OutOfMemoryError

from tensorfold.cuda.expert_transfer import plan_expert_transfers
from tensorfold.families.gemma4.sm70.expert_live import ExpertMaintenance, LiveExpertPlacement


CURRENT = (tuple(range(8)),)
PROPOSED = ((1, 0, 2, 3, 4, 5, 6, 7),)


class Mover:
    placement = CURRENT
    refuse = False

    def prepare(self, plan):
        if self.refuse:
            raise OutOfMemoryError("not funded")
        return plan.proposed

    def abort(self, movement):
        assert self.placement == CURRENT and movement == PROPOSED

    def apply(self, movement):
        self.placement = movement


def cohort(order):
    owners = []
    for rank in range(8):
        engine = SimpleNamespace(rank=rank, world=8, expert_tensor_parallel_size=1, part=None)
        engine.decoder = SimpleNamespace(broken=None, retire_placement_prefixes=lambda: order.append("retire"))
        engine.fence_expert_placement = lambda: order.append("fence")
        engine.release_expert_host_prefixes = lambda: order.append("drop_host")
        engine.verify_expert_decode_resources = lambda: order.append("verify-graphs")
        engine.expert_memory_sample = order.append
        engine.refresh_expert_decode = lambda: order.append("refresh")
        engine.comm = SimpleNamespace(barrier=lambda: order.append("barrier"))
        owners.append(LiveExpertPlacement(engine, Mover(), epoch=0, operation=91))

    def announce(op, *args):
        assert op == 91
        engine0.replies = [owner.handle(*args) for owner in owners]
        return engine0.replies[0]

    engine0 = owners[0].engine
    engine0.announce = announce
    engine0.pipes = SimpleNamespace(acknowledgments=lambda: engine0.replies[1:])
    return owners


def history(order):
    def commit(plan, *, expected_epoch):
        assert expected_epoch == 0 and plan.proposed == PROPOSED
        order.append("durable")
        return 1

    return SimpleNamespace(validate_live_placement=lambda plan, expected_epoch: expected_epoch == 0,
                           commit_live_placement=commit)


@pytest.mark.parametrize("refused", [False, True])
def test_live_transaction_orders_drains_acknowledgments_and_publication(refused):
    order = []
    owners = cohort(order)
    owners[4].mover.refuse = refused
    plan = plan_expert_transfers(CURRENT, PROPOSED, etp=1)
    assert owners[0].apply(plan, expected_epoch=0, history=history(order)) is not refused
    assert all(owner.prepared is None and owner.nonce == 1 for owner in owners)
    if refused:
        assert order == ["fence", "verify-graphs"] * 8 and all(owner.epoch == 0 for owner in owners)
    else:
        assert order == (["fence", "verify-graphs"] * 8 + ["retire"] +
                         ["fence", "drop_host", "decode-resources-retained", "barrier", "weights-moved", "refresh"]
                         * 8 + ["durable"])
        assert all(owner.epoch == 1 and owner.mover.placement == PROPOSED for owner in owners)


def test_stale_rank_receipt_fails_closed_before_any_move():
    order = []
    owners = cohort(order)
    leader = owners[0]
    engine = leader.engine
    engine.pipes.acknowledgments = lambda: [engine.replies[0], *engine.replies[2:]]
    plan = plan_expert_transfers(CURRENT, PROPOSED, etp=1)
    with pytest.raises(RuntimeError, match="mismatched READY receipt from rank 1"):
        leader.apply(plan, expected_epoch=0, history=history(order))
    assert order == ["fence", "verify-graphs"] * 8 and engine.decoder.broken is not None


def test_wrong_applied_receipt_blocks_sidecar_publication():
    order = []
    owners = cohort(order)
    leader = owners[0]
    engine = leader.engine

    def acknowledgment():
        if leader.epoch == 0:
            return engine.replies[1:]
        return [engine.replies[0], *engine.replies[2:]]

    engine.pipes.acknowledgments = acknowledgment
    plan = plan_expert_transfers(CURRENT, PROPOSED, etp=1)
    with pytest.raises(RuntimeError, match="mismatched APPLIED receipt from rank 1"):
        leader.apply(plan, expected_epoch=0, history=history(order))
    assert all(owner.epoch == 1 for owner in owners)
    assert "durable" not in order and engine.decoder.broken is not None


def test_retained_graph_refresh_failure_blocks_sidecar_publication():
    order = []
    owners = cohort(order)
    leader = owners[0]

    def fail_refresh():
        raise RuntimeError("rank lost admitted KV budget")

    owners[4].engine.refresh_expert_decode = fail_refresh
    plan = plan_expert_transfers(CURRENT, PROPOSED, etp=1)
    with pytest.raises(RuntimeError, match="lost admitted KV budget"):
        leader.apply(plan, expected_epoch=0, history=history(order))
    assert owners[4].epoch == 0 and owners[4].prepared is not None
    assert "durable" not in order and leader.engine.decoder.broken is not None


def test_writer_failure_after_apply_does_not_resume_observer():
    order = []
    owners = cohort(order)
    leader = owners[0]
    engine = leader.engine
    engine._closed = False
    engine.scheduler = SimpleNamespace(request_runtime=lambda publish: publish())
    engine.live_expert_placement = leader
    engine.expert_observer = SimpleNamespace(pause_for_placement=lambda: order.append("pause"),
                                            resume_after_placement=lambda: order.append("resume"))
    state = history(order)
    plan = plan_expert_transfers(CURRENT, PROPOSED, etp=1)
    state.live_recommendation = lambda minimum_routes: (0, plan)

    def refuse_write(*args, **kwargs):
        raise OSError("history disk failure")

    state.commit_live_placement = refuse_write
    worker = ExpertMaintenance(engine, state, minimum_routes=10)
    worker.after_flush()
    assert worker.boundary(False, occupied=1) is True and not order
    with pytest.raises(OSError, match="history disk failure"):
        worker.boundary(False, occupied=0)
    assert all(owner.epoch == 1 for owner in owners)
    assert "pause" in order and "resume" not in order and engine.decoder.broken is not None


def test_duplicate_published_during_refused_move_does_not_hold_again():
    order = []
    owners = cohort(order)
    leader = owners[0]
    engine = leader.engine
    engine._closed = False
    engine.scheduler = SimpleNamespace(request_runtime=lambda publish: publish())
    engine.live_expert_placement = leader
    state = history(order)
    plan = plan_expert_transfers(CURRENT, PROPOSED, etp=1)
    state.live_recommendation = lambda minimum_routes: (0, plan)
    worker = ExpertMaintenance(engine, state, minimum_routes=10)
    engine.expert_observer = SimpleNamespace(pause_for_placement=worker.after_flush,
                                            resume_after_placement=lambda: order.append("resume"))
    owners[4].mover.refuse = True

    worker.after_flush()
    assert worker.boundary(False, occupied=0) is False
    assert worker.boundary(False, occupied=1) is False
    assert all(owner.nonce == 1 and owner.epoch == 0 for owner in owners)
