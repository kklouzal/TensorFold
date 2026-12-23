"""ds41_hc.transition with a router: the routes of its inputs against FP64 routing of the exact inputs and against ds41_route's
launch behind it, itself on fewer tokens and in graphs. test_ds41_sum_transition has the cross-GPU sum's."""

import pytest
import torch
import torch.nn.functional as F
from test_ds41_hc import bits, exact, plain, realistic
from test_ds41_hc import operands as boundary
from test_ds41_route import E, PICKS, SCALE
from test_ds41_route import operands as router_operands

from tensorfold.cuda.sm70 import ds41_gate, ds41_hc, ds41_route

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0),
                                reason="SM70 required")


def router(gate, bias, first=0, count=E, shift=None, **kw):
    return ds41_route.Router(gate, ds41_gate.fp16_shift(gate) if shift is None else shift, bias, PICKS, SCALE, first, count, **kw)


def joined(v, routes, meeting=None):
    """(inputs, the next logits, residual), (ids, weights)."""
    residual, meeting = v["residual"].clone(), ds41_hc.gate("cuda") if meeting is None else meeting
    out, following, routed = ds41_hc.transition(residual, gate=meeting, router=routes, **boundary(v))
    assert meeting.item() % 1024 == 0
    return (out, following, residual), routed


@pytest.mark.parametrize("make", [plain, realistic], ids=["random", "realistic"])
@pytest.mark.parametrize("spread", [0.2, 1.0, 5.0])
def test_routes_are_the_exact_ones_as_often_as_the_launch_behind(make, spread):
    wrong, error = {"joined": 0, "behind": 0}, {"joined": 0.0, "behind": 0.0}
    for tokens in (1, 2, 5, 6, 8, 9, 16, 23, 32, 48, 64):
        for seed in range(3):
            v = make(tokens, 100 * tokens + seed)
            _, gate, bias = router_operands(1, 1000 * tokens + seed, spread)
            score = F.softplus(exact(v, True)[0] @ gate.double().T).sqrt()
            ids = (score + bias.double()).topk(PICKS, dim=1).indices
            want = score.gather(1, ids)
            want = want / want.sum(1, keepdim=True) * SCALE
            residual, meeting = v["residual"].clone(), ds41_hc.gate("cuda")
            out, following = ds41_hc.transition(residual, gate=meeting, **boundary(v))
            state, routed = joined(v, router(gate, bias))
            assert all(torch.equal(bits(a), bits(b)) for a, b in zip(state, (out, following, residual)))
            for name, (got, weights) in (("joined", routed), ("behind", ds41_route.route(out, router(gate, bias), meeting))):
                same = (got == ids).all(1)
                wrong[name] += int((~same).sum())
                if same.any():
                    error[name] = max(error[name], float(((weights.double() - want) / want).abs()[same].max()))
                assert all(len(set(row)) == PICKS for row in got.tolist())
    print(make.__name__, spread, wrong, error)
    assert wrong["joined"] <= wrong["behind"] + 1 and error["joined"] <= 1.1 * error["behind"]


def test_a_token_does_not_depend_on_its_batch_and_ties_take_the_lowest_expert():
    v, (_, gate, bias) = realistic(64, 5), router_operands(1, 3)
    part = lambda a, b: {k: x[a:b].clone() if k in ("residual", "y", "mix") else x for k, x in v.items()}
    ids, weights = joined(v, router(gate, bias))[1]
    for a, b in ((0, 1), (1, 7), (7, 40), (40, 64), (63, 64)):
        got = joined(part(a, b), router(gate, bias))[1]
        assert torch.equal(got[0], ids[a:b]) and torch.equal(bits(got[1]), bits(weights[a:b]))
    v, gate = part(0, 3), gate.clone()
    v["residual"][1], v["y"][1] = 0, 0                            # every logit 0, equal keys without a bias
    gate[200:260] = gate[7]
    ids, weights = joined(v, router(gate, torch.zeros_like(bias)))[1]
    assert ids[1].tolist() == list(range(PICKS)) and torch.allclose(weights[1], torch.full((PICKS,), SCALE / PICKS).cuda())
    v["y"][2, 5] = float("nan")
    broken = joined(v, router(gate, torch.zeros_like(bias)))[1][0]
    assert torch.equal(broken[:2], ids[:2]) and len(set(broken[2].tolist())) == PICKS and int(broken.max()) < E


@pytest.mark.parametrize("scale", [2.0 ** -20, 2.0 ** 20, 2.0 ** 40])
def test_the_residual_s_size_does_not_change_the_routes(scale):
    v, (_, gate, bias) = realistic(6, 9), router_operands(1, 4)
    v["y"] = torch.zeros_like(v["y"])
    small, large = (joined(dict(v, residual=v["residual"] * k), router(gate, bias))[1] for k in (1.0, scale))
    assert torch.equal(small[0], large[0]) and torch.allclose(small[1], large[1], rtol=1e-6)


@pytest.mark.parametrize("placed", [False, True])
@pytest.mark.parametrize("phase", [0, 1, 2])
def test_local_ids_and_counts_are_the_launch_behind_s_in_a_replayed_graph(placed, phase):
    v, (_, gate, bias) = realistic(8, 21), router_operands(1, 17)
    placement = None
    if placed:
        order = torch.randperm(E, generator=torch.Generator().manual_seed(1))
        placement = torch.full((E,), -1, dtype=torch.int32)
        placement[order[:96]] = torch.arange(96, dtype=torch.int32)
        placement = placement.cuda()
    flag = torch.tensor([phase], dtype=torch.int64, device="cuda")
    slots = torch.tensor([4, 0, 5, 2], dtype=torch.int32, device="cuda")          # 5 is the scratch slot
    rows = torch.tensor([0, 0, 0, 1, 2, 3, -1, -1], dtype=torch.int32, device="cuda")
    meeting, counts = ds41_hc.gate("cuda"), {n: torch.zeros(2, 3, E, dtype=torch.int64, device="cuda") for n in "jb"}
    kw = dict(first=96, count=96, expert_to_local=placement, expert_sample=flag, req_slot=slots, token_req=rows,
              scratch_slot=5)
    residual, rest = v["residual"].clone(), boundary(v)
    out, _ = ds41_hc.transition(residual, gate=meeting, **rest)
    want = ds41_route.route(out, router(gate, bias, expert_counts=counts["b"][:, 1], **kw), meeting)
    again, routes = v["residual"].clone(), router(gate, bias, expert_counts=counts["j"][:, 1], **kw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        again.copy_(v["residual"])
        got = ds41_hc.transition(again, gate=meeting, router=routes, **rest)[2]
    counts["j"].zero_()
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(got[0], want[0]) and torch.allclose(got[1], want[1], atol=1e-3)
    assert torch.equal(counts["j"], 20 * counts["b"]) and int(counts["b"].sum()) == (5 * PICKS if phase else 0)
    assert meeting.item() % 1024 == 0


def test_refuses_what_it_cannot_serve():
    v, (_, gate, bias) = plain(2, 1), router_operands(1, 1)
    with pytest.raises(RuntimeError, match="BFloat16"):
        joined(v, router(gate.float(), bias, shift=0))
    without = {k: x for k, x in boundary(v).items() if k not in ("fn", "scale", "base")}
    with pytest.raises(RuntimeError, match="with fn"):
        ds41_hc.transition(v["residual"].clone(), gate=ds41_hc.gate("cuda"), router=router(gate, bias), **without)
