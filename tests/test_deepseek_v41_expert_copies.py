"""The second copies of a layer's busiest experts (``expert_copies``): which, where they land, and what the ranks agree on."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tensorfold.families.deepseek_v4.cuda import expert_copies as copies  # noqa: E402

EXPERTS, SLOTS, LAYERS = 384, 192, 3


def test_the_other_groups_busiest_experts():
    placement = ((4, 1, 2, 3, 0, 5, 6, 7),)
    assert copies.busiest(((9, 2, 5, 1, 5, 7, 7, 0),), placement, group_slots=4) == (((0, 5), (2, 4)),)     # ties: lowest id
    assert copies.busiest(((0,) * 8,), placement, group_slots=4) == (((0, 5), (1, 2)),)                     # no history yet


def test_every_rank_gets_the_same_split_and_its_partners_bytes(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device: SimpleNamespace(synchronize=lambda: None))
    generator = torch.Generator().manual_seed(0)
    placement = tuple(tuple(torch.randperm(EXPERTS, generator=generator).tolist()) for _ in range(LAYERS))
    shares = torch.rand(LAYERS, EXPERTS, generator=generator).tolist()
    history = SimpleNamespace(snapshot=lambda: ((None, shares), None))
    sent, chosen, engines = {}, [], []

    def bytes_of(layer, expert, lane, bank):       # what a rank's slice of an expert holds
        return torch.tensor([layer, expert % 256, expert // 256, lane, bank], dtype=torch.uint8)

    for rank in range(8):
        group, lane = divmod(rank, 4)
        layers = []
        for index, row in enumerate(placement):
            banks = [torch.zeros(SLOTS + copies.COPIES, 5, dtype=torch.uint8) for _ in range(3)]
            for slot, expert in enumerate(row[group * SLOTS:(group + 1) * SLOTS]):
                for bank, tensor in enumerate(banks):
                    tensor[slot] = bytes_of(index, expert, lane, bank)
            layers.append(SimpleNamespace(index=index, exp_banks=tuple(banks), exp_place=torch.zeros(EXPERTS, dtype=torch.int32)))

        def exchange(sends, received, peer, rank=rank):
            sent.setdefault((rank, peer), []).append(([t.clone() for t in sends], received))

        def gather(values, rank=rank):              # rank 0 comes first and decides
            assert rank == 0 or not any(values)
            chosen.append(values)
            return [chosen[0]]

        weights = SimpleNamespace(rank=rank, group=group, local_experts=range(SLOTS), expert_tensor_parallel_size=4, layers=layers)
        engines.append(SimpleNamespace(w=weights, rank=rank, _gather_ints=gather, comm=SimpleNamespace(
            device="cpu", exchange=exchange, check=lambda: None)))
    engines[0].expert_observer = SimpleNamespace(history=history)
    for engine in engines:
        copies.renew(engine, placement)
    for (rank, peer), calls in sent.items():
        for (_, received), (data, _) in zip(calls, sent[peer, rank], strict=True):
            for target, source in zip(received, data, strict=True):
                target.copy_(source)

    picks = copies.busiest(shares, placement, group_slots=SLOTS)
    for engine in engines:
        group, lane = divmod(engine.w.rank, 4)
        for layer in engine.w.layers:
            place, partner = layer.exp_place.tolist(), engines[(engine.w.rank + 4) % 8].w.layers[layer.index].exp_place.tolist()
            held = {expert: (word & 1023) - 1 for expert, word in enumerate(place) if word}
            assert set(held) == {*placement[layer.index][group * SLOTS:(group + 1) * SLOTS], *picks[layer.index][group]}
            for expert, slot in held.items():
                for bank, tensor in enumerate(layer.exp_banks):
                    assert torch.equal(tensor[slot], bytes_of(layer.index, expert, lane, bank))
            twice = {expert: word >> 10 for expert, word in enumerate(place) if word >> 10}
            assert twice == {expert: k + 1 for k, expert in enumerate((*picks[layer.index][0], *picks[layer.index][1]))}
            assert twice == {expert: word >> 10 for expert, word in enumerate(partner) if word >> 10}
