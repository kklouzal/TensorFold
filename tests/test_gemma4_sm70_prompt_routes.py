import pytest


@pytest.mark.parametrize(("experts", "rows", "distribution"), [
    (16, 17, "mixed"), (32, 63, "hot"), (64, 64, "mixed"), (64, 64, "empty"),
    (16, 4096, "hot"), (32, 1024, "mixed"), (64, 4096, "mixed"),
])
def test_prompt_routes_keep_exact_counts_and_top_k_slot_order(experts, rows, distribution):
    torch = pytest.importorskip("torch")

    from tensorfold.families.gemma4.sm70.target import _order_prompt_routes

    rng = torch.Generator().manual_seed(experts + rows)
    local = torch.randint(-1, experts, (rows, 8), generator=rng, dtype=torch.int32)
    if distribution == "hot":
        local[local >= 0] = experts - 1
    elif distribution == "empty":
        local.fill_(-1)
    order, ordered_experts, within_expert, populations = _order_prompt_routes(local, experts)

    groups = [[] for _ in range(experts)]
    for index, expert in enumerate(local.flatten().tolist()):
        if expert >= 0:
            groups[expert].append(index)
    assert populations == [len(group) for group in groups]
    assert order.tolist() == [index for group in groups for index in group]
    assert ordered_experts.tolist() == [expert for expert, group in enumerate(groups) for _ in group]
    assert within_expert.tolist() == [position for group in groups for position in range(len(group))]
