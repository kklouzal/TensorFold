"""The current target binds the private measured-profile drafter without activation."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from tensorfold.families.deepseek_v4.cuda import dspark_graph, dspark_head, dspark_serving, dspark_weights, speculation
from tensorfold.families.deepseek_v4.cuda.weights import Geometry


def test_head_borrows_existing_window_rope():
    table = torch.zeros((16385, 64), dtype=torch.float32)
    weights = SimpleNamespace(layout=dspark_weights.Layout(), markov_head=torch.zeros((1, 256)), first_expert=0,
                              packed=None)
    head = dspark_head.DSparkHead(weights, slots=2, device="cpu", window_rope=table)
    assert head.rope is table
    assert head.ring.shape == (2, dspark_weights.STAGES, dspark_weights.RING, dspark_weights.HEAD_DIM)
    with pytest.raises(ValueError, match="FP32 window RoPE"):
        dspark_head.DSparkHead(weights, slots=2, device="cpu", window_rope=table.half())


def test_prepare_binds_existing_target_and_does_not_install_owner(monkeypatch):
    device = torch.device("cpu")
    geometry = Geometry()
    target = SimpleNamespace(g=geometry, w=SimpleNamespace(embed_first=16160, layers=[None] * geometry.layers),
                             device=device, embed=object(), window_rope=object())
    engine = SimpleNamespace(target=target, context=131072, rank=1, world=8, slots=7, coll=object(),
                             _draft_verify=None)
    weights = SimpleNamespace(
        layout=dspark_weights.Layout(1, 8, 4), stages=[SimpleNamespace(index=i) for i in range(3)],
        markov_head=torch.empty((16160, 256), dtype=torch.bfloat16),
        markov_embed=torch.empty((129280, 256), dtype=torch.bfloat16),
    )
    created = {}

    def build(name):
        def factory(*args, **options):
            created.setdefault(name, []).append((args, options))
            return (name, *args[3:6]) if name == "shape" else name
        return factory

    monkeypatch.setattr(dspark_head, "DSparkHead", build("head"))
    monkeypatch.setattr(speculation, "Speculation", build("transaction"))
    monkeypatch.setattr(dspark_graph, "SpecShape", build("shape"))
    monkeypatch.setattr(dspark_graph, "FixedVerifyOwner", build("owner"))
    prepare = dspark_serving.prepare_verifier

    assert prepare(engine, weights, ((3, 5, 12, None),)) == "owner"
    assert engine._draft_verify is None
    assert created == {
        "head": [((weights,), {"slots": 7, "comm": engine.coll, "device": device,
                               "vocab_first": 16160, "target_embed": target.embed, "window_rope": target.window_rope})],
        "transaction": [((target, 8), {})],        # no copies: a slot's rollback state holds a DSpark block, no more
        # every width at each verify index class below the context, then the context
        "shape": [((engine, "head", "transaction", 3, 5, context),
                   {"use_prepared_embedding": True, "tokens": 12, "menu": None, "copies": None})
                  for context in (32768, 131072)],
        "owner": [((("shape", 3, 5, 32768), ("shape", 3, 5, 131072)), {"copies": None, "plain": ()})],
    }
    created.clear()
    engine.context = 32768
    assert prepare(engine, weights, ((1, 5, 6, None), (2, 4, 10, None))) == "owner"
    assert created["owner"] == [((("shape", 1, 5, 32768), ("shape", 2, 4, 32768)),
                                 {"copies": None, "plain": ()})]
    created.clear()
    assert prepare(engine, weights, ((1, 15, 16, ((2, 6), 0.2)), (2, 5, 12, None))) == "owner"
    copies = created["owner"][0][1]["copies"]              # one table for every slot, the scratch slot included
    assert copies.shape == (7, 1 + dspark_graph.COPY_TOKENS) and (copies == -1).all()
    assert all(options["copies"] is copies for _, options in created["shape"])
    assert created["transaction"] == [((target, 16), {})]
    created.clear()
    weights.layout = dspark_weights.Layout(0, 8, 4)
    with pytest.raises(ValueError, match="rank's head"):
        prepare(engine, weights, ((3, 5, 12, None),))
    assert created == {}
