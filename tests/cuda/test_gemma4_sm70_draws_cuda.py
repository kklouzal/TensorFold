"""Gemma 4 SM70 ``_draw`` on an SM70 GPU against the host sampler: the rows and positions each device draw uses."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
    pytest.skip("an SM70 CUDA device required", allow_module_level=True)

from providerone.cuda import device_sampling as ds
from providerone.cuda import sampling as host
from providerone.cuda.tp_rows import compact_packet
from providerone.engine.exact_sampling import Sampling
from providerone.families.gemma4.sm70 import engine as E

GEMMA_DEFAULT = Sampling(7, temperature=1.0, top_k=64, top_p=0.95)      # the checkpoint's generation_config


def test_draws_use_each_segments_rows_and_positions():
    """``_draw`` on rank 0 of one simulated rank: mixed keyed and top-k segments of a DFlash shape (not a prefix of
    the segments, keyed segment alone consecutive) against the host sampler on the same rows and positions, with the
    starts on the host and, as in a run-ahead round, on the device."""
    n, bucket, vocab = 3, 4, 256
    g = torch.Generator().manual_seed(3)
    local = (torch.randn((bucket * n, vocab), generator=g) * 2).cuda()
    engine = object.__new__(E.Gemma4SM70Engine)
    engine.vocab, engine.rank = vocab, 0
    engine.sampler = ds.DeviceSampler(None, rank=0, world=1, shard=vocab, device="cuda")
    offsets = torch.arange(1, n + 1, device="cuda")
    shape = SimpleNamespace(n=n, gather_all=False, local=local, offsets=offsets,
                            row_index=torch.arange(bucket * n, device="cuda"))
    compact = compact_packet(local, 0)[None]
    keyed = Sampling(5, temperature=0.5, top_k=0, top_p=0.9)
    policies = {0: GEMMA_DEFAULT, 2: keyed, 3: Sampling(6, temperature=1.3, top_k=3, top_p=0.5)}
    entries = [(g, 40 + 9 * g, 1) for g in range(bucket)]
    drawn = sorted(([g, *E.draw_record(s, vocab)] for g, s in policies.items()), key=lambda r: r[1])
    drawn = [(r[0], r[1], r[2:]) for r in drawn]
    tokens, checks, index = engine._draw(shape, compact, drawn, [e[1] for e in entries])
    want = []
    for g, _, _ in drawn:
        want += host.sample_rows(local[g * n:(g + 1) * n], [entries[g][1] + 1 + r for r in range(n)], policies[g])
    assert tokens.tolist() == want
    assert checks.shape == (1, len(drawn) * n, 3)
    assert index.tolist() == [g * n + r for g, _, _ in drawn for r in range(n)]
    again, _, _ = engine._draw(shape, compact, drawn, torch.tensor([e[1] for e in entries], device="cuda"))
    assert again.tolist() == want
