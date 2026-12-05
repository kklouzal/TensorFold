"""DeepSeek-V4.1 graph-capture memory checks and the per-rank memory evidence (/stats kv.memory), on the CPU."""

from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda import engine as E

MIB = 1 << 20


def _segment(pool, stream, total, active):
    return {"segment_pool_id": pool, "stream": stream, "total_size": total, "active_size": active}


def test_prompt_room_counts_free_memory_and_only_the_default_pools_reusable_cache(monkeypatch):
    synced = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: synced.append(True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (1000 * MIB, 32_000 * MIB))
    segments = [
        _segment((0, 0), 0, 20 * MIB, 2 * MIB),       # default pool, this stream: 18 MiB reusable
        _segment([0, 0], 0, 2 * MIB, 0),              # (pool ids may come back as lists)
        _segment((0, 1), 0, 300 * MIB, 4 * MIB),      # a CUDA graph's private pool: kept for its replays
        _segment((0, 0), 7, 50 * MIB, 0),             # another stream's cached blocks
    ]
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda include_traces=True: (
        segments if include_traces is False else pytest.fail("traces are not needed")))
    assert E.prompt_room_bytes() == (1000 + 18 + 2) * MIB
    assert synced


class _Store:
    def __init__(self):
        self.values, self.sets = {}, []

    def set(self, key, value):
        self.sets.append(key)
        self.values[key] = value.encode() if isinstance(value, str) else value

    def check(self, keys):
        return all(key in self.values for key in keys)

    def get(self, key):
        return self.values[key]


def _engine(rank, store, world=3):
    e = object.__new__(E.DS41Engine)
    e.rank, e.world, e.comm = rank, world, SimpleNamespace(store=store)
    e.device_free_min, e._watch_free = None, True
    return e


def test_every_rank_keeps_its_low_watermark_and_followers_publish_only_new_lows(monkeypatch):
    free = [900 * MIB]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free[0], 32_000 * MIB))
    store = _Store()
    leader, follower = _engine(0, store), _engine(2, store)
    for f in (900, 950, 800, 800, 850):
        free[0] = f * MIB
        leader._note_free()
        follower._note_free()
    assert leader.device_free_min == follower.device_free_min == 800 * MIB
    assert store.sets == [E.FREE_MIN_KEY.format(2)] * 2          # 900 then 800: one Store write per new low
    leader.memory_startup = {"startup_spare_bytes": [3300 * MIB, 3400 * MIB, 3350 * MIB]}
    ranks = leader.memory_ranks()
    assert ranks == {"startup_spare_bytes": [3300 * MIB, 3400 * MIB, 3350 * MIB],
                     "device_free_min_bytes": [800 * MIB, None, 800 * MIB]}   # rank 1: no prompt forward yet
    leader.comm = SimpleNamespace(store=None)                        # cohort retired: no Store reading
    assert leader.memory_ranks()["device_free_min_bytes"] == [800 * MIB, None, None]


def test_prompt_forwards_sample_free_memory_only_once_serving(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (calls.append(1) or 500 * MIB, 32_000 * MIB))
    e = _engine(1, _Store())
    e.target = SimpleNamespace(end=lambda state, rows: None)
    e._watch_free = False                                            # startup warm-up forwards
    assert e._end({}, None) is None and not calls and e.device_free_min is None
    e._watch_free = True
    assert e._end({}, None) is None and e.device_free_min == 500 * MIB


def _capture_env(monkeypatch, rooms):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    readings = iter(rooms)
    monkeypatch.setattr(E, "prompt_room_bytes", lambda: next(readings))


def test_decode_capture_charges_the_prompt_room_it_took_and_keeps_the_reserve(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import graphs

    monkeypatch.setattr(graphs, "DecodeGraphs", lambda engine, streams: SimpleNamespace(keys=[(1, streams)]))
    e = _engine(3, _Store())
    _capture_env(monkeypatch, [4500 * MIB, 3900 * MIB])
    assert e._capture_decode_graphs(16, 800 * MIB, 3072 * MIB) == (600 * MIB, 3900 * MIB)
    assert e.graphs.keys == [(1, 16)]
    _capture_env(monkeypatch, [4500 * MIB, 3600 * MIB])
    with pytest.raises(RuntimeError, match=r"rank 3: decode graphs took 900 MiB \(sized 800 MiB\)"):
        e._capture_decode_graphs(16, 800 * MIB, 3072 * MIB)
    _capture_env(monkeypatch, [3500 * MIB, 3000 * MIB])
    with pytest.raises(RuntimeError, match="3000 MiB left for prompt transients, 3072 MiB required"):
        e._capture_decode_graphs(16, 800 * MIB, 3072 * MIB)


def test_verify_capture_charges_its_room_beyond_the_state_and_keeps_the_reserve(monkeypatch):
    e = _engine(5, _Store())
    e._draft_verify = SimpleNamespace(capture=lambda: None)
    e._warm_draft_eager = lambda: None
    e._draft_graph_budget = 800 * MIB
    _capture_env(monkeypatch, [3800 * MIB])
    assert e._capture_draft_graphs(3072 * MIB, before=4400 * MIB, state=51 * MIB) == (549 * MIB, 3800 * MIB)
    _capture_env(monkeypatch, [4000 * MIB, 3150 * MIB])        # a recapture measures its own starting room
    with pytest.raises(RuntimeError, match=r"verify captures took 850 MiB \(sized 800 MiB\)"):
        e._capture_draft_graphs(3072 * MIB)
    _capture_env(monkeypatch, [3900 * MIB, 3100 * MIB])
    assert e._capture_draft_graphs(3072 * MIB) == (800 * MIB, 3100 * MIB)
    _capture_env(monkeypatch, [3800 * MIB, 3071 * MIB])
    with pytest.raises(RuntimeError, match="3071 MiB left, 3072 MiB required"):
        e._capture_draft_graphs(3072 * MIB)


def test_recapture_keeps_the_original_catalogue_allowance_and_reserve(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import graphs

    keys = [(1, 1 << 20)]
    monkeypatch.setattr(graphs, "DecodeGraphs", lambda engine, streams: SimpleNamespace(keys=list(keys)))
    e = _engine(0, _Store())
    e.graphs, e.streams, e._draft_verify = None, 16, None
    e._expert_graph_keys, e._expert_graph_bytes, e._expert_prompt_reserve = tuple(keys), 800 * MIB, 3072 * MIB
    _capture_env(monkeypatch, [4000 * MIB, 3500 * MIB])
    e.recapture_expert_graphs()
    e.graphs = None
    keys.append((2, 1 << 20))
    _capture_env(monkeypatch, [4000 * MIB, 3500 * MIB])
    with pytest.raises(RuntimeError, match="original catalogue"):
        e.recapture_expert_graphs()
