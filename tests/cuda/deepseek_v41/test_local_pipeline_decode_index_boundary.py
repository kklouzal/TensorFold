"""Host-only schedule and exact receipt checks for the native PP2 frontier witness."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeChoice

import local_pipeline_decode_index_boundary as boundary


def test_witness_proves_actual_exclusive_ends_from_two_live_text_cursors():
    lanes = [SimpleNamespace(key=str(i), seed=i, ids=(i + 2,) * 8192) for i in range(5)]
    prompts, seeds = boundary.fixture(lanes)
    assert list(map(len, prompts)) == [32_767, 8192] and seeds == (0, 4)

    class Controller:
        def __init__(self):
            self.live, self.choices, self.observations, self.prompt_ends = {}, {}, [], []

        def attach(self, slot, capacity):
            self.live[slot] = (0, capacity)
            return slot

        def append_prompt(self, slot, ids):
            cursor, cap = self.live[slot]
            assert len(ids) == 8192 and slot == 0
            self.live[slot] = (cursor + len(ids), cap)

        def step(self, inputs):
            slots = tuple(row.handle for row in inputs)
            ordinary = all(slot in self.choices for slot in slots)
            ends, results = [], []
            for row in inputs:
                slot = row.handle
                cursor, cap = self.live[slot]
                end = cursor + len(row.ids)
                assert end < cap
                self.live[slot] = (end, cap)
                if ordinary:
                    assert tuple(row.ids) == (self.choices[slot].token,)
                else:
                    assert len(slots) == 1 and tuple(row.ids) == prompts[slot][cursor:]
                    self.prompt_ends.append(end)
                self.choices[slot] = DecodeChoice(slot + 1, 0.125 + slot)
                ends.append(end)
                results.append(self.choices[slot])
            if ordinary:
                self.observations.append((slots, tuple(ends)))
            return tuple(results)

        def detach(self, slot):
            self.live.pop(slot)

        def stop(self):
            assert not self.live

    owner = Controller()
    result = boundary.drive(owner, prompts, seeds, 1.0)
    assert owner.prompt_ends == [32_767, 8192] and owner.observations == list(boundary.OBSERVATIONS)
    assert list(map(len, result)) == [2, 2, 2, 1] and result[-1] == [[2, "0000903f"]]
    lanes[0].ids = (boundary.IMAGE_TOKEN,) * 8192
    with pytest.raises(ValueError, match="without image"):
        boundary.fixture(lanes)


def receipts(bounded):
    records = []
    for rank in range(8):
        stage = rank // 4
        observations = []
        for i, (slots, ends) in enumerate(boundary.OBSERVATIONS):
            context = boundary.SHORT if bounded and i != 1 else 1_048_576
            observations.append({"slots": list(slots), "ends": list(ends), "context": context,
                                 "selectors": [{"layer": layer, "width": context // (2 if layer < 20 else 1),
                                                "indices": [list(range(512)) for _ in slots]}
                                               for layer in boundary.LAYERS[stage]]})
        records.append({"pid": rank + 8 * bounded, "rank": rank, "commands": 13, "slots_retired": True,
                        "pages_retired": True, "state": {"context": 1_048_576},
                        "model_config_sha256": "config", "owned_layers": list(range(stage * 20, stage * 20 + 20)),
                        "observations": observations, "wire_sha256": "wire", "checkpoint": "checkpoint",
                        "checkpoint_files": [], "slot_grants": [], "source_sha256": {},
                        "native": {"lattice": {"path": "/fixture/kernel", "sha256": "kernel"}},
                        "choices": None if rank else [[[1, "0000003f"]] * n for n in (2, 2, 2, 1)]})
    return records


def test_exact_boundary_receipt_rejects_changed_indices_scores_or_class():
    full, short = receipts(False), receipts(True)
    assert boundary.compare(full, short, "config")["index_rows_compared"] == 160
    wrong = deepcopy(short)
    wrong[7]["observations"][1]["selectors"][0]["indices"][0][0] = 1
    with pytest.raises(ValueError, match="selected indices"):
        boundary.compare(full, wrong, "config")
    wrong = deepcopy(short)
    wrong[0]["choices"][0][0][1] = "0100003f"
    with pytest.raises(ValueError, match="scores"):
        boundary.compare(full, wrong, "config")
    wrong = deepcopy(short)
    wrong[3]["observations"][1]["context"] = boundary.SHORT
    with pytest.raises(ValueError, match="index class and cursor"):
        boundary.compare(full, wrong, "config")
