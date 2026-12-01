"""CPU checks for the PP2 native stage profile evidence join."""

from copy import deepcopy
from contextlib import ExitStack
from collections import namedtuple
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from local_pipeline_actual import PROMPT_ROWS, WIRE_ROW_BYTES
from local_pipeline_batch import token_digest
from local_pipeline_http_profile import HttpStageProfile, validate_stage_profiles


MEASURED_IDS = (tuple([7] * PROMPT_ROWS), tuple([8] * PROMPT_ROWS))
MEASURED = tuple((token_digest(ids), seed) for ids, seed in zip(MEASURED_IDS, (71, 81), strict=True))
IDENTITIES = [{"token_sha256": digest, "seed": seed} for digest, seed in MEASURED]


def raw_sample(width):
    def span(start, end, device=True):
        return {"host_ns": [start, end], **({"device_stream_ms": 1.5} if device else {})}

    geometry = {"step_sequence": 20, "command_sha256": "1" * 64, "phase": "decode", "width": width,
                "input_rows": width, "live_slots": 8, "slots": list(range(width)),
                "generations": [1] * width, "positions": [PROMPT_ROWS + 32] * width,
                "dispatch_host_ns": [20, 100]}
    rows = []
    for rank in range(8):
        frame = deepcopy(geometry)
        if rank < 4:
            frame["intervals"] = {"target": span(25, 50), "feedback": span(90, 95, device=False),
                                  "boundary": {**span(55, 65), "peer": rank ^ 4, "bytes": width * WIRE_ROW_BYTES}}
            frame["prepare_boundary"] = 0.25
        else:
            frame["intervals"] = {"boundary": {**span(25, 35), "peer": rank ^ 4, "bytes": width * WIRE_ROW_BYTES},
                                  "target": span(40, 70), "head": span(60, 68),
                                  "sampler": span(71, 88, device=False), "vocab_gather": span(72, 74),
                                  "feedback": span(91, 99, device=False)}
            if rank == 4:
                frame["intervals"]["selector"] = span(75, 87, device=False)
            frame["receive_ready_to_target"] = 0.25
        if rank == 0:
            frame["ack_host_ns"] = [19, 105]
            frame["credit"] = {"round_host_ns": [9, 110], "plan_host_ns": [10, 18],
                               "live_decode": 8, "granted_decode": width, "output_blocked_decode": 8 - width}
        rows.append({"schema": 1, "rank": rank, "max_width": 8, "selector": "sort-free", "frames": [frame]})
    return rows


def transition_samples(credit, intervening):
    rows = [{"schema": 1, "rank": rank, "max_width": 2, "selector": "ordered", "frames": [],
             "credit_capacity": credit, "measured_prompts": deepcopy(IDENTITIES)} for rank in range(8)]
    phases = ["prefill", *(["decode"] if intervening else []), "prefill"]
    for index, phase in enumerate(phases):
        is_last = index == len(phases) - 1
        owner = int(is_last)
        amount = PROMPT_ROWS if phase == "prefill" else 1
        for rank, native in enumerate(raw_sample(1)):
            frame = native["frames"][0]
            offset = 200 * index
            frame.update(step_sequence=32+index, command_sha256=f"{index+1:064x}", phase=phase,
                         input_rows=amount, live_slots=1 if index == 0 else 2, slots=[owner],
                         generations=[2 if owner == 0 else 1], positions=[PROMPT_ROWS + (phase == "decode")],
                         measured_streams=[deepcopy(IDENTITIES[owner])])
            frame["dispatch_host_ns"] = [tick + offset for tick in frame["dispatch_host_ns"]]
            for span in frame["intervals"].values():
                span["host_ns"] = [tick + offset for tick in span["host_ns"]]
            frame["intervals"]["boundary"]["bytes"] = (
                PROMPT_ROWS // 4 if phase == "prefill" else 1) * WIRE_ROW_BYTES
            if rank == 0:
                frame["ack_host_ns"] = [tick + offset for tick in frame["ack_host_ns"]]
                plan = frame["credit"]
                # Credit-two D1 and P2 can share one scheduler plan, whose
                # snapshot is taken before D1 commits its token.
                plan_offset = 200 if intervening and index else offset
                plan["plan_host_ns"] = [tick + plan_offset for tick in plan["plan_host_ns"]]
                plan["round_host_ns"] = [9 + plan_offset, 510 if intervening and index else 110 + offset]
                lanes = [{"slot": 0, "generation": 2, "committed": int(index > 0),
                          "granted": int(not is_last or intervening), "output_blocked": is_last and not intervening}]
                if index:
                    lanes.append({"slot": 1, "generation": 1, "committed": 0,
                                  "granted": 1, "output_blocked": False})
                plan.update(lanes=lanes, live_decode=int(index > 0), granted_decode=int(index > 0 and intervening),
                            output_blocked_decode=int(is_last and not intervening))
            rows[rank]["frames"].append(frame)
    return rows


def client_profile(credit=2):
    dispatch = SimpleNamespace(_live={}, _decode=SimpleNamespace(_leader_only_sampling=False,
                                                                 _ordered_unfiltered_sampling=True,
                                                                 _unsorted_unfiltered_sampling=False))
    return HttpStageProfile(0, None, dispatch, SimpleNamespace(rank=0), max_width=2,
                            measured_prompts=MEASURED, credit_capacity=credit, event=lambda: None)


class ProfileEvidence(unittest.TestCase):
    def test_only_claims_the_actual_observed_width(self):
        partial = validate_stage_profiles(raw_sample(4), 8)
        self.assertEqual(partial["decode_frames_by_width"], {4: 1})
        self.assertFalse(partial["requested_width_exercised"])
        self.assertTrue(validate_stage_profiles(raw_sample(8), 8)["requested_width_exercised"])

    def test_rejects_disagreed_frame_and_unacknowledged_credit(self):
        rows = raw_sample(4)
        rows[7]["frames"][0]["command_sha256"] = "2" * 64
        with self.assertRaisesRegex(ValueError, "frame identity"):
            validate_stage_profiles(rows, 8)
        rows = raw_sample(4)
        rows[0]["frames"][0]["credit"]["granted_decode"] = 3
        with self.assertRaisesRegex(ValueError, "credit and command ACK"):
            validate_stage_profiles(rows, 8)

    def test_rejects_boundary_and_misordered_profile_spans(self):
        rows = raw_sample(4)
        rows[4]["frames"][0]["intervals"]["boundary"]["bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "boundary bytes"):
            validate_stage_profiles(rows, 8)
        rows = raw_sample(4)
        rows[4]["frames"][0]["intervals"]["selector"]["host_ns"] = [65, 68]
        with self.assertRaises(ValueError):
            validate_stage_profiles(rows, 8)

    def test_c2_keeps_both_prefills_and_zero_or_one_early_decodes(self):
        for credit, intervening in ((1, False), (2, True)):
            with self.subTest(credit=credit):
                result = validate_stage_profiles(transition_samples(credit, intervening), 2,
                                                 measured_prompts=MEASURED, credit_capacity=credit)
                self.assertEqual(result["prefill_order"], IDENTITIES)
                self.assertEqual(result["profiled_prefills"], 2)
                self.assertEqual(result["intervening_decode_frames"], int(intervening))

    def test_c2_rejects_gaps_wrong_owner_credit_and_chronology(self):
        edits = {
            "whole-step gap": lambda rows: [row["frames"].pop(1) for row in rows],
            "wrong seed": lambda rows: rows[7]["frames"][0]["measured_streams"][0].update(seed=99),
            "wrong capacity": lambda rows: rows[1].update(credit_capacity=1),
            "unrelated blocked lane": lambda rows: rows[0]["frames"][1]["credit"]["lanes"][1].update(slot=9),
            "wrong generation": lambda rows: [row["frames"][1].update(generations=[9]) for row in rows],
            "bad credit": lambda rows: rows[0]["frames"][1]["credit"]["lanes"][0].update(granted=0),
            "reversed chronology": lambda rows: rows[6]["frames"][1].update(dispatch_host_ns=[20, 400]),
            "overlapping ACK": lambda rows: rows[0]["frames"][1]["ack_host_ns"].__setitem__(0, 104),
        }
        for name, mutate in edits.items():
            with self.subTest(name=name):
                rows = transition_samples(2, True)
                mutate(rows)
                with self.assertRaises(ValueError):
                    validate_stage_profiles(rows, 2, measured_prompts=MEASURED, credit_capacity=2)

    def test_c2_identifies_a_lone_prefill_and_excludes_the_warmup_and_tail(self):
        profile = client_profile()
        handle = namedtuple("Handle", "slot generation")
        warm, first, second = (handle(0, 1), handle(0, 2), handle(1, 1))
        profile.dispatch._live = {warm: SimpleNamespace(prefill_done=False),
                                  first: SimpleNamespace(prefill_done=False),
                                  second: SimpleNamespace(prefill_done=False)}

        def capture(owner, ids, position, *, seed):
            policy = SimpleNamespace(seed=seed, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0)
            return profile._transition_shape((SimpleNamespace(handle=owner, ids=ids),),
                                             (None, (SimpleNamespace(sampling=policy),), (position,), len(ids)))

        self.assertEqual(capture(warm, tuple([4] * PROMPT_ROWS), PROMPT_ROWS, seed=1), (None, None))
        self.assertEqual(capture(first, MEASURED_IDS[0], PROMPT_ROWS, seed=71), ("prefill", MEASURED[0]))
        with self.assertRaisesRegex(ValueError, "sampling seed"):
            capture(first, MEASURED_IDS[0], PROMPT_ROWS, seed=72)
        profile._measured[first] = MEASURED[0]
        self.assertEqual(capture(first, (47,), PROMPT_ROWS + 1, seed=71), ("decode", MEASURED[0]))
        with self.assertRaisesRegex(ValueError, "unexpected forward"):
            capture(first, (47,), PROMPT_ROWS + 2, seed=71)
        self.assertEqual(capture(second, MEASURED_IDS[1], PROMPT_ROWS, seed=81), ("prefill", MEASURED[1]))
        profile._measured[second] = MEASURED[1]
        self.assertEqual(capture(second, (47,), PROMPT_ROWS + 1, seed=81), (None, None))

    def test_c2_credit_observer_retires_leases_if_its_lane_read_fails(self):
        profile = client_profile()
        retired = []
        cleanup = ModuleType("tensorfold.cleanup")
        cleanup.finish = lambda callbacks: [call() for call in callbacks]
        cleanup.raise_failures = lambda *args: self.fail("successful cleanup reported a failure")
        lease = SimpleNamespace(close=lambda: retired.append(True))
        scheduler = SimpleNamespace(decoder=SimpleNamespace(streams=None),
                                     _production_plan=lambda: ([lease], True), _round_requests=lambda: None)
        with patch.dict(sys.modules, {"tensorfold.cleanup": cleanup}), ExitStack() as stack:
            profile._scope = stack
            profile.bind_scheduler(scheduler, SimpleNamespace(capacity=2, last_plan=(0, 0, 0)))
            with self.assertRaises(AttributeError) as caught:
                scheduler._production_plan()
        self.assertEqual(retired, [True])
        self.assertIs(scheduler.decoder._failure, caught.exception)


if __name__ == "__main__":
    unittest.main()
