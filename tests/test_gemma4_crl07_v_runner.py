"""Device-free exercise of the all-eight adapter through original engine methods."""

import ast
from importlib import import_module
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from threading import current_thread
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SM70 = ROOT / "src/tensorfold/families/gemma4/sm70"
with patch.object(sys, "path", [str(ROOT / "tests/cuda"), *sys.path]):
    runner = import_module("gemma4_crl07_v_runner")

OPS = NS(**{key: value for key, value in runpy.run_path(SM70 / "ops.py").items() if key.startswith("OP_")})
BACKEND = NS(F_SCORE=16, F_APPEND=4, F_LOGITS_LAST=2, TRACE=False)
TAPE = tuple(p % 311 for p in range(runner.PROMPT + runner.CONTINUATION))


def methods():
    source = ast.parse((SM70 / "engine.py").read_bytes())
    owner = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "Gemma4SM70Engine")
    chosen = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name in ("_run", "_batch")]
    env = vars(OPS) | vars(BACKEND)
    exec(compile(ast.Module(chosen, []), str(SM70 / "engine.py"), "exec"), env)
    graph = ast.parse((SM70 / "graphs.py").read_bytes())
    shape = next(node for node in graph.body if isinstance(node, ast.ClassDef) and node.name == "Shape")
    [run] = [node for node in shape.body if isinstance(node, ast.FunctionDef) and node.name == "run"]
    exec(compile(ast.Module([run], []), str(SM70 / "graphs.py"), "exec"), env)
    return env


def exercise(rank, role, *, mismatch=False):
    native = methods()
    visits, memory, resolutions = [], [], []
    backend = NS(device="cuda:0")
    pid = 0

    def pointer():
        nonlocal pid
        pid += 1
        return NS(data_ptr=lambda value=pid: value)

    class Shape:
        def __init__(self, owner, mode, count):
            assert (mode, count) == (1, 1)
            self.graph, self.gather_all = None, True
            self.out = self.full_rows = (None, None)
            self.lay, self.ids = NS(dev=pointer()), pointer()

        def stage(self, slots, starts, anchors):
            assert slots == [0] and anchors == [TAPE[starts[0]]]
            self.started = starts[0]

        def body(self):
            visits.append(("eager", self.started))
            return None, None

        run = native["run"]

    original = Shape(None, 1, 1)
    original.graph = NS(replay=lambda: visits.append(("captured", original.started)))
    graphs = NS(MODE_SERIAL=1, Shape=Shape)
    pool = NS(capacity=[0] * 18, full=[None] * 18, fmt=11)

    def attach(slot, size):
        pool.capacity[slot], pool.full[slot] = size, object()

    def gather(local, buffer):
        role_id = local[1]
        buffer.tolist = lambda: [[r, role_id] if not (mismatch and r == 6) else [r, 99] for r in range(8)]

    target = NS(device="cuda:0", pool=pool, alloc=262400, frozen=True, layers=lambda: None)
    e = NS(rank=rank, world=8, expert_tensor_parallel_size=4, streams=16, context_window=262144, prompt_rows=1024,
           host_per_rank=2 << 30, block=3, target=target, head=object(), pad=17,
           comm=NS(all_gather=gather), scheduler=NS(thread=current_thread()) if rank == 0 else None,
           shapes={(1, 1): original}, generate=lambda *_a, **_kw: {}, _attach=attach,
           _forward=lambda *_: visits.append(("prompt", -1)))
    e._run, e._batch = (native[name].__get__(e) for name in ("_run", "_batch"))
    torch = NS(tensor=lambda values, **_: values, empty=lambda *_a, **_k: NS(), int64="int64")
    with patch.object(runner, "crl07_tokens", lambda _: TAPE):
        arm = runner.RankArm(e, role, None, BACKEND, graphs, OPS, object, torch)

    arm.memory_sample = lambda: memory.append("read") or {"inert": True}

    def make_probe(owned, path, slot, inject_raw_v):
        assert owned is target and slot == 0 and rank == 0
        resolutions.append(inject_raw_v)
        return NS(layers=object(), finish=lambda: ("finished",))

    with patch.dict(sys.modules, {"torch": torch}), patch.object(runner, "FinalLayerVProbe", make_probe):
        arm.install()
        stock_layers = target.layers
        e._run(OPS.OP_ATTACH, 0, 7680, 0, 0, [])
        for frame in runner.frames():
            if frame.prompt:
                flags = 16 | 4 | (2 if frame.end == runner.PROMPT else 0)
                e._run(OPS.OP_FORWARD, 0, frame.start, frame.end - frame.start, flags, TAPE[frame.start:frame.end + 1])
            else:
                packet = e._run(OPS.OP_BATCH, 1, 1, 1, 0, [0, frame.start, TAPE[frame.start], 0])
                assert packet == (None, None, (None, None), True)
                assert e.shapes[1, 1] is original
            assert target.layers is stock_layers
    return arm, visits, resolutions, memory


class RunnerTests(unittest.TestCase):
    def test_all_eight_use_the_original_batch_and_distinct_eager_shape(self):
        for role in runner.ROLES:
            for rank in range(8):
                arm, visits, probes, memory = exercise(rank, role)
                mode = "captured" if role == runner.ROLES[0] else "eager"
                self.assertEqual(visits, [("prompt", -1)] * 8 + [(mode, i) for i in range(7505, 7536)])
                self.assertTrue(arm.run.done)
                self.assertEqual(probes, [role == "raw-v"] if rank == 0 and mode == "eager" else [])
                self.assertEqual(len(memory), 10 if rank == 0 else 0)

    def test_rank_mode_disagreement_stops_before_work(self):
        with self.assertRaisesRegex(ValueError, "all-eight crl-07 arm agreement failed"):
            exercise(7, "raw-v", mismatch=True)

    def test_control_rejects_wrong_scores_before_allocation_or_use(self):
        run = runner.TapeRun(TAPE)
        with self.assertRaisesRegex(ValueError, "fresh private"):
            run.attach(0, 7680, False)
        run.attach(0, 7680, True)
        with self.assertRaisesRegex(ValueError, "wrong stock prompt score frame"):
            run.forward(0, 0, 1024, 16, TAPE[:1025], append=4, last=2, score=16)
        frame = run.forward(0, 0, 1024, 20, TAPE[:1025], append=4, last=2, score=16)
        run.commit(frame, "stock-prompt")
        with self.assertRaisesRegex(ValueError, "wrong frozen C1"):
            run.serial(1, 1, 1, 0, [0, 7505, TAPE[7505], 0], 1)

    def test_all_packet_stock_gate_is_sensitive_to_top_values(self):
        captured = NS(role="captured-stock", score={"prefill": [{"top": [[3, -0.5]]}], "decode": []})
        eager = NS(role="eager-stock", score=captured.score)
        runner.stock_pair(captured, eager)
        eager.score = {"prefill": [{"top": [[3, -0.51]]}], "decode": []}
        with self.assertRaisesRegex(ValueError, "before attribution"):
            runner.stock_pair(captured, eager)

    def test_normal_scorer_joins_all_eight_and_complete_leader_bytes(self):
        arm, _, _, _ = exercise(0, "captured-stock")
        packets = {"prefill": [], "decode": []}
        for position in range(1, len(TAPE)):
            row = {"position": position, "id": TAPE[position], "logprob": -0.5,
                   "top": [[token, -0.25] for token in range(20)]}
            if position >= runner.PROMPT:
                row["origin"] = "prompt-end" if position == runner.PROMPT else [0, 1]
            packets["prefill" if position <= runner.PROMPT else "decode"].append(row)
        data = runner.canonical(packets) + b"\n"
        stats = {"driver_free": 99, "driver_total": 200, "allocated": 60, "reserved": 80,
                 "peak_allocated_since_boot": 77, "peak_reserved_since_boot": 90}
        ranks = [{"role": "captured-stock", "rank": rank, "pid": 50 + rank, "slot": 0, "frames": arm.run.journal,
                  "witnesses": [], "memory": [{"first_pos": pos, "before": stats, "after": stats}
                                              for pos in runner.SELECTED] if rank == 0 else [],
                  "score_sha256": sha256(data).hexdigest() if rank == 0 else None} for rank in range(8)]
        document = {"id": "crl-07", **packets}
        quality = {"schema": "tensorfold.quality-run", "version": 1, "backend": "tensorfold", "top": 20,
                   "continuation_limit": 32, "decode_mode": "serial", "tokens_sha256": runner.TAPE_SHA256,
                   "runs": [{"documents": [document]}]}
        wire = {"scorer_sha256": runner.SCORER_SHA, "requests": [{"id": "crl-07", "cached_tokens": 0, "draft": False,
                "drafted": 0, "accepted": 0, "prompt_sha256": sha256(runner.canonical(TAPE[:runner.PROMPT])).hexdigest(),
                "continuation_sha256": sha256(runner.canonical(TAPE[runner.PROMPT:])).hexdigest()}]}

        def join():
            return runner.role_packets("captured-stock", TAPE, ranks, data, quality, wire)

        receipt = join()
        self.assertEqual((len(receipt.score["prefill"]), len(receipt.score["decode"])), (7505, 31))
        ranks[-1]["slot"] = 1
        with self.assertRaisesRegex(ValueError, "wrong all-eight frame"):
            join()
        ranks[-1]["slot"] = 0
        packets["decode"][4]["top"][0][1] = -0.25 - 0.01
        with self.assertRaisesRegex(ValueError, "wire differs"):
            join()


if __name__ == "__main__":
    unittest.main()
