"""Device-free checks of the private layer-29 witness and score join."""

from importlib import import_module
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, "path", [str(ROOT / "tests/cuda"), *sys.path]):
    probe = import_module("gemma4_crl07_final_layer_v")

TeacherForcing = runpy.run_path(ROOT / "src/tensorfold/engine/probabilities.py")["TeacherForcing"]


def authority():
    return tuple(p % 259 for p in range(probe.PROMPT + probe.CONTINUATION))


def witnesses():
    shape = ((0, 1024, 1024, 4, 2, 1024), (7168, 7505, 7680, 30, 4, 7680),
             (7505, 7506, 262400, 4100, 160, 7552), (7512, 7513, 262400, 4100, 160, 7552),
             (7535, 7536, 262400, 4100, 160, 7552))
    selected = []
    for start, end, slots, chunks, splits, visited in shape:
        row = dict(first_pos=start, end_pos=end, slots=slots, chunks=chunks, splits=splits, visited_rows=visited,
                   dtype="torch.float16" if start < probe.PROMPT else "torch.float32", injected_raw_v=False)
        for key in ("q", "k", "stock_v", "raw_v", "pm", "pl", "stock_attention", "raw_v_attention"):
            row[f"{key}_sha256"] = "a" * 64
        selected.append(row)
    return selected, [row | {"injected_raw_v": True} for row in selected]


def pointer(value):
    return NS(data_ptr=lambda: value)


class ProbeGuards(unittest.TestCase):
    def test_actual_table_argument_controls_scope(self):
        stock = NS(qkv_prep=lambda *_: "stock writer", attn=lambda *_: "stock attention")
        target = NS(pool=NS(fk_tab=[pointer(7)] * 5))
        calls = probe._FinalCalls(NS(target=target, slot=0), stock, probe.frames()[0], None)
        args = [None] * 17
        args[10:12] = [pointer(7), pointer(8)]
        self.assertEqual(calls.qkv_prep(*args), "stock writer")
        args[11] = pointer(7)
        calls.finished = True
        with self.assertRaisesRegex(ValueError, "duplicate final-layer stock writer"):
            calls.qkv_prep(*args)
        self.assertEqual(calls.attn(None, None, None, pointer(8)), "stock attention")
        with self.assertRaisesRegex(ValueError, "no fresh writer receipt"):
            calls.attn(None, None, None, pointer(7))

    def test_failure_restores_the_actual_extension_before_return(self):
        ext = object()
        layers = [NS(sliding=i not in probe.FULL_LAYERS) for i in range(30)]
        target = NS(rank=0, world=8, context=262144, alloc=262400, prompt_rows=1024, tap_layers=probe.TAPS,
                    w=NS(layers=layers, expert_width=176), c=NS(moe_width=704, global_head_dim=512),
                    pool=NS(fk_tab=[pointer(7)] * 5, fmt=11, slots=33), frozen=True, ext=ext,
                    _layer_index=[0] * 29 + [4])

        def stock(_state, _stop, _marks):
            self.assertIs(target.ext.ext, ext)
            raise RuntimeError("original lane failure")

        target.layers = stock
        layout = NS(count=1, rows=1024, slots=[0], positions=[0])
        state = {"lay": layout, "rows": 1024, "prompt": True, "logits": "all", "next": 0, "x": object()}
        with patch.object(probe, "crl07_tokens", lambda _: authority()), patch.object(probe, "_require_eager", lambda _: None):
            witness = probe.FinalLayerVProbe(target, None, 0, inject_raw_v=True)
            with self.assertRaisesRegex(RuntimeError, "original lane failure"):
                witness.layers(state, 30)
        self.assertIs(target.ext, ext)
        self.assertEqual(witness.next_frame, 0)
        with self.assertRaisesRegex(RuntimeError, "missing an original frame"):
            witness.finish()

    def test_frozen_selected_receipts_validate_both_arms(self):
        self.assertEqual(sum(f.end - f.start for f in probe.frames() if f.prompt), 7505)
        self.assertEqual(sum(f.end - f.start for f in probe.frames() if not f.prompt), 31)
        self.assertEqual(probe.replay_payload_bytes(probe.frames()[-1]), 680140800)
        stock, raw = witnesses()
        probe.match_receipts(stock, raw)
        raw[0]["k_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "outside the final-layer intervention at 0"):
            probe.match_receipts(stock, raw)


class ScoreJoin(unittest.TestCase):
    def test_only_selected_frozen_positions_can_differ(self):
        tape = authority()
        stock = TeacherForcing(20, tape[:probe.PROMPT], tape[probe.PROMPT:])
        eager = TeacherForcing(20, stock.prompt, stock.forced)
        raw = TeacherForcing(20, stock.prompt, stock.forced)
        # Real TeacherForcing sink schema with inert score values.
        ids, top = list(range(20)), [-0.25] * 20
        for sink in (stock, eager, raw):
            for p in range(1, len(tape)):
                add = sink.add_prompt if p < probe.PROMPT else sink.add
                add([p], [tape[p]], [-1.0], [ids], [top])
                if p >= probe.PROMPT:
                    sink.origins([p], ["prompt-end" if p == probe.PROMPT else (0, 1)])
        raw.rows[7506]["logprob"] = -0.75
        baseline, treatment = witnesses()
        with patch.object(probe, "crl07_tokens", lambda _: tape):
            def join():
                return probe.compare_scores(None, stock, eager, raw, stock_receipts=baseline, raw_receipts=treatment)

            scores = join()
            by_pos = {row["target_pos"]: row for row in scores}
            self.assertEqual(len(scores), 1364)
            self.assertEqual(by_pos[7505]["phase"], "prefill")
            self.assertEqual(by_pos[7506]["delta_raw_v_minus_stock_nats"], -0.25)
            raw.rows[7507]["logprob"] = -0.75
            with self.assertRaisesRegex(ValueError, "nonselected score at 7507"):
                join()
            eager.prompt_rows[1]["logprob"] = -0.75
            with self.assertRaisesRegex(ValueError, "captured control at 1"):
                join()


if __name__ == "__main__":
    unittest.main()
