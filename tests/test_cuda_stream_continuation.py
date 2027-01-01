"""CUDA request continuation and emission over actual native-free Stream state."""
import unittest

from providerone.cuda.streams import Stream


class Continuation(unittest.TestCase):
    def stream(self, *, count=8):
        emitted = []
        stream = Stream([10], count, emit=lambda ids: emitted.extend(ids))
        return stream, emitted

    def test_yielded_stream_continues_from_its_prompt_and_sent_tokens(self):
        """The sent tokens become context: the continuation writes only what follows, with the rest of the
        allowance and the same sampling (its keys follow absolute positions, which the prompt carries)."""
        stream, emitted = self.stream()
        sampling = object()
        stream.sampling, stream.session, stream.profile_epoch = sampling, "s", 3
        stream.take([97])
        stream.take([98, 99])
        continued = stream.continued()
        self.assertIs(continued.sampling, sampling)
        self.assertEqual((continued.prompt, continued.count, continued.out), ([10, 97, 98, 99], 5, []))
        self.assertFalse(continued.publish)                 # a prompt with reply tokens keeps no prompt point
        self.assertIs(continued.emit, stream.emit)
        self.assertEqual((continued.session, continued.profile_epoch), ("s", 3))
        self.assertEqual(continued.committed_output_tokens, 3)
        continued.take([100])
        self.assertEqual(emitted, [97, 98, 99, 100])        # every token once
        self.assertEqual(continued.committed_output_tokens, 4)
        continued.take([101, 102, 103, 104])
        self.assertTrue(continued.done)                     # at the original allowance: 8 reply tokens in all
        self.assertEqual(emitted, [97, 98, 99, 100, 101, 102, 103, 104])
        self.assertEqual(continued.stats()["committed_output_tokens"], 8)

    def test_repeated_preemption_extends_the_prompt_each_time(self):
        stream, _ = self.stream()
        stream.take([97, 98])
        again = stream.continued()
        again.take([99])
        third = again.continued()
        self.assertEqual((third.prompt, third.count, third.committed_output_tokens), ([10, 97, 98, 99], 5, 3))

    def test_continuation_counts_sent_tokens_as_reply_for_penalties(self):
        from providerone.engine.penalties import History, Penalties

        stream, _ = self.stream()
        stream.penalties, stream.history = Penalties(frequency=1.0, repetition=1.5), object()
        stream.take([97, 97])
        continued = stream.continued()
        self.assertEqual(continued.penalties.prompt_length, 1)
        self.assertIsNone(continued.history)                # the decoder's admit rebuilds it from the prompt
        history = History(continued.penalties, continued.prompt)
        self.assertEqual(history.count(97), 2)              # as the uninterrupted reply's history
        self.assertEqual(history.count(10), 0)
        # A gate's continuation already names its request prompt: that length stays.
        gated = Stream([10, 11, 12], 8, penalties=Penalties(frequency=1.0, prompt_length=1))
        gated.take([97])
        self.assertEqual(gated.continued().penalties.prompt_length, 1)

    def test_stop_boundary_callback_sees_the_sent_tokens_as_its_prefix(self):
        seen = []
        stream, _ = self.stream()
        stream.token_limit = lambda new, prefix: (seen.append((list(new), list(prefix))), (len(new), False))[1]
        stream.take([97, 98])
        continued = stream.continued()
        continued.out = [99]
        self.assertEqual(continued.token_limit([100], continued.out), (1, False))
        self.assertEqual(seen, [([100], [97, 98, 99])])

    def test_normal_eos_and_client_stop_keep_original_emit_api(self):
        stream, emitted = self.stream()
        stream.take([97], eos=[97])
        self.assertEqual(emitted, [97])
        self.assertTrue(stream.done)
        self.assertIsNone(stream.error)
        stream, emitted = self.stream()
        stream.emit = lambda ids: (emitted.extend(ids), True)[1]
        stream.take([97, 98])
        self.assertEqual(emitted, [97, 98])
        self.assertTrue(stream.done)
        self.assertIsNone(stream.error)

    def test_callback_failure_preserves_original_exception_identity(self):
        primary = RuntimeError("client failed")
        stream, _ = self.stream()

        def failure(ids):
            raise primary

        stream.emit = failure
        with self.assertRaises(RuntimeError) as caught:
            stream.take([97])
        self.assertIs(caught.exception, primary)
        self.assertEqual(stream.out, [97])

    def test_normal_terminal_check_keeps_its_original_order_after_callback(self):
        stream, emitted = self.stream()

        def update(ids):
            emitted.extend(ids)
            stream.count = 1

        stream.emit = update
        stream.take([97])
        self.assertTrue(stream.done)
        self.assertEqual(emitted, [97])

    def test_the_first_token_alone_leaves_the_interpreter_to_the_thread_that_writes_it(self):
        from unittest import mock

        from providerone.cuda import streams

        stream, emitted = self.stream()
        with mock.patch.object(streams.time, "sleep", side_effect=lambda seconds: emitted.append(("pause", seconds))):
            stream.take([5])
            stream.take([6])
        self.assertEqual(emitted, [5, ("pause", streams.FIRST_TOKEN_PAUSE_S), 6])

    def test_stream_cancelled_while_filling_reports_no_decode_time(self):
        # A filling stream never took a token; its cancel sets ``finished`` to the host clock. decode_s must not
        # become that clock value (it folds into /stats, /health and the decode histogram).
        stream, _ = self.stream()
        stream.done, stream.finished = True, 12345.0
        self.assertEqual(stream.stats()["decode_s"], 0.0)
        stream.started, stream.first_taken, stream.finished = 99.5, 100.0, 100.5
        self.assertEqual(stream.stats()["decode_s"], 0.5)          # from the first token taken
        resumed = Stream([10], 8, carry=stream.stats())     # a preempted stream's continuation cancelled filling
        resumed.finished = 12345.0
        self.assertEqual(resumed.stats()["decode_s"], 0.5)

    def test_a_reply_keeps_the_admission_record_of_its_own_prompt(self):
        stream, _ = self.stream()
        self.assertNotIn("host_entries", stream.stats())    # a decoder that records none
        stream.admission = {"image": True, "host_entries": 9, "host_scan_s": 0.004}
        stream.take([97])
        rest = stream.continued()
        rest.admission = {"image": False, "host_entries": 8, "host_scan_s": 0.001}
        got = rest.stats()
        self.assertEqual((got["image"], got["host_entries"], got["host_scan_s"]), (True, 9, 0.004))


if __name__ == "__main__":
    unittest.main()


def test_the_done_line_tells_image_prompts_and_what_an_admission_walked(capsys):
    from types import SimpleNamespace

    from providerone.cuda.server import print_done

    def line(stats):
        print_done("r", 5, 0, False, [1, 2], "stop", {"admit_s": 0.01, **stats}, SimpleNamespace(first=None, started=None))
        return capsys.readouterr().out
    assert " admit=0.010s image=True host_entries=3000 host_scan=0.0071s prefill=" in line(
        {"image": True, "host_entries": 3000, "host_scan_s": 0.00712})
    assert " admit=0.010s image=False prefill=" in line({"image": False})        # no host tier
    assert " admit=0.010s  prefill=" not in line({}) and "image=" not in line({})   # other engines: as before
