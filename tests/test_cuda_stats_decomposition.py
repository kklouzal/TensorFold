"""The reply's TTFT decomposition (stats_version 3) over the real lane scheduler and HTTP server, on a fake decoder
whose admission, prefill and first sample take known host times: the parts are contiguous and sum to ttft_s."""

import json
import threading
import time

import pytest

pytest.importorskip("jinja2")

from providerone.cuda import health
from providerone.cuda.memory_gate import NoRoom
from providerone.cuda.scheduler import Scheduler
from providerone.server import metrics
from tests.test_cuda_server_disconnect import MESSAGES, app_for, post, serving

ADMIT, PREFILL, SAMPLE, ROUND = 0.02, 0.03, 0.01, 0.002
PARTS = ("prepare_s", "queue_s", "admit_s", "fill_wait_s", "prefill_wall_s", "first_token_s", "deliver_s")


class Filling:
    """A decoder whose admission, one-chunk prefill and first sample sleep known times (marks as the SM70 ones)."""

    def __init__(self):
        self.streams, self.filling, self.next = {}, [], 0
        self.other = None                          # an earlier request still holding memory: once, the first round

    def live(self):
        return len(self.streams) + len(self.filling) + (self.other is not None)

    def admit(self, s):
        time.sleep(ADMIT)
        if self.other is None and s.sid == 0 and not self.next:     # the first attempt finds no room: held
            self.other, self.next = "held", 1
            raise NoRoom("a live stream holds the memory")
        s.sid, self.next = self.next, self.next + 1
        self.filling.append(s)

    def round(self):
        time.sleep(ROUND)
        self.other = None                          # that stream finished: the held request is admitted next
        done = []
        for s in list(self.streams.values()):
            s.counted(1)
            s.take([ord("x")])
            done += [s] if s.done else []
        if self.filling:
            s = self.filling.pop(0)
            s.fill_started = time.perf_counter()
            time.sleep(PREFILL)
            s.started = s.ready = time.perf_counter()     # the last chunk's result read, its logits ready
            self.streams[s.sid] = s
            time.sleep(SAMPLE)
            s.take([ord("a")])
            done += [s] if s.done else []
        return done

    def finish(self, done):
        for s in done:
            self.streams.pop(s.sid, None)

    def drop(self):
        live, self.streams, self.filling = [*self.streams.values(), *self.filling], {}, []
        return live


class Engine:
    eos = (0,)
    concurrent = True

    def __init__(self):
        self.decoder = Filling()
        self.scheduler = Scheduler(self.decoder, max_streams=1)
        self.scheduler.start()

    def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True, **_):
        return self.scheduler.submit(list(prompt), max_tokens, sampling, draft, on_tokens)


@pytest.mark.parametrize("stream", [False, True])
def test_ttft_decomposes_into_contiguous_parts(tmp_path, stream):
    engine = Engine()
    app = app_for(tmp_path, engine)
    try:
        with serving(app) as port:
            status, text = post(port, {"messages": MESSAGES, "max_tokens": 6, "stream": stream})
    finally:
        engine.scheduler.close()
    assert status == 200, text[:300]
    if stream:
        frames = [json.loads(line[6:]) for line in text.splitlines()
                  if line.startswith("data: {") and '"providerone"' in line]
        stats = frames[-1]["providerone"]
    else:
        stats = json.loads(text)["providerone"]
    assert stats["stats_version"] == 3 and "_first_token_at" not in stats
    assert all(stats[key] >= 0 for key in PARTS)
    assert stats["admit_s"] >= 2 * ADMIT                   # the held attempt's lookup is admission work, not waiting
    assert stats["prefill_wall_s"] >= PREFILL and stats["first_token_s"] >= SAMPLE
    total = sum(stats[key] for key in PARTS)
    # contiguous boundaries: only the host's submission work and 4-decimal rounding are outside the parts
    assert total == pytest.approx(stats["ttft_s"], abs=0.005), {key: stats[key] for key in (*PARTS, "ttft_s")}
    # decode starts after the first token is taken: 5 tokens over 5 rounds
    assert stats["decode_s"] >= 5 * ROUND and stats["decode_tps"] == pytest.approx(5 / stats["decode_s"], rel=0.02)
    assert metrics.of(app).prepare.n == 1                  # request_prepare_time_seconds
    assert health.of(app).counters.requests == 1
