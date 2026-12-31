"""Which row count a verify frame runs when a lane's drafts are tested by rejection (``dspark_graph.stepwise_size``).

A tested draft may not be verified, or left out, for what it is. ``law`` adds up every pair of draft sequences of two lanes, with
drafts copied from a staged text behind the head's, and compares the joint law of both replies with the target's: exact for the
stepwise choice, wrong for one that reads every confidence and for one that reads the copies too early. The layout kernel itself
runs here too, compiled for the CPU with one fiber a thread, in the enumeration and against the torch statement on random frames."""

import ctypes
import itertools
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from providerone.families.deepseek_v4.cuda.dspark_graph import (
    COPY_BREAK, COPY_PRICE, COPY_TOKENS, REJECT_ROW, StagedCopies, chosen_size, extended_drafts, shared_rows, stepwise_size,
)
from providerone.families.deepseek_v4.cuda.engine import COPY_DEPTH, DRAFT_ROWS, verify_shapes

V, OWN, DEPTH = 3, 3, 5             # tokens; the head's drafts of a lane; with copied ones
N = OWN + 1                         # the reply's first tokens that are compared: later ones are the target's own draws
KEYED, TOKEN, BLOCK = 0, 1, 2       # a lane's flag
SCRATCH = 99

SHIM = r'''
#undef _FORTIFY_SOURCE
#include <setjmp.h>
#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
#define __global__ static
#define __shared__ static
#define __syncthreads() (waiting = true, _setjmp(at[threadIdx.x]) ? (void)0 : _longjmp(home, 1))
#define __threadfence_system() ((void)0)
using std::max; using std::min;
struct uint4 { unsigned x, y, z, w; };
typedef int cudaError_t; typedef void* cudaStream_t;
#include "launch.h"
static struct { int x; } threadIdx;
static jmp_buf home, at[ds41_round::kThreads];
static ucontext_t begin[ds41_round::kThreads];
static bool waiting;
namespace ds41_round {
KERNEL
}
static ds41_round::Layout args;
static void body() {
  ds41_round::layout_kernel(args);
  _longjmp(home, 1);
}
// 0, or 1 when only some of the threads reached a barrier
extern "C" int run(const ds41_round::Layout* a, int backwards) {
  using namespace ds41_round;
  static std::vector<char> stacks(kThreads * 65536);
  args = *a;
  for (int t = 0; t < kThreads; ++t) {
    getcontext(&begin[t]);
    begin[t].uc_stack.ss_sp = &stacks[t * 65536];
    begin[t].uc_stack.ss_size = 65536;
    makecontext(&begin[t], body, 0);
  }
  for (volatile int round = 0, reached = kThreads; reached; round = 1) {
    reached = 0;
    for (volatile int i = 0; i < kThreads; i = i + 1) {
      threadIdx.x = backwards ? kThreads - 1 - i : i;
      waiting = false;
      if (!_setjmp(home)) {
        if (round) _longjmp(at[threadIdx.x], 1);
        setcontext(&begin[threadIdx.x]);
      }
      reached = reached + waiting;
    }
    if (reached && reached != kThreads) return 1;
  }
  return 0;
}
// The fields that the tests set, by name rather than by offset.
extern "C" int layout(const int64_t* drafts, const float* confidence, const float* steady, const int64_t* copies,
                      const int64_t* since, int64_t* staged, const int* size, int sizes, float price, int lanes, int own, int depth, int64_t scratch,
                      int copy_tokens, float copy_break, float copy_price, int forced, int64_t* kept, bool* flags, int* qsl, int backwards) {
  std::vector<int64_t> ids(256), positions(256), owners(256), row_of(lanes * (depth + 1));
  std::vector<int> request(256);
  bool valid[256];
  ds41_round::Layout a{};
  a.drafts = drafts, a.confidence = confidence, a.draft_stride = a.confidence_stride = own, a.steady = steady;
  a.copies = copies, a.copies_stride = copy_tokens + 1, a.copy_tokens = copy_tokens, a.copy_break = copy_break;
  a.since = since, a.copy_price = copy_price;
  a.staged = staged, a.scratch = scratch, a.ids = ids.data(), a.positions = positions.data(), a.valid = valid;
  a.token_req = request.data(), a.owners = owners.data(), a.qsl = qsl, a.row_of = row_of.data(), a.kept = kept, a.flags = flags;
  for (int s = 0; s < sizes; ++s) a.size[s] = size[s];
  a.price = price, a.sizes = sizes, a.forced = forced, a.lanes = lanes, a.own = own, a.depth = depth;
  return run(&a, backwards);
}
'''


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    """``layout_kernel`` of ``ds41_round.cu`` as a function of a frame: (the chosen index, each lane's rows). Both orders of the
    threads between two barriers must agree."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    root = Path(__file__).resolve().parents[1] / "src/providerone/cuda/sm70"
    text, header = (root / "ds41_round.cu").read_text(), (root / "ds41_round_launch.h").read_text()
    code = text[text.index("__global__ void layout_kernel"):text.index("}  // namespace", text.index("__global__ void layout_kernel"))]
    folder = tmp_path_factory.mktemp("layout")
    (folder / "launch.h").write_text(header.replace("#include <cuda_runtime.h>", ""))
    (folder / "layout.cpp").write_text(SHIM.replace("KERNEL", code))
    subprocess.run([compiler, "-std=c++17", "-O1", "-ffp-contract=off", "-shared", "-fPIC", str(folder / "layout.cpp"), "-o",
                    str(folder / "layout.so")], check=True, capture_output=True)
    native = ctypes.CDLL(str(folder / "layout.so")).layout

    def run(drafts, confidence, steady, copies, staged, sizes, price, depth, forced=-1):
        lanes, own = drafts.shape
        pointer = lambda t: None if t is None else ctypes.c_void_p(t.data_ptr())
        results = []
        for backwards in (0, 1):
            kept, flags = torch.empty((lanes, depth), dtype=torch.int64), torch.empty(len(sizes), dtype=torch.bool)
            qsl = torch.zeros(lanes + 1, dtype=torch.int32)
            assert not native(*map(pointer, (drafts, confidence, steady, *(copies or (None, None)), staged)), (ctypes.c_int * len(sizes))(*sizes),
                              len(sizes), ctypes.c_float(price), lanes, own, depth, ctypes.c_int64(SCRATCH), COPY_TOKENS,
                              ctypes.c_float(COPY_BREAK), ctypes.c_float(COPY_PRICE), forced, *map(pointer, (kept, flags, qsl)), backwards)
            assert flags.sum() == 1
            rows = (qsl[1:] - qsl[:-1]).tolist()
            assert (kept >= 0).sum(1).tolist() == [n - 1 for n in rows]
            results.append((flags.tolist().index(True), rows))
        assert results[0] == results[1]
        return results[0]
    return run


def staged_frame(positions, slots, flags):
    staged = torch.zeros((REJECT_ROW + 1, len(slots)), dtype=torch.int64)
    staged[1], staged[2], staged[REJECT_ROW] = torch.tensor(positions), torch.tensor(slots), torch.tensor(flags)
    return staged


class Lanes:
    """Two lanes: p and q after every history, and the head's logits, which read the token before a draft (the anchor is 0)."""

    def __init__(self, seed, flags):
        rng = np.random.default_rng(seed)
        self.flags = flags

        def law(sharp):
            x = np.exp(sharp * rng.normal(size=V))
            return x / x.sum()
        histories = [h for n in range(N) for h in itertools.product(range(V), repeat=n)]
        self.p, self.q = ([{h: law(sharp) for h in histories} for _ in range(2)] for sharp in (1.0, 1.2))
        replies = list(itertools.product(range(V), repeat=N))
        self.after = [{h: np.array([np.prod([p[r[:j]][r[j]] for j in range(len(h), N)]) * (r[:len(h)] == h) for r in replies])
                       for n in range(N + 1) for h in itertools.product(range(V), repeat=n)} for p in self.p]
        self.replies = {}
        self.head = 1.5 * rng.normal(size=(2, OWN, V)) + rng.uniform(-1, 3, (2, 1, 1))
        self.copies = StagedCopies.empty(3, "cpu")
        for lane in range(2):       # each lane is at position 10, and its text goes on as the head's likeliest drafts do
            told = ()
            while len(told) < DEPTH:
                told += (int(self.q[lane][told].argmax()) if len(told) < OWN else 1,)
            self.copies.rows[lane, 0], self.copies.rows[lane, 1:1 + DEPTH] = 11, torch.tensor(told)
            self.copies.since[lane] = 0             # and repeats it from its start
        self.staged = staged_frame([10, 10], [0, 1], flags)

    def frame(self, pair):
        """(drafts, the head's logits, the logits after the anchor alone)"""
        real = [[self.head[i, j, (0, *d)[j]] for j in range(OWN)] for i, d in enumerate(pair)]
        return (torch.tensor(pair), torch.tensor(real, dtype=torch.float32),
                torch.tensor(self.head[:, :, 0], dtype=torch.float32))

    def reply(self, lane, drafts, verified):
        """The law of the lane's first N tokens, given the head's drafts and how many drafts it verifies. Rows behind the
        head's drafts, those of copied ones too, give the target's own draw, whatever they are compared with."""
        p, q, flag = self.p[lane], self.q[lane], self.flags[lane]
        # An untested lane's tokens are the draws of its own noise, which its drafts may share: they agree as often as they can
        # (any coupling would do), and what is verified changes none of them.
        head = OWN if flag == KEYED else min(verified, OWN)
        if (lane, drafts[:head]) in self.replies:
            return self.replies[lane, drafts[:head]]
        weight, alive, picks = 1.0, 1.0, []                 # every row's token weights, and the chance that it decides
        for j, d in enumerate((*drafts[:head], None)):
            own = weight * p[drafts[:j]]
            if d is None:
                picks.append((own, own.sum() if flag == BLOCK else alive))
                break
            ratio = min(1.0, own[d] / q[drafts[:j]][d])
            rest = np.maximum(own - q[drafts[:j]], 0)
            if flag == BLOCK:
                picks.append((rest, rest.sum() / (rest.sum() + 1 - weight) if rest.any() else 0.0))
                weight = ratio
            else:
                picks.append((rest, alive * (1 - ratio)))
                alive *= ratio
        if flag == BLOCK:                                   # the last row that picks a token decides
            later = 1.0
            for j in reversed(range(len(picks))):
                picks[j], later = (picks[j][0], later * picks[j][1]), later * (1 - picks[j][1])
        out = np.zeros(V ** N)
        for j, (weights, chance) in enumerate(picks):
            for t in range(V) if chance else ():
                out += chance * weights[t] / weights.sum() * self.after[lane][drafts[:j] + (t,)]
        self.replies[lane, drafts[:head]] = out
        return out


def error(lanes, choice, seen):
    """The largest error of any pair of replies' chance; ``seen`` takes every (chosen index, verified drafts of a tested lane)."""
    total = np.zeros((V ** N, V ** N))
    for pair in itertools.product(itertools.product(range(V), repeat=OWN), repeat=2):
        chance = np.prod([lanes.q[i][d[:j]][d[j]] for i, d in enumerate(pair) for j in range(OWN)])
        size, rows = choice(*lanes.frame(pair))
        seen.update((size, rows[i] - 1) for i in range(2) if lanes.flags[i])
        total += chance * np.outer(*(lanes.reply(i, pair[i], rows[i] - 1) for i in range(2)))
    want = np.outer(*(after[()] for after in lanes.after))
    assert abs(total.sum() - 1) < 1e-9
    return np.abs(total - want).sum() / 2


def python_choice(lanes, sizes, price, rule):
    def choose(drafts, real, steady):
        slots, positions, live = lanes.staged[2], lanes.staged[1], torch.ones(2, dtype=torch.bool)
        _, told = extended_drafts(lanes.copies, slots, positions, drafts, real, DEPTH)
        tested = lanes.staged[REJECT_ROW] != 0
        if rule == "full":
            size = chosen_size(told, live, sizes, price)
        else:
            if rule == "early copies":                      # what follows if the drafts agree with the text: it tells that they do
                steady = torch.cat((steady, told[:, OWN:]), 1)
            size = stepwise_size(told, steady, tested, live, sizes, price)
        return size, shared_rows(told, live, sizes[size] - 2).tolist()
    return choose


# (row counts, price, seeds of lanes whose choice varies)
MENUS = [((4, 7), 0.45, (0, 3, 5, 7)), ((3, 5, 8), 0.4, (0, 1, 5, 7)), ((6, 9), 0.5, (0, 6))]
FLAGS = [(TOKEN, TOKEN), (BLOCK, BLOCK), (BLOCK, TOKEN), (TOKEN, KEYED), (KEYED, BLOCK)]


@pytest.mark.parametrize("flags", FLAGS, ids=lambda f: "-".join(("keyed", "token", "block")[x] for x in f))
def test_both_replies_follow_the_target_together_for_the_stepwise_choice_only(kernel, flags):
    full, early, most = 0.0, 0.0, 0
    for sizes, price, seeds in MENUS:
        seen = set()
        for seed in seeds:
            lanes = Lanes(seed, flags)
            assert error(lanes, python_choice(lanes, sizes, price, "stepwise"), seen) < 1e-12
            assert error(lanes, lambda drafts, real, steady: kernel(drafts, real, steady, lanes.copies, lanes.staged, sizes,
                                                                    price, DEPTH), seen) < 1e-12
            full = max(full, error(lanes, python_choice(lanes, sizes, price, "full"), set()))
            early = max(early, error(lanes, python_choice(lanes, sizes, price, "early copies"), set()))
        assert {size for size, _ in seen} == set(range(len(sizes)))
        most = max(most, *(count for _, count in seen))
    print(f"total variation: {full:.4f} for the full choice, {early:.4f} for early copies")
    assert most == DEPTH                                    # a tested lane verified copied drafts
    assert full > 1e-2 and early > 1e-3


BUILT_IN = [(lanes, 5, depth, (*menu[0], rows), menu[1]) for lanes, depth, rows, menu in verify_shapes(DRAFT_ROWS, COPY_DEPTH) if menu]


@pytest.mark.parametrize("lanes,own,depth,sizes,price", [
    *BUILT_IN, (1, 5, 15, (6, 16), 0.13), (1, 5, 31, (6, 16, 32), 0.3), (2, 5, 15, (8, 12), 0.26),
    (3, 5, 15, (8, 12, 16, 24), 0.34), (4, 5, 15, (12, 16, 24), 0.36)])
def test_the_layout_launch_chooses_as_the_torch_statement(kernel, lanes, own, depth, sizes, price):
    """Scratch lanes, NaN confidences, copies, every mixture of flags; frames without a flag by ``chosen_size``."""
    g, seen = torch.Generator().manual_seed(lanes * 100 + len(sizes)), {}
    for trial in range(400):
        real, steady = (3 * torch.randn(lanes, own, generator=g) + 1 + trial % 4 for _ in range(2))
        if trial % 10 == 0:
            real[0, trial % own] = float("nan")
            steady[-1, trial % own] = float("nan")
        slots = torch.randperm(lanes, generator=g).tolist()
        if trial % 8 == 1 and lanes > 1:
            slots[trial % lanes] = SCRATCH
        flags = [0 if slot == SCRATCH or trial % 5 == 0 else int(x) for slot, x in
                 zip(slots, torch.randint(0, 3, (lanes,), generator=g))]
        drafts = torch.randint(0, 50, (lanes, own), generator=g)
        copies = StagedCopies.empty(SCRATCH + 1, "cpu")
        staged = staged_frame([100 * i for i in range(lanes)], slots, flags)
        for i, slot in enumerate(slots):
            if slot != SCRATCH and trial % 3 and torch.rand((), generator=g) < 0.6:         # its text agrees, for a while
                told = [*drafts[i].tolist(), *range(60, 60 + int(torch.randint(1, 2 * depth, (), generator=g)))]
                copies.rows[slot, :1 + len(told)] = torch.tensor([100 * i + 1, *told])
                copies.since[slot] = 100 * i + 1 - int(8 * 50 ** torch.rand((), generator=g))      # 8 to 400 repeated tokens
        table = copies if depth > own else None
        size, rows = kernel(drafts, real, steady, table, staged, sizes, price, depth)
        live, tested = staged[2] != SCRATCH, staged[REJECT_ROW] != 0
        told = extended_drafts(copies, staged[2], staged[1], drafts, real, depth)[1] if depth > own else real
        # One lane whose smallest count holds the head's drafts has nothing to hide, by either rule.
        want = stepwise_size(told, steady, tested, live, sizes, price) if tested.any() else chosen_size(told, live, sizes, price)
        assert (size, rows) == (want, shared_rows(told, live, sizes[size] - lanes).tolist()), trial
        if tested.any() and lanes == 1 and sizes[0] > own:
            assert want == chosen_size(told, live, sizes, price)
        seen.setdefault(bool(tested.any()), set()).add(size)
        if trial < 20:
            assert kernel(drafts, real, steady, table, staged, sizes, price, depth, forced=0)[0] == 0
    assert seen == {True: set(range(len(sizes))), False: set(range(len(sizes)))}
