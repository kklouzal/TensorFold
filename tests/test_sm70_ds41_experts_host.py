"""The order in which the decode experts' launch (ds41_experts.cu) takes its tiles, compiled for the host: its own lines."""
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SM70 = Path(__file__).resolve().parents[1] / "src/tensorfold/cuda/sm70"
PROBE = """
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define __device__
#define __forceinline__ inline
struct Args { int32_t* span; };
%s
int main(int argc, char** argv) {      // items, then each expert's number of units -> the piece of every ticket
  int32_t span[384];
  Args a{span};
  const int items = atoi(argv[1]);
  int units = 0;
  for (int e = 2; e < argc; ++e) {
    const int pieces = atoi(argv[e]);
    units += pieces;
    for (int k = 0; k < pieces; ++k) {
      const int u = units - pieces + k;
      %s
    }
  }
  for (int t = 0; t < units * items; ++t) printf("%%d ", piece(a, t, items));
}
"""


@pytest.fixture(scope="module")
def order(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("requires a host C++ compiler")
    kernel = (SM70 / "ds41_experts.cu").read_text()
    [piece] = re.findall(r"^__device__ __forceinline__ int piece\(.*?^}$", kernel, re.M | re.S)
    [span] = re.findall(r"a\.span\[u\] = .*?;", kernel)
    folder = tmp_path_factory.mktemp("experts")
    (folder / "probe.cpp").write_text(PROBE % (piece, span))
    subprocess.run([compiler, "-std=c++17", "-O1", str(folder / "probe.cpp"), "-o", str(folder / "probe")], check=True)
    return lambda items, experts: list(map(int, subprocess.run(
        [str(folder / "probe"), str(items), *map(str, experts)], check=True, capture_output=True, text=True).stdout.split()))


@pytest.mark.parametrize("items", (144, 160))        # gate / up tiles and down items a unit
def test_an_experts_units_take_each_item_one_after_another(order, items):
    rng = random.Random(items)
    for experts in ([1], [96], [3], [1] * 384, [2, 1, 5, 1, 1, 16], [rng.choice((1, 1, 1, 2, 3, 7)) for _ in range(60)]):
        want, first = [], 0
        for units in experts:
            want += [(first + unit) * items + item for item in range(items) for unit in range(units)]
            first += units
        got = order(items, experts)
        assert got == want and sorted(got) == list(range(first * items))


def test_the_binding_sets_every_pointer_of_the_launch():
    fields = re.search(r"struct Args \{(.*?)^\};", (SM70 / "ds41_experts_launch.h").read_text(), re.M | re.S)[1]
    pointers = [name for line in fields.splitlines() if "*" in line.split("//")[0]
                for name in re.findall(r"\*?(\w+)\s*[,;]", line.split("//")[0])]
    binding = (SM70 / "ds41_experts.cpp").read_text()
    assert "span" in pointers and len(pointers) > 20
    assert [name for name in pointers if f"a.{name} = " not in binding] == []
