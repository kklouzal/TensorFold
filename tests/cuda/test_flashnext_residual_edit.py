"""The fused abliteration projection on CUDA: the kernel's rows, and the family forward against explicitly edited
weights (eager, prompt and captured-graph decode)."""

from types import SimpleNamespace

import pytest
import torch

from tensorfold.families.qwen4_exp.cuda.residual_edit import DeviceEdit, project, reference

pytestmark = pytest.mark.skipif(torch.cuda.get_device_capability() != (7, 0), reason="SM70 FP16 family")

S = 1.8


def _unit(width, seed=7):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(width, generator=g, dtype=torch.float64)
    return (u / u.norm()).float()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("width", [256, 2048, 2560, 37])
def test_kernel_rows_match_the_fp32_reference_and_are_row_independent(dtype, width):
    torch.manual_seed(width)
    u = _unit(width).cuda()
    y = (torch.randn((9, 3, width), device="cuda") * 4).to(dtype)
    expected = reference(y.cpu().clone(), u.cpu(), S)
    actual = project(y.clone(), u, S)
    # Same FP32 operation order except the dot product's summation order: ~width FP32 roundings of |y||u| ahead of
    # one rounding to the stored dtype; allow two units of the stored dtype's rounding of the result's magnitude.
    ulp = torch.finfo(dtype).eps * float(expected.abs().max())
    torch.testing.assert_close(actual.cpu().float(), expected.float(), rtol=0, atol=2 * ulp + 1e-5)
    single = torch.cat([project(y[i:i + 1].clone(), u, S) for i in range(9)])
    assert torch.equal(single, actual)                       # one block per row: bits independent of the batch
    view = torch.zeros((3, width + 8), device="cuda", dtype=dtype)
    view[:, :width] = y[0]
    project(view[:, :width], u, S)                            # strided rows; padding columns untouched
    assert torch.equal(view[:, :width], actual[0]) and not view[:, width:].any()


def test_kernel_replays_in_a_graph_and_refuses_bad_operands():
    u = _unit(256).cuda()
    y = torch.randn((5, 256), device="cuda", dtype=torch.float16)
    source = y.clone()
    graph = torch.cuda.CUDAGraph()
    project(y, u, S)                                          # built and warmed before capture
    y.copy_(source)
    with torch.cuda.graph(graph):
        project(y, u, S)
    fresh = torch.randn_like(source)
    y.copy_(fresh)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, project(fresh.clone(), u, S))
    with pytest.raises(RuntimeError, match="u must be"):
        project(y, u[:128], S)
    with pytest.raises(RuntimeError, match="unit column stride"):
        project(y.t(), _unit(5).cuda(), S)


def _models(include_ple):
    from test_flashnext_sm70_family import _small_weights

    fused, explicit, plain = (_small_weights(include_ple) for _ in range(3))  # same seed: identical weights
    hidden = fused.cfg.hidden
    u = _unit(hidden).cuda()
    fused.edit = DeviceEdit(u, S, {})
    P = torch.eye(hidden, device="cuda", dtype=torch.float64) - S * torch.outer(u.double(), u.double())

    def edit_linear(linear):                                   # W' = P W, kept in FP32 (the oracle's matmul is FP32)
        linear.weight = (P @ linear.weight.double()).float()

    class Projected:
        kernel = "gguf"

        def __init__(self, inner):
            self.inner = inner

        def forward(self, x, picks, out=None):                 # every expert's (and the shared one's) W_down' = P W
            value = (self.inner.forward(x, picks).double() @ P.T).float()
            if out is None:
                return value
            out.copy_(value)
            return out

    embedding = explicit.embed[0]
    embedding.values = (embedding.values.double() @ P.T).half()
    for layer in explicit.layers:
        edit_linear(layer.gdn.out if layer.linear else layer.attn.o)
        layer.moe.experts = Projected(layer.moe.experts)
        if layer.ple is not None:
            edit_linear(layer.ple.value)
    return fused, explicit, plain


@pytest.mark.parametrize("include_ple", [False, True])
def test_forward_with_the_fused_edit_matches_explicitly_edited_weights(include_ple):
    from tensorfold.families.qwen4_exp.cuda.forward import commit, forward
    from tensorfold.families.qwen4_exp.cuda.state import Buffers, State

    models = _models(include_ple)
    prompt, steps = [4, 17, 3, 99, 33], [71, 18, 2]
    logits = []
    for w in models:
        st, buf, pbuf = State(w, 16, 8, "fp16"), Buffers(w, 8, 16), Buffers(w, 8, 16, prefill=True)
        rows = [forward(w, st, pbuf, prompt).clone()]
        commit(w, st, pbuf, len(prompt), len(prompt))
        for token in steps:
            rows.append(forward(w, st, buf, [token]).clone())
            commit(w, st, buf, 1, 1)
        logits.append(torch.cat(rows).float())
    fused, explicit, plain = logits
    effect = float((explicit - plain).abs().max())
    discrepancy = float((fused - explicit).abs().max())
    # The two differ only where FP16 rounds: the fused path rounds the unedited branch/embedding row to FP16, then
    # projects and rounds again, the explicit path rounds the edited product once. Each is about one FP16 unit
    # (2^-11 relative) per stored value; require the discrepancy to stay at that scale of the logits and two orders
    # under the edit's own effect.
    scale = float(explicit.abs().max())
    assert effect > 0.05 * scale, (effect, scale)
    assert discrepancy <= 8 * 2 ** -11 * scale and discrepancy <= 0.01 * effect, (discrepancy, effect, scale)
    print(f"include_ple={include_ple}: max |fused - explicit| {discrepancy:.3g}, edit effect {effect:.3g}, "
          f"max |logit| {scale:.3g}")


def test_captured_decode_replays_the_fused_edit_bit_for_bit():
    from tensorfold.families.qwen4_exp.cuda.forward import commit, forward
    from tensorfold.families.qwen4_exp.cuda.graphs import Graphs
    from tensorfold.families.qwen4_exp.cuda.state import Buffers, State

    w = _models(True)[0]
    graph_state, eager_state = [State(w, 24, 12, "fp16") for _ in range(2)]
    graph_buf, eager_buf = Buffers(w, 12, 24), Buffers(w, 12, 24)
    prefix = [4, 17, 9, 31, 16, 25, 13, 15, 7]
    for state, buf in ((graph_state, graph_buf), (eager_state, eager_buf)):
        forward(w, state, buf, prefix)
        commit(w, state, buf, len(prefix), len(prefix))
    graph = Graphs(SimpleNamespace(w=w, st=graph_state, buf=graph_buf, mbuf=None), max_rows=2)
    for tokens in ([71, 33], [18, 91], [2, 8]):
        expected = forward(w, eager_state, eager_buf, tokens).clone()
        actual = graph.forward(tokens).clone()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        commit(w, graph_state, graph_buf, len(tokens), len(tokens))
        commit(w, eager_state, eager_buf, len(tokens), len(tokens))
    assert graph.captures == 2
