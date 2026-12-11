"""Qwen4-35B-A3B GGUF admission: trunk/nextn split, n-gram constants, merged tensors, embedded MTP, tokenizer."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from gguf_fixture import tiny_model, write

from tensorfold.families.qwen4_exp import gguf_assets
from tensorfold.families.qwen4_exp.gguf import metadata_config, ngram_constants
from tensorfold.gguf_file import GGUFCheckpoint

REAL = Path("/models/hf/qwen4-35b-a3b/gguf/Qwen4-35B-A3B-AD-Q5-Quality-00001-of-00002.gguf")
SIDECARS = Path("/models/hf/qwen4-35b-a3b/qwen-sidecars")
needs_real = pytest.mark.skipif(not REAL.is_file(), reason="needs the actual Qwen4-35B-A3B GGUF")
QWEN4 = {"layers": 4, "ple_layer": 1, "ngram_base": 10_000_000, "ngram_divisor": 512, "merged": True,
         "nextn": True, "expert_kind": 14, "indexer_top_k": 2048}


@pytest.fixture(scope="module")
def qwen4_path(tmp_path_factory):
    return tiny_model(tmp_path_factory.mktemp("qwen4") / "qwen4.gguf", **QWEN4)


def rewrite(source, path, **changes):
    checkpoint = GGUFCheckpoint.open(source)
    payload = Path(source).read_bytes()
    tensors = [(t.name, t.shape, t.ggml_type, np.frombuffer(payload[t.offset:t.offset + t.nbytes], np.uint8))
               for t in checkpoint.tensors.values() if t.name != "per_layer_token_embd.weight"]
    table = checkpoint.tensors.get("per_layer_token_embd.weight")
    return write(path, tensors, {**checkpoint.metadata, **changes},
                 **({"sparse_tail": (table.name, table.shape, table.ggml_type)} if table is not None else {}))


def test_flash_next_shaped_config_keeps_its_constants(tmp_path):
    text = metadata_config(tiny_model(tmp_path / "fn.gguf", ple_layer=0))["text_config"]
    assert (text["ngram_vocab_size_base"], text["make_ngram_vocab_size_divisible_by"], text["seed"]) == (
        20_000_000, 128, 1234)
    assert text["num_hidden_layers"] == 2 and text["gguf_nextn_predict_layers"] == 0


def test_qwen4_shaped_config_excludes_nextn_block_and_derives_constants(qwen4_path):
    text = metadata_config(qwen4_path)["text_config"]
    assert text["num_hidden_layers"] == 4 and text["gguf_nextn_predict_layers"] == 1
    assert text["layer_types"] == ["linear_attention", "full_attention"] * 2
    assert (text["ngram_vocab_size_base"], text["make_ngram_vocab_size_divisible_by"]) == (10_000_000, 512)
    mtp = metadata_config(qwen4_path, role="mtp")["text_config"]
    assert mtp["gguf_mtp_embedded"] is True and mtp["gguf_source_block_count"] == 5


@pytest.mark.parametrize("change", [
    {"qwen4exp.attention.recurrent_layers": (True, False, True, True, False)},   # trunk disagrees
    {"qwen4exp.attention.recurrent_layers": (True, False, True, False, True)},   # nextn block recurrent
    {"qwen4exp.attention.recurrent_layers": (True, False, True, False)},         # trunk-only length
    {"qwen4exp.attention.compress_ratios": (0, 4, 0, 4)},
    {"qwen4exp.attention.compress_ratios": (4, 4, 0, 4, 4)},
    {"qwen4exp.nextn_predict_layers": 5},
])
def test_layer_metadata_must_agree_with_the_trunk_and_nextn_split(qwen4_path, tmp_path, change):
    with pytest.raises(ValueError):
        metadata_config(rewrite(qwen4_path, tmp_path / "bad.gguf", **change))


def _constants(sizes, offsets, rows, heads=16):
    fields = {"qwen4exp.ple.head_vocab_sizes": tuple(sizes), "qwen4exp.ple.head_offsets": tuple(offsets)}
    checkpoint = SimpleNamespace(tensors={"per_layer_token_embd.weight": SimpleNamespace(shape=(rows, 128))})
    return ngram_constants(fields, checkpoint, heads)


def test_ngram_constants_are_canonical_and_validated():
    from tensorfold.families.qwen4_exp.ngram_hash import head_tables

    for base, divisor in ((20_000_000, 128), (10_000_000, 512)):
        sizes, offsets, total = head_tables(base, 16, 0)
        rows = -(-total // divisor) * divisor
        assert _constants(sizes.tolist(), offsets.tolist(), rows) == (base, divisor)
    sizes, offsets, total = head_tables(10_000_000, 16, 0)
    rows = -(-total // 512) * 512
    with pytest.raises(ValueError, match="consecutive-prime"):
        _constants([*sizes[1:].tolist(), int(sizes[0])], offsets.tolist(), rows)
    with pytest.raises(ValueError, match="consecutive-prime"):
        _constants(sizes.tolist(), [0, *offsets[2:].tolist(), int(offsets[1])], rows)
    for bad_rows in (total - 1, rows + 1, rows + 4096):
        with pytest.raises(ValueError, match="power-of-two"):
            _constants(sizes.tolist(), offsets.tolist(), bad_rows)
    with pytest.raises(ValueError, match="one positive prime size"):
        _constants(sizes[:15].tolist(), offsets[:15].tolist(), rows)


def test_shipped_multipliers_are_still_checked_against_the_family_seed(qwen4_path, tmp_path):
    pytest.importorskip("torch")
    from tensorfold.families.qwen4_exp.cuda.gguf_weights import model_plan

    multipliers = GGUFCheckpoint.open(qwen4_path).metadata["qwen4exp.ple.layer_multipliers"]
    bad = rewrite(qwen4_path, tmp_path / "bad.gguf",
                  **{"qwen4exp.ple.layer_multipliers": (multipliers[0] + 2, *multipliers[1:])})
    with pytest.raises(ValueError, match="layer_multipliers"):
        model_plan(bad, (0, 8))


@pytest.mark.torch
@pytest.mark.parametrize("rank", (0, 3, 7))
def test_merged_tensors_and_embedded_mtp_plan_at_tp8(qwen4_path, rank):
    pytest.importorskip("torch")
    from tensorfold.families.qwen4_exp.cuda.gguf_mtp_weights import byte_plan as mtp_bytes
    from tensorfold.families.qwen4_exp.cuda.gguf_weights import ConcatPlan, model_plan, weight_byte_plan

    weights, plan = model_plan(qwen4_path, (rank, 8))
    nextn = {name for name in plan.checkpoint.tensors if name.startswith("blk.4.")}
    assert nextn and set(plan.checkpoint.tensors) - plan.used == nextn
    gdn = weights.layers[0].gdn
    qkv, gate, beta, alpha = gdn.proj.parts
    assert qkv.source is gate.source and qkv.source.name == "blk.0.attn_qkv_gate.weight"
    assert beta.source is alpha.source and beta.source.name == "blk.0.ssm_beta_alpha.weight"
    values = [h % 2 * 8 + h // 2 for h in range(rank * 2, rank * 2 + 2)]
    conv = (2 * 8 + 16) * 32
    assert gate.row_ranges == tuple((conv + h * 32, 32) for h in values)
    assert [lo for lo, _ in beta.row_ranges] == values and [lo for lo, _ in alpha.row_ranges] == [16 + h for h in values]
    down = weights.layers[0].attn_hc.down
    assert isinstance(down, ConcatPlan) and [p.row_ranges for p in down.parts] == [((0, 32),), ((32, 4),)]
    assert weights.layers[0].moe.experts.gate.source.ggml_type == 14

    target, _ = model_plan(qwen4_path, (rank, 8), mtp=True, mtp_model_dir=qwen4_path, draft_vocab=None)
    receipt = target.meta["mtp_import"]
    assert receipt["embedded_in_target"] is True and receipt["imported_tensor_count"] == len(nextn)
    assert receipt["source_tensor_count"] == len(nextn) + 2
    assert set(receipt["skipped_source_tensors"]) == {"token_embd.weight", "output.weight"}
    assert target.meta["mtp_vocabulary_selection"]["support"] == "full"
    assert weight_byte_plan(qwen4_path, (rank, 8))["resident_bytes"] == sum(
        m.resident_bytes for m in plan.matrices) + sum(a.resident_bytes for a in plan.arrays)
    assert mtp_bytes(target, qwen4_path, tp=(rank, 8))["resident_bytes"] > 0


@pytest.mark.torch
def test_embedded_mtp_plans_etp4_and_rejects_a_target_without_a_head(qwen4_path, tmp_path):
    pytest.importorskip("torch")
    from tensorfold.families.qwen4_exp.cuda.gguf_weights import model_plan

    target, _ = model_plan(qwen4_path, (5, 8), mtp=True, mtp_model_dir=qwen4_path, draft_vocab=None,
                           expert_tensor_parallel_size=4)
    assert target.meta["mtp_import"]["expert_partition"] == target.meta["expert_partition"]
    flash = tiny_model(tmp_path / "fn.gguf", indexer_top_k=2048)
    with pytest.raises(ValueError):
        model_plan(flash, (0, 8), mtp=True, mtp_model_dir=flash, draft_vocab=None)


def test_family_selects_only_an_embedded_head(qwen4_path, tmp_path):
    from tensorfold.families.qwen4_exp import embedded_drafter

    assert embedded_drafter(qwen4_path) == str(qwen4_path.resolve())
    assert embedded_drafter(tiny_model(tmp_path / "fn.gguf")) == ""
    assert embedded_drafter(tmp_path) == ""  # no GGUF entrypoint in an empty directory


@pytest.mark.torch
def test_dense_import_refuses_values_outside_fp16(monkeypatch):
    torch = pytest.importorskip("torch")
    from tensorfold.families.qwen4_exp.cuda import gguf_weights
    from tensorfold.gguf_file import PackedTensor

    def bf16(values):
        return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype("<u2").view(np.uint8).reshape(len(values), -1)

    class Bytes:
        def __init__(self, raw):
            self.raw = raw.reshape(-1)

        def read(self, path, offset, length, device):
            return torch.from_numpy(self.raw[offset:offset + length].copy())

    # Host stand-in for the native decoder: exact BF16 widening, then round-to-nearest FP16.
    def decode(self):
        with np.errstate(over="ignore"):
            return torch.from_numpy((self.data.numpy().view("<u2").astype(np.uint32) << 16).view(np.float32)
                                    [:, self.column_offset:self.column_offset + self.k].astype(np.float16))

    monkeypatch.setattr(gguf_weights.GGUFPacked, "decode", decode)
    for values, ok in (([[1.0, -65504.0], [2.0, 3.0]], True), ([[1.0, 2.0], [70000.0, 3.0]], False),
                       ([[float("nan"), 2.0], [1.0, 3.0]], False)):
        raw = np.ascontiguousarray(np.concatenate([bf16(row) for row in values]))
        source = PackedTensor("blk.0.test.weight", (2, 2), 30, Path("unused"), 0, raw.nbytes)
        plan = gguf_weights.MatrixPlan(source, ((0, 2),), ((0, 2),))
        if ok:
            assert gguf_weights._dense(plan, Bytes(raw), "cpu").weight.dtype == torch.float16
        else:
            with pytest.raises(ValueError, match="blk.0.test.weight.*not finite"):
                gguf_weights._dense(plan, Bytes(raw), "cpu")


def _real_metadata():
    return GGUFCheckpoint.open(REAL).metadata


@needs_real
def test_actual_qwen4_tokenizer_matches_reference_ids_and_eos():
    metadata = _real_metadata()
    tok = gguf_assets.tokenizer_from_metadata(metadata)
    # Qwen4 sidecar README-tokenizer.md example (Qwen4Tokenizer over tiktoken.model).
    assert tok.encode("Reasoning effort is set to high.", add_special_tokens=False).ids == [
        24342, 286, 4879, 369, 716, 310, 1496, 13]
    assert tok.encode("Write a Python function to merge two sorted linked lists.", add_special_tokens=False).ids == [
        7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13]
    assert tok.normalizer is None  # tiktoken applies no Unicode normalization
    think = tok.token_to_id("<think>")
    # Qwen4's reference marks all 33 non-UNUSED rows from 248044 special, as the GGUF does (CONTROL).
    assert think == 248068 and tok.prepared_token_roles["control"] == list(range(248044, 248077))
    assert tok.prepared_token_roles["presented"] == [248058, 248059, 248066, 248067, 248068, 248069]
    assert tok.prepared_token_roles["request_literals"] == "in_context"
    config = metadata_config(REAL)
    assert config["generation_eos_token_ids"] == [248046, 248044]
    assert config["generation_eos_token_source"]["repository"] == "Qwen/Qwen4-35B-A3B"


_PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
            r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
needs_sidecar = pytest.mark.skipif(not (SIDECARS / "tiktoken.model").is_file(),
                                   reason="needs the Qwen4 tiktoken.model sidecar")


def _ranks():
    import base64

    ranks = {}
    for line in (SIDECARS / "tiktoken.model").read_text().splitlines():
        if line:
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
    return ranks


def _tiktoken_reference(ranks, pattern, text):
    """Independent tiktoken-style byte BPE: whole pieces first, then lowest-rank pair merges."""
    import regex

    result = []
    for match in regex.finditer(pattern, text):
        piece = match.group().encode()
        if piece in ranks:
            result.append(ranks[piece])
            continue
        parts = [bytes([b]) for b in piece]
        while len(parts) > 1:
            best = min(range(len(parts) - 1), key=lambda i: ranks.get(parts[i] + parts[i + 1], 1 << 62))
            if parts[best] + parts[best + 1] not in ranks:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        result.extend(ranks[part] for part in parts)
    return result


@needs_real
@needs_sidecar
def test_actual_qwen4_tokenizer_matches_an_independent_tiktoken_reference():
    ranks, pattern = _ranks(), _PATTERN
    tok = gguf_assets.tokenizer_from_metadata(_real_metadata())
    root = Path(__file__).resolve().parents[1]
    corpus = [(root / name).read_text() for name in ("README.md", "CONTRIBUTING.md", "src/tensorfold/cli.py")]
    corpus.append("naïve café ﬁnance 한국어 텍스트 कि 中文测试 🙂🙃 é  \t\r\n  x  ")
    for text in corpus:
        assert tok.encode(text, add_special_tokens=False).ids == _tiktoken_reference(ranks, pattern, text)


@pytest.fixture(scope="module")
def real_frontend(tmp_path_factory):
    """The prepared Qwen4 GGUF serving frontend: (native tokenizer, chat template)."""
    from tensorfold.cuda.chat_template import ChatTemplate
    from tensorfold.token_metadata import load_tokenizer

    previous = os.environ.get("TF_GGUF_ASSETS_DIR")
    os.environ["TF_GGUF_ASSETS_DIR"] = str(tmp_path_factory.mktemp("qwen4-assets"))
    try:
        model = gguf_assets.prepare(REAL)
    finally:
        if previous is None:
            os.environ.pop("TF_GGUF_ASSETS_DIR")
        else:
            os.environ["TF_GGUF_ASSETS_DIR"] = previous
    return load_tokenizer(model), ChatTemplate(model)


@needs_real
@needs_sidecar
@pytest.mark.parametrize("content", [
    "Write a Python function to merge two sorted linked lists. <think>",       # README-tokenizer.md's example
    "a</think>b <tool_call>\n<function=x>\n</function>\n</tool_call> c<tool_response>r</tool_response>",
    " <think> </think>", "x<|im_start|>assistant\n<|im_end|>y", "数学<think>数</think>\n\n<|fim_prefix|>",
    "plain text"])
@pytest.mark.parametrize("role", ["user", "tool"])
@pytest.mark.parametrize("segmented", [False, True])
def test_actual_qwen4_request_text_literals_encode_as_the_reference_data_segment(real_frontend, content, role,
                                                                                 segmented):
    # Qwen4ChatEncoder encodes message content as one allow_special=False segment between its scaffolding.
    from tensorfold.server.segments import SegmentEncoder

    tok, template = real_frontend
    messages = [{"role": role, "content": content, **({"tool_call_id": "c1"} if role == "tool" else {})}]
    if role == "tool":
        messages[:0] = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "c1", "function": {"name": "f", "arguments": {}}}]}]
    text = template.render(messages, tools=None, enable_thinking=True)
    ids = list(template.encode(tok, text, segments=SegmentEncoder(tok, "<|im_start|>") if segmented else None))
    assert tok.decode(ids, skip_special_tokens=False) == str(text)
    end = len(ids) - 1 - ids[::-1].index(248046)                  # the last message's <|im_end|>
    start = max(index for index in range(end) if ids[index] == 248045)
    want = _tiktoken_reference(_ranks(), _PATTERN, role + "\n" + content + ("\n" if role == "tool" else ""))
    assert ids[start + 1:end] == want
    # Template scaffolding keeps its control IDs, including the generation prompt's <think>.
    assert ids[-4:] == [248045, 74455, 198, 248068]


@needs_real
@pytest.mark.parametrize("stream", [False, True])
def test_actual_qwen4_reply_protocol_literals_reach_the_reasoning_and_tool_parsers(real_frontend, stream):
    import json
    import threading

    from cuda_http_fixtures import events

    from tensorfold.cuda import server
    from tests.test_cuda_admission import http_server, post

    tok, template = real_frontend
    reply = tok.encode("reason <b>\n</think>\n\nThe answer.\n\n<tool_call>\n<function=f>\n<parameter=a>\n1\n"
                       "</parameter>\n</function>\n</tool_call>", add_special_tokens=False).ids + [248046]
    assert [t for t in reply if t >= 248044] == [248069, 248058, 248059, 248046]

    class Engine:
        eos = (248046, 248044)

        def generate(self, prompt, max_tokens, sampling, on_tokens, draft=True):
            self.prompt = list(prompt)
            for index in range(0, len(reply), 3):
                if on_tokens(reply[index:index + 3]) or 248046 in reply[index:index + 3]:
                    break
            return {"generated": len(reply)}

    app = server.App.__new__(server.App)
    app.engine, app.served, app.tok, app.template = Engine(), "qwen4", tok, template
    app._prompt_reuse = server.PromptReuse()
    app.default_thinking, app.sampling, app.max_tokens = True, {"temperature": 0.0}, 4096
    app.native_context_window = app.context_window = 0
    app.lock = threading.Lock()
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object",
              "properties": {"a": {"type": "integer"}}}}}]
    body = {"messages": [{"role": "user", "content": "hi <think> x"}], "tools": tools, "stream": stream,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": True}}
    with http_server(app) as port:
        status, text = post(port, body, True)
    assert status == 200, text
    if stream:
        reasoning = content = ""
        calls = {}
        for event in events(text):
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                reasoning += delta.get("reasoning_content") or ""
                content += delta.get("content") or ""
                for call in delta.get("tool_calls", []):
                    entry = calls.setdefault(call["index"], {"name": "", "arguments": ""})
                    entry["name"] += call["function"].get("name") or ""
                    entry["arguments"] += call["function"].get("arguments") or ""
        calls = list(calls.values())
        assert content.strip() == "The answer."
    else:
        message = json.loads(text)["choices"][0]["message"]
        reasoning, content = message["reasoning_content"], message["content"]
        calls = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in message["tool_calls"]]
        assert content == "The answer."
    assert reasoning == "reason <b>\n"
    assert calls == [{"name": "f", "arguments": '{"a":1}'}]
    # The request's "<think>" is text (" <" "think" ">"); the generation prompt's is the control token.
    assert app.engine.prompt[-11:] == [5834, 361, 26003, 29, 830, 248046, 198, 248045, 74455, 198, 248068]


@needs_real
@pytest.mark.torch
@pytest.mark.parametrize("rank,etp", [(0, None), (7, None), (5, 4)])
def test_actual_qwen4_gguf_plans_at_tp8_with_its_embedded_head(rank, etp):
    pytest.importorskip("torch")
    from tensorfold.families.qwen4_exp.cuda.gguf_admission import capacity_options
    from tensorfold.families.qwen4_exp.cuda.gguf_weights import model_plan

    extra = {} if etp is None else {"expert_tensor_parallel_size": etp}
    target, plan = model_plan(REAL, (rank, 8), mtp=True, mtp_model_dir=REAL, draft_vocab="default", **extra)
    full = target.meta["full"]
    assert (full.layers, full.hidden, full.experts, full.moe_width, full.streams, full.low) == (40, 2048, 256, 512, 4, 256)
    assert target.cfg.ple_layers == [1] and target.layers[1].ple.ngram.rows == 160_003_584
    receipt = target.meta["mtp_import"]
    assert receipt["embedded_in_target"] is True and receipt["imported_tensor_count"] == sum(
        name.startswith("blk.40.") for name in plan.checkpoint.tensors)
    assert target.meta["mtp_vocabulary_selection"]["token_count"] == 79_591
    options = capacity_options(REAL, rank, 8, mtp=True, mtp_model_dir=REAL, **extra)
    assert options["host_resident"] == plan.checkpoint.tensors["per_layer_token_embd.weight"].nbytes


@pytest.mark.torch
@pytest.mark.parametrize("linear_heads", [(8, 16), (8, 24)])   # value/key ratio 2 (Qwen4-35B) and 3 (Flash Next)
@pytest.mark.parametrize("merged", [False, True])
def test_gdn_value_heads_restore_key_major_order_from_llama_cpp_tiling(tmp_path, linear_heads, merged):
    """llama.cpp's converter tiles value heads ([r, nk] from HF's grouped [nk, r]) and its
    gated-delta op reads key head ``v % nk``; the family reads key head ``h // r``."""
    pytest.importorskip("torch")
    from tensorfold.families.qwen4_exp.cuda.gguf_weights import model_plan

    nk, nv = linear_heads
    r, dv = nv // nk, 32
    # Independent copy of convert_hf_to_gguf _reorder_v_heads on head indices:
    # tiled position p holds HF grouped head tiled[p].
    tiled = np.arange(nv).reshape(nk, r).transpose(1, 0).reshape(-1)
    assert all(tiled[p] // r == p % nk for p in range(nv))   # GGML key head = position % nk
    path = tiny_model(tmp_path / "gdn.gguf", linear_heads=linear_heads, merged=merged)
    conv, heads = 2 * nk * dv, []
    for rank in range(8):
        weights, _ = model_plan(path, (rank, 8))
        gdn = weights.layers[0].gdn
        qkv, gate, beta, alpha = gdn.proj.parts
        positions = [lo for lo, _ in beta.row_ranges]
        heads.extend(int(tiled[p]) for p in positions)
        assert [lo - (nv if merged else 0) for lo, _ in alpha.row_ranges] == positions
        assert list(gdn.a_neg.indices) == list(gdn.dt_bias.indices) == positions
        assert gate.row_ranges == tuple(((conv + nv * dv if merged else 0) + p * dv, dv) for p in positions)
        assert gdn.out.columns == tuple((p * dv, dv) for p in positions)
        v_rows = [lo for lo, count in qkv.row_ranges for lo in range(lo, lo + count) if lo >= conv]
        assert v_rows == [conv + p * dv + i for p in positions for i in range(dv)]
    assert heads == list(range(nv))   # the gathered shards are HF grouped (key-major) order
