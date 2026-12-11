"""Independent tiny mixed-format GGUF files for loader/operator tests."""

from pathlib import Path
import struct

import numpy as np


def blocks(kind, rows, width, seed=19):
    rng = np.random.default_rng(seed)
    size, block = {0: (4, 1), 1: (2, 1), 30: (2, 1), 7: (24, 32), 8: (34, 32),
                   12: (144, 256), 13: (176, 256), 14: (210, 256), 20: (18, 32)}[kind]
    if width % block:
        raise ValueError("test tensor width must preserve its original blocks")
    if kind == 0:
        return (rng.normal(size=(rows, width)) * .01).astype("<f4").view(np.uint8).reshape(rows, -1)
    if kind in (1, 30):
        values = (rng.normal(size=(rows, width)) * .01).astype("<f4")
        return (values.astype("<f2") if kind == 1 else (values.view("<u4") >> 16).astype("<u2")).view(np.uint8)
    raw = rng.integers(0, 256, size=(rows * width // block, size), dtype=np.uint8)
    if kind == 14:  # Q6_K stores its FP16 super-block scale last
        raw[:, 208:] = np.frombuffer(struct.pack("<e", .0001), np.uint8)
        return raw.reshape(rows, -1)
    raw[:, :2] = np.frombuffer(struct.pack("<e", .001), np.uint8)
    if kind in (7, 12, 13):
        raw[:, 2:4] = np.frombuffer(struct.pack("<e", .0005 if kind != 7 else -.015), np.uint8)
    return raw.reshape(rows, -1)


def scalar_reference(raw, kind, width):
    """Slow scalar FP32 dequantizer, intentionally unlike the vectorized production decoder."""
    raw = np.asarray(raw, np.uint8)
    storage, block = {0: (4, 1), 1: (2, 1), 30: (2, 1), 7: (24, 32), 8: (34, 32),
                      12: (144, 256), 13: (176, 256), 20: (18, 32)}[kind]
    result = np.empty((raw.shape[0], width), np.float32)
    book = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    for row in range(raw.shape[0]):
        for col in range(width):
            b = bytes(raw[row, col // block * storage:(col // block + 1) * storage])
            i = col % block
            if kind == 0:
                value = struct.unpack("<f", b)[0]
            elif kind == 1:
                value = struct.unpack("<e", b)[0]
            elif kind == 30:
                value = struct.unpack("<f", b"\0\0" + b)[0]
            else:
                d = np.float32(struct.unpack("<e", b[:2])[0])
                if kind == 8:
                    value = d * struct.unpack("<b", b[2 + i:3 + i])[0]
                elif kind == 20:
                    value = d * book[(b[2 + i % 16] >> (4 * (i // 16))) & 15]
                elif kind == 7:
                    high = int.from_bytes(b[4:8], "little")
                    q = ((b[8 + i % 16] >> (4 * (i // 16))) & 15) | (((high >> i) & 1) << 4)
                    value = np.float32(d * q) + np.float32(struct.unpack("<e", b[2:4])[0])
                else:
                    g = i // 32
                    scales = b[4:16]
                    scale = scales[g] & 63 if g < 4 else (scales[g + 4] & 15) | ((scales[g - 4] >> 6) << 4)
                    minimum = scales[g + 4] & 63 if g < 4 else (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4)
                    q = (b[(16 if kind == 12 else 48) + i // 64 * 32 + i % 32] >> (4 * (g % 2))) & 15
                    if kind == 13:
                        q |= ((b[16 + i % 32] >> g) & 1) << 4
                    dm = np.float32(struct.unpack("<e", b[2:4])[0])
                    value = np.float32(np.float32(d * scale) * q) - np.float32(dm * minimum)
            result[row, col] = value
    return result


def write(path, tensors, metadata, *, sparse_tail=None):
    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    def value(item):
        if isinstance(item, bool):
            return struct.pack("<I?", 7, item)
        if isinstance(item, str):
            return struct.pack("<I", 8) + string(item)
        if isinstance(item, float):
            return struct.pack("<If", 6, item)
        if isinstance(item, (tuple, list)):
            if item and all(type(v) is str for v in item):
                return struct.pack("<IIQ", 9, 8, len(item)) + b"".join(string(v) for v in item)
            if item and all(type(v) is bool for v in item):
                return struct.pack("<IIQ", 9, 7, len(item)) + struct.pack("<" + "?" * len(item), *item)
            if item and all(type(v) is float for v in item):
                return struct.pack("<IIQ", 9, 6, len(item)) + struct.pack("<" + "f" * len(item), *item)
            wide = any(not -(2**31) <= i < 2**31 for i in item)
            kind, code = (11, "q") if wide else (5, "i")
            return struct.pack("<IIQ", 9, kind, len(item)) + b"".join(struct.pack("<" + code, i) for i in item)
        return struct.pack("<Iq", 11, item)

    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors) + int(sparse_tail is not None), len(metadata))
    for name, item in metadata.items():
        header += string(name) + value(item)
    payload = bytearray()
    for name, shape, kind, data in tensors:
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *reversed(shape))
        header += struct.pack("<IQ", kind, len(payload))
        payload.extend(np.asarray(data, np.uint8).tobytes())
        payload.extend(b"\0" * (-len(payload) % 32))
    tail_bytes = 0
    if sparse_tail is not None:
        # Only the real IQ4_NL PLE case needs a sparse extent; never allocate its full table in RAM.
        name, shape, kind = sparse_tail
        if kind != 20 or shape[-1] % 32:
            raise ValueError("sparse fixture tail must be block-aligned IQ4_NL")
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *reversed(shape))
        header += struct.pack("<IQ", kind, len(payload))
        tail_bytes = int(np.prod(shape)) // 32 * 18
    header += b"\0" * (-len(header) % 32)
    if sparse_tail is None:
        Path(path).write_bytes(header + payload)
    else:
        with Path(path).open("wb") as stream:
            stream.write(header)
            stream.write(payload)
            stream.truncate(len(header) + len(payload) + tail_bytes)
    return Path(path)


def tiny_model(path, *, linear_heads=(8, 16), linear_head_dim=32, experts=2, layers=2, attention_interval=2, ple_layer=None,
               ngram_base=20_000_000, ngram_divisor=128, merged=False, nextn=False, expert_kind=12, mtp_kind=12,
               indexer_top_k=8):
    """Bounded blocks, with real TP8 width80 and independently packed experts.

    ``merged`` writes the converter's shared-input concatenations
    (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject) as the Qwen4-35B GGUF
    does; ``nextn`` appends one embedded MTP block (block_count = layers + 1),
    its matrices in ``mtp_kind`` where the width holds whole blocks.
    """
    prefix = "qwen4exp."
    nk, nv = linear_heads
    conv = (2 * nk + nv) * linear_head_dim
    blocks_total = layers + int(nextn)
    fields = {
        "general.architecture": "qwen4exp", "tokenizer.ggml.eos_token_id": 14,
        "tokenizer.ggml.bos_token_id": 13,
        **{prefix + name: item for name, item in {
            "block_count": blocks_total, "context_length": 256, "embedding_length": 256,
            "attention.head_count": 8, "attention.head_count_kv": 2, "attention.key_length": 32,
            "attention.layer_norm_rms_epsilon": 1e-6, "rope.dimension_count": 8,
            "rope.dimension_sections": (1, 1, 2, 0), "rope.freq_base": 10000.0,
            "expert_count": experts, "expert_used_count": 1,
            "expert_feed_forward_length": 640, "expert_shared_feed_forward_length": 640,
            "ssm.conv_kernel": 4, "ssm.state_size": linear_head_dim, "ssm.group_count": nk,
            "ssm.time_step_rank": nv, "ssm.inner_size": nv * linear_head_dim, "full_attention_interval": attention_interval,
            "hyper_connection.count": 4, "hyper_connection.low_rank": 32,
            "attention.indexer.head_count": 2, "attention.indexer.key_length": 32,
            "attention.indexer.top_k": indexer_top_k,
            "attention.compress_ratios": tuple(4 if (i + 1) % attention_interval == 0 or i >= layers else 0
                                               for i in range(blocks_total)),
            "ple.layers": (), "ple.ngram_size": 3, "ple.heads_per_ngram": 8,
            "ple.conv_kernel": 4, "ple.eos_token_id": 13, "embedding_length_per_layer_input": 32,
        }.items()},
    }
    if nextn:
        fields[prefix + "nextn_predict_layers"] = 1
        fields[prefix + "attention.value_length"] = 32
        fields["tokenizer.ggml.tokens"] = tuple(f"<t{i}>" for i in range(32))  # the shared token-ID space
        fields[prefix + "attention.recurrent_layers"] = tuple(
            i < layers and (i + 1) % attention_interval != 0 for i in range(blocks_total))
    ngram = None
    if ple_layer is not None:
        from tensorfold.families.qwen4_exp.cuda.ngram import NGram

        if type(ple_layer) is not int or not 0 <= ple_layer < layers:
            raise ValueError("fixture PLE layer is outside its block inventory")
        ngram = NGram(vocab=32, ngram_size=3, heads_per_ngram=8, vocab_base=ngram_base,
                      divisor=ngram_divisor, seed=1234, eos=13, embed_dim=512, ple_index=0)
        fields.update({"qwen4exp.ple.layers": (ple_layer,),
                       "qwen4exp.ple.layer_multipliers": tuple(map(int, ngram.multipliers)),
                       "qwen4exp.ple.head_offsets": tuple(map(int, ngram.head_offsets)),
                       "qwen4exp.ple.head_vocab_sizes": tuple(map(int, ngram.head_sizes))})
    tensors = []

    def add(name, shape, kind=8, constant=None):
        rows, width = int(np.prod(shape[:-1])), shape[-1]
        data = blocks(kind, rows, width)
        if constant is not None:
            data = np.full(shape, constant, "<f4").view(np.uint8).reshape(rows, -1)
        tensors.append((name, shape, kind, data))

    def hc(base, inject=True, kind=8):
        if inject and merged:
            add(base + "down_inject.weight", (36, 1024), kind)
        else:
            add(base + "down.weight", (32, 1024), kind)
        add(base + "up.weight", (1024, 32))
        add(base + "norm.weight", (1024,), 0, 1)
        if inject and not merged:
            add(base + "inject.weight", (4, 1024), 0)

    def attention(base, kind=8):
        add(base + "attn_q.weight", (512, 256), kind)
        add(base + "attn_k.weight", (64, 256), kind)
        add(base + "attn_v.weight", (64, 256), kind)
        add(base + "attn_output.weight", (256, 256), kind)
        add(base + "indexer.q_proj.weight", (64, 256), 30)
        add(base + "indexer.k_proj.weight", (32, 256), 30)
        for name in ("attn_q_norm", "attn_k_norm", "indexer.q_norm", "indexer.k_norm"):
            add(base + name + ".weight", (32,), 0, 1)

    def moe(base, kind, down_kind=7, dense=8):
        add(base + "ffn_gate_exps.weight", (experts, 640, 256), kind)
        add(base + "ffn_up_exps.weight", (experts, 640, 256), kind)
        add(base + "ffn_down_exps.weight", (experts, 256, 640), down_kind)
        add(base + "ffn_gate_shexp.weight", (640, 256), dense)
        add(base + "ffn_up_shexp.weight", (640, 256), dense)
        add(base + "ffn_down_shexp.weight", (256, 640))
        add(base + "ffn_gate_inp.weight", (experts, 256), 0)
        add(base + "ffn_gate_inp_shexp.weight", (256,), 0)

    add("token_embd.weight", (32, 256))
    add("output.weight", (32, 256))
    hc("output_hc_", False)
    for layer in range(layers):
        base = f"blk.{layer}."
        hc(base + "hc_attn_")
        hc(base + "hc_ffn_")
        moe(base, expert_kind)
        if layer == ple_layer:
            add(base + "ple_key.weight", (1024, 512))
            add(base + "ple_value.weight", (256, 512))
            for name in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                add(base + name + ".weight", (256,), 0, 1)
            add(base + "ple_conv1d.weight", (1024, 4), 0, 0)
        if (layer + 1) % attention_interval:
            if merged:
                add(base + "attn_qkv_gate.weight", (conv + nv * linear_head_dim, 256))
                add(base + "ssm_beta_alpha.weight", (2 * nv, 256), 0)
            else:
                add(base + "attn_qkv.weight", (conv, 256))
                add(base + "attn_gate.weight", (nv * linear_head_dim, 256))
                add(base + "ssm_alpha.weight", (nv, 256), 0)
                add(base + "ssm_beta.weight", (nv, 256), 0)
            add(base + "ssm_a", (nv,), 0, -1)
            add(base + "ssm_dt.bias", (nv,), 0)
            add(base + "ssm_norm.weight", (linear_head_dim,), 0, 1)
            add(base + "ssm_conv1d.weight", (conv, 4), 0)
            add(base + "ssm_out.weight", (256, nv * linear_head_dim))
        else:
            attention(base)
    if nextn:
        # One embedded prediction block after the trunk, as the Qwen4-35B GGUF's blk.40.
        base = f"blk.{layers}."
        hc(base + "hc_attn_", kind=mtp_kind)
        hc(base + "hc_ffn_", kind=mtp_kind)
        attention(base, mtp_kind)
        moe(base, mtp_kind, down_kind=8, dense=mtp_kind)
        add(base + "nextn.eh_proj.weight", (256, 512), mtp_kind)
        add(base + "nextn.enorm.weight", (256,), 0, 1)
        add(base + "nextn.hnorm.weight", (1024,), 0, 1)
        hc(base + "nextn.hc_head_", False, kind=mtp_kind)
    return write(path, tensors, fields,
                 **({"sparse_tail": ("per_layer_token_embd.weight", (ngram.rows, ngram.dims), 20)}
                    if ngram is not None else {}))
