"""Frozen C1 inputs and sequence-sharded prefix receipts for the PP2 draft witness."""

import json
import os
import struct
from hashlib import sha256
from types import SimpleNamespace

import local_pipeline_actual as actor
import local_pipeline_verify as verify


TAP_ROWS = 128


def frozen_prefix(args):
    from tokenizers import __version__
    from tensorfold.families.deepseek_v4.serving_v41 import V41ChatTemplate
    from tensorfold.token_metadata import load_tokenizer
    from tools import matrix_benchmark as benchmark

    with args.plan.open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20 or benchmark.sha256(raw) != args.plan_sha256:
        raise ValueError("8K draft witness requires the bounded frozen matrix plan")
    plan = json.loads(raw)
    if (plan.get("schema") != benchmark.PLAN_SCHEMA or plan.get("version") != 1
            or plan.get("header") != benchmark.HEADER or plan.get("footer") != benchmark.FOOTER
            or plan.get("render") != "TensorFold DeepSeek-V4.1 native chat encoder, enable_thinking=False"
            or plan.get("tokenizers") != __version__):
        raise ValueError("frozen 8K plan schema, renderer or tokenizer version changed")
    token_sha = actor.digest(args.tokenizer / "tokenizer.json")
    template = V41ChatTemplate(args.tokenizer)
    template_sha = template.provenance()["sha256"]
    if token_sha != plan["tokenizer_sha256"] or template_sha != plan["template_sha256"]:
        raise ValueError("frozen 8K tokenizer or template identity changed")
    corpus = benchmark.load_corpus(args.corpus, plan["corpus_sha256"])
    key = benchmark.prompt_key(args.policy, "sync", 1, actor.PROMPT_ROWS, args.repeat, 0)
    entry = plan["prompts"].get(key)
    if (not isinstance(entry, dict) or entry["tokens"] != actor.PROMPT_ROWS
            or type(entry["start"]) is not int or type(entry["end"]) is not int
            or not 0 <= entry["start"] < entry["end"] <= len(corpus)):
        raise ValueError("frozen 8K plan lacks the requested C1 prompt")
    text = benchmark.message(key, corpus[entry["start"]:entry["end"]])
    if benchmark.sha256(text.encode()) != entry["sha256"]:
        raise ValueError("frozen C1 prompt text changed")
    body = benchmark.request_body(SimpleNamespace(model="deepseek-v4.1-flash", output_tokens=512),
                                  args.policy, key, text)
    ids = tuple(template.encode(load_tokenizer(args.tokenizer),
                                template.render(body["messages"], tools=None, enable_thinking=False)))
    if len(ids) != actor.PROMPT_ROWS or any(type(token) is not int or not 0 <= token < actor.VOCAB for token in ids):
        raise ValueError("frozen C1 renderer did not reproduce 8192 target vocabulary IDs")
    evidence = {"plan_sha256": args.plan_sha256, "corpus_sha256": plan["corpus_sha256"],
                "tokenizer_sha256": token_sha, "template_sha256": template_sha, "tokenizers": __version__,
                "prompt_key": key, "prompt_sha256": entry["sha256"],
                "token_sha256": benchmark.sha256(struct.pack(f"<{len(ids)}I", *ids)), "seed": body.get("seed")}
    return actor.Frame("draft-prefix", ((0, 0, len(ids)),), ids, ((len(ids) - 1, None),)), evidence


def bind_model_tokenizer(model, expected):
    tokenizer, config = model / "tokenizer.json", model / "config.json"
    if any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (tokenizer, config)):
        raise ValueError("8K draft witness requires the immutable native tokenizer and config")
    if actor.digest(tokenizer) != expected:
        raise ValueError("native model tokenizer differs from the frozen 8K plan")
    return actor.digest(config)


def tail(prefix_rows):
    if prefix_rows != actor.PROMPT_ROWS:
        raise ValueError("sequence-sharded prefix witness requires exactly 8192 rows")
    return tuple(range(prefix_rows - TAP_ROWS, prefix_rows))


def candidate_prefix(world, target, stage, out, fence, owners, namespace, prefix, head, policy):
    import torch
    from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeRow, PipelineDecode
    from tensorfold.families.deepseek_v4.cuda.target import Shard
    from tensorfold.families.deepseek_v4.cuda.dspark_head import RING
    import local_pipeline_proposal_verify as proposal

    length = len(prefix.ids)
    rows = tail(length)
    logical = actor.logical_frame(prefix)
    decode = PipelineDecode(world, target.c if stage.owns_output else None, namespace, max_tokens=length,
                            max_rows=1, max_frame_bytes=len(logical) + 256, vocabulary=actor.VOCAB,
                            timeout_s=240)
    owners["decode"] = decode
    local = tap_receipt = wire = None

    def compute(incoming, score_rows):
        nonlocal local, tap_receipt
        step = actor.step_for(target, prefix, [0])
        if stage.owns_input:
            return target.forward_stage(step)
        score = torch.tensor(score_rows, dtype=torch.int64, device=world.device)
        output = target.forward_stage(step, score, boundary=incoming,
                                      draft_taps=tuple((row, row) for row in rows))
        positions = output.tap_positions
        values = output.taps
        shard = Shard.of(length, 3, 4)
        if (output.tap_rows != rows or positions.tolist() != list(rows)
                or rows[0] < shard.first or rows[-1] >= shard.first + shard.rows):
            raise ValueError("TP4 prefix taps are not the exact final 128 owned sequence rows")
        expected = torch.zeros_like(head.ring[0])
        expected[:, positions % RING] = torch.stack(head.context_kv(head.combine(values), positions))
        head.insert_context(torch.zeros_like(positions), values, positions)
        head.note_rows(0, rows[0], length)
        if not head.covers(0, rows[0], length, length) or not torch.equal(head.ring[0], expected):
            raise ValueError("8K FT ring does not contain the independently indexed final prompt taps")
        tap_receipt = {"rows": list(rows), "positions": positions.tolist(), "owner": 7,
                       "stripe": [shard.first, shard.first + shard.rows],
                       "taps_sha256": verify._digest_tensor(values),
                       "ring_sha256": verify._digest_tensor(head.ring[0])}
        local = output.logits
        return local

    def observe(packet):
        nonlocal wire
        wire = actor.wire_receipt(packet, world.rank)

    chosen = decode.execute(0, length, logical, (DecodeRow(length - 1, length, policy),), compute, observe=observe)
    decode.close()
    del owners["decode"]
    choice = ((chosen[0].token,),) if world.rank == 0 else None
    anchor, = proposal.exchange_tokens(world, fence, f"native-8k-prefix/{namespace.hex()}/anchor", (0,), choice, 1, 1)
    return verify._record(out, verify.ROLES[0], world.rank, prefix, wire, local), anchor[0], tap_receipt


def control_prefix(world, target, stage, out, fence, role, prefix):
    """Direct donor plus a reference from the one rank owning the sequence tail."""
    import torch
    from tensorfold.families.deepseek_v4.cuda.target import DRAFT_TAP_LAYERS, Shard

    step, selected = actor.frame_inputs(target, prefix, [0], score=stage.owns_output)
    local = oracle = None
    if stage.owns_input:
        _, wire = actor.handoff(world, target, step, target.forward_stage(step))
    else:
        incoming, wire = actor.handoff(world, target, step)
        state = target._resume_stage(step, incoming)
        taps = []
        for layer in DRAFT_TAP_LAYERS:
            target.layers(state, 2 * (layer - stage.layer_ids.start))
            if world.rank == 7:
                shard = Shard.of(len(prefix.ids), target.w.rank, 4)
                wanted = tail(len(prefix.ids))
                if state["shard"] != shard or wanted[0] < shard.first or wanted[-1] >= shard.first + shard.rows:
                    raise ValueError("direct TP4 oracle lacks the actual last sequence stripe")
                hidden = state["hidden"][wanted[0] - shard.first:wanted[-1] - shard.first + 1]
                taps.append(hidden.mean(1).mul(2.0 ** -6).half())
        target.layers(state, target.units)
        local = target.end(state, selected)
        if taps:
            oracle = verify._digest_tensor(torch.cat(taps, dim=1))
    torch.cuda.synchronize(world.device)
    fence.wait()
    return verify._record(out, role, world.rank, prefix, wire, local), oracle


def check_tail_owner(receipt, oracle):
    wanted = list(tail(actor.PROMPT_ROWS))
    if (receipt["rows"] != wanted or receipt["positions"] != wanted or receipt["owner"] != 7
            or receipt["stripe"] != [6144, 8192] or oracle[:7] != [None] * 7
            or len(oracle) != 8 or oracle[7] != receipt["taps_sha256"]):
        raise ValueError("gathered prompt taps differ from their independent last TP4 sequence owner")


def prefix_receipt(out, ranks, role, prefix):
    import numpy as np
    from re import fullmatch

    rows = len(prefix.ids) // 4
    identity = sha256(actor.logical_frame(prefix)).hexdigest()
    wires, digests, values = [], [], []
    for rank, receipt in enumerate(ranks):
        item = receipt[role]["prefix"]
        wire = item["wire"]
        if (item["logical_sha256"] != identity or ("logits" in item) != (rank >= 4)
                or wire["peer"] != rank ^ 4 or wire["rows"] != rows
                or wire["bytes"] != rows * actor.WIRE_ROW_BYTES or not fullmatch(r"[0-9a-f]{64}", wire["sha256"])):
            raise ValueError("8K prefix physical wire or head ownership differs")
        wires.append(wire["sha256"])
        if rank < 4:
            continue
        shard = item["logits"]
        name = f"{role}-{rank}-{prefix.label}.f32"
        path = out / name
        shape = [1, actor.VOCAB // 4]
        if (shard["path"] != name or shard["shape"] != shape or not path.is_file() or path.is_symlink()
                or path.stat().st_size != shape[1] * 4 or actor.digest(path) != shard["sha256"]):
            raise ValueError("8K prefix raw score shard differs from its physical receipt")
        value = np.fromfile(path, dtype="<f4").reshape(shape)
        if not np.isfinite(value).all():
            raise ValueError("8K prefix contains invalid FP32 scores")
        digests.append(shard["sha256"])
        values.append(value)
    if wires[:4] != wires[4:]:
        raise ValueError("8K PP2 prefix stripes differ between the actual input and output peers")
    return (tuple(wires), tuple(digests)), np.concatenate(values, axis=1)
