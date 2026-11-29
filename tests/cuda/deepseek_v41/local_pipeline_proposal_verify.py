"""Private native TP4+PP2 DSpark proposal, target verdict and rollback witness."""

from argparse import ArgumentParser
from hashlib import sha256
import gc
import json
import os
from pathlib import Path
from re import fullmatch
from secrets import token_bytes

import local_pipeline_actual as actor
import local_pipeline_verify as verify


def prefix_frame(tape, lanes):
    if lanes not in (1, 2) or len(tape) < verify.PREFIX_ROWS + lanes:
        raise ValueError("native PP2 proposal witness requires one or two bounded prefix lanes")
    width = verify.PREFIX_ROWS
    return actor.Frame("draft-prefix", tuple((slot, 0, width) for slot in range(lanes)), tape[:width] * lanes,
                       tuple(((slot + 1) * width - 1, None) for slot in range(lanes)))


def token_rows(value, lanes, width, *, exact=True):
    if (not isinstance(value, (list, tuple)) or len(value) != lanes
            or any(not isinstance(row, (list, tuple)) or not 0 < len(row) <= width or exact and len(row) != width
                   or any(type(token) is not int or not 0 <= token < actor.VOCAB for token in row) for row in value)):
        raise ValueError("PP2 proposal witness received an invalid token vector")
    return tuple(tuple(row) for row in value)


def pack_frame(anchors, proposals, depth):
    lanes, width = len(anchors), depth + 1
    proposals = token_rows(proposals, lanes, depth)
    ids = tuple(token for anchor, drafts in zip(anchors, proposals, strict=True) for token in (anchor, *drafts))
    return actor.Frame("draft-packed", tuple((slot, verify.PREFIX_ROWS, width) for slot in range(lanes)),
                       ids, tuple((row, None) for row in range(len(ids))))


def accepted_frames(packed, emitted, tape):
    keep = verify.emitted_counts(packed, emitted)
    start, tokens, entries = 0, [], []
    for (slot, position, width), count in zip(packed.entries, keep, strict=True):
        tokens.extend(packed.ids[start:start + count])
        entries.append((slot, position, count))
        start += width
    accepted = actor.Frame("draft-accepted", tuple(entries), tuple(tokens), ())
    continued = actor.Frame("draft-continued", tuple((slot, position + count, 1) for slot, position, count in entries),
                             tuple(row[-1] for row in emitted),
                             tuple((slot, tape[verify.PREFIX_ROWS + slot]) for slot, _, _ in entries))
    return accepted, continued, keep


def exchange_tokens(world, fence, key, sources, value, lanes, width, *, exact=True):
    """Gather completed producer receipts across the private fixture's cohort."""
    if world.rank in sources:
        rows = token_rows(value, lanes, width, exact=exact)
        world.store.set(f"{key}/{world.rank}", json.dumps(rows, separators=(",", ":")).encode())
    fence.wait()
    keys = [f"{key}/{rank}" for rank in sources]
    receipts = world.store.multi_get(keys)
    if any(len(row) > 1024 or row != receipts[0] for row in receipts):
        raise ValueError("PP2 output ranks disagree on the same proposal or verdict")
    rows = token_rows(json.loads(receipts[0]), lanes, width, exact=exact)
    fence.wait()
    if not world.rank:
        for name in keys:
            world.store.delete_key(name)
    return rows


def policies(lanes, mode):
    sampled = actor.continuation_policy()
    if mode == "mixed":
        if lanes != 2:
            raise ValueError("mixed native PP2 proposals require two lanes")
        return None, sampled
    return (sampled if mode == "sampled" else None,) * lanes


def ft_metadata(root):
    from tensorfold.families.deepseek_v4.cuda.dspark_weights import Checkpoint

    ck = Checkpoint(root / "ft")
    config, index = root / "official/config.json", root / "ft/model.safetensors.index.json"
    files = sorted({entry[0] for entry in ck.entries.values()})
    if any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (*files, config, index)):
        raise ValueError("native proposal witness requires read-only FT mounts")
    return {"config_sha256": actor.digest(config), "index_sha256": actor.digest(index),
            "weights_identity": f"{ck.directory}:{sorted({path.name for path in files})}",
            "shards": [[str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
                       for path in files for info in (path.stat(),)]}


def load_bound_ft(draft, target, stage, metadata):
    from tensorfold.families.deepseek_v4.cuda import dspark_weights as dw

    weights = dw.load_ft(draft, target.g, rank=target.w.rank, world=target.w.tp,
                         vocab_first=target.w.rank * (target.g.vocab // target.w.tp), device=target.device, stage=stage)
    if weights.identity != metadata["weights_identity"] or ft_metadata(draft) != metadata:
        raise ValueError("native PP2 FT identity or file incarnation changed during proposal loading")
    return weights


def width_grants(target, report, depth):
    for slot in (0, 1):
        target.pool.detach(slot)
    capacity = verify.PREFIX_ROWS + depth + 2
    report["slot_grants"] = [list(target.pool.attach(slot, capacity)) for slot in (0, 1)]


def native_prefix(rank, out, target, stage, world, fence, owners, namespace, frame, head, lane_policies):
    import torch
    from tensorfold.families.deepseek_v4.cuda.pipeline_decode import DecodeRow, PipelineDecode

    # All prefix rows are actual model taps, not synthesized draft ring contents.
    width, lanes = verify.PREFIX_ROWS, len(frame.entries)
    rows = tuple(DecodeRow(row, width, policy) for (row, _), policy in zip(frame.probes, lane_policies, strict=True))
    decode = PipelineDecode(world, target.c if stage.owns_output else None, namespace, max_tokens=len(frame.ids),
                            max_rows=lanes, max_frame_bytes=4096, vocabulary=actor.VOCAB, timeout_s=240)
    owners["decode"] = decode
    wire = logits = taps_receipt = None

    def compute(incoming, score_rows):
        nonlocal logits, taps_receipt
        step = actor.step_for(target, frame, [0, 0])
        if stage.owns_input:
            return target.forward_stage(step)
        wanted = tuple((row, row % width) for row in range(len(frame.ids)))
        selected = torch.tensor(score_rows, dtype=torch.long, device=target.device)
        output = target.forward_stage(step, selected, boundary=incoming, draft_taps=wanted)
        slots = torch.arange(lanes, device=target.device, dtype=torch.int64).repeat_interleave(width)
        head.insert_context(slots, output.taps, output.tap_positions)
        for slot in range(lanes):
            head.note_rows(slot, 0, width)
            if not head.covers(slot, 0, width, width):
                raise RuntimeError("native PP2 prefix did not cover the draft read window")
        taps_receipt = {"rows": list(output.tap_rows), "positions": output.tap_positions.tolist(),
                        "taps_sha256": verify._digest_tensor(output.taps),
                        "ring_sha256": verify._digest_tensor(head.ring[:lanes])}
        logits = output.logits
        return logits

    def observe(packet):
        nonlocal wire
        wire = actor.wire_receipt(packet, rank)

    chosen = decode.execute(0, len(frame.ids), actor.logical_frame(frame), rows, compute, observe=observe)
    decode.close()
    del owners["decode"]
    anchor_rows = tuple((item.token,) for item in chosen) if rank == 0 else None
    anchors = exchange_tokens(world, fence, f"native-proposal/{namespace.hex()}/anchors", (0,), anchor_rows, lanes, 1)
    return verify._record(out, verify.ROLES[0], rank, frame, wire, logits), tuple(row[0] for row in anchors), taps_receipt


def live_verdict(target, stage, world, fence, namespace, depth, lanes, proposals, lane_policies, anchors, logits):
    from tensorfold.cuda.sampling import sample_rows
    from tensorfold.families.deepseek_v4.cuda import dspark_serving

    complete = target.c.gather(logits) if stage.owns_output else None
    emitted = None
    if world.rank == 4:
        emitted = []
        width = depth + 1
        for slot, (anchor, drafts, sampling) in enumerate(zip(anchors, proposals, lane_policies, strict=True)):
            rows = complete[slot * width:(slot + 1) * width]
            position = verify.PREFIX_ROWS
            if sampling is None:
                choices = sample_rows(rows, tuple(range(position + 1, position + 1 + width)), None)
                tokens = dspark_serving.decide([(token, None) for token in choices], anchor, drafts, depth, ())
            else:
                tokens = dspark_serving.decide_sampled(sampling, rows, anchor, drafts, position, depth, ())
            emitted.append(tuple(tokens))
    return exchange_tokens(world, fence, f"native-proposal/{namespace.hex()}/verdict", (4,), emitted, lanes, depth,
                           exact=False)


def _namespace(base, phase):
    return sha256(base + phase.encode()).digest()[:16]


def propose(rank, out, target, report, stage, world, fence, owners, namespace, draft, frame, depth, lane_policies):
    from tensorfold.families.deepseek_v4.cuda import dspark_weights as dw, pipeline_proposals
    from tensorfold.families.deepseek_v4.cuda.device_sampling import lane_noise, row_words
    from tensorfold.families.deepseek_v4.cuda.pipeline_proposals import PipelineProposalLane, PipelineProposals

    ft = ft_metadata(draft)
    startup = json.dumps({"target": report["checkpoint"], "ft": ft}, sort_keys=True, separators=(",", ":")).encode()
    if len(startup) >= 8192:
        raise ValueError("native PP2 proposal startup manifest is too large")
    n = len(lane_policies)
    owner = PipelineProposals(world, target, _namespace(namespace, "embed"), max_anchors=n,
                              max_frame_bytes=8192, timeout_s=240)
    owners["proposals"] = owner
    weights = load_bound_ft(draft, target, stage, ft) if stage.owns_output else None
    owner.prepare(startup, weights)
    prefix, anchors, taps = native_prefix(rank, out, target, stage, world, fence, owners,
                                          _namespace(namespace, "prefix"), frame, owner.head, lane_policies)
    lanes = tuple(PipelineProposalLane(slot, verify.PREFIX_ROWS, anchor,
                                       lane_noise(row_words(sampling)) if sampling is not None else None)
                  for slot, (anchor, sampling) in enumerate(zip(anchors, lane_policies, strict=True)))
    logical = actor.logical_frame(frame)
    results = []
    for sequence in (1, 2):
        local = owner.draft(sequence, logical, lanes, depth=depth)
        results.append(exchange_tokens(world, fence, f"native-proposal/{namespace.hex()}/{sequence}",
                                       (4, 5, 6, 7), None if local is None else local.tolist(), n, depth))
    if results[0] != results[1]:
        raise ValueError("same-layout and same-shape native DSpark proposal repeat differed")
    report["proposal"] = {"anchors": anchors, "ids": results[0], "same_shape_repeat_exact": True,
                          "ft": ft, "draft_weights_bytes": None if weights is None else weights.nbytes(),
                          "draft_weights_identity": None if weights is None else weights.identity,
                          "prefix_taps": taps, "source_sha256": {module.__name__: actor.digest(Path(module.__file__))
                                                                for module in (dw, pipeline_proposals)}}
    return prefix, anchors, results[0]


def worker(rank, model, draft, degree, out, tape, depth, lanes, mode, port, fence, namespace):
    import torch
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    local = world = primary = None
    owners, results = {}, {}
    prompt = prefix_frame(tape, lanes)
    lane_policies = policies(lanes, mode)
    try:
        with torch.inference_mode():
            world = open_comm(rank, 8, "127.0.0.1", port, backend="nccl", timeout_s=240)
            stage = LocalPipelineStage(rank // 4)
            local = open_comm(rank % 4, 4, "127.0.0.1", port + 1 + stage.index, backend="nccl", timeout_s=240)
            for role in verify.ROLES:
                torch.cuda.reset_peak_memory_stats(world.device)
                target, report = actor.build_target(rank, model, degree, world, stage, local, owners, role)
                width_grants(target, report, depth)
                progress = [0, 0]
                if role == verify.ROLES[0]:
                    report["prefix"], anchors, proposals = propose(rank, out, target, report, stage, world, fence,
                                                                   owners, namespace, draft, prompt, depth, lane_policies)
                    for slot, start, count in prompt.entries:
                        progress[slot] = start + count
                    packed = pack_frame(anchors, proposals, depth)

                    def verdict(logits):
                        return live_verdict(target, stage, world, fence, namespace, depth, lanes, proposals,
                                            lane_policies, anchors, logits)

                    report["packed"], report["restore"] = verify.speculative_step(
                        rank, out, target, stage, world, packed, progress, fence, owners, _namespace(namespace, "verify"),
                        None, verdict=verdict)
                    emitted = report["restore"]["emitted"]
                    accepted, continued, _ = accepted_frames(packed, emitted, tape)
                else:
                    report["prefix"] = verify.donor_step(rank, out, role, target, stage, world, prompt, progress, fence)
                    if role == verify.ROLES[1]:
                        report["packed"] = verify.donor_step(rank, out, role, target, stage, world, packed, progress, fence)
                    else:
                        report["accepted"] = verify.donor_step(rank, out, role, target, stage, world, accepted, progress, fence)
                        report["temporal"] = verify.temporal_state(target)
                if role != verify.ROLES[1]:
                    report["continued"] = verify.donor_step(rank, out, role, target, stage, world, continued, progress, fence)
                actor.retire_target(target, report)
                if role == verify.ROLES[0]:
                    owners["proposals"].close()
                    del owners["proposals"]
                results[role] = report
                del target
                if stage.owns_input:
                    owners["engram"].close()
                    del owners["engram"]
                gc.collect()
                torch.cuda.empty_cache()
                fence.wait()
    except BaseException as error:
        primary = error
    failures = []
    for comm in (local, world):
        if comm is not None:
            try:
                comm.close(abort=primary is not None)
            except BaseException as error:
                failures.append(error)
    fenced = True
    if primary is not None:
        try:
            torch.cuda.synchronize()
        except BaseException as error:
            fenced = False
            failures.append(error)
    for kind, owner in owners.items():
        if kind == "speculation" or kind != "files" and not fenced:
            continue
        try:
            owner.close()
        except BaseException as error:
            failures.append(error)
    raise_failures(primary, failures)
    actor.write(out / f"rank-{rank}.json", {"rank": rank, "pid": os.getpid(), **results})


def reference_verdict(rows, proposals, depth, lane_policies, sampled_tokens):
    result = []
    width, position = depth + 1, verify.PREFIX_ROWS
    for slot, (drafts, sampling) in enumerate(zip(proposals, lane_policies, strict=True)):
        scores = rows[slot * width:(slot + 1) * width]
        positions = tuple(range(position + 1, position + 1 + width))
        choices = (scores.argmax(axis=1).tolist() if sampling is None else sampled_tokens(scores, positions, sampling))
        retained = []
        for token, draft in zip(choices, drafts, strict=False):
            retained.append(token)
            if token != draft or len(retained) == depth:
                break
        result.append(tuple(retained))
    return tuple(result)


def compare(out, tape, depth, lanes, mode, degree, sampled_tokens):
    ranks = [json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    reference = ranks[0][verify.ROLES[0]]["proposal"]
    anchors = tuple(row[0] for row in token_rows([[token] for token in reference["anchors"]], lanes, 1))
    proposals = token_rows(reference["ids"], lanes, depth)
    emitted = token_rows(ranks[0][verify.ROLES[0]]["restore"]["emitted"], lanes, depth, exact=False)
    wanted_rows = list(range(verify.PREFIX_ROWS * lanes))
    wanted_positions = list(range(verify.PREFIX_ROWS)) * lanes
    taps = ranks[4][verify.ROLES[0]]["proposal"]["prefix_taps"]
    for rank, record in enumerate(ranks):
        trial = record[verify.ROLES[0]]
        item = trial["proposal"]
        if (any(item[key] != reference[key] for key in ("anchors", "ids", "ft", "source_sha256"))
                or item["same_shape_repeat_exact"] is not True
                or token_rows(trial["restore"]["emitted"], lanes, depth, exact=False) != emitted):
            raise ValueError("native PP2 proposal or committed feedback differs across ranks")
        if rank < 4:
            if any(item[key] is not None for key in ("prefix_taps", "draft_weights_bytes", "draft_weights_identity")):
                raise ValueError("native PP2 input stage unexpectedly owned the draft head")
        elif (item["prefix_taps"] != taps or taps["rows"] != wanted_rows or taps["positions"] != wanted_positions
                or any(not fullmatch(r"[0-9a-f]{64}", taps[key]) for key in ("taps_sha256", "ring_sha256"))
                or item["draft_weights_identity"] != reference["ft"]["weights_identity"]
                or type(item["draft_weights_bytes"]) is not int or item["draft_weights_bytes"] <= 0):
            raise ValueError("native PP2 draft identity, tap or ring ownership receipts disagree")
    prompt = prefix_frame(tape, lanes)
    packed = pack_frame(anchors, proposals, depth)
    accepted, continued, keep = accepted_frames(packed, emitted, tape)
    report = verify.compare(out, (prompt, packed, accepted, continued), keep, degree)
    _, prefix_scores = verify._read_frame(out, ranks, verify.ROLES[1], "prefix", prompt)
    _, packed_scores = verify._read_frame(out, ranks, verify.ROLES[1], "packed", packed)
    lane_policies = policies(lanes, mode)
    expected_anchors = tuple(int(prefix_scores[slot].argmax()) if policy is None else
                             sampled_tokens(prefix_scores[slot:slot + 1], (verify.PREFIX_ROWS,), policy)[0]
                             for slot, policy in enumerate(lane_policies))
    if anchors != expected_anchors or emitted != reference_verdict(packed_scores, proposals, depth, lane_policies, sampled_tokens):
        raise ValueError("native PP2 committed target choices differ from independent packed replay")
    report.update({"proposal_ids": proposals, "anchor_ids": anchors, "committed_emitted_ids": emitted,
                   "actual_ft_draft_repeat_exact": True, "anchors_and_verdict_match_packed_replay": True,
                   "ft": reference["ft"], "prefix_taps": taps, "policy": mode, "lanes": lanes, "depth": depth})
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path, required=True)
    parser.add_argument("--tape-sha256", required=True)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3, 4, 5), default=3)
    parser.add_argument("--lanes", type=int, choices=(1, 2), default=2)
    parser.add_argument("--policy", choices=("greedy", "sampled", "mixed"))
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    mode = args.policy or ("mixed" if args.lanes == 2 else "greedy")
    if mode == "mixed" and args.lanes != 2:
        parser.error("mixed native PP2 proposals require two lanes")
    tape = actor.frames(args.tape, args.tape_sha256)[0].ids
    prefix = prefix_frame(tape, args.lanes)
    plan = {"roles": verify.ROLES, "proposal": "actual TP4 FT head", "prefix": json.loads(actor.logical_frame(prefix)),
            "depth": args.depth, "lanes": args.lanes, "target_etp": args.etp, "policy": mode,
            "worker_timeout_s": actor._ARM_TIMEOUT_S * len(verify.ROLES), "max_emitted_per_lane": args.depth}
    if args.describe:
        print(json.dumps(plan, sort_keys=True))
        return
    if None in (args.model, args.draft, args.out, args.port) or not 1024 <= args.port <= 65533:
        parser.error("native proposal witness needs immutable model and FT mounts, fresh output and three ports")
    if (os.environ.get("TRITON_INTERPRET", "0") != "0" or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json", args.draft))):
        parser.error("native proposal witness requires native CUDA, fresh output and immutable checkpoint mounts")

    import torch
    from tensorfold.cuda.sampling import sample_rows

    raw, topology = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(raw)
    (args.out / "topology.txt").write_text(topology)
    actor.write(args.out / "plan.json", plan)
    fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
    workers = torch.multiprocessing.spawn(worker, args=(args.model, args.draft, args.etp, args.out, tape, args.depth,
                                                       args.lanes, mode, args.port, fence, token_bytes(16)), nprocs=8, join=False)
    actor.join_workers(workers, plan["worker_timeout_s"])
    if actor.hardware() != (raw, topology):
        raise RuntimeError("GPU roster, topology or power cap changed during native proposal witness")

    def sampled_oracle(rows, positions, policy):
        return sample_rows(torch.from_numpy(rows).to("cuda:0"), positions, policy)

    report = compare(args.out, tape, args.depth, args.lanes, mode, args.etp, sampled_oracle)
    report.update({"tape_sha256": args.tape_sha256, "actor_sha256": actor.digest(Path(actor.__file__)),
                   "witness_sha256": actor.digest(Path(__file__)), "torch": str(torch.__version__),
                   "torch_git": torch.version.git_version, "cuda": torch.version.cuda})
    actor.write(args.out / "verdict.json", report)


if __name__ == "__main__":
    main()
