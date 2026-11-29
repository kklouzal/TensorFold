"""Private eight-V100 PP2 forced target verification and rollback witness."""

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
from math import log
import gc
import json
import os
from pathlib import Path
from re import fullmatch
from secrets import token_bytes
from time import monotonic, sleep

import local_pipeline_actual as actor


PREFIX_ROWS = 127                 # verify crosses the 128-row window's wrap and a ratio-two cut
PAGE_TOKENS = 64
ROLES = ("pp2-verify", "pp2-packed", "pp2-accepted")


def verify_plan(tape, depth, keep):
    if type(depth) is not int or not 1 <= depth <= 5:
        raise ValueError("forced native verify depth must be one through five")
    width = depth + 1             # anchor plus the forced candidates
    if (type(keep) is not tuple or len(keep) != 2 or any(type(n) is not int or not 0 <= n <= width for n in keep)
            or sum(keep) == 2 * width):
        raise ValueError("keep two bounded input counts with at least one rejected input")
    prefix = tape[:PREFIX_ROWS]
    candidates = (tape[PREFIX_ROWS:PREFIX_ROWS + width], tape[PREFIX_ROWS + width:PREFIX_ROWS + 2 * width])
    follow = tape[PREFIX_ROWS + 2 * width:PREFIX_ROWS + 2 * width + 4]
    if len(prefix) != PREFIX_ROWS or any(len(row) != width for row in candidates) or len(follow) != 4:
        raise ValueError("forced verify requires the pinned long tape")
    prompt = actor.Frame("verify-prefix", ((0, 0, PREFIX_ROWS), (1, 0, PREFIX_ROWS)), prefix * 2, ())
    packed = actor.Frame("verify-packed", ((0, PREFIX_ROWS, width), (1, PREFIX_ROWS, width)),
                         candidates[0] + candidates[1], tuple((row, None) for row in range(2 * width)))
    accepted = actor.Frame("verify-accepted", tuple((slot, PREFIX_ROWS, n) for slot, n in enumerate(keep) if n),
                           candidates[0][:keep[0]] + candidates[1][:keep[1]], ())
    continued = actor.Frame("verify-continued", tuple((slot, PREFIX_ROWS + n, 1) for slot, n in enumerate(keep)),
                             follow[:2], ((0, follow[2]), (1, follow[3])))
    return prompt, packed, accepted, continued


def _window(target):
    import torch

    return torch.stack([target.pool.rings[i][:2] for i in target.w.stage.layer_ids]).cpu()


def check_window(before, proposed, after, width, keep):
    """Compare complete owned ring images, including the exact rejected bytes."""
    import torch

    written = before.clone()
    committed = before.clone()
    changed = 0
    for slot, count in enumerate(keep):
        indices = (torch.arange(width) + PREFIX_ROWS) % before.shape[2]
        written[:, slot, indices] = proposed[:, slot, indices]
        committed[:, slot, indices[:count]] = proposed[:, slot, indices[:count]]
        changed += int(torch.count_nonzero(proposed[:, slot, indices[count:]] != before[:, slot, indices[count:]]))
    if not torch.equal(written, proposed) or not torch.equal(committed, after):
        raise ValueError("native PP2 window writes or accepted/rejected restoration differed")
    if not changed:
        raise ValueError("native PP2 verification did not exercise observable rejected window writes")
    return changed


def _digest_tensor(tensor):
    return sha256(tensor.detach().cpu().contiguous().numpy()).hexdigest()


def temporal_state(target):
    return {
        "history": None if target.hash_state is None else _digest_tensor(target.hash_state.history[:2]),
        "c2_committed": {str(layer): state.committed[:2].tolist() for layer, state in target.c2.items()},
        "c2_partials": {str(layer): [_digest_tensor(row) for row in state.partial[:2]]
                        for layer, state in target.c2.items()},
    }


def commit_callbacks(owner, world):
    def check(_frame, decisions):
        owner.validate_commit(tuple(count for _, count in decisions))

    def apply(_frame, decisions):
        owner.commit(tuple(count for _, count in decisions))

    def fence(deadline):
        while not owner.commit_complete():
            world.check()
            if monotonic() >= deadline:
                raise TimeoutError("native PP2 verify local restoration timed out")
            sleep(0)
        world.check()
        return True

    return dict(check=check, apply=apply, fence=fence)


def _record(out, role, rank, frame, wire, logits):
    result = {"logical_sha256": sha256(actor.logical_frame(frame)).hexdigest(), "wire": wire}
    if logits is not None:
        result["logits"] = actor.score_record(out, role, rank, frame.label, logits, (len(frame.probes), actor.VOCAB // 4))
    return result


def donor_step(rank, out, role, target, stage, world, frame, progress, fence):
    import torch

    step, logits = actor.frame_inputs(target, frame, progress, score=stage.owns_output and bool(frame.probes))
    values = None
    if stage.owns_input:
        _, wire = actor.handoff(world, target, step, target.forward_stage(step))
    else:
        boundary, wire = actor.handoff(world, target, step)
        values = target.forward_stage(step, logits, boundary=boundary)
    torch.cuda.synchronize(world.device)
    for slot, start, count in frame.entries:
        progress[slot] = start + count
    fence.wait()
    return _record(out, role, rank, frame, wire, values)


def speculative_step(rank, out, target, stage, world, frame, progress, fence, owners, namespace, keep):
    import torch
    from tensorfold.families.deepseek_v4.cuda.pipeline_commit import PipelineCommit, PipelineVerifyFrame
    from tensorfold.families.deepseek_v4.cuda.pipeline_transport import PipelineTransport
    from tensorfold.families.deepseek_v4.cuda.speculation import PipelineInputSpeculation, PipelineWindowRollback

    frame_bytes = actor.logical_frame(frame)
    inputs = tuple((slot, count) for slot, _, count in frame.entries)
    decisions = tuple((slot, count) for (slot, _), count in zip(inputs, keep, strict=True))
    width = inputs[0][1]
    owner = PipelineInputSpeculation(target) if stage.owns_input else PipelineWindowRollback(target)
    owners["speculation"] = owner
    transport = PipelineTransport(world, namespace, max_tokens=len(frame.ids), max_frame_bytes=len(frame_bytes), timeout_s=240)
    owners["transport"] = transport
    commit = PipelineCommit(world, namespace, slots=2, max_inputs=width, max_frame_bytes=len(frame_bytes), timeout_s=240)
    owners["commit"] = commit
    before = _window(target)
    previous = temporal_state(target)
    wire = None

    def compute(incoming):
        step = owner.begin(replace(actor.step_for(target, frame, progress), spec=owner))
        if stage.owns_input:
            state = target.begin_pipeline_verify(step)
        else:
            owner.validate_step(target, step)
            state = target._resume_stage(step, incoming)
        target.layers(state, target.units)
        if stage.owns_input:
            return state["boundary"]
        return target.end(state, torch.arange(step.ids.numel(), dtype=torch.long, device=world.device))

    def observe(packet):
        nonlocal wire
        wire = actor.wire_receipt(packet, rank)

    logits = transport.execute(0, len(frame.ids), frame_bytes, compute, observe=observe)
    proposed = _window(target)
    if temporal_state(target) != previous:
        raise ValueError("packed PP2 verify changed committed Engram/C2 state before acceptance")
    commit.prepare(PipelineVerifyFrame(0, frame_bytes, inputs), **commit_callbacks(owner, world))
    receipt = commit.commit(0, decisions if rank == 0 else None)
    if (receipt.sequence, receipt.decisions) != (0, decisions) or not owner.retire():
        raise RuntimeError("native PP2 verify did not retire after all commit receipts")
    changed = check_window(before, proposed, _window(target), width, keep)
    current = temporal_state(target)
    for layer, rows in previous["c2_partials"].items():
        if any(rows[slot] != current["c2_partials"][layer][slot] for slot, count in enumerate(keep) if not count):
            raise ValueError("native PP2 commit changed the C2 partial of a fully rejected slot")
    for slot, count in decisions:
        progress[slot] += count
    transport.close()
    commit.close()
    for kind in ("transport", "commit", "speculation"):
        del owners[kind]
    fence.wait()
    return (_record(out, ROLES[0], rank, frame, wire, logits),
            {"sequence": receipt.sequence, "decisions": decisions, "changed_rejected_bytes": changed,
             "exact_window_restore": True, "temporal": current})


def worker(rank, model, degree, out, plan, keep, port, fence, namespace, typed_state=False):
    import torch
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    local = world = primary = None
    owners, results = {}, {}
    prompt, packed, accepted, continued = plan
    if typed_state:
        import local_pipeline_verify_state as typed
        projected, diagnostics = {}, {}
        frontiers = tuple(start for _, start, _ in continued.entries)
        packed_end = tuple(start + count for _, start, count in packed.entries)
        roles = (*ROLES, "dead-suffix", "accepted-live")
    else:
        roles = ROLES
    try:
        with torch.inference_mode():
            world = open_comm(rank, 8, "127.0.0.1", port, backend="nccl", timeout_s=240)
            stage = LocalPipelineStage(rank // 4)
            local = open_comm(rank % 4, 4, "127.0.0.1", port + 1 + stage.index, backend="nccl", timeout_s=240)
            for role in roles:
                intervention = role not in ROLES
                receipt_role = ROLES[0] if intervention else role
                directory = out / role if intervention else out
                torch.cuda.reset_peak_memory_stats(world.device)
                target, report = actor.build_target(rank, model, degree, world, stage, local, owners, role)
                for slot in (0, 1):
                    target.pool.detach(slot)
                capacity = PREFIX_ROWS + packed.entries[0][2] + 1
                report["slot_grants"] = [list(target.pool.attach(slot, capacity)) for slot in (0, 1)]
                progress = [0, 0]
                report["prefix"] = donor_step(rank, directory, receipt_role, target, stage, world, prompt, progress,
                                               fence)
                if typed_state:
                    prefix_state = typed.capture(target, tuple(progress))
                if receipt_role == ROLES[0]:
                    identity = sha256(namespace + role.encode()).digest()[:16] if intervention else namespace
                    report["packed"], report["restore"] = speculative_step(
                        rank, directory, target, stage, world, packed, progress, fence, owners, identity, keep)
                elif role == ROLES[1]:
                    report["packed"] = donor_step(rank, out, role, target, stage, world, packed, progress, fence)
                else:
                    if accepted.ids:
                        report["accepted"] = donor_step(rank, out, role, target, stage, world, accepted, progress, fence)
                    report["temporal"] = temporal_state(target)
                if typed_state:
                    if tuple(progress) != (packed_end if role == ROLES[1] else frontiers):
                        raise ValueError("typed witness projected the wrong committed/packed frontier")
                    shadow = role == ROLES[1]
                    state = typed.capture(target, frontiers, prefix=prefix_state if shadow else None,
                                          prefix_cut=PREFIX_ROWS if shadow else None)
                    baseline_pages = typed.cache_rows(target, frontiers, packed_end) if receipt_role == ROLES[0] else None
                    projected[role] = {"prefix": prefix_state, "live": state, "dead": baseline_pages,
                                       "temporal": temporal_state(target)}
                    if intervention:
                        original = projected[ROLES[0]]
                        if (not typed.equal_rows(state, original["live"])
                                or not typed.equal_rows(baseline_pages, original["dead"])
                                or projected[role]["temporal"] != original["temporal"]):
                            raise ValueError("typed intervention did not independently replay the speculative state")
                        if role == "dead-suffix":
                            changes = typed.change_dead(target, frontiers, packed_end, prefix_state)
                            if not typed.equal_rows(typed.capture(target, frontiers), state):
                                raise ValueError("dead-suffix change touched committed logical rows")
                        else:
                            changes = typed.transplant(target, frontiers, projected[ROLES[2]]["live"])
                            if not typed.equal_rows(typed.cache_rows(target, frontiers, packed_end), baseline_pages):
                                raise ValueError("accepted-live transplant touched dead packed rows")
                        projected[role]["changes"] = changes
                if role != ROLES[1]:
                    report["continued"] = donor_step(rank, directory, receipt_role, target, stage, world, continued,
                                                     progress, fence)
                actor.retire_target(target, report)
                if intervention:
                    diagnostics[role] = report
                else:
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
            # Keep pending owners in the failed worker until process retirement.
            continue
        try:
            owner.close()
        except BaseException as error:
            failures.append(error)
    raise_failures(primary, failures)
    actor.write(out / f"rank-{rank}.json", {"rank": rank, "pid": os.getpid(), **results})
    if typed_state:
        typed.write_rank(actor, out, rank, projected, diagnostics, ROLES)


def _read_frame(out, ranks, role, label, frame):
    import numpy as np

    identity = sha256(actor.logical_frame(frame)).hexdigest()
    wires, scores, digests = [], [], []
    for rank, receipt in enumerate(ranks):
        record = receipt[role][label]
        if record["logical_sha256"] != identity or ("logits" in record) != (rank >= 4 and bool(frame.probes)):
            raise ValueError("forced verify frame identity or score ownership changed")
        rows = len(frame.ids)  # these frozen fixtures are below the sequence-parallel split
        wire = record["wire"]
        if (wire["peer"] != rank ^ 4 or wire["rows"] != rows or wire["bytes"] != rows * actor.WIRE_ROW_BYTES
                or not fullmatch(r"[0-9a-f]{64}", wire["sha256"])):
            raise ValueError("forced verify wire receipt has the wrong peer or geometry")
        wires.append(wire["sha256"])
        if "logits" not in record:
            continue
        shape = (len(frame.probes), actor.VOCAB // 4)
        name = f"{role}-{rank}-{frame.label}.f32"
        path = out / name
        item = record["logits"]
        if (item["path"] != name or item["shape"] != list(shape) or path.is_symlink() or not path.is_file()
                or path.stat().st_size != 4 * shape[0] * shape[1] or actor.digest(path) != item["sha256"]):
            raise ValueError("forced verify score receipt has wrong shape, bytes or identity")
        values = np.fromfile(path, dtype="<f4").reshape(shape)
        if not np.isfinite(values).all():
            raise ValueError("forced verify contains nonfinite scores")
        scores.append(values)
        digests.append(item["sha256"])
    if wires[:4] != wires[4:]:
        raise ValueError("forced verify boundary is not byte-identical between peers")
    return (tuple(wires), tuple(digests)), np.concatenate(scores, axis=1) if scores else None


def compare(out, plan, keep, degree):
    import numpy as np

    prompt, packed, accepted, continued = plan
    ranks = [json.loads((out / f"rank-{rank}.json").read_bytes()) for rank in range(8)]
    if ([record["rank"] for record in ranks] != list(range(8)) or len({r["pid"] for r in ranks}) != 8
            or any(set(record) != {"rank", "pid", *ROLES} for record in ranks)
            or len({r[role]["checkpoint"] for r in ranks for role in ROLES}) != 1):
        raise ValueError("forced verify did not retire one same-checkpoint eight-rank cohort")
    fields = ("checkpoint_files", "model", "source_sha256", "owned_layers", "engram_owner", "compact_w576",
              "page_bytes", "sources", "pages", "slot_grants", "local_experts")
    origin = ranks[0][ROLES[1]]
    native = {key: (value["path"], value["sha256"]) for key, value in origin["native"].items()}
    pages = sum(-(-tokens // PAGE_TOKENS) for tokens in (actor.PROMPT_ROWS + actor.FORCED, actor.SHORT + actor.FORCED))
    grant_pages = -(-(PREFIX_ROWS + packed.entries[0][2] + 1) // PAGE_TOKENS)
    for rank, record in enumerate(ranks):
        reference = record[ROLES[1]]
        first = 0 if rank < 4 else 20
        sources = {"2": 2, "8": 2, "14": 2} if rank < 4 else {"20": 1}
        for role in ROLES:
            arm = record[role]
            grants = arm["slot_grants"]
            if (any(arm[key] != reference[key] for key in fields) or arm["pages_retired"] is not True
                    or any(arm[key] != origin[key] for key in ("checkpoint_files", "model", "source_sha256"))
                    or arm["owned_layers"] != list(range(first, first + 20)) or arm["engram_owner"] is not (rank < 4)
                    or arm["local_experts"] != 384 * degree // 4
                    or arm["page_bytes"] != (32640 if rank < 4 else 21760)
                    or arm["sources"] != sources or arm["pages"] != pages or arm["compact_w576"] is not (degree == 4)
                    or type(grants) is not list or len(grants) != 2
                    or any(type(row) is not list or len(row) != grant_pages for row in grants)
                    or any(type(page) is not int or not 0 <= page < pages for row in grants for page in row)
                    or len({page for row in grants for page in row}) != 2 * grant_pages
                    or {key: (value["path"], value["sha256"]) for key, value in arm["native"].items()} != native):
                raise ValueError("forced verify changed stage ownership, ABI or retirement")
        restore = record[ROLES[0]]["restore"]
        temporal, replay = restore["temporal"], record[ROLES[2]]["temporal"]
        history = temporal["history"]
        valid_history = (type(history) is str and fullmatch(r"[0-9a-f]{64}", history) is not None
                         if rank < 4 else history is None)
        c2_committed = {layer: [PREFIX_ROWS + count for count in keep] for layer, ratio in sources.items() if ratio == 2}
        if (restore["sequence"] != 0 or restore["decisions"] != [[slot, n] for slot, n in enumerate(keep)]
                or restore["exact_window_restore"] is not True or type(restore["changed_rejected_bytes"]) is not int
                or restore["changed_rejected_bytes"] <= 0 or not valid_history or history != replay["history"]
                or temporal["c2_committed"] != c2_committed or replay["c2_committed"] != c2_committed):
            raise ValueError("forced verify did not retain the replay's committed logical history")

    prefixes = [_read_frame(out, ranks, role, "prefix", prompt)[0] for role in ROLES]
    if prefixes[0] != prefixes[1] or prefixes[0] != prefixes[2]:
        raise ValueError("forced verify arms did not start from the same prefix bytes")
    verify_key, _ = _read_frame(out, ranks, ROLES[0], "packed", packed)
    packed_key, _ = _read_frame(out, ranks, ROLES[1], "packed", packed)
    if verify_key != packed_key:
        raise ValueError("same-shape packed D0 and speculative target changed wire or logit bytes")
    if accepted.ids:
        _read_frame(out, ranks, ROLES[2], "accepted", accepted)
    _, actual = _read_frame(out, ranks, ROLES[0], "continued", continued)
    _, replay = _read_frame(out, ranks, ROLES[2], "continued", continued)

    def metrics(row, token):
        row = row.astype(np.float64)
        high = float(row.max())
        return {"greedy": int(row.argmax()), "logprob": float(row[token]) - (high + log(float(np.exp(row - high).sum())))}

    continuation = [{"slot": slot, "target": token, "verify": metrics(actual[slot], token),
                     "accepted_replay": metrics(replay[slot], token),
                     "max_abs_logit_delta": float(np.max(np.abs(actual[slot].astype(np.float64) - replay[slot])))}
                    for slot, (_, token) in enumerate(continued.probes)]
    return {"checkpoint": ranks[0][ROLES[0]]["checkpoint"], "etp": degree,
            "same_shape_packed_wire_and_logits_exact": True,
            "all_rank_windows_restored_exactly": True, "engram_history_and_c2_counts_match_accepted_replay": True,
            "accepted_ids": accepted.ids, "kept_inputs": keep,
            "native_rejected_bytes_by_rank": [r[ROLES[0]]["restore"]["changed_rejected_bytes"] for r in ranks],
            "continuation": continuation}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path, required=True)
    parser.add_argument("--tape-sha256", required=True)
    parser.add_argument("--verify-depth", type=int, choices=(1, 2, 3, 4, 5), required=True)
    parser.add_argument("--verify-keep", type=int, nargs=2, metavar=("SLOT0", "SLOT1"))
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--typed-state", action="store_true", help="run isolated typed live/dead packed state controls")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    keep = (args.verify_depth, 0) if args.verify_keep is None else tuple(args.verify_keep)
    tape = actor.frames(args.tape, args.tape_sha256)[0].ids
    try:
        plan = verify_plan(tape, args.verify_depth, keep)
    except ValueError as error:
        parser.error(str(error))
    description = {"roles": ROLES, "prefix_rows": PREFIX_ROWS, "etp": args.etp, "depth": args.verify_depth,
                   "keep": keep, "frames": [json.loads(actor.logical_frame(frame)) for frame in plan],
                   "worker_timeout_s": actor._ARM_TIMEOUT_S * (len(ROLES) + (2 if args.typed_state else 0))}
    if args.typed_state:
        description["typed_state"] = ["ordinary-full-packed-projected", "dead-suffix", "accepted-live"]
    if args.describe:
        print(json.dumps(description, sort_keys=True))
        return
    if args.model is None or args.out is None or args.port is None or not 1024 <= args.port <= 65533:
        parser.error("native witness needs the pinned model, fresh absolute output and three rendezvous ports")
    if (os.environ.get("TRITON_INTERPRET", "0") != "0" or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json"))):
        parser.error("native witness requires a native runtime, fresh output and an immutable checkpoint mount")

    import torch

    raw, topology = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(raw)
    (args.out / "topology.txt").write_text(topology)
    actor.write(args.out / "plan.json", description)
    if args.typed_state:
        for label in ("dead-suffix", "accepted-live"):
            (args.out / label).mkdir(mode=0o700)
    fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
    workers = torch.multiprocessing.spawn(worker, args=(args.model, args.etp, args.out, plan, keep, args.port, fence,
                                                       token_bytes(16), args.typed_state), nprocs=8, join=False)
    actor.join_workers(workers, description["worker_timeout_s"])
    if actor.hardware() != (raw, topology):
        raise RuntimeError("GPU roster, topology or power cap changed during verification")
    report = compare(args.out, plan, keep, args.etp)
    report.update({"tape_sha256": args.tape_sha256, "actor_sha256": actor.digest(Path(actor.__file__)),
                   "witness_sha256": actor.digest(Path(__file__)), "torch": str(torch.__version__),
                   "torch_git": torch.version.git_version, "cuda": torch.version.cuda})
    actor.write(args.out / "verdict.json", report)
    if args.typed_state:
        import local_pipeline_verify_state as typed

        result = typed.compare(actor, _read_frame, args.out, plan, ROLES)
        actor.write(args.out / "typed-state.json", result)


if __name__ == "__main__":
    main()
