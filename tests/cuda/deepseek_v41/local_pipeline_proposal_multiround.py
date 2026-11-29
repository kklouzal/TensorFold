"""Private two-round native DSpark witness on one retained TP4+PP2 lane."""

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import gc
import json
import os
from pathlib import Path
from secrets import token_bytes
from time import monotonic, sleep
from types import SimpleNamespace

import local_pipeline_actual as actor
import local_pipeline_multiround_8k as long_prefix
import local_pipeline_proposal_verify as proposal
import local_pipeline_verify as verify


ROUNDS = 2
ROLES = (verify.ROLES[0], "pp2-no-tap-control")
FRAME_BYTES = 4096


def capacity(depth, prefix_rows=verify.PREFIX_ROWS):
    # Include two possible full commits, their unconsumed last output, and
    # the second proposal's five-row FT position range even at D1.
    return prefix_rows + max(ROUNDS * (depth + 1) + 1, depth + 1 + 5)


def policy_for(args):
    policy, = proposal.policies(1, args.policy)
    frozen = getattr(args, "frozen_8k", None)
    if policy is not None and frozen is not None:
        return replace(policy, seed=frozen["seed"], top_p=args.top_p)
    return policy


def packed_frame(sequence, position, anchor, drafts):
    if (type(sequence) is not int or not 0 <= sequence < ROUNDS
            or type(position) is not int or position < verify.PREFIX_ROWS
            or type(drafts) is not tuple or not 1 <= len(drafts) <= 5
            or any(type(token) is not int or not 0 <= token < actor.VOCAB for token in (anchor, *drafts))):
        raise ValueError("invalid same-lane packed proposal frame")
    ids = (anchor, *drafts)
    return actor.Frame(f"multiround-{sequence}", ((0, position, len(ids)),), ids,
                       tuple((row, None) for row in range(len(ids))))


def verdict_receipt(frame, natural, discard_suffix):
    if type(discard_suffix) is not bool:
        raise ValueError("invalid explicit suffix control")
    _, position, width = frame.entries[0]
    keep, = verify.emitted_counts(frame, (natural,))
    mismatch = natural[-1] != frame.ids[keep] if keep < width else False
    if keep < width and not mismatch:
        raise ValueError("a natural receipt stopped without rejection or the final bonus row")
    emitted = natural[:1] if discard_suffix else natural
    return {"position": position, "width": width, "natural": natural,
            "natural_rejection": mismatch, "forced_suffix_discard": discard_suffix,
            "emitted": emitted, "keep": len(emitted), "next_position": position + len(emitted),
            "next_anchor": emitted[-1]}


def reference_choices(frame, choices):
    """Independent prefix over complete donor draws, including full acceptance's bonus."""
    if len(choices) != len(frame.ids):
        raise ValueError("independent verifier requires a draw for every packed row")
    emitted = []
    for row, token in enumerate(choices):
        emitted.append(int(token))
        if row + 1 == len(frame.ids) or token != frame.ids[row + 1]:
            break
    return tuple(emitted)


def frame_wire(sequence, frame, policy, discard):
    # Bind actual sampling semantics, prior committed position and the
    # explicit diagnostic policy before either stage mutates state.
    return json.dumps({"round": sequence, "frame": json.loads(actor.logical_frame(frame)),
                       "sampling": None if policy is None else
                       [policy.seed, policy.temperature, policy.top_k, policy.top_p, policy.min_p],
                       "force_suffix": discard}, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def window(target):
    import torch

    return torch.stack([target.pool.rings[layer][0] for layer in target.w.stage.layer_ids]).cpu()


def check_window(before, proposed, after, position, width, keep):
    import torch

    index = (torch.arange(width) + position) % before.shape[1]
    written, committed = before.clone(), before.clone()
    written[:, index] = proposed[:, index]
    accepted, rejected = index[:keep], index[keep:]
    committed[:, accepted] = proposed[:, accepted]
    if not torch.equal(written, proposed) or not torch.equal(committed, after):
        raise ValueError("PP2 multi-round target rings wrote outside the packed frame or accepted prefix")
    return int(torch.count_nonzero(proposed[:, rejected] != before[:, rejected]))


def install_head(rank, out, target, report, stage, world, fence, owners, namespace, draft, prefix, policy):
    from tensorfold.families.deepseek_v4.cuda.pipeline_proposals import PipelineProposals

    ft = proposal.ft_metadata(draft)
    startup = json.dumps({"target": report["checkpoint"], "ft": ft}, sort_keys=True, separators=(",", ":")).encode()
    owner = PipelineProposals(world, target, proposal._namespace(namespace, "multiround-embed"), max_anchors=1,
                              max_frame_bytes=8192, timeout_s=240)
    owners["proposals"] = owner
    weights = proposal.load_bound_ft(draft, target, stage, ft) if stage.owns_output else None
    owner.prepare(startup, weights)
    prefix_namespace = proposal._namespace(namespace, "multiround-prefix")
    if len(prefix.ids) == actor.PROMPT_ROWS:
        receipt, anchor, taps = long_prefix.candidate_prefix(world, target, stage, out, fence, owners,
                                                             prefix_namespace, prefix, owner.head, policy)
    else:
        receipt, anchors, taps = proposal.native_prefix(rank, out, target, stage, world, fence, owners,
                                                        prefix_namespace, prefix, owner.head, (policy,))
        anchor, = anchors
    report["ft"] = {"files": ft, "loaded_identity": None if weights is None else weights.identity,
                    "loaded_bytes": None if weights is None else weights.nbytes(), "prefix_taps": taps}
    return owner, receipt, anchor


def draft_next(world, fence, owner, namespace, sequence, position, anchor, policy, depth):
    from tensorfold.families.deepseek_v4.cuda.device_sampling import lane_noise, row_words
    from tensorfold.families.deepseek_v4.cuda.pipeline_proposals import PipelineProposalLane

    noise = None if policy is None else lane_noise(row_words(policy))
    lanes = (PipelineProposalLane(0, position, anchor, noise),)
    logical = json.dumps((sequence, position, anchor), separators=(",", ":")).encode()
    result = owner.draft(sequence + 1, logical, lanes, depth=depth)
    ids, = proposal.exchange_tokens(world, fence, f"native-multiround/{namespace.hex()}/draft/{sequence}",
                                    (4, 5, 6, 7), None if result is None else result.tolist(), 1, depth)
    return ids


def natural_verdict(target, stage, world, fence, namespace, sequence, frame, policy, local):
    from tensorfold.cuda.sampling import sample_rows
    from tensorfold.families.deepseek_v4.cuda import dspark_serving

    scores = target.c.gather(local) if stage.owns_output else None
    value = None
    _, position, width = frame.entries[0]
    if world.rank == 4:
        if policy is None:
            draws = sample_rows(scores, tuple(range(position + 1, position + 1 + width)), None)
            emitted = dspark_serving.decide([(token, None) for token in draws], frame.ids[0], frame.ids[1:], width, ())
        else:
            emitted = dspark_serving.decide_sampled(policy, scores, frame.ids[0], frame.ids[1:], position, width, ())
        value = (tuple(emitted),)
    natural, = proposal.exchange_tokens(world, fence, f"native-multiround/{namespace.hex()}/verdict/{sequence}",
                                         (4,), value, 1, width, exact=False)
    return natural


def settle(state, frame, sequence, wire, decision, taps, positions, before_ft, head):
    """Retain both speculative and FT buffers until the all-rank receipt."""
    import torch
    from tensorfold.families.deepseek_v4.cuda.pipeline_commit import PipelineVerifyFrame
    from tensorfold.families.deepseek_v4.cuda.dspark_head import RING, WINDOW

    target, owner, world = state.target, state.owner, state.world
    _, position, width = frame.entries[0]
    keep = decision["keep"]
    ft_done = torch.cuda.Event() if head is not None else None
    expected_ft = None

    def check(_frame, decisions):
        if decisions != ((0, keep),):
            raise ValueError("PP2 output count disagrees with its bound packed decision")
        owner.validate_commit((keep,))
        if head is not None and (taps is None or positions.tolist() != list(range(position, position + width))
                                 or not torch.equal(head.ring[0], before_ft)
                                 or not head.covers(0, max(0, position - WINDOW), position, position)):
            raise ValueError("PP2 staged FT taps or committed prefix coverage changed before acceptance")

    def apply(_frame, _decisions):
        nonlocal expected_ft
        owner.commit((keep,))
        if head is not None:
            keep_positions = positions[:keep]
            keep_taps = taps[:keep]
            # Independent destination calculation: render exactly the kept
            # taps into a detached image, then test the actual head scatter.
            expected_ft = before_ft.clone()
            expected_ft[:, keep_positions % RING] = torch.stack(
                head.context_kv(head.combine(keep_taps), keep_positions))
            head.insert_context(torch.zeros_like(keep_positions), keep_taps, keep_positions)
            ft_done.record(torch.cuda.current_stream(target.device))

    def fence(deadline):
        while not owner.commit_complete() or ft_done is not None and not ft_done.query():
            world.check()
            if monotonic() >= deadline:
                raise TimeoutError("PP2 multi-round accepted state did not finish its local fence")
            sleep(0)
        target.lattice.check()
        world.check()
        if head is not None and not torch.equal(head.ring[0], expected_ft):
            raise ValueError("PP2 FT scatter did not retain exactly the accepted tap rows")
        return True

    state.commit.prepare(PipelineVerifyFrame(sequence, wire, ((0, width),)), check=check, apply=apply, fence=fence)
    receipt = state.commit.commit(sequence, ((0, keep),) if world.rank == 0 else None)
    if (receipt.sequence, receipt.decisions) != (sequence, ((0, keep),)) or not owner.retire():
        raise RuntimeError("PP2 multi-round target scratch released without matching committed receipts")
    if head is None:
        return None
    end = decision["next_position"]
    head.note_rows(0, position, end)
    if not head.covers(0, max(0, end - WINDOW), end, end):
        raise ValueError("PP2 FT context did not cover the next actual proposal")
    return {"before": verify._digest_tensor(before_ft), "after": verify._digest_tensor(head.ring[0]),
            "taps": verify._digest_tensor(taps), "inserted": list(range(position, end)),
            "rejected_untouched": True}


def run_round(state, sequence, frame, progress, policy, discard, *, head=None, reference=None):
    import torch

    target, stage, world = state.target, state.stage, state.world
    _, position, width = frame.entries[0]
    wire = frame_wire(sequence, frame, policy, discard)
    before, previous = window(target), verify.temporal_state(target)
    before_ft = head.ring[0].clone() if head is not None else None
    taps = positions = boundary_receipt = None

    def compute(incoming):
        nonlocal taps, positions
        step = state.owner.begin(replace(actor.step_for(target, frame, progress), spec=state.owner))
        if stage.owns_input:
            forward = target.begin_pipeline_verify(step)
            target.layers(forward, target.units)
            return forward["boundary"]
        state.owner.validate_step(target, step)
        forward = target._resume_stage(step, incoming)
        rows = torch.arange(width, device=target.device, dtype=torch.int64)
        if head is None:
            target.layers(forward, target.units)
        else:
            positions = step.positions
            taps = torch.empty((width, 3 * target.g.hidden), dtype=torch.float16, device=target.device)
            target.layers_with_draft_taps(forward, target.units, rows, taps)
        return target.end(forward, rows)

    def observe(packet):
        nonlocal boundary_receipt
        boundary_receipt = actor.wire_receipt(packet, world.rank)

    local = state.transport.execute(sequence, width, wire, compute, observe=observe)
    proposed = window(target)
    if verify.temporal_state(target) != previous:
        raise ValueError("PP2 speculative rows changed committed Engram or C2 before the verdict")
    if reference is None:
        natural = natural_verdict(target, stage, world, state.fence, state.namespace, sequence, frame, policy, local)
        decision = verdict_receipt(frame, natural, discard)
    else:
        decision = reference
    ft = settle(state, frame, sequence, wire, decision, taps, positions, before_ft, head)
    changed = check_window(before, proposed, window(target), position, width, decision["keep"])
    progress[0] = decision["next_position"]
    temporal = verify.temporal_state(target)
    if any(marks[0] != progress[0] for marks in temporal["c2_committed"].values()):
        raise ValueError("PP2 committed C2 frontier differs from the accepted prefix")
    state.fence.wait()
    record = verify._record(state.out, state.role, world.rank, frame, boundary_receipt, local)
    record.update({"decision": decision, "changed_target_reject_bytes": changed, "temporal": temporal,
                   "ft": ft, "wire_frame_sha256": sha256(wire).hexdigest()})
    return record, decision


def execute_role(world, local, stage, args, prefix, namespace, fence, owners, role, policy, plans):
    from tensorfold.families.deepseek_v4.cuda.pipeline_commit import PipelineCommit
    from tensorfold.families.deepseek_v4.cuda.pipeline_transport import PipelineTransport
    from tensorfold.families.deepseek_v4.cuda.speculation import PipelineInputSpeculation, PipelineWindowRollback

    target, report = actor.build_target(world.rank, args.model, args.etp, world, stage, local, owners, role,
                                        capacities=(capacity(args.depth, len(prefix.ids)),))
    import torch

    progress = [0]
    committed_ids = list(prefix.ids)
    prop = None
    if role == ROLES[0]:
        prop, report["prefix"], anchor = install_head(world.rank, args.out, target, report, stage, world, fence,
                                                       owners, namespace, args.draft, prefix, policy)
        progress[0] = len(prefix.ids)
    else:
        if len(prefix.ids) == actor.PROMPT_ROWS:
            report["prefix"], report["prefix_owner_taps_sha256"] = long_prefix.control_prefix(
                world, target, stage, args.out, fence, role, prefix)
            progress[0] = len(prefix.ids)
        else:
            report["prefix"] = verify.donor_step(world.rank, args.out, role, target, stage, world, prefix, progress, fence)
        anchor = plans[0][0].ids[0]
    owner = PipelineInputSpeculation(target) if stage.owns_input else PipelineWindowRollback(target)
    transport = PipelineTransport(world, namespace, max_tokens=args.depth + 1, max_frame_bytes=FRAME_BYTES,
                                  timeout_s=240)
    commit = PipelineCommit(world, namespace, slots=1, max_inputs=args.depth + 1, max_frame_bytes=FRAME_BYTES,
                            timeout_s=240)
    owners.update(speculation=owner, transport=transport, commit=commit)
    state = SimpleNamespace(target=target, stage=stage, world=world, fence=fence, namespace=namespace,
                            out=args.out, role=role, owner=owner, transport=transport, commit=commit)
    for sequence in range(ROUNDS):
        discard = args.discard_first_suffix and sequence == 0
        if prop is not None:
            drafts = draft_next(world, fence, prop, namespace, sequence, progress[0], anchor, policy, args.depth)
            frame = packed_frame(sequence, progress[0], anchor, drafts)
            record, decision = run_round(state, sequence, frame, progress, policy, discard, head=prop.head)
            plans.append((frame, decision))
        else:
            frame, decision = plans[sequence]
            if frame.entries[0][1] != progress[0] or frame.ids[0] != anchor:
                raise ValueError("no-tap control diverged from the previous committed anchor or cursor")
            record, decision = run_round(state, sequence, frame, progress, policy, discard, reference=decision)
        report[frame.label] = record
        anchor = decision["next_anchor"]
        committed_ids.extend(frame.ids[:decision["keep"]])
        if target.hash_state is not None:
            ids = torch.tensor(committed_ids[-3:], dtype=torch.int64, device=target.device)
            mapped = target.hash_state.token_map.index_select(0, ids).tolist()
            if target.hash_state.history[0].tolist() != [*mapped, len(committed_ids)]:
                raise ValueError("PP2 Engram history differs from the independent accepted token chain")
    actor.retire_target(target, report)
    if prop is not None:
        prop.close()
        del owners["proposals"]
    transport.close()
    commit.close()
    for kind in ("transport", "commit", "speculation"):
        del owners[kind]
    if stage.owns_input:
        owners["engram"].close()
        del owners["engram"]
    return report


def worker(rank, args, prefix, namespace, fence):
    import torch
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.families.deepseek_v4.cuda.weights import LocalPipelineStage

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    stage = LocalPipelineStage(rank // 4)
    policy = policy_for(args)
    world = local = primary = None
    owners, result, tape = {}, {}, []
    try:
        with torch.inference_mode():
            world = open_comm(rank, 8, "127.0.0.1", args.port, backend="nccl", timeout_s=240)
            local = open_comm(rank % 4, 4, "127.0.0.1", args.port + 1 + stage.index, backend="nccl", timeout_s=240)
            for role in ROLES:
                torch.cuda.reset_peak_memory_stats(world.device)
                role_namespace = proposal._namespace(namespace, role)
                result[role] = execute_role(world, local, stage, args, prefix, role_namespace, fence, owners, role,
                                            policy, tape)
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
        if kind != "speculation" and (kind == "files" or fenced):
            try:
                owner.close()
            except BaseException as error:
                failures.append(error)
    raise_failures(primary, failures)
    actor.write(args.out / f"rank-{rank}.json",
                {"rank": rank, "pid": os.getpid(), "tape": [{"ids": f.ids, "decision": d} for f, d in tape], **result})


def verify_receipts(args, prefix, sample):
    from dataclasses import asdict

    ranks = [json.loads((args.out / f"rank-{r}.json").read_bytes()) for r in range(8)]
    leader = ranks[0]
    teams = ROLES
    tape = leader["tape"]
    origin = leader[teams[0]]
    scope = ("checkpoint", "checkpoint_files", "model", "source_sha256")
    if len(tape) != ROUNDS or len({rank["pid"] for rank in ranks}) != 8:
        raise ValueError("PP2 multi-round evidence lacks both rounds or eight independent ranks")
    binaries = {key: (value["path"], value["sha256"]) for key, value in origin["native"].items()}
    stage_ft = ranks[4][teams[0]]["ft"]
    initial = stage_ft["prefix_taps"]
    is_long = len(prefix.ids) == actor.PROMPT_ROWS
    wanted = list(long_prefix.tail(len(prefix.ids))) if is_long else list(range(verify.PREFIX_ROWS))
    if initial["rows"] != wanted or initial["positions"] != wanted:
        raise ValueError("PP2 multi-round prefix did not retain exact draft tap rows")
    for rank, item in enumerate(ranks):
        first = 20 * (rank // 4)
        if item["rank"] != rank or item["tape"] != tape:
            raise ValueError("PP2 workers disagree on the same-lane tape")
        for role in teams:
            entry = item[role]
            if (any(entry[k] != origin[k] for k in scope) or entry["pages_retired"] is not True
                    or entry["owned_layers"] != list(range(first, first + 20))
                    or entry["engram_owner"] is not (rank < 4)
                    or entry["local_experts"] != 384 * args.etp // 4
                    or entry["page_bytes"] != (32640 if rank < 4 else 21760)
                    or entry["compact_w576"] is not (args.etp == 4)
                    or entry["pages"] != -(-capacity(args.depth, len(prefix.ids)) // verify.PAGE_TOKENS)
                    or len(entry["slot_grants"]) != 1 or sorted(entry["slot_grants"][0]) != list(range(entry["pages"]))
                    or {key: (value["path"], value["sha256"]) for key, value in entry["native"].items()} != binaries):
                raise ValueError("PP2 multi-round source, device, model or slot retirement differs")
        ft = item[teams[0]]["ft"]
        if (ft["files"] != stage_ft["files"] or ("ft" in item[teams[1]])
                or rank >= 4 and (ft != stage_ft or ft["loaded_identity"] != ft["files"]["weights_identity"]
                                  or ft["loaded_bytes"] <= 0)
                or rank < 4 and any(ft[k] is not None for k in ("loaded_identity", "loaded_bytes", "prefix_taps"))):
            raise ValueError("PP2 multi-round FT ownership or file bindings differ")
    if is_long:
        (a_key, _), (b_key, prefix_scores) = (long_prefix.prefix_receipt(args.out, ranks, role, prefix)
                                                   for role in teams)
        oracle = [item[teams[1]]["prefix_owner_taps_sha256"] for item in ranks]
        long_prefix.check_tail_owner(initial, oracle)
    else:
        (a_key, _), (b_key, prefix_scores) = (verify._read_frame(args.out, ranks, role, "prefix", prefix) for role in teams)
    if a_key != b_key:
        raise ValueError("PP2 context taps changed same-shape prefix target bytes")
    policy = policy_for(args)
    position = len(prefix.ids)
    anchor = int(prefix_scores[0].argmax()) if policy is None else sample(prefix_scores, (position,), policy)[0]
    previous_ft = initial["ring_sha256"]
    outcomes = []
    for sequence, item in enumerate(tape):
        ids = tuple(item["ids"])
        frame = packed_frame(sequence, position, anchor, ids[1:])
        if len(ids) != args.depth + 1 or frame.ids != ids:
            raise ValueError("PP2 second-round input failed the independent absolute-anchor replay")
        label = frame.label
        (a_key, _), (b_key, scores) = (verify._read_frame(args.out, ranks, role, label, frame) for role in teams)
        if a_key != b_key:
            raise ValueError("PP2 tap extraction changed same-shape packed target wire or logits")
        positions = tuple(range(position + 1, position + len(ids) + 1))
        draws = scores.argmax(axis=1).tolist() if policy is None else sample(scores, positions, policy)
        discarded = args.discard_first_suffix and sequence == 0
        expected = verdict_receipt(frame, reference_choices(frame, draws), discarded)
        encoded = json.loads(json.dumps(expected))
        if encoded != item["decision"]:
            raise ValueError("PP2 target verdict differs from independent keyed packed replay")
        native_ft = ranks[4][teams[0]][label]["ft"]
        if (native_ft["before"] != previous_ft or native_ft["rejected_untouched"] is not True
                or native_ft["inserted"] != list(range(position, expected["next_position"]))):
            raise ValueError("PP2 FT retained state does not match the committed tap prefix")
        checksum = sha256(frame_wire(sequence, frame, policy, discarded)).hexdigest()
        rejects = []
        for rank, receipt in enumerate(ranks):
            first, second = (receipt[role][label] for role in teams)
            if (first["decision"] != encoded or second["decision"] != encoded or first["wire_frame_sha256"] != checksum
                    or second["wire_frame_sha256"] != checksum or first["temporal"] != second["temporal"]
                    or second["ft"] is not None or first["ft"] != (native_ft if rank >= 4 else None)
                    or first["changed_target_reject_bytes"] != second["changed_target_reject_bytes"]):
                raise ValueError("PP2 target or FT commit differs across the validated round receipts")
            rejects.append(first["changed_target_reject_bytes"])
        if expected["keep"] < expected["width"] and not all(value > 0 for value in rejects):
            raise ValueError("PP2 rejected suffix did not produce observable restored target bytes on every rank")
        outcomes.append({"frame": asdict(frame), **expected, "target_rejected_bytes": rejects, "ft": native_ft})
        previous_ft = native_ft["after"]
        position, anchor = expected["next_position"], expected["next_anchor"]
    return {"rounds": outcomes, "exact_no_tap_packed_control": True, "same_lane_retained_ft": True,
            **({"prefix_taps": initial, "independent_sequence_owner_taps_match": True} if is_long else {}),
            "checkpoint": origin["checkpoint"], "ft": stage_ft["files"],
            "natural_rejections": sum(r["natural_rejection"] for r in outcomes), "etp": args.etp,
            "depth": args.depth, "policy": args.policy, "forced_first_suffix_discard": args.discard_first_suffix}


def main():
    parser = ArgumentParser(description=__doc__)
    input_kind = parser.add_mutually_exclusive_group(required=True)
    input_kind.add_argument("--tape", type=Path)
    input_kind.add_argument("--plan", type=Path, help="opt in to a frozen 8192-token C1 prompt")
    parser.add_argument("--tape-sha256")
    parser.add_argument("--plan-sha256")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--repeat", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--depth", type=int, choices=(1, 2, 3, 4, 5), default=3)
    parser.add_argument("--etp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--policy", choices=("greedy", "sampled"), default="greedy")
    parser.add_argument("--discard-first-suffix", action="store_true",
                        help="separate forced rollback control after the first natural target draw")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    args.frozen_8k = None
    if args.plan is not None:
        if None in (args.plan_sha256, args.corpus, args.tokenizer) or args.tape_sha256 is not None:
            parser.error("frozen 8K prefix requires plan SHA, corpus and tokenizer")
        args.repeat = 0 if args.repeat is None else args.repeat
        args.top_p = 1.0 if args.top_p is None else args.top_p
        if args.repeat < 0 or not 0 <= args.top_p <= 1:
            parser.error("invalid frozen C1 repeat or top-p")
        prefix, args.frozen_8k = long_prefix.frozen_prefix(args)
        if args.model is not None:
            args.frozen_8k["model_config_sha256"] = long_prefix.bind_model_tokenizer(
                args.model, args.frozen_8k["tokenizer_sha256"])
    else:
        if args.tape_sha256 is None or any(value is not None for value in (
                args.plan_sha256, args.corpus, args.tokenizer, args.repeat, args.top_p)):
            parser.error("127-row witness requires its tape SHA and no frozen-plan options")
        tape = actor.frames(args.tape, args.tape_sha256)[0].ids
        prefix = proposal.prefix_frame(tape, 1)
    plan = {"roles": ROLES, "depth": args.depth, "target_etp": args.etp, "policy": args.policy,
            "rounds": ROUNDS, "capacity": capacity(args.depth, len(prefix.ids)),
            "prefix_sha256": sha256(actor.logical_frame(prefix)).hexdigest(),
            **({"frozen_8k": args.frozen_8k, "prefix_rows": len(prefix.ids), "sampled_top_p": args.top_p}
               if args.frozen_8k is not None else {}),
            "forced_first_suffix_discard": args.discard_first_suffix, "worker_timeout_s": actor._ARM_TIMEOUT_S * len(ROLES)}
    if args.describe:
        print(json.dumps(plan, sort_keys=True))
        return
    if (None in (args.model, args.draft, args.out, args.port) or not 1024 <= args.port <= 65533
            or os.environ.get("TRITON_INTERPRET", "0") != "0" or not args.out.is_absolute()
            or args.out.parent.resolve(strict=True) != args.out.parent or os.path.lexists(args.out)
            or any(not os.statvfs(path).f_flag & os.ST_RDONLY for path in (args.model, args.model / "config.json", args.draft))):
        parser.error("native PP2 multi-round witness needs immutable target/FT mounts, fresh output and three ports")

    import torch
    from tensorfold.cuda.sampling import sample_rows

    hardware = actor.hardware()
    os.environ.update(TF_SMALL_GATHER_BYTES="262144", TF_SMALL_ALLREDUCE="1")
    args.out.mkdir(mode=0o700)
    (args.out / "hardware.csv").write_text(hardware[0])
    (args.out / "topology.txt").write_text(hardware[1])
    actor.write(args.out / "plan.json", plan)
    fence = torch.multiprocessing.get_context("spawn").Barrier(8, timeout=300)
    workers = torch.multiprocessing.spawn(worker, args=(args, prefix, token_bytes(16), fence), nprocs=8, join=False)
    actor.join_workers(workers, plan["worker_timeout_s"])
    if actor.hardware() != hardware:
        raise ValueError("PP2 native hardware identity changed")
    if args.tape is not None:
        if actor.digest(args.tape) != args.tape_sha256:
            raise ValueError("PP2 source tape changed")
    else:
        check_prefix, binding = long_prefix.frozen_prefix(args)
        binding["model_config_sha256"] = long_prefix.bind_model_tokenizer(args.model, binding["tokenizer_sha256"])
        if check_prefix != prefix or binding != args.frozen_8k:
            raise ValueError("PP2 frozen 8K source or model binding changed")

    def sample(rows, positions, policy):
        return sample_rows(torch.from_numpy(rows).to("cuda:0"), positions, policy)

    report = verify_receipts(args, prefix, sample)
    report.update({"actor_sha256": actor.digest(Path(__file__)),
                   **({"tape_sha256": args.tape_sha256} if args.tape is not None else
                      {"frozen_8k": args.frozen_8k, "prefix_helper_sha256": actor.digest(Path(long_prefix.__file__))}),
                   "torch": str(torch.__version__), "torch_git": torch.version.git_version, "cuda": torch.version.cuda})
    actor.write(args.out / "verdict.json", report)


if __name__ == "__main__":
    main()
