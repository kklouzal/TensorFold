#!/usr/bin/env python3
"""Execution-profile manifests for the SC117 V100 owned-routed configuration.

``catalogue`` prints the exact-graph key catalogue of the selected configuration
(deterministic in lanes and depth); the tracked preparation packet
``deploy/v100/execution-profiles/sc117-tp8etp4-mtp4-p24.preparation.json`` holds
its output. ``manifest`` writes a complete ``--execution-profile-manifest``: the
artifact inventory the loader verifies (``execution_identity.artifact_files`` and
``artifact_record`` on the actual target GGUF, prepared metadata and MTP drafter)
plus that preparation. Run ``manifest`` with the serving image and the serving
``TF_GGUF_ASSETS_DIR`` so the prepared metadata is the file set the server reads.
With ``--dflash2 DIR`` it writes the DFlash2 inventory and its ``draft_pairing``
contract instead (the drafter's ``config.json``/``model.safetensors``, the
declared target feature boundary, proposal depth, context, KV codec and, for the
owned-routed parent, the owned expert plan the engine prepares).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def catalogue(lanes: int, depth: int, schedule: tuple[int, ...] | None = None) -> list[list]:
    """Verify and MTP keys (role, total rows, participants) of the selected catalogue.

    One participant: every row count 1..depth+1. p = 2..lanes: MTP proposal keys
    (p, p); full-width verify and MTP refresh (p * (depth + 1), p); intermediate
    verify (3p, p), (ceil(3.5p), p), (4p, p) and MTP refresh (3p, p), which batched
    frames pad to (docs/observed-graph-demand.md#intermediate-row-keys). Keys above
    the full width do not exist; sorted as the loader's policy parser sorts them.
    A --mtp-drafts-by-requests schedule adds, for each p = 2..lanes drafting d < depth
    proposals, its full-width verify and MTP refresh keys (p * (d + 1), p).
    """
    if type(lanes) is not int or type(depth) is not int or lanes < 1 or depth < 1:
        raise ValueError("lanes and depth must be positive integers")
    if schedule is not None and (not 1 <= len(schedule) <= lanes
                                 or any(type(d) is not int or not 0 <= d <= depth for d in schedule)):
        raise ValueError("the schedule lists 1 to lanes depths, each 0 through depth")
    width = depth + 1
    keys = {(role, rows, 1) for rows in range(1, width + 1) for role in ("verify", "mtp")}
    for p in range(2, lanes + 1):
        keys |= {("mtp", p, p), ("verify", width * p, p), ("mtp", width * p, p), ("mtp", 3 * p, p)}
        keys |= {("verify", rows, p) for rows in (3 * p, math.ceil(3.5 * p), 4 * p)}
        scheduled = depth if schedule is None else schedule[min(p, len(schedule)) - 1]
        if 1 <= scheduled < depth:
            keys |= {("verify", (scheduled + 1) * p, p), ("mtp", (scheduled + 1) * p, p)}
    return [list(key) for key in sorted(key for key in keys if key[1] <= width * key[2])]


def manifest(target: Path, drafter: Path, preparation: dict) -> dict:
    from types import SimpleNamespace

    from tensorfold import hub
    from tensorfold.families.qwen4_exp.cuda.execution_identity import artifact_files, artifact_record
    from tensorfold.families.qwen4_exp.cuda.owner_preparation import parse_preparation

    if parse_preparation(preparation) is None:
        raise ValueError("the preparation packet must select an explicit preparation object")
    prepared = hub.resolve(str(target), download=False)
    engine = SimpleNamespace(model_dir=prepared, method_geometry=SimpleNamespace(method="mtp"),
                             mtp_model_dir=Path(drafter), media_profile=None)
    files, _ = artifact_files(engine)
    artifacts = {name: artifact_record(name, path) for name, path in sorted(files.items())}
    return {"schema": "tensorfold.execution-profile-manifest", "version": 1, "artifacts": artifacts,
            "preparation": preparation}


def dflash2_pairing(target: Path, drafter: Path, *, depth: int, boundary: str, context: int, kv_dtype: str,
                    execution_rows: int | None, preparation: dict | None) -> dict:
    """A complete DFlash2 execution manifest: the loader's inventory and the exact pairing contract.

    Every value is computed by the functions the engine's own preflight uses
    (``prepare_dflash_pairing``); a mismatch still refuses at startup.
    """
    from types import SimpleNamespace

    from tokenizers import Tokenizer

    from tensorfold import hub
    from tensorfold.cuda.geometry import PREFILL_ROWS, indexed_prefill_rows
    from tensorfold.families import read_config
    from tensorfold.families.qwen4_exp import rope_parameters
    from tensorfold.families.qwen4_exp.cuda.dflash2_manifest import pairing_contract, tokenizer_contract
    from tensorfold.families.qwen4_exp.cuda.dflash2_weights import DFlash2Plan
    from tensorfold.families.qwen4_exp.cuda.execution_identity import artifact_files, artifact_record
    from tensorfold.families.qwen4_exp.kv_formats import get_pair

    prepared = hub.resolve(str(target), download=False)
    plan = DFlash2Plan.read(drafter, tp=(0, 8), block=depth + 1)
    engine = SimpleNamespace(model_dir=prepared, method_geometry=SimpleNamespace(method="dflash2"),
                             dflash2_model_dir=Path(drafter), media_profile=None)
    files, _ = artifact_files(engine)
    artifacts = {name: artifact_record(name, path) for name, path in sorted(files.items())}
    tokenizer = Tokenizer.from_file(str(files["metadata/tokenizer.json"]))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    numerics = {"execution_dtype": "float16", "recurrent_state_dtype": "float32",
                "rope": rope_parameters(prepared, None).metadata()}
    text = read_config(prepared)
    text = text.get("text_config", text)
    if execution_rows is not None:
        from tensorfold.families.qwen4_exp.expert_partition import ExpertPartition
        from tensorfold.families.qwen4_exp.cuda.owned_experts import Plan, wire_identity

        partition = ExpertPartition(8, 0, int(text["num_experts"]), int(text["moe_intermediate_size"]), 4)
        chunk = indexed_prefill_rows((7, 0))
        numerics["owned_expert_native"] = wire_identity(Plan(partition, int(text["hidden_size"]),
            int(text["num_experts_per_tok"]) + 1, execution_rows, chunk or PREFILL_ROWS, False))
    contract = pairing_contract(plan.config, target_config=read_config(prepared),
        tokenizer=tokenizer_contract(tokenizer, vocab_size=plan.config.vocab, mask_id=plan.config.mask),
        context=context, kv_identity=get_pair(kv_dtype, None, None).identity, target_numerics=numerics,
        boundary=boundary)
    section = {**contract, "target_artifacts": sorted(n for n in files if n.startswith("target/")),
               "metadata_artifacts": sorted(n for n in files if n.startswith("metadata/")),
               "draft_config": "draft/config.json", "draft_weights": "draft/model.safetensors",
               "target_config_file": "metadata/config.json", "tokenizer_file": "metadata/tokenizer.json"}
    value = {"schema": "tensorfold.execution-profile-manifest", "version": 1, "artifacts": artifacts,
             "draft_pairing": section}
    if preparation is not None:
        value["preparation"] = preparation
    return value


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    keys = sub.add_parser("catalogue", help="print the selected exact-graph key catalogue as JSON")
    keys.add_argument("--lanes", type=int, default=24)
    keys.add_argument("--depth", type=int, default=4)
    keys.add_argument("--schedule", default=None, help="--mtp-drafts-by-requests value, e.g. 3,1")
    make = sub.add_parser("manifest", help="write a complete execution-profile manifest")
    make.add_argument("--target", type=Path, required=True, help="first target GGUF shard (or its directory)")
    make.add_argument("--drafter", type=Path, help="MTP drafter GGUF directory or file")
    make.add_argument("--preparation", type=Path, help="tracked preparation packet JSON")
    make.add_argument("--out", type=Path, required=True, help="new manifest file (never overwritten)")
    make.add_argument("--dflash2", type=Path, help="DFlash2 drafter directory: write a draft_pairing manifest "
                      "(--drafter and --preparation are then optional)")
    make.add_argument("--boundary", help="DFlash2 target feature boundary (see dflash2_features.BOUNDARIES)")
    make.add_argument("--depth", type=int, help="DFlash2 proposal depth (block = depth + 1 rows)")
    make.add_argument("--context", type=int, help="DFlash2 serving --context")
    make.add_argument("--kv-dtype", help="DFlash2 serving --kv-dtype")
    make.add_argument("--execution-rows", type=int, help="owned-routed parent --execution-rows, if used")
    args = parser.parse_args(argv)
    if args.command == "catalogue":
        schedule = None if args.schedule is None else tuple(int(d) for d in args.schedule.split(","))
        json.dump(catalogue(args.lanes, args.depth, schedule), sys.stdout, separators=(",", ":"))
        sys.stdout.write("\n")
        return 0
    preparation = None if args.preparation is None else json.loads(args.preparation.read_text(encoding="utf-8"))
    if args.dflash2 is not None:
        if None in (args.boundary, args.depth, args.context, args.kv_dtype):
            parser.error("--dflash2 needs --boundary, --depth, --context and --kv-dtype")
        value = dflash2_pairing(args.target, args.dflash2, depth=args.depth, boundary=args.boundary,
                                context=args.context, kv_dtype=args.kv_dtype, execution_rows=args.execution_rows,
                                preparation=preparation)
    else:
        if args.drafter is None or preparation is None:
            parser.error("an MTP manifest needs --drafter and --preparation")
        value = manifest(args.target, args.drafter, preparation)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=1, allow_nan=False)
        out.write("\n")
    print(json.dumps({"out": str(args.out), "artifacts": len(value["artifacts"]),
                      "exact_graph_keys": len((preparation or {}).get("exact_graph_policy", {}).get("keys", []))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
