"""Bind the TP8 cohort to one checkpoint and one durable Gemma expert placement."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from tensorfold.checkpoint_metadata import read_config
from tensorfold.cuda.expert_balance_state import ExpertBalanceState
from tensorfold.cuda.expert_transfer import Placement, validate_expert_placement
from tensorfold.engine.model_identity import ModelIdentity, canonical_runtime_json, capture_shared_model_identity
from tensorfold.families.qwen4_exp.cuda.execution_identity import _phase, _retire_store
from tensorfold.tensor_file import checkpoint_path

from ..cuda.weights import Config
from . import weights as W


_CHANNEL = "tf_gemma_sm70_expert_startup_v1"
_STAGES = ("inputs", "inventory", "agreement", "content", "verification", "issuance", "source",
           "placement", "adoption", "loaded")
_MAX_EPOCH = (1 << 63) - 1  # Gemma control frames encode signed 64-bit epochs.
_HALF_LIFE_ROUTES = 262_144


@dataclass(frozen=True, slots=True)
class ExpertStartup:
    source: tuple[dict, tuple[Path, ...]]
    authority: ModelIdentity
    epoch: int
    placement: Placement


def state_file(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)) or not value or Path(value).name in ("", ".."):
        raise ValueError("--expert-balance-state requires a file path")
    return Path(value).expanduser().absolute()


def _decode_placement(receipts, checkpoint, *, etp, layers, experts):
    if not receipts or any(row is not None for row in receipts[1:]):
        raise ValueError("Gemma expert startup requires exactly one placement publisher")
    root = receipts[0]
    if (type(root) is not dict or set(root) != {"checkpoint", "etp", "epoch", "placement"}
            or root["checkpoint"] != checkpoint or type(root["etp"]) is not int or root["etp"] != etp
            or type(root["epoch"]) is not int or not 0 <= root["epoch"] <= _MAX_EPOCH
            or type(root["placement"]) is not list or any(type(row) is not list for row in root["placement"])):
        raise ValueError("invalid Gemma expert startup placement or epoch")
    placement = tuple(tuple(row) for row in root["placement"])
    validate_expert_placement(placement, label="Gemma 4 startup", layers=layers, experts=experts)
    return root["epoch"], placement


def _cohort(engine):
    comm = engine.comm
    if getattr(comm, "store", None) is None:
        raise ValueError("Gemma expert startup requires the local TP8 NCCL rank store")
    return SimpleNamespace(rank=engine.rank, tp=engine.world, multi=None, comm=comm)


def prepare_expert_startup(engine, model_dir, raw, state_path) -> ExpertStartup:
    """Read exact checkpoint bytes once and agree on the committed map before GPU weight loading."""
    cohort = _cohort(engine)
    exchange = partial(_phase, cohort, _CHANNEL)
    etp = engine.expert_tensor_parallel_size

    local = {}

    def execution_config(config):
        return {"loader": "gemma4-sm70-ct-nvfp4-v1", "config": config}

    def inputs():
        path = state_file(state_path)
        config = Config.from_dict(raw)
        W.check_sm70_geometry(config)
        W.expert_slice(config.experts, config.moe_width, engine.rank, etp)
        shards, index = W.checkpoint_shards(model_dir)
        files = {"config": checkpoint_path(model_dir, "config.json"),
                 **{f"weights/{name}": file for name, file in shards.items()}}
        if index is not None:
            files["index"] = index
        lock = path.with_name(path.name + ".lock")
        if {path.resolve(), lock.resolve()}.intersection(files.values()):
            raise ValueError("Gemma expert history and lock must not alias checkpoint inputs")
        sizes = [file.stat().st_size for file in files.values()]
        local.update(path=path, config=config, shards=shards, index=index, files=files,
                     maximum=max(sizes), total=sum(sizes))
        return {"history": str(path), "etp": etp}

    prepared = exchange("inputs", inputs)
    if any(row != prepared[0] for row in prepared[1:]):
        raise ValueError("Gemma expert ranks require matching history path and ETP degree")
    authority = capture_shared_model_identity(
        local["files"], runtime_identity=execution_config(raw),
        authorize=lambda _name, path: path, max_file_bytes=local["maximum"], max_total_bytes=local["total"],
        rank=engine.rank, world=engine.world, exchange=exchange,
    )
    config = local["config"]

    def verify_source():
        if (canonical_runtime_json(execution_config(read_config(model_dir))) != authority.runtime_json
                or W.checkpoint_shards(model_dir) != (local["shards"], local["index"])):
            raise ValueError("Gemma expert checkpoint configuration or shard selection changed during startup")
        authority.verify_unchanged()

    exchange("source", verify_source)

    def committed():
        if engine.rank != 0:
            return None
        history = ExpertBalanceState(local["path"], checkpoint=authority.model_prefix, etp=etp,
                                     layers=config.layers, experts=config.experts,
                                     half_life_routes=_HALF_LIFE_ROUTES)
        engine._expert_balance_history = history
        epoch, placement = history.placement_snapshot()
        return {"checkpoint": authority.model_prefix, "etp": etp, "epoch": epoch,
                "placement": [list(row) for row in placement]}

    receipts = exchange("placement", committed)

    def adopt():
        local["epoch"], local["placement"] = _decode_placement(
            receipts, authority.model_prefix, etp=etp, layers=config.layers, experts=config.experts)
        return None

    exchange("adoption", adopt)
    return ExpertStartup((raw, tuple(local["shards"].values())), authority, local["epoch"], local["placement"])


def finish_expert_startup(engine, startup: ExpertStartup) -> None:
    """Recheck immutable input identities before model pages or serving begin."""
    cohort = _cohort(engine)
    _phase(cohort, _CHANNEL, "loaded", startup.authority.verify_unchanged)
    _retire_store(cohort, _CHANNEL, stages=_STAGES)

    from tensorfold.cuda.sm70.expert_observer import ExpertObserver
    from .expert_live import ExpertMaintenance, LiveExpertPlacement
    from .expert_movement import ExpertMover
    from .ops import OP_EXPERT_REBALANCE

    mover = ExpertMover(engine.w, engine.comm, etp=engine.expert_tensor_parallel_size, placement=startup.placement)
    engine.live_expert_placement = LiveExpertPlacement(engine, mover, epoch=startup.epoch, operation=OP_EXPERT_REBALANCE)
    if engine.rank == 0:
        history = engine._expert_balance_history
        if history is None:
            raise RuntimeError("Gemma expert startup lost its history writer")
        maintenance = ExpertMaintenance(engine, history, minimum_routes=_HALF_LIFE_ROUTES)
        config = engine.w.config
        engine.expert_observer = ExpertObserver(engine.comm.device, history, layers=config.layers,
                                                experts=config.experts, top_k=config.top_k,
                                                after_flush=maintenance.after_flush)
        engine.expert_maintenance = maintenance
