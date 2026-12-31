#!/usr/bin/env python3
"""Supervise the ordinary ProviderOne CUDA CLI ranks on one multi-GPU host.

V100 NUMA recipe: --gpus GPU-uuid0,...,GPU-uuid7 --numa-plan /sealed/plan.json
--numa-plan-sha256 SHA -- MODEL --context 4096 --no-drafts. Other declared
legacy regions may omit the plan; the new V100 campaign/recipe requires it.
Without a plan every rank starts bound to its GPU's NUMA-node CPUs
(``python -m providerone.cuda.numa_memory``, RANK_NUMA_EXEC).
Arguments after ``--`` are passed to ``providerone serve`` on every rank.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
from pathlib import Path

from providerone.cleanup import raise_failures
from providerone.cuda.cohort import FAILURE_FD_ENV
from providerone.cuda.expert_launch import supervise
from providerone.families.deepseek_v4 import HOST_BYTES as DEEPSEEK_HOST_BYTES
from providerone.families.deepseek_v4 import V41

# Every rank without a sealed NUMA plan starts through this prefix: bind to its GPU's NUMA node, then exec the rank.
RANK_NUMA_EXEC = (sys.executable, "-m", "providerone.cuda.numa_memory", "--")

# --kv-persist-dir: rank 0 spills its VRAM chains and every rank writes its host prefix tier image after the drain,
# inside close. Measured on 8x V100 (all ranks writing at once, spill included): 11.1 GiB/rank in 87-111 s, about
# 100 MiB/s per rank at worst (64-108 s over 12 earlier shutdowns). The allowance is the image bound per rank at that rate,
# x 1.25, + 30 s.
PERSIST_RATE = 100 << 20              # bytes/s per rank
PERSIST_FACTOR, PERSIST_FIXED = 1.25, 30.0
DEFAULT_HOST_BYTES = 64 << 30         # prefix_host.DEFAULT_BYTES (which imports torch): the unset tier's upper bound
CLOSE_MARGIN = 15.0                   # seconds past the drain (and persist) for the ranks' close


def _option(tail, name):
    """The value of serve option ``name`` in ``tail`` (``--name V`` or ``--name=V``; the last one, as argparse
    reads it), or None when absent."""
    found = None
    for index, option in enumerate(tail):
        key, eq, value = option.partition("=")
        if key == name:
            found = value if eq else (tail[index + 1] if index + 1 < len(tail) else "")
    return found


def default_host_bytes(tail) -> int:
    """The most the host prefix tier takes when --prefix-host-bytes is unset, by the model that ``tail`` serves."""
    for word in tail:
        try:
            if json.loads((Path(word) / "config.json").read_text()).get("model_type") == V41:
                return DEEPSEEK_HOST_BYTES
        except (OSError, ValueError, AttributeError):
            continue                                  # not a model directory
    return DEFAULT_HOST_BYTES


def persist_allowance(per_rank_bytes: int) -> float:
    """Seconds a shutdown persist of up to ``per_rank_bytes`` per rank may take (PERSIST_RATE)."""
    return PERSIST_FIXED + PERSIST_FACTOR * per_rank_bytes / PERSIST_RATE


def main(argv=None, *, _command_prefix=None, _shutdown_probe=None, _failure_probe=None,
         _retirement_grace=30.0) -> int:
    if (isinstance(_retirement_grace,bool) or not isinstance(_retirement_grace,(int,float))
            or not math.isfinite(_retirement_grace) or _retirement_grace<0):
        raise ValueError('private retirement grace must be finite and nonnegative')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", required=True, help="Comma-separated visible CUDA device IDs or UUIDs, rank order")
    parser.add_argument("--numa-plan", help="Absolute sealed GPU-UUID/NUMA rank plan; required by the V100 NUMA recipe")
    parser.add_argument("--numa-plan-sha256", help="Exact lowercase SHA256 of the rank plan")
    parser.add_argument("--master-port", type=int, default=29551)
    parser.add_argument("serve_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    devices = [device.strip() for device in args.gpus.split(",")]
    if len(devices) not in (2, 4, 8) or any(not item.strip() for item in devices) or len(set(devices)) != len(devices):
        parser.error("--gpus requires 2, 4 or 8 distinct device IDs")
    if (args.numa_plan is None)!=(args.numa_plan_sha256 is None):
        parser.error('--numa-plan and --numa-plan-sha256 must be supplied together')
    if args.numa_plan is not None:
        if os.environ.get('NCCL_IGNORE_CPU_AFFINITY','0')!='0':
            parser.error('NUMA rank placement requires NCCL_IGNORE_CPU_AFFINITY=0')
        from providerone.cuda.rank_placement import load_plan, validate_plan
        validate_plan(load_plan(args.numa_plan,args.numa_plan_sha256),devices)
    tail = args.serve_args
    if tail[:1] == ["--"]:
        tail = tail[1:]
    if not tail or not 1 <= args.master_port <= 65535:
        parser.error("supply MODEL and serve options after --, and a valid master port")
    if any(option.split("=", 1)[0] in ("--tp", "--rank", "--master", "--master-port") for option in tail):
        parser.error("the launcher supplies --tp, --rank, --master and --master-port")
    if _command_prefix is None:
        prefix = [sys.executable, "-m", "providerone", "serve"]
    else:
        if (type(_command_prefix) not in (list, tuple) or not _command_prefix
                or any(type(value) is not str or not value or "\0" in value for value in _command_prefix)):
            raise ValueError("private rank command prefix must be a nonempty argument sequence")
        prefix = list(_command_prefix)
    if any(probe is not None and not callable(probe) for probe in (_shutdown_probe, _failure_probe)):
        raise ValueError('private launch probes must be callable before cohort acquisition')
    # Rank 0 drains in-flight generation for --shutdown-drain-s after the first
    # SIGTERM; retirement grace covers that drain, the KV image write and close.
    drain = _option(tail, "--shutdown-drain-s")
    try:
        drain = 45.0 if drain is None else float(drain)
    except ValueError:
        parser.error("--shutdown-drain-s takes a number of seconds")
    if not math.isfinite(drain) or drain < 0:
        parser.error("--shutdown-drain-s must be finite and nonnegative")
    persist, image = 0.0, ""
    if _option(tail, "--kv-persist-dir") is not None:
        # The image's bound per rank: --kv-persist-max-bytes, at most the tier's share (--prefix-host-bytes over the
        # ranks; unset: at most ``default_host_bytes``, which the ranks lower to what the host has).
        # --prefix-host-shared: one copy of the tier, written by rank 0 alone (its size is not divided); the per-rank
        # rate is kept for it (measured with every rank writing at once; a lone writer's rate is unmeasured here).
        shared = "--prefix-host-shared" in tail
        try:
            total, bound = _option(tail, "--prefix-host-bytes"), _option(tail, "--kv-persist-max-bytes")
            per_rank = (default_host_bytes(tail) if total is None else int(total)) // (1 if shared else len(devices))
            per_rank = per_rank if bound is None else min(per_rank, int(bound))
        except ValueError:
            parser.error("--prefix-host-bytes and --kv-persist-max-bytes take byte counts")
        persist = persist_allowance(max(0, per_rank))
        image = (f" + KV persist {persist:.0f} s ({per_rank / 2**30:.1f} GiB{' on rank 0' if shared else '/rank'} "
                 f"at {PERSIST_RATE >> 20} MiB/s x {PERSIST_FACTOR} + {PERSIST_FIXED:.0f} s)")
    grace = max(_retirement_grace, drain + CLOSE_MARGIN + persist)
    print(f"[providerone] launcher: shutdown grace {grace:.0f} s (drain {drain:.0f} s + close {CLOSE_MARGIN:.0f} s"
          f"{image}); a container stop timeout must exceed it (docker stop -t {math.ceil(grace) + 10})", flush=True)
    # Keep the failure channel process-owned until every rank/session retires.
    # A fatal worker can wake the supervisor even when another rank is stuck
    # inside a collective and cannot produce a normal operation acknowledgment.
    previous = [None, None]
    failures = [None] * 4
    read_fd, write_fd = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
    primary, result = None, None
    stopping = False
    signals = 0
    try:
        commands, environments = [], []
        for rank in [*range(1, len(devices)), 0]:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank], **{FAILURE_FD_ENV: str(write_fd)})
            env.setdefault("OMP_NUM_THREADS", "1")       # the ranks share the host's cores; unset, each would take them all
            command = [*prefix, *tail, "--tp", str(len(devices)),
                       "--rank", str(rank), "--master", "127.0.0.1", "--master-port", str(args.master_port)]
            if args.numa_plan is not None:
                env['NCCL_IGNORE_CPU_AFFINITY']='0'
                command=[sys.executable,'-m','providerone.cuda.rank_placement','exec',
                         '--plan',args.numa_plan,'--sha256',args.numa_plan_sha256,
                         '--rank',str(rank),'--',*command]
            else:      # bind to the GPU's NUMA node before the rank's interpreter starts (numa_memory)
                command = [*RANK_NUMA_EXEC, *command]
            commands.append(command)
            environments.append(env)

        def failed():
            try:
                worker_failed = bool(os.read(read_fd, 1))
            except BlockingIOError:
                worker_failed = False
            client_failed = False if _failure_probe is None else _failure_probe()
            if type(client_failed) is not bool:
                raise ValueError('private failure probe must return a boolean')
            return worker_failed or client_failed

        def stop(signum, _frame):
            nonlocal stopping, signals
            stopping = True
            signals += 1

        def normal_stop():
            client_done = False if _shutdown_probe is None else _shutdown_probe(stopping)
            if type(client_done) is not bool:
                raise ValueError('private shutdown probe must return a boolean')
            return stopping or client_done

        for index, signum in enumerate((signal.SIGINT, signal.SIGTERM)):
            previous[index] = signal.getsignal(signum)
            signal.signal(signum, stop)
        result = supervise(commands, environments, grace=grace, failure_probe=failed,
                           pass_fds=(write_fd,), shutdown_probe=normal_stop, escalate_probe=lambda: signals > 1,
                           shutdown_rank=len(commands) - 1)
    except BaseException as error:
        primary = error
    for index, signum in enumerate((signal.SIGINT, signal.SIGTERM)):
        if previous[index] is not None:
            try:
                signal.signal(signum, previous[index])
            except BaseException as error:
                failures[index] = error
    for index, fd in enumerate((write_fd, read_fd), 2):
        try:
            os.close(fd)
        except BaseException as error:
            failures[index] = error
    try:
        errors = [error for error in failures if error is not None]
    except BaseException as error:
        if primary is not None:
            raise primary from error
        raise
    raise_failures(primary, errors)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
