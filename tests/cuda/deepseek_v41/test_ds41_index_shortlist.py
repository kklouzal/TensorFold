"""Native TP8 publisher oracle and an optional CPU interpreter control."""

import os
import socket
from time import monotonic

import pytest
import torch

from tensorfold.families.deepseek_v4.cuda.kernels import index_shard as ish, index_shortlist as trial
from tensorfold.families.deepseek_v4.cuda.kernels.mu_reindex import _reachable_block_scores
from tensorfold.families.deepseek_v4.cuda.kernels.triton_utils import INTERPRET, triton
from tools.ds41_index_shortlist_reference import select_publisher

DEVICE = torch.device("cpu" if INTERPRET else "cuda")


def test_publisher_owns_named_bounded_storage():
    rows = 4
    work = trial.PublisherShortlist(rows, 1 << 20, "meta")
    assert work.offer_bytes == 512 * 8 + 2048 * 4
    assert work.receive.nbytes == rows * 98304
    assert work.nbytes == rows * (16 + 32768 + 2048 + 8192 + 9 * 12288 + 8 * 2048 * 8
                                  + 2 * 2048 * 8 + 2048 * 4 + 512 * 4 + 2048 * 4 + 2192)


def _raw_pattern(positions):
    # Includes signed zeros, both infinities, NaNs, denormals and heavy ties.
    palette = torch.tensor([0, -32768, 0x7C00, -0x400, 0x7C01, 0x7E00, -0x3FF,
                            0x7BFF, 1, -32767, 0x3C00, 0x3C00], dtype=torch.int16, device=positions.device)
    # Global bit pattern independent of rank tiling, including cross-rank ties.
    return palette[(positions + positions // 71) % palette.numel()]


def _raw_shards(rows, width, *, device):
    flat = _raw_pattern(torch.arange(width, device=device))[None, :].expand(rows, width)
    parts = flat.reshape(rows, width // (ish.WORLD * ish.BN), ish.WORLD, ish.BN)
    return parts.permute(2, 0, 1, 3).reshape(ish.WORLD, rows, width // ish.WORLD).contiguous().view(torch.float16)


def _compare(shards, positions, valid):
    world, rows, part = shards.shape
    width = world * part
    work = trial.PublisherShortlist(rows, width, shards.device)
    block_parts = []
    for rank in range(world):
        offer = work.prepare_offer(shards[rank], positions, valid, rank)
        work.receive[rank].copy_(offer)
        block_parts.append(work.block_scores.clone())
    tokens, candidates = work.merge()

    expected_blocks = torch.empty_like(candidates)
    expected_tokens = ish.select_gathered(shards, positions, valid, 1, hierarchy=(expected_blocks, 8, True))
    assert torch.equal(tokens, expected_tokens)
    assert torch.equal(candidates, expected_blocks)

    # Compare every computed maximum's FP16 bits against the native old
    # reducer, even when differences would leave the selected IDs unchanged.
    lengths = torch.where(valid, (positions + 1).clamp(0, width), 0)
    flat = shards.view(world, rows, part // ish.BN, ish.BN).permute(1, 2, 0, 3).reshape(rows, width)
    full_blocks = torch.empty((rows, width // 8), dtype=torch.float16, device=shards.device)
    _reachable_block_scores[(rows, triton.cdiv(width // 8, 128))](
        flat, lengths, full_blocks, width, flat.stride(0), width // 8, 8, 128,
    )
    expected = full_blocks.reshape(rows, part // ish.BN, world, ish.BN // 8).permute(2, 0, 1, 3)
    assert torch.equal(torch.stack(block_parts).view(torch.int16), expected.reshape(world, rows, part // 8).view(torch.int16))

    # The independent portable oracle merges the actual native raw bits for
    # the longest row, with maxima taken before the reference re-applies pin.
    probe = int(lengths.argmax())
    n = int(lengths[probe])
    score_bits = [(shards[rank, probe].view(torch.int16).cpu().to(torch.int32) & 0xFFFF).tolist()
                  for rank in range(world)]
    block_bits = [(blocks[probe].view(torch.int16).cpu().to(torch.int32) & 0xFFFF).tolist() for blocks in block_parts]
    host = select_publisher(score_bits, block_bits, visible=n)
    assert tokens[probe].tolist() == list(host.tokens)
    assert candidates[probe].tolist() == list(host.blocks)


@pytest.mark.parametrize("width", [32768, 1 << 20])
def test_publisher_matches_raw_bit_reference(width):
    if INTERPRET and width > 32768:
        pytest.skip("W1M oracle requires the compiled native target")
    if not INTERPRET and not torch.cuda.is_available():
        pytest.skip("publisher exactness requires CUDA or the CPU interpreter")
    shards = _raw_shards(4, width, device=DEVICE)
    positions = torch.tensor([width - 66, 512, -1, width - 1], dtype=torch.int64, device=DEVICE)
    valid = torch.tensor([True, True, True, False], dtype=torch.bool, device=DEVICE)
    _compare(shards, positions, valid)


@pytest.mark.parametrize("width", [32768, 1 << 20])
def test_publisher_starts_from_real_retile_scores(width):
    if INTERPRET or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("K4 real score witness requires native SM70")
    from test_ds41_index_shard import build

    layout, cache, table, q, w, positions, valid, req = build((width - 65,), width, 41, 1, rotorquant=True)
    part = width // ish.WORLD
    shards = torch.empty((ish.WORLD, 1, part), dtype=torch.float16, device=q.device)
    for rank in range(ish.WORLD):
        ish._shard_scores[(1, triton.cdiv(part // ish.SCORE_TILE, ish.TILES_PER_CTA))](
            q, w, cache, table, positions, valid, req, shards[rank], part, table.stride(0), rank,
            PAGE=layout.page_bytes, BLOCK_SIZE=layout.block_size, RATIO=1, OFFSET=layout.regions[0][3],
            H=ish.HEADS, BN_=ish.BN, BLOCKS=ish.TILES_PER_CTA, WORLD_=ish.WORLD, SCORE_TILE_=ish.SCORE_TILE,
            num_warps=8,
        )
    _compare(shards, positions, valid)


def _nccl_publisher_worker(rank, port):
    from tensorfold.cleanup import raise_failures
    from tensorfold.cuda.comm import open_comm
    from tensorfold.cuda.small_gather import ENV

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    os.environ[ENV] = "0"
    comm = open_comm(rank, ish.WORLD, "127.0.0.1", port, backend="nccl", timeout_s=60)
    primary, failures = None, []
    try:
        assert comm.small_gather is None
        width, rows = 1 << 20, 3
        part = width // ish.WORLD
        local = torch.arange(part, device=comm.device)
        global_ids = (local // ish.BN * ish.WORLD + rank) * ish.BN + local % ish.BN
        shard = _raw_pattern(global_ids)[None, :].expand(rows, part).contiguous().view(torch.float16)
        positions = torch.tensor([width - 66, 8191, -1], device=comm.device, dtype=torch.int64)
        valid = torch.tensor([True, True, False], device=comm.device, dtype=torch.bool)
        bulk = torch.empty((ish.WORLD, rows, part), device=comm.device, dtype=torch.float16)
        comm.all_gather(shard, bulk)
        work = trial.PublisherShortlist(rows, width, comm.device)
        tokens, blocks = work.select(shard, positions, valid, comm)
        expected_blocks = torch.empty_like(blocks)
        expected = ish.select_gathered(bulk, positions, valid, 1, hierarchy=(expected_blocks, 8, True))
        assert torch.equal(tokens, expected) and torch.equal(blocks, expected_blocks)
    except BaseException as error:
        primary = error
    try:
        comm.close(abort=primary is not None)
    except BaseException as error:
        failures.append(error)
    raise_failures(primary, failures)


def test_publisher_matches_actual_tp8_nccl_all_gather():
    if (INTERPRET or torch.cuda.device_count() != ish.WORLD
            or any(torch.cuda.get_device_capability(rank) != (7, 0) for rank in range(ish.WORLD))):
        pytest.skip("publisher peer transport witness requires eight native V100 ranks")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    workers = torch.multiprocessing.spawn(_nccl_publisher_worker, args=(port,), nprocs=ish.WORLD, join=False)
    try:
        deadline = monotonic() + 240
        while not workers.join(timeout=1):
            if monotonic() >= deadline:
                raise TimeoutError("TP8 publisher NCCL witness did not retire")
    finally:
        for process in workers.processes:
            if process.is_alive():
                process.kill()
        for process in workers.processes:
            process.join(timeout=10)
