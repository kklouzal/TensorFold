"""The order of the DeepSeek-V4.1 routed-expert weights in GPU memory (``ds41_expert_planes.cuh``): the GGUF fields as planes."""

import torch

HIDDEN, TILE = 5120, 16                 # experts a step of store()


def _iq1_scales(blocks):
    """IQ1_M blocks' 8 scale bytes [..., 8]: the FP16 scale (GGUF: a nibble on top of each of four words), then the sixteen 3-bit ones."""
    words = blocks.contiguous().view(torch.int16).long() & 0xFFFF
    whole = sum((words[..., k] >> 12) << 4 * k | (words[..., k] & 0xFFF) << 16 + 12 * k for k in range(4))
    return whole[..., None].view(torch.uint8)


def planes(bank, kind, down=False):
    """``bank``, UINT8 [experts, rows, row bytes] of GGUF type ``kind``, in the planes' order: the same information, size and
    shape. Rows: gate or up, 20 whole blocks each, or (``down``) 5120 packed ETP4 fragments (``ds41_down_fragment_pack.h``)."""
    e, rows = bank.shape[0], bank.contiguous()
    if not down:
        tiles = bank.shape[1] // 4
        rows = rows.view(e, tiles, 4, 5, 4, -1)                     # tile, row, step, block, byte
        by_group = lambda part, size: part.reshape(e, tiles, 4, 5, 4, 8, size).permute(0, 1, 3, 4, 5, 2, 6)
        if kind == 29:
            parts = [by_group(rows[..., :32], 4), by_group(rows[..., 32:48], 2), _iq1_scales(rows[..., 48:]).permute(0, 1, 3, 4, 2, 5)]
        else:
            codes = rows[..., 2:66].reshape(e, tiles, 2, 2, 5, 4, 8, 8).permute(0, 1, 4, 2, 5, 6, 3, 7)
            fine = [by_group(rows[..., 66:], 1)] if kind == 17 else []
            parts = [codes, *fine, rows[..., :2].permute(0, 1, 3, 4, 2, 5)]
    else:
        rows = rows.view(e, HIDDEN // 16, 8, 2, -1)                 # tile, step, side, byte
        tiles, scale, fine = rows.shape[1], *((8, 2) if kind == 29 else (2, 1))
        size = 4 if kind == 29 else 8
        heads, codes, more = ((rows[..., :24], rows[..., 24:96], rows[..., 96:]) if kind == 29 else
                              (rows[..., 144:150], rows[..., :144], rows[..., 150:]))
        codes = codes.reshape(e, tiles, 8, 2, 18, size)
        wide = codes[..., :16, :].reshape(e, tiles, 8 * size // 16, 16 // size, 2, 16, size).permute(0, 1, 2, 4, 5, 3, 6)
        heads = heads.reshape(e, tiles, 8, 2, 3, scale)
        parts = [wide, (_iq1_scales(heads) if kind == 29 else heads).permute(0, 1, 3, 4, 2, 5)]
        last = [codes[..., 16:, :].permute(0, 1, 3, 2, 4, 5)]
        if kind != 16:
            more = more.reshape(e, tiles, 8, 2, 18, fine)
            parts.append(more[..., :16, :].permute(0, 1, 3, 4, 2, 5))
            last.append(more[..., 16:, :].permute(0, 1, 3, 2, 4, 5))
        parts += last
    return torch.cat([part.reshape(e, -1) for part in parts], 1).view(bank.shape)


def store(bank, kind, down=False):
    """``planes`` in place, ``TILE`` experts at a time."""
    for part in bank.split(TILE):
        part.copy_(planes(part, kind, down))
    return bank
