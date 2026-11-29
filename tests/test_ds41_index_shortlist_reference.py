import random
import unittest

from tools.ds41_index_shortlist_reference import select_publisher


def _shards(bits, units, visible):
    result = [[] for _ in range(8)]
    for index, score in enumerate(bits):
        result[index // units % 8].append(score if index < visible else None)
    return result


def _replicated(bits, visible, quota, newest=None):
    # Independent threshold oracle: select higher bits first, then the
    # earliest equal positions in a flat globally ordered input row.
    if visible <= quota:
        return tuple(range(visible)) + (-1,) * (quota - visible)
    keys = [bits[i] ^ (0xFFFF if bits[i] & 0x8000 else 0x8000) for i in range(visible)]
    if newest is not None:
        keys[newest] = 0xFC00
    threshold = sorted(keys, reverse=True)[quota - 1]
    ties = quota - sum(key > threshold for key in keys)
    result = []
    for position, key in enumerate(keys):
        if key == threshold and ties:
            result.append(position)
            ties -= 1
        elif key > threshold:
            result.append(position)
    return tuple(result)


class TestIndexShortlistReference(unittest.TestCase):
    def test_ties_follow_global_positions_and_newest_pin(self):
        width, visible = 4096, 2565
        block_live = (visible + 7) // 8
        selection = select_publisher(_shards([0x3C00] * width, 64, visible),
                                     _shards([0x3C00] * (width // 8), 8, block_live),
                                     visible=visible, token_quota=130, block_quota=3)
        self.assertEqual(selection.tokens, tuple(range(130)))
        self.assertEqual(selection.blocks, (0, 1, 320))

    def test_single_rank_can_fill_the_global_quota(self):
        width = 1024
        token_bits = [0x3C00 if (i // 64) % 8 == 3 else 0 for i in range(width)]
        block_bits = [0x3C00 if (i // 8) % 8 == 3 else 0 for i in range(width // 8)]
        selection = select_publisher(_shards(token_bits, 64, width), _shards(block_bits, 8, width // 8),
                                     visible=width, token_quota=120, block_quota=10)
        self.assertEqual(len(selection.tokens), 120)
        self.assertTrue(all(i // 64 % 8 == 3 for i in selection.tokens))
        self.assertEqual(selection.blocks[-1], width // 8 - 1)
        self.assertTrue(all(i // 8 % 8 == 3 for i in selection.blocks[:-1]))

    def test_visible_tails_and_exceptional_fp16_order(self):
        width = 2048
        values = [0x0000, 0x8000, 0x0080, 0x8080, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF,
                  0x7C00, 0xFC00, 0x7C01, 0x7E01, 0xFC01, 0xFE01]
        rng = random.Random(917)
        token_bits = rng.choices(values, k=width)
        for block_size in (4, 8, 16, 64):
            block_bits = rng.choices(values, k=width // block_size)
            for visible in (0, 1, 63, 64, 65, 511, 512, 513, 777, 1025, width):
                with self.subTest(block=block_size, visible=visible):
                    blocks = (visible + block_size - 1) // block_size
                    selection = select_publisher(_shards(token_bits, 64, visible),
                                                 _shards(block_bits, 64 // block_size, blocks),
                                                 visible=visible, block_size=block_size, token_quota=65, block_quota=9)
                    self.assertEqual(selection.tokens, _replicated(token_bits, visible, 65))
                    self.assertEqual(selection.blocks, _replicated(block_bits, blocks, 9, newest=blocks - 1))

    def test_pin_is_native_infinity_even_if_other_keys_outrank_it(self):
        width, visible = 512, 17
        for first in (0x7C00, 0x7E00):
            with self.subTest(first=first):
                block = [first] + [0] * (width // 8 - 1)
                selection = select_publisher(_shards([0] * width, 64, visible), _shards(block, 8, 3),
                                             visible=visible, token_quota=20, block_quota=1)
                self.assertEqual(selection.blocks, (0,))

    def test_short_prefix_and_padding_do_not_read_unset_scores(self):
        tokens, blocks = [[None] * 64] * 8, [[None] * 8] * 8
        selected = select_publisher(tokens, blocks, visible=3, token_quota=5, block_quota=2)
        self.assertEqual(selected.tokens, (0, 1, 2, -1, -1))
        self.assertEqual(selected.blocks, (0, -1))
        with self.assertRaisesRegex(ValueError, "raw unsigned FP16 bits"):
            select_publisher(tokens, blocks, visible=3, token_quota=2, block_quota=2)

    def test_default_full_quotas_and_partial_terminal_chunk(self):
        width, visible = 32768, 16407
        # Different scores deliberately exercise merge with the real quotas.
        tokens = [(i * 2053) & 0xFFFF for i in range(width)]
        blocks = [(i * 1237) & 0xFFFF for i in range(width // 8)]
        live = (visible + 7) // 8
        selected = select_publisher(_shards(tokens, 64, visible), _shards(blocks, 8, live), visible=visible)
        self.assertEqual(selected.tokens, _replicated(tokens, visible, 512))
        self.assertEqual(selected.blocks, _replicated(blocks, live, 2048, newest=live - 1))

    def test_rejects_geometry_that_splits_one_block_across_ranks(self):
        with self.assertRaisesRegex(ValueError, "TP8 shard geometry"):
            select_publisher([[0] * 64] * 8, [[0] * 8] * 8, visible=512, block_size=7)


if __name__ == "__main__":
    unittest.main()
