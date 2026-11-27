from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from tools.ds41_ready_memory import snapshot


def store(pointer, size):
    storage = SimpleNamespace(data_ptr=lambda: pointer, nbytes=lambda: size)
    return SimpleNamespace(device="cuda:0", untyped_storage=lambda: storage,
                           storage_offset=lambda: 0, is_contiguous=lambda: True,
                           numel=lambda: size // 2, element_size=lambda: 2)


class ReadyMemoryTest(TestCase):
    def setUp(self):
        self.pool = SimpleNamespace(cache=store(1, 512), rings=[store(2, 128), store(3, 128)],
                                    pages=4, layout=SimpleNamespace(page_bytes=128))
        self.engine = SimpleNamespace(rank=7, budget=512,
                                      target=SimpleNamespace(device="cuda:0", pool=self.pool))
        self.cuda = Mock(spec_set=["mem_get_info", "memory_allocated", "memory_reserved"])
        self.cuda.mem_get_info.return_value = (1024, 5120)
        self.cuda.memory_allocated.return_value = 2048
        self.cuda.memory_reserved.return_value = 3072

    def test_device_and_allocator_remainders_reconcile(self):
        record = snapshot(self.engine, self.cuda)
        self.assertEqual(record["kv_page_storage_bytes"], 512)
        self.assertEqual(record["kv_window_ring_storage_bytes"], 256)
        self.assertEqual(record["driver_used_outside_page_and_ring_bytes"], 3328)
        self.assertEqual(record["torch_active_outside_page_and_ring_bytes"], 1280)
        self.assertEqual(record["torch_reserved_inactive_bytes"], 1024)
        self.assertEqual(record["driver_used_outside_torch_reserved_bytes"], 1024)
        self.assertLessEqual(*record["interval_monotonic_ns"])
        for query in (self.cuda.mem_get_info, self.cuda.memory_allocated, self.cuda.memory_reserved):
            query.assert_called_once_with("cuda:0")

    def test_alias_and_budget_disagreement_refuse_before_sampling(self):
        self.pool.rings.append(self.pool.rings[0])
        with self.assertRaisesRegex(ValueError, "distinct"):
            snapshot(self.engine, self.cuda)
        self.pool.rings.pop()
        self.engine.budget -= 1
        with self.assertRaisesRegex(ValueError, "page pool"):
            snapshot(self.engine, self.cuda)
        self.cuda.mem_get_info.assert_not_called()

    def test_inconsistent_allocator_sample_refuses(self):
        self.cuda.memory_reserved.return_value = 4097
        with self.assertRaisesRegex(ValueError, "physical device residency"):
            snapshot(self.engine, self.cuda)
