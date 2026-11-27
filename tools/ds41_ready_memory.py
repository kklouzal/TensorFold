"""Observe a quiescent DeepSeek rank after startup and before serving traffic.

The caller owns the rank, the current device and the startup boundary. This
sample does not fence, allocate CUDA memory, or measure a serving high-water
mark. The remainder after the two named cache stores includes other model
state, graph and driver allocations, and allocator overhead.
"""

from time import monotonic_ns


def snapshot(engine, cuda):
    target = engine.target
    pool = target.pool
    device = target.device
    sizes = []
    pointers = set()
    for tensor in (pool.cache, *pool.rings):
        storage = tensor.untyped_storage()
        pointer = storage.data_ptr()
        size = storage.nbytes()
        if (tensor.device != device or tensor.storage_offset() != 0 or not tensor.is_contiguous()
                or not pointer or pointer in pointers or not size or size != tensor.numel() * tensor.element_size()):
            raise ValueError("DeepSeek KV observer expected distinct, fully owned device stores")
        pointers.add(pointer)
        sizes.append(size)
    page_bytes, *rings = sizes
    if not rings or page_bytes != pool.pages * pool.layout.page_bytes or page_bytes != engine.budget:
        raise ValueError("DeepSeek KV observer storage disagrees with the physical page pool")
    ring_bytes = sum(rings)

    start = monotonic_ns()
    free, total = cuda.mem_get_info(device)
    allocated = cuda.memory_allocated(device)
    reserved = cuda.memory_reserved(device)
    stop = monotonic_ns()
    used = total - free
    if not 0 <= free < total or not page_bytes + ring_bytes <= allocated <= reserved <= used:
        raise ValueError("DeepSeek ready allocator sample disagrees with physical device residency")

    return {
        "schema": "tensorfold.deepseek.ready-memory.v1",
        "rank": engine.rank,
        "interval_monotonic_ns": [start, stop],
        "device_total_bytes": total,
        "device_free_bytes": free,
        "torch_allocated_bytes": allocated,
        "torch_reserved_bytes": reserved,
        "kv_page_storage_bytes": page_bytes,
        "kv_window_ring_storage_bytes": ring_bytes,
        "driver_used_outside_page_and_ring_bytes": used - page_bytes - ring_bytes,
        "torch_active_outside_page_and_ring_bytes": allocated - page_bytes - ring_bytes,
        "torch_reserved_inactive_bytes": reserved - allocated,
        "driver_used_outside_torch_reserved_bytes": used - reserved,
    }
