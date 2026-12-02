"""Thread interleave policy for memory shared by ranks on several NUMA nodes, and cheap page placement sampling."""
import ctypes
import mmap
import os

import pytest

from tensorfold.cuda import numa_memory


def _policy():
    calls = numa_memory._mempolicy_calls()
    if calls is None:
        pytest.skip("no Linux mempolicy syscalls on this platform")
    _, libc, (_, get_call) = calls
    mode = ctypes.c_int(-1)
    mask = (ctypes.c_ulong * (numa_memory._MASK_BITS // (8 * ctypes.sizeof(ctypes.c_ulong))))()
    if libc.syscall(get_call, ctypes.byref(mode), mask, ctypes.c_ulong(numa_memory._MASK_BITS + 1), None,
                    ctypes.c_ulong(0)) != 0:
        pytest.skip("get_mempolicy refused in this environment (seccomp without CAP_SYS_NICE)")
    return mode.value


def test_interleave_is_a_no_op_on_one_allowed_node(monkeypatch):
    real = numa_memory.Path.read_text
    monkeypatch.setattr(numa_memory.Path, "read_text", lambda self, *a, **k: (
        "Mems_allowed_list:\t0\n" if str(self) == "/proc/self/status" else real(self, *a, **k)))
    before = _policy()
    with numa_memory.interleave_thread_memory() as active:
        assert active is False
        assert _policy() == before


@pytest.mark.parametrize("fails", [False, True])
def test_interleave_masks_the_allowed_nodes_and_restores_the_saved_policy_keeping_the_primary_failure(monkeypatch,
                                                                                                      fails):
    # the syscalls' contract (set/get_mempolicy: maxnode is the mask's bit count + 1), checked where the container
    # refuses the real calls; a failed restore after a failed scope keeps the scope's failure primary
    calls = []

    class Libc:
        def syscall(self, number, *args):
            calls.append((number.value, args))
            if len(calls) == 1:
                args[0]._obj.value = 1                  # the saved mode (MPOL_PREFERRED) and node mask {1}
                args[1][0] = 2
            return -1 if fails and len(calls) == 3 else 0

    monkeypatch.setattr(numa_memory, "_mempolicy_calls", lambda: (ctypes, Libc(), (238, 239)))
    real = numa_memory.Path.read_text
    monkeypatch.setattr(numa_memory.Path, "read_text", lambda self, *a, **k: (
        "Mems_allowed_list:\t0-1\n" if str(self) == "/proc/self/status" else real(self, *a, **k)))
    with pytest.raises(KeyError) as failed:
        with numa_memory.interleave_thread_memory() as active:
            assert active is True
            raise KeyError("scope")
    (get, (_, saved, *rest)), (set_, (mode, mask, width)), (restore, (old, old_mask, old_width)) = calls
    bits = numa_memory._MASK_BITS + 1
    assert (get, set_, restore) == (239, 238, 238) and rest[0].value == bits and rest[1:] == [None, rest[2]]
    assert (mode.value, mask[0], width.value) == (numa_memory._MPOL_INTERLEAVE, 0b11, bits)
    assert old.value == 1 and old_mask is saved and old_mask[0] == 2 and old_width.value == bits
    restoring = failed.value.__cause__
    assert (restoring is not None and "restoring the thread NUMA memory policy failed" in str(restoring)) is fails


def test_interleave_applies_inside_the_scope_and_restores_the_previous_policy():
    before = _policy()
    with numa_memory.interleave_thread_memory() as active:
        inside = _policy()
    assert _policy() == before
    if active:                       # two or more allowed nodes and a kernel/container that permits the call
        assert inside == numa_memory._MPOL_INTERLEAVE
    else:
        assert inside == before


def test_sample_page_nodes_counts_resident_pages_of_a_mapping():
    page = os.sysconf("SC_PAGE_SIZE")
    region = mmap.mmap(-1, 64 * page)
    region[:] = b"\x01" * len(region)               # make every page resident
    address = ctypes.addressof(ctypes.c_char.from_buffer(region))
    try:
        counts = numa_memory.sample_page_nodes(address, len(region), samples=16)
    finally:
        del address
    if counts is None:
        pytest.skip("get_mempolicy(MPOL_F_NODE|MPOL_F_ADDR) refused in this environment")
    assert sum(counts.values()) == 16 and all(node >= 0 for node in counts)


def test_sample_page_nodes_does_not_alias_page_by_page_interleaving(monkeypatch):
    # interleaved pages alternate nodes; an even fixed stride would see one node only
    asked, page = [], os.sysconf("SC_PAGE_SIZE")

    class Libc:
        def syscall(self, number, node, mask, maxnode, address, flags):
            asked.append(address.value)
            node._obj.value = address.value // page % 2
            return 0

    monkeypatch.setattr(numa_memory, "_mempolicy_calls", lambda: (ctypes, Libc(), (238, 239)))
    counts = numa_memory.sample_page_nodes(1 << 30, 4096 * page, samples=256)
    assert sum(counts.values()) == 256 and min(counts.get(0, 0), counts.get(1, 0)) >= 96
    assert len(set(asked)) == 256 and all((1 << 30) <= at < (1 << 30) + 4096 * page for at in asked)


def test_engram_fill_faults_every_chunk_inside_the_interleave_scope(monkeypatch):
    from tensorfold.families.deepseek_v4.cuda import engram
    events = []

    class Scope:
        def __enter__(self):
            events.append("enter")
            return True

        def __exit__(self, *exc):
            events.append("exit")

    monkeypatch.setattr(numa_memory, "interleave_thread_memory", Scope)
    monkeypatch.setattr(engram._LIBC, "madvise", lambda *args: events.append("madvise") or 0)
    engram._populate(0, 3 * engram._CHUNK, 1)
    assert events == ["enter", "madvise", "exit"] * 3
