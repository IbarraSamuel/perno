"""Tests for hybrid `SlabAllocator[STATS]` and generic `CoreMpscChannel` slab methods."""

from std.collections import Array
from std.ffi import OwnedDLHandle
from std.memory import MutOpaquePointer
from std.sys import align_of, size_of
from std.testing import TestSuite, assert_equal, assert_true

from perno.core.traits import SendInt
from perno.mem import (
    DEFAULT_SLAB_STATS,
    ENABLE_SLAB_STATS,
    SLAB_NUM_CLASSES,
    SegmentHeader,
    SlabAllocator,
    StatsSlabAllocator,
)
from perno.mem.slab import verify_slab_abi
from perno.sync.channels import CoreMpscChannel


struct _Block256(Defaultable):
    var words: Array[UInt64, 32]

    def __init__(out self):
        self.words = Array[UInt64, 32](fill=UInt64(0))


def test_abi_and_comptime_flags() raises:
    """Verifies 128B SegmentHeader ABI and hybrid STATS comptime flags."""
    verify_slab_abi()
    comptime assert size_of[SegmentHeader]() == 128
    comptime assert align_of[SegmentHeader]() == 128
    comptime assert ENABLE_SLAB_STATS == DEFAULT_SLAB_STATS
    comptime assert SlabAllocator[False].STATS == False
    comptime assert SlabAllocator[True].STATS == True
    comptime assert SlabAllocator[STATS=True].STATS == True
    comptime assert StatsSlabAllocator.STATS == True
    comptime assert SlabAllocator[].STATS == DEFAULT_SLAB_STATS

    # Verify default SlabAllocator() tracks DEFAULT_SLAB_STATS cleanly.
    var default_slab = SlabAllocator(UInt16(0))
    var p_opt = default_slab.alloc_bytes(64)
    guard case .some(p) = p_opt else:
        raise Error("default SlabAllocator.alloc_bytes(64) failed")
    var seg = SlabAllocator.segment_for_ptr(p)
    assert_equal(seg[].count_free(), seg[].capacity - UInt32(1))
    comptime if DEFAULT_SLAB_STATS:
        assert_equal(default_slab.local_allocs(), 1)
        assert_equal(seg[].free_count, seg[].capacity - UInt32(1))
    else:
        assert_equal(default_slab.local_allocs(), 0)
        assert_equal(seg[].free_count, seg[].capacity)
    default_slab.free(p)
    assert_equal(seg[].count_free(), seg[].capacity)
    comptime if DEFAULT_SLAB_STATS:
        assert_equal(default_slab.local_frees(), 1)
        assert_equal(seg[].free_count, seg[].capacity)
    else:
        assert_equal(default_slab.local_frees(), 0)
    _ = default_slab.segment_count()


def test_coexisting_fast_and_stats_slabs_same_program() raises:
    """Tests SlabAllocator[False] and StatsSlabAllocator side-by-side without -D flags.
    """
    var fast_slab = SlabAllocator[False](UInt16(0))
    var stats_slab = StatsSlabAllocator(UInt16(1))
    var explicit_stats = SlabAllocator[STATS=True](UInt16(2))

    # 1. Allocate 32 blocks in class 0 from both allocators simultaneously.
    var fast_ptrs = List[MutOpaquePointer[MutUntrackedOrigin]](capacity=32)
    var stats_ptrs = List[MutOpaquePointer[MutUntrackedOrigin]](capacity=32)
    for _ in range(32):
        guard case .some(fp) = fast_slab.alloc_class(0) else:
            raise Error("fast_slab.alloc_class(0) failed")
        guard case .some(sp) = stats_slab.alloc_class(0) else:
            raise Error("stats_slab.alloc_class(0) failed")
        fast_ptrs.append(fp)
        stats_ptrs.append(sp)

    var fast_seg = SlabAllocator[False].segment_for_ptr(fast_ptrs[0])
    var stats_seg = StatsSlabAllocator.segment_for_ptr(stats_ptrs[0])

    # Fast slab skips counter updates completely, while count_free() stays exact.
    assert_equal(fast_slab.local_allocs(), 0)
    assert_equal(fast_slab.local_frees(), 0)
    assert_equal(fast_seg[].free_count, fast_seg[].capacity)
    assert_equal(fast_seg[].count_free(), fast_seg[].capacity - UInt32(32))

    # Stats slab tracks exact free_count and local_allocs without -D PERNO_SLAB_STATS=1.
    assert_equal(stats_slab.local_allocs(), 32)
    assert_equal(stats_slab.local_frees(), 0)
    assert_equal(stats_seg[].free_count, stats_seg[].capacity - UInt32(32))
    assert_equal(stats_seg[].free_count, stats_seg[].count_free())

    # 2. Mix free_class (hot_free fast path) and free (segment local_free path).
    for i in range(16):
        fast_slab.free_class(0, fast_ptrs[i])
        stats_slab.free_class(0, stats_ptrs[i])
    assert_equal(fast_slab.local_frees(), 0)
    assert_equal(stats_slab.local_frees(), 16)
    assert_equal(stats_seg[].free_count, stats_seg[].capacity - UInt32(16))
    assert_equal(stats_seg[].free_count, stats_seg[].count_free())

    for i in range(16, 32):
        fast_slab.free(fast_ptrs[i])
        stats_slab.free(stats_ptrs[i])
    assert_equal(fast_seg[].count_free(), fast_seg[].capacity)
    assert_equal(fast_slab.local_frees(), 0)
    assert_equal(stats_seg[].free_count, stats_seg[].capacity)
    assert_equal(stats_seg[].count_free(), stats_seg[].capacity)
    assert_equal(stats_slab.local_frees(), 32)

    # 3. Verify alloc[T] + free_typed[T] exact accounting on SlabAllocator[STATS=True].
    guard case .some(p_u64) = explicit_stats.alloc[UInt64]() else:
        raise Error("explicit_stats.alloc[UInt64]() failed")
    p_u64[] = UInt64(0xCAFE_BABE_1234_5678)
    assert_equal(p_u64[], UInt64(0xCAFE_BABE_1234_5678))
    guard case .some(p_256) = explicit_stats.alloc[_Block256]() else:
        raise Error("explicit_stats.alloc[_Block256]() failed")
    p_256.unsafe_write(_Block256())
    assert_equal(explicit_stats.local_allocs(), 2)
    assert_equal(explicit_stats.local_frees(), 0)

    var seg_u64 = SlabAllocator[True].segment_for_ptr(
        p_u64.unsafe_bitcast[NoneType]()
    )
    var seg_256 = SlabAllocator[True].segment_for_ptr(
        p_256.unsafe_bitcast[NoneType]()
    )
    assert_equal(seg_u64[].free_count, seg_u64[].capacity - UInt32(1))
    assert_equal(seg_256[].free_count, seg_256[].capacity - UInt32(1))

    explicit_stats.free_typed(p_u64)
    explicit_stats.free_typed(p_256)
    assert_equal(seg_u64[].free_count, seg_u64[].capacity)
    assert_equal(seg_256[].free_count, seg_256[].capacity)
    assert_equal(explicit_stats.local_allocs(), 2)
    assert_equal(explicit_stats.local_frees(), 2)


def test_stats_slab_multi_segment_all_classes_and_cross_segment_hot_free() raises:
    """Verifies exact per-segment free_count across all 7 classes & multi-segment growth.
    """
    var slab = StatsSlabAllocator(UInt16(3))
    var counts: List[Int] = [1100, 560, 280, 140, 72, 36, 20]
    var expected_allocs = 0
    var expected_frees = 0

    for cls in range(SLAB_NUM_CLASSES):
        var n = counts[cls]
        var ptrs = List[MutOpaquePointer[MutUntrackedOrigin]](capacity=n)
        for _ in range(n):
            guard case .some(p) = slab.alloc_class(cls) else:
                raise Error(String(t"alloc_class({cls}) returned None"))
            ptrs.append(p)
            expected_allocs += 1
        assert_equal(slab.local_allocs(), expected_allocs)

        # Free alternating blocks via free_class (crossing segment boundaries in _hot_free)
        # and via free() (pushing to each segment's local_free).
        for i in range(n):
            if (i & 1) == 0:
                slab.free_class(cls, ptrs[i])
            else:
                slab.free(ptrs[i])
            expected_frees += 1
        assert_equal(slab.local_frees(), expected_frees)

        # Re-allocate from _hot_free (crossing multiple segments in same class) & return.
        for _ in range(n):
            guard case .some(p2) = slab.alloc_class(cls) else:
                raise Error(String(t"re-alloc_class({cls}) returned None"))
            expected_allocs += 1
            slab.free_class(cls, p2)
            expected_frees += 1

    assert_true(slab.segment_count() >= 14)
    assert_equal(slab.local_allocs(), expected_allocs)
    assert_equal(slab.local_frees(), expected_frees)

    # Every single segment must report exact free_count == capacity == count_free().
    var cur = slab._all_segments_head
    var checked = 0
    while case .some(seg) = cur:
        assert_equal(seg[].free_count, seg[].capacity)
        assert_equal(seg[].count_free(), seg[].capacity)
        checked += 1
        cur = seg[].next_all_seg
    assert_equal(checked, slab.segment_count())


def test_cross_shard_mixed_stats_remote_free_and_reclaim() raises:
    """Tests remote frees between StatsSlabAllocator and SlabAllocator[False].
    """
    var owner_stats = StatsSlabAllocator(UInt16(10))
    var remote_fast = SlabAllocator[False](UInt16(11))

    # Allocate 45 blocks of class 6 (4096B -> 15 blocks/seg => 3 full segments)
    comptime N = 45
    var ptrs = List[MutOpaquePointer[MutUntrackedOrigin]](capacity=N)
    for _ in range(N):
        guard case .some(p) = owner_stats.alloc_bytes(4096) else:
            raise Error("owner_stats.alloc_bytes(4096) failed")
        ptrs.append(p)
    assert_equal(owner_stats.local_allocs(), N)
    assert_equal(owner_stats.local_frees(), 0)

    # All 3 segments should be completely exhausted (free_count == 0).
    var cur = owner_stats._all_segments_head
    var seg_count = 0
    while case .some(seg) = cur:
        assert_equal(seg[].free_count, UInt32(0))
        assert_equal(seg[].count_free(), UInt32(0))
        seg_count += 1
        cur = seg[].next_all_seg
    assert_equal(seg_count, 3)

    # Free first 15 via remote_fast.free, next 15 via remote_fast.free_class,
    # last 15 via static SlabAllocator.free_remote_raw.
    for i in range(15):
        remote_fast.free(ptrs[i])
    for i in range(15, 30):
        remote_fast.free_class(6, ptrs[i])
    for i in range(30, N):
        SlabAllocator.free_remote_raw(ptrs[i])

    assert_equal(remote_fast.remote_frees(), 30)
    assert_equal(remote_fast.local_frees(), 0)

    # Reclaim on owner_stats restores exact free_count == capacity on all segments.
    var reclaimed = owner_stats.reclaim_remote_frees()
    assert_equal(reclaimed, N)
    assert_equal(owner_stats.remote_reclaimed(), N)
    assert_equal(
        owner_stats.local_allocs(),
        owner_stats.local_frees() + owner_stats.remote_reclaimed(),
    )

    cur = owner_stats._all_segments_head
    while case .some(seg) = cur:
        assert_equal(seg[].free_count, seg[].capacity)
        assert_equal(seg[].count_free(), seg[].capacity)
        cur = seg[].next_all_seg
    assert_equal(owner_stats.segment_count(), 3)

    # Reverse direction: owner is SlabAllocator[False], remote is StatsSlabAllocator.
    var owner_fast = SlabAllocator[False](UInt16(12))
    var remote_stats = StatsSlabAllocator(UInt16(13))
    var fast_blks = List[MutOpaquePointer[MutUntrackedOrigin]](capacity=16)
    for _ in range(16):
        guard case .some(fp) = owner_fast.alloc_bytes(128) else:
            raise Error("owner_fast.alloc_bytes(128) failed")
        fast_blks.append(fp)
    var fast_seg = SlabAllocator[False].segment_for_ptr(fast_blks[0])
    assert_equal(owner_fast.local_allocs(), 0)
    assert_equal(fast_seg[].count_free(), fast_seg[].capacity - UInt32(16))

    for i in range(16):
        remote_stats.free(fast_blks[i])
    assert_equal(remote_stats.remote_frees(), 16)
    assert_equal(remote_stats.local_frees(), 0)
    assert_equal(owner_fast.reclaim_remote_frees(), 16)
    assert_equal(owner_fast.remote_reclaimed(), 16)
    assert_equal(fast_seg[].count_free(), fast_seg[].capacity)
    assert_equal(owner_fast.local_allocs(), 0)
    assert_equal(owner_fast.local_frees(), 0)


def test_core_mpsc_channel_generic_slab_both_modes() raises:
    """Verifies CoreMpscChannel.send_slab/try_recv_slab with STATS=False and STATS=True.
    """
    # 1. Same-shard send_slab + try_recv_slab with SlabAllocator[False]
    var fast_slab = SlabAllocator[False](UInt16(20))
    var ch_fast = CoreMpscChannel[SendInt]()
    for i in range(64):
        assert_true(ch_fast.send_slab(fast_slab, SendInt(i)))
    assert_equal(fast_slab.local_allocs(), 0)
    for i in range(64):
        guard case .some(v) = ch_fast.try_recv_slab(fast_slab) else:
            raise Error("ch_fast.try_recv_slab returned None")
        assert_equal(v.value, i)
    assert_true(ch_fast.try_recv_slab(fast_slab) is None)
    assert_equal(fast_slab.local_frees(), 0)
    if case .some(seg) = fast_slab._all_segments_head:
        assert_equal(seg[].count_free(), seg[].capacity)
    _ = fast_slab.segment_count()

    # 2. Same-shard send_slab + try_recv_slab with StatsSlabAllocator (inferred & explicit)
    var stats_slab = StatsSlabAllocator(UInt16(21))
    var ch_stats = CoreMpscChannel[SendInt]()
    for i in range(32):
        assert_true(ch_stats.send_slab(stats_slab, SendInt(i)))
    for i in range(32, 64):
        assert_true(ch_stats.send_slab[True](stats_slab, SendInt(i)))
    assert_equal(stats_slab.local_allocs(), 64)
    assert_equal(stats_slab.local_frees(), 0)

    var stats_seg_opt = stats_slab._all_segments_head
    guard case .some(stats_seg) = stats_seg_opt else:
        raise Error("expected stats_slab segment after send_slab")
    assert_equal(stats_seg[].free_count, stats_seg[].capacity - UInt32(64))
    assert_equal(stats_seg[].count_free(), stats_seg[].capacity - UInt32(64))

    for i in range(32):
        guard case .some(v) = ch_stats.try_recv_slab(stats_slab) else:
            raise Error("ch_stats.try_recv_slab returned None")
        assert_equal(v.value, i)
    for i in range(32, 64):
        guard case .some(v) = ch_stats.try_recv_slab[True](stats_slab) else:
            raise Error("ch_stats.try_recv_slab[True] returned None")
        assert_equal(v.value, i)
    assert_true(ch_stats.try_recv_slab(stats_slab) is None)
    assert_equal(stats_seg[].free_count, stats_seg[].capacity)
    assert_equal(stats_seg[].count_free(), stats_seg[].capacity)
    assert_equal(stats_slab.local_allocs(), 64)
    assert_equal(stats_slab.local_frees(), 64)

    # 3. Cross-shard send_slab (StatsSlabAllocator) -> try_recv_slab (SlabAllocator[False])
    #    + try_recv() + __deinit__ drop reclaim.
    var prod_stats = StatsSlabAllocator(UInt16(22))
    var cons_fast = SlabAllocator[False](UInt16(23))
    var ch_cross = CoreMpscChannel[SendInt]()
    for i in range(20):
        assert_true(ch_cross.send_slab(prod_stats, SendInt(100 + i)))
    assert_equal(prod_stats.local_allocs(), 20)

    # Receive 8 via cons_fast (remote free) and 6 via try_recv (free_remote_raw).
    for i in range(8):
        guard case .some(v) = ch_cross.try_recv_slab(cons_fast) else:
            raise Error("ch_cross.try_recv_slab(cons_fast) returned None")
        assert_equal(v.value, 100 + i)
    for i in range(8, 14):
        guard case .some(v) = ch_cross.try_recv() else:
            raise Error("ch_cross.try_recv() returned None")
        assert_equal(v.value, 100 + i)
    assert_equal(cons_fast.remote_frees(), 8)
    # Destroy ch_cross with 6 items still queued -> __deinit__ reclaims them via free_remote_raw.
    _ = ch_cross^

    var reclaimed = prod_stats.reclaim_remote_frees()
    assert_equal(reclaimed, 20)
    assert_equal(prod_stats.remote_reclaimed(), 20)
    assert_equal(
        prod_stats.local_allocs(),
        prod_stats.local_frees() + prod_stats.remote_reclaimed(),
    )
    if case .some(pseg) = prod_stats._all_segments_head:
        assert_equal(pseg[].free_count, pseg[].capacity)
        assert_equal(pseg[].count_free(), pseg[].capacity)
    _ = prod_stats.segment_count()


def test_hot_alloc_free_zero_heap_allocs_via_alloc_spy() raises:
    """Verifies alloc_spy == 0 across hot alloc/free & MPSC slab loops in both modes.
    """
    var fast_slab = SlabAllocator[False](UInt16(30))
    var stats_slab = StatsSlabAllocator(UInt16(31))
    var ch = CoreMpscChannel[SendInt]()

    # Warm up class 0 (64B) and class 2 (256B) segments outside alloc_spy window.
    if case .some(p) = fast_slab.alloc_class(0):
        fast_slab.free_class(0, p)
    if case .some(p) = fast_slab.alloc_class(2):
        fast_slab.free_class(2, p)
    if case .some(p) = stats_slab.alloc_class(0):
        stats_slab.free_class(0, p)
    if case .some(p) = stats_slab.alloc_class(2):
        stats_slab.free_class(2, p)

    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()

    comptime ITERS = 4096
    var acc: UInt64 = 0
    var ops = 0

    for i in range(ITERS):
        # Fast slab hot loop: alloc_class/free_class, alloc_bytes/free, alloc[T]/free_typed
        if case .some(p0) = fast_slab.alloc_class(0):
            acc += UInt64(Int(p0))
            ops += 1
            fast_slab.free_class(0, p0)
        if case .some(p1) = fast_slab.alloc_bytes(64):
            acc += UInt64(Int(p1))
            ops += 1
            fast_slab.free(p1)
        if case .some(pt) = fast_slab.alloc[UInt64]():
            pt[] = UInt64(i)
            acc += pt[]
            ops += 1
            fast_slab.free_typed(pt)

        # Stats slab hot loop: exact same operations with STATS=True
        if case .some(sp0) = stats_slab.alloc_class(0):
            acc += UInt64(Int(sp0))
            ops += 1
            stats_slab.free_class(0, sp0)
        if case .some(sp1) = stats_slab.alloc_bytes(64):
            acc += UInt64(Int(sp1))
            ops += 1
            stats_slab.free(sp1)
        if case .some(spt) = stats_slab.alloc[UInt64]():
            spt[] = UInt64(i)
            acc += spt[]
            ops += 1
            stats_slab.free_typed(spt)

        # CoreMpscChannel hot slab send/recv in both modes
        _ = ch.send_slab(fast_slab, SendInt(i))
        if case .some(v0) = ch.try_recv_slab(fast_slab):
            acc += UInt64(v0.value)
            ops += 1
        _ = ch.send_slab(stats_slab, SendInt(i))
        if case .some(v1) = ch.try_recv_slab(stats_slab):
            acc += UInt64(v1.value)
            ops += 1

    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        assert_equal(
            allocs,
            UInt64(0),
            String(t"SlabAllocator hot loop performed {allocs} heap allocs!"),
        )

    # Confirm exact accounting on stats_slab and zero stats mutations on fast_slab.
    assert_equal(ops, ITERS * 8)
    assert_true(acc != UInt64(0))
    assert_equal(fast_slab.local_allocs(), 0)
    assert_equal(fast_slab.local_frees(), 0)
    # Warmup (2 allocs/frees) + ITERS * 4 allocs/frees
    assert_equal(stats_slab.local_allocs(), 2 + ITERS * 4)
    assert_equal(stats_slab.local_frees(), 2 + ITERS * 4)
    var cur = stats_slab._all_segments_head
    while case .some(seg) = cur:
        assert_equal(seg[].free_count, seg[].capacity)
        assert_equal(seg[].count_free(), seg[].capacity)
        cur = seg[].next_all_seg
    _ = stats_slab.segment_count()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
