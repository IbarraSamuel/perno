from std.atomic import Atomic, Ordering
from std.memory import (
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys.info import CompilationTarget, align_of, size_of
from std.testing import assert_equal, assert_false, assert_true, TestSuite
from std.time import sleep

from perno.core.duration import Duration
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.mem.arena import (
    CancelQuarantine,
    HUGE_CHUNK_SIZE,
    HugeArena,
    SEGMENT_64K_SIZE,
)
from perno.mem.clock import (
    CalibratedClock,
    SystemTime,
    WallClock,
    verify_clock_abi,
)
from perno.mem.slab import (
    ENABLE_SLAB_STATS,
    SLAB_NUM_CLASSES,
    SLAB_SEGMENT_MASK,
    SegmentHeader,
    SlabAllocator,
    verify_slab_abi,
)
from perno.mem.wheel import (
    MAX_WHEEL_TICK,
    OVERFLOW_SPAN_TICKS,
    TICK_NS,
    TICK_SHIFT,
    TimingWheel,
)
from perno.sys.arch import cpu_relax, read_cntfrq_hz, read_raw_counter
from perno.sys.linux_uring import IORING_CQE_F_MORE, IORING_CQE_F_NOTIF
from perno.sys.posix import CLOCK_UPTIME_RAW, clock_gettime_nsec_np
from perno.sys.thread import Thread


def _noop_push_lifo(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    pass


def _noop_push_fifo(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    pass


def _noop_sched_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
    delay_ns: UInt64,
):
    pass


def _noop_cancel_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
):
    pass


def _quarantine_cleanup(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ctx: MutOpaquePointer[MutUntrackedOrigin],
):
    var counter = ctx.unsafe_bitcast[Int]()
    counter[] += 1


def _wheel_fire_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    guard case .some(sp) = worker.shard_ptr else:
        return
    var hits = sp.unsafe_bitcast[Int]()
    hits[unsafe_offset=Int(op[].user_tag)] += 1


def _init_hdr() -> IntrusiveOpHeader:
    return IntrusiveOpHeader()


def _init_timer_node() -> TimerNode:
    return TimerNode()


def _init_slab0() -> SlabAllocator[]:
    return SlabAllocator(UInt16(0))


def test_huge_arena_alignment_and_quarantine() raises:
    var arena = HugeArena()

    var c1_opt = arena.alloc_aligned_chunk(HUGE_CHUNK_SIZE, HUGE_CHUNK_SIZE)
    var c2_opt = arena.alloc_aligned_chunk(HUGE_CHUNK_SIZE, HUGE_CHUNK_SIZE)
    guard case .some(c1) = c1_opt else:
        raise Error("HugeArena failed to allocate first 2 MiB chunk")
    guard case .some(c2) = c2_opt else:
        raise Error("HugeArena failed to allocate second 2 MiB chunk")

    var a1 = UInt(Int(c1))
    var a2 = UInt(Int(c2))
    assert_true(a1 != 0 and a2 != 0)
    assert_equal(a1 & UInt(2 * 1024 * 1024 - 1), UInt(0))
    assert_equal(a2 & UInt(2 * 1024 * 1024 - 1), UInt(0))
    assert_true(a1 != a2)
    assert_equal(arena.chunk_count(), 2)

    # Verify read/write access across first and last byte of 2 MiB chunk
    var b1 = c1.unsafe_bitcast[UInt8]()
    b1[unsafe_offset=0] = UInt8(0xAA)
    b1[unsafe_offset=2 * 1024 * 1024 - 1] = UInt8(0x55)
    assert_equal(b1[unsafe_offset=0], UInt8(0xAA))
    assert_equal(b1[unsafe_offset=2 * 1024 * 1024 - 1], UInt8(0x55))

    var s1_opt = arena.alloc_segment_64k()
    var s2_opt = arena.alloc_segment_64k()
    guard case .some(s1) = s1_opt else:
        raise Error("HugeArena failed to allocate first 64 KiB segment")
    guard case .some(s2) = s2_opt else:
        raise Error("HugeArena failed to allocate second 64 KiB segment")

    assert_equal(UInt(Int(s1)) & UInt(65535), UInt(0))
    assert_equal(UInt(Int(s2)) & UInt(65535), UInt(0))
    assert_true(UInt(Int(s1)) != UInt(Int(s2)))

    # Verify CancelQuarantine lifecycle
    var quarantine = CancelQuarantine()
    assert_true(quarantine.is_empty())

    var op_alloc = alloc(Layout[IntrusiveOpHeader](length=2))
    var op_ptr0 = op_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var op_ptr1 = op_ptr0.unsafe_offset(1)
    op_ptr0.unsafe_write(init_with=_init_hdr)
    op_ptr1.unsafe_write(init_with=_init_hdr)
    var cleaned = 0
    var cleaned_ptr = MutOpaquePointer[MutUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=cleaned))
    )

    try:
        quarantine.push(op_ptr0, _quarantine_cleanup, cleaned_ptr)
        quarantine.push(op_ptr1, _quarantine_cleanup, cleaned_ptr)
        assert_false(quarantine.is_empty())
        assert_equal(quarantine.len(), 2)

        # Before state == DONE, reap leaves them quarantined
        assert_equal(quarantine.reap(), 0)
        assert_equal(cleaned, 0)
        assert_false(quarantine.is_empty())

        op_ptr0[].state = OpStateCode.DONE
        assert_equal(quarantine.reap(), 1)
        assert_equal(cleaned, 1)
        assert_false(quarantine.is_empty())

        op_ptr1[].state = OpStateCode.DONE
        assert_equal(quarantine.reap(), 1)
        assert_equal(cleaned, 2)
        assert_true(quarantine.is_empty())

        # BL-05 regression: DONE with IORING_CQE_F_MORE set must NOT be reaped prematurely
        op_ptr0[].state = OpStateCode.DONE
        op_ptr0[].flags = IORING_CQE_F_MORE
        quarantine.push(op_ptr0, _quarantine_cleanup, cleaned_ptr)
        assert_equal(quarantine.reap(), 0)
        assert_equal(cleaned, 2)
        assert_equal(quarantine.len(), 1)

        op_ptr0[].flags = IORING_CQE_F_NOTIF
        assert_equal(quarantine.reap(), 1)
        assert_equal(cleaned, 3)
        assert_true(quarantine.is_empty())
    finally:
        dealloc(op_alloc^)


def test_slab_all_size_classes_bitmask_and_growth() raises:
    verify_slab_abi()
    var slab = SlabAllocator(UInt16(0))
    var classes: List[Int] = [64, 128, 256, 512, 1024, 2048, 4096]
    # Allocate enough per class to force >= 2 64KB segments per class
    var counts: List[Int] = [1200, 600, 300, 150, 80, 40, 24]

    for cls_idx in range(len(classes)):
        var sz = classes[cls_idx]
        var n = counts[cls_idx]
        var ptrs = List[UInt](capacity=n)

        for i in range(n):
            var p_opt = slab.alloc_bytes(sz)
            guard case .some(p) = p_opt else:
                raise Error(String(t"slab.alloc_bytes({sz}) returned None"))
            var addr = UInt(Int(p))
            assert_true(addr != 0)

            # Verify 64KB segment bitmask resolves SegmentHeader
            var seg_addr = addr & ~UInt(65535)
            assert_equal(seg_addr, addr & SLAB_SEGMENT_MASK)
            var hdr = MutPointer[SegmentHeader, MutUntrackedOrigin](
                unsafe_from_address=Int(seg_addr)
            )
            assert_equal(hdr[].owner_shard_id, UInt16(0))
            assert_equal(Int(hdr[].size_class), cls_idx)

            # Write pattern to first & last byte of block
            var bp = p.unsafe_bitcast[UInt8]()
            bp[unsafe_offset=0] = UInt8(i & 0xFF)
            bp[unsafe_offset=sz - 1] = UInt8((i ^ 0x5A) & 0xFF)
            ptrs.append(addr)

        # Verify distinctness and no overwrite
        for i in range(n):
            var bp = MutPointer[UInt8, MutUntrackedOrigin](
                unsafe_from_address=Int(ptrs[i])
            )
            assert_equal(bp[unsafe_offset=0], UInt8(i & 0xFF))
            assert_equal(bp[unsafe_offset=sz - 1], UInt8((i ^ 0x5A) & 0xFF))
            slab.free(bp.unsafe_bitcast[NoneType]())

        # Reallocate and verify local freelist reuse without leaking
        for _ in range(n):
            var p2_opt = slab.alloc_bytes(sz)
            guard case .some(p2) = p2_opt else:
                raise Error("slab reallocation failed")
            assert_true(UInt(Int(p2)) != 0)
            slab.free(p2)

    assert_true(slab.segment_count() >= 14)
    assert_equal(slab.local_allocs(), slab.local_frees())


struct _RemoteFreeWorkerArgs(Movable):
    var remote_slab: MutPointer[SlabAllocator[], MutUntrackedOrigin]
    var ptrs: MutPointer[UInt, MutUntrackedOrigin]
    var count: Int
    var start_barrier: MutPointer[Atomic[UInt32], MutUntrackedOrigin]

    def __init__(
        out self,
        remote_slab: MutPointer[SlabAllocator[], MutUntrackedOrigin],
        ptrs: MutPointer[UInt, MutUntrackedOrigin],
        count: Int,
        start_barrier: MutPointer[Atomic[UInt32], MutUntrackedOrigin],
    ):
        self.remote_slab = remote_slab
        self.ptrs = ptrs
        self.count = count
        self.start_barrier = start_barrier


def _remote_free_thread_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var args = arg.unsafe_bitcast[_RemoteFreeWorkerArgs]()
    _ = (
        args[]
        .start_barrier[]
        .fetch_add[ordering=Ordering.acquire_release](UInt32(1))
    )
    while args[].start_barrier[].load[ordering=Ordering.acquire]() != UInt32(3):
        cpu_relax()

    for i in range(args[].count):
        var p = MutOpaquePointer[MutUntrackedOrigin](
            unsafe_from_address=Int(args[].ptrs[unsafe_offset=i])
        )
        args[].remote_slab[].free(p)
    return arg


def test_slab_cross_shard_remote_free_mpsc() raises:
    var slab0_alloc = alloc(Layout[SlabAllocator[]](length=1))
    var slab0_ptr = slab0_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    slab0_ptr.unsafe_write(init_with=_init_slab0)

    var slab1 = SlabAllocator(UInt16(1))
    var slab2 = SlabAllocator(UInt16(2))
    var slab3 = SlabAllocator(UInt16(3))

    comptime NUM_THREADS = 3
    comptime PER_THREAD = 500
    comptime TOTAL = NUM_THREADS * PER_THREAD

    var ptrs_alloc = alloc(Layout[UInt](length=TOTAL))
    var ptrs_ptr = ptrs_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    try:
        for i in range(TOTAL):
            var sz = 64 << (i % 5)  # 64, 128, 256, 512, 1024
            var p_opt = slab0_ptr[].alloc_bytes(sz)
            guard case .some(p) = p_opt else:
                raise Error("slab0 alloc_bytes failed")
            ptrs_ptr[unsafe_offset=i] = UInt(Int(p))

        var barrier = Atomic[UInt32](0)
        var barrier_ptr = Pointer(to=barrier).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        var a0 = _RemoteFreeWorkerArgs(
            Pointer(to=slab1).unsafe_origin_cast[MutUntrackedOrigin](),
            ptrs_ptr,
            PER_THREAD,
            barrier_ptr,
        )
        var a1 = _RemoteFreeWorkerArgs(
            Pointer(to=slab2).unsafe_origin_cast[MutUntrackedOrigin](),
            ptrs_ptr.unsafe_offset(PER_THREAD),
            PER_THREAD,
            barrier_ptr,
        )
        var a2 = _RemoteFreeWorkerArgs(
            Pointer(to=slab3).unsafe_origin_cast[MutUntrackedOrigin](),
            ptrs_ptr.unsafe_offset(2 * PER_THREAD),
            PER_THREAD,
            barrier_ptr,
        )

        var t0 = Thread.spawn(
            _remote_free_thread_entry,
            Pointer(to=a0)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var t1 = Thread.spawn(
            _remote_free_thread_entry,
            Pointer(to=a1)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var t2 = Thread.spawn(
            _remote_free_thread_entry,
            Pointer(to=a2)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )

        # Concurrently reclaim remote frees on shard 0 while remote shards push
        while slab0_ptr[].remote_reclaimed() < TOTAL:
            _ = slab0_ptr[].reclaim_remote_frees()
            cpu_relax()

        _ = t0.join()
        _ = t1.join()
        _ = t2.join()
        _ = a0
        _ = a1
        _ = a2
        _ = barrier
        _ = slab0_ptr[].reclaim_remote_frees()

        assert_equal(slab0_ptr[].remote_reclaimed(), TOTAL)
        assert_equal(slab1.remote_frees(), PER_THREAD)
        assert_equal(slab2.remote_frees(), PER_THREAD)
        assert_equal(slab3.remote_frees(), PER_THREAD)
        comptime if ENABLE_SLAB_STATS:
            assert_equal(slab0_ptr[].local_allocs(), TOTAL)

        # Ensure blocks can all be cleanly reallocated after remote free
        for i in range(TOTAL):
            var sz = 64 << (i % 5)
            var p_opt = slab0_ptr[].alloc_bytes(sz)
            guard case .some(p) = p_opt else:
                raise Error("slab0 reallocation after remote free failed")
            assert_true(UInt(Int(p)) != 0)
            slab0_ptr[].free(p)
        comptime if ENABLE_SLAB_STATS:
            assert_equal(
                slab0_ptr[].local_allocs(),
                slab0_ptr[].local_frees() + slab0_ptr[].remote_reclaimed(),
            )
    finally:
        slab0_ptr.unsafe_deinit_pointee()
        dealloc(slab0_alloc^)
        dealloc(ptrs_alloc^)


def test_calibrated_clock_accuracy_and_uint128() raises:
    comptime _clock_shift = CalibratedClock.shift
    comptime assert _clock_shift == UInt8(32)
    var clk = CalibratedClock()
    assert_true(clk.mult > 0)
    assert_equal(clk.shift, UInt8(32))

    var prev = clk.now_ns()
    for _ in range(50_000):
        var cur = clk.now_ns()
        assert_true(cur >= prev)
        prev = cur

    comptime if CompilationTarget.is_macos():
        var ref0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        var c0 = clk.now_ns()
        sleep(0.015)
        var ref1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        var c1 = clk.now_ns()
        var ref_dt = ref1 - ref0
        var clk_dt = c1 - c0
        var diff = clk_dt - ref_dt if clk_dt >= ref_dt else ref_dt - clk_dt
        assert_true(diff <= (ref_dt // 20) + 2_000_000)

    # Verify repeated CalibratedClock() construction is O(1) cached (zero 2 ms x86 spin).
    var t_cached = clk.now_ns()
    for _ in range(100):
        var c_next = CalibratedClock()
        assert_equal(c_next.mult, clk.mult)
        assert_equal(c_next.freq_hz, clk.freq_hz)
    var cached_ms = (clk.now_ns() - t_cached) // UInt64(1_000_000)
    assert_true(
        cached_ms < UInt64(20),
        String(t"100x CalibratedClock() took {cached_ms} ms (expected cached)"),
    )

    var freq = clk.freq_hz if clk.freq_hz > 0 else read_cntfrq_hz()
    var base_freq = freq if freq > 0 else UInt64(24_000_000)
    var one_hour = UInt64(3600) * base_freq
    var ns_1h = clk.raw_to_ns(one_hour)
    assert_true(
        ns_1h > UInt64(3_000_000_000_000) and ns_1h < UInt64(4_200_000_000_000)
    )
    var ns_100h = clk.raw_to_ns(one_hour * UInt64(100))
    assert_true(ns_100h > ns_1h * UInt64(99) and ns_100h < ns_1h * UInt64(101))
    var ns_2_48 = clk.raw_to_ns(UInt64(1) << 48)
    var expected_2_48 = UInt64(
        ((UInt128(1) << UInt128(48)) * UInt128(1_000_000_000))
        // UInt128(base_freq)
    )
    assert_true(
        ns_2_48 > (expected_2_48 // UInt64(10)) * UInt64(9)
        and ns_2_48 < (expected_2_48 // UInt64(10)) * UInt64(11)
    )
    assert_true(read_raw_counter() >= 0)


def test_timing_wheel_all_levels_edges_and_cancel() raises:
    assert_equal(TICK_SHIFT, UInt64(18))
    assert_equal(TICK_NS, UInt64(1) << UInt64(18))

    var now: UInt64 = 10_000_000
    var wheel = TimingWheel(now)
    assert_true(wheel.next_deadline_ns(now) is None)

    comptime NUM_TIMERS = 10
    var hits_alloc = alloc(Layout[Int](length=NUM_TIMERS))
    var hits_ptr = hits_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    for i in range(NUM_TIMERS):
        hits_ptr[unsafe_offset=i] = 0

    var ops_alloc = alloc(Layout[IntrusiveOpHeader](length=NUM_TIMERS))
    var ops_ptr = ops_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var nodes_alloc = alloc(Layout[TimerNode](length=NUM_TIMERS))
    var nodes_ptr = nodes_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var worker = WorkerHandle(
        shard_ptr=hits_ptr.unsafe_bitcast[NoneType](),
        now_ns_ptr=Pointer(to=now).unsafe_origin_cast[MutUntrackedOrigin](),
        shard_id=UInt16(0),
        inline_depth=UInt8(0),
        in_block_on=False,
        push_lifo_fn=_noop_push_lifo,
        push_fifo_fn=_noop_push_fifo,
        schedule_timer_fn=_noop_sched_timer,
        cancel_timer_fn=_noop_cancel_timer,
    )

    try:
        # Delays spanning:
        # 0: 0 ns (edge immediate)
        # 1: Level 0 tick 1
        # 2: Level 0 edge tick 63
        # 3: Level 1 tick 64 (cascade boundary)
        # 4: Level 1 edge tick 4095
        # 5: Level 2 tick 4096
        # 6: Level 2 edge tick 262143
        # 7: Level 3 tick 262144
        # 8: Overflow (> 16,777,216 ticks)
        # 9: Cancelled timer at Level 0 tick 10
        var delays: List[UInt64] = [
            UInt64(0),
            TICK_NS * UInt64(1),
            TICK_NS * UInt64(63),
            TICK_NS * UInt64(64),
            TICK_NS * UInt64(4095),
            TICK_NS * UInt64(4096),
            TICK_NS * UInt64(262143),
            TICK_NS * UInt64(262144),
            TICK_NS * UInt64(17_000_000),
            TICK_NS * UInt64(10),
        ]

        for i in range(NUM_TIMERS):
            var op_p = ops_ptr.unsafe_offset(i)
            op_p.unsafe_write(init_with=_init_hdr)
            op_p[].complete_fn = _wheel_fire_cb
            op_p[].user_tag = UInt32(i)

            var node_p = nodes_ptr.unsafe_offset(i)
            node_p.unsafe_write(init_with=_init_timer_node)
            wheel.insert(node_p, op_p, delays[i], now)

        # Cancel timer 9 before it expires
        wheel.cancel(nodes_ptr.unsafe_offset(9))
        # Cancel again (idempotent no-op)
        wheel.cancel(nodes_ptr.unsafe_offset(9))

        # Check nearest deadline > 0 (timer 0 is immediate at current tick)
        assert_true(wheel.next_deadline_ns(now) is not None)

        # Advance 1 tick -> timer 0 and timer 1 fire
        now += TICK_NS * UInt64(2)
        _ = wheel.advance(now, worker)
        assert_equal(hits_ptr[unsafe_offset=0], 1)
        assert_equal(hits_ptr[unsafe_offset=1], 1)
        assert_equal(hits_ptr[unsafe_offset=9], 0)

        # Advance past tick 63 and 64
        now += TICK_NS * UInt64(63)
        _ = wheel.advance(now, worker)
        assert_equal(hits_ptr[unsafe_offset=2], 1)
        assert_equal(hits_ptr[unsafe_offset=3], 1)
        assert_equal(hits_ptr[unsafe_offset=9], 0)

        # Advance past Level 1 edge (4095) and Level 2 entry (4096)
        now += TICK_NS * UInt64(4050)
        _ = wheel.advance(now, worker)
        assert_equal(hits_ptr[unsafe_offset=4], 1)
        assert_equal(hits_ptr[unsafe_offset=5], 1)

        # Advance past Level 2 edge (262143) and Level 3 entry (262144)
        now += TICK_NS * UInt64(260_000)
        _ = wheel.advance(now, worker)
        assert_equal(hits_ptr[unsafe_offset=6], 1)
        assert_equal(hits_ptr[unsafe_offset=7], 1)
        assert_equal(hits_ptr[unsafe_offset=8], 0)

        # Advance past overflow timer (17,000,000 ticks)
        now += TICK_NS * UInt64(17_000_000)
        _ = wheel.advance(now, worker)
        assert_equal(hits_ptr[unsafe_offset=8], 1)
        assert_equal(hits_ptr[unsafe_offset=9], 0)
        assert_true(wheel.next_deadline_ns(now) is None)
    finally:
        dealloc(hits_alloc^)
        dealloc(ops_alloc^)
        dealloc(nodes_alloc^)


struct _Slot0CancelCtx(not Movable):
    var wheel_ptr: MutPointer[TimingWheel, MutUntrackedOrigin]
    var sibling_node: MutPointer[TimerNode, MutUntrackedOrigin]
    var sibling_op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    var first_fired: Int
    var sibling_fired: Int
    var third_fired: Int

    def __init__(
        out self,
        wheel_ptr: MutPointer[TimingWheel, MutUntrackedOrigin],
        sibling_node: MutPointer[TimerNode, MutUntrackedOrigin],
        sibling_op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ):
        self.wheel_ptr = wheel_ptr
        self.sibling_node = sibling_node
        self.sibling_op = sibling_op
        self.first_fired = 0
        self.sibling_fired = 0
        self.third_fired = 0


def _ctx_cancel_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
):
    var ctx = shard.unsafe_bitcast[_Slot0CancelCtx]()
    ctx[].wheel_ptr[].cancel(node)


def _slot0_canceller_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    guard case .some(sp) = worker.shard_ptr else:
        return
    var ctx = sp.unsafe_bitcast[_Slot0CancelCtx]()
    ctx[].first_fired += 1
    # Cancel sibling in the exact same slot0 bucket during TimingWheel.advance
    worker.cancel_timer(ctx[].sibling_node)
    # Poison sibling op callback & user_tag to catch any UAF / stale traversal
    ctx[].sibling_op[].complete_fn = _slot0_poison_cb
    ctx[].sibling_op[].user_tag = UInt32(0xDEAD)


def _slot0_sibling_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    guard case .some(sp) = worker.shard_ptr else:
        return
    var ctx = sp.unsafe_bitcast[_Slot0CancelCtx]()
    ctx[].sibling_fired += 1


def _slot0_third_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    guard case .some(sp) = worker.shard_ptr else:
        return
    var ctx = sp.unsafe_bitcast[_Slot0CancelCtx]()
    ctx[].third_fired += 1


def _slot0_poison_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    # Should never execute after sibling cancellation
    guard case .some(sp) = worker.shard_ptr else:
        return
    var ctx = sp.unsafe_bitcast[_Slot0CancelCtx]()
    ctx[].sibling_fired += 1000


def test_timing_wheel_slot0_callback_cancels_sibling() raises:
    var now: UInt64 = 100 * TICK_NS
    var wheel_alloc = alloc(Layout[TimingWheel](length=1))
    var wheel_ptr = wheel_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    def _init_wheel() {imm now} -> TimingWheel:
        return TimingWheel(now)

    wheel_ptr.unsafe_write(init_with=_init_wheel)

    # Case A: 2 timers in the same slot0 bucket; head fires and cancels sibling
    var ops_alloc = alloc(Layout[IntrusiveOpHeader](length=3))
    var ops_ptr = ops_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var nodes_alloc = alloc(Layout[TimerNode](length=3))
    var nodes_ptr = nodes_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    try:
        for i in range(3):
            ops_ptr.unsafe_offset(i).unsafe_write(init_with=_init_hdr)
            nodes_ptr.unsafe_offset(i).unsafe_write(init_with=_init_timer_node)

        var op0 = ops_ptr.unsafe_offset(0)
        var op1 = ops_ptr.unsafe_offset(1)
        var op2 = ops_ptr.unsafe_offset(2)
        var n0 = nodes_ptr.unsafe_offset(0)
        var n1 = nodes_ptr.unsafe_offset(1)
        var n2 = nodes_ptr.unsafe_offset(2)

        var ctx = _Slot0CancelCtx(wheel_ptr, n1, op1)
        var ctx_ptr = Pointer(to=ctx).unsafe_origin_cast[MutUntrackedOrigin]()
        var worker = WorkerHandle(
            shard_ptr=ctx_ptr.unsafe_bitcast[NoneType](),
            now_ns_ptr=Pointer(to=now).unsafe_origin_cast[MutUntrackedOrigin](),
            shard_id=UInt16(0),
            inline_depth=UInt8(0),
            in_block_on=False,
            push_lifo_fn=_noop_push_lifo,
            push_fifo_fn=_noop_push_fifo,
            schedule_timer_fn=_noop_sched_timer,
            cancel_timer_fn=_ctx_cancel_timer,
        )

        # Insert sibling (n1) first, then canceller (n0) so n0 is bucket head
        op1[].complete_fn = _slot0_sibling_cb
        op0[].complete_fn = _slot0_canceller_cb
        wheel_ptr[].insert(n1, op1, TICK_NS * UInt64(3), now)
        wheel_ptr[].insert(n0, op0, TICK_NS * UInt64(3), now)
        assert_equal(wheel_ptr[].active_count(), 2)

        now += TICK_NS * UInt64(4)
        var fired_a = wheel_ptr[].advance(now, worker)
        assert_equal(fired_a, 1)
        assert_equal(wheel_ptr[].active_count(), 0)
        assert_true(wheel_ptr[].is_empty())
        assert_true(wheel_ptr[].next_deadline_ns(now) is None)
        assert_equal(ctx_ptr[].first_fired, 1)
        assert_equal(ctx_ptr[].sibling_fired, 0)
        assert_false(n0[].active)
        assert_false(n1[].active)

        # Idempotent cancel after callback cancellation (no double-decrement)
        wheel_ptr[].cancel(n1)
        assert_equal(wheel_ptr[].active_count(), 0)

        # Case B: 3 timers in the same slot0 bucket; head cancels middle sibling,
        # tail sibling must still fire cleanly.
        ctx_ptr[].first_fired = 0
        ctx_ptr[].sibling_fired = 0
        ctx_ptr[].third_fired = 0
        op0[].reset()
        op1[].reset()
        op2[].reset()
        n0[].reset()
        n1[].reset()
        n2[].reset()
        op2[].complete_fn = _slot0_third_cb
        op1[].complete_fn = _slot0_sibling_cb
        op0[].complete_fn = _slot0_canceller_cb

        wheel_ptr[].insert(n2, op2, TICK_NS * UInt64(5), now)
        wheel_ptr[].insert(n1, op1, TICK_NS * UInt64(5), now)
        wheel_ptr[].insert(n0, op0, TICK_NS * UInt64(5), now)
        assert_equal(wheel_ptr[].active_count(), 3)

        now += TICK_NS * UInt64(6)
        var fired_b = wheel_ptr[].advance(now, worker)
        assert_equal(fired_b, 2)
        assert_equal(wheel_ptr[].active_count(), 0)
        assert_true(wheel_ptr[].is_empty())
        assert_equal(ctx_ptr[].first_fired, 1)
        assert_equal(ctx_ptr[].sibling_fired, 0)
        assert_equal(ctx_ptr[].third_fired, 1)
        assert_false(n0[].active)
        assert_false(n1[].active)
        assert_false(n2[].active)
        _ = ctx
    finally:
        wheel_ptr.unsafe_deinit_pointee()
        dealloc(wheel_alloc^)
        dealloc(ops_alloc^)
        dealloc(nodes_alloc^)


struct _ReinsertZeroCtx(not Movable):
    var wheel_ptr: MutPointer[TimingWheel, MutUntrackedOrigin]
    var node_ptr: MutPointer[TimerNode, MutUntrackedOrigin]
    var hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    var now_ns: UInt64
    var fires: Int
    var limit: Int

    def __init__(
        out self,
        wheel_ptr: MutPointer[TimingWheel, MutUntrackedOrigin],
        node_ptr: MutPointer[TimerNode, MutUntrackedOrigin],
        hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        now_ns: UInt64,
        limit: Int,
    ):
        self.wheel_ptr = wheel_ptr
        self.node_ptr = node_ptr
        self.hdr_ptr = hdr_ptr
        self.now_ns = now_ns
        self.fires = 0
        self.limit = limit


def _reinsert_zero_timer_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    guard case .some(sp) = worker.shard_ptr else:
        return
    var ctx = sp.unsafe_bitcast[_ReinsertZeroCtx]()
    ctx[].fires += 1
    if ctx[].fires < ctx[].limit:
        ctx[].wheel_ptr[].insert(
            ctx[].node_ptr, ctx[].hdr_ptr, UInt64(0), ctx[].now_ns
        )


def test_huge_arena_invalid_size_and_align_bl21() raises:
    """BL-21 regression: invalid size/align returns None without mapping."""
    var arena = HugeArena()
    assert_true(arena.alloc_aligned_chunk(0, 65536) is None)
    assert_true(arena.alloc_aligned_chunk(-4096, 65536) is None)
    assert_true(arena.alloc_aligned_chunk(4096, 0) is None)
    assert_true(arena.alloc_aligned_chunk(4096, -4096) is None)
    assert_true(arena.alloc_aligned_chunk(4096, 3000) is None)
    assert_equal(arena.chunk_count(), 0)
    assert_equal(arena.total_mapped_bytes(), 0)


def test_slab_free_count_and_remote_raw_bl24_bl33() raises:
    """BL-24 & BL-33 regression: SegmentHeader free accounting & free_remote_raw.
    """
    var slab = SlabAllocator(UInt16(0))
    var ptrs = List[MutOpaquePointer[MutUntrackedOrigin]](capacity=45)
    for _ in range(45):
        var p_opt = slab.alloc_bytes(4096)
        guard case .some(p) = p_opt else:
            raise Error("slab.alloc_bytes(4096) failed")
        ptrs.append(p)

    var seg0 = SlabAllocator.segment_for_ptr(ptrs[0])
    assert_equal(seg0[].count_free(), UInt32(0))
    assert_true(seg0[].free_count <= seg0[].capacity)
    comptime if ENABLE_SLAB_STATS:
        assert_equal(seg0[].free_count, UInt32(0))

    # Return all 45 blocks via static SlabAllocator.free_remote_raw (no remote SlabAllocator)
    for i in range(len(ptrs)):
        SlabAllocator.free_remote_raw(ptrs[i])
    var reclaimed = slab.reclaim_remote_frees()
    assert_equal(reclaimed, 45)
    assert_equal(seg0[].count_free(), seg0[].capacity)
    assert_true(seg0[].free_count <= seg0[].capacity)
    comptime if ENABLE_SLAB_STATS:
        assert_equal(seg0[].free_count, seg0[].capacity)
    assert_equal(slab.remote_reclaimed(), 45)


def test_calibrated_clock_ns_to_raw_saturating_bl34() raises:
    """BL-34 regression: CalibratedClock.ns_to_raw saturates to UInt64.max on >1 GHz clocks.
    """
    var clk = CalibratedClock()
    clk.freq_hz = UInt64(3_000_000_000)
    clk.mult = UInt64(
        (UInt128(1_000_000_000) << UInt128(32)) // UInt128(3_000_000_000)
    )
    assert_equal(clk.ns_to_raw(UInt64(10_000_000_000_000_000_000)), UInt64.max)
    assert_equal(clk.ns_to_raw(UInt64.max), UInt64.max)
    var one_sec_raw = clk.ns_to_raw(UInt64(1_000_000_000))
    assert_true(
        one_sec_raw >= UInt64(2_999_999_000)
        and one_sec_raw <= UInt64(3_000_001_000)
    )
    clk.mult = UInt64(0)
    assert_equal(clk.ns_to_raw(UInt64(1_000)), UInt64(0))


def test_timing_wheel_overflow_delay0_reinsert_and_1day_jump_bl19() raises:
    """BL-19 regression: UInt128 saturation, delay=0 after advance, bounded reinsert, O(1) 1-day jump.
    """
    var now_ns: UInt64 = UInt64(1000) * TICK_NS
    var wheel = TimingWheel(now_ns)
    var hits = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))
    wh.shard_ptr = (
        Pointer(to=hits)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    # 1. Empty advance keeps current_tick == now_ns >> TICK_SHIFT; delay_ns=0 fires at same now_ns
    _ = wheel.advance(now_ns, wh)
    assert_equal(wheel.current_tick, now_ns >> TICK_SHIFT)

    var hdr0 = IntrusiveOpHeader()
    hdr0.complete_fn = _wheel_fire_cb
    hdr0.user_tag = UInt32(0)
    var tn0 = TimerNode()
    wheel.insert(
        Pointer(to=tn0).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=hdr0).unsafe_origin_cast[MutUntrackedOrigin](),
        UInt64(0),
        now_ns,
    )
    assert_equal(wheel.advance(now_ns, wh), 1)
    assert_equal(hits, 1)
    assert_true(wheel.is_empty())
    assert_false(tn0.active)
    _ = hdr0.res

    # 2. UInt64.max and UInt64.max - 100 saturate to MAX_WHEEL_TICK and never fire early
    var hdr_max = IntrusiveOpHeader()
    hdr_max.complete_fn = _wheel_fire_cb
    hdr_max.user_tag = UInt32(0)
    var tn_max = TimerNode()
    wheel.insert(
        Pointer(to=tn_max).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=hdr_max).unsafe_origin_cast[MutUntrackedOrigin](),
        UInt64.max,
        now_ns,
    )
    assert_equal(tn_max.deadline_tick, MAX_WHEEL_TICK)
    assert_equal(wheel.advance(now_ns + TICK_NS * UInt64(2), wh), 0)
    wheel.cancel(Pointer(to=tn_max).unsafe_origin_cast[MutUntrackedOrigin]())
    assert_false(tn_max.active)
    _ = hdr_max.res

    # 3. Re-inserting delay=0 inside callback fires ONCE per advance(), never loops unboundedly
    var wheel_r_alloc = alloc(Layout[TimingWheel](length=1))
    var wheel_r_ptr = wheel_r_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var start_r = UInt64(0)

    def _mk_wheel_r() {imm start_r} -> TimingWheel:
        return TimingWheel(start_r)

    wheel_r_ptr.unsafe_write(init_with=_mk_wheel_r)
    try:
        var hdr_r = IntrusiveOpHeader()
        hdr_r.complete_fn = _reinsert_zero_timer_cb
        var tn_r = TimerNode()
        var target_r = TICK_NS * UInt64(5)
        var ctx = _ReinsertZeroCtx(
            wheel_r_ptr,
            Pointer(to=tn_r).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=hdr_r).unsafe_origin_cast[MutUntrackedOrigin](),
            target_r,
            100,
        )
        var wh_r = WorkerHandle.standalone(Pointer(to=target_r))
        wh_r.shard_ptr = (
            Pointer(to=ctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        wheel_r_ptr[].insert(
            Pointer(to=tn_r).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=hdr_r).unsafe_origin_cast[MutUntrackedOrigin](),
            UInt64(0),
            target_r,
        )
        # First advance fires once (NOT 100x), leaving reinserted timer pending for next advance
        assert_equal(wheel_r_ptr[].advance(target_r, wh_r), 1)
        assert_equal(ctx.fires, 1)
        assert_equal(wheel_r_ptr[].active_count(), 1)
        # Next advance at the same timestamp fires it again (never stranded!)
        assert_equal(wheel_r_ptr[].advance(target_r, wh_r), 1)
        assert_equal(ctx.fires, 2)
        wheel_r_ptr[].cancel(
            Pointer(to=tn_r).unsafe_origin_cast[MutUntrackedOrigin]()
        )
        assert_false(tn_r.active)
        _ = hdr_r.res
        _ = target_r
        _ = ctx
    finally:
        wheel_r_ptr.unsafe_deinit_pointee()
        dealloc(wheel_r_alloc^)

    # 4. 1-day jump with 1 distant 2-day timer completes in O(1) (< 5 ms) and fires at 2 days
    var w_jump = TimingWheel(UInt64(0))
    var one_day_ns = UInt64(86400) * UInt64(1_000_000_000)
    var hits_j = 0
    var wh_j = WorkerHandle.standalone(Pointer(to=one_day_ns))
    wh_j.shard_ptr = (
        Pointer(to=hits_j)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var hdr_j = IntrusiveOpHeader()
    hdr_j.complete_fn = _wheel_fire_cb
    hdr_j.user_tag = UInt32(0)
    var tn_j = TimerNode()
    w_jump.insert(
        Pointer(to=tn_j).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=hdr_j).unsafe_origin_cast[MutUntrackedOrigin](),
        one_day_ns * UInt64(2),
        UInt64(0),
    )
    var clk = CalibratedClock()
    var t0 = clk.now_ns()
    assert_equal(w_jump.advance(one_day_ns, wh_j), 0)
    var dt_ms = (clk.now_ns() - t0) // UInt64(1_000_000)
    assert_true(dt_ms < UInt64(5), String(t"1-day jump stalled: {dt_ms} ms"))
    assert_equal(w_jump.active_count(), 1)
    assert_equal(w_jump.advance(one_day_ns * UInt64(2) + TICK_NS, wh_j), 1)
    assert_equal(hits_j, 1)
    assert_true(w_jump.is_empty())
    assert_false(tn_j.active)
    _ = hdr_j.res
    _ = one_day_ns
    _ = hits
    _ = hits_j


struct _R2WheelProbe(not Movable):
    var hdr: IntrusiveOpHeader
    var node: TimerNode
    var wheel_ptr: MutPointer[TimingWheel, MutUntrackedOrigin]
    var action: Int  # 0=count, 1=check_next_deadline, 2=reentrant_advance
    var fires: Int
    var observed_next_ns: Int64
    var reentrant_now_ns: UInt64

    def __init__(
        out self,
        wheel_ptr: MutPointer[TimingWheel, MutUntrackedOrigin],
        action: Int = 0,
    ):
        self.hdr = IntrusiveOpHeader(OpKind.TIMEOUT, _r2_wheel_probe_cb)
        self.node = TimerNode()
        self.wheel_ptr = wheel_ptr
        self.action = action
        self.fires = 0
        self.observed_next_ns = -2
        self.reentrant_now_ns = 0


def _r2_wheel_probe_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    op[].res = res
    op[].state = OpStateCode.DONE
    var p = op.unsafe_bitcast[_R2WheelProbe]()
    p[].fires += 1
    if p[].action == 1:
        var nd = (
            p[]
            .wheel_ptr[]
            .next_deadline_ns(p[].wheel_ptr[].current_tick * TICK_NS)
        )
        if case .some(ns) = nd:
            p[].observed_next_ns = Int64(ns)
        else:
            p[].observed_next_ns = -1
    elif p[].action == 2:
        _ = p[].wheel_ptr[].advance(p[].reentrant_now_ns, worker)


def test_r2_edge11_edge17_wheel_reentrant_advance_and_next_deadline() raises:
    """R2-EDGE-11, R2-EDGE-17, & R2-PERF-08 regressions: _firing_head visibility, re-entrant advance, branchless levels.
    """
    var now: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now))

    # 1. R2-EDGE-17: next_deadline_ns() returns 0 (not None) while sibling timer is pending in _firing_head
    var w1 = TimingWheel(0)
    var w1_ptr = Pointer(to=w1).unsafe_origin_cast[MutUntrackedOrigin]()
    var p_sib = _R2WheelProbe(w1_ptr, 0)
    var p_chk = _R2WheelProbe(w1_ptr, 1)
    var p_sib_ptr = Pointer(to=p_sib).unsafe_origin_cast[MutUntrackedOrigin]()
    var p_chk_ptr = Pointer(to=p_chk).unsafe_origin_cast[MutUntrackedOrigin]()
    w1.insert(
        Pointer(to=p_sib_ptr[].node).unsafe_origin_cast[MutUntrackedOrigin](),
        p_sib_ptr.unsafe_bitcast[IntrusiveOpHeader](),
        TICK_NS,
        0,
    )
    w1.insert(
        Pointer(to=p_chk_ptr[].node).unsafe_origin_cast[MutUntrackedOrigin](),
        p_chk_ptr.unsafe_bitcast[IntrusiveOpHeader](),
        TICK_NS,
        0,
    )
    assert_equal(w1.advance(TICK_NS, wh), 2)
    assert_equal(p_chk_ptr[].observed_next_ns, Int64(0))
    assert_equal(p_sib_ptr[].fires, 1)
    assert_equal(p_chk_ptr[].fires, 1)
    assert_equal(w1.active_count(), 0)
    _ = p_sib.fires
    _ = p_chk.fires

    # 2. R2-EDGE-11: Re-entrant advance() inside callback must NOT clobber _firing_head or move current_tick backwards
    var w2 = TimingWheel(0)
    var w2_ptr = Pointer(to=w2).unsafe_origin_cast[MutUntrackedOrigin]()
    var p_lost = _R2WheelProbe(w2_ptr, 0)
    var p_reent = _R2WheelProbe(w2_ptr, 2)
    p_reent.reentrant_now_ns = 2 * TICK_NS
    var p_later = _R2WheelProbe(w2_ptr, 0)
    var p_lost_ptr = Pointer(to=p_lost).unsafe_origin_cast[MutUntrackedOrigin]()
    var p_reent_ptr = Pointer(to=p_reent).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var p_later_ptr = Pointer(to=p_later).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    w2.insert(
        Pointer(to=p_lost_ptr[].node).unsafe_origin_cast[MutUntrackedOrigin](),
        p_lost_ptr.unsafe_bitcast[IntrusiveOpHeader](),
        TICK_NS,
        0,
    )
    w2.insert(
        Pointer(to=p_reent_ptr[].node).unsafe_origin_cast[MutUntrackedOrigin](),
        p_reent_ptr.unsafe_bitcast[IntrusiveOpHeader](),
        TICK_NS,
        0,
    )
    w2.insert(
        Pointer(to=p_later_ptr[].node).unsafe_origin_cast[MutUntrackedOrigin](),
        p_later_ptr.unsafe_bitcast[IntrusiveOpHeader](),
        2 * TICK_NS,
        0,
    )
    _ = w2.advance(TICK_NS, wh)
    assert_equal(p_reent_ptr[].fires, 1)
    assert_equal(p_lost_ptr[].fires, 1)
    assert_equal(p_later_ptr[].fires, 1)
    assert_equal(w2.active_count(), 0)
    assert_false(p_lost_ptr[].node.active)
    assert_equal(w2.current_tick, UInt64(2))
    _ = p_lost.fires
    _ = p_reent.fires
    _ = p_later.fires

    # 3. R2-PERF-08: Verify exact branchless level assignment at all boundaries
    var w3 = TimingWheel(0)
    var w3_ptr = Pointer(to=w3).unsafe_origin_cast[MutUntrackedOrigin]()
    var b_ticks: List[UInt64] = [
        UInt64(0),
        UInt64(63),
        UInt64(64),
        UInt64(4095),
        UInt64(4096),
        UInt64(262143),
        UInt64(262144),
        OVERFLOW_SPAN_TICKS,
    ]
    var expected_lvl: List[UInt8] = [0, 0, 1, 1, 2, 2, 3, 4]
    var p_b = _R2WheelProbe(w3_ptr, 0)
    var p_b_ptr = Pointer(to=p_b).unsafe_origin_cast[MutUntrackedOrigin]()
    for i in range(len(b_ticks)):
        var np = Pointer(to=p_b_ptr[].node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var hp = p_b_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        w3.insert(np, hp, b_ticks[i] * TICK_NS, 0)
        assert_equal(p_b_ptr[].node.level, expected_lvl[i])
        w3.cancel(np)
    assert_equal(w3.active_count(), 0)
    _ = p_b.fires
    _ = now


struct _SlabTest256(Defaultable):
    var data: Array[UInt64, 32]

    def __init__(out self):
        self.data = Array[UInt64, 32](fill=UInt64(0))


def test_r2_perf09_slab_hot_free_class_and_typed() raises:
    """R2-PERF-09 regression: 2-hop _hot_free, free_class, free_typed[T], and exact count_free/stats.
    """
    verify_slab_abi()
    var slab0 = SlabAllocator(UInt16(0))
    var slab1 = SlabAllocator(UInt16(1))

    # 1. alloc_class + free_class across all 7 size classes (burst + LIFO)
    for cls in range(SLAB_NUM_CLASSES):
        var burst = List[MutOpaquePointer[MutUntrackedOrigin]](capacity=16)
        for _ in range(16):
            var p_opt = slab0.alloc_class(cls)
            guard case .some(p) = p_opt else:
                raise Error("alloc_class failed")
            burst.append(p)
        for i in range(len(burst)):
            slab0.free_class(cls, burst[i])
        # Verify LIFO reuse via _hot_free[cls]
        var p_again = slab0.alloc_class(cls).value()
        assert_equal(Int(p_again), Int(burst[len(burst) - 1]))
        slab0.free_class(cls, p_again)

    # 2. alloc[T] + free_typed[T] for small (UInt64 -> cls 0) and medium (_SlabTest256 -> cls 2)
    var p_u64 = slab0.alloc[UInt64]().value()
    p_u64[] = UInt64(0x1234_5678_9ABC_DEF0)
    assert_equal(p_u64[], UInt64(0x1234_5678_9ABC_DEF0))
    slab0.free_typed(p_u64)

    var p_256 = slab0.alloc[_SlabTest256]().value()
    p_256.unsafe_write(_SlabTest256())
    slab0.free_typed(p_256)

    # 3. Cross-shard free_class & free_typed route wait-free to owner's remote_free_queue
    var remote_u64 = slab0.alloc[UInt64]().value()
    var remote_raw = slab0.alloc_class(1).value()
    slab1.free_typed(remote_u64)
    slab1.free_class(1, remote_raw)
    assert_equal(slab1.remote_frees(), 2)
    assert_equal(slab0.reclaim_remote_frees(), 2)
    assert_equal(slab0.remote_reclaimed(), 2)

    # 4. Every segment reports count_free() == capacity (including blocks in _hot_free[cls]!)
    var seg_opt = slab0._all_segments_head
    var segs_checked = 0
    while case .some(seg) = seg_opt:
        assert_equal(seg[].count_free(), seg[].capacity)
        comptime if ENABLE_SLAB_STATS:
            assert_equal(seg[].free_count, seg[].capacity)
        segs_checked += 1
        seg_opt = seg[].next_all_seg
    assert_true(segs_checked >= SLAB_NUM_CLASSES)
    comptime if ENABLE_SLAB_STATS:
        assert_equal(
            slab0.local_allocs(),
            slab0.local_frees() + slab0.remote_reclaimed(),
        )


def test_wall_clock_and_system_time() raises:
    """5.1 regression: zero-TLS `WallClock` / `SystemTime` over `CLOCK_REALTIME`.
    """
    verify_clock_abi()
    assert_equal(size_of[SystemTime](), 8)

    var ns1 = WallClock.now_unix_ns()
    var ms1 = WallClock.now_unix_ms()
    var s1 = WallClock.now_unix_secs()
    var t1 = WallClock.now()

    # Plausible Unix timestamp (post-2023: >= 1_700_000_000 s).
    assert_true(s1 >= UInt64(1_700_000_000), String(t"bad unix_secs={s1}"))
    assert_true(ms1 >= s1 * UInt64(1_000) - UInt64(1_000))
    assert_true(ns1 >= UInt64(1_700_000_000) * UInt64(1_000_000_000))
    assert_true(t1.as_unix_secs() >= s1)

    sleep(0.01)
    var t2 = SystemTime.now()
    assert_true(t2 >= t1)
    guard case .some(dt) = t2.duration_since(t1) else:
        raise Error("expected non-negative duration_since across 10 ms sleep")
    assert_true(dt >= Duration.ms(5), String(t"dt too small: {dt}"))
    assert_true(dt < Duration.secs(5), String(t"dt too large: {dt}"))
    assert_true(t1.duration_since(t2) is None)
    assert_equal(t1.saturating_duration_since(t2), Duration.ZERO)

    # Duration arithmetic & saturation.
    var base = SystemTime.from_unix_secs(UInt64(1_700_000_000))
    assert_equal(base.as_unix_secs(), UInt64(1_700_000_000))
    assert_equal(base.as_unix_ms(), UInt64(1_700_000_000_000))
    assert_equal(base.subsec_nanos(), UInt32(0))
    var plus = base + Duration.ms(1_500)
    assert_equal(plus.as_unix_secs(), UInt64(1_700_000_001))
    assert_equal(plus.subsec_nanos(), UInt32(500_000_000))
    assert_equal(plus - Duration.ms(1_500), base)
    assert_equal(
        SystemTime.UNIX_EPOCH - Duration.secs(10), SystemTime.UNIX_EPOCH
    )
    assert_equal(
        SystemTime(UInt64.max) + Duration.secs(1), SystemTime(UInt64.max)
    )
    assert_true("SystemTime(" in String(plus))


def test_timing_wheel_o1_next_deadline_10k_timers() raises:
    """10.3 regression: `TimingWheel.next_deadline_ns()` is strictly O(1) even with
    10,000 timers sharing one L2 bucket and cached `_overflow_min_tick`."""
    comptime N: Int = 10_000
    var now: UInt64 = 0
    var wheel = TimingWheel(now)
    var hits = 0
    var wh = WorkerHandle.standalone(Pointer(to=now))
    wh.shard_ptr = (
        Pointer(to=hits)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    var ops_alloc = alloc(Layout[IntrusiveOpHeader](length=N + 3))
    var nodes_alloc = alloc(Layout[TimerNode](length=N + 3))
    var ops_ptr = ops_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var nodes_ptr = nodes_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    try:
        # Insert 10,000 timers all landing in L2 slot 5 (ticks [20480..24575]).
        for i in range(N):
            var op_p = ops_ptr.unsafe_offset(i)
            op_p.unsafe_write(init_with=_init_hdr)
            op_p[].complete_fn = _wheel_fire_cb
            op_p[].user_tag = UInt32(0)
            var node_p = nodes_ptr.unsafe_offset(i)
            node_p.unsafe_write(init_with=_init_timer_node)
            var ticks = UInt64(20480 + (i % 4096))
            wheel.insert(node_p, op_p, ticks * TICK_NS, now)

        # Measure 2,000 consecutive `next_deadline_ns()` calls — O(1) takes < 5 ms!
        var clk = CalibratedClock()
        var t0 = clk.now_ns()
        var last_d: UInt64 = 0
        for _ in range(2_000):
            guard case .some(d) = wheel.next_deadline_ns(now) else:
                raise Error("expected next_deadline_ns for 10k L2 timers")
            last_d = d
        var dt_ms = (clk.now_ns() - t0) // UInt64(1_000_000)
        assert_equal(last_d, UInt64(20480) * TICK_NS)
        assert_true(
            dt_ms < UInt64(20),
            String(
                t"2000x next_deadline_ns(10k timers) took {dt_ms} ms (expected"
                t" O(1))"
            ),
        )

        # Verify L0 exactness overrides later L2 bucket.
        var op_l0 = ops_ptr.unsafe_offset(N)
        var n_l0 = nodes_ptr.unsafe_offset(N)
        op_l0.unsafe_write(init_with=_init_hdr)
        op_l0[].complete_fn = _wheel_fire_cb
        n_l0.unsafe_write(init_with=_init_timer_node)
        wheel.insert(n_l0, op_l0, UInt64(7) * TICK_NS, now)
        assert_equal(wheel.next_deadline_ns(now).value(), UInt64(7) * TICK_NS)
        wheel.cancel(n_l0)

        # Advance past all 10,000 L2 timers -> every single one fires cleanly!
        now = UInt64(25000) * TICK_NS
        assert_equal(wheel.advance(now, wh), N)
        assert_equal(hits, N)
        assert_true(wheel.next_deadline_ns(now) is None)

        # Verify O(1) `_overflow_min_tick` across insert, cancel-min, and cascade.
        var op_ov1 = ops_ptr.unsafe_offset(N + 1)
        var n_ov1 = nodes_ptr.unsafe_offset(N + 1)
        var op_ov2 = ops_ptr.unsafe_offset(N + 2)
        var n_ov2 = nodes_ptr.unsafe_offset(N + 2)
        op_ov1.unsafe_write(init_with=_init_hdr)
        op_ov1[].complete_fn = _wheel_fire_cb
        n_ov1.unsafe_write(init_with=_init_timer_node)
        op_ov2.unsafe_write(init_with=_init_hdr)
        op_ov2[].complete_fn = _wheel_fire_cb
        n_ov2.unsafe_write(init_with=_init_timer_node)

        var d_far = (OVERFLOW_SPAN_TICKS + UInt64(500)) * TICK_NS
        var d_near = (OVERFLOW_SPAN_TICKS + UInt64(100)) * TICK_NS
        wheel.insert(n_ov1, op_ov1, d_far, now)
        wheel.insert(n_ov2, op_ov2, d_near, now)
        assert_equal(wheel.next_deadline_ns(now).value(), d_near)
        # Canceling the minimum overflow timer recomputes min to d_far.
        wheel.cancel(n_ov2)
        assert_equal(wheel.next_deadline_ns(now).value(), d_far)
        wheel.cancel(n_ov1)
        assert_true(wheel.next_deadline_ns(now) is None)
    finally:
        dealloc(ops_alloc^)
        dealloc(nodes_alloc^)
    _ = hits


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
