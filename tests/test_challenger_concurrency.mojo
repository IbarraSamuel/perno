"""Gate 2 Challenger 1 regression and adversarial concurrency/policy test suite."""

from std.atomic import Atomic, Ordering
from std.collections import List
from std.ffi import OwnedDLHandle
from std.memory import (
    Allocation,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import CompilationTarget, inlined_assembly, size_of
from std.memory import OwnedPointer
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_true,
)
from std.time import sleep

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.linear import InFlightOp
from perno.core.traits import Send
from perno.core.waker import WaitNode
from perno.mem.slab import SlabAllocator
from perno.mem.wheel import OVERFLOW_SPAN_TICKS, TICK_NS, TimingWheel
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimFaultConfig, SimProactor
from perno.proactor.traits import ProactorConfig
from perno.sched.heartbeat import ComputeCtx, parallel_for_chunks
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.sched.worker import CoreShard
from perno.sync.channels import OneshotSender, oneshot_channel
from perno.sync.spsc import RigtorpSpsc
from perno.sys.arch import cpu_relax
from perno.sys.linux_uring import IORING_CQE_F_MORE, IORING_CQE_F_NOTIF
from perno.sys.thread import Thread

from perno_gpu.domain import GpuCompletionBridge, _DefaultEventQuery
from tests.support.alloc_spy_guard import assert_alloc_spy_required


def _noop_done_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    op[].res = res
    op[].flags = flags
    op[].state = OpStateCode.DONE


# ===-----------------------------------------------------------------------===#
# Regression 1: TimingWheel.next_deadline_ns Wrapped-Slot Miss in L1/L2/L3
# ===-----------------------------------------------------------------------===#


def test_regression_timing_wheel_wrapped_slot_next_deadline() raises:
    """`next_deadline_ns()` must not pick a wrapped-around far-future timer in
    `cur_slot` over an earlier timer in `cur_slot + 1`."""
    # Level 1 test: current_tick = 63 (cur_slot = 0)
    var now = TICK_NS * UInt64(63)
    var wheel = TimingWheel(now)
    var op_near = IntrusiveOpHeader(OpKind.TIMEOUT, _noop_done_cb, UInt32(1))
    var op_far = IntrusiveOpHeader(OpKind.TIMEOUT, _noop_done_cb, UInt32(2))
    var node_near = TimerNode()
    var node_far = TimerNode()

    # Near timer: +64 ticks (deadline_tick = 127 -> L1 slot 1)
    wheel.insert(
        Pointer(to=node_near).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=op_near).unsafe_origin_cast[MutUntrackedOrigin](),
        TICK_NS * UInt64(64),
        now,
    )
    # Far wrapped-around timer: +4033 ticks (deadline_tick = 4096 -> L1 slot 0 == cur_slot)
    wheel.insert(
        Pointer(to=node_far).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=op_far).unsafe_origin_cast[MutUntrackedOrigin](),
        TICK_NS * UInt64(4033),
        now,
    )

    var d_opt = wheel.next_deadline_ns(now)
    guard case .some(d) = d_opt else:
        raise Error("TimingWheel.next_deadline_ns returned None")
    assert_equal(
        d,
        TICK_NS * UInt64(64),
        (
            "L1 wrapped slot in cur_slot must not shadow earlier timer in"
            " cur_slot+1"
        ),
    )
    _ = op_near
    _ = op_far
    _ = node_near
    _ = node_far


# ===-----------------------------------------------------------------------===#
# Regression 2: GpuCompletionBridge._total_external_wakes Non-Atomic Race
# ===-----------------------------------------------------------------------===#


struct _BridgeExtArgs:
    var bridge: MutPointer[
        GpuCompletionBridge[_DefaultEventQuery], MutUntrackedOrigin
    ]
    var ops: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    var count: Int
    var barrier: MutPointer[Atomic[UInt32], MutUntrackedOrigin]
    var num_threads: UInt32

    def __init__(
        out self,
        bridge: MutPointer[
            GpuCompletionBridge[_DefaultEventQuery], MutUntrackedOrigin
        ],
        ops: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        count: Int,
        barrier: MutPointer[Atomic[UInt32], MutUntrackedOrigin],
        num_threads: UInt32,
    ):
        self.bridge = bridge
        self.ops = ops
        self.count = count
        self.barrier = barrier
        self.num_threads = num_threads


def _bridge_ext_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_BridgeExtArgs]()
    _ = a[].barrier[].fetch_add[ordering=Ordering.acquire_release](UInt32(1))
    while a[].barrier[].load[ordering=Ordering.acquire]() < a[].num_threads:
        cpu_relax()
    for i in range(a[].count):
        a[].bridge[].notify_external(a[].ops.unsafe_offset(i))
    return arg


def test_regression_gpu_bridge_external_wakes_atomic_race() raises:
    """Concurrent `notify_external()` across GPU callback threads must not lose
    `total_external_wakes()` increments."""
    comptime N_THREADS = 4
    comptime PER_THREAD = 10_000
    comptime TOTAL = N_THREADS * PER_THREAD

    var shard_ptr = (
        alloc(Layout[CoreShard[SimProactor]](length=1))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    def _mk_s() -> CoreShard[SimProactor]:
        return CoreShard[SimProactor](shard_id=UInt16(0))

    shard_ptr.unsafe_write(init_with=_mk_s)

    var bridge_ptr = (
        alloc(Layout[GpuCompletionBridge[_DefaultEventQuery]](length=1))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var waker = shard_ptr[].waker()
    var wptr = Pointer(to=waker).unsafe_origin_cast[MutUntrackedOrigin]()

    def _mk_b() {imm wptr} -> GpuCompletionBridge[_DefaultEventQuery]:
        return GpuCompletionBridge[_DefaultEventQuery](wptr[].copy())

    bridge_ptr.unsafe_write(init_with=_mk_b)
    _ = waker^

    var ops_ptr = (
        alloc(Layout[IntrusiveOpHeader](length=TOTAL))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    for i in range(TOTAL):

        def _mk_h() -> IntrusiveOpHeader:
            return IntrusiveOpHeader(OpKind.POLL, _noop_done_cb)

        ops_ptr.unsafe_offset(i).unsafe_write(init_with=_mk_h)

    var args_ptr = (
        alloc(Layout[_BridgeExtArgs](length=N_THREADS))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    try:
        var barrier = Atomic[UInt32](0)
        var bptr = Pointer(to=barrier).unsafe_origin_cast[MutUntrackedOrigin]()
        for t in range(N_THREADS):
            args_ptr.unsafe_offset(t).unsafe_write(
                _BridgeExtArgs(
                    bridge_ptr,
                    ops_ptr.unsafe_offset(t * PER_THREAD),
                    PER_THREAD,
                    bptr,
                    UInt32(N_THREADS),
                )
            )

        var threads = List[Thread](capacity=N_THREADS)
        for t in range(N_THREADS):
            threads.append(
                Thread.spawn(
                    _bridge_ext_entry,
                    args_ptr.unsafe_offset(t).unsafe_bitcast[NoneType](),
                )
            )

        for t in range(N_THREADS):
            _ = threads[t].join()
        _ = barrier

        var drained = 0
        while True:
            var res = shard_ptr[].mpsc_inbox.try_pop()
            if res.is_item():
                drained += 1
            elif res.is_empty():
                break
            else:
                cpu_relax()

        assert_equal(drained, TOTAL)
        assert_equal(
            bridge_ptr[].total_external_wakes(),
            TOTAL,
            (
                "GpuCompletionBridge.total_external_wakes() lost increments"
                " under concurrent notify_external()"
            ),
        )
    finally:
        dealloc(
            Allocation(
                unsafe_owned_ptr=args_ptr,
                layout=Layout[_BridgeExtArgs](length=N_THREADS),
            )
        )
        bridge_ptr.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=bridge_ptr,
                layout=Layout[GpuCompletionBridge[_DefaultEventQuery]](
                    length=1
                ),
            )
        )
        dealloc(
            Allocation(
                unsafe_owned_ptr=ops_ptr,
                layout=Layout[IntrusiveOpHeader](length=TOTAL),
            )
        )
        shard_ptr.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=shard_ptr,
                layout=Layout[CoreShard[SimProactor]](length=1),
            )
        )


# ===-----------------------------------------------------------------------===#
# Regression 3: SimProactor.submit_recv_buffered Empty EOF Buffer Leak
# ===-----------------------------------------------------------------------===#


def test_regression_sim_recv_buffered_empty_eof_zero_leak() raises:
    """`submit_recv_buffered()` returning `res == 0` (EOF) must not leak a
    buffer lease or `bid` when `take_lease_or_raise()` raises `IoError.EOF`."""
    var sim = SimProactor(UInt64(123), SimFaultConfig())
    var pair = sim.create_socket_pair()
    var fd_a = pair[0]
    var fd_b = pair[1]
    sim.close_fd(fd_a)  # peer closes so fd_b receives true EOF (res == 0)
    var now_ns: UInt64 = 0
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _noop_done_cb)
    var hdr_ptr = Pointer(to=hdr).unsafe_origin_cast[MutUntrackedOrigin]()
    sim.submit_recv_buffered(hdr_ptr, fd_b, UInt16(0), worker)
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), worker)

    var saw_eof = False
    try:
        var lease = sim.take_lease_or_raise(UInt16(0), hdr.res, hdr.flags)
        lease^.release(sim)
    except err:
        saw_eof = err == IoError.EOF

    assert_true(saw_eof)
    assert_true(
        sim.verify_zero_leaks(),
        (
            "EOF on submit_recv_buffered must not leak active_leases or"
            " allocated_slabs"
        ),
    )


# ===-----------------------------------------------------------------------===#
# Regression 4: IoUringProactor.process_cqe Premature _inflight_ops Decrement
# ===-----------------------------------------------------------------------===#


def test_regression_uring_send_zc_deferred_inflight_ops_count() raises:
    """Deferring a `SEND_ZC` `CQE_F_MORE` completion at `inline_depth == 16`
    must not prematurely decrement `_inflight_ops` before `CQE_F_NOTIF`."""
    var shard_ptr = (
        alloc(Layout[CoreShard[IoUringProactor]](length=1))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    def _mk_s() -> CoreShard[IoUringProactor]:
        return CoreShard[IoUringProactor](shard_id=UInt16(0))

    shard_ptr.unsafe_write(init_with=_mk_s)
    shard_ptr[].proactor_ref().init_for_shard(0)
    var proactor_ptr = shard_ptr[].proactor_ptr()
    shard_ptr[]._refresh_wh()
    shard_ptr[]._wh.inline_depth = UInt8(16)
    var wh_ptr = Pointer(to=shard_ptr[]._wh).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var buf = alloc(Layout[UInt8](length=4096)).unsafe_leak()
    var buf_ptr = buf.unsafe_origin_cast[MutUntrackedOrigin]()
    try:
        var op = InFlightOp[MutUntrackedOrigin, IoUringProactor](
            buf_ptr, 4096, Int32(5), OpKind.SEND_ZC
        )
        var hdr = op.header_ptr()
        proactor_ptr[].submit_send(hdr, Int32(5), buf_ptr, 4096, wh_ptr[])
        var inflight_after_submit = proactor_ptr[]._inflight_ops

        _ = proactor_ptr[].process_cqe(
            UInt64(Int(hdr)), Int32(4096), IORING_CQE_F_MORE, wh_ptr[]
        )
        var inflight_after_cqe1 = proactor_ptr[]._inflight_ops

        # Drain deferred runnext and process final CQE_F_NOTIF
        shard_ptr[]._wh.inline_depth = UInt8(0)
        var rn_opt = shard_ptr[].runnext
        if case .some(rn) = rn_opt:
            shard_ptr[].runnext = None
            rn[].complete(wh_ptr[], rn[].res, rn[].flags)
        _ = proactor_ptr[].process_cqe(
            UInt64(Int(hdr)), Int32(0), IORING_CQE_F_NOTIF, wh_ptr[]
        )
        var inflight_after_cqe2 = proactor_ptr[]._inflight_ops
        _ = op^.await_complete(proactor_ptr[], wh_ptr[])

        assert_equal(inflight_after_submit, 1)
        assert_equal(
            inflight_after_cqe1,
            1,
            (
                "Deferred SEND_ZC CQE_F_MORE must keep _inflight_ops == 1 until"
                " CQE_F_NOTIF"
            ),
        )
        assert_equal(inflight_after_cqe2, 0)
    finally:
        dealloc(
            Allocation(unsafe_owned_ptr=buf, layout=Layout[UInt8](length=4096))
        )
        shard_ptr.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=shard_ptr,
                layout=Layout[CoreShard[IoUringProactor]](length=1),
            )
        )


# ===-----------------------------------------------------------------------===#
# Regression 5: Heartbeat ComputeCtx Nested Join Promotion Lost After Outer Steal
# ===-----------------------------------------------------------------------===#


struct _NestedShared(Defaultable, not Movable):
    var hb: Atomic[UInt8]
    var ss: Atomic[UInt]
    var stop: Atomic[UInt8]
    var stolen: Atomic[Int]

    def __init__(out self):
        self.hb = Atomic[UInt8](1)
        self.ss = Atomic[UInt](0)
        self.stop = Atomic[UInt8](0)
        self.stolen = Atomic[Int](0)


def _stealer_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var sh = arg.unsafe_bitcast[_NestedShared]()
    var hb = Atomic[UInt8](0)
    var ss = Atomic[UInt](0)
    var ctx = ComputeCtx(
        Pointer(to=hb).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=ss).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var ss_ptr = Pointer(to=sh[].ss).unsafe_origin_cast[MutUntrackedOrigin]()
    while sh[].stop.load[ordering=Ordering.acquire]() == 0:
        if ctx.try_steal_from(ss_ptr):
            _ = sh[].stolen.fetch_add[ordering=Ordering.release](1)
        else:
            cpu_relax()
    _ = hb
    _ = ss
    return arg


def test_regression_heartbeat_nested_join_promotion_after_steal() raises:
    """After outer `ForkFrame` is promoted and stolen, nested `join()` calls on
    the same `ComputeCtx` must still promote when `heartbeat` fires again."""
    var sh = (
        alloc(Layout[_NestedShared](length=1))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    def _mk_sh() -> _NestedShared:
        return _NestedShared()

    sh.unsafe_write(init_with=_mk_sh)

    var th = Thread.spawn(_stealer_entry, sh.unsafe_bitcast[NoneType]())
    try:
        var ctx = ComputeCtx(
            Pointer(to=sh[].hb).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=sh[].ss).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var inner_promos = 0
        var ip_ptr = Pointer(to=inner_promos).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _outer_left(
            mut c: ComputeCtx,
        ) raises {imm sh, imm ip_ptr} -> Int:
            while sh[].stolen.load[ordering=Ordering.acquire]() < 1:
                cpu_relax()
            sh[].hb.store[ordering=Ordering.release](UInt8(1))
            var before = c.promoted_count()

            def _in_l(mut c2: ComputeCtx) raises -> Int:
                return 1

            def _in_r(mut c2: ComputeCtx) raises -> Int:
                return 2

            var r = c.join(_in_l, _in_r)
            ip_ptr[] = c.promoted_count() - before
            return r[0] + r[1]

        def _outer_right(mut c: ComputeCtx) raises -> Int:
            return 10

        var res = ctx.join(_outer_left, _outer_right)
        sh[].stop.store[ordering=Ordering.release](UInt8(1))
        _ = th.join()
        assert_equal(res[0] + res[1], 13)
        assert_equal(
            inner_promos,
            1,
            "Nested join must still promote once outer steal_slot is freed",
        )
    finally:
        sh[].stop.store[ordering=Ordering.release](UInt8(1))
        _ = th.join()
        sh.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=sh, layout=Layout[_NestedShared](length=1)
            )
        )


# ===-----------------------------------------------------------------------===#
# Additional Passing Boundary & Concurrency Stress Checks
# ===-----------------------------------------------------------------------===#


struct _SlabStressShared(Defaultable, not Movable):
    var barrier: Atomic[UInt32]

    def __init__(out self):
        self.barrier = Atomic[UInt32](0)


struct _SlabRemoteArgs:
    var shard_id: UInt16
    var ptrs: MutPointer[UInt, MutUntrackedOrigin]
    var count: Int
    var shared: MutPointer[_SlabStressShared, MutUntrackedOrigin]
    var num_workers: UInt32

    def __init__(
        out self,
        shard_id: UInt16,
        ptrs: MutPointer[UInt, MutUntrackedOrigin],
        count: Int,
        shared: MutPointer[_SlabStressShared, MutUntrackedOrigin],
        num_workers: UInt32,
    ):
        self.shard_id = shard_id
        self.ptrs = ptrs
        self.count = count
        self.shared = shared
        self.num_workers = num_workers


def _slab_remote_worker(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_SlabRemoteArgs]()
    var local_slab = SlabAllocator(a[].shard_id)
    _ = (
        a[]
        .shared[]
        .barrier.fetch_add[ordering=Ordering.acquire_release](UInt32(1))
    )
    while (
        a[].shared[].barrier.load[ordering=Ordering.acquire]() < a[].num_workers
    ):
        cpu_relax()
    for i in range(a[].count):
        var p = MutOpaquePointer[MutUntrackedOrigin](
            unsafe_from_address=Int(a[].ptrs[unsafe_offset=i])
        )
        local_slab.free(p)
    return arg


def test_slab_multi_segment_remote_free_concurrent_reclaim() raises:
    comptime NUM_REMOTE = 4
    comptime PER_THREAD = 1500
    comptime TOTAL = NUM_REMOTE * PER_THREAD

    var owner = (
        alloc(Layout[SlabAllocator[]](length=1))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    def _mk_s0() -> SlabAllocator[]:
        return SlabAllocator(UInt16(0))

    owner.unsafe_write(init_with=_mk_s0)

    var ptrs = (
        alloc(Layout[UInt](length=TOTAL))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var sh = (
        alloc(Layout[_SlabStressShared](length=1))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    def _mk_sh() -> _SlabStressShared:
        return _SlabStressShared()

    sh.unsafe_write(init_with=_mk_sh)
    var args_ptr = (
        alloc(Layout[_SlabRemoteArgs](length=NUM_REMOTE))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    try:
        for i in range(TOTAL):
            var sz = 64 << (i % 7)
            var p_opt = owner[].alloc_bytes(sz)
            guard case .some(p) = p_opt else:
                raise Error("slab alloc failed")
            ptrs[unsafe_offset=i] = UInt(Int(p))
        var segs_before = owner[].segment_count()
        assert_true(segs_before >= 15)

        for t in range(NUM_REMOTE):
            args_ptr.unsafe_offset(t).unsafe_write(
                _SlabRemoteArgs(
                    UInt16(t + 1),
                    ptrs.unsafe_offset(t * PER_THREAD),
                    PER_THREAD,
                    sh,
                    UInt32(NUM_REMOTE),
                )
            )
        var threads = List[Thread](capacity=NUM_REMOTE)
        for t in range(NUM_REMOTE):
            threads.append(
                Thread.spawn(
                    _slab_remote_worker,
                    args_ptr.unsafe_offset(t).unsafe_bitcast[NoneType](),
                )
            )
        while owner[].remote_reclaimed() < TOTAL:
            _ = owner[].reclaim_remote_frees()
            cpu_relax()
        for t in range(NUM_REMOTE):
            _ = threads[t].join()
        _ = owner[].reclaim_remote_frees()
        assert_equal(owner[].remote_reclaimed(), TOTAL)

        for i in range(TOTAL):
            var sz = 64 << (i % 7)
            var p_opt = owner[].alloc_bytes(sz)
            guard case .some(p) = p_opt else:
                raise Error("slab realloc failed")
            owner[].free(p)
        assert_equal(owner[].segment_count(), segs_before)
    finally:
        dealloc(
            Allocation(
                unsafe_owned_ptr=args_ptr,
                layout=Layout[_SlabRemoteArgs](length=NUM_REMOTE),
            )
        )
        sh.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=sh, layout=Layout[_SlabStressShared](length=1)
            )
        )
        dealloc(
            Allocation(unsafe_owned_ptr=ptrs, layout=Layout[UInt](length=TOTAL))
        )
        owner.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=owner,
                layout=Layout[SlabAllocator[]](length=1),
            )
        )


def test_timing_wheel_overflow_to_l3_boundary_cascades() raises:
    var now = TICK_NS * UInt64(10)
    var wheel = TimingWheel(now)
    var hits = (
        alloc(Layout[Int](length=5))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    for i in range(5):
        hits[unsafe_offset=i] = 0
    var ops = (
        alloc(Layout[IntrusiveOpHeader](length=5))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var nodes = (
        alloc(Layout[TimerNode](length=5))
        .unsafe_leak()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var worker = WorkerHandle.standalone(
        Pointer(to=now).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    worker.shard_ptr = hits.unsafe_bitcast[NoneType]()
    try:
        var delays: List[UInt64] = [
            TICK_NS * (OVERFLOW_SPAN_TICKS - UInt64(1)),
            TICK_NS * OVERFLOW_SPAN_TICKS,
            TICK_NS * (OVERFLOW_SPAN_TICKS + UInt64(1)),
            TICK_NS * (OVERFLOW_SPAN_TICKS + UInt64(64)),
            TICK_NS * (OVERFLOW_SPAN_TICKS + UInt64(262144)),
        ]
        for i in range(5):
            var tag = UInt32(i)

            def _mk_o() {imm tag} -> IntrusiveOpHeader:
                return IntrusiveOpHeader(OpKind.TIMEOUT, _noop_done_cb, tag)

            ops.unsafe_offset(i).unsafe_write(init_with=_mk_o)

            def _mk_n() -> TimerNode:
                return TimerNode()

            nodes.unsafe_offset(i).unsafe_write(init_with=_mk_n)
            wheel.insert(
                nodes.unsafe_offset(i), ops.unsafe_offset(i), delays[i], now
            )

        now += TICK_NS * (OVERFLOW_SPAN_TICKS - UInt64(1))
        assert_equal(wheel.advance(now, worker), 1)
        now += TICK_NS
        assert_equal(wheel.advance(now, worker), 1)
        now += TICK_NS
        assert_equal(wheel.advance(now, worker), 1)
        now += TICK_NS * UInt64(63)
        assert_equal(wheel.advance(now, worker), 1)
        now += TICK_NS * UInt64(262144)
        assert_equal(wheel.advance(now, worker), 1)
        assert_true(wheel.is_empty())
    finally:
        dealloc(Allocation(unsafe_owned_ptr=hits, layout=Layout[Int](length=5)))
        dealloc(
            Allocation(
                unsafe_owned_ptr=ops,
                layout=Layout[IntrusiveOpHeader](length=5),
            )
        )
        dealloc(
            Allocation(
                unsafe_owned_ptr=nodes, layout=Layout[TimerNode](length=5)
            )
        )


def test_heartbeat_right_raise_and_pfor_boundaries() raises:
    var hb = Atomic[UInt8](0)
    var ss = Atomic[UInt](0)
    var ctx = ComputeCtx(
        Pointer(to=hb).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=ss).unsafe_origin_cast[MutUntrackedOrigin](),
    )

    def _l_ok(mut c: ComputeCtx) raises -> Int:
        return 42

    def _r_err(mut c: ComputeCtx) raises -> Int:
        raise Error("right boom")

    var saw_unprom = False
    try:
        _ = ctx.join(_l_ok, _r_err)
    except e:
        saw_unprom = "right boom" in String(e)
    assert_true(saw_unprom)

    var count = Atomic[Int](0)
    var sum = Atomic[Int](0)
    var cptr = Pointer(to=count).unsafe_origin_cast[MutUntrackedOrigin]()
    var sptr = Pointer(to=sum).unsafe_origin_cast[MutUntrackedOrigin]()

    def _body(mut c: ComputeCtx, lo: Int, hi: Int) raises {imm cptr, imm sptr}:
        _ = cptr[].fetch_add[ordering=Ordering.relaxed](1)
        for i in range(lo, hi):
            _ = sptr[].fetch_add[ordering=Ordering.relaxed](i)

    parallel_for_chunks(ctx, 0, 0, 4, _body)
    parallel_for_chunks(ctx, 10, 5, 4, _body)
    assert_equal(count.load[ordering=Ordering.acquire](), 0)

    parallel_for_chunks(ctx, 7, 8, 4, _body)
    assert_equal(count.load[ordering=Ordering.acquire](), 1)
    assert_equal(sum.load[ordering=Ordering.acquire](), 7)

    count.store[ordering=Ordering.release](0)
    sum.store[ordering=Ordering.release](0)
    parallel_for_chunks(ctx, 3, 20, 0, _body)
    assert_equal(
        sum.load[ordering=Ordering.acquire](), (19 * 20 // 2) - (2 * 3 // 2)
    )
    assert_equal(count.load[ordering=Ordering.acquire](), 17)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=hb).unsafe_bitcast[NoneType]())
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=ss).unsafe_bitcast[NoneType]())


# ===-----------------------------------------------------------------------===#
# Regression 6 (BL-03): OneshotSender WaitNode UAF Race Across send/close/deinit
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _OneshotSendInt(Copyable, Defaultable, Deinitable, Movable, Send):
    var v: Int

    def __init__(out self):
        self.v = 0


@fieldwise_init
struct _OneshotUafArgs(Movable):
    var tx_ptr: MutPointer[Atomic[UInt], MutUntrackedOrigin]
    var mode_ptr: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var done_seq: MutPointer[Atomic[Int], MutUntrackedOrigin]
    var stop_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]


def _oneshot_uaf_sender_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_OneshotUafArgs]()
    while a[].stop_flag[].load[ordering=Ordering.acquire]() == 0:
        var addr = a[].tx_ptr[].load[ordering=Ordering.acquire]()
        if addr != 0:
            if (
                a[]
                .tx_ptr[]
                .compare_exchange[
                    success_ordering=Ordering.acquire_release,
                    failure_ordering=Ordering.relaxed,
                ](addr, UInt(0))
            ):
                var tx_box = MutPointer[
                    OneshotSender[_OneshotSendInt], MutUntrackedOrigin
                ](unsafe_from_address=Int(addr))
                var tx = tx_box.unsafe_take_pointee()
                var mode = a[].mode_ptr[].load[ordering=Ordering.acquire]()
                if mode == 0:
                    tx^.send(_OneshotSendInt(777))
                elif mode == 1:
                    tx^.close()
                else:
                    _ = tx^
                _ = a[].done_seq[].fetch_add[ordering=Ordering.release](1)
        else:
            cpu_relax()
    return arg


def test_regression_oneshot_sender_waitnode_uaf_race() raises:
    """`OneshotSender.send`/`close`/`__deinit__` must complete WaitNode writes
    before publishing `VALUE_READY`/`CLOSED` (0 UAF hits across 210,000 iters).
    """
    var tx_slot = Atomic[UInt](0)
    var mode_atom = Atomic[UInt8](0)
    var done_seq = Atomic[Int](0)
    var stop_flag = Atomic[UInt8](0)
    var rargs = _OneshotUafArgs(
        Pointer(to=tx_slot).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=mode_atom).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=done_seq).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=stop_flag).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var t = Thread.spawn(
        _oneshot_uaf_sender_entry,
        Pointer(to=rargs)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var tx_box_a = alloc(Layout[OneshotSender[_OneshotSendInt]](length=1))
    var tx_box_p = tx_box_a.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var wn_a = alloc(Layout[WaitNode](length=1))
    var wn_p = wn_a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def _mk_wn() -> WaitNode:
        return WaitNode()

    var uaf_writes = 0
    var missing_vals = 0
    comptime ITERS: Int = 210_000
    try:
        for i in range(ITERS):
            var mode = UInt8(i % 3)
            mode_atom.store[ordering=Ordering.release](mode)
            var (tx, rx) = oneshot_channel[_OneshotSendInt]()
            wn_p.unsafe_write(init_with=_mk_wn)
            _ = rx.attach_waiter(wn_p)
            tx_box_p.unsafe_write(tx^)
            tx_slot.store[ordering=Ordering.release](UInt(Int(tx_box_p)))

            if mode == 0:
                while not rx.is_ready():
                    pass
            else:
                while not rx.is_closed():
                    pass
            # Immediately overwrite WaitNode sentinel as if destroyed/reused
            wn_p[].err_code = Int32(0x1337)
            wn_p[].done.store[ordering=Ordering.release](UInt8(99))
            if mode == 0:
                if case .some(v) = rx.try_recv():
                    if v.v != 777:
                        missing_vals += 1
                else:
                    missing_vals += 1
            rx^.close()

            while done_seq.load[ordering=Ordering.acquire]() < i + 1:
                cpu_relax()

            if wn_p[].err_code != Int32(0x1337) or wn_p[].done.load[
                ordering=Ordering.acquire
            ]() != UInt8(99):
                uaf_writes += 1
    finally:
        stop_flag.store[ordering=Ordering.release](UInt8(1))
        _ = t.join()
        _ = rargs
        dealloc(wn_a^)
        dealloc(tx_box_a^)

    assert_equal(missing_vals, 0)
    assert_equal(
        uaf_writes,
        0,
        "OneshotSender must never write WaitNode after VALUE_READY/CLOSED",
    )


# ===-----------------------------------------------------------------------===#
# Regression 7 (BL-09): Runtime OwnedPointer Storage — Zero ASAP UAF & 8B Size
# ===-----------------------------------------------------------------------===#


def _read_last_shard_id_no_keepalive() -> UInt16:
    var cfg = RuntimeConfig()
    cfg.num_p_shards = 4
    cfg.num_e_workers = 0
    cfg.enable_heartbeat = False
    var rt = Runtime[SimProactor](cfg)
    # Last visible use of `rt`: origin-tracked `shard_ref` keeps `rt` alive!
    return rt.shard_ref(3).shard_id


def test_regression_runtime_owned_pointer_no_asap_uaf() raises:
    comptime assert size_of[OwnedPointer[CoreShard[SimProactor]]]() == 8
    comptime assert size_of[OwnedPointer[Atomic[Int]]]() == 8
    for _ in range(8):
        assert_equal(_read_last_shard_id_no_keepalive(), UInt16(3))


def test_challenger_alloc_spy_zero_alloc_and_live_delta() raises:
    """P2-20a + P2-18a: verifies `--Werror` + `PERNO_REQUIRE_ALLOC_SPY=1` and
    synced `alloc_spy.c` (`KGEN_CompilerRT_AlignedFree` / `live_delta`)."""
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)

    var slab = SlabAllocator(UInt16(0))
    if case .some(p) = slab.alloc_class(0):
        slab.free_class(0, p)

    var ring = RigtorpSpsc[Int, 64]()

    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()

    var acc = 0
    for i in range(1000):
        if case .some(blk) = slab.alloc_class(0):
            slab.free_class(0, blk)
        _ = ring.try_push(i)
        if case .some(v) = ring.try_pop():
            acc += v

    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        assert_equal(allocs, UInt64(0))
        if dl.check_symbol("perno_alloc_spy_live_delta") and dl.check_symbol(
            "perno_alloc_spy_reset"
        ):
            dl.get_function[NoneType]("perno_alloc_spy_reset")()
            var buf = alloc(Layout[Int](length=16))
            dealloc(buf^)
            var delta = dl.get_function[Int64]("perno_alloc_spy_live_delta")()
            assert_equal(delta, Int64(0))
    assert_true(acc > 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
