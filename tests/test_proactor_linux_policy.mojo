from std.atomic import Atomic, fence
from std.collections import Array
from std.ffi import c_int, c_uint, external_call
from std.memory import (
    Allocation,
    ImmOpaquePointer,
    ImmPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.os import remove
from std.os.path import exists
from std.sys import CompilationTarget, align_of, inlined_assembly, size_of
from std.testing import assert_equal, assert_false, assert_true, TestSuite
from std.time import sleep

from perno.core.error import IoError
from perno.core.header import (
    CANCEL_TAG_BIT,
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.linear import BufLease, InFlightOp
from perno.core.stop import StopSource, StopToken
from perno.core.waker import DoorbellHandle, PARK_PARKED, PARK_RUNNING
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io.fs import File, OpenOptions
from perno.io.tcp import SockAddr, TcpListener, TcpStream
from perno.io.traits import IoGroup
from perno.mem.clock import CalibratedClock
from perno.proactor.traits import KernelCaps, ProactorConfig, RingProfile
from perno.proactor.sim import SimProactor
from perno.proactor.readiness import PendingIo, ReadinessArmMask
from perno.proactor.linux_epoll import (
    EpollProactor,
    LinuxProactorKind,
    probe_linux_proactor_kind,
    probe_or_fallback,
    select_linux_proactor,
)
from perno.proactor.linux_uring import (
    DirectFixedFd,
    IORING_FILE_INDEX_ALLOC,
    IoUringProactor,
    LinuxKernelVersion,
    URING_DOORBELL_USER_DATA,
    URING_MAX_PBUF_ENTRIES,
    UringBufRingState,
    UringRingProfile,
    UringTier,
    apply_send_zc_cqe,
    build_uring_probe_plan,
    cqe_has_sock_nonempty,
    cqe_sock_nonempty_needs_immediate_rearm,
    format_uring_fallback_diagnostic,
    handle_uring_init_failure,
    is_cancel_cqe_user_data,
    multishot_needs_rearm,
    refine_plan_with_probe,
    should_allow_epoll_fallback,
    step_down_tier,
    uring_fsync_op_flags,
    uring_prep_accept_multishot,
    uring_prep_readv,
    uring_prep_recv_buffered,
    uring_prep_writev,
    uring_zero_sqe_slot,
    verify_linux_uring_proactor_abi,
)
from perno.sched.heartbeat import ComputeCtx
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.sched.worker import CoreShard
from perno.sys import (
    SIGHUP,
    SIGINT,
    SIGTERM,
    SIGUSR1,
    SIGUSR2,
    SignalSet,
    SignalWatcher,
    block_signals_current_thread,
    getpid,
    kill,
    pthread_kill,
    unblock_signals_current_thread,
    verify_signal_abi,
)
from perno.sys.posix import (
    sigaction,
    sigaction_linux_t,
    sigaction_macos_t,
    sigaction_t,
)
from perno.sys.thread import Thread, pthread_self
from perno.sys.linux_epoll import (
    EPOLLERR,
    EPOLLHUP,
    EPOLLIN,
    EPOLLOUT,
    EPOLLRDHUP,
    epoll_event,
    epoll_event_arm64,
    epoll_event_x86_64,
    verify_linux_epoll_abi,
)
from perno.sys.socket import (
    AF_INET,
    SHUT_WR,
    SOCK_STREAM,
    accept,
    bind,
    close,
    connect,
    getsockname,
    iovec,
    listen,
    make_sockaddr_in_ipv4,
    send,
    set_nonblocking,
    set_reuseaddr,
    shutdown,
    sockaddr_in,
    sockaddr_in_port,
)
from perno.sys.socket import socket as sys_socket
from perno.sys.linux_uring import (
    IORING_CQE_BUFFER_SHIFT,
    IORING_CQE_F_BUFFER,
    IORING_CQE_F_BUF_MORE,
    IORING_CQE_F_MORE,
    IORING_CQE_F_NOTIF,
    IORING_CQE_F_SOCK_NONEMPTY,
    IORING_FEAT_EXT_ARG,
    IORING_FEAT_FAST_POLL,
    IORING_FEAT_NODROP,
    IORING_FEAT_RECVSEND_BUNDLE,
    IORING_FEAT_SINGLE_MMAP,
    IORING_FSYNC_DATASYNC,
    IORING_OP_ACCEPT,
    IORING_OP_ASYNC_CANCEL,
    IORING_OP_CONNECT,
    IORING_OP_MSG_RING,
    IORING_OP_PROVIDE_BUFFERS,
    IORING_OP_READ,
    IORING_OP_READV,
    IORING_OP_RECV,
    IORING_OP_SEND,
    IORING_OP_SEND_ZC,
    IORING_OP_WRITE,
    IORING_OP_WRITEV,
    IORING_RECVSEND_BUNDLE,
    IORING_SETUP_COOP_TASKRUN,
    IORING_SETUP_CQE32,
    IORING_SETUP_DEFER_TASKRUN,
    IORING_SETUP_NO_SQARRAY,
    IORING_SETUP_SINGLE_ISSUER,
    IORING_SETUP_SQE128,
    IORING_SETUP_SQPOLL,
    IORING_SETUP_TASKRUN_FLAG,
    IOSQE_BUFFER_SELECT,
    IOSQE_FIXED_FILE,
    IO_URING_OP_SUPPORTED,
    io_uring_params,
    io_uring_probe_64,
    io_uring_sqe,
    io_uring_sqe128,
    verify_linux_uring_abi,
)


# ===-----------------------------------------------------------------------===#
# Helpers: Scoped Buffer, Environment & Simulated Kernel Probe Fixtures
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _pin_stack[T: AnyType](mut val: T):
    """Compiler barrier preventing Mojo ASAP `lifetime.end` / `__deinit__` before raw-pointer or async uses complete.
    """
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=val).unsafe_bitcast[NoneType]())


struct _TestBuf[T: AnyType](Deinitable):
    var _alloc: Allocation[Self.T]

    def __init__(out self, count: Int):
        self._alloc = alloc(Layout[Self.T](length=count))

    def ptr(mut self) -> MutPointer[Self.T, MutUnsafeUntrackedOrigin]:
        return (
            self._alloc.unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def keep_alive(mut self):
        """Prevents Mojo ASAP destruction from freeing `_alloc` while untracked `ptr()` is still in use.
        """
        _pin_stack(self._alloc)

    def __deinit__(deinit self):
        dealloc(self._alloc^)


def _setenv(name: String, val: String):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var k = name
        var v = val
        _ = external_call["setenv", c_int](
            k.as_c_string_span(), v.as_c_string_span(), c_int(1)
        )


def _unsetenv(name: String):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var k = name
        _ = external_call["unsetenv", c_int](k.as_c_string_span())


def _mark_op(mut probe: io_uring_probe_64, op: UInt8):
    var idx = Int(op)
    if idx < 64:
        probe.ops[idx].op = op
        probe.ops[idx].flags = IO_URING_OP_SUPPORTED
        if op > probe.header.last_op:
            probe.header.last_op = op
        if Int(probe.header.ops_len) <= idx:
            probe.header.ops_len = UInt8(idx + 1)


def _make_probe_for_kernel(
    major: Int, minor: Int
) -> Tuple[io_uring_params, io_uring_probe_64]:
    var params = io_uring_params()
    var probe = io_uring_probe_64()

    params.features = (
        IORING_FEAT_SINGLE_MMAP | IORING_FEAT_NODROP | IORING_FEAT_FAST_POLL
    )
    _mark_op(probe, IORING_OP_READ)
    _mark_op(probe, IORING_OP_WRITE)
    _mark_op(probe, IORING_OP_ACCEPT)
    _mark_op(probe, IORING_OP_CONNECT)
    _mark_op(probe, IORING_OP_RECV)
    _mark_op(probe, IORING_OP_SEND)
    _mark_op(probe, IORING_OP_ASYNC_CANCEL)

    if (major > 5) or (major == 5 and minor >= 15):
        params.features |= IORING_FEAT_EXT_ARG
        _mark_op(probe, IORING_OP_PROVIDE_BUFFERS)
    if (major > 5) or (major == 5 and minor >= 18):
        _mark_op(probe, IORING_OP_MSG_RING)
    if (major > 6) or (major == 6 and minor >= 0):
        _mark_op(probe, IORING_OP_SEND_ZC)
    if (major > 6) or (major == 6 and minor >= 10):
        params.features |= IORING_FEAT_RECVSEND_BUNDLE

    return (params^, probe^)


# ===-----------------------------------------------------------------------===#
# 1. IoUringProactor 4-Tier Probe Ladder & Profiles (5.10 -> 6.15+)
# ===-----------------------------------------------------------------------===#


def test_io_uring_4tier_probe_ladder_and_profiles() raises:
    verify_linux_uring_abi()
    verify_linux_uring_proactor_abi()

    # Version parser sanity
    var parsed = LinuxKernelVersion.parse("6.12.4-arch1-1")
    assert_equal(parsed.major, UInt16(6))
    assert_equal(parsed.minor, UInt16(12))
    assert_equal(parsed.patch, UInt16(4))
    assert_true(parsed.is_at_least(5, 15))
    assert_false(parsed.is_at_least(6, 15))

    # Simulated Linux 5.10: MUST fail the Linux 5.15 floor
    var saw_510_err = False
    try:
        _ = build_uring_probe_plan(
            LinuxKernelVersion(5, 10, 0),
            ProactorConfig(),
            UringRingProfile.DEFAULT,
        )
    except err:
        saw_510_err = True
        assert_equal(err, IoError.NOT_SUPPORTED)
    assert_true(saw_510_err, "Linux 5.10 must fail < 5.15 floor")

    # Simulated Linux 5.15 -> Tier 3 baseline
    var p515 = build_uring_probe_plan(
        LinuxKernelVersion(5, 15, 0), ProactorConfig(), UringRingProfile.DEFAULT
    )
    assert_equal(p515.tier, UringTier.TIER3_5_15)
    assert_false(p515.use_pbuf_ring)
    assert_false(p515.use_send_zc)
    assert_false(p515.use_multishot_accept)

    # Simulated Linux 5.19 -> Tier 3 with COOP_TASKRUN + PBUF_RING + multishot accept
    var p519 = build_uring_probe_plan(
        LinuxKernelVersion(5, 19, 0), ProactorConfig(), UringRingProfile.DEFAULT
    )
    assert_equal(p519.tier, UringTier.TIER3_5_15)
    assert_true(p519.use_pbuf_ring)
    assert_true(p519.use_multishot_accept)
    assert_true((p519.setup_flags & IORING_SETUP_COOP_TASKRUN) != 0)
    assert_equal(p519.setup_flags & IORING_SETUP_DEFER_TASKRUN, UInt32(0))

    # Simulated Linux 6.1 -> Tier 2: SINGLE_ISSUER | DEFER_TASKRUN, SEND_ZC, multishot recv
    var p61 = build_uring_probe_plan(
        LinuxKernelVersion(6, 1, 0), ProactorConfig(), UringRingProfile.DEFAULT
    )
    assert_equal(p61.tier, UringTier.TIER2_6_1)
    assert_true(p61.use_send_zc)
    assert_true(p61.use_multishot_recv)
    assert_true((p61.setup_flags & IORING_SETUP_SINGLE_ISSUER) != 0)
    assert_true((p61.setup_flags & IORING_SETUP_DEFER_TASKRUN) != 0)
    assert_equal(p61.setup_flags & IORING_SETUP_NO_SQARRAY, UInt32(0))

    # Simulated Linux 6.6 -> Tier 1: NO_SQARRAY
    var p66 = build_uring_probe_plan(
        LinuxKernelVersion(6, 6, 0), ProactorConfig(), UringRingProfile.DEFAULT
    )
    assert_equal(p66.tier, UringTier.TIER1_6_6)
    assert_true((p66.setup_flags & IORING_SETUP_NO_SQARRAY) != 0)
    assert_false(p66.use_pbuf_ring_inc)

    # Simulated Linux 6.12 -> Tier 0: PBUF_RING_INC + RECVSEND_BUNDLE + NAPI
    var cfg_napi = ProactorConfig()
    cfg_napi.enable_napi = True
    var p612 = build_uring_probe_plan(
        LinuxKernelVersion(6, 12, 0), cfg_napi, UringRingProfile.DEFAULT
    )
    assert_equal(p612.tier, UringTier.TIER0_6_12)
    assert_true(p612.use_pbuf_ring_inc)
    assert_true(p612.use_recvsend_bundle)
    assert_true(p612.use_napi)
    assert_false(p612.use_zcrx)

    # Simulated Linux 6.15+ with Extended profile -> SQE128 | CQE32 + zcrx
    var p615_ext = build_uring_probe_plan(
        LinuxKernelVersion(6, 15, 0), cfg_napi, UringRingProfile.Extended
    )
    assert_equal(p615_ext.tier, UringTier.TIER0_6_12)
    assert_true(p615_ext.use_zcrx)
    assert_true(p615_ext.use_sqe128)
    assert_true(p615_ext.use_cqe32)
    assert_true((p615_ext.setup_flags & IORING_SETUP_SQE128) != 0)
    assert_true((p615_ext.setup_flags & IORING_SETUP_CQE32) != 0)

    # SqPoll profile MUST omit DEFER_TASKRUN, COOP_TASKRUN, and TASKRUN_FLAG
    var p_sqpoll = build_uring_probe_plan(
        LinuxKernelVersion(6, 12, 0), ProactorConfig(), UringRingProfile.SqPoll
    )
    assert_true(p_sqpoll.use_sqpoll)
    assert_true((p_sqpoll.setup_flags & IORING_SETUP_SQPOLL) != 0)
    assert_equal(
        p_sqpoll.setup_flags & IORING_SETUP_DEFER_TASKRUN,
        UInt32(0),
        "SqPoll must omit IORING_SETUP_DEFER_TASKRUN",
    )
    assert_equal(
        p_sqpoll.setup_flags & IORING_SETUP_COOP_TASKRUN,
        UInt32(0),
        "SqPoll must omit IORING_SETUP_COOP_TASKRUN",
    )
    assert_equal(
        p_sqpoll.setup_flags & IORING_SETUP_TASKRUN_FLAG,
        UInt32(0),
        "SqPoll must omit IORING_SETUP_TASKRUN_FLAG",
    )

    # Probe refinement cross-check (missing SEND_ZC / RECVSEND_BUNDLE disables them)
    var k515_pair = _make_probe_for_kernel(5, 15)
    var refined = p612.copy()
    refine_plan_with_probe(refined, k515_pair[1], k515_pair[0])
    assert_false(refined.use_send_zc)
    assert_false(refined.use_recvsend_bundle)
    assert_false(refined.use_msg_ring)

    # Tier step-down ladder on -EINVAL
    var step_plan = p612.copy()
    assert_true(step_down_tier(step_plan, cfg_napi, UringRingProfile.DEFAULT))
    assert_equal(step_plan.tier, UringTier.TIER1_6_6)
    assert_true(step_down_tier(step_plan, cfg_napi, UringRingProfile.DEFAULT))
    assert_equal(step_plan.tier, UringTier.TIER2_6_1)
    assert_true(step_down_tier(step_plan, cfg_napi, UringRingProfile.DEFAULT))
    assert_equal(step_plan.tier, UringTier.TIER3_5_15)
    assert_false(step_down_tier(step_plan, cfg_napi, UringRingProfile.DEFAULT))


# ===-----------------------------------------------------------------------===#
# 2. IOU_PBUF_RING_INC UAF Refcount Guard (active_leases[bid] + kernel_done[bid])
# ===-----------------------------------------------------------------------===#


def _std_policy_cb(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut w: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    if case .some(sp) = w.shard_ptr:
        sp.unsafe_bitcast[Int]()[] += 1
    op[].res = res
    op[].flags = flags
    op[].state = OpStateCode.DONE


def _multishot_policy_cb(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut w: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    if case .some(sp) = w.shard_ptr:
        sp.unsafe_bitcast[Int]()[] += 1
    op[].res = res
    op[].flags = flags
    if (flags & IORING_CQE_F_MORE) == 0:
        op[].state = OpStateCode.DONE


def _make_policy_wh(
    now_ptr: MutPointer[UInt64, MutUnsafeUntrackedOrigin],
    hits_ptr: MutPointer[Int, MutUnsafeUntrackedOrigin],
) -> WorkerHandle:
    var wh = WorkerHandle.standalone(now_ptr)
    wh.shard_ptr = hits_ptr.unsafe_bitcast[NoneType]()
    return wh


def test_io_uring_pbuf_ring_inc_uaf_refcount_guard() raises:
    var proactor = IoUringProactor(ProactorConfig())
    proactor.init_synthetic_plan()
    var bgid: UInt16 = 0
    var bid_a: UInt16 = 5

    # Case A: 3 incremental slices from bid=5; kernel finishes before leases drop
    var cqe_more = (
        IORING_CQE_F_BUFFER
        | (UInt32(bid_a) << IORING_CQE_BUFFER_SHIFT)
        | IORING_CQE_F_BUF_MORE
    )
    var cqe_last = IORING_CQE_F_BUFFER | (
        UInt32(bid_a) << IORING_CQE_BUFFER_SHIFT
    )

    proactor.pbuf_pool.on_cqe_buffer(bid_a, cqe_more)
    var l0 = proactor.take_lease_or_raise(bgid, Int32(64), cqe_more)
    var base_a = Int(proactor.pbuf_pool.buf_ptr(bid_a))
    var off0 = Int(l0.ptr) - base_a
    var l1: BufLease
    try:
        proactor.pbuf_pool.on_cqe_buffer(bid_a, cqe_more)
        l1 = proactor.take_lease_or_raise(bgid, Int32(64), cqe_more)
    except err:
        l0^.release(proactor)
        raise err
    var off1 = Int(l1.ptr) - base_a
    var leases_mid = proactor.pbuf_pool.active_leases[Int(bid_a)]
    var kdone_mid = proactor.pbuf_pool.kernel_done[Int(bid_a)]

    # Final slice clears CQE_F_BUF_MORE -> kernel_done=True, while 3 active leases remain
    var l2: BufLease
    try:
        proactor.pbuf_pool.on_cqe_buffer(bid_a, cqe_last)
        l2 = proactor.take_lease_or_raise(bgid, Int32(32), cqe_last)
    except err:
        l0^.release(proactor)
        l1^.release(proactor)
        raise err
    var off2 = Int(l2.ptr) - base_a
    var leases_full = proactor.pbuf_pool.active_leases[Int(bid_a)]
    var kdone_full = proactor.pbuf_pool.kernel_done[Int(bid_a)]
    var recycled_full = proactor.pbuf_pool.recycled_count()

    # Release out of order: l1, then l0, then l2 -> recycle ONLY on final release
    l1^.release(proactor)
    var leases_after_l1 = proactor.pbuf_pool.active_leases[Int(bid_a)]
    var recycled_after_l1 = proactor.pbuf_pool.recycled_count()

    l0^.release(proactor)
    var leases_after_l0 = proactor.pbuf_pool.active_leases[Int(bid_a)]
    var recycled_after_l0 = proactor.pbuf_pool.recycled_count()

    l2^.release(proactor)
    var leases_after_l2 = proactor.pbuf_pool.active_leases[Int(bid_a)]
    var recycled_after_l2 = proactor.pbuf_pool.recycled_count()
    var off_after_recycle = proactor.pbuf_pool.consumed_offset[Int(bid_a)]

    assert_equal(off0, 0)
    assert_equal(off1, 64)
    assert_equal(off2, 128)
    assert_equal(off_after_recycle, 0)
    assert_equal(leases_mid, UInt32(2))
    assert_false(kdone_mid)
    assert_equal(leases_full, UInt32(3))
    assert_true(kdone_full)
    assert_equal(recycled_full, 0)
    assert_equal(leases_after_l1, UInt32(2))
    assert_equal(recycled_after_l1, 0)
    assert_equal(leases_after_l0, UInt32(1))
    assert_equal(recycled_after_l0, 0)
    assert_equal(leases_after_l2, UInt32(0))
    assert_equal(
        recycled_after_l2,
        1,
        "buffer MUST recycle once active_leases == 0 and kernel_done == True",
    )

    # Case B: User drops all early leases BEFORE kernel clears CQE_F_BUF_MORE
    var bid_b: UInt16 = 7
    var cqe_b_more = (
        IORING_CQE_F_BUFFER
        | (UInt32(bid_b) << IORING_CQE_BUFFER_SHIFT)
        | IORING_CQE_F_BUF_MORE
    )
    var cqe_b_last = IORING_CQE_F_BUFFER | (
        UInt32(bid_b) << IORING_CQE_BUFFER_SHIFT
    )

    proactor.pbuf_pool.on_cqe_buffer(bid_b, cqe_b_more)
    var lb0 = proactor.take_lease_or_raise(bgid, Int32(128), cqe_b_more)
    var b_leases_1 = proactor.pbuf_pool.active_leases[Int(bid_b)]
    var b_kdone_1 = proactor.pbuf_pool.kernel_done[Int(bid_b)]

    # User releases lb0 -> active_leases==0, kernel_done==False -> MUST NOT recycle!
    lb0^.release(proactor)
    var b_leases_after_drop = proactor.pbuf_pool.active_leases[Int(bid_b)]
    var b_recycled_early = proactor.pbuf_pool.recycled_count()

    # Kernel finishes bid_b -> now active_leases==0 and kernel_done==True -> recycles on final release!
    proactor.pbuf_pool.on_cqe_buffer(bid_b, cqe_b_last)
    var lb_last = proactor.take_lease_or_raise(bgid, Int32(16), cqe_b_last)
    var b_kdone_final = proactor.pbuf_pool.kernel_done[Int(bid_b)]
    var b_recycled_pre = proactor.pbuf_pool.recycled_count()
    lb_last^.release(proactor)
    var b_recycled_post = proactor.pbuf_pool.recycled_count()

    assert_equal(b_leases_1, UInt32(1))
    assert_false(b_kdone_1)
    assert_equal(b_leases_after_drop, UInt32(0))
    assert_equal(
        b_recycled_early, 1, "must NOT recycle while kernel_done == False"
    )
    assert_true(b_kdone_final)
    assert_equal(b_recycled_pre, 1)
    assert_equal(b_recycled_post, 2)
    assert_true(proactor.verify_zero_leaks())

    # Case C (BL-02 regression): process_cqe advances consumed_offset & active_leases does not wrap UInt16
    var now_ns: UInt64 = 0
    var hits = 0
    var wh = _make_policy_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=hits).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    var hp = Pointer(to=hdr).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var f1 = (
        IORING_CQE_F_BUFFER
        | IORING_CQE_F_BUF_MORE
        | (UInt32(bid_a) << IORING_CQE_BUFFER_SHIFT)
    )
    var f2 = IORING_CQE_F_BUFFER | (UInt32(bid_a) << IORING_CQE_BUFFER_SHIFT)
    _ = proactor.process_cqe(UInt64(Int(hp)), Int32(100), f1, wh)
    var s1 = proactor.take_lease_or_raise(bgid, Int32(100), f1)
    var p1 = Int(s1.ptr)
    _ = proactor.process_cqe(UInt64(Int(hp)), Int32(200), f2, wh)
    var p2: Int
    try:
        var s2 = proactor.take_lease_or_raise(bgid, Int32(200), f2)
        p2 = Int(s2.ptr)
        s2^.release(proactor)
    except err:
        s1^.release(proactor)
        raise err
    s1^.release(proactor)
    assert_equal(p2 - p1, 100)
    assert_equal(proactor.pbuf_pool.consumed_offset[Int(bid_a)], 0)
    assert_equal(hits, 2)
    assert_true(proactor.verify_zero_leaks())

    var wrap_pool = UringBufRingState(
        bgid=0, ring_entries=16, buf_size=4096, incremental=True
    )
    for _ in range(65536):
        wrap_pool.on_cqe_buffer(UInt16(0), f1)
    assert_equal(wrap_pool.active_leases[0], UInt32(65536))
    wrap_pool.mark_kernel_done(UInt16(0))
    assert_false(wrap_pool.in_kernel_ring[0])
    assert_equal(wrap_pool.recycled_count(), 0)
    _pin_stack(hdr)
    _pin_stack(hits)
    _pin_stack(now_ns)


# ===-----------------------------------------------------------------------===#
# 3. Adaptive SEND_ZC (>= 3072B), CQE_F_MORE -> WAIT_NOTIF -> CQE_F_NOTIF, CANCEL_TAG_BIT
# ===-----------------------------------------------------------------------===#


def test_io_uring_send_zc_and_cancel_tag_bit() raises:
    var cfg = ProactorConfig()
    cfg.send_zc_threshold = 3072
    var proactor = IoUringProactor(cfg)
    proactor.init_synthetic_plan()

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )

    # 3a. Adaptive threshold: < 3072 -> SEND; >= 3072 -> SEND_ZC
    assert_false(proactor.should_use_send_zc(0))
    assert_false(proactor.should_use_send_zc(3071))
    assert_true(proactor.should_use_send_zc(3072))
    assert_true(proactor.should_use_send_zc(4096))

    var buf = _TestBuf[UInt8](4096)
    var buf_ptr = buf.ptr()

    # Submit check on op_kind selection
    var small_op = InFlightOp[MutUnsafeUntrackedOrigin, IoUringProactor](
        buf_ptr, 3071, Int32(5), OpKind.SEND
    )
    proactor.submit_send(small_op.header_ptr(), Int32(5), buf_ptr, 3071, worker)
    var small_kind = small_op.header_ptr()[].op_kind
    var small_cqe_ok = proactor.process_cqe(
        UInt64(Int(small_op.header_ptr())), Int32(3071), UInt32(0), worker
    )
    var small_res = small_op^.await_complete(proactor, worker)
    assert_equal(small_kind, OpKind.SEND)
    assert_true(small_cqe_ok)
    assert_equal(small_res, 3071)

    var large_op = InFlightOp[MutUnsafeUntrackedOrigin, IoUringProactor](
        buf_ptr, 4096, Int32(5), OpKind.SEND
    )
    proactor.submit_send(large_op.header_ptr(), Int32(5), buf_ptr, 4096, worker)
    var large_kind = large_op.header_ptr()[].op_kind

    # 3b. Dynamic CQE_F_MORE -> WAIT_NOTIF -> CQE_F_NOTIF
    var zc_hdr = large_op.header_ptr()
    var zc_udata = UInt64(Int(zc_hdr))

    var p1_ok = proactor.process_cqe(
        zc_udata, Int32(4096), IORING_CQE_F_MORE, worker
    )
    var p1_state = zc_hdr[].state
    var p1_res = zc_hdr[].res
    var p1_done = large_op.is_done()

    var p2_ok = proactor.process_cqe(
        zc_udata, Int32(0), IORING_CQE_F_NOTIF, worker
    )
    var p2_state = zc_hdr[].state
    var p2_res = zc_hdr[].res
    var p2_done = large_op.is_done()
    var zc_final = large_op^.await_complete(proactor, worker)

    assert_equal(large_kind, OpKind.SEND_ZC)
    assert_true(p1_ok)
    assert_equal(p1_state, OpStateCode.WAIT_NOTIF)
    assert_equal(p1_res, Int32(4096))
    assert_false(p1_done)
    assert_true(p2_ok)
    assert_equal(p2_state, OpStateCode.DONE)
    assert_equal(p2_res, Int32(4096))
    assert_true(p2_done)
    assert_equal(zc_final, 4096)

    # 3c. Single-CQE SEND_ZC (kernel omits CQE_F_MORE) completes directly to DONE
    var zc_fast = InFlightOp[MutUnsafeUntrackedOrigin, IoUringProactor](
        buf_ptr, 3072, Int32(5), OpKind.SEND_ZC
    )
    var fast_hdr = zc_fast.header_ptr()
    apply_send_zc_cqe(fast_hdr, Int32(3072), UInt32(0))
    var fast_state = fast_hdr[].state
    var fast_res = zc_fast^.await_complete(proactor, worker)
    assert_equal(fast_state, OpStateCode.DONE)
    assert_equal(fast_res, 3072)

    # 3d. CANCEL_TAG_BIT 2-CQE ignore rule
    var target_op = InFlightOp[MutUnsafeUntrackedOrigin, IoUringProactor](
        buf_ptr, 128, Int32(9), OpKind.RECV
    )
    var target_hdr = target_op.header_ptr()
    proactor.submit_recv(target_hdr, Int32(9), buf_ptr, 128, worker)
    target_hdr[].state = OpStateCode.CANCEL_PENDING
    var tagged_udata = UInt64(Int(target_hdr)) | CANCEL_TAG_BIT

    # CQE #1: ASYNC_CANCEL's own CQE carries CANCEL_TAG_BIT -> ignored cleanly!
    var dispatched_cancel = proactor.process_cqe(
        tagged_udata, Int32(-2), UInt32(0), worker
    )
    var state_after_cancel_cqe = target_hdr[].state

    # CQE #2: Target op's untagged CQE (-ECANCELED) completes it cleanly
    var dispatched_target = proactor.process_cqe(
        UInt64(Int(target_hdr)), IoError.CANCELED.code, UInt32(0), worker
    )
    var state_after_target_cqe = target_hdr[].state
    var cancel_res = target_op^.cancel_and_drain(proactor, worker)

    assert_true(is_cancel_cqe_user_data(tagged_udata))
    assert_false(is_cancel_cqe_user_data(UInt64(Int(target_hdr))))
    assert_false(dispatched_cancel)
    assert_equal(
        state_after_cancel_cqe,
        OpStateCode.CANCEL_PENDING,
        "CANCEL_TAG_BIT CQE must be ignored without mutating target op",
    )
    assert_true(dispatched_target)
    assert_equal(state_after_target_cqe, OpStateCode.DONE)
    assert_true(Bool(cancel_res))
    if case .some(code) = cancel_res:
        assert_equal(code, Int(IoError.CANCELED.code))
    assert_true(proactor.verify_zero_leaks())

    # Multishot rearm helper check
    assert_true(
        multishot_needs_rearm(
            OpKind.RECV_BUFFERED, OpStateCode.SUBMITTED, Int32(64), UInt32(0)
        )
    )
    assert_false(
        multishot_needs_rearm(
            OpKind.RECV_BUFFERED,
            OpStateCode.SUBMITTED,
            Int32(64),
            IORING_CQE_F_MORE,
        )
    )
    assert_false(
        multishot_needs_rearm(
            OpKind.RECV_BUFFERED,
            OpStateCode.CANCEL_PENDING,
            IoError.CANCELED.code,
            UInt32(0),
        )
    )

    # 3e. BL-01 regression: standard (non-ZC-aware) callback fires ONCE on F_NOTIF with primary res & inflight==0
    var cb_hits = 0
    var zc_wh = _make_policy_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=cb_hits).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var raw_hdr = IntrusiveOpHeader(OpKind.SEND_ZC, _std_policy_cb)
    var raw_hp = Pointer(to=raw_hdr).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    proactor.submit_send(raw_hp, Int32(5), buf_ptr, 4096, zc_wh)
    assert_equal(proactor._inflight_ops, 1)

    _ = proactor.process_cqe(
        UInt64(Int(raw_hp)), Int32(4096), IORING_CQE_F_MORE, zc_wh
    )
    assert_equal(cb_hits, 0)
    assert_equal(raw_hp[].state, OpStateCode.WAIT_NOTIF)
    assert_equal(raw_hp[].res, Int32(4096))
    assert_equal(proactor._inflight_ops, 1)

    _ = proactor.process_cqe(
        UInt64(Int(raw_hp)), Int32(0), IORING_CQE_F_NOTIF, zc_wh
    )
    assert_equal(cb_hits, 1)
    assert_equal(raw_hp[].state, OpStateCode.DONE)
    assert_equal(raw_hp[].res, Int32(4096))
    assert_equal(proactor._inflight_ops, 0)
    assert_true(proactor.verify_zero_leaks())

    # submit_cancel on already-DONE op must NOT clobber DONE -> CANCEL_PENDING
    proactor.submit_cancel(raw_hp)
    assert_equal(raw_hp[].state, OpStateCode.DONE)

    buf.keep_alive()
    _pin_stack(cb_hits)
    _pin_stack(raw_hdr)
    _pin_stack(now_ns)


# ===-----------------------------------------------------------------------===#
# 4. Locked Decision 3: -EPERM / -ENOSYS Loud Fail & Explicit Epoll Opt-In
# ===-----------------------------------------------------------------------===#


def test_ld3_loud_fail_and_opt_in_epoll_fallback() raises:
    verify_linux_epoll_abi()
    _unsetenv("PERNO_ALLOW_EPOLL_FALLBACK")

    # 4a. Default config + -EPERM -> fails loudly with EPOLL_FALLBACK_REQUIRED
    var saw_eperm = False
    try:
        _ = select_linux_proactor(ProactorConfig(), IoError.PERM)
    except err:
        saw_eperm = True
        assert_equal(err, IoError.EPOLL_FALLBACK_REQUIRED)
    assert_true(saw_eperm, "-EPERM must fail loudly by default (LD-3)")

    # 4b. Default config + -ENOSYS -> fails loudly with EPOLL_FALLBACK_REQUIRED
    var saw_enosys = False
    try:
        _ = select_linux_proactor(ProactorConfig(), IoError.NOSYS)
    except err:
        saw_enosys = True
        assert_equal(err, IoError.EPOLL_FALLBACK_REQUIRED)
    assert_true(saw_enosys, "-ENOSYS must fail loudly by default (LD-3)")

    # Diagnostic message mentions Locked Decision 3 / PERNO_ALLOW_EPOLL_FALLBACK
    var diag = format_uring_fallback_diagnostic(IoError.PERM)
    assert_true(diag.byte_length() > 0)

    # 4c. EpollProactor.create_checked / init_for_shard also enforce LD-3 gate
    var saw_ep_gate = False
    try:
        _ = EpollProactor.create_checked(ProactorConfig())
    except err:
        saw_ep_gate = True
        assert_equal(err, IoError.EPOLL_FALLBACK_REQUIRED)
    assert_true(saw_ep_gate)

    # 4d. Non-fallback errno (e.g. -ENOMEM) must NOT fall back even if opted in
    var saw_nomem = False
    try:
        var cfg_allow = ProactorConfig()
        cfg_allow.allow_epoll_fallback = True
        _ = handle_uring_init_failure(IoError.NOMEM, cfg_allow)
    except err:
        saw_nomem = True
        assert_equal(err, IoError.NOMEM)
    assert_true(saw_nomem)

    # 4e. Opt-in via ProactorConfig.allow_epoll_fallback == True
    var cfg_optin = ProactorConfig()
    cfg_optin.allow_epoll_fallback = True
    assert_true(should_allow_epoll_fallback(cfg_optin))

    var uring_a = IoUringProactor(cfg_optin)
    var epoll_a = EpollProactor(cfg_optin)
    var sel_cfg = probe_or_fallback(
        uring_a,
        epoll_a,
        cfg_optin,
        shard_id=0,
        cpu_id=-1,
        simulated_uring_err=IoError.PERM,
    )
    assert_equal(sel_cfg.kind, LinuxProactorKind.EPOLL)
    assert_true(sel_cfg.used_explicit_fallback)

    # 4f. Opt-in via PERNO_ALLOW_EPOLL_FALLBACK=1 env var
    _setenv("PERNO_ALLOW_EPOLL_FALLBACK", "1")
    try:
        assert_true(should_allow_epoll_fallback(ProactorConfig()))
        var uring_b = IoUringProactor(ProactorConfig())
        var epoll_b = EpollProactor(ProactorConfig())
        var sel_env = probe_or_fallback(
            uring_b,
            epoll_b,
            ProactorConfig(),
            shard_id=0,
            cpu_id=-1,
            simulated_uring_err=IoError.NOSYS,
        )
        assert_equal(sel_env.kind, LinuxProactorKind.EPOLL)
        assert_true(sel_env.used_explicit_fallback)

        var ep_checked = EpollProactor.create_checked(ProactorConfig())
        assert_equal(ep_checked.caps().tier, UInt8(4))
    finally:
        _unsetenv("PERNO_ALLOW_EPOLL_FALLBACK")

    # 4g. epoll_event ABI checks (packed 12B x86_64 vs 16B ARM64)
    var ev_x64 = epoll_event_x86_64(
        EPOLLIN | EPOLLOUT, UInt64(0x123456789ABCDEF0)
    )
    assert_equal(ev_x64.events(), EPOLLIN | EPOLLOUT)
    assert_equal(ev_x64.data(), UInt64(0x123456789ABCDEF0))
    var ev_arm = epoll_event_arm64(EPOLLERR | EPOLLHUP, UInt64(42))
    assert_equal(ev_arm.events(), EPOLLERR | EPOLLHUP)
    assert_equal(ev_arm.data(), UInt64(42))


def test_bl25_bl36_bl42_cancel_guards_epoll_arms_and_enum_like() raises:
    """Regressions for BL-25 (cancel guards), BL-36 (epoll arm telemetry), and BL-42 (EnumLike).
    """
    # 1. BL-25: IoUringProactor submit_cancel guards INIT and DONE
    var uring = IoUringProactor(ProactorConfig())
    uring.init_synthetic_plan()
    var init_hdr = IntrusiveOpHeader(OpKind.RECV, _std_policy_cb)
    var init_ptr = Pointer(to=init_hdr).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    uring.submit_cancel(init_ptr)
    assert_equal(init_hdr.state, OpStateCode.INIT)

    init_hdr.state = OpStateCode.DONE
    uring.submit_cancel(init_ptr)
    assert_equal(init_hdr.state, OpStateCode.DONE)
    _pin_stack(init_hdr)

    # 2. BL-36: EpollProactor._apply_arm_mask must not double-count unchanged arms
    var ep = EpollProactor(ProactorConfig())
    ep._apply_arm_mask(Int32(42), ReadinessArmMask.ARM_READ.bits)
    ep._apply_arm_mask(Int32(42), ReadinessArmMask.ARM_READ.bits)
    assert_equal(ep.epoll_read_arm_count, 1)
    assert_equal(ep.epoll_write_arm_count, 0)
    ep._apply_arm_mask(Int32(42), ReadinessArmMask.ARM_READ_WRITE.bits)
    assert_equal(ep.epoll_read_arm_count, 1)
    assert_equal(ep.epoll_write_arm_count, 1)
    ep._apply_arm_mask(Int32(42), ReadinessArmMask.ARM_WRITE.bits)
    assert_equal(ep.epoll_read_arm_count, 1)
    assert_equal(ep.epoll_write_arm_count, 1)

    # 4. BL-42: EnumLike exhaustive match + reflection Equatable on proactor enums
    def _score_profile(p: RingProfile) -> Int:
        match p:
            case .LOW_LATENCY:
                return 1
            case .THROUGHPUT:
                return 2
            case .MINIMAL_MEMORY:
                return 3

    assert_equal(_score_profile(.LOW_LATENCY), 1)
    assert_equal(_score_profile(.THROUGHPUT), 2)
    assert_equal(_score_profile(.MINIMAL_MEMORY), 3)
    assert_true(RingProfile.LOW_LATENCY != RingProfile.THROUGHPUT)
    assert_equal(String(RingProfile.THROUGHPUT), "RingProfile.THROUGHPUT")

    def _score_tier(t: UringTier) -> Int:
        match t:
            case .TIER0_6_12:
                return 0
            case .TIER1_6_6:
                return 1
            case .TIER2_6_1:
                return 2
            case .TIER3_5_15:
                return 3
            case .UNSUPPORTED:
                return 255

    assert_equal(_score_tier(.TIER0_6_12), 0)
    assert_equal(_score_tier(.UNSUPPORTED), 255)
    assert_equal(UringTier.UNSUPPORTED.to_u8(), UInt8(255))
    assert_equal(size_of[UringTier](), 1)
    assert_equal(size_of[UringRingProfile](), 1)
    assert_equal(size_of[LinuxProactorKind](), 1)
    assert_true(UringTier.TIER0_6_12 != UringTier.UNSUPPORTED)
    assert_equal(String(UringTier.UNSUPPORTED), "Unsupported")

    def _score_uring_profile(p: UringRingProfile) -> Int:
        match p:
            case .DEFAULT:
                return 0
            case .SQ_POLL:
                return 1
            case .EXTENDED:
                return 2
            case .SQ_POLL_EXTENDED:
                return 3

    assert_equal(_score_uring_profile(UringRingProfile.SqPoll), 1)
    assert_equal(_score_uring_profile(UringRingProfile.Extended), 2)
    assert_equal(String(UringRingProfile.Extended), "UringRingProfile.Extended")

    def _score_kind(k: LinuxProactorKind) -> Int:
        match k:
            case .IO_URING:
                return 10
            case .EPOLL:
                return 20

    assert_equal(_score_kind(.IO_URING), 10)
    assert_equal(_score_kind(.EPOLL), 20)
    assert_true(LinuxProactorKind.IO_URING != LinuxProactorKind.EPOLL)
    assert_equal(String(LinuxProactorKind.EPOLL), "LinuxProactorKind.EPOLL")


def test_r2_perf_01_fixed_fd_o1_lookup_and_release() raises:
    """R2-PERF-01 regression: O(1) fixed-FD table lookup, bounds safety, and slot release.
    """
    var proactor = IoUringProactor(ProactorConfig())
    proactor.init_synthetic_plan()
    assert_equal(proactor.lookup_fixed_slot(Int32(5)), Int32(-1))
    assert_equal(proactor.lookup_fixed_slot(Int32(-1)), Int32(-1))

    _ = proactor.register_sparse_files(64)
    assert_equal(proactor.lookup_fixed_slot(Int32(5)), Int32(-1))

    var s0 = proactor.register_fixed_fd(Int32(5))
    var s1 = proactor.register_fixed_fd(Int32(4095))
    var s2 = proactor.register_fixed_fd(Int32(100))
    assert_equal(s0, Int32(0))
    assert_equal(s1, Int32(1))
    assert_equal(s2, Int32(2))
    assert_equal(proactor.lookup_fixed_slot(Int32(5)), Int32(0))
    assert_equal(proactor.lookup_fixed_slot(Int32(4095)), Int32(1))
    assert_equal(proactor.lookup_fixed_slot(Int32(100)), Int32(2))
    assert_equal(proactor.lookup_fixed_slot(Int32(99)), Int32(-1))
    assert_equal(proactor.lookup_fixed_slot(Int32(99999)), Int32(-1))
    assert_equal(proactor.lookup_fixed_slot(Int32(-42)), Int32(-1))

    proactor.release_fixed_slot(Int32(1))
    assert_equal(proactor.lookup_fixed_slot(Int32(4095)), Int32(-1))
    assert_equal(proactor.lookup_fixed_slot(Int32(5)), Int32(0))
    assert_equal(proactor.lookup_fixed_slot(Int32(100)), Int32(2))

    var s3 = proactor.register_fixed_fd(Int32(4095))
    assert_true(s3 >= 0)
    assert_equal(proactor.lookup_fixed_slot(Int32(4095)), s3)


def test_r2_edge_08_incremental_batched_slice_offsets_and_oob_clamp() raises:
    """R2-EDGE-08 regression: batched incremental CQEs preserve distinct offsets (FIFO & LIFO) and clamp OOB lengths.
    """
    var cfg = ProactorConfig()
    cfg.pbuf_ring_entries = 4
    cfg.pbuf_size = 256
    var proactor = IoUringProactor(cfg)
    proactor.init_synthetic_plan()

    var now_ns: UInt64 = 0
    var hits = 0
    var wh = _make_policy_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=hits).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var bid = UInt16(0)
    var base = proactor.pbuf_pool.buf_ptr(bid)
    for i in range(64):
        base[unsafe_offset=i] = UInt8(0xAA)
        base[unsafe_offset=64 + i] = UInt8(0xBB)

    var f_more = (
        IORING_CQE_F_BUFFER
        | IORING_CQE_F_BUF_MORE
        | (UInt32(bid) << IORING_CQE_BUFFER_SHIFT)
    )
    var f_last = IORING_CQE_F_BUFFER | (UInt32(bid) << IORING_CQE_BUFFER_SHIFT)

    # (a1) Batch two CQEs before taking either lease -> FIFO extraction
    var h1 = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    var h2 = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    var p1 = Pointer(to=h1).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var p2 = Pointer(to=h2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _ = proactor.process_cqe(UInt64(Int(p1)), Int32(64), f_more, wh)
    _ = proactor.process_cqe(UInt64(Int(p2)), Int32(64), f_last, wh)

    var l1 = proactor.take_lease_or_raise(UInt16(0), h1.res, h1.flags)
    var off1 = Int(l1.ptr) - Int(base)
    var b1_0 = l1.ptr[unsafe_offset=0]
    var off2: Int
    var b2_0: UInt8
    try:
        var l2 = proactor.take_lease_or_raise(UInt16(0), h2.res, h2.flags)
        off2 = Int(l2.ptr) - Int(base)
        b2_0 = l2.ptr[unsafe_offset=0]
        l2^.release(proactor)
    except err:
        l1^.release(proactor)
        raise err
    l1^.release(proactor)
    assert_equal(off1, 0)
    assert_equal(b1_0, UInt8(0xAA))
    assert_equal(off2, 64)
    assert_equal(b2_0, UInt8(0xBB))
    assert_true(proactor.verify_zero_leaks())

    # (a2) Batch two CQEs before taking either lease -> LIFO / out-of-order extraction
    var h3 = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    var h4 = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    var p3 = Pointer(to=h3).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var p4 = Pointer(to=h4).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _ = proactor.process_cqe(UInt64(Int(p3)), Int32(64), f_more, wh)
    _ = proactor.process_cqe(UInt64(Int(p4)), Int32(64), f_last, wh)

    var l4 = proactor.take_lease_or_raise(UInt16(0), h4.res, h4.flags)
    var off4 = Int(l4.ptr) - Int(base)
    var b4_0 = l4.ptr[unsafe_offset=0]
    var off3: Int
    var b3_0: UInt8
    try:
        var l3 = proactor.take_lease_or_raise(UInt16(0), h3.res, h3.flags)
        off3 = Int(l3.ptr) - Int(base)
        b3_0 = l3.ptr[unsafe_offset=0]
        l3^.release(proactor)
    except err:
        l4^.release(proactor)
        raise err
    l4^.release(proactor)
    assert_equal(off4, 64)
    assert_equal(b4_0, UInt8(0xBB))
    assert_equal(off3, 0)
    assert_equal(b3_0, UInt8(0xAA))
    assert_true(proactor.verify_zero_leaks())

    # (b) OOB length clamp: buf_size=64, 48B + 32B must clamp second slice to 16B (no bleed into bid+1)
    var cfg_small = ProactorConfig()
    cfg_small.pbuf_ring_entries = 4
    cfg_small.pbuf_size = 64
    var p_small = IoUringProactor(cfg_small)
    p_small.init_synthetic_plan()
    var b0 = p_small.pbuf_pool.buf_ptr(UInt16(0))
    var b1 = p_small.pbuf_pool.buf_ptr(UInt16(1))
    for i in range(64):
        b0[unsafe_offset=i] = UInt8(0x11)
        b1[unsafe_offset=i] = UInt8(0xFF)

    var hs1 = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    var hs2 = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    var ps1 = Pointer(to=hs1).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var ps2 = Pointer(to=hs2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _ = p_small.process_cqe(UInt64(Int(ps1)), Int32(48), f_more, wh)
    _ = p_small.process_cqe(UInt64(Int(ps2)), Int32(32), f_last, wh)

    var ls1 = p_small.take_lease_or_raise(UInt16(0), hs1.res, hs1.flags)
    var ls1_len = ls1.len
    var ls2_off: Int
    var ls2_len: Int
    try:
        var ls2 = p_small.take_lease_or_raise(UInt16(0), hs2.res, hs2.flags)
        ls2_off = Int(ls2.ptr) - Int(b0)
        ls2_len = ls2.len
        ls2^.release(p_small)
    except err:
        ls1^.release(p_small)
        raise err
    ls1^.release(p_small)
    assert_equal(ls1_len, 48)
    assert_equal(ls2_off, 48)
    assert_equal(
        ls2_len, 16, "slice must clamp to buf_size - offset (64 - 48 = 16)"
    )
    assert_true(p_small.verify_zero_leaks())
    _pin_stack(h1)
    _pin_stack(h2)
    _pin_stack(h3)
    _pin_stack(h4)
    _pin_stack(hs1)
    _pin_stack(hs2)
    _pin_stack(hits)
    _pin_stack(now_ns)


def test_r2_edge_16_empty_cqe_buf_more_no_premature_recycle() raises:
    """R2-EDGE-16 regression: empty CQE with F_BUF_MORE must NOT set kernel_done or allow premature recycle.
    """
    var pool = UringBufRingState(
        bgid=0, ring_entries=4, buf_size=64, incremental=True
    )
    var f_empty_more = (
        IORING_CQE_F_BUFFER
        | IORING_CQE_F_BUF_MORE
        | (UInt32(0) << IORING_CQE_BUFFER_SHIFT)
    )
    var f_empty_final = IORING_CQE_F_BUFFER | (
        UInt32(0) << IORING_CQE_BUFFER_SHIFT
    )

    pool.on_cqe_buffer_empty(UInt16(0), f_empty_more)
    assert_false(
        pool.kernel_done[0],
        "empty CQE with F_BUF_MORE must keep kernel_done == False",
    )
    assert_false(pool.in_kernel_ring[0])
    assert_equal(pool.recycled_count(), 0)

    # Spurious recycle_buf when active_leases == 0 must be a no-op
    pool.recycle_buf(UInt16(0))
    assert_false(pool.in_kernel_ring[0])
    assert_equal(pool.recycled_count(), 0)

    # Final empty CQE without F_BUF_MORE marks kernel_done and recycles cleanly
    pool.on_cqe_buffer_empty(UInt16(0), f_empty_final)
    assert_true(pool.kernel_done[0])
    assert_true(pool.in_kernel_ring[0])
    assert_equal(pool.recycled_count(), 1)

    # Also verify via IoUringProactor.process_cqe(res=0, F_BUFFER | F_BUF_MORE)
    var proactor = IoUringProactor(ProactorConfig())
    proactor.init_synthetic_plan()
    var now_ns: UInt64 = 0
    var hits = 0
    var wh = _make_policy_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=hits).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var h_empty = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    var p_empty = Pointer(to=h_empty).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _ = proactor.process_cqe(UInt64(Int(p_empty)), Int32(0), f_empty_more, wh)
    assert_false(proactor.pbuf_pool.kernel_done[0])
    assert_false(proactor.pbuf_pool.in_kernel_ring[0])
    _ = proactor.process_cqe(UInt64(Int(p_empty)), Int32(0), f_empty_final, wh)
    assert_true(proactor.pbuf_pool.in_kernel_ring[0])
    assert_true(proactor.verify_zero_leaks())
    _pin_stack(h_empty)
    _pin_stack(hits)
    _pin_stack(now_ns)


def _r2_make_epoll_ev(events: UInt32, data: UInt64) -> epoll_event:
    comptime if CompilationTarget.is_x86():
        var ev = epoll_event_x86_64(events, data)
        return rebind[epoll_event](ev).copy()
    else:
        var ev = epoll_event_arm64(events, data)
        return rebind[epoll_event](ev)


def _r2_epoll_record_cb(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    op[].res = res
    op[].flags = flags
    op[].state = OpStateCode.DONE


struct _R2EpollReuseCtx(not Movable):
    var header: IntrusiveOpHeader
    var ep: MutPointer[EpollProactor, MutUnsafeUntrackedOrigin]
    var fd_b: Int32
    var reused_fd: Int32
    var closed_sa: sockaddr_in
    var conn_hdr: IntrusiveOpHeader
    var close_hdr: IntrusiveOpHeader

    def __init__(
        out self,
        ep: MutPointer[EpollProactor, MutUnsafeUntrackedOrigin],
        fd_b: Int32,
        closed_sa: sockaddr_in,
    ):
        self.header = IntrusiveOpHeader(OpKind.SEND, Self._on_fd_a_write)
        self.ep = ep
        self.fd_b = fd_b
        self.reused_fd = -1
        self.closed_sa = closed_sa.copy()
        self.conn_hdr = IntrusiveOpHeader(OpKind.CONNECT, _r2_epoll_record_cb)
        self.close_hdr = IntrusiveOpHeader(OpKind.CLOSE, _r2_epoll_record_cb)

    @staticmethod
    def _on_fd_a_write(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var ctx = op.unsafe_bitcast[Self]()
        ctx[].header.res = res
        ctx[].header.state = OpStateCode.DONE

        var cl_ptr = Pointer(to=ctx[].close_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        ctx[].ep[].submit_close(cl_ptr, ctx[].fd_b, worker)

        var new_raw = sys_socket(AF_INET, SOCK_STREAM, 0)
        _ = set_nonblocking(new_raw)
        ctx[].reused_fd = Int32(new_raw)

        var conn_ptr = Pointer(to=ctx[].conn_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var sa_ptr = (
            Pointer(to=ctx[].closed_sa)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        ctx[].ep[].submit_connect(
            conn_ptr,
            ctx[].reused_fd,
            sa_ptr,
            UInt32(size_of[sockaddr_in]()),
            worker,
        )


def _r2_make_loopback_pair() raises -> Tuple[Int32, Int32, Int32]:
    var lfd = sys_socket(AF_INET, SOCK_STREAM, 0)
    assert_true(lfd >= 0)
    assert_equal(set_reuseaddr(lfd, True), c_int(0))
    var sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    assert_equal(
        bind(
            lfd,
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        ),
        c_int(0),
    )
    assert_equal(listen(lfd, c_int(8)), c_int(0))
    var bound = sockaddr_in()
    var slen = c_uint(size_of[sockaddr_in]())
    assert_equal(
        getsockname(
            lfd,
            Pointer(to=bound).unsafe_bitcast[NoneType](),
            Pointer(to=slen),
        ),
        c_int(0),
    )
    var port = sockaddr_in_port(bound)
    var cfd = sys_socket(AF_INET, SOCK_STREAM, 0)
    assert_true(cfd >= 0)
    var dst = make_sockaddr_in_ipv4(UInt32(0x7F000001), port)
    assert_equal(
        connect(
            cfd,
            Pointer(to=dst).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        ),
        c_int(0),
    )
    var sfd = accept(lfd, None, None)
    assert_true(sfd >= 0)
    assert_equal(set_nonblocking(cfd), c_int(0))
    assert_equal(set_nonblocking(sfd), c_int(0))
    return (Int32(lfd), Int32(cfd), Int32(sfd))


def test_r2_edge_10_and_01_epoll_same_batch_close_reuse_and_rdhup() raises:
    """R2-EDGE-10 & R2-EDGE-01 regressions on EpollProactor: generation-gated batch dispatch & EPOLLRDHUP EOF.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var cfg = ProactorConfig()
    cfg.allow_epoll_fallback = True
    var ep = EpollProactor(cfg)
    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )

    # Part 1 (R2-EDGE-10): same-batch close + FD reuse drops stale EPOLLOUT
    var pair_a = _r2_make_loopback_pair()
    var pair_b = _r2_make_loopback_pair()
    var fd_a = pair_a[1]
    var fd_b = pair_b[1]

    # Bind & close an unused port for connect()
    var tmp_l = sys_socket(AF_INET, SOCK_STREAM, 0)
    assert_equal(set_reuseaddr(tmp_l, True), c_int(0))
    var tmp_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    assert_equal(
        bind(
            tmp_l,
            Pointer(to=tmp_sa).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        ),
        c_int(0),
    )
    var tmp_bound = sockaddr_in()
    var tmp_len = c_uint(size_of[sockaddr_in]())
    assert_equal(
        getsockname(
            tmp_l,
            Pointer(to=tmp_bound).unsafe_bitcast[NoneType](),
            Pointer(to=tmp_len),
        ),
        c_int(0),
    )
    var closed_sa = make_sockaddr_in_ipv4(
        UInt32(0x7F000001), sockaddr_in_port(tmp_bound)
    )
    _ = close(tmp_l)

    var ep_ptr = Pointer(to=ep).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var ctx = _R2EpollReuseCtx(ep_ptr, fd_b, closed_sa)

    var buf = _TestBuf[UInt8](32)
    var buf_ptr = buf.ptr()
    buf_ptr[unsafe_offset=0] = UInt8(0x44)
    var hdr_a = (
        Pointer(to=ctx)
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .unsafe_bitcast[IntrusiveOpHeader]()
    )
    hdr_a[].state = OpStateCode.SUBMITTED
    hdr_a[].user_tag = UInt32(fd_a)
    var slot_a = ep.adapter.fd_table.ensure_slot(fd_a)
    slot_a[].active = True
    slot_a[].write_ready = False
    slot_a[].push_write_waiter(
        PendingIo(
            Optional(hdr_a),
            Optional(buf_ptr.unsafe_bitcast[NoneType]()),
            1,
            0,
            OpKind.SEND,
        )
    )

    var gen_a = ep.adapter.fd_table.slot_gen(fd_a)
    var old_gen_b = ep.adapter.fd_table.slot_gen(fd_b)

    ep._events[0] = _r2_make_epoll_ev(
        EPOLLOUT, (UInt64(gen_a) << 32) | UInt64(UInt32(fd_a))
    )
    ep._events[1] = _r2_make_epoll_ev(
        EPOLLOUT, (UInt64(old_gen_b) << 32) | UInt64(UInt32(fd_b))
    )
    var n_disp = ep._process_epoll_events(2, worker)
    assert_equal(
        n_disp, 1, "stale EPOLLOUT event for reused fd_b must be dropped"
    )
    assert_equal(ctx.reused_fd, fd_b)
    if ctx.conn_hdr.state == OpStateCode.DONE:
        assert_true(
            ctx.conn_hdr.res < 0,
            "reused FD connect must never spuriously return 0",
        )
    else:
        var cptr = Pointer(to=ctx.conn_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        ep.submit_cancel(cptr)
        _ = ep.adapter.drain_canceled_and_file_completions(16, worker)

    # Part 2 (R2-EDGE-01): EPOLLIN | EPOLLRDHUP with 10 unread bytes drains 10B then returns 0 EOF
    var pair_c = _r2_make_loopback_pair()
    var cfd_c = pair_c[1]
    var sfd_c = pair_c[2]
    for i in range(10):
        buf_ptr[unsafe_offset=i] = UInt8(0x50 + i)
    assert_equal(
        send(c_int(cfd_c), buf_ptr.unsafe_bitcast[NoneType](), 10, c_int(0)), 10
    )
    _ = shutdown(c_int(cfd_c), SHUT_WR)
    _ = close(c_int(cfd_c))
    sleep(0.01)

    var slot_c = ep.adapter.fd_table.ensure_slot(sfd_c)
    slot_c[].active = True
    slot_c[].read_ready = False
    var gen_c = ep.adapter.fd_table.slot_gen(sfd_c)
    ep._events[0] = _r2_make_epoll_ev(
        EPOLLIN | EPOLLRDHUP, (UInt64(gen_c) << 32) | UInt64(UInt32(sfd_c))
    )
    _ = ep._process_epoll_events(1, worker)

    var rx = _TestBuf[UInt8](64)
    var rx_ptr = rx.ptr()
    var r1 = IntrusiveOpHeader(OpKind.RECV, _r2_epoll_record_cb)
    var r1_ptr = Pointer(to=r1).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    ep.submit_recv(r1_ptr, sfd_c, rx_ptr, 64, worker)
    assert_equal(r1.state, OpStateCode.DONE)
    assert_equal(r1.res, Int32(10))
    assert_equal(rx_ptr[unsafe_offset=0], UInt8(0x50))

    var r2 = IntrusiveOpHeader(OpKind.RECV, _r2_epoll_record_cb)
    var r2_ptr = Pointer(to=r2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    ep.submit_recv(r2_ptr, sfd_c, rx_ptr, 64, worker)
    assert_equal(r2.state, OpStateCode.DONE)
    assert_equal(
        r2.res,
        Int32(0),
        "second recv after EPOLLRDHUP drain must immediately return 0 EOF",
    )

    # Keep heap buffers & stack headers pinned past all raw-pointer / kernel uses
    buf.keep_alive()
    rx.keep_alive()
    _pin_stack(ep)
    _pin_stack(ctx)
    _pin_stack(r1)
    _pin_stack(r2)
    _pin_stack(now_ns)

    # Clean up all open sockets
    _ = close(c_int(ctx.reused_fd))
    _ = close(c_int(pair_a[0]))
    _ = close(c_int(pair_a[1]))
    _ = close(c_int(pair_a[2]))
    _ = close(c_int(pair_b[0]))
    _ = close(c_int(pair_b[2]))
    _ = close(c_int(pair_c[0]))
    _ = close(c_int(sfd_c))


# ===-----------------------------------------------------------------------===#
# 5. Live-Linux P0 Fix Verification (Synthetic Unit + Live Kernel Integration)
# ===-----------------------------------------------------------------------===#


def test_io_uring_p0_fixes_synthetic() raises:
    """Verifies fsync flag polarity, negative-len rejection, doorbell CQE state, and shard prep.
    """
    # 1. Inverted IORING_FSYNC_DATASYNC fix: full_sync=True -> 0, full_sync=False -> 1
    assert_equal(uring_fsync_op_flags(True), UInt32(0))
    assert_equal(uring_fsync_op_flags(False), IORING_FSYNC_DATASYNC)

    # 2. Negative lengths reject synchronously with IoError.INVAL without leaking _inflight_ops
    var proactor = IoUringProactor(ProactorConfig())
    proactor.init_synthetic_plan()
    var now_ns: UInt64 = 0
    var hits = 0
    var wh = _make_policy_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=hits).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var buf = _TestBuf[UInt8](16)
    var bp = buf.ptr()
    var ibp = bp.unsafe_mut_cast[False]().unsafe_origin_cast[
        ImmUnsafeUntrackedOrigin
    ]()

    var h_recv = IntrusiveOpHeader(OpKind.RECV, _std_policy_cb)
    proactor.submit_recv(
        Pointer(to=h_recv).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Int32(5),
        bp,
        -1,
        wh,
    )
    assert_equal(h_recv.res, IoError.INVAL.code)
    assert_equal(proactor._inflight_ops, 0)

    var h_send = IntrusiveOpHeader(OpKind.SEND, _std_policy_cb)
    proactor.submit_send(
        Pointer(to=h_send).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Int32(5),
        ibp,
        -16,
        wh,
    )
    assert_equal(h_send.res, IoError.INVAL.code)
    assert_equal(proactor._inflight_ops, 0)

    var h_fr = IntrusiveOpHeader(OpKind.READ_AT, _std_policy_cb)
    proactor.submit_file_read(
        Pointer(to=h_fr).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Int32(5),
        bp,
        -8,
        Int64(0),
        wh,
    )
    assert_equal(h_fr.res, IoError.INVAL.code)
    assert_equal(proactor._inflight_ops, 0)

    var h_fw = IntrusiveOpHeader(OpKind.WRITE_AT, _std_policy_cb)
    proactor.submit_file_write(
        Pointer(to=h_fw).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Int32(5),
        ibp,
        -4,
        Int64(0),
        wh,
    )
    assert_equal(h_fw.res, IoError.INVAL.code)
    assert_equal(proactor._inflight_ops, 0)
    assert_equal(hits, 4)

    # 3. Doorbell CQE clears _doorbell_armed and increments doorbell_wake_events
    proactor._doorbell_armed = True
    var db_user = proactor.process_cqe(
        URING_DOORBELL_USER_DATA, Int32(1), UInt32(0), wh
    )
    assert_false(db_user)
    assert_false(proactor._doorbell_armed)
    assert_equal(proactor.doorbell_wake_events, 1)

    # 4. CoreShard[IoUringProactor] prepares shard auto-init & idempotent init_for_shard
    var shard = CoreShard[IoUringProactor](shard_id=UInt16(0))
    assert_true(shard.proactor_ref()._auto_init_shard)
    assert_true(proactor.verify_zero_leaks())
    buf.keep_alive()
    _pin_stack(h_recv)
    _pin_stack(h_send)
    _pin_stack(h_fr)
    _pin_stack(h_fw)
    _pin_stack(hits)
    _pin_stack(now_ns)


def _linux_uring_available() raises -> Bool:
    """Probes whether live `io_uring_setup` is allowed on this Linux kernel (False under seccomp EPERM).
    """
    comptime if not CompilationTarget.is_linux():
        return False
    else:
        var probe = IoUringProactor(ProactorConfig())
        try:
            probe.init_for_shard(0)
            probe.shutdown_cleanup()
            return True
        except err:
            probe.shutdown_cleanup()
            if err == IoError.EPOLL_FALLBACK_REQUIRED:
                return False
            raise err


@fieldwise_init
struct _UringDoorbellThreadArg(Copyable, Movable):
    var doorbell: DoorbellHandle


def _uring_doorbell_waker_thread(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_UringDoorbellThreadArg]()
    var waited = 0
    while (
        a[].doorbell.park_state[].load[ordering=.acquire]() != PARK_PARKED
        and waited < 500
    ):
        sleep(0.001)
        waited += 1
    sleep(0.005)
    a[].doorbell.ring_if_parked()
    return arg


def test_live_linux_io_uring_core_shard_tcp_and_fs() raises:
    """Live Linux integration test: CoreShard auto-init, single-shot accept/recv_buffered, fsync, zero leaks.
    """
    if not _linux_uring_available():
        return

    var path = String("/tmp/perno_uring_policy_fs_test.dat")
    var shard = CoreShard[IoUringProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _tcp_and_fs(
        mut io: FiberIo[IoUringProactor],
    ) raises {imm path} -> Tuple[Int, Int]:
        var total_echoed = 0
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var addr = listener[].local_addr()
            var stop_src = StopSource()
            var srv_grp = IoGroup.for_io(io)

            def _accept_loop(
                mut sio: FiberIo[IoUringProactor], var tok: StopToken
            ) raises {var listener, mut total_echoed}:
                var conn_grp = IoGroup.for_io(sio)
                var accept_err = IoError.OK
                while True:
                    var stream: TcpStream
                    try:
                        stream = listener[].accept_stoppable(sio, tok)
                    except err:
                        if err == IoError.STOPPED or err == IoError.CANCELED:
                            break
                        accept_err = err
                        break

                    def _echo_conn(
                        mut cio: FiberIo[IoUringProactor],
                        var conn: TcpStream,
                    ) raises {mut total_echoed}:
                        with conn^.closing(cio) as c:
                            var rstream = c[].recv_stream()
                            while case .some(var chunk) = rstream.next_scoped(
                                cio
                            ):
                                with chunk^ as data:
                                    total_echoed += c[].send_all(cio, data)

                    conn_grp.spawn(sio, stream^, _echo_conn)
                conn_grp^.wait_all_raising(sio)
                if accept_err != IoError.OK:
                    raise accept_err

            srv_grp.spawn(io, stop_src.token(), _accept_loop)

            var cli_err: Optional[Error] = None
            try:
                var cli_grp = IoGroup.for_io(io)
                for idx in range(3):

                    def _client(
                        mut cio: FiberIo[IoUringProactor],
                        var target: Tuple[Int, SockAddr],
                    ) raises:
                        with TcpStream.connect(cio, target[1]).closing(
                            cio
                        ) as cli:
                            var msg = String(t"uring-cli-{target[0]}")
                            _ = cli[].send_all(cio, msg)
                            var reply = List[UInt8](
                                length=msg.byte_length(), fill=UInt8(0)
                            )
                            cli[].recv_exact(cio, Span(reply))
                            assert_equal(
                                StringSpan(unsafe_from_utf8=Span(reply)), msg
                            )

                    cli_grp.spawn(io, (idx, addr.copy()), _client)

                cli_grp^.wait_all_raising(io)
            except err:
                cli_err = err^

            _ = stop_src.request_stop(io.worker())
            if Bool(cli_err):
                try:
                    srv_grp^.wait_all_raising(io)
                except:
                    pass
                _pin_stack(stop_src)
                _pin_stack(total_echoed)
                if case .some(var e) = cli_err^:
                    raise e^
            else:
                srv_grp^.wait_all_raising(io)
                _pin_stack(stop_src)
                _pin_stack(total_echoed)
                assert_true(stop_src.stop_requested())

        var opts = OpenOptions.read_write_create().with_mode(0o600)
        var payload: StringSpan = "io_uring-fsync-ok"
        with File.open(io, path, opts).closing(io) as f:
            _ = f[].write_all_at(io, 0, payload)
            f[].sync_all(io, full_sync=True)
            f[].sync_all(io, full_sync=False)
        var file_bytes: Int
        with File.open_read(io, path).closing(io) as fro:
            var rd = List[UInt8](length=payload.byte_length(), fill=UInt8(0))
            fro[].read_exact_at(io, 0, Span(rd))
            assert_equal(StringSpan(unsafe_from_utf8=Span(rd)), payload)
            file_bytes = len(rd)

        return (total_echoed, file_bytes)

    try:
        var res = exec.run_fiber(_tcp_and_fs)
        assert_equal(res[0], 3 * 11)
        assert_equal(res[1], 17)
        assert_true(shard.proactor_ref().initialized)
        assert_true(shard.proactor_ref().ring_fd >= 0)
        assert_true(shard.proactor_ref().verify_zero_leaks())
    finally:
        if exists(path):
            try:
                remove(path)
            except:
                pass


def test_live_linux_io_uring_doorbell_and_runtime() raises:
    """Live Linux integration test: cross-thread POLL_ADD doorbell wake & multi-shard Runtime.
    """
    if not _linux_uring_available():
        return

    # 1. Cross-thread doorbell wake on parked IoUringProactor.poll_and_wait
    var proactor = IoUringProactor(ProactorConfig())
    proactor.init_for_shard(0)
    var park_state = Atomic[UInt8](PARK_RUNNING)
    var db = proactor.make_doorbell(
        Pointer(to=park_state).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var arg = _UringDoorbellThreadArg(db.copy())
    _pin_stack(park_state)
    _pin_stack(arg)
    var clock = CalibratedClock()
    var t0 = clock.now_ns()
    var th = Thread.spawn(
        _uring_doorbell_waker_thread,
        Pointer(to=arg)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )

    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var n = 0
    try:
        var rounds = 0
        while proactor.doorbell_wake_events == 0 and rounds < 8:
            park_state.store[ordering=.release](PARK_PARKED)
            fence[ordering=.sequential]()
            n += proactor.poll_and_wait(Optional(UInt64(3_000_000_000)), wh)
            park_state.store[ordering=.relaxed](PARK_RUNNING)
            rounds += 1
    finally:
        park_state.store[ordering=.release](PARK_RUNNING)
        _ = th.join()
        _pin_stack(park_state)
        _pin_stack(arg)
        _pin_stack(wh)
        _pin_stack(now_ns)
        _pin_stack(proactor)
    var elapsed_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    var woke_events = proactor.doorbell_wake_events
    proactor.shutdown_cleanup()
    _pin_stack(proactor)
    assert_true(n >= 1, "doorbell poll_and_wait must wake on eventfd write")
    assert_true(woke_events >= 1)
    assert_true(
        elapsed_ms < 1500.0,
        String(t"doorbell wake took too long: {elapsed_ms} ms"),
    )

    # 2. Multi-shard Runtime[IoUringProactor] compute + run_fiber TCP echo
    var computed: Int
    var echoed: Int
    with Runtime[IoUringProactor](RuntimeConfig(num_p_shards=2)) as rt:

        def _compute_fn(mut ctx: ComputeCtx) -> Int:
            def _l(mut c: ComputeCtx) -> Int:
                return 20

            def _r(mut c: ComputeCtx) -> Int:
                return 22

            var p = ctx.join_pure(_l, _r)
            return p[0] + p[1]

        computed = rt[].compute(_compute_fn)

        def _rt_tcp(mut io: FiberIo[IoUringProactor]) raises -> Int:
            with TcpListener.bind(io, SockAddr.localhost(0)).closing(
                io
            ) as listener:
                var addr = listener[].local_addr()
                var stop_src = StopSource()
                var grp = IoGroup.for_io(io)
                var got = 0

                def _srv(
                    mut sio: FiberIo[IoUringProactor], var tok: StopToken
                ) raises {var listener, mut got}:
                    var stream: TcpStream
                    try:
                        stream = listener[].accept_stoppable(sio, tok)
                    except err:
                        if err == IoError.STOPPED or err == IoError.CANCELED:
                            return
                        raise err
                    with stream^.closing(sio) as conn:
                        var rs = conn[].recv_stream()
                        while case .some(var chunk) = rs.next_scoped(sio):
                            with chunk^ as data:
                                got += conn[].send_all(sio, data)

                grp.spawn(io, stop_src.token(), _srv)
                var cli_err: Optional[Error] = None
                try:
                    with TcpStream.connect(io, addr).closing(io) as cli:
                        _ = cli[].send_all(io, "rt-uring")
                        var rx = List[UInt8](length=8, fill=UInt8(0))
                        cli[].recv_exact(io, Span(rx))
                        assert_equal(
                            StringSpan(unsafe_from_utf8=Span(rx)), "rt-uring"
                        )
                except err:
                    cli_err = err^

                _ = stop_src.request_stop(io.worker())
                if Bool(cli_err):
                    try:
                        grp^.wait_all_raising(io)
                    except:
                        pass
                    _pin_stack(stop_src)
                    _pin_stack(got)
                    if case .some(var e) = cli_err^:
                        raise e^
                else:
                    grp^.wait_all_raising(io)
                    _pin_stack(stop_src)
                    _pin_stack(got)
                return got

        echoed = rt[].run_fiber(_rt_tcp)

    assert_equal(computed, 42)
    assert_equal(echoed, 8)


def test_live_linux_io_uring_fixed_fd_checked_and_close() raises:
    """Live Linux integration test: invalid fixed FD rejected & submit_close closes OS FD cleanly.
    """
    if not _linux_uring_available():
        return

    var proactor = IoUringProactor(ProactorConfig())
    proactor.init_for_shard(0)

    var raw_fd: c_int = -1
    var raw_fd_submitted = False
    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var cl_hdr = IntrusiveOpHeader(OpKind.CLOSE, _r2_epoll_record_cb)
    try:
        # Registering an invalid FD must fail cleanly without corrupting slot tables
        var bad_slot = proactor.register_fixed_fd(Int32(99999))
        assert_equal(bad_slot, Int32(-1))
        assert_equal(proactor.lookup_fixed_slot(Int32(99999)), Int32(-1))

        # Register a real socket FD, then close via submit_close -> slot released & OS FD closed
        raw_fd = sys_socket(AF_INET, SOCK_STREAM, 0)
        assert_true(raw_fd >= 0)
        var slot = proactor.register_fixed_fd(Int32(raw_fd))
        assert_true(slot >= 0)
        assert_equal(proactor.lookup_fixed_slot(Int32(raw_fd)), slot)

        var cl_ptr = Pointer(to=cl_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _pin_stack(cl_hdr)
        _pin_stack(wh)
        _pin_stack(now_ns)
        proactor.submit_close(cl_ptr, Int32(raw_fd), wh)
        raw_fd_submitted = True
        assert_equal(proactor.lookup_fixed_slot(Int32(raw_fd)), Int32(-1))
        _ = proactor.flush_sq()
        var rounds = 0
        while cl_hdr.state != OpStateCode.DONE and rounds < 32:
            _ = proactor.poll_and_wait(Optional(UInt64(10_000_000)), wh)
            rounds += 1
        _pin_stack(cl_hdr)
        _pin_stack(wh)
        _pin_stack(now_ns)
        assert_equal(cl_hdr.state, OpStateCode.DONE)
        assert_equal(cl_hdr.res, Int32(0))
        # OS FD must actually be closed (no OS-FD leak)
        assert_equal(close(raw_fd), c_int(-1))
        assert_true(proactor.verify_zero_leaks())
    finally:
        if raw_fd >= 0 and not raw_fd_submitted:
            _ = close(raw_fd)
        proactor.shutdown_cleanup()
        _pin_stack(cl_hdr)
        _pin_stack(wh)
        _pin_stack(now_ns)
        _pin_stack(proactor)


def test_wave1_uring_and_epoll_fused_sq_and_configurable_pool() raises:
    """Wave 1: fused `io_uring` `should_flush_sq()` batch watermark (`10.4`),
    `retain_buf` lease refcounting (`13.3`), configurable `EpollProactor` pool (`2.8`),
    and single-ADD kernel interest tracking (`10.5`)."""
    # 1. IoUringProactor fused SQ batch watermark (should_flush_sq False below watermark)
    var uring = IoUringProactor(ProactorConfig())
    uring.init_synthetic_plan()
    uring._sq_entries = UInt32(256)
    uring._sq_unsubmitted = UInt32(1)
    assert_false(
        uring.should_flush_sq(),
        "1 pending SQE must defer to poll_and_wait fused io_uring_enter",
    )
    uring._sq_unsubmitted = UInt32(63)
    assert_false(uring.should_flush_sq())
    uring._sq_unsubmitted = UInt32(64)
    assert_true(uring.should_flush_sq())

    # 2. UringBufRingState retain_buf refcount cloning (1 -> 2 -> 1 -> 0)
    uring.pbuf_pool.on_cqe_buffer(UInt16(0), UInt32(0), Int32(32))
    assert_equal(uring.active_lease_total(), 1)
    assert_true(uring.retain_buf(UInt16(0), UInt16(0), UInt32(0)))
    assert_equal(uring.active_lease_total(), 2)
    uring.recycle_buf(UInt16(0), UInt16(0), UInt32(0))
    assert_equal(uring.active_lease_total(), 1)
    uring.recycle_buf(UInt16(0), UInt16(0), UInt32(0))
    assert_equal(uring.active_lease_total(), 0)
    # retain_buf on unleased bid returns False
    assert_false(uring.retain_buf(UInt16(0), UInt16(0), UInt32(0)))

    # 3. EpollProactor configurable readiness buffer pool + single-ADD kernel interest
    var ecfg = ProactorConfig(
        pbuf_ring_entries=UInt32(16),
        pbuf_size=UInt32(512),
        allow_epoll_fallback=True,
    )
    var ep = EpollProactor.create_checked(ecfg)
    assert_equal(ep.adapter.buf_count(), 16)
    assert_equal(ep.adapter.buf_size(), 512)
    assert_equal(ep.init_error(), IoError.OK)
    # Non-listener stream FD arms both EPOLLIN|EPOLLOUT in kernel on first ARM_READ
    _ = ep.adapter.fd_table.ensure_slot(Int32(7), is_listener=False)
    ep._apply_arm_mask(Int32(7), ReadinessArmMask.ARM_READ.bits)
    assert_equal(ep.epoll_read_arm_count, 1)
    assert_equal(ep.epoll_write_arm_count, 0)
    assert_true((ep._kernel_interest[7] & EPOLLIN) != 0)
    assert_true((ep._kernel_interest[7] & EPOLLOUT) != 0)
    # Listener FD must NOT speculatively arm EPOLLOUT
    _ = ep.adapter.fd_table.ensure_slot(Int32(8), is_listener=True)
    ep._apply_arm_mask(Int32(8), ReadinessArmMask.ARM_READ.bits)
    assert_true((ep._kernel_interest[8] & EPOLLIN) != 0)
    assert_true((ep._kernel_interest[8] & EPOLLOUT) == 0)


struct _SignalWakeArgs(Defaultable, Movable):
    var watcher_addr: UInt
    var delay_sec: Float64

    def __init__(out self):
        self.watcher_addr = UInt(0)
        self.delay_sec = 0.0

    def __init__(out self, watcher_addr: UInt, delay_sec: Float64):
        self.watcher_addr = watcher_addr
        self.delay_sec = delay_sec


def _signal_waker_thread_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    var args_ptr = arg.unsafe_bitcast[_SignalWakeArgs]()
    if args_ptr[].delay_sec > 0.0:
        sleep(args_ptr[].delay_sec)
    var watcher_ptr = MutPointer[SignalWatcher, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(args_ptr[].watcher_addr)
    )
    watcher_ptr[].wake()
    return arg


def _query_sigaction_handler(sig: c_int) -> UInt:
    var old_act = sigaction_t()
    var old_ptr = (
        Pointer(to=old_act)
        .unsafe_bitcast[sigaction_t]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var rc = sigaction(sig, None, Optional(old_ptr))
    var handler: UInt = 0
    if rc == 0:
        comptime if CompilationTarget.is_macos():
            handler = (
                Pointer(to=old_act)
                .unsafe_bitcast[sigaction_macos_t]()[]
                .handler
            )
        else:
            handler = (
                Pointer(to=old_act)
                .unsafe_bitcast[sigaction_linux_t]()[]
                .handler
            )
    _ = old_act
    return handler


def test_signal_abi_and_set_ops() raises:
    verify_signal_abi()

    comptime if CompilationTarget.is_macos():
        assert_equal(SIGUSR1, c_int(30))
        assert_equal(SIGUSR2, c_int(31))
    else:
        assert_equal(SIGUSR1, c_int(10))
        assert_equal(SIGUSR2, c_int(12))

    var empty = SignalSet()
    assert_true(empty.is_empty())
    assert_false(empty.contains(SIGINT))
    assert_false(empty.contains(c_int(0)))
    assert_false(empty.contains(c_int(-1)))
    assert_false(empty.contains(c_int(65)))

    var custom = SignalSet()
    custom.add(c_int(0))
    custom.add(c_int(65))
    assert_true(custom.is_empty())
    custom.add(SIGUSR1)
    custom.add(SIGUSR2)
    assert_false(custom.is_empty())
    assert_true(custom.contains(SIGUSR1))
    assert_true(custom.contains(SIGUSR2))
    assert_false(custom.contains(SIGTERM))

    var copied = custom.copy()
    assert_true(copied == custom)
    copied.remove(SIGUSR2)
    assert_false(copied.contains(SIGUSR2))
    assert_true(copied.contains(SIGUSR1))
    assert_false(copied == custom)

    var dflt = SignalSet.shutdown_default()
    assert_true(dflt.contains(SIGINT))
    assert_true(dflt.contains(SIGTERM))
    assert_true(dflt.contains(SIGHUP))
    assert_false(dflt.contains(SIGUSR1))
    assert_false(dflt.contains(SIGUSR2))

    var mask_set = SignalSet()
    mask_set.add(SIGUSR1)
    assert_true(block_signals_current_thread(mask_set))
    assert_true(unblock_signals_current_thread(mask_set))
    assert_equal(pthread_kill(pthread_self(), c_int(0)), c_int(0))


def _run_signal_watcher_round_trip(set: SignalSet) raises:
    var watcher = SignalWatcher(set)
    assert_equal(watcher.received_count(), UInt64(0))
    assert_equal(watcher.try_take(), c_int(0))

    # Timed wait with no signal returns 0 without incrementing received_count.
    assert_equal(watcher.wait(25), c_int(0))
    assert_equal(watcher.received_count(), UInt64(0))

    # Deliver SIGUSR1 and verify wait() observes it.
    comptime if CompilationTarget.is_linux():
        assert_equal(pthread_kill(pthread_self(), SIGUSR1), c_int(0))
    else:
        # Darwin kqueue EVFILT_SIGNAL observes process-directed signals.
        assert_equal(kill(getpid(), SIGUSR1), c_int(0))

    var got = watcher.wait(2000)
    assert_equal(got, SIGUSR1)
    assert_equal(watcher.received_count(), UInt64(1))
    assert_equal(watcher.try_take(), c_int(0))

    # Second round trip via kill(getpid(), SIGUSR1).
    assert_equal(kill(getpid(), SIGUSR1), c_int(0))
    var got2 = watcher.wait(2000)
    assert_equal(got2, SIGUSR1)
    assert_equal(watcher.received_count(), UInt64(2))


def _run_linux_unblocked_usr2_round_trip(set2: SignalSet) raises:
    var watcher2 = SignalWatcher(set2)
    assert_equal(pthread_kill(pthread_self(), SIGUSR2), c_int(0))
    assert_equal(watcher2.wait(2000), SIGUSR2)
    assert_equal(watcher2.received_count(), UInt64(1))


def test_signal_watcher_round_trip_timeout_and_restore() raises:
    var set = SignalSet()
    set.add(SIGUSR1)

    var orig_handler = _query_sigaction_handler(SIGUSR1)
    assert_true(block_signals_current_thread(set))
    try:
        _run_signal_watcher_round_trip(set)
        # Prior sigaction disposition must be restored by SignalWatcher.__deinit__.
        assert_equal(_query_sigaction_handler(SIGUSR1), orig_handler)
    finally:
        _ = unblock_signals_current_thread(set)

    comptime if CompilationTarget.is_linux():
        # Verify Linux unblocked-thread fallback sigaction -> self-pipe path.
        var set2 = SignalSet()
        set2.add(SIGUSR2)
        _ = unblock_signals_current_thread(set2)
        var orig_usr2 = _query_sigaction_handler(SIGUSR2)
        _run_linux_unblocked_usr2_round_trip(set2)
        assert_equal(_query_sigaction_handler(SIGUSR2), orig_usr2)


def test_signal_watcher_cross_thread_wake() raises:
    var set = SignalSet()
    set.add(SIGUSR1)

    var watcher = SignalWatcher(set)

    # Pre-wait wake() must be latched and returned once as -1.
    watcher.wake()
    assert_equal(watcher.try_take(), c_int(-1))
    assert_equal(watcher.try_take(), c_int(0))
    assert_equal(watcher.received_count(), UInt64(0))

    # Concurrent wake() from another OS thread must unblock wait() with -1.
    var w_addr = UInt(
        Int(Pointer(to=watcher).unsafe_origin_cast[MutUnsafeUntrackedOrigin]())
    )
    var args = _SignalWakeArgs(w_addr, 0.03)
    var args_ptr = (
        Pointer(to=args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var th = Thread.spawn(_signal_waker_thread_entry, args_ptr)
    var wake_rc = watcher.wait(5000)
    assert_equal(th.join(), Int32(0))
    _ = args
    assert_equal(wake_rc, c_int(-1))
    assert_equal(watcher.received_count(), UInt64(0))
    assert_equal(watcher.try_take(), c_int(0))


def test_probe_linux_proactor_kind_host() raises:
    comptime if CompilationTarget.is_linux():
        # With explicit opt-in, probe must always succeed with IO_URING or EPOLL
        # on Linux >= 5.15 without allocating rings or proactors.
        var fallback_cfg = ProactorConfig(allow_epoll_fallback=True)
        var kind = probe_linux_proactor_kind(fallback_cfg)
        assert_true(
            kind == LinuxProactorKind.IO_URING
            or kind == LinuxProactorKind.EPOLL
        )

        # Strict LD-3 probe (allow_epoll_fallback=False): returns IO_URING when
        # available, EPOLL only if PERNO_ALLOW_EPOLL_FALLBACK=1, else raises
        # IoError.EPOLL_FALLBACK_REQUIRED.
        var strict_cfg = ProactorConfig(allow_epoll_fallback=False)
        var strict_ok = False
        var strict_kind = LinuxProactorKind.IO_URING
        var strict_err = IoError.OK
        try:
            strict_kind = probe_linux_proactor_kind(strict_cfg)
            strict_ok = True
        except err:
            strict_err = err
        if strict_ok:
            if should_allow_epoll_fallback(strict_cfg):
                assert_true(
                    strict_kind == LinuxProactorKind.IO_URING
                    or strict_kind == LinuxProactorKind.EPOLL
                )
            else:
                assert_equal(strict_kind, LinuxProactorKind.IO_URING)
        else:
            assert_equal(strict_err, IoError.EPOLL_FALLBACK_REQUIRED)
    else:
        # On non-Linux hosts (macOS), probe_linux_proactor_kind compiles and
        # raises IoError.NOT_SUPPORTED as documented.
        var err_default = IoError.OK
        try:
            _ = probe_linux_proactor_kind(ProactorConfig())
        except err:
            err_default = err
        assert_equal(err_default, IoError.NOT_SUPPORTED)

        var err_fallback = IoError.OK
        try:
            _ = probe_linux_proactor_kind(
                ProactorConfig(allow_epoll_fallback=True)
            )
        except err:
            err_fallback = err
        assert_equal(err_fallback, IoError.NOT_SUPPORTED)


from perno.sys.socket import msghdr


def test_wave3_uring_and_epoll_udp_pipe_submissions() raises:
    """Gap 2.2 + 2.7: Verifies `IoUringProactor` & `EpollProactor` `submit_recv_from`,
    `submit_send_to`, `submit_pipe_read`, and `submit_pipe_write` contracts."""
    var now_ns: UInt64 = 1_000_000
    var cb_hits = 0
    var wh = _make_policy_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=cb_hits).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )

    var uring = IoUringProactor(ProactorConfig())
    uring.init_synthetic_plan()
    var msg = msghdr()
    var msg_ptr = Pointer(to=msg).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var buf = Array[UInt8, 16](fill=UInt8(0))
    var bp = buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    # 1. IoUringProactor submit_recv_from & submit_send_to
    var rf_hdr = IntrusiveOpHeader(OpKind.NOP, _std_policy_cb)
    var rfp = Pointer(to=rf_hdr).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    uring.submit_recv_from(rfp, Int32(5), msg_ptr, wh)
    assert_equal(rf_hdr.op_kind, OpKind.RECV_FROM)
    assert_equal(rf_hdr.state, OpStateCode.SUBMITTED)
    assert_equal(uring._inflight_ops, 1)
    assert_true(uring.process_cqe(UInt64(Int(rfp)), Int32(12), UInt32(0), wh))
    assert_equal(rf_hdr.state, OpStateCode.DONE)
    assert_equal(rf_hdr.res, Int32(12))

    var st_hdr = IntrusiveOpHeader(OpKind.NOP, _std_policy_cb)
    var stp = Pointer(to=st_hdr).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    uring.submit_send_to(stp, Int32(5), msg_ptr, wh)
    assert_equal(st_hdr.op_kind, OpKind.SEND_TO)
    assert_equal(st_hdr.state, OpStateCode.SUBMITTED)
    assert_true(uring.process_cqe(UInt64(Int(stp)), Int32(12), UInt32(0), wh))
    assert_equal(st_hdr.res, Int32(12))

    # 2. IoUringProactor submit_pipe_read / submit_pipe_write + negative length guard
    var pr_hdr = IntrusiveOpHeader(OpKind.NOP, _std_policy_cb)
    var prp = Pointer(to=pr_hdr).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    uring.submit_pipe_read(prp, Int32(6), bp, 16, wh)
    assert_equal(pr_hdr.op_kind, OpKind.RECV)
    assert_true(uring.process_cqe(UInt64(Int(prp)), Int32(8), UInt32(0), wh))
    assert_equal(pr_hdr.res, Int32(8))

    var pw_hdr = IntrusiveOpHeader(OpKind.NOP, _std_policy_cb)
    var pwp = Pointer(to=pw_hdr).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    uring.submit_pipe_write(pwp, Int32(6), bp.unsafe_mut_cast[False](), -1, wh)
    assert_equal(pw_hdr.res, IoError.INVAL.code)
    assert_equal(uring._inflight_ops, 0)
    assert_true(uring.verify_zero_leaks())

    # 3. EpollProactor negative FD rejection on recv_from / send_to / pipe_read / pipe_write
    var ep = EpollProactor(ProactorConfig(allow_epoll_fallback=True))
    var ep_hdr = IntrusiveOpHeader(OpKind.NOP, _std_policy_cb)
    var epp = Pointer(to=ep_hdr).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    ep.submit_recv_from(epp, Int32(-1), msg_ptr, wh)
    assert_equal(ep_hdr.res, IoError.BADF.code)

    ep_hdr = IntrusiveOpHeader(OpKind.NOP, _std_policy_cb)
    ep.submit_send_to(epp, Int32(-1), msg_ptr, wh)
    assert_equal(ep_hdr.res, IoError.BADF.code)

    ep_hdr = IntrusiveOpHeader(OpKind.NOP, _std_policy_cb)
    ep.submit_pipe_read(epp, Int32(-1), bp, 16, wh)
    assert_equal(ep_hdr.res, IoError.BADF.code)

    ep_hdr = IntrusiveOpHeader(OpKind.NOP, _std_policy_cb)
    ep.submit_pipe_write(epp, Int32(-1), bp.unsafe_mut_cast[False](), 16, wh)
    assert_equal(ep_hdr.res, IoError.BADF.code)

    _ = msg
    _ = buf
    _pin_stack(cb_hits)
    _pin_stack(now_ns)


def test_p2_m3_sim_proactor_configurable_pbuf_pool() raises:
    """Gap 2.8: `SimProactor` honors `ProactorConfig.pbuf_ring_entries` & `pbuf_size`
    with List-backed storage sized once in `__init__` (surpassing legacy 64-buf limit).
    """
    # 1. ProactorConfig power-of-two rounding & clamping validation
    assert_equal(
        ProactorConfig(
            pbuf_ring_entries=UInt32(100), pbuf_size=UInt32(512)
        ).validated_sim_pbuf_entries(),
        128,
    )
    assert_equal(
        ProactorConfig(
            pbuf_ring_entries=UInt32(256), pbuf_size=UInt32(2048)
        ).validated_sim_pbuf_entries(),
        256,
    )
    assert_equal(
        ProactorConfig(
            pbuf_ring_entries=UInt32(32768), pbuf_size=UInt32(64)
        ).validated_uring_pbuf_entries(),
        32768,
    )
    assert_equal(
        ProactorConfig(
            pbuf_ring_entries=UInt32(50000), pbuf_size=UInt32(64)
        ).validated_uring_pbuf_entries(),
        32768,
    )
    assert_equal(
        ProactorConfig(
            pbuf_ring_entries=UInt32(0), pbuf_size=UInt32(0)
        ).validated_pbuf_size(),
        4096,
    )

    # 2. Custom SimProactor(pbuf_ring_entries=256, pbuf_size=2048): hold > 64 concurrent leases
    var cfg = ProactorConfig(
        pbuf_ring_entries=UInt32(256), pbuf_size=UInt32(2048)
    )
    var sim = SimProactor(seed=UInt64(2028), config=cfg)
    assert_equal(sim.buf_count(), 256)
    assert_equal(sim.buf_size(), 2048)

    var now_ns: UInt64 = 0
    var hits = 0
    var wh = _make_policy_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=hits).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var pair = sim.create_socket_pair()
    var fd_a = pair[0]
    var fd_b = pair[1]

    var hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    var hp = Pointer(to=hdr).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var leases = List[BufLease](capacity=256)
    var msg = Array[UInt8, 16](fill=UInt8(0))
    var msg_ptr = msg.unsafe_ptr()

    def _drop_sim_lease(var l: BufLease) {mut sim}:
        l^.release(sim)

    var got_257_nobufs: Bool
    var active_peak: Int
    var alloc_peak: Int
    try:
        # Acquire 256 concurrent BufLeases (> legacy SIM_BUF_COUNT=64!) without exhaustion
        for i in range(256):
            msg_ptr[unsafe_offset=0] = UInt8(i & 0xFF)
            msg_ptr[unsafe_offset=1] = UInt8((i >> 4) & 0xFF)
            sim.push_rx_bytes(fd_b, msg_ptr, 16)
            hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
            sim.submit_recv_buffered(hp, fd_b, UInt16(0), wh)
            while hdr.state != OpStateCode.DONE:
                _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), wh)
            var lease = sim.take_lease_or_raise(UInt16(0), hdr.res, hdr.flags)
            var l_len = lease.len
            var l_b0 = lease.ptr[unsafe_offset=0]
            leases.append(lease^)
            assert_equal(l_len, 16)
            assert_equal(l_b0, UInt8(i & 0xFF))

        active_peak = sim.active_lease_total()
        alloc_peak = sim.allocated_slabs

        # 257th concurrent buffered recv must report IoError.NO_BUFS
        sim.push_rx_bytes(fd_b, msg_ptr, 16)
        hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
        sim.submit_recv_buffered(hp, fd_b, UInt16(0), wh)
        while hdr.state != OpStateCode.DONE:
            _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), wh)
        got_257_nobufs = hdr.res == IoError.NO_BUFS.code
    finally:
        leases^.deinit_with(_drop_sim_lease)

    assert_equal(active_peak, 256)
    assert_equal(alloc_peak, 256)
    assert_true(got_257_nobufs)
    assert_equal(sim.active_lease_total(), 0)
    assert_true(sim.verify_zero_leaks())

    # Pool must immediately serve the remaining queued 16B after recycling
    hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    sim.submit_recv_buffered(hp, fd_b, UInt16(0), wh)
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), wh)
    var recovered = sim.take_lease_or_raise(UInt16(0), hdr.res, hdr.flags)
    with recovered^.scope(sim) as rec_span:
        assert_equal(len(rec_span), 16)

    sim.close_fd(fd_a)
    sim.close_fd(fd_b)
    assert_true(sim.verify_invariants())

    # 3. Non-power-of-2 SimProactor config rounds up & clamps buffered recv to custom pbuf_size
    var odd_sim = SimProactor(
        seed=UInt64(77),
        config=ProactorConfig(
            pbuf_ring_entries=UInt32(100), pbuf_size=UInt32(512)
        ),
    )
    assert_equal(odd_sim.buf_count(), 128)
    assert_equal(odd_sim.buf_size(), 512)
    var odd_pair = odd_sim.create_socket_pair()
    var big_tx = List[UInt8](length=1024, fill=UInt8(0x5A))
    odd_sim.push_rx_bytes(odd_pair[1], big_tx.unsafe_ptr(), 1024)
    hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    odd_sim.submit_recv_buffered(hp, odd_pair[1], UInt16(0), wh)
    while hdr.state != OpStateCode.DONE:
        _ = odd_sim.poll_and_wait(Optional(UInt64(1_000_000)), wh)
    var odd_lease = odd_sim.take_lease_or_raise(UInt16(0), hdr.res, hdr.flags)
    with odd_lease^.scope(odd_sim) as odd_span:
        assert_equal(len(odd_span), 512)
    odd_sim.close_fd(odd_pair[0])
    odd_sim.close_fd(odd_pair[1])
    assert_true(odd_sim.verify_invariants())

    _pin_stack(hdr)
    _pin_stack(msg)
    _pin_stack(hits)
    _pin_stack(now_ns)


def test_p2_m3_uring_pbuf_ring_32768_cap_and_footprint() raises:
    """Gap 2.8: `IoUringProactor` / `UringBufRingState` supports up to 32,768 entries
    with power-of-two clamping and small default footprints."""
    assert_equal(URING_MAX_PBUF_ENTRIES, 32768)

    # 1. Power-of-two rounding & 32,768 cap clamping
    var p_round = UringBufRingState(
        bgid=0, ring_entries=20000, buf_size=64, incremental=True
    )
    assert_equal(p_round.ring_entries, 32768)
    assert_equal(p_round._ring_mask, 32767)

    var p_clamp = UringBufRingState(
        bgid=0, ring_entries=65536, buf_size=64, incremental=True
    )
    assert_equal(p_clamp.ring_entries, 32768)

    # 2. Small config keeps tiny buffer footprint
    var p_small = IoUringProactor(
        ProactorConfig(pbuf_ring_entries=UInt32(16), pbuf_size=UInt32(64))
    )
    p_small.init_synthetic_plan()
    assert_equal(p_small.pbuf_pool.ring_entries, 16)
    assert_equal(p_small.pbuf_pool.buf_size, 64)
    assert_true(p_small.verify_zero_leaks())

    # 3. Full 32,768-entry IoUringProactor ring exercises high BIDs cleanly
    var p_32k = IoUringProactor(
        ProactorConfig(pbuf_ring_entries=UInt32(32768), pbuf_size=UInt32(64))
    )
    p_32k.init_synthetic_plan()
    assert_equal(p_32k.pbuf_pool.ring_entries, 32768)
    assert_equal(p_32k.pbuf_pool._ring_mask, 32767)

    var now_ns: UInt64 = 0
    var hits = 0
    var wh = _make_policy_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=hits).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var high_bids: List[UInt16] = [UInt16(0), UInt16(10000), UInt16(32767)]
    for i in range(len(high_bids)):
        var bid = high_bids[i]
        var bptr = p_32k.pbuf_pool.buf_ptr(bid)
        bptr[unsafe_offset=0] = UInt8(0xA0 + i)
        var hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
        var hp = Pointer(to=hdr).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var flags = IORING_CQE_F_BUFFER | (
            UInt32(bid) << IORING_CQE_BUFFER_SHIFT
        )
        assert_true(p_32k.process_cqe(UInt64(Int(hp)), Int32(32), flags, wh))
        var lease = p_32k.take_lease_or_raise(UInt16(0), hdr.res, hdr.flags)
        var l_bid = lease.bid
        with lease^.scope(p_32k) as l_span:
            assert_equal(l_bid, bid)
            assert_equal(len(l_span), 32)
            assert_equal(l_span[0], UInt8(0xA0 + i))
        _pin_stack(hdr)

    assert_equal(p_32k.pbuf_pool.recycled_count(), 3)
    assert_true(p_32k.verify_zero_leaks())
    _pin_stack(hits)
    _pin_stack(now_ns)


def test_p2_m3_uring_recvsend_bundle_and_sock_nonempty() raises:
    """Gap 10.4: `IORING_RECVSEND_BUNDLE` SQE `ioprio` emission & `IORING_CQE_F_SOCK_NONEMPTY`
    propagation in `process_cqe` (pure cross-platform unit verification)."""
    assert_equal(IORING_RECVSEND_BUNDLE, UInt16(1 << 4))
    assert_equal(IORING_RECVSEND_BUNDLE, UInt16(16))

    # 1. Probe plan gating + SQE ioprio emission for IORING_RECVSEND_BUNDLE
    var plan612 = build_uring_probe_plan(
        LinuxKernelVersion(6, 12, 0), ProactorConfig(), UringRingProfile.DEFAULT
    )
    var plan610 = build_uring_probe_plan(
        LinuxKernelVersion(6, 10, 0), ProactorConfig(), UringRingProfile.DEFAULT
    )
    var plan66 = build_uring_probe_plan(
        LinuxKernelVersion(6, 6, 0), ProactorConfig(), UringRingProfile.DEFAULT
    )
    assert_true(plan612.use_recvsend_bundle)
    assert_true(plan610.use_recvsend_bundle)
    assert_false(plan66.use_recvsend_bundle)

    var sqe_bundle = io_uring_sqe()
    uring_prep_recv_buffered(
        sqe_bundle,
        fd=Int32(7),
        bgid=UInt16(2),
        buf_len=UInt32(4096),
        fixed_slot=-1,
        use_recvsend_bundle=plan612.use_recvsend_bundle,
        user_data=UInt64(0x1234),
    )
    assert_equal(sqe_bundle.opcode, IORING_OP_RECV)
    assert_true((sqe_bundle.flags & IOSQE_BUFFER_SELECT) != 0)
    assert_equal(sqe_bundle.buf_index, UInt16(2))
    assert_equal(sqe_bundle.len, UInt32(4096))
    assert_equal(sqe_bundle.user_data, UInt64(0x1234))
    assert_true((sqe_bundle.ioprio & IORING_RECVSEND_BUNDLE) != UInt16(0))

    var sqe_plain = io_uring_sqe()
    uring_prep_recv_buffered(
        sqe_plain,
        fd=Int32(7),
        bgid=UInt16(2),
        buf_len=UInt32(4096),
        fixed_slot=-1,
        use_recvsend_bundle=plan66.use_recvsend_bundle,
        user_data=UInt64(0x5678),
    )
    assert_equal(sqe_plain.ioprio & IORING_RECVSEND_BUNDLE, UInt16(0))

    # should_use_recvsend_bundle gates on both plan.use_recvsend_bundle and registered_on_kernel
    var uring = IoUringProactor(ProactorConfig())
    uring.init_synthetic_plan(LinuxKernelVersion(6, 12, 0))
    assert_false(uring.should_use_recvsend_bundle())
    uring.pbuf_pool.registered_on_kernel = True
    assert_true(uring.should_use_recvsend_bundle())
    uring.plan.use_recvsend_bundle = False
    assert_false(uring.should_use_recvsend_bundle())
    uring.pbuf_pool.registered_on_kernel = False

    # 2. Pure CQE non-empty helpers
    assert_true(cqe_has_sock_nonempty(IORING_CQE_F_SOCK_NONEMPTY))
    assert_false(cqe_has_sock_nonempty(IORING_CQE_F_BUFFER))
    assert_true(
        cqe_sock_nonempty_needs_immediate_rearm(
            OpKind.RECV_BUFFERED,
            OpStateCode.SUBMITTED,
            Int32(128),
            IORING_CQE_F_BUFFER | IORING_CQE_F_SOCK_NONEMPTY,
        )
    )
    assert_false(
        cqe_sock_nonempty_needs_immediate_rearm(
            OpKind.RECV_BUFFERED,
            OpStateCode.SUBMITTED,
            Int32(128),
            IORING_CQE_F_BUFFER
            | IORING_CQE_F_MORE
            | IORING_CQE_F_SOCK_NONEMPTY,
        )
    )
    assert_false(
        cqe_sock_nonempty_needs_immediate_rearm(
            OpKind.RECV,
            OpStateCode.CANCEL_PENDING,
            Int32(128),
            IORING_CQE_F_SOCK_NONEMPTY,
        )
    )
    assert_false(
        cqe_sock_nonempty_needs_immediate_rearm(
            OpKind.SEND_ZC,
            OpStateCode.SUBMITTED,
            Int32(4096),
            IORING_CQE_F_SOCK_NONEMPTY,
        )
    )

    # 3. process_cqe propagates IORING_CQE_F_SOCK_NONEMPTY & preserves F_MORE / WAIT_NOTIF / F_NOTIF
    var now_ns: UInt64 = 0
    var hits = 0
    var wh = _make_policy_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=hits).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )

    # 3a. Single-shot buffered recv with IORING_CQE_F_SOCK_NONEMPTY
    var h_single = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _std_policy_cb)
    var p_single = Pointer(to=h_single).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    uring.submit_recv_buffered(p_single, Int32(5), UInt16(0), wh)
    assert_equal(uring._inflight_ops, 1)
    var f_nonempty = (
        IORING_CQE_F_BUFFER
        | IORING_CQE_F_SOCK_NONEMPTY
        | (UInt32(1) << IORING_CQE_BUFFER_SHIFT)
    )
    assert_true(
        uring.process_cqe(UInt64(Int(p_single)), Int32(256), f_nonempty, wh)
    )
    assert_equal(h_single.state, OpStateCode.DONE)
    assert_true((h_single.flags & IORING_CQE_F_SOCK_NONEMPTY) != 0)
    assert_equal(uring._inflight_ops, 0)
    assert_equal(uring.sock_nonempty_hints(), 1)
    assert_equal(uring.sock_nonempty_rearm_hints(), 1)
    var l_single = uring.take_lease_or_raise(
        UInt16(0), h_single.res, h_single.flags
    )
    var s_flags = l_single.flags
    with l_single^.scope(uring) as s_span:
        assert_true((s_flags & IORING_CQE_F_SOCK_NONEMPTY) != 0)
        assert_equal(len(s_span), 256)

    # 3b. Multishot incremental buffered recv with F_MORE | F_BUF_MORE | F_SOCK_NONEMPTY
    var h_multi = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _multishot_policy_cb)
    var p_multi = Pointer(to=h_multi).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    uring.submit_recv_multishot_persistent(p_multi, Int32(5), UInt16(0), wh)
    assert_equal(uring._inflight_ops, 1)
    var f_multi = (
        IORING_CQE_F_BUFFER
        | IORING_CQE_F_MORE
        | IORING_CQE_F_BUF_MORE
        | IORING_CQE_F_SOCK_NONEMPTY
        | (UInt32(2) << IORING_CQE_BUFFER_SHIFT)
    )
    assert_true(uring.process_cqe(UInt64(Int(p_multi)), Int32(64), f_multi, wh))
    assert_equal(uring._inflight_ops, 1)
    assert_equal(uring.sock_nonempty_hints(), 2)
    assert_equal(uring.sock_nonempty_rearm_hints(), 1)
    assert_true((h_multi.flags & IORING_CQE_F_SOCK_NONEMPTY) != 0)
    assert_true((h_multi.flags & IORING_CQE_F_MORE) != 0)
    var l_multi = uring.take_lease_or_raise(
        UInt16(0), h_multi.res, h_multi.flags
    )
    var m_flags = l_multi.flags
    with l_multi^.scope(uring) as m_span:
        assert_true((m_flags & IORING_CQE_F_SOCK_NONEMPTY) != 0)
        assert_equal(len(m_span), 64)

    # Final multishot CQE clears F_MORE & F_BUF_MORE -> inflight decrements to 0
    var f_multi_end = (
        IORING_CQE_F_BUFFER
        | IORING_CQE_F_SOCK_NONEMPTY
        | (UInt32(2) << IORING_CQE_BUFFER_SHIFT)
    )
    assert_true(
        uring.process_cqe(UInt64(Int(p_multi)), Int32(32), f_multi_end, wh)
    )
    assert_equal(uring._inflight_ops, 0)
    assert_equal(uring.sock_nonempty_hints(), 3)
    assert_equal(uring.sock_nonempty_rearm_hints(), 2)
    var l_multi_end = uring.take_lease_or_raise(
        UInt16(0), h_multi.res, h_multi.flags
    )
    l_multi_end^.release(uring)

    # 3c. SEND_ZC WAIT_NOTIF -> F_NOTIF semantics remain intact
    var zc_buf = _TestBuf[UInt8](4096)
    var h_zc = IntrusiveOpHeader(OpKind.SEND_ZC, _std_policy_cb)
    var p_zc = Pointer(to=h_zc).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    uring.submit_send(p_zc, Int32(5), zc_buf.ptr(), 4096, wh)
    assert_equal(uring._inflight_ops, 1)
    assert_true(
        uring.process_cqe(UInt64(Int(p_zc)), Int32(4096), IORING_CQE_F_MORE, wh)
    )
    assert_equal(h_zc.state, OpStateCode.WAIT_NOTIF)
    assert_equal(uring._inflight_ops, 1)
    assert_true(
        uring.process_cqe(UInt64(Int(p_zc)), Int32(0), IORING_CQE_F_NOTIF, wh)
    )
    assert_equal(h_zc.state, OpStateCode.DONE)
    assert_equal(h_zc.res, Int32(4096))
    assert_equal(uring._inflight_ops, 0)
    assert_true(uring.verify_zero_leaks())

    zc_buf.keep_alive()
    _pin_stack(h_single)
    _pin_stack(h_multi)
    _pin_stack(h_zc)
    _pin_stack(hits)
    _pin_stack(now_ns)


def test_p0_4_acquire_sqe_zeroes_full_sqe128_stride() raises:
    """P0-4: `uring_zero_sqe_slot` (called by `IoUringProactor._acquire_sqe`) must zero
    bytes `[64..127]` when `sqe_stride == 128` (`IORING_SETUP_SQE128`), while not
    overrunning past byte 63 when `sqe_stride == 64`."""
    comptime assert size_of[io_uring_sqe]() == 64
    comptime assert size_of[io_uring_sqe128]() == 128

    # 2-slot simulated 128B SQE ring filled with non-zero sentinel bytes (0xA5)
    var ring = Array[io_uring_sqe128, 2](fill=io_uring_sqe128())
    var base_addr = Int(Pointer(to=ring[0]))
    var raw = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
        unsafe_from_address=base_addr
    )
    for i in range(256):
        raw[unsafe_offset=i] = UInt8(0xA5)

    # 1. SQE128 stride (128B) on slot 0: all 128 bytes (0..127) must be zeroed;
    #    slot 1 (bytes 128..255) must remain completely untouched.
    var sqe0 = uring_zero_sqe_slot(base_addr, UInt(size_of[io_uring_sqe128]()))
    assert_equal(Int(sqe0), base_addr)
    for i in range(128):
        assert_equal(
            raw[unsafe_offset=i],
            UInt8(0),
            String(t"SQE128 byte {i} was not zeroed"),
        )
    for i in range(128, 256):
        assert_equal(
            raw[unsafe_offset=i],
            UInt8(0xA5),
            String(t"adjacent SQE128 slot byte {i} was corrupted"),
        )

    # 2. Standard 64B stride on slot 1: only bytes 128..191 are zeroed;
    #    bytes 192..255 must remain untouched (no overrun past 64B).
    var slot1_addr = base_addr + size_of[io_uring_sqe128]()
    var sqe1 = uring_zero_sqe_slot(slot1_addr, UInt(size_of[io_uring_sqe]()))
    assert_equal(Int(sqe1), slot1_addr)
    for i in range(128, 192):
        assert_equal(
            raw[unsafe_offset=i],
            UInt8(0),
            String(t"SQE64 byte {i - 128} was not zeroed"),
        )
    for i in range(192, 256):
        assert_equal(
            raw[unsafe_offset=i],
            UInt8(0xA5),
            String(t"SQE64 zeroing overran into byte {i - 128}"),
        )

    _pin_stack(ring)


def test_p1_7_uring_writev_readv_current_offset_and_direct_fixed_accept_guard() raises:
    """P1-7: verifies `uring_prep_writev`/`uring_prep_readv` set `sqe.off = ~UInt64(0)`
    (current offset / `O_APPEND` compliant, not `0`) and `IoUringProactor` prevents
    direct fixed-file index / OS-FD confusion on `submit_accept_multishot_persistent`.
    """
    var iovs = Array[iovec, 2](fill=iovec())
    var iov_ptr = iovs.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var iov_imm = (
        iovs.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )

    # 1. `uring_prep_writev` with OS FD and with fixed file slot
    var sqe_wv = io_uring_sqe()
    uring_prep_writev(
        sqe_wv, Int32(7), iov_imm, 2, fixed_slot=-1, user_data=UInt64(0x1111)
    )
    assert_equal(sqe_wv.opcode, IORING_OP_WRITEV)
    assert_equal(sqe_wv.fd, Int32(7))
    assert_equal(sqe_wv.flags & IOSQE_FIXED_FILE, UInt8(0))
    assert_equal(sqe_wv.len, UInt32(2))
    assert_equal(sqe_wv.off, ~UInt64(0))
    assert_equal(sqe_wv.user_data, UInt64(0x1111))

    var sqe_wv_fix = io_uring_sqe()
    uring_prep_writev(
        sqe_wv_fix,
        Int32(7),
        iov_imm,
        2,
        fixed_slot=Int32(3),
        user_data=UInt64(0x1112),
    )
    assert_equal(sqe_wv_fix.fd, Int32(3))
    assert_equal(sqe_wv_fix.flags & IOSQE_FIXED_FILE, IOSQE_FIXED_FILE)
    assert_equal(sqe_wv_fix.off, ~UInt64(0))

    # 2. `uring_prep_readv` with OS FD and with fixed file slot
    var sqe_rv = io_uring_sqe()
    uring_prep_readv(
        sqe_rv, Int32(9), iov_ptr, 2, fixed_slot=-1, user_data=UInt64(0x2222)
    )
    assert_equal(sqe_rv.opcode, IORING_OP_READV)
    assert_equal(sqe_rv.fd, Int32(9))
    assert_equal(sqe_rv.flags & IOSQE_FIXED_FILE, UInt8(0))
    assert_equal(sqe_rv.len, UInt32(2))
    assert_equal(sqe_rv.off, ~UInt64(0))
    assert_equal(sqe_rv.user_data, UInt64(0x2222))

    var sqe_rv_fix = io_uring_sqe()
    uring_prep_readv(
        sqe_rv_fix,
        Int32(9),
        iov_ptr,
        2,
        fixed_slot=Int32(4),
        user_data=UInt64(0x2223),
    )
    assert_equal(sqe_rv_fix.fd, Int32(4))
    assert_equal(sqe_rv_fix.flags & IOSQE_FIXED_FILE, IOSQE_FIXED_FILE)
    assert_equal(sqe_rv_fix.off, ~UInt64(0))

    # 3. `uring_prep_accept_multishot` separates OS-FD vs DirectFixedFd paths
    var dfd = DirectFixedFd(Int32(5))
    assert_true(dfd.is_valid())
    assert_false(DirectFixedFd(Int32(-1)).is_valid())
    assert_equal(String(dfd), "DirectFixedFd(slot=5)")

    var sqe_acc_os = io_uring_sqe()
    uring_prep_accept_multishot(
        sqe_acc_os, Int32(11), direct_fixed=False, user_data=UInt64(0x3333)
    )
    assert_equal(sqe_acc_os.opcode, IORING_OP_ACCEPT)
    assert_equal(sqe_acc_os.fd, Int32(11))
    assert_equal(sqe_acc_os.splice_fd_in, Int32(0))

    var sqe_acc_dir = io_uring_sqe()
    uring_prep_accept_multishot(
        sqe_acc_dir, Int32(11), direct_fixed=True, user_data=UInt64(0x3334)
    )
    assert_equal(sqe_acc_dir.splice_fd_in, Int32(IORING_FILE_INDEX_ALLOC))

    # 4. Runtime guard: `submit_accept_multishot_persistent(..., direct_fixed=True)`
    #    rejects with `IoError.NOT_SUPPORTED`, and `submit_accept_multishot_direct`
    #    without registered sparse fixed files also fails with `IoError.NOT_SUPPORTED`.
    var uring = IoUringProactor(ProactorConfig())
    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))

    var h_bad = IntrusiveOpHeader(OpKind.ACCEPT)
    var p_bad = Pointer(to=h_bad).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    uring.submit_accept_multishot_persistent(
        p_bad, Int32(11), wh, direct_fixed=True
    )
    assert_equal(h_bad.state, OpStateCode.DONE)
    assert_equal(h_bad.res, IoError.NOT_SUPPORTED.code)
    assert_equal(uring._inflight_ops, 0)

    var h_dir = IntrusiveOpHeader(OpKind.ACCEPT)
    var p_dir = Pointer(to=h_dir).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    uring.submit_accept_multishot_direct(p_dir, Int32(11), wh)
    assert_equal(h_dir.state, OpStateCode.DONE)
    assert_equal(h_dir.res, IoError.NOT_SUPPORTED.code)
    assert_equal(uring._inflight_ops, 0)

    _pin_stack(iovs)
    _pin_stack(h_bad)
    _pin_stack(h_dir)
    _pin_stack(now_ns)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
