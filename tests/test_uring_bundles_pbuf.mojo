from std.collections import Array, List
from std.ffi import OwnedDLHandle
from std.memory import MutPointer, Pointer
from std.os import getenv
from std.sys import inlined_assembly
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.linear import BufLease
from perno.proactor.linux_uring import (
    IoUringProactor,
    LinuxKernelVersion,
    URING_MAX_PBUF_ENTRIES,
    UringBufRingState,
    UringBundleSlice,
    UringRingProfile,
    build_uring_probe_plan,
    cqe_has_sock_nonempty,
    cqe_sock_nonempty_needs_immediate_rearm,
    uring_prep_recv_buffered,
)
from perno.proactor.sim import SimProactor
from perno.proactor.traits import ProactorConfig
from perno.sys.linux_uring import (
    IORING_CQE_BUFFER_SHIFT,
    IORING_CQE_F_BUFFER,
    IORING_CQE_F_BUF_MORE,
    IORING_CQE_F_MORE,
    IORING_CQE_F_NOTIF,
    IORING_CQE_F_SOCK_NONEMPTY,
    IORING_OP_RECV,
    IORING_RECVSEND_BUNDLE,
    IOSQE_BUFFER_SELECT,
    io_uring_cqe,
    io_uring_sqe,
    verify_linux_uring_abi,
)


@inline(.always)
def _pin_stack[T: AnyType](mut val: T):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=val).unsafe_bitcast[NoneType]())


def _test_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut w: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    if case .some(sp) = w.shard_ptr:
        sp.unsafe_bitcast[Int]()[] += 1
    op[].res = res
    op[].flags = flags
    op[].state = OpStateCode.DONE


def _make_wh(
    now_ptr: MutPointer[UInt64, MutUntrackedOrigin],
    hits_ptr: MutPointer[Int, MutUntrackedOrigin],
) -> WorkerHandle:
    var wh = WorkerHandle.standalone(now_ptr)
    wh.shard_ptr = hits_ptr.unsafe_bitcast[NoneType]()
    return wh


def test_sim_proactor_custom_pbuf_pool_and_zero_hot_alloc() raises:
    var sim = SimProactor(
        seed=UInt64(2028),
        config=ProactorConfig(
            pbuf_ring_entries=UInt32(256), pbuf_size=UInt32(2048)
        ),
    )
    assert_equal(sim.buf_count(), 256)
    assert_equal(sim.buf_size(), 2048)

    var now_ns: UInt64 = 0
    var hits = 0
    var wh = _make_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=hits).unsafe_origin_cast[MutUntrackedOrigin](),
    )

    var pair = sim.create_socket_pair()
    var fd_a = pair[0]
    var fd_b = pair[1]

    var hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _test_cb)
    var hp = Pointer(to=hdr).unsafe_origin_cast[MutUntrackedOrigin]()
    var leases = List[BufLease](capacity=256)
    var msg = Array[UInt8, 16](fill=UInt8(0))
    var msg_ptr = msg.unsafe_ptr()

    def _drop_lease(var l: BufLease) {mut sim}:
        l^.release(sim)

    var peak: Int
    var saw_nobufs: Bool
    try:
        for i in range(256):
            msg_ptr[unsafe_offset=0] = UInt8(i & 0xFF)
            sim.push_rx_bytes(fd_b, msg_ptr, 16)
            hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _test_cb)
            sim.submit_recv_buffered(hp, fd_b, UInt16(0), wh)
            while hdr.state != OpStateCode.DONE:
                _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), wh)
            var lease = sim.take_lease_or_raise(UInt16(0), hdr.res, hdr.flags)
            var b0 = lease.ptr[unsafe_offset=0]
            var l_len = lease.len
            leases.append(lease^)
            assert_equal(l_len, 16)
            assert_equal(b0, UInt8(i & 0xFF))

        peak = sim.active_lease_total()

        sim.push_rx_bytes(fd_b, msg_ptr, 16)
        hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _test_cb)
        sim.submit_recv_buffered(hp, fd_b, UInt16(0), wh)
        while hdr.state != OpStateCode.DONE:
            _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), wh)
        saw_nobufs = hdr.res == IoError.NO_BUFS.code
    finally:
        leases^.deinit_with(_drop_lease)

    assert_equal(peak, 256)
    assert_true(saw_nobufs)
    assert_true(sim.verify_zero_leaks())

    # Drain the remaining 16B queued in fd_b.
    hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _test_cb)
    sim.submit_recv_buffered(hp, fd_b, UInt16(0), wh)
    while hdr.state != OpStateCode.DONE:
        _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), wh)
    var rem_lease = sim.take_lease_or_raise(UInt16(0), hdr.res, hdr.flags)
    with rem_lease^.scope(sim) as span:
        assert_equal(len(span), 16)

    # Steady-state buffer pool hot-path zero-alloc check (alloc_spy == 0 after init).
    var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
    var preload_set = (
        getenv("DYLD_INSERT_LIBRARIES", "") != ""
        or getenv("LD_PRELOAD", "") != ""
    )
    if require_spy or preload_set:
        var dl = OwnedDLHandle()
        var thread_spy = dl.check_symbol(
            "perno_alloc_spy_thread_count"
        ) and dl.check_symbol("perno_alloc_spy_thread_reset")
        var spy_active = thread_spy or (
            dl.check_symbol("perno_alloc_spy_count")
            and dl.check_symbol("perno_alloc_spy_reset")
        )
        if require_spy:
            assert_true(
                spy_active, "PERNO_REQUIRE_ALLOC_SPY=1 requires alloc_spy"
            )
        if spy_active:
            var reset_fn = dl.get_function[NoneType](
                "perno_alloc_spy_thread_reset"
            ) if thread_spy else dl.get_function[NoneType](
                "perno_alloc_spy_reset"
            )
            var count_fn = dl.get_function[UInt64](
                "perno_alloc_spy_thread_count"
            ) if thread_spy else dl.get_function[UInt64](
                "perno_alloc_spy_count"
            )
            # Warm _pending list capacity once, then verify 0 heap allocations during steady-state acquire/recycle.
            sim.push_rx_bytes(fd_b, msg_ptr, 16)
            hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _test_cb)
            sim.submit_recv_buffered(hp, fd_b, UInt16(0), wh)
            while hdr.state != OpStateCode.DONE:
                _ = sim.poll_and_wait(Optional(UInt64(1_000_000)), wh)
            var warm_l = sim.take_lease_or_raise(UInt16(0), hdr.res, hdr.flags)
            warm_l^.release(sim)

            reset_fn()
            for k in range(300):
                var bid = UInt16(k & 255)
                var lease = sim.acquire_buf_lease(UInt16(0), bid, 64)
                var retained = sim.retain_buf(UInt16(0), bid, UInt32(0))
                if retained:
                    sim.recycle_buf(UInt16(0), bid, UInt32(0))
                lease^.release(sim)
            var allocs = count_fn()
            assert_equal(
                allocs,
                UInt64(0),
                (
                    "SimProactor buffer pool hot path must perform 0 heap"
                    " allocations after init"
                ),
            )

    sim.close_fd(fd_a)
    sim.close_fd(fd_b)
    assert_true(sim.verify_invariants())
    _pin_stack(hdr)
    _pin_stack(msg)
    _pin_stack(hits)
    _pin_stack(now_ns)


def test_uring_pbuf_ring_32768_and_clamping() raises:
    verify_linux_uring_abi()
    assert_equal(URING_MAX_PBUF_ENTRIES, 32768)

    var p_round = UringBufRingState(bgid=0, ring_entries=20000, buf_size=64)
    assert_equal(p_round.ring_entries, 32768)
    assert_equal(p_round._ring_mask, 32767)

    var p_clamp = UringBufRingState(bgid=0, ring_entries=65536, buf_size=64)
    assert_equal(p_clamp.ring_entries, 32768)

    var p_32k = IoUringProactor(
        ProactorConfig(pbuf_ring_entries=UInt32(32768), pbuf_size=UInt32(64))
    )
    p_32k.init_synthetic_plan()
    assert_equal(p_32k.pbuf_pool.ring_entries, 32768)
    assert_equal(p_32k.pbuf_pool._ring_mask, 32767)

    var now_ns: UInt64 = 0
    var hits = 0
    var wh = _make_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=hits).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var bid = UInt16(32767)
    p_32k.pbuf_pool.buf_ptr(bid)[unsafe_offset=0] = UInt8(0x7F)
    var hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _test_cb)
    var hp = Pointer(to=hdr).unsafe_origin_cast[MutUntrackedOrigin]()
    var flags = IORING_CQE_F_BUFFER | (UInt32(bid) << IORING_CQE_BUFFER_SHIFT)
    assert_true(p_32k.process_cqe(UInt64(Int(hp)), Int32(16), flags, wh))
    var lease = p_32k.take_lease_or_raise(UInt16(0), hdr.res, hdr.flags)
    var l_bid = lease.bid
    with lease^.scope(p_32k) as sp:
        assert_equal(l_bid, bid)
        assert_equal(len(sp), 16)
        assert_equal(sp[0], UInt8(0x7F))
    assert_true(p_32k.verify_zero_leaks())
    _pin_stack(hdr)
    _pin_stack(hits)
    _pin_stack(now_ns)


def test_uring_recvsend_bundle_and_sock_nonempty() raises:
    var plan612 = build_uring_probe_plan(
        LinuxKernelVersion(6, 12, 0), ProactorConfig(), UringRingProfile.DEFAULT
    )
    var plan66 = build_uring_probe_plan(
        LinuxKernelVersion(6, 6, 0), ProactorConfig(), UringRingProfile.DEFAULT
    )
    assert_true(plan612.use_recvsend_bundle)
    assert_false(plan66.use_recvsend_bundle)

    var sqe = io_uring_sqe()
    uring_prep_recv_buffered(
        sqe,
        fd=Int32(9),
        bgid=UInt16(0),
        buf_len=UInt32(4096),
        fixed_slot=-1,
        use_recvsend_bundle=plan612.use_recvsend_bundle,
        user_data=UInt64(0xCAFE),
    )
    assert_equal(sqe.opcode, IORING_OP_RECV)
    assert_true((sqe.flags & IOSQE_BUFFER_SELECT) != 0)
    assert_true((sqe.ioprio & IORING_RECVSEND_BUNDLE) != UInt16(0))

    var sqe_no_bundle = io_uring_sqe()
    uring_prep_recv_buffered(
        sqe_no_bundle,
        fd=Int32(9),
        bgid=UInt16(0),
        buf_len=UInt32(4096),
        fixed_slot=-1,
        use_recvsend_bundle=plan66.use_recvsend_bundle,
        user_data=UInt64(0xBEEF),
    )
    assert_equal(sqe_no_bundle.ioprio & IORING_RECVSEND_BUNDLE, UInt16(0))

    var uring = IoUringProactor(ProactorConfig())
    uring.init_synthetic_plan(LinuxKernelVersion(6, 12, 0))
    assert_false(uring.should_use_recvsend_bundle())
    uring.pbuf_pool.registered_on_kernel = True
    assert_true(uring.should_use_recvsend_bundle())
    uring.pbuf_pool.registered_on_kernel = False

    assert_true(cqe_has_sock_nonempty(IORING_CQE_F_SOCK_NONEMPTY))
    assert_true(
        cqe_sock_nonempty_needs_immediate_rearm(
            OpKind.RECV_BUFFERED,
            OpStateCode.SUBMITTED,
            Int32(64),
            IORING_CQE_F_BUFFER | IORING_CQE_F_SOCK_NONEMPTY,
        )
    )

    var now_ns: UInt64 = 0
    var hits = 0
    var wh = _make_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=hits).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var h = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _test_cb)
    var hp = Pointer(to=h).unsafe_origin_cast[MutUntrackedOrigin]()
    uring.submit_recv_buffered(hp, Int32(5), UInt16(0), wh)
    var cqe_flags = (
        IORING_CQE_F_BUFFER
        | IORING_CQE_F_BUF_MORE
        | IORING_CQE_F_SOCK_NONEMPTY
        | (UInt32(4) << IORING_CQE_BUFFER_SHIFT)
    )
    assert_true(uring.process_cqe(UInt64(Int(hp)), Int32(128), cqe_flags, wh))
    assert_true((h.flags & IORING_CQE_F_SOCK_NONEMPTY) != 0)
    assert_equal(uring.sock_nonempty_hints(), 1)
    assert_equal(uring.sock_nonempty_rearm_hints(), 1)
    var lease = uring.take_lease_or_raise(UInt16(0), h.res, h.flags)
    var lf = lease.flags
    with lease^.scope(uring) as sp:
        assert_true((lf & IORING_CQE_F_SOCK_NONEMPTY) != 0)
        assert_equal(len(sp), 128)
    uring.pbuf_pool.mark_kernel_done(UInt16(4))
    assert_true(uring.verify_zero_leaks())

    _pin_stack(h)
    _pin_stack(hits)
    _pin_stack(now_ns)


def test_uring_multibuffer_bundle_harvest_no_truncation_zero_leak() raises:
    """Gap 10.4: Exercises `res > buf_size` multi-buffer `IORING_RECVSEND_BUNDLE`
    harvesting (including ring wraparound, out-of-order recycle, `IOU_PBUF_RING_INC`,
    exception cleanup, and `alloc_spy == 0`)."""
    var cfg = ProactorConfig(pbuf_ring_entries=UInt32(4), pbuf_size=UInt32(64))
    var uring = IoUringProactor(cfg)
    uring.init_synthetic_plan(LinuxKernelVersion(6, 12, 0))

    # 1. Multi-buffer burst: res = 160 across 3 buffers (64 + 64 + 32) on buf_size = 64.
    for bid in range(4):
        var p = uring.pbuf_pool.buf_ptr(UInt16(bid))
        for off in range(64):
            p[unsafe_offset=off] = UInt8(((bid + 1) * 16 + off) & 0xFF)

    var out_buf = Array[UInt8, 160](fill=UInt8(0))
    var out_len = 0
    var slice_count = 0
    var saw_nonempty = True

    def _collect(
        sp: Span[UInt8, MutUntrackedOrigin], fl: UInt32
    ) raises {mut out_buf, mut out_len, mut slice_count, mut saw_nonempty}:
        slice_count += 1
        if (fl & IORING_CQE_F_SOCK_NONEMPTY) == 0:
            saw_nonempty = False
        for i in range(len(sp)):
            out_buf[out_len] = sp[i]
            out_len += 1

    var bundle_flags = (
        IORING_CQE_F_BUFFER
        | IORING_CQE_F_SOCK_NONEMPTY
        | (UInt32(0) << IORING_CQE_BUFFER_SHIFT)
    )
    var total_harvested = uring.for_each_bundle_slice(
        UInt16(0), Int32(160), bundle_flags, _collect
    )
    assert_equal(total_harvested, 160)
    assert_equal(out_len, 160)
    assert_equal(slice_count, 3)
    assert_true(saw_nonempty)
    assert_equal(uring.pbuf_pool.active_lease_total(), 0)
    assert_equal(uring.pbuf_pool.recycled_count(), 3)
    assert_true(uring.verify_zero_leaks())

    # Verify every single byte across bid 0 (64B), bid 1 (64B), bid 2 (32B).
    for idx in range(160):
        var bid = idx // 64
        var off = idx % 64
        assert_equal(out_buf[idx], UInt8(((bid + 1) * 16 + off) & 0xFF))

    # 2. Ring wraparound + IOU_PBUF_RING_INC partial head & tail across bundle boundaries.
    # Currently _ring_head is at slot 3 (bid=3), followed by recycled slots [0, 1, 2].
    # Consume 48B of bid=3 via incremental CQE, leaving 16B at offset 48 on bid=3.
    var f_inc_head = (
        IORING_CQE_F_BUFFER
        | IORING_CQE_F_BUF_MORE
        | (UInt32(3) << IORING_CQE_BUFFER_SHIFT)
    )
    var off_head = uring.pbuf_pool.on_cqe_buffer_offset(
        UInt16(3), f_inc_head, Int32(48)
    )
    assert_equal(off_head, 0)
    var head_lease = uring.take_lease_or_raise(UInt16(0), Int32(48), f_inc_head)
    head_lease^.release(
        uring
    )  # bid=3 still kernel_done=False, stays at _ring_head!

    # Now a 100B bundle arrives starting at bid=3 (16B @ off 48) -> wraps to bid=0 (64B) -> bid=1 (20B, F_BUF_MORE)!
    var wrap_out = Array[UInt8, 144](fill=UInt8(0))
    var wrap_len = 0
    var wrap_slices = 0

    def _collect_wrap(
        sp: Span[UInt8, MutUntrackedOrigin], fl: UInt32
    ) raises {mut wrap_out, mut wrap_len, mut wrap_slices}:
        wrap_slices += 1
        for i in range(len(sp)):
            wrap_out[wrap_len] = sp[i]
            wrap_len += 1

    var f_wrap_bundle = (
        IORING_CQE_F_BUFFER
        | IORING_CQE_F_BUF_MORE
        | (UInt32(3) << IORING_CQE_BUFFER_SHIFT)
    )
    var got_wrap = uring.for_each_bundle_slice(
        UInt16(0), Int32(100), f_wrap_bundle, _collect_wrap
    )
    assert_equal(got_wrap, 100)
    assert_equal(wrap_len, 100)
    assert_equal(wrap_slices, 3)
    # bid=1 still has 44B held by kernel (F_BUF_MORE), so it is NOT recycled yet.
    assert_false(uring.pbuf_pool.kernel_done[1])
    assert_false(uring.pbuf_pool.in_kernel_ring[1])

    # Final 44B on bid=1 finishes bid=1 and recycles it back into the ring.
    var f_wrap_tail = IORING_CQE_F_BUFFER | (
        UInt32(1) << IORING_CQE_BUFFER_SHIFT
    )
    var got_tail = uring.for_each_bundle_slice(
        UInt16(0), Int32(44), f_wrap_tail, _collect_wrap
    )
    assert_equal(got_tail, 44)
    assert_equal(wrap_len, 144)
    assert_true(uring.pbuf_pool.kernel_done[1])
    assert_true(uring.pbuf_pool.in_kernel_ring[1])
    assert_true(uring.verify_zero_leaks())

    # Check exact byte continuity: bid=3[48..64], bid=0[0..64], bid=1[0..64].
    for i in range(16):
        assert_equal(wrap_out[i], UInt8((4 * 16 + (48 + i)) & 0xFF))
    for i in range(64):
        assert_equal(wrap_out[16 + i], UInt8((1 * 16 + i) & 0xFF))
    for i in range(64):
        assert_equal(wrap_out[80 + i], UInt8((2 * 16 + i) & 0xFF))

    # 3. Exception mid-bundle must recycle all remaining consumed buffers with zero leaks.
    var err_slices = 0

    def _fail_on_second(
        sp: Span[UInt8, MutUntrackedOrigin], fl: UInt32
    ) raises {mut err_slices}:
        err_slices += 1
        if err_slices == 2:
            raise Error("simulated parse error")

    var saw_err = False
    try:
        _ = uring.for_each_bundle_slice(
            UInt16(0),
            Int32(160),
            IORING_CQE_F_BUFFER
            | (
                UInt32(uring.pbuf_pool.peek_head_bid())
                << IORING_CQE_BUFFER_SHIFT
            ),
            _fail_on_second,
        )
    except:
        saw_err = True
    assert_true(saw_err)
    assert_equal(err_slices, 2)
    assert_equal(uring.pbuf_pool.active_lease_total(), 0)
    assert_true(uring.verify_zero_leaks())

    # 4. Hot-path zero-alloc check (alloc_spy == 0) for multi-buffer bundle harvesting.
    var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
    var preload_set = (
        getenv("DYLD_INSERT_LIBRARIES", "") != ""
        or getenv("LD_PRELOAD", "") != ""
    )
    if require_spy or preload_set:
        var dl = OwnedDLHandle()
        var thread_spy = dl.check_symbol(
            "perno_alloc_spy_thread_count"
        ) and dl.check_symbol("perno_alloc_spy_thread_reset")
        var spy_active = thread_spy or (
            dl.check_symbol("perno_alloc_spy_count")
            and dl.check_symbol("perno_alloc_spy_reset")
        )
        if require_spy:
            assert_true(
                spy_active, "PERNO_REQUIRE_ALLOC_SPY=1 requires alloc_spy"
            )
        if spy_active:
            var reset_fn = dl.get_function[NoneType](
                "perno_alloc_spy_thread_reset"
            ) if thread_spy else dl.get_function[NoneType](
                "perno_alloc_spy_reset"
            )
            var count_fn = dl.get_function[UInt64](
                "perno_alloc_spy_thread_count"
            ) if thread_spy else dl.get_function[UInt64](
                "perno_alloc_spy_count"
            )
            var sink = 0

            def _hot_visitor(
                sp: Span[UInt8, MutUntrackedOrigin], fl: UInt32
            ) raises {mut sink}:
                sink += len(sp)

            reset_fn()
            for _ in range(50):
                var start_bid = uring.pbuf_pool.peek_head_bid()
                _ = uring.for_each_bundle_slice(
                    UInt16(0),
                    Int32(160),
                    IORING_CQE_F_BUFFER
                    | (UInt32(start_bid) << IORING_CQE_BUFFER_SHIFT),
                    _hot_visitor,
                )
            var allocs = count_fn()
            assert_equal(allocs, UInt64(0))
            assert_equal(sink, 50 * 160)
            assert_true(uring.verify_zero_leaks())

    # 5. Also verify resolve_bundle_cqe + make_bundle_lease manual ownership path.
    var raw_slices = Array[UringBundleSlice, 8](fill=UringBundleSlice())
    var first_bid = uring.pbuf_pool.peek_head_bid()
    var b_flags = IORING_CQE_F_BUFFER | (
        UInt32(first_bid) << IORING_CQE_BUFFER_SHIFT
    )
    var step = uring.pbuf_pool.resolve_bundle_cqe(
        first_bid,
        150,
        b_flags,
        raw_slices.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        8,
    )
    assert_equal(step[0], 3)
    assert_equal(step[1], 0)
    var total_manual = 0
    for i in range(step[0]):
        var lease = uring.make_bundle_lease(UInt16(0), raw_slices[i], b_flags)
        with lease^.scope(uring) as sp:
            total_manual += len(sp)
    assert_equal(total_manual, 150)
    assert_true(uring.verify_zero_leaks())

    _pin_stack(out_buf)
    _pin_stack(wrap_out)
    _pin_stack(raw_slices)


struct _BundleCallbackState:
    var uring_ptr: MutPointer[IoUringProactor, MutUntrackedOrigin]
    var out_ptr: MutPointer[UInt8, MutUntrackedOrigin]
    var out_cap: Int
    var out_len: Int
    var slice_count: Int
    var cqes_seen: Int
    var empty_seen: Int
    var last_flags: UInt32
    var last_res: Int32
    var failed: Bool

    def __init__(
        out self,
        uring_ptr: MutPointer[IoUringProactor, MutUntrackedOrigin],
        out_ptr: MutPointer[UInt8, MutUntrackedOrigin],
        out_cap: Int,
    ):
        self.uring_ptr = uring_ptr
        self.out_ptr = out_ptr
        self.out_cap = out_cap
        self.out_len = 0
        self.slice_count = 0
        self.cqes_seen = 0
        self.empty_seen = 0
        self.last_flags = 0
        self.last_res = 0
        self.failed = False


def _make_bundle_wh(
    now_ptr: MutPointer[UInt64, MutUntrackedOrigin],
    state_ptr: MutPointer[_BundleCallbackState, MutUntrackedOrigin],
) -> WorkerHandle:
    var wh = WorkerHandle.standalone(now_ptr)
    wh.shard_ptr = state_ptr.unsafe_bitcast[NoneType]()
    return wh


def _bundle_persistent_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut w: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    guard case .some(sp) = w.shard_ptr else:
        return
    var st = sp.unsafe_bitcast[_BundleCallbackState]()
    st[].cqes_seen += 1
    st[].last_flags = flags
    st[].last_res = res
    op[].res = res
    op[].flags = flags
    if (flags & IORING_CQE_F_MORE) == 0:
        op[].state = OpStateCode.DONE
    if res > 0:

        def _copy_slice(
            sp: Span[UInt8, MutUntrackedOrigin], fl: UInt32
        ) raises {st}:
            st[].slice_count += 1
            for i in range(len(sp)):
                if st[].out_len < st[].out_cap:
                    st[].out_ptr[unsafe_offset=st[].out_len] = sp[i]
                st[].out_len += 1

        try:
            _ = (
                st[]
                .uring_ptr[]
                .for_each_bundle_slice(UInt16(0), res, flags, _copy_slice)
            )
        except:
            st[].failed = True
    else:
        st[].empty_seen += 1


def test_uring_bundle_persistent_process_cqe_end_to_end() raises:
    """End-to-end `submit_recv_bundle_persistent` -> `process_cqe` ->
    `for_each_bundle_slice` verification across single-shot and multiple
    consecutive multishot CQEs on the same persistent op."""
    var cfg = ProactorConfig(pbuf_ring_entries=UInt32(4), pbuf_size=UInt32(64))
    var uring = IoUringProactor(cfg)
    uring.init_synthetic_plan(LinuxKernelVersion(6, 12, 0))

    for bid in range(4):
        var p = uring.pbuf_pool.buf_ptr(UInt16(bid))
        for off in range(64):
            p[unsafe_offset=off] = UInt8(((bid + 1) * 32 + off) & 0xFF)

    var out_buf = Array[UInt8, 512](fill=UInt8(0))
    var cb_state = _BundleCallbackState(
        Pointer(to=uring).unsafe_origin_cast[MutUntrackedOrigin](),
        out_buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        512,
    )
    var now_ns: UInt64 = 0
    var wh = _make_bundle_wh(
        Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=cb_state).unsafe_origin_cast[MutUntrackedOrigin](),
    )

    var hdr = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _bundle_persistent_cb)
    var hp = Pointer(to=hdr).unsafe_origin_cast[MutUntrackedOrigin]()

    # A. Single terminating multi-buffer CQE via submit_recv_bundle_persistent -> process_cqe.
    uring.submit_recv_bundle_persistent(
        hp, Int32(7), UInt16(0), wh, multishot=False
    )
    assert_equal(uring._inflight_ops, 1)
    assert_true(hdr._pad != UInt16(0))

    var cqe_single = io_uring_cqe(
        user_data=UInt64(Int(hp)),
        res=Int32(150),
        flags=IORING_CQE_F_BUFFER | (UInt32(0) << IORING_CQE_BUFFER_SHIFT),
    )
    assert_true(
        uring.process_cqe(
            cqe_single.user_data, cqe_single.res, cqe_single.flags, wh
        )
    )
    assert_false(cb_state.failed)
    assert_equal(cb_state.cqes_seen, 1)
    assert_equal(cb_state.out_len, 150)
    assert_equal(cb_state.slice_count, 3)
    assert_equal(uring._inflight_ops, 0)
    assert_equal(hdr.state, OpStateCode.DONE)
    assert_equal(hdr._pad, UInt16(0))
    assert_equal(uring.pbuf_pool.active_lease_total(), 0)
    assert_true(uring.verify_zero_leaks())

    for idx in range(150):
        var bid = idx // 64
        var off = idx % 64
        assert_equal(out_buf[idx], UInt8(((bid + 1) * 32 + off) & 0xFF))

    # B. Three consecutive multishot CQEs on the SAME persistent op (including F_BUF_MORE).
    cb_state.out_len = 0
    cb_state.slice_count = 0
    cb_state.cqes_seen = 0
    cb_state.empty_seen = 0
    for bid in range(4):
        var p = uring.pbuf_pool.buf_ptr(UInt16(bid))
        for off in range(64):
            p[unsafe_offset=off] = UInt8(((bid + 1) * 48 + off) & 0xFF)

    uring.submit_recv_bundle_persistent(
        hp, Int32(7), UInt16(0), wh, multishot=True
    )
    assert_equal(uring._inflight_ops, 1)

    # CQE 1: first_bid=3, res=96 (bid 3: 64B + bid 0: 32B), IORING_CQE_F_MORE set.
    var b1 = uring.pbuf_pool.peek_head_bid()
    assert_equal(b1, UInt16(3))
    var cqe_m1 = io_uring_cqe(
        user_data=UInt64(Int(hp)),
        res=Int32(96),
        flags=IORING_CQE_F_BUFFER
        | IORING_CQE_F_MORE
        | (UInt32(b1) << IORING_CQE_BUFFER_SHIFT),
    )
    assert_true(
        uring.process_cqe(cqe_m1.user_data, cqe_m1.res, cqe_m1.flags, wh)
    )
    assert_false(cb_state.failed)
    assert_equal(cb_state.cqes_seen, 1)
    assert_equal(cb_state.out_len, 96)
    assert_equal(uring._inflight_ops, 1)
    assert_equal(hdr.state, OpStateCode.SUBMITTED)
    assert_true(hdr._pad != UInt16(0))
    assert_equal(uring.pbuf_pool.active_lease_total(), 0)

    # CQE 2: first_bid=1, res=100 (bid 1: 64B + bid 2: 36B partial), F_MORE | F_BUF_MORE set.
    var b2 = uring.pbuf_pool.peek_head_bid()
    assert_equal(b2, UInt16(1))
    var cqe_m2 = io_uring_cqe(
        user_data=UInt64(Int(hp)),
        res=Int32(100),
        flags=IORING_CQE_F_BUFFER
        | IORING_CQE_F_MORE
        | IORING_CQE_F_BUF_MORE
        | (UInt32(b2) << IORING_CQE_BUFFER_SHIFT),
    )
    assert_true(
        uring.process_cqe(cqe_m2.user_data, cqe_m2.res, cqe_m2.flags, wh)
    )
    assert_false(cb_state.failed)
    assert_equal(cb_state.cqes_seen, 2)
    assert_equal(cb_state.out_len, 196)
    assert_equal(uring._inflight_ops, 1)
    assert_equal(hdr.state, OpStateCode.SUBMITTED)
    assert_true(hdr._pad != UInt16(0))
    assert_false(uring.pbuf_pool.kernel_done[2])
    assert_equal(uring.pbuf_pool.active_lease_total(), 0)

    # CQE 3 (terminating multishot): first_bid=2 @ off 36, res=92 (28B + 64B of bid 3), no F_MORE.
    var b3 = uring.pbuf_pool.peek_head_bid()
    assert_equal(b3, UInt16(2))
    var cqe_m3 = io_uring_cqe(
        user_data=UInt64(Int(hp)),
        res=Int32(92),
        flags=IORING_CQE_F_BUFFER
        | IORING_CQE_F_SOCK_NONEMPTY
        | (UInt32(b3) << IORING_CQE_BUFFER_SHIFT),
    )
    assert_true(
        uring.process_cqe(cqe_m3.user_data, cqe_m3.res, cqe_m3.flags, wh)
    )
    assert_false(cb_state.failed)
    assert_equal(cb_state.cqes_seen, 3)
    assert_equal(cb_state.out_len, 288)
    assert_equal(uring._inflight_ops, 0)
    assert_equal(hdr.state, OpStateCode.DONE)
    assert_equal(hdr._pad, UInt16(0))
    assert_equal(uring.pbuf_pool.active_lease_total(), 0)
    assert_true(uring.verify_zero_leaks())

    # Verify exact byte continuity across all 3 multishot bundle CQEs (288B total).
    # Segment order: bid 3 (64B), bid 0 (32B), bid 1 (64B), bid 2 (36B + 28B = 64B), bid 3 (64B).
    for i in range(64):
        assert_equal(out_buf[i], UInt8((4 * 48 + i) & 0xFF))
    for i in range(32):
        assert_equal(out_buf[64 + i], UInt8((1 * 48 + i) & 0xFF))
    for i in range(64):
        assert_equal(out_buf[96 + i], UInt8((2 * 48 + i) & 0xFF))
    for i in range(64):
        assert_equal(out_buf[160 + i], UInt8((3 * 48 + i) & 0xFF))
    for i in range(64):
        assert_equal(out_buf[224 + i], UInt8((4 * 48 + i) & 0xFF))

    # C. Empty (res == 0) bundle CQE carrying IORING_CQE_F_BUFFER recycles cleanly with zero leaks.
    var b_empty = uring.pbuf_pool.peek_head_bid()
    uring.submit_recv_bundle_persistent(
        hp, Int32(7), UInt16(0), wh, multishot=True
    )
    var cqe_empty = io_uring_cqe(
        user_data=UInt64(Int(hp)),
        res=Int32(0),
        flags=IORING_CQE_F_BUFFER
        | (UInt32(b_empty) << IORING_CQE_BUFFER_SHIFT),
    )
    assert_true(
        uring.process_cqe(
            cqe_empty.user_data, cqe_empty.res, cqe_empty.flags, wh
        )
    )
    assert_equal(cb_state.empty_seen, 1)
    assert_equal(uring._inflight_ops, 0)
    assert_equal(hdr.state, OpStateCode.DONE)
    assert_equal(hdr._pad, UInt16(0))
    assert_equal(uring.pbuf_pool.active_lease_total(), 0)
    assert_true(uring.pbuf_pool.in_kernel_ring[Int(b_empty)])
    assert_true(uring.verify_zero_leaks())

    _pin_stack(uring)
    _pin_stack(out_buf)
    _pin_stack(cb_state)
    _pin_stack(wh)
    _pin_stack(hdr)
    _pin_stack(now_ns)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
