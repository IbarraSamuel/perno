from std.atomic import Atomic, Ordering, fence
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
from std.sys import CompilationTarget, inlined_assembly, size_of
from std.testing import assert_equal, assert_false, assert_true, TestSuite
from std.time import perf_counter_ns, sleep

from perno.core.combinators import IoSelect, SleepSender, WithTimeout
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.linear import BufLease, InFlightOp, OwnedInFlightOp
from perno.core.waker import (
    DoorbellHandle,
    PARK_PARKED,
    PARK_RUNNING,
    ShardWaker,
)
from perno.io import ProactorIo, SockAddr, TcpListener, TcpStream, io_select
from perno.mem.arena import CancelQuarantine
from perno.mem.clock import CalibratedClock
from perno.mem.slab import SlabAllocator
from perno.proactor.traits import Proactor, ProactorConfig
from perno.proactor.macos_kqueue import KQUEUE_BATCH_CAP, KqueueProactor
from perno.proactor.readiness import (
    FILE_POOL_MAX_OVERFLOW_CAP,
    FILE_POOL_QUEUE_CAP,
    FdSlot,
    PendingIo,
    ReadinessAdapter,
    _BlockingPoolShared,
    _FileJob,
    _FileJobKind,
    _is_transient_accept_err,
)
from perno.sync.mpsc import VyukovMpscNode, VyukovMpscQueue
from perno.sys.linux_uring import IORING_CQE_F_BUFFER
from perno.sys.macos_kqueue import EVFILT_WRITE, kevent64_s
from perno.sys.posix import getpid
from perno.sys.socket import (
    AF_INET,
    F_GETFL,
    IPPROTO_TCP,
    O_CREAT,
    O_NONBLOCK,
    O_RDWR,
    O_TRUNC,
    SHUT_RDWR,
    SHUT_WR,
    SOCK_DGRAM,
    SOCK_STREAM,
    SOL_SOCKET,
    SO_NOSIGPIPE,
    TCP_NODELAY,
    bind,
    close,
    fcntl,
    getsockname,
    getsockopt,
    listen,
    make_sockaddr_in_ipv4,
    open_file,
    send,
    sendto,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_tcp_nodelay,
    shutdown,
    sockaddr_in,
    sockaddr_in_port,
)
from perno.sys.socket import socket as sys_socket
from perno.sys.thread import Thread


# ===-----------------------------------------------------------------------===#
# Helpers
# ===-----------------------------------------------------------------------===#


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

    def keep_alive(self):
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](self._alloc.unsafe_ptr())

    def __deinit__(deinit self):
        dealloc(self._alloc^)


def _unlink_file(path: String):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        _ = external_call["unlink", c_int](p.as_c_string_span())


def _create_loopback_listener() raises -> Tuple[Int32, UInt16]:
    var fd = sys_socket(AF_INET, SOCK_STREAM, 0)
    assert_true(fd >= 0, "socket(AF_INET, SOCK_STREAM) failed")
    assert_equal(set_reuseaddr(fd, True), c_int(0))
    assert_equal(set_nonblocking(fd), c_int(0))
    assert_equal(set_nosigpipe(fd, True), c_int(0))
    assert_equal(set_tcp_nodelay(fd, True), c_int(0))

    var sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    var rc_bind = bind(
        fd,
        Pointer(to=sa).unsafe_bitcast[NoneType](),
        c_uint(size_of[sockaddr_in]()),
    )
    assert_equal(rc_bind, c_int(0), "bind loopback failed")
    assert_equal(listen(fd, c_int(128)), c_int(0), "listen failed")

    var bound_sa = sockaddr_in()
    var sa_len = c_uint(size_of[sockaddr_in]())
    var rc_name = getsockname(
        fd,
        Pointer(to=bound_sa).unsafe_bitcast[NoneType](),
        Pointer(to=sa_len),
    )
    assert_equal(rc_name, c_int(0), "getsockname failed")
    var port = sockaddr_in_port(bound_sa)
    assert_true(port > UInt16(0), "ephemeral port must be non-zero")
    return (Int32(fd), port)


def _create_tcp_client_socket() raises -> Int32:
    var fd = sys_socket(AF_INET, SOCK_STREAM, 0)
    assert_true(fd >= 0, "client socket() failed")
    assert_equal(set_nonblocking(fd), c_int(0))
    assert_equal(set_nosigpipe(fd, True), c_int(0))
    assert_equal(set_tcp_nodelay(fd, True), c_int(0))
    return Int32(fd)


def _connect_loopback_pair(
    mut proactor: KqueueProactor,
    mut worker: WorkerHandle,
) raises -> Tuple[Int32, Int32, Int32]:
    """Returns (listen_fd, client_fd, accepted_fd) over live macOS loopback."""
    var listener_info = _create_loopback_listener()
    var listen_fd = listener_info[0]
    var port = listener_info[1]
    var client_fd = _create_tcp_client_socket()

    var dummy_buf = _TestBuf[UInt8](16)
    var dummy_ptr = dummy_buf.ptr()

    var accept_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        dummy_ptr, 0, listen_fd, OpKind.ACCEPT
    )
    var connect_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        dummy_ptr, 0, client_fd, OpKind.CONNECT
    )

    var peer_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), port)
    var peer_ptr = (
        Pointer(to=peer_sa)
        .unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](peer_ptr)
    proactor.submit_connect(
        connect_op.header_ptr(),
        client_fd,
        peer_ptr,
        UInt32(size_of[sockaddr_in]()),
        worker,
    )
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](peer_ptr)
    _ = peer_sa
    proactor.submit_accept_multi(accept_op.header_ptr(), listen_fd, worker)
    var acc_hdr = accept_op.header_ptr()
    var con_hdr = connect_op.header_ptr()
    var spins = 0
    while (
        acc_hdr[].state != OpStateCode.DONE
        or con_hdr[].state != OpStateCode.DONE
    ) and spins < 1000:
        var n = proactor.harvest_completions(64, worker)
        if (
            acc_hdr[].state == OpStateCode.DONE
            and con_hdr[].state == OpStateCode.DONE
        ):
            break
        if n == 0:
            _ = proactor.poll_and_wait(Optional(UInt64(5_000_000)), worker)
        spins += 1
    var accepted_fd: Int32
    try:
        accepted_fd = Int32(accept_op^.await_complete(proactor, worker))
    except err:
        _ = connect_op^.cancel_and_drain(proactor, worker)
        raise err
    var conn_rc = connect_op^.await_complete(proactor, worker)

    assert_equal(conn_rc, 0, "connect must complete with 0")
    assert_true(accepted_fd >= 0, "accept must yield valid fd")
    _ = set_nonblocking(c_int(accepted_fd))
    _ = set_nosigpipe(c_int(accepted_fd), True)
    _ = set_tcp_nodelay(c_int(accepted_fd), True)
    dummy_buf.keep_alive()
    return (listen_fd, client_fd, accepted_fd)


def _slab_cleanup_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var slab_ptr = ctx.unsafe_bitcast[SlabAllocator[]]()
    slab_ptr[].free(hdr.unsafe_bitcast[NoneType]())


struct _DoorbellThreadArgs(Movable):
    var waker: ShardWaker
    var op_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var sent_flag: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        waker: ShardWaker,
        op_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        sent_flag: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
    ):
        self.waker = waker.copy()
        self.op_ptr = op_ptr
        self.sent_flag = sent_flag


def _doorbell_sender_thread(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    sleep(0.015)
    var args = arg.unsafe_bitcast[_DoorbellThreadArgs]()
    args[].waker.wake_header(args[].op_ptr)
    args[].sent_flag[].store[ordering=Ordering.release](UInt8(1))
    return arg


# ===-----------------------------------------------------------------------===#
# Live macOS KqueueProactor Tests
# ===-----------------------------------------------------------------------===#


def test_kqueue_tcp_loopback_and_zero_write_arm() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var proactor = KqueueProactor(ProactorConfig())

    var pair = _connect_loopback_pair(proactor, worker)
    var listen_fd = pair[0]
    var client_fd = pair[1]
    var accepted_fd = pair[2]

    var tx_buf = _TestBuf[UInt8](256)
    var rx_buf = _TestBuf[UInt8](256)
    var tx_ptr = tx_buf.ptr()
    var rx_ptr = rx_buf.ptr()

    for i in range(128):
        tx_ptr[unsafe_offset=i] = UInt8((i * 7 + 13) & 0xFF)
        rx_ptr[unsafe_offset=i] = 0

    var arms_before = proactor.kqueue_write_arm_count

    # Single ready write + recv round-trip
    var send_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 128, client_fd, OpKind.SEND
    )
    proactor.submit_send(send_op.header_ptr(), client_fd, tx_ptr, 128, worker)
    var completed_inline = send_op.is_done()
    var sent_n = send_op^.await_complete(proactor, worker)
    assert_true(
        completed_inline,
        "ready loopback write must complete inline with 0 kevent64 round-trips",
    )
    assert_equal(sent_n, 128)
    assert_equal(
        proactor.kqueue_write_arm_count,
        arms_before,
        "kqueue_write_arm_count must remain 0 on ready socket writes",
    )

    var recv_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 128, accepted_fd, OpKind.RECV
    )
    proactor.submit_recv(recv_op.header_ptr(), accepted_fd, rx_ptr, 128, worker)
    var recvd_n = recv_op^.await_complete(proactor, worker)
    assert_equal(recvd_n, 128)
    for i in range(128):
        assert_equal(rx_ptr[unsafe_offset=i], tx_ptr[unsafe_offset=i])

    # 32-iteration ping-pong burst: verify zero write-arm kevent64 round-trips throughout
    for round in range(32):
        for i in range(64):
            tx_ptr[unsafe_offset=i] = UInt8((round * 11 + i) & 0xFF)
            rx_ptr[unsafe_offset=i] = 0

        var c_send = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            tx_ptr, 64, client_fd, OpKind.SEND
        )
        proactor.submit_send(c_send.header_ptr(), client_fd, tx_ptr, 64, worker)
        assert_equal(c_send^.await_complete(proactor, worker), 64)

        var s_recv = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            rx_ptr, 64, accepted_fd, OpKind.RECV
        )
        proactor.submit_recv(
            s_recv.header_ptr(), accepted_fd, rx_ptr, 64, worker
        )
        assert_equal(s_recv^.await_complete(proactor, worker), 64)

        var s_send = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            rx_ptr, 64, accepted_fd, OpKind.SEND
        )
        proactor.submit_send(
            s_send.header_ptr(), accepted_fd, rx_ptr, 64, worker
        )
        assert_equal(s_send^.await_complete(proactor, worker), 64)

        var c_recv = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            rx_ptr, 64, client_fd, OpKind.RECV
        )
        proactor.submit_recv(c_recv.header_ptr(), client_fd, rx_ptr, 64, worker)
        assert_equal(c_recv^.await_complete(proactor, worker), 64)
        for i in range(64):
            assert_equal(rx_ptr[unsafe_offset=i], tx_ptr[unsafe_offset=i])

    assert_equal(
        proactor.kqueue_write_arm_count,
        arms_before,
        (
            "ready loopback burst must trigger 0 EVFILT_WRITE kevent64"
            " registrations"
        ),
    )

    tx_buf.keep_alive()
    rx_buf.keep_alive()
    _ = now_ns
    _ = close(c_int(accepted_fd))
    _ = close(c_int(client_fd))
    _ = close(c_int(listen_fd))


def test_kqueue_buffered_recv_and_buf_lease_recycling() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var cfg = ProactorConfig()
    cfg.pbuf_ring_entries = 16
    cfg.pbuf_size = 4096
    var proactor = KqueueProactor(cfg)

    var pair = _connect_loopback_pair(proactor, worker)
    var listen_fd = pair[0]
    var client_fd = pair[1]
    var accepted_fd = pair[2]

    var tx_buf = _TestBuf[UInt8](256)
    var tx_ptr = tx_buf.ptr()
    var hdr_buf = _TestBuf[IntrusiveOpHeader](1)
    var hdr_ptr = hdr_buf.ptr()

    # Loop 64 times (> pbuf_ring_entries=16) to prove BufLease recycling prevents pool exhaustion
    for iter_idx in range(64):
        for i in range(128):
            tx_ptr[unsafe_offset=i] = UInt8((iter_idx + i * 3) & 0xFF)

        var send_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            tx_ptr, 128, client_fd, OpKind.SEND
        )
        proactor.submit_send(
            send_op.header_ptr(), client_fd, tx_ptr, 128, worker
        )
        assert_equal(send_op^.await_complete(proactor, worker), 128)

        def _make_hdr() -> IntrusiveOpHeader:
            return IntrusiveOpHeader(OpKind.RECV_BUFFERED)

        hdr_ptr.unsafe_write(init_with=_make_hdr)
        hdr_ptr[].state = OpStateCode.SUBMITTED
        proactor.submit_recv_buffered(hdr_ptr, accepted_fd, UInt16(0), worker)
        while hdr_ptr[].state != OpStateCode.DONE:
            var n = proactor.harvest_completions(64, worker)
            if hdr_ptr[].state == OpStateCode.DONE:
                break
            if n == 0:
                _ = proactor.poll_and_wait(Optional(UInt64(10_000_000)), worker)

        assert_true(hdr_ptr[].res > 0, "buffered recv must receive bytes")
        assert_true((hdr_ptr[].flags & IORING_CQE_F_BUFFER) != 0)
        var lease = proactor.take_lease_or_raise(
            UInt16(0), hdr_ptr[].res, hdr_ptr[].flags
        )
        with lease^.scope(proactor) as span:
            assert_equal(len(span), 128)
            for i in range(128):
                assert_equal(span[i], tx_ptr[unsafe_offset=i])

    assert_equal(
        proactor.active_lease_total(), 0, "all BufLeases must be recycled"
    )
    assert_true(proactor.verify_zero_leaks(), "zero slab/lease leaks")

    tx_buf.keep_alive()
    hdr_buf.keep_alive()
    _ = now_ns
    _ = close(c_int(accepted_fd))
    _ = close(c_int(client_fd))
    _ = close(c_int(listen_fd))


def test_kqueue_cancel_and_drain_and_quarantine() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var proactor = KqueueProactor(ProactorConfig())
    var slab = SlabAllocator(UInt16(0))
    var quarantine = CancelQuarantine()

    var pair = _connect_loopback_pair(proactor, worker)
    var listen_fd = pair[0]
    var client_fd = pair[1]
    var accepted_fd = pair[2]

    # 1. InFlightOp cancel_and_drain on a quiet socket (never sent bytes)
    var rx_buf = _TestBuf[UInt8](128)
    var rx_ptr = rx_buf.ptr()
    var pending_recv = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 128, accepted_fd, OpKind.RECV
    )
    proactor.submit_recv(
        pending_recv.header_ptr(), accepted_fd, rx_ptr, 128, worker
    )
    var pending_was_done = pending_recv.is_done()
    var canceled_res = pending_recv^.cancel_and_drain(proactor, worker)
    assert_false(pending_was_done)
    assert_false(Bool(canceled_res), "cancel_and_drain should return None")

    # 2. OwnedInFlightOp (slab-allocated) cancel_to_quarantine
    var owned_hdr_opt = slab.alloc[IntrusiveOpHeader]()
    assert_true(Bool(owned_hdr_opt))
    var owned_hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    if case .some(p) = owned_hdr_opt:
        owned_hdr = p
    else:
        raise Error("slab alloc header failed")

    var owned_buf_opt = slab.alloc_bytes(256)
    assert_true(Bool(owned_buf_opt))
    var owned_buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    if case .some(bp) = owned_buf_opt:
        owned_buf = bp.unsafe_bitcast[UInt8]()
    else:
        raise Error("slab alloc buf failed")

    var owned = OwnedInFlightOp[KqueueProactor](
        owned_hdr, owned_buf, 256, accepted_fd, OpKind.RECV
    )
    proactor.submit_recv(
        owned.header_ptr(), accepted_fd, owned_buf, 256, worker
    )
    var slab_ctx = MutOpaquePointer[MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=slab))
    )
    owned^.cancel_to_quarantine(
        proactor, quarantine, _slab_cleanup_cb, slab_ctx
    )

    var loops = 0
    while not quarantine.is_empty() and loops < 1000:
        _ = proactor.harvest_completions(64, worker)
        _ = quarantine.reap()
        loops += 1

    assert_true(quarantine.is_empty(), "CancelQuarantine must drain cleanly")
    slab.free(owned_buf.unsafe_bitcast[NoneType]())
    assert_equal(slab.local_allocs(), slab.local_frees())

    # 3. DONE guard on InFlightOp.cancel_and_drain when op already completed
    var tx_buf = _TestBuf[UInt8](16)
    var tx_ptr = tx_buf.ptr()
    tx_ptr[unsafe_offset=0] = UInt8(0xAB)
    var tx_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 1, client_fd, OpKind.SEND
    )
    proactor.submit_send(tx_op.header_ptr(), client_fd, tx_ptr, 1, worker)
    var tx_was_done = tx_op.is_done()
    var already_done_res = tx_op^.cancel_and_drain(proactor, worker)
    assert_true(tx_was_done)
    assert_true(Bool(already_done_res))
    if case .some(n) = already_done_res:
        assert_equal(n, 1)

    rx_buf.keep_alive()
    tx_buf.keep_alive()
    _ = now_ns
    _ = close(c_int(accepted_fd))
    _ = close(c_int(client_fd))
    _ = close(c_int(listen_fd))


def test_kqueue_evfilt_user_doorbell_cross_thread() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var clock = CalibratedClock()
    var now_ns = clock.now_ns()
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var proactor = KqueueProactor(ProactorConfig())

    var park_state = Atomic[UInt8](PARK_RUNNING)
    var mpsc = VyukovMpscQueue()
    var doorbell = proactor.make_doorbell(
        Pointer(to=park_state).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var waker = ShardWaker(
        Pointer(to=mpsc).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        doorbell.copy(),
    )

    # Ringing while RUNNING is a zero-syscall no-op
    doorbell.ring_if_parked()
    assert_equal(park_state.load[ordering=Ordering.acquire](), PARK_RUNNING)

    var wake_hdr = IntrusiveOpHeader(OpKind.TASK, user_tag=UInt32(0x1234CAFE))
    var sent_flag = Atomic[UInt8](UInt8(0))
    var targs = _DoorbellThreadArgs(
        waker,
        Pointer(to=wake_hdr).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=sent_flag).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )

    var thread = Thread.spawn(
        _doorbell_sender_thread,
        Pointer(to=targs)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )

    # Dekker protocol: store(PARKED) + seq fence + re-check queue before kevent64 wait
    var t0 = clock.now_ns()
    var woke_early = False
    while not mpsc.has_pending_nonblocking():
        park_state.store[ordering=Ordering.release](PARK_PARKED)
        fence[ordering=Ordering.sequential]()
        if mpsc.has_pending_nonblocking():
            park_state.store[ordering=Ordering.relaxed](PARK_RUNNING)
            woke_early = True
            break
        _ = proactor.poll_and_wait(Optional(UInt64(2_000_000_000)), worker)
        park_state.store[ordering=Ordering.relaxed](PARK_RUNNING)
        if mpsc.has_pending_nonblocking():
            woke_early = True
            break

    var elapsed_ns = clock.now_ns() - t0
    assert_equal(thread.join(), c_int(0))
    assert_true(woke_early, "EVFILT_USER doorbell must wake parked kqueue")
    assert_true(
        elapsed_ns < UInt64(1_000_000_000),
        "doorbell wakeup must happen well before 2s timeout",
    )

    var pop = mpsc.try_pop()
    assert_true(pop.is_item(), "MPSC inbox must contain waker node")
    var popped_hdr = IntrusiveOpHeader.from_mpsc_node_ptr(pop.take_item())
    assert_equal(popped_hdr[].user_tag, UInt32(0x1234CAFE))
    assert_true(proactor.doorbell_wake_events >= 1)
    _ = targs
    _ = wake_hdr
    _ = sent_flag
    _ = now_ns


def test_kqueue_blocking_file_pool_read_write_fsync() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var proactor = KqueueProactor(ProactorConfig())

    var pid = getpid()
    var path = String(t"/tmp/perno_kqueue_file_pool_test_{pid}.bin")
    _unlink_file(path)

    var fd_raw = open_file(path, O_RDWR | O_CREAT | O_TRUNC, c_int(0o644))
    assert_true(fd_raw >= 0, "open_file in /tmp failed")
    var fd = Int32(fd_raw)

    var tx_buf = _TestBuf[UInt8](4096)
    var rx_buf = _TestBuf[UInt8](4096)
    var tx_ptr = tx_buf.ptr()
    var rx_ptr = rx_buf.ptr()

    try:
        for i in range(4096):
            tx_ptr[unsafe_offset=i] = UInt8((i * 13 + 7) & 0xFF)
            rx_ptr[unsafe_offset=i] = 0

        # Async write at offset 0
        var w0 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            tx_ptr, 4096, fd, OpKind.WRITE_AT
        )
        proactor.submit_file_write(
            w0.header_ptr(), fd, tx_ptr, 4096, Int64(0), worker
        )
        assert_equal(w0^.await_complete(proactor, worker), 4096)

        # Async write 512 bytes at offset 8192
        var w1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            tx_ptr, 512, fd, OpKind.WRITE_AT
        )
        proactor.submit_file_write(
            w1.header_ptr(), fd, tx_ptr, 512, Int64(8192), worker
        )
        assert_equal(w1^.await_complete(proactor, worker), 512)

        # Async fsync (normal + F_FULLFSYNC)
        var fs0 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            tx_ptr, 0, fd, OpKind.FSYNC
        )
        proactor.submit_fsync(fs0.header_ptr(), fd, False, worker)
        assert_equal(fs0^.await_complete(proactor, worker), 0)

        var fs1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            tx_ptr, 0, fd, OpKind.FSYNC
        )
        proactor.submit_fsync(fs1.header_ptr(), fd, True, worker)
        assert_equal(fs1^.await_complete(proactor, worker), 0)

        # Async read back offset 0
        var r0 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            rx_ptr, 4096, fd, OpKind.READ_AT
        )
        proactor.submit_file_read(
            r0.header_ptr(), fd, rx_ptr, 4096, Int64(0), worker
        )
        assert_equal(r0^.await_complete(proactor, worker), 4096)
        for i in range(4096):
            assert_equal(rx_ptr[unsafe_offset=i], tx_ptr[unsafe_offset=i])

        # Async read back offset 8192
        for i in range(512):
            rx_ptr[unsafe_offset=i] = 0
        var r1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            rx_ptr, 512, fd, OpKind.READ_AT
        )
        proactor.submit_file_read(
            r1.header_ptr(), fd, rx_ptr, 512, Int64(8192), worker
        )
        assert_equal(r1^.await_complete(proactor, worker), 512)
        for i in range(512):
            assert_equal(rx_ptr[unsafe_offset=i], tx_ptr[unsafe_offset=i])

        var cl = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            rx_ptr, 0, fd, OpKind.CLOSE
        )
        proactor.submit_close(cl.header_ptr(), fd, worker)
        assert_equal(cl^.await_complete(proactor, worker), 0)
        fd = -1
    finally:
        if fd >= 0:
            _ = close(c_int(fd))
        _unlink_file(path)

    tx_buf.keep_alive()
    rx_buf.keep_alive()
    _ = now_ns


def test_kqueue_udp_and_socket_options() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var proactor = KqueueProactor(ProactorConfig())

    # 1. Verify O_NONBLOCK + SO_NOSIGPIPE + TCP_NODELAY on configured TCP socket
    var pair = _connect_loopback_pair(proactor, worker)
    var listen_fd = pair[0]
    var client_fd = pair[1]
    var accepted_fd = pair[2]

    var fl = fcntl(c_int(client_fd), F_GETFL, 0)
    assert_true((fl & O_NONBLOCK) != 0, "O_NONBLOCK must be set")

    var opt_val: c_int = 0
    var opt_len = c_uint(size_of[c_int]())
    assert_equal(
        getsockopt(
            c_int(client_fd),
            SOL_SOCKET,
            SO_NOSIGPIPE,
            Pointer(to=opt_val).unsafe_bitcast[NoneType](),
            Pointer(to=opt_len),
        ),
        c_int(0),
    )
    assert_true(opt_val != c_int(0), "SO_NOSIGPIPE must be enabled")

    opt_val = 0
    opt_len = c_uint(size_of[c_int]())
    assert_equal(
        getsockopt(
            c_int(client_fd),
            IPPROTO_TCP,
            TCP_NODELAY,
            Pointer(to=opt_val).unsafe_bitcast[NoneType](),
            Pointer(to=opt_len),
        ),
        c_int(0),
    )
    assert_true(opt_val != c_int(0), "TCP_NODELAY must be enabled")

    # Shutdown & close peer via proactor.submit_close (resets FdTable cleanly) and confirm write does NOT kill process with SIGPIPE
    var tx_buf = _TestBuf[UInt8](64)
    var tx_ptr = tx_buf.ptr()
    for i in range(64):
        tx_ptr[unsafe_offset=i] = UInt8(i)

    _ = shutdown(c_int(accepted_fd), SHUT_RDWR)
    var close_acc = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 0, accepted_fd, OpKind.CLOSE
    )
    proactor.submit_close(close_acc.header_ptr(), accepted_fd, worker)
    assert_equal(close_acc^.await_complete(proactor, worker), 0)

    for _ in range(4):
        var s_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            tx_ptr, 64, client_fd, OpKind.SEND
        )
        proactor.submit_send(s_op.header_ptr(), client_fd, tx_ptr, 64, worker)
        try:
            _ = s_op^.await_complete(proactor, worker)
        except err:
            assert_true(
                err == IoError.PIPE or err == IoError.CONNRESET,
                "expected EPIPE or ECONNRESET without SIGPIPE",
            )
            break

    var close_cli = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 0, client_fd, OpKind.CLOSE
    )
    proactor.submit_close(close_cli.header_ptr(), client_fd, worker)
    assert_equal(close_cli^.await_complete(proactor, worker), 0)

    var close_lis = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 0, listen_fd, OpKind.CLOSE
    )
    proactor.submit_close(close_lis.header_ptr(), listen_fd, worker)
    assert_equal(close_lis^.await_complete(proactor, worker), 0)

    # 2. UDP loopback datagram + KqueueProactor recv readiness
    var udp_srv = sys_socket(AF_INET, SOCK_DGRAM, 0)
    var udp_cli = sys_socket(AF_INET, SOCK_DGRAM, 0)
    assert_true(udp_srv >= 0 and udp_cli >= 0)
    assert_equal(set_nonblocking(udp_srv), c_int(0))
    assert_equal(set_nonblocking(udp_cli), c_int(0))
    assert_equal(set_nosigpipe(udp_srv, True), c_int(0))
    assert_equal(set_nosigpipe(udp_cli, True), c_int(0))

    var udp_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    assert_equal(
        bind(
            udp_srv,
            Pointer(to=udp_sa).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        ),
        c_int(0),
    )
    var bound_udp = sockaddr_in()
    var udp_len = c_uint(size_of[sockaddr_in]())
    assert_equal(
        getsockname(
            udp_srv,
            Pointer(to=bound_udp).unsafe_bitcast[NoneType](),
            Pointer(to=udp_len),
        ),
        c_int(0),
    )
    var udp_port = sockaddr_in_port(bound_udp)
    var dst_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), udp_port)

    var sent_udp = sendto(
        udp_cli,
        tx_ptr.unsafe_bitcast[NoneType](),
        32,
        c_int(0),
        Pointer(to=dst_sa).unsafe_bitcast[NoneType](),
        c_uint(size_of[sockaddr_in]()),
    )
    assert_equal(sent_udp, 32)

    var rx_buf = _TestBuf[UInt8](64)
    var rx_ptr = rx_buf.ptr()
    for i in range(64):
        rx_ptr[unsafe_offset=i] = 0

    var udp_recv_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 64, Int32(udp_srv), OpKind.RECV
    )
    proactor.submit_recv(
        udp_recv_op.header_ptr(), Int32(udp_srv), rx_ptr, 64, worker
    )
    var n_udp = udp_recv_op^.await_complete(proactor, worker)
    assert_equal(n_udp, 32)
    for i in range(32):
        assert_equal(rx_ptr[unsafe_offset=i], tx_ptr[unsafe_offset=i])

    tx_buf.keep_alive()
    rx_buf.keep_alive()
    _ = now_ns
    _ = close(udp_srv)
    _ = close(udp_cli)


def test_readiness_negative_fd_returns_ebadf() raises:
    """BL-04 regression: negative FDs must complete cleanly with EBADF instead of OOB indexing.
    """
    comptime if not CompilationTarget.is_macos():
        return

    var proactor = KqueueProactor(ProactorConfig())
    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var buf = _TestBuf[UInt8](32)
    var buf_ptr = buf.ptr()
    var sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(1))

    # submit_accept_multi(-1)
    var acc_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        buf_ptr, 0, Int32(-1), OpKind.ACCEPT
    )
    proactor.submit_accept_multi(acc_op.header_ptr(), Int32(-1), worker)
    var acc_badf = False
    try:
        _ = acc_op^.await_complete(proactor, worker)
    except err:
        acc_badf = err == IoError.BADF
    assert_true(acc_badf)

    # submit_recv(-1)
    var recv_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        buf_ptr, 32, Int32(-1), OpKind.RECV
    )
    proactor.submit_recv(recv_op.header_ptr(), Int32(-1), buf_ptr, 32, worker)
    var recv_badf = False
    try:
        _ = recv_op^.await_complete(proactor, worker)
    except err:
        recv_badf = err == IoError.BADF
    assert_true(recv_badf)

    # submit_recv_buffered(-1)
    var rbuf_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        buf_ptr, 0, Int32(-1), OpKind.RECV_BUFFERED
    )
    proactor.submit_recv_buffered(
        rbuf_op.header_ptr(), Int32(-1), UInt16(0), worker
    )
    var rbuf_badf = False
    try:
        _ = rbuf_op^.await_complete(proactor, worker)
    except err:
        rbuf_badf = err == IoError.BADF
    assert_true(rbuf_badf)

    # submit_send(-1)
    var send_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        buf_ptr, 32, Int32(-1), OpKind.SEND
    )
    proactor.submit_send(
        send_op.header_ptr(),
        Int32(-1),
        buf_ptr.unsafe_mut_cast[False](),
        32,
        worker,
    )
    var send_badf = False
    try:
        _ = send_op^.await_complete(proactor, worker)
    except err:
        send_badf = err == IoError.BADF
    assert_true(send_badf)

    # submit_connect(-1)
    var conn_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        buf_ptr, 0, Int32(-1), OpKind.CONNECT
    )
    proactor.submit_connect(
        conn_op.header_ptr(),
        Int32(-1),
        Pointer(to=sa)
        .unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        UInt32(size_of[sockaddr_in]()),
        worker,
    )
    var conn_badf = False
    try:
        _ = conn_op^.await_complete(proactor, worker)
    except err:
        conn_badf = err == IoError.BADF
    assert_true(conn_badf)

    # submit_close(-1)
    var close_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        buf_ptr, 0, Int32(-1), OpKind.CLOSE
    )
    proactor.submit_close(close_op.header_ptr(), Int32(-1), worker)
    var close_badf = False
    try:
        _ = close_op^.await_complete(proactor, worker)
    except err:
        close_badf = err == IoError.BADF
    assert_true(close_badf)

    assert_true(proactor.verify_zero_leaks())
    buf.keep_alive()
    _ = sa
    _ = now_ns


def test_kqueue_with_timeout_cancels_recv_and_buffered_lease() raises:
    """BL-11 regression: WithTimeout & RecvTimeoutSender cancel pending recv in ~5ms with zero leaks.
    """
    comptime if not CompilationTarget.is_macos():
        return

    from perno.sched.worker import CoreShard

    var shard = CoreShard[KqueueProactor](shard_id=UInt16(0))
    var pio = ProactorIo[KqueueProactor](shard)

    var listener = TcpListener.bind(SockAddr.loopback(0))
    var addr = listener.local_addr()
    var cli = TcpStream.connect(pio, addr)
    var srv = listener.accept(pio)

    var rpc_buf = Array[UInt8, 64](fill=UInt8(0))

    # 1. WithTimeout(cli.recv_sender(...), 5ms) cancels pending recv cleanly!
    var t0 = perf_counter_ns()
    var timed_out_1 = False
    try:
        _ = pio.async_op(
            WithTimeout(
                cli.recv_sender(shard.proactor_ref(), rpc_buf.unsafe_ptr(), 64),
                UInt64(5_000_000),
            )
        )
    except err:
        assert_equal(err, IoError.TIMED_OUT)
        timed_out_1 = True
    var elapsed_1_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
    assert_true(timed_out_1)
    assert_true(elapsed_1_ms < 80.0)

    # 2. WithTimeout(cli.recv_buffered_sender(...), 5ms) works with linear BufLease & 0 leaks!
    var t1 = perf_counter_ns()
    var timed_out_2 = False
    try:
        var lease = pio.async_op(
            WithTimeout(
                cli.recv_buffered_sender(shard.proactor_ref()),
                UInt64(5_000_000),
            )
        )
        lease^.release(shard.proactor_ref())
    except err:
        assert_equal(err, IoError.TIMED_OUT)
        timed_out_2 = True
    var elapsed_2_ms = Float64(perf_counter_ns() - t1) / 1_000_000.0
    assert_true(timed_out_2)
    assert_true(elapsed_2_ms < 80.0)
    assert_equal(shard.proactor_ref().active_lease_total(), 0)

    # 3. RecvTimeoutSender cancels on silent peer, then reuses socket & buffer cleanly!
    var t2 = perf_counter_ns()
    var timed_out_3 = False
    try:
        _ = pio.async_op(
            cli.recv_timeout_sender(
                shard.proactor_ref(), Span(rpc_buf), UInt64(5_000_000)
            )
        )
    except err:
        assert_equal(err, IoError.TIMED_OUT)
        timed_out_3 = True
    var elapsed_3_ms = Float64(perf_counter_ns() - t2) / 1_000_000.0
    assert_true(timed_out_3)
    assert_true(elapsed_3_ms < 80.0)

    # Reuse the exact same socket & buffer after 3 timeouts
    var reply = Array[UInt8, 4](fill=UInt8(0x2A))
    _ = srv.send_all(pio, reply.unsafe_ptr().unsafe_mut_cast[False](), 4)
    var n = pio.async_op(
        cli.recv_timeout_sender(
            shard.proactor_ref(), Span(rpc_buf), UInt64(50_000_000)
        )
    )
    assert_equal(n, 4)
    assert_equal(rpc_buf[0], UInt8(0x2A))

    # 4. RecvBufferedTimeoutSender + WithTimeout(recv_buffered_sender) happy path
    _ = srv.send_all(pio, reply.unsafe_ptr().unsafe_mut_cast[False](), 4)
    var ok_lease = pio.async_op(
        cli.recv_buffered_timeout_sender(
            shard.proactor_ref(), UInt64(50_000_000)
        )
    )
    with ok_lease^.scope(shard.proactor_ref()) as sp:
        assert_equal(len(sp), 4)
        assert_equal(sp[0], UInt8(0x2A))

    # 5. io_select with SleepSender(1ms) vs SleepSender(50ms) cancels 50ms loser immediately!
    var t3 = perf_counter_ns()
    var sel = io_select(
        pio,
        SleepSender(UInt64(1_000_000)),
        SleepSender(UInt64(50_000_000)),
    )
    var elapsed_sel_ms = Float64(perf_counter_ns() - t3) / 1_000_000.0
    assert_true(sel.is_first())
    _ = sel^.take_first()
    assert_true(elapsed_sel_ms < 30.0)

    _ = reply
    cli^.close(pio)
    srv^.close(pio)
    listener^.close(pio)
    assert_equal(shard.proactor_ref().active_lease_total(), 0)
    assert_true(shard.proactor_ref().verify_zero_leaks())
    _ = pio
    _ = shard


def test_kqueue_failed_connect_drains_waiters_and_close_purges_changelist() raises:
    """BL-20 & BL-36 regressions: failed connect drains queued waiters; close purges _changelist.
    """
    comptime if not CompilationTarget.is_macos():
        return

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var proactor = KqueueProactor(ProactorConfig())

    # --- BL-20: Failed non-blocking connect drains queued write_waiters & read_waiters ---
    # Obtain an ephemeral unused loopback port by binding & immediately closing a socket.
    var tmp_fd = sys_socket(AF_INET, SOCK_STREAM, 0)
    assert_true(tmp_fd >= 0)
    var bind_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    assert_equal(
        bind(
            tmp_fd,
            Pointer(to=bind_sa).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        ),
        c_int(0),
    )
    var bound_sa = sockaddr_in()
    var bound_len = c_uint(size_of[sockaddr_in]())
    assert_equal(
        getsockname(
            tmp_fd,
            Pointer(to=bound_sa).unsafe_bitcast[NoneType](),
            Pointer(to=bound_len),
        ),
        c_int(0),
    )
    var closed_port = sockaddr_in_port(bound_sa)

    # Bind cli_fd to a distinct ephemeral port BEFORE closing tmp_fd so Darwin
    # cannot assign closed_port as cli_fd's source port (TCP simultaneous-open
    # self-connect returning OK instead of ECONNREFUSED).
    var cli_fd = sys_socket(AF_INET, SOCK_STREAM, 0)
    assert_true(cli_fd >= 0)
    var cli_bind_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    assert_equal(
        bind(
            cli_fd,
            Pointer(to=cli_bind_sa).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        ),
        c_int(0),
    )
    _ = close(tmp_fd)
    var target_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), closed_port)

    var tx_buf = _TestBuf[UInt8](16)
    var rx_buf = _TestBuf[UInt8](16)
    var tx_ptr = tx_buf.ptr()
    var rx_ptr = rx_buf.ptr()
    for i in range(16):
        tx_ptr[unsafe_offset=i] = UInt8(0x33)

    var conn_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 0, Int32(cli_fd), OpKind.CONNECT
    )
    proactor.submit_connect(
        conn_op.header_ptr(),
        Int32(cli_fd),
        Pointer(to=target_sa)
        .unsafe_bitcast[NoneType]()
        .as_imm()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        UInt32(size_of[sockaddr_in]()),
        worker,
    )

    # Queue BOTH a send (write_waiter) and a recv (read_waiter) behind the pending connect!
    var queued_send = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 16, Int32(cli_fd), OpKind.SEND
    )
    proactor.submit_send(
        queued_send.header_ptr(),
        Int32(cli_fd),
        tx_ptr.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        16,
        worker,
    )
    var queued_recv = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 16, Int32(cli_fd), OpKind.RECV
    )
    proactor.submit_recv(
        queued_recv.header_ptr(), Int32(cli_fd), rx_ptr, 16, worker
    )

    var conn_err = IoError.OK
    try:
        _ = conn_op^.await_complete(proactor, worker)
    except err:
        conn_err = err
    var send_err = IoError.OK
    try:
        _ = queued_send^.await_complete(proactor, worker)
    except err:
        send_err = err
    var recv_err = IoError.OK
    try:
        _ = queued_recv^.await_complete(proactor, worker)
    except err:
        recv_err = err

    assert_equal(conn_err, IoError.CONNREFUSED)
    assert_true(
        send_err != IoError.OK,
        "queued send behind failed connect must fail instead of hanging",
    )
    assert_true(
        recv_err != IoError.OK,
        "queued recv behind failed connect must fail instead of hanging",
    )

    var close_cli = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 0, Int32(cli_fd), OpKind.CLOSE
    )
    proactor.submit_close(close_cli.header_ptr(), Int32(cli_fd), worker)
    assert_equal(close_cli^.await_complete(proactor, worker), 0)

    # --- BL-36: submit_close purges stale ident==fd entries from _changelist ---
    var pair = _connect_loopback_pair(proactor, worker)
    var lfd = pair[0]
    var cfd = pair[1]
    var sfd = pair[2]
    _ = proactor.flush_sq()
    assert_equal(proactor._nchanges, 0)

    # Submit recv on idle sfd -> EAGAIN queues EV_ADD EVFILT_READ in _changelist
    var pending_rx = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 16, sfd, OpKind.RECV
    )
    proactor.submit_recv(pending_rx.header_ptr(), sfd, rx_ptr, 16, worker)
    var nchanges_after_recv = proactor._nchanges
    _ = pending_rx^.cancel_and_drain(proactor, worker)
    assert_equal(nchanges_after_recv, 1)

    # Re-queue a fresh EV_ADD change for sfd to guarantee _nchanges == 1 right before close
    if proactor._nchanges == 0:
        proactor._queue_arm_mask(sfd, UInt8(1))
    assert_equal(proactor._nchanges, 1)

    var close_s = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 0, sfd, OpKind.CLOSE
    )
    proactor.submit_close(close_s.header_ptr(), sfd, worker)
    var nchanges_after_close = proactor._nchanges
    var close_s_rc = close_s^.await_complete(proactor, worker)
    assert_equal(
        nchanges_after_close,
        0,
        "submit_close must purge stale ident==fd changelist entries",
    )
    assert_equal(close_s_rc, 0)

    var close_c = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 0, cfd, OpKind.CLOSE
    )
    proactor.submit_close(close_c.header_ptr(), cfd, worker)
    assert_equal(close_c^.await_complete(proactor, worker), 0)

    var close_l = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 0, lfd, OpKind.CLOSE
    )
    proactor.submit_close(close_l.header_ptr(), lfd, worker)
    assert_equal(close_l^.await_complete(proactor, worker), 0)

    assert_true(proactor.verify_zero_leaks())
    tx_buf.keep_alive()
    rx_buf.keep_alive()
    _ = target_sa
    _ = now_ns


def test_kqueue_ev_data_exact_pipelined_recv_and_eof() raises:
    """BL-28 regression: ev.data read_avail_hint handles exact reads, pipelined reads, and EV_EOF.
    """
    comptime if not CompilationTarget.is_macos():
        return

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var proactor = KqueueProactor(ProactorConfig())
    var pair = _connect_loopback_pair(proactor, worker)
    var lfd = pair[0]
    var cfd = pair[1]
    var sfd = pair[2]

    var tx_buf = _TestBuf[UInt8](128)
    var rx_buf = _TestBuf[UInt8](128)
    var tx_ptr = tx_buf.ptr()
    var rx_ptr = rx_buf.ptr()
    for i in range(128):
        tx_ptr[unsafe_offset=i] = UInt8((i * 5 + 11) & 0xFF)

    # 1. Exact-size 64B write -> 64B read (ev.data == 64 -> read_avail_hint drops to 0)
    var s1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 64, cfd, OpKind.SEND
    )
    proactor.submit_send(
        s1.header_ptr(),
        cfd,
        tx_ptr.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        64,
        worker,
    )
    assert_equal(s1^.await_complete(proactor, worker), 64)

    var r1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 64, sfd, OpKind.RECV
    )
    proactor.submit_recv(r1.header_ptr(), sfd, rx_ptr, 64, worker)
    assert_equal(r1^.await_complete(proactor, worker), 64)
    for i in range(64):
        assert_equal(rx_ptr[unsafe_offset=i], tx_ptr[unsafe_offset=i])

    # 2. Pipelined 128B write -> two sequential 64B reads (ev.data == 128 keeps read_ready=True!)
    var s2 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 128, cfd, OpKind.SEND
    )
    proactor.submit_send(
        s2.header_ptr(),
        cfd,
        tx_ptr.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        128,
        worker,
    )
    assert_equal(s2^.await_complete(proactor, worker), 128)

    var r2a = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 64, sfd, OpKind.RECV
    )
    proactor.submit_recv(r2a.header_ptr(), sfd, rx_ptr, 64, worker)
    assert_equal(r2a^.await_complete(proactor, worker), 64)
    for i in range(64):
        assert_equal(rx_ptr[unsafe_offset=i], tx_ptr[unsafe_offset=i])

    var r2b = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr.unsafe_offset(64), 64, sfd, OpKind.RECV
    )
    proactor.submit_recv(
        r2b.header_ptr(), sfd, rx_ptr.unsafe_offset(64), 64, worker
    )
    assert_equal(r2b^.await_complete(proactor, worker), 64)
    for i in range(64, 128):
        assert_equal(rx_ptr[unsafe_offset=i], tx_ptr[unsafe_offset=i])

    # 3. 64B write followed by peer shutdown/close -> 64B read then 0-byte EOF without hang!
    var s3 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 64, cfd, OpKind.SEND
    )
    proactor.submit_send(
        s3.header_ptr(),
        cfd,
        tx_ptr.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        64,
        worker,
    )
    assert_equal(s3^.await_complete(proactor, worker), 64)
    _ = shutdown(c_int(cfd), SHUT_RDWR)
    var cl_c = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 0, cfd, OpKind.CLOSE
    )
    proactor.submit_close(cl_c.header_ptr(), cfd, worker)
    assert_equal(cl_c^.await_complete(proactor, worker), 0)

    var r3 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 64, sfd, OpKind.RECV
    )
    proactor.submit_recv(r3.header_ptr(), sfd, rx_ptr, 64, worker)
    assert_equal(r3^.await_complete(proactor, worker), 64)

    var r_eof = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 64, sfd, OpKind.RECV
    )
    proactor.submit_recv(r_eof.header_ptr(), sfd, rx_ptr, 64, worker)
    assert_equal(r_eof^.await_complete(proactor, worker), 0)

    var cl_s = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 0, sfd, OpKind.CLOSE
    )
    proactor.submit_close(cl_s.header_ptr(), sfd, worker)
    assert_equal(cl_s^.await_complete(proactor, worker), 0)

    var cl_l = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 0, lfd, OpKind.CLOSE
    )
    proactor.submit_close(cl_l.header_ptr(), lfd, worker)
    assert_equal(cl_l^.await_complete(proactor, worker), 0)

    assert_true(proactor.verify_zero_leaks())
    tx_buf.keep_alive()
    rx_buf.keep_alive()
    _ = now_ns


def _r2_record_cb(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    op[].res = res
    op[].flags = flags
    op[].state = OpStateCode.DONE


def test_r2_edge_01_ev_eof_unread_bytes_unbuffered_and_buffered() raises:
    """R2-EDGE-01 regression: EV_EOF + unread bytes drains trailing data then returns 0 EOF (no hang).
    """
    comptime assert size_of[FdSlot]() == 128, "FdSlot must be 128 B"
    comptime if not CompilationTarget.is_macos():
        return

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var proactor = KqueueProactor(ProactorConfig())

    var tx_buf = _TestBuf[UInt8](64)
    var rx_buf = _TestBuf[UInt8](64)
    var tx_ptr = tx_buf.ptr()
    var rx_ptr = rx_buf.ptr()

    # (a) Unbuffered recv: EV_EOF + ev.data == 10 delivered while idle, then drain 10B + immediate 0 EOF
    var pair1 = _connect_loopback_pair(proactor, worker)
    var lfd1 = pair1[0]
    var cfd1 = pair1[1]
    var sfd1 = pair1[2]

    # Arm EVFILT_READ on sfd1 by doing a 1-byte ping-pong
    tx_ptr[unsafe_offset=0] = UInt8(0x33)
    assert_equal(
        send(c_int(cfd1), tx_ptr.unsafe_bitcast[NoneType](), 1, c_int(0)), 1
    )
    var r_init1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 1, sfd1, OpKind.RECV
    )
    proactor.submit_recv(r_init1.header_ptr(), sfd1, rx_ptr, 1, worker)
    assert_equal(r_init1^.await_complete(proactor, worker), 1)
    # Trigger EAGAIN so sfd1 arms EVFILT_READ and clears read_ready
    var r_arm1 = IntrusiveOpHeader(OpKind.RECV, _r2_record_cb)
    var r_arm1_ptr = Pointer(to=r_arm1).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    proactor.submit_recv(r_arm1_ptr, sfd1, rx_ptr, 64, worker)
    proactor.submit_cancel(r_arm1_ptr)
    _ = proactor.harvest_completions(16, worker)
    assert_equal(r_arm1.state, OpStateCode.DONE)

    # Peer sends 10 bytes and shuts down + closes -> kqueue delivers EV_EOF + ev.data == 10
    for i in range(10):
        tx_ptr[unsafe_offset=i] = UInt8(0x41 + i)
    assert_equal(
        send(c_int(cfd1), tx_ptr.unsafe_bitcast[NoneType](), 10, c_int(0)), 10
    )
    _ = shutdown(c_int(cfd1), SHUT_WR)
    _ = close(c_int(cfd1))
    sleep(0.01)
    _ = proactor.poll_and_wait(UInt64(50_000_000), worker)

    var r_data1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 64, sfd1, OpKind.RECV
    )
    proactor.submit_recv(r_data1.header_ptr(), sfd1, rx_ptr, 64, worker)
    assert_equal(r_data1^.await_complete(proactor, worker), 10)
    assert_equal(rx_ptr[unsafe_offset=0], UInt8(0x41))
    assert_equal(rx_ptr[unsafe_offset=9], UInt8(0x4A))

    var r_eof1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx_ptr, 64, sfd1, OpKind.RECV
    )
    proactor.submit_recv(r_eof1.header_ptr(), sfd1, rx_ptr, 64, worker)
    assert_equal(r_eof1^.await_complete(proactor, worker), 0)

    # (b) Buffered recv: EV_EOF + ev.data == 10 delivered while idle, then drain 10B lease + immediate 0 EOF
    var pair2 = _connect_loopback_pair(proactor, worker)
    var lfd2 = pair2[0]
    var cfd2 = pair2[1]
    var sfd2 = pair2[2]

    var r_arm2 = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _r2_record_cb)
    var r_arm2_ptr = Pointer(to=r_arm2).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    proactor.submit_recv_buffered(r_arm2_ptr, sfd2, UInt16(0), worker)
    proactor.submit_cancel(r_arm2_ptr)
    _ = proactor.harvest_completions(16, worker)
    assert_equal(r_arm2.state, OpStateCode.DONE)

    for i in range(10):
        tx_ptr[unsafe_offset=i] = UInt8(0x61 + i)
    assert_equal(
        send(c_int(cfd2), tx_ptr.unsafe_bitcast[NoneType](), 10, c_int(0)), 10
    )
    _ = shutdown(c_int(cfd2), SHUT_WR)
    _ = close(c_int(cfd2))
    sleep(0.01)
    _ = proactor.poll_and_wait(UInt64(50_000_000), worker)

    var rb1 = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _r2_record_cb)
    var rb1_ptr = Pointer(to=rb1).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    proactor.submit_recv_buffered(rb1_ptr, sfd2, UInt16(0), worker)
    var polls = 0
    while rb1.state != OpStateCode.DONE and polls < 10:
        _ = proactor.poll_and_wait(UInt64(50_000_000), worker)
        polls += 1
    assert_equal(rb1.state, OpStateCode.DONE)
    assert_equal(rb1.res, Int32(10))
    var lease = proactor.take_lease_or_raise(UInt16(0), rb1.res, rb1.flags)
    var lease_len = lease.len
    var lease_b0 = lease.ptr[unsafe_offset=0]
    var lease_b9 = lease.ptr[unsafe_offset=9]
    lease^.release(proactor)
    assert_equal(lease_len, 10)
    assert_equal(lease_b0, UInt8(0x61))
    assert_equal(lease_b9, UInt8(0x6A))

    var rb2 = IntrusiveOpHeader(OpKind.RECV_BUFFERED, _r2_record_cb)
    var rb2_ptr = Pointer(to=rb2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    proactor.submit_recv_buffered(rb2_ptr, sfd2, UInt16(0), worker)
    polls = 0
    while rb2.state != OpStateCode.DONE and polls < 10:
        _ = proactor.poll_and_wait(UInt64(50_000_000), worker)
        polls += 1
    assert_equal(rb2.state, OpStateCode.DONE)
    assert_equal(rb2.res, Int32(0))

    var close_fds: Array[Int32, 4] = [sfd1, lfd1, sfd2, lfd2]
    for i in range(4):
        var cl = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            rx_ptr, 0, close_fds[i], OpKind.CLOSE
        )
        proactor.submit_close(cl.header_ptr(), close_fds[i], worker)
        assert_equal(cl^.await_complete(proactor, worker), 0)

    assert_true(proactor.verify_zero_leaks())
    tx_buf.keep_alive()
    rx_buf.keep_alive()
    _ = r_arm1
    _ = r_arm2
    _ = rb1
    _ = rb2
    _ = now_ns


def test_r2_edge_09_cancel_connect_drains_queued_write_waiters() raises:
    """R2-EDGE-09 regression: canceling pending CONNECT clears connect_pending and fails queued SEND with ECANCELED.
    """
    comptime if not CompilationTarget.is_macos():
        return

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var proactor = KqueueProactor(ProactorConfig())

    var raw_fd = sys_socket(AF_INET, SOCK_STREAM, 0)
    assert_true(raw_fd >= 0)
    assert_equal(set_nonblocking(raw_fd), c_int(0))
    var fd = Int32(raw_fd)

    var tx_buf = _TestBuf[UInt8](32)
    var tx_ptr = tx_buf.ptr()
    for i in range(32):
        tx_ptr[unsafe_offset=i] = UInt8(0x5A)

    # Park a CONNECT waiter on fd, then queue a SEND behind it
    var conn_hdr = IntrusiveOpHeader(OpKind.CONNECT, _r2_record_cb)
    conn_hdr.state = OpStateCode.SUBMITTED
    conn_hdr.user_tag = UInt32(fd)
    var conn_ptr = Pointer(to=conn_hdr).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var slot = proactor.adapter.fd_table.ensure_slot(fd)
    slot[].active = True
    slot[].connect_pending = True
    slot[].write_ready = False
    slot[].push_write_waiter(
        PendingIo(Optional(conn_ptr), None, 0, 0, OpKind.CONNECT)
    )

    var send_hdr = IntrusiveOpHeader(OpKind.SEND, _r2_record_cb)
    var send_ptr = Pointer(to=send_hdr).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    proactor.submit_send(
        send_ptr,
        fd,
        tx_ptr.as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        32,
        worker,
    )
    assert_equal(
        send_hdr.state,
        OpStateCode.SUBMITTED,
        "SEND must park behind pending CONNECT",
    )

    # Cancel CONNECT -> both CONNECT and queued SEND must fail with ECANCELED, and connect_pending cleared
    proactor.submit_cancel(conn_ptr)
    _ = proactor.harvest_completions(16, worker)

    assert_equal(conn_hdr.state, OpStateCode.DONE)
    assert_equal(conn_hdr.res, IoError.CANCELED.code)
    assert_equal(send_hdr.state, OpStateCode.DONE)
    assert_equal(
        send_hdr.res,
        IoError.CANCELED.code,
        "queued SEND behind canceled CONNECT must fail with ECANCELED, never 0",
    )
    assert_false(proactor.adapter.fd_table.ensure_slot(fd)[].connect_pending)

    var cl = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx_ptr, 0, fd, OpKind.CLOSE
    )
    proactor.submit_close(cl.header_ptr(), fd, worker)
    assert_equal(cl^.await_complete(proactor, worker), 0)
    assert_true(proactor.verify_zero_leaks())
    tx_buf.keep_alive()
    _ = conn_hdr
    _ = send_hdr
    _ = now_ns


struct _R2BatchReuseCtx(not Movable):
    var header: IntrusiveOpHeader
    var proactor: MutPointer[KqueueProactor, MutUnsafeUntrackedOrigin]
    var fd_b: Int32
    var reused_fd: Int32
    var closed_sa: sockaddr_in
    var conn_hdr: IntrusiveOpHeader
    var close_hdr: IntrusiveOpHeader

    def __init__(
        out self,
        proactor: MutPointer[KqueueProactor, MutUnsafeUntrackedOrigin],
        fd_b: Int32,
        closed_sa: sockaddr_in,
    ):
        self.header = IntrusiveOpHeader(OpKind.SEND, Self._on_fd_a_write)
        self.proactor = proactor
        self.fd_b = fd_b
        self.reused_fd = -1
        self.closed_sa = closed_sa.copy()
        self.conn_hdr = IntrusiveOpHeader(OpKind.CONNECT, _r2_record_cb)
        self.close_hdr = IntrusiveOpHeader(OpKind.CLOSE, _r2_record_cb)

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

        # Close fd_b and immediately allocate a new non-blocking socket (reusing fd_b)
        var cl_ptr = Pointer(to=ctx[].close_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        ctx[].proactor[].submit_close(cl_ptr, ctx[].fd_b, worker)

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
        ctx[].proactor[].submit_connect(
            conn_ptr,
            ctx[].reused_fd,
            sa_ptr,
            UInt32(size_of[sockaddr_in]()),
            worker,
        )


def test_r2_edge_10_same_batch_close_fd_reuse_drops_stale_event() raises:
    """R2-EDGE-10 regression: stale kevent in same batch must not fire on closed & reused FD.
    """
    comptime if not CompilationTarget.is_macos():
        return

    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var proactor = KqueueProactor(ProactorConfig())

    var pair_a = _connect_loopback_pair(proactor, worker)
    var lfd_a = pair_a[0]
    var cfd_a = pair_a[1]
    var sfd_a = pair_a[2]

    var pair_b = _connect_loopback_pair(proactor, worker)
    var lfd_b = pair_b[0]
    var cfd_b = pair_b[1]
    var sfd_b = pair_b[2]

    # Obtain a guaranteed-closed loopback port
    var tmp_listener = _create_loopback_listener()
    var closed_port = tmp_listener[1]
    _ = close(c_int(tmp_listener[0]))
    var closed_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), closed_port)

    var p_ptr = Pointer(to=proactor).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var ctx = _R2BatchReuseCtx(p_ptr, cfd_b, closed_sa)

    # Park ctx.header on cfd_a as a write waiter (triggers callback during event 0)
    var buf = _TestBuf[UInt8](16)
    var buf_ptr = buf.ptr()
    buf_ptr[unsafe_offset=0] = UInt8(0x77)
    var hdr_a = (
        Pointer(to=ctx)
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .unsafe_bitcast[IntrusiveOpHeader]()
    )
    hdr_a[].state = OpStateCode.SUBMITTED
    hdr_a[].user_tag = UInt32(cfd_a)
    var slot_a = proactor.adapter.fd_table.ensure_slot(cfd_a)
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

    var gen_a = proactor.adapter.fd_table.slot_gen(cfd_a)
    var old_gen_b = proactor.adapter.fd_table.slot_gen(cfd_b)

    # Craft a 2-event batch: event 0 closes cfd_b & reuses it for connect(); event 1 is stale EVFILT_WRITE for old cfd_b
    var ev0 = kevent64_s()
    ev0.ident = UInt64(cfd_a)
    ev0.filter = EVFILT_WRITE
    ev0.udata = (UInt64(gen_a) << 32) | UInt64(UInt32(cfd_a))

    var ev1 = kevent64_s()
    ev1.ident = UInt64(cfd_b)
    ev1.filter = EVFILT_WRITE
    ev1.udata = (UInt64(old_gen_b) << 32) | UInt64(UInt32(cfd_b))

    proactor._eventlist[0] = ev0^
    proactor._eventlist[1] = ev1^
    _ = proactor._process_kevents(2, worker)

    assert_equal(ctx.reused_fd, cfd_b, "POSIX should reuse closed cfd_b")
    # Stale EVFILT_WRITE MUST be ignored: connect to closed port must NEVER spuriously complete with res == 0
    if ctx.conn_hdr.state == OpStateCode.DONE:
        assert_true(
            ctx.conn_hdr.res < 0,
            "connect to closed port must never spuriously return 0",
        )
    else:
        var conn_ptr = Pointer(to=ctx.conn_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        proactor.submit_cancel(conn_ptr)
        _ = proactor.harvest_completions(16, worker)
        assert_equal(ctx.conn_hdr.state, OpStateCode.DONE)

    var close_list: Array[Int32, 6] = [
        ctx.reused_fd,
        cfd_a,
        sfd_a,
        lfd_a,
        sfd_b,
        lfd_b,
    ]
    for i in range(6):
        var cl = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
            buf_ptr, 0, close_list[i], OpKind.CLOSE
        )
        proactor.submit_close(cl.header_ptr(), close_list[i], worker)
        assert_equal(cl^.await_complete(proactor, worker), 0)

    assert_true(proactor.verify_zero_leaks())
    buf.keep_alive()
    _ = ctx
    _ = now_ns


def test_wave1_readiness_o1_cancel_pool_emfile_and_ring() raises:
    """Wave 1 (`2.8`, `13.6`, `13.7`, `10.4`): O(1) cancel via `user_tag`,
    configurable pool, `EMFILE`/`ECONNABORTED` read_ready preservation, O(1)
    bounded file-pool overflow ring, and fused `KqueueProactor.should_flush_sq`.
    """
    # 1. FdSlot remains strictly 128 bytes
    assert_equal(size_of[FdSlot](), 128)

    # 2. Configurable ReadinessAdapter pool + retain_buf refcount cloning
    var cfg = ProactorConfig(pbuf_ring_entries=UInt32(8), pbuf_size=UInt32(512))
    var kq = KqueueProactor.create_checked(cfg)
    assert_equal(kq.init_error(), IoError.OK)
    assert_equal(kq.adapter.buf_count(), 8)
    assert_equal(kq.adapter.buf_size(), 512)
    assert_equal(kq.active_lease_total(), 0)
    assert_false(kq.retain_buf(UInt16(0), UInt16(0), UInt32(0)))

    # 3. O(1) cancel_op via IntrusiveOpHeader.user_tag & O(1) reset_fd across 64 FDs
    var ops_mem = alloc(Layout[IntrusiveOpHeader](length=64))
    var ops_base = ops_mem.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _mk_recv_hdr() -> IntrusiveOpHeader:
        return IntrusiveOpHeader(OpKind.RECV)

    try:
        for i in range(64):
            var fd = Int32(100 + i)
            var slot = kq.adapter.fd_table.ensure_slot(fd, is_listener=False)
            var op_ptr = ops_base.unsafe_offset(i)
            op_ptr.unsafe_write(init_with=_mk_recv_hdr)
            op_ptr[].state = OpStateCode.SUBMITTED
            op_ptr[].user_tag = UInt32(fd)
            slot[].push_read_waiter(
                PendingIo(Optional(op_ptr), None, 0, 0, OpKind.RECV)
            )
        # Cancel middle op directly via O(1) user_tag lookup
        var target_ptr = ops_base.unsafe_offset(37)
        assert_true(
            kq.adapter.fd_table.cancel_op(target_ptr, kq.adapter._canceled_ops)
        )
        assert_false(
            kq.adapter.fd_table.cancel_op(target_ptr, kq.adapter._canceled_ops)
        )
        # Drain canceled op queue before freeing ops_mem
        while case .some(_) = kq.adapter._canceled_ops.pop_front():
            pass
        # Reset all 64 FDs in O(1) each
        for i in range(64):
            kq.adapter.fd_table.reset_fd(Int32(100 + i))
        assert_equal(len(kq.adapter.fd_table._active_fds), 0)
    finally:
        dealloc(ops_mem^)

    # 4. Transient accept error classification preserves read_ready (13.6)
    assert_true(_is_transient_accept_err(IoError.CONNABORTED))
    assert_true(_is_transient_accept_err(IoError.CONNRESET))
    assert_true(_is_transient_accept_err(IoError.MFILE))
    assert_true(_is_transient_accept_err(IoError.NFILE))
    assert_true(_is_transient_accept_err(IoError.NO_BUFS))
    assert_true(_is_transient_accept_err(IoError.NOMEM))
    assert_false(_is_transient_accept_err(IoError.BADF))
    assert_false(_is_transient_accept_err(IoError.AGAIN))

    # 5. BlockingFilePool O(1) bounded FIFO overflow ring (13.7)
    var dummy_mpsc = VyukovMpscQueue()
    var dummy_park = Atomic[UInt8](PARK_RUNNING)
    var noop_db = DoorbellHandle(
        Pointer(to=dummy_park).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        _kqueue_noop_wake,
        Pointer(to=dummy_park)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var waker = ShardWaker(
        Pointer(to=dummy_mpsc).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        noop_db^,
    )
    var shared = _BlockingPoolShared(waker)
    var dummy_hdr = IntrusiveOpHeader()
    var dummy_hdr_ptr = Pointer(to=dummy_hdr).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var total_cap = FILE_POOL_QUEUE_CAP + FILE_POOL_MAX_OVERFLOW_CAP
    for i in range(total_cap):
        var ok = shared.push_job(
            _FileJob(
                _FileJobKind.FSYNC,
                dummy_hdr_ptr,
                Int32(i),
                None,
                None,
                0,
                0,
                True,
            )
        )
        assert_true(ok)
    # Overflow cap enforced cleanly (no unbounded heap growth)
    assert_false(
        shared.push_job(
            _FileJob(
                _FileJobKind.FSYNC,
                dummy_hdr_ptr,
                Int32(-1),
                None,
                None,
                0,
                0,
                True,
            )
        )
    )
    _ = dummy_hdr
    # Strictly FIFO drain across primary ring + overflow ring
    for i in range(total_cap):
        assert_true(shared._has_jobs())
        var j = shared.pop_job()
        assert_equal(j.fd, Int32(i))
    assert_false(shared._has_jobs())
    _ = dummy_mpsc
    _ = dummy_park

    # 6. Fused KqueueProactor.should_flush_sq() returns False below KQUEUE_BATCH_CAP (10.4)
    kq._nchanges = 1
    assert_false(kq.should_flush_sq())
    kq._nchanges = KQUEUE_BATCH_CAP - 1
    assert_false(kq.should_flush_sq())
    kq._nchanges = KQUEUE_BATCH_CAP
    assert_true(kq.should_flush_sq())
    kq._nchanges = 0


def _kqueue_noop_wake(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    pass


def test_wave2_readiness_low_water_backpressure() raises:
    """Wave 2 (`13.7`): When readiness lease pool hits 0 free buffers,
    `submit_recv_buffered` / `on_fd_event` parks waiters instead of failing
    healthy peers with `NO_BUFS`, and resumes them automatically on `recycle_buf`.
    """
    comptime if not CompilationTarget.is_macos():
        return
    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        UInt16(0),
    )
    var cfg = ProactorConfig(pbuf_ring_entries=UInt32(2), pbuf_size=UInt32(256))
    var kq = KqueueProactor.create_checked(cfg)
    var fds = _connect_loopback_pair(kq, worker)
    var lfd = fds[0]
    var cfd = fds[1]
    var sfd = fds[2]

    var tx_buf = _TestBuf[UInt8](3)
    var tx_ptr = tx_buf.ptr()
    var dummy = _TestBuf[UInt8](1)
    var dptr = dummy.ptr()
    var hdrs = _TestBuf[IntrusiveOpHeader](3)

    def _mk_rb() -> IntrusiveOpHeader:
        return IntrusiveOpHeader(OpKind.RECV_BUFFERED)

    # 1. Acquire & hold both leases (exhausting the 2-buffer pool)
    var s_hdrs = _TestBuf[IntrusiveOpHeader](3)

    def _mk_send() -> IntrusiveOpHeader:
        return IntrusiveOpHeader(OpKind.SEND)

    for i in range(3):
        tx_ptr[unsafe_offset=i] = UInt8(ord("A"))
    var sh1 = s_hdrs.ptr().unsafe_offset(0)
    sh1.unsafe_write(init_with=_mk_send)
    sh1[].state = OpStateCode.SUBMITTED
    kq.submit_send(sh1, cfd, tx_ptr.unsafe_mut_cast[False](), 3, worker)
    while sh1[].state != OpStateCode.DONE:
        _ = kq.poll_and_wait(Optional(UInt64(5_000_000)), worker)
    assert_equal(sh1[].res, Int32(3))

    var h1 = hdrs.ptr().unsafe_offset(0)
    h1.unsafe_write(init_with=_mk_rb)
    h1[].state = OpStateCode.SUBMITTED
    kq.submit_recv_buffered(h1, sfd, UInt16(0), worker)
    while h1[].state != OpStateCode.DONE:
        _ = kq.poll_and_wait(Optional(UInt64(5_000_000)), worker)
    var l1 = kq.take_lease_or_raise(UInt16(0), h1[].res, h1[].flags)
    var l1_ok = l1.len == 3 and l1.as_span()[0] == UInt8(ord("A"))

    for i in range(3):
        tx_ptr[unsafe_offset=i] = UInt8(ord("B"))
    var sh2 = s_hdrs.ptr().unsafe_offset(1)
    sh2.unsafe_write(init_with=_mk_send)
    sh2[].state = OpStateCode.SUBMITTED
    kq.submit_send(sh2, cfd, tx_ptr.unsafe_mut_cast[False](), 3, worker)
    while sh2[].state != OpStateCode.DONE:
        _ = kq.poll_and_wait(Optional(UInt64(5_000_000)), worker)

    var h2 = hdrs.ptr().unsafe_offset(1)
    h2.unsafe_write(init_with=_mk_rb)
    h2[].state = OpStateCode.SUBMITTED
    kq.submit_recv_buffered(h2, sfd, UInt16(0), worker)
    while h2[].state != OpStateCode.DONE:
        _ = kq.poll_and_wait(Optional(UInt64(5_000_000)), worker)
    var l2_opt = kq.take_lease_from_cqe(UInt16(0), h2[].res, h2[].flags)
    var l2 = l2_opt.unsafe_take()
    l2_opt^.deinit_assert_empty()
    var l2_ok = l2.len == 3 and l2.as_span()[0] == UInt8(ord("B"))
    var free_when_full = kq.adapter.free_buf_count()

    # 2. Send a 3rd chunk while pool is exhausted and submit recv_buffered:
    #    must park in starved state (NOT fail with NO_BUFS)!
    for i in range(3):
        tx_ptr[unsafe_offset=i] = UInt8(ord("C"))
    var sh3 = s_hdrs.ptr().unsafe_offset(2)
    sh3.unsafe_write(init_with=_mk_send)
    sh3[].state = OpStateCode.SUBMITTED
    kq.submit_send(sh3, cfd, tx_ptr.unsafe_mut_cast[False](), 3, worker)
    while sh3[].state != OpStateCode.DONE:
        _ = kq.poll_and_wait(Optional(UInt64(5_000_000)), worker)

    var h3 = hdrs.ptr().unsafe_offset(2)
    h3.unsafe_write(init_with=_mk_rb)
    h3[].state = OpStateCode.SUBMITTED
    kq.submit_recv_buffered(h3, sfd, UInt16(0), worker)
    # Poll until the kernel delivers "CCC" to sfd and marks sfd starved
    # (a single 2ms poll can wake early on a prior cfd event or miss loopback
    # delivery under load on CI runners).
    var starve_iters = 0
    while (
        kq.adapter.starved_fd_count() == 0
        and h3[].state != OpStateCode.DONE
        and starve_iters < 100
    ):
        _ = kq.poll_and_wait(Optional(UInt64(5_000_000)), worker)
        starve_iters += 1
    var h3_stayed_parked = h3[].state != OpStateCode.DONE
    var starved_before = kq.adapter.starved_fd_count()
    var starved_events = kq.adapter.buf_starved_events

    # 3. Release l1 -> next poll resumes h3 cleanly with "CCC"!
    l1^.release(kq)
    var free_after_rel = kq.adapter.free_buf_count()
    var pending_after_rel = kq.adapter.has_pending_canceled()
    while h3[].state != OpStateCode.DONE:
        _ = kq.poll_and_wait(Optional(UInt64(5_000_000)), worker)
    var l3_opt = kq.take_lease_from_cqe(UInt16(0), h3[].res, h3[].flags)
    var l3 = l3_opt.unsafe_take()
    l3_opt^.deinit_assert_empty()
    var l3_ok = l3.len == 3 and l3.as_span()[0] == UInt8(ord("C"))
    var resumed_events = kq.adapter.buf_starved_resumes
    var starved_after = kq.adapter.starved_fd_count()
    l3^.release(kq)
    l2^.release(kq)
    s_hdrs.keep_alive()

    assert_true(l1_ok)
    assert_true(l2_ok)
    assert_equal(free_when_full, 0)
    assert_true(
        h3_stayed_parked,
        (
            "starved recv_buffered must stay parked instead of failing with"
            " NO_BUFS"
        ),
    )
    assert_equal(starved_before, 1)
    assert_true(starved_events >= 1)
    assert_equal(free_after_rel, 1)
    assert_true(pending_after_rel)
    assert_true(l3_ok)
    assert_true(resumed_events >= 1)
    assert_equal(starved_after, 0)

    var cl1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        dptr, 0, cfd, OpKind.CLOSE
    )
    kq.submit_close(cl1.header_ptr(), cfd, worker)
    assert_equal(cl1^.await_complete(kq, worker), 0)
    var cl2 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        dptr, 0, sfd, OpKind.CLOSE
    )
    kq.submit_close(cl2.header_ptr(), sfd, worker)
    assert_equal(cl2^.await_complete(kq, worker), 0)
    var cl3 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        dptr, 0, lfd, OpKind.CLOSE
    )
    kq.submit_close(cl3.header_ptr(), lfd, worker)
    assert_equal(cl3^.await_complete(kq, worker), 0)

    assert_true(kq.verify_zero_leaks())
    hdrs.keep_alive()
    tx_buf.keep_alive()
    dummy.keep_alive()
    _ = now_ns


from perno.sys.socket import (
    AF_INET,
    SOCK_DGRAM,
    bind as sys_bind_udp,
    iovec,
    make_sockaddr_in_ipv4,
    msghdr,
    msghdr_linux,
    msghdr_macos,
    sockaddr_in,
    sockaddr_in_port,
    sockaddr_storage,
    socket as sys_socket_udp,
)
from std.ffi import c_size_t


def _kq_make_msghdr(
    iov_ptr: MutPointer[iovec, MutUnsafeUntrackedOrigin],
    name_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    name_len: UInt32,
) -> msghdr:
    comptime if CompilationTarget.is_macos():
        var m = msghdr_macos()
        m.msg_name = Optional(name_ptr)
        m.msg_namelen = c_uint(name_len)
        m.msg_iov = Optional(iov_ptr)
        m.msg_iovlen = c_int(1)
        return rebind[msghdr](m).copy()
    else:
        var m = msghdr_linux()
        m.msg_name = Optional(name_ptr)
        m.msg_namelen = c_uint(name_len)
        m.msg_iov = Optional(iov_ptr)
        m.msg_iovlen = c_size_t(1)
        return rebind[msghdr](m).copy()


def test_wave3_kqueue_recv_from_send_to_and_pipe_readiness() raises:
    """Gap 2.2 + 2.7: Event-driven `KqueueProactor.submit_recv_from`/`submit_send_to`
    (incl. multi-datagram ET drain & O(1) cancel) and `submit_pipe_read`/`submit_pipe_write`.
    """
    comptime if not CompilationTarget.is_macos():
        return

    var kq = KqueueProactor(ProactorConfig())
    var now_ns: UInt64 = 1_000_000
    var worker = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )

    # 1. UDP burst send_to -> recv_from (2 datagrams on one ET edge!) + parked cancel
    var srv_fd = sys_socket_udp(AF_INET, SOCK_DGRAM, 0)
    var cli_fd = sys_socket_udp(AF_INET, SOCK_DGRAM, 0)
    assert_true(srv_fd >= 0 and cli_fd >= 0)
    assert_equal(set_nonblocking(srv_fd), c_int(0))
    assert_equal(set_nonblocking(cli_fd), c_int(0))

    var bind_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    assert_equal(
        sys_bind_udp(
            srv_fd,
            Pointer(to=bind_sa).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        ),
        c_int(0),
    )
    var bound = sockaddr_in()
    var blen = c_uint(size_of[sockaddr_in]())
    assert_equal(
        getsockname(
            srv_fd,
            Pointer(to=bound).unsafe_bitcast[NoneType](),
            Pointer(to=blen),
        ),
        c_int(0),
    )
    var dst_sa = make_sockaddr_in_ipv4(
        UInt32(0x7F000001), sockaddr_in_port(bound)
    )

    var tx1 = _TestBuf[UInt8](4)
    var tx2 = _TestBuf[UInt8](4)
    var rx1 = _TestBuf[UInt8](16)
    var rx2 = _TestBuf[UInt8](16)
    for i in range(4):
        tx1.ptr()[unsafe_offset=i] = UInt8(ord("A"))
        tx2.ptr()[unsafe_offset=i] = UInt8(ord("B"))

    var s_iov1 = iovec(
        Optional(tx1.ptr().unsafe_bitcast[NoneType]()), c_size_t(4)
    )
    var s_msg1 = _kq_make_msghdr(
        Pointer(to=s_iov1).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=dst_sa)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        UInt32(size_of[sockaddr_in]()),
    )
    var s_iov2 = iovec(
        Optional(tx2.ptr().unsafe_bitcast[NoneType]()), c_size_t(4)
    )
    var s_msg2 = _kq_make_msghdr(
        Pointer(to=s_iov2).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=dst_sa)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        UInt32(size_of[sockaddr_in]()),
    )

    var s_op1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx1.ptr(), 4, Int32(cli_fd), OpKind.SEND_TO
    )
    kq.submit_send_to(
        s_op1.header_ptr(),
        Int32(cli_fd),
        Pointer(to=s_msg1).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        worker,
    )
    assert_equal(s_op1^.await_complete(kq, worker), 4)

    var s_op2 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx2.ptr(), 4, Int32(cli_fd), OpKind.SEND_TO
    )
    kq.submit_send_to(
        s_op2.header_ptr(),
        Int32(cli_fd),
        Pointer(to=s_msg2).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        worker,
    )
    assert_equal(s_op2^.await_complete(kq, worker), 4)

    var src1 = sockaddr_storage()
    var r_iov1 = iovec(
        Optional(rx1.ptr().unsafe_bitcast[NoneType]()), c_size_t(16)
    )
    var r_msg1 = _kq_make_msghdr(
        Pointer(to=r_iov1).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=src1)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        UInt32(size_of[sockaddr_storage]()),
    )
    var r_op1 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx1.ptr(), 16, Int32(srv_fd), OpKind.RECV_FROM
    )
    kq.submit_recv_from(
        r_op1.header_ptr(),
        Int32(srv_fd),
        Pointer(to=r_msg1).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        worker,
    )
    assert_equal(r_op1^.await_complete(kq, worker), 4)
    assert_equal(rx1.ptr()[unsafe_offset=0], UInt8(ord("A")))

    var src2 = sockaddr_storage()
    var r_iov2 = iovec(
        Optional(rx2.ptr().unsafe_bitcast[NoneType]()), c_size_t(16)
    )
    var r_msg2 = _kq_make_msghdr(
        Pointer(to=r_iov2).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Pointer(to=src2)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        UInt32(size_of[sockaddr_storage]()),
    )
    var r_op2 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx2.ptr(), 16, Int32(srv_fd), OpKind.RECV_FROM
    )
    kq.submit_recv_from(
        r_op2.header_ptr(),
        Int32(srv_fd),
        Pointer(to=r_msg2).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        worker,
    )
    assert_equal(r_op2^.await_complete(kq, worker), 4)
    assert_equal(rx2.ptr()[unsafe_offset=0], UInt8(ord("B")))

    # Parked recv_from canceled cleanly in O(1)
    var r_op3 = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx2.ptr(), 16, Int32(srv_fd), OpKind.RECV_FROM
    )
    kq.submit_recv_from(
        r_op3.header_ptr(),
        Int32(srv_fd),
        Pointer(to=r_msg2).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        worker,
    )
    var cancel_res = r_op3^.cancel_and_drain(kq, worker)
    assert_false(Bool(cancel_res), "parked recv_from cancel should return None")

    var cl_s = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx1.ptr(), 0, Int32(srv_fd), OpKind.CLOSE
    )
    kq.submit_close(cl_s.header_ptr(), Int32(srv_fd), worker)
    assert_equal(cl_s^.await_complete(kq, worker), 0)
    var cl_c = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx1.ptr(), 0, Int32(cli_fd), OpKind.CLOSE
    )
    kq.submit_close(cl_c.header_ptr(), Int32(cli_fd), worker)
    assert_equal(cl_c^.await_complete(kq, worker), 0)

    # 2. POSIX pipe parked reader woken via kqueue EVFILT_READ + EOF on close
    var pfds = Array[c_int, 2](fill=c_int(-1))
    assert_equal(
        external_call["pipe", c_int](
            pfds.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        ),
        c_int(0),
    )
    assert_equal(set_nonblocking(pfds[0]), c_int(0))
    assert_equal(set_nonblocking(pfds[1]), c_int(0))

    var pr_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx1.ptr(), 16, Int32(pfds[0]), OpKind.RECV
    )
    kq.submit_pipe_read(
        pr_op.header_ptr(), Int32(pfds[0]), rx1.ptr(), 16, worker
    )
    # Reader parks on EAGAIN; now write 4 bytes via submit_pipe_write -> reader wakes!
    var pw_op = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        tx1.ptr(), 4, Int32(pfds[1]), OpKind.SEND
    )
    kq.submit_pipe_write(
        pw_op.header_ptr(),
        Int32(pfds[1]),
        tx1.ptr().unsafe_mut_cast[False](),
        4,
        worker,
    )
    var pw_res: Int
    try:
        pw_res = pw_op^.await_complete(kq, worker)
    except err:
        _ = pr_op^.cancel_and_drain(kq, worker)
        raise err
    var pr_res = pr_op^.await_complete(kq, worker)
    assert_equal(pw_res, 4)
    assert_equal(pr_res, 4)
    assert_equal(rx1.ptr()[unsafe_offset=0], UInt8(ord("A")))

    # Close write end -> pipe read returns 0 (EOF)
    var cl_w = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx1.ptr(), 0, Int32(pfds[1]), OpKind.CLOSE
    )
    kq.submit_close(cl_w.header_ptr(), Int32(pfds[1]), worker)
    assert_equal(cl_w^.await_complete(kq, worker), 0)

    var pr_eof = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx1.ptr(), 16, Int32(pfds[0]), OpKind.RECV
    )
    kq.submit_pipe_read(
        pr_eof.header_ptr(), Int32(pfds[0]), rx1.ptr(), 16, worker
    )
    assert_equal(pr_eof^.await_complete(kq, worker), 0)

    var cl_r = InFlightOp[MutUnsafeUntrackedOrigin, KqueueProactor](
        rx1.ptr(), 0, Int32(pfds[0]), OpKind.CLOSE
    )
    kq.submit_close(cl_r.header_ptr(), Int32(pfds[0]), worker)
    assert_equal(cl_r^.await_complete(kq, worker), 0)
    assert_true(kq.verify_zero_leaks())

    _ = s_iov1
    _ = s_msg1
    _ = s_iov2
    _ = s_msg2
    _ = r_iov1
    _ = r_msg1
    _ = r_iov2
    _ = r_msg2
    _ = src1
    _ = src2
    _ = dst_sa
    _ = bind_sa
    tx1.keep_alive()
    tx2.keep_alive()
    rx1.keep_alive()
    rx2.keep_alive()
    _ = now_ns


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
