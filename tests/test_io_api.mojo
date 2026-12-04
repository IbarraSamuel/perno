"""Wave 5 Test Suite (`M5-T`): Layer 5 Monomorphized `Io`, `EagerIo`, `ProactorIo`, `FiberIo`, TCP/UDP/File APIs."""

from std.collections import Array
from std.ffi import c_int, external_call
from std.memory import (
    Allocation,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
    forget_deinit,
)
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from perno.core.combinators import Just, SleepSender, Then, WithStopToken
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.linear import BufLease, InFlightOp
from perno.core.stop import StopSource, StopToken
from perno.core.traits import (
    BufferRecycler,
    OperationState,
    Receiver,
    Sender,
)
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io import (
    EagerIo,
    File,
    Io,
    IoGroup,
    IoSelect,
    OpenOptions,
    ProactorIo,
    RecvStream,
    SockAddr,
    TcpListener,
    TcpStream,
    UdpSocket,
    io_select,
)
from perno.io.fs import ClosingFile
from perno.io.tcp import (
    ClosingListener,
    ClosingStream,
    RecvBufferedTimeoutSender,
    RecvSender,
    RecvTimeoutSender,
    ScopedIoLease,
    SendSender,
)
from perno.io.udp import ClosingUdpSocket
from perno.mem.clock import CalibratedClock
from perno.proactor import DefaultProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import ProactorConfig
from perno.sched.worker import CoreShard
from perno.sys.posix import getpid
from perno.sys.socket import F_GETFL, O_CREAT, O_RDWR, O_TRUNC, fcntl


# ===-----------------------------------------------------------------------===#
# Shared Helpers
# ===-----------------------------------------------------------------------===#


def _unlink_file(path: String):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        _ = external_call["unlink", c_int](p.as_c_string_span())


def _file_exists(path: String) -> Bool:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["access", c_int](
            p.as_c_string_span(), c_int(0)
        ) == c_int(0)
    else:
        return False


def _double_val(var x: Int) -> Int:
    return x * 2


# ===-----------------------------------------------------------------------===#
# Monomorphized `app[I: Io]` Shared Across EagerIo, ProactorIo, & FiberIo
# ===-----------------------------------------------------------------------===#


def _monomorphized_app[I: Io](mut io: I, file_path: String) raises -> Int:
    """Generic Layer 5 application compiled identically for EagerIo, ProactorIo, and FiberIo.
    """
    # 1. Layer-0 Sender execution via Io.async_op
    var doubled = io.async_op(Then(Just[Int](21), _double_val))
    if doubled != 42:
        raise Error(String(t"expected doubled=42, got {doubled}"))

    # 2. File write_at -> sync_all -> read_at -> close
    var tx_file = Array[UInt8, 64](fill=UInt8(0))
    var rx_file = Array[UInt8, 64](fill=UInt8(0))
    for i in range(64):
        tx_file[i] = UInt8((i * 5 + 11) & 0xFF)

    var opts = (
        OpenOptions()
        .with_read(True)
        .with_write(True)
        .with_create(True)
        .with_truncate(True)
    )
    var f = File[I.Fd].open(file_path, opts)
    var nw = f.write_at(
        io,
        Int64(0),
        tx_file.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        64,
    )
    if nw != 64:
        raise Error(String(t"expected write_at=64, got {nw}"))
    f.sync_all(io, full_sync=False)
    var nr = f.read_at(
        io,
        Int64(0),
        rx_file.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        64,
    )
    if nr != 64:
        raise Error(String(t"expected read_at=64, got {nr}"))
    for i in range(64):
        if rx_file[i] != tx_file[i]:
            raise Error("File read_at payload mismatch in monomorphized_app")
    f^.close(io)

    # 3. UdpSocket loopback send_to -> recv_from -> close
    var srv = UdpSocket[I.Fd].bind(SockAddr.loopback(0))
    var srv_addr = srv.local_addr()
    var cli = UdpSocket[I.Fd].unbound()

    var msg = Array[UInt8, 16](fill=UInt8(0))
    for i in range(16):
        msg[i] = UInt8(0xA0 + i)
    var sent = cli.send_to(
        io,
        msg.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        16,
        srv_addr,
    )
    if sent != 16:
        raise Error(String(t"expected send_to=16, got {sent}"))

    var recv_buf = Array[UInt8, 32](fill=UInt8(0))
    var res = srv.recv_from(
        io,
        recv_buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        32,
    )
    if res[0] != 16:
        raise Error(String(t"expected recv_from=16, got {res[0]}"))
    if res[1].port() == UInt16(0):
        raise Error("expected non-zero UDP peer port")
    for i in range(16):
        if recv_buf[i] != msg[i]:
            raise Error("UDP payload mismatch in monomorphized_app")

    cli^.close(io)
    srv^.close(io)
    _ = tx_file
    _ = rx_file
    _ = msg
    _ = recv_buf
    return doubled


def test_monomorphized_app_across_eager_proactor_fiber() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var pid = getpid()
    var p_eager = String(t"/tmp/perno_io_app_eager_{pid}.bin")
    var p_proactor = String(t"/tmp/perno_io_app_proactor_{pid}.bin")
    var p_fiber = String(t"/tmp/perno_io_app_fiber_{pid}.bin")
    _unlink_file(p_eager)
    _unlink_file(p_proactor)
    _unlink_file(p_fiber)

    try:
        # 1. EagerIo
        var eager = EagerIo()
        var r1 = _monomorphized_app(eager, p_eager)
        assert_equal(r1, 42)
        _ = eager

        # 2. ProactorIo[KqueueProactor]
        var shard_p = CoreShard[KqueueProactor](shard_id=UInt16(0))
        var proactor_io = ProactorIo[KqueueProactor](shard_p)
        var r2 = _monomorphized_app(proactor_io, p_proactor)
        assert_equal(r2, 42)
        _ = proactor_io
        _ = shard_p

        # 3. FiberIo[KqueueProactor]
        var shard_f = CoreShard[KqueueProactor](shard_id=UInt16(0))
        var exec = FiberExecutor[KqueueProactor](shard_f)
        var fiber_res = 0
        var res_ptr = Pointer(to=fiber_res).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var path_ptr = Pointer(to=p_fiber).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _fiber_runner(
            mut io: FiberIo[KqueueProactor],
        ) raises IoError {imm res_ptr, imm path_ptr}:
            try:
                res_ptr[] = _monomorphized_app(io, path_ptr[])
            except err:
                _ = err
                raise IoError.IO

        exec.run_fiber(_fiber_runner)
        assert_equal(fiber_res, 42)
        _ = exec
        _ = shard_f
    finally:
        _unlink_file(p_eager)
        _unlink_file(p_proactor)
        _unlink_file(p_fiber)


# ===-----------------------------------------------------------------------===#
# EagerIo Concurrency Rejection
# ===-----------------------------------------------------------------------===#


def test_eager_io_concurrency_unavailable() raises:
    var eager = EagerIo()
    assert_false(eager.supports_concurrency())

    def _raising_task(mut io: EagerIo) raises IoError:
        pass

    def _infallible_task(mut io: EagerIo):
        pass

    var caught_raising = False
    try:
        eager.concurrent(_raising_task)
    except err:
        assert_equal(err, IoError.CONCURRENCY_UNAVAILABLE)
        caught_raising = True
    assert_true(
        caught_raising,
        "EagerIo.concurrent(raising) must raise CONCURRENCY_UNAVAILABLE",
    )

    var caught_infallible = False
    try:
        eager.concurrent(_infallible_task)
    except err:
        assert_equal(err, IoError.CONCURRENCY_UNAVAILABLE)
        caught_infallible = True
    assert_true(
        caught_infallible,
        "EagerIo.concurrent(infallible) must raise CONCURRENCY_UNAVAILABLE",
    )

    var caught_sleep = False
    try:
        eager.io_sleep_ns(UInt64(1000))
    except err:
        assert_equal(err, IoError.CONCURRENCY_UNAVAILABLE)
        caught_sleep = True
    assert_true(
        caught_sleep, "EagerIo.io_sleep_ns must raise CONCURRENCY_UNAVAILABLE"
    )

    var noop = _NoopRecycler()
    var caught_buf = False
    try:
        var l = eager.io_recv_buffered(Int32(0), UInt16(0))
        l^.release(noop)
    except err:
        assert_equal(err, IoError.NOT_SUPPORTED)
        caught_buf = True
    assert_true(caught_buf, "EagerIo.io_recv_buffered must raise NOT_SUPPORTED")
    _ = noop
    _ = eager


struct _NoopRecycler(BufferRecycler):
    def __init__(out self):
        pass

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        pass


# ===-----------------------------------------------------------------------===#
# IoGroup & IoSelect Race Tests
# ===-----------------------------------------------------------------------===#


struct _DelayIntOp[R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var timer: TimerNode
    var delay_ns: UInt64
    var val: Int
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

    def __init__(out self, delay_ns: UInt64, val: Int, var recv: Self.R):
        self.header = IntrusiveOpHeader(OpKind.TIMEOUT, Self._on_timer)
        self.timer = TimerNode()
        self.delay_ns = delay_ns
        self.val = val
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self._pin = None

    @staticmethod
    def _on_timer(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        sp[].header.state = OpStateCode.DONE
        if sp[].has_recv:
            sp[].has_recv = False
            var r = sp[].recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, sp[].val)

    def start(mut self, mut worker: WorkerHandle):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.timer.header = Optional(hdr_ptr)
        var t_ptr = Pointer(to=self.timer).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        worker.schedule_timer(t_ptr, self.delay_ns)

    def __deinit__(deinit self):
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _DelayIntSender(Sender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _DelayIntOp[R]

    var delay_ns: UInt64
    var val: Int

    def __init__(out self, delay_ns: UInt64, val: Int):
        self.delay_ns = delay_ns
        self.val = val

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.delay_ns, self.val, receiver^)


def _run_proactor_io_group_tests[I: Io](mut pio: I) raises:
    var sum_p = 0
    var sum_p_ptr = Pointer(to=sum_p).unsafe_origin_cast[MutUntrackedOrigin]()
    var grp_p = IoGroup[I]()

    def _p_task_1(mut io: I) raises IoError {imm sum_p_ptr}:
        sum_p_ptr[] += 10

    def _p_task_2(mut io: I) {imm sum_p_ptr}:
        sum_p_ptr[] += 25

    grp_p.spawn(pio, _p_task_1)
    grp_p.spawn(pio, _p_task_2)
    grp_p^.wait_all(pio)
    assert_equal(sum_p, 35)

    # Error propagation from IoGroup child
    var grp_err = IoGroup[I]()

    def _p_fail_task(mut io: I) raises IoError:
        raise IoError.CONNREFUSED

    grp_err.spawn(pio, _p_fail_task)
    var saw_grp_err = False
    try:
        grp_err^.wait_all(pio)
    except err:
        assert_equal(err, IoError.CONNREFUSED)
        saw_grp_err = True
    assert_true(saw_grp_err)
    _ = sum_p


def test_io_group_and_io_select_race() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var shard = CoreShard[KqueueProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    assert_true(pio.supports_concurrency())

    # 1. IoGroup on ProactorIo (both raising and infallible tasks + error propagation)
    _run_proactor_io_group_tests(pio)

    # 2. IoSelect race over CoreShard TimingWheel: Just[Int] vs delayed timer Sender
    var sel_first = io_select(
        pio,
        Just[Int](101),
        _DelayIntSender(UInt64(500_000), 999),
    )
    assert_true(sel_first.is_first(), "Just branch must win IoSelect race")
    assert_equal(sel_first^.take_first(), 101)

    var sel_second = io_select(
        pio,
        _DelayIntSender(UInt64(500_000), 888),
        Just[Int](202),
    )
    assert_true(
        sel_second.is_second(), "second Just branch must win IoSelect race"
    )
    assert_equal(sel_second^.take_second(), 202)

    # 3. IoGroup & IoSelect inside FiberIo[KqueueProactor]
    var exec = FiberExecutor[KqueueProactor](shard)
    var fiber_sum = 0
    var fsum_ptr = Pointer(to=fiber_sum).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    def _fiber_group_select(
        mut io: FiberIo[KqueueProactor],
    ) raises IoError {imm fsum_ptr}:
        var grp_f = IoGroup[FiberIo[KqueueProactor]]()

        def _f_child_a(
            mut cio: FiberIo[KqueueProactor],
        ) raises IoError {imm fsum_ptr}:
            cio.io_yield()
            fsum_ptr[] += 7

        def _f_child_b(
            mut cio: FiberIo[KqueueProactor],
        ) raises IoError {imm fsum_ptr}:
            cio.io_sleep_ns(UInt64(250_000))
            fsum_ptr[] += 13

        grp_f.spawn(io, _f_child_a)
        grp_f.spawn(io, _f_child_b)
        grp_f^.wait_all(io)

        var fsel = io_select(
            io,
            _DelayIntSender(UInt64(500_000), 777),
            Just[Int](303),
        )
        if not fsel.is_second():
            raise IoError.INVAL
        if fsel^.take_second() != 303:
            raise IoError.INVAL

    exec.run_fiber(_fiber_group_select)
    assert_equal(fiber_sum, 20)
    assert_true(
        shard.proactor_ptr()
        .unsafe_bitcast[KqueueProactor]()[]
        .verify_zero_leaks()
    )
    _ = fiber_sum


# ===-----------------------------------------------------------------------===#
# TcpListener / TcpStream / RecvStream + InFlightOp + BufLease Echo Tests
# ===-----------------------------------------------------------------------===#


def _run_tcp_echo_scenario[I: Io](mut io: I) raises IoError where I.Fd == Int32:
    var listener = TcpListener[Int32].bind(
        SockAddr.loopback(0), reuse_port=True
    )
    var bound_addr = listener.local_addr()
    if bound_addr.port() == UInt16(0):
        raise IoError.INVAL

    var grp = IoGroup[I]()
    var lfd = listener.fd

    def _server(mut sio: I) raises IoError {imm lfd}:
        var l_view = TcpListener[Int32].from_fd(lfd)
        var srv_stream = l_view.accept(sio)
        var rstream = srv_stream.recv_stream(sio, bgid=UInt16(0))
        var lease = rstream.next_or_eof(sio)
        var ok_len = lease.len == 128
        var mismatch = False
        if ok_len:
            var sp = lease.as_span()
            for i in range(128):
                if sp[i] != UInt8((i * 3 + 5) & 0xFF):
                    mismatch = True
        # Echo back using linear send_lease (consumes & recycles BufLease)
        var echoed = srv_stream.send_lease(sio, lease^)
        if not ok_len or mismatch:
            raise IoError.INVAL
        if echoed != 128:
            raise IoError.IO
        rstream^.cancel_and_drain(sio)
        srv_stream^.close(sio)

    def _client(mut cio: I) raises IoError {imm bound_addr}:
        cio.io_yield()
        var cli_stream = TcpStream[Int32].connect(cio, bound_addr)
        var tx = Array[UInt8, 128](fill=UInt8(0))
        for i in range(128):
            tx[i] = UInt8((i * 3 + 5) & 0xFF)
        var sent = cli_stream.send_all(
            cio,
            tx.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            128,
        )
        if sent != 128:
            raise IoError.IO

        var rx = Array[UInt8, 128](fill=UInt8(0))
        var got = 0
        while got < 128:
            var sub = Span[UInt8, _](
                unsafe_ptr=rx.unsafe_ptr().unsafe_offset(got),
                length=128 - got,
            )
            var n = cli_stream.recv_span(cio, sub)
            if n <= 0:
                break
            got += n
        if got != 128:
            raise IoError.IO
        for i in range(128):
            if rx[i] != tx[i]:
                raise IoError.INVAL
        cli_stream^.close(cio)

    grp.spawn(io, _server)
    grp.spawn(io, _client)
    try:
        grp^.wait_all(io)
    except err:
        listener^.close(io)
        raise err
    listener^.close(io)


def _run_tcp_echo_sequential[
    I: Io
](mut io: I) raises IoError where I.Fd == Int32:
    """Single-stack sequential loopback echo exercising Layer-5 TCP & RecvStream on ProactorIo.
    """
    var listener = TcpListener[Int32].bind(
        SockAddr.loopback(0), reuse_port=True
    )
    var bound_addr = listener.local_addr()
    if bound_addr.port() == UInt16(0):
        raise IoError.INVAL

    var cli_stream = TcpStream[Int32].connect(io, bound_addr)
    var srv_stream = listener.accept(io)
    var tx = Array[UInt8, 128](fill=UInt8(0))
    for i in range(128):
        tx[i] = UInt8((i * 3 + 5) & 0xFF)
    var sent = cli_stream.send_all(
        io,
        tx.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        128,
    )
    if sent != 128:
        raise IoError.IO

    var rstream = srv_stream.recv_stream(io, bgid=UInt16(0))
    var lease = rstream.next_or_eof(io)
    var ok_len = lease.len == 128
    var mismatch = False
    if ok_len:
        var sp = lease.as_span()
        for i in range(128):
            if sp[i] != tx[i]:
                mismatch = True
    var echoed = srv_stream.send_lease(io, lease^)
    if not ok_len or mismatch:
        raise IoError.INVAL
    if echoed != 128:
        raise IoError.IO

    var rx = Array[UInt8, 128](fill=UInt8(0))
    var got = 0
    while got < 128:
        var sub = Span[UInt8, _](
            unsafe_ptr=rx.unsafe_ptr().unsafe_offset(got),
            length=128 - got,
        )
        var n = cli_stream.recv_span(io, sub)
        if n <= 0:
            break
        got += n
    if got != 128:
        raise IoError.IO
    for i in range(128):
        if rx[i] != tx[i]:
            raise IoError.INVAL

    rstream^.cancel_and_drain(io)
    cli_stream^.close(io)
    srv_stream^.close(io)
    listener^.close(io)


def test_tcp_listener_stream_recv_stream_and_inflight_loopback() raises:
    comptime if not CompilationTarget.is_macos():
        return

    # 1. Layer-5 TcpListener / TcpStream / RecvStream + BufLease on ProactorIo[KqueueProactor]
    var shard_p = CoreShard[KqueueProactor](shard_id=UInt16(0))
    var pio = ProactorIo[KqueueProactor](shard_p)
    _run_tcp_echo_sequential(pio)
    assert_equal(shard_p.proactor_ref().active_lease_total(), 0)
    assert_true(shard_p.proactor_ref().verify_zero_leaks())

    # 2. Concurrent Layer-5 IoGroup TcpListener / TcpStream / RecvStream + BufLease on FiberIo[KqueueProactor]
    var shard_f = CoreShard[KqueueProactor](shard_id=UInt16(0))
    var exec = FiberExecutor[KqueueProactor](shard_f)

    def _tcp_fiber_entry(mut io: FiberIo[KqueueProactor]) raises IoError:
        _run_tcp_echo_scenario(io)

    exec.run_fiber(_tcp_fiber_entry)
    assert_equal(shard_f.proactor_ref().active_lease_total(), 0)
    assert_true(shard_f.proactor_ref().verify_zero_leaks())

    # 3. Direct Layer-0 InFlightOp + TcpListener.accept_sender + RecvBufferedSender + BufLease.scope
    var listener = TcpListener[Int32].bind(SockAddr.loopback(0))
    var addr = listener.local_addr()
    var cli_stream = TcpStream[Int32].connect(pio, addr)
    var acc_fd = pio.async_op(listener.accept_sender(shard_p.proactor_ref()))
    var srv_stream = TcpStream[Int32].from_fd(acc_fd)

    var tx_alloc = alloc(Layout[UInt8](length=64))
    var tx_ptr = tx_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    for i in range(64):
        tx_ptr[unsafe_offset=i] = UInt8(0x40 + i)

    try:
        var wh = shard_p.worker_handle()
        var send_op = InFlightOp[MutUntrackedOrigin, KqueueProactor](
            tx_ptr, 64, cli_stream.fd, OpKind.SEND
        )
        shard_p.proactor_ref().submit_send(
            send_op.header_ptr(),
            cli_stream.fd,
            tx_ptr.unsafe_mut_cast[False](),
            64,
            wh,
        )
        assert_equal(send_op^.await_complete(shard_p.proactor_ref(), wh), 64)

        var srv_lease = pio.async_op(
            srv_stream.recv_buffered_sender(shard_p.proactor_ref(), UInt16(0))
        )
        with srv_lease^.scope(shard_p.proactor_ref()) as sp:
            assert_equal(len(sp), 64)
            for i in range(64):
                assert_equal(sp[i], UInt8(0x40 + i))
    finally:
        dealloc(tx_alloc^)
    cli_stream^.close(pio)
    srv_stream^.close(pio)
    listener^.close(pio)
    assert_equal(shard_p.proactor_ref().active_lease_total(), 0)
    assert_true(shard_p.proactor_ref().verify_zero_leaks())
    _ = exec
    _ = pio
    _ = shard_f
    _ = shard_p


# ===-----------------------------------------------------------------------===#
# UdpSocket Loopback Tests
# ===-----------------------------------------------------------------------===#


def _run_udp_burst[I: Io](mut io: I) raises IoError:
    var a = UdpSocket[I.Fd].bind(SockAddr.loopback(0))
    var b = UdpSocket[I.Fd].bind(SockAddr.loopback(0))
    var addr_a = a.local_addr()
    var addr_b = b.local_addr()
    if addr_a.port() == UInt16(0) or addr_b.port() == UInt16(0):
        raise IoError.INVAL

    var tx = Array[UInt8, 32](fill=UInt8(0))
    var rx = Array[UInt8, 32](fill=UInt8(0))
    for round in range(8):
        for i in range(32):
            tx[i] = UInt8((round * 19 + i) & 0xFF)
            rx[i] = 0
        var n_sent = a.send_to(
            io,
            tx.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            32,
            addr_b,
        )
        if n_sent != 32:
            raise IoError.IO
        var rec = b.recv_from(
            io, rx.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), 32
        )
        if rec[0] != 32 or rec[1].port() != addr_a.port():
            raise IoError.INVAL
        for i in range(32):
            if rx[i] != tx[i]:
                raise IoError.INVAL

        var n_back = b.send_to(
            io,
            rx.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            32,
            addr_a,
        )
        if n_back != 32:
            raise IoError.IO
        var rec_back = a.recv_from(
            io, rx.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), 32
        )
        if rec_back[0] != 32 or rec_back[1].port() != addr_b.port():
            raise IoError.INVAL
        for i in range(32):
            if rx[i] != tx[i]:
                raise IoError.INVAL

    a^.close(io)
    b^.close(io)


def test_udp_socket_loopback_send_to_recv_from() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var eager = EagerIo()
    _run_udp_burst(eager)

    var shard_p = CoreShard[KqueueProactor](shard_id=UInt16(0))
    var pio = ProactorIo[KqueueProactor](shard_p)
    _run_udp_burst(pio)

    var shard_f = CoreShard[KqueueProactor](shard_id=UInt16(0))
    var exec = FiberExecutor[KqueueProactor](shard_f)

    def _udp_fiber(mut io: FiberIo[KqueueProactor]) raises IoError:
        _run_udp_burst(io)

    exec.run_fiber(_udp_fiber)
    _ = eager
    _ = exec
    _ = pio
    _ = shard_f
    _ = shard_p


# ===-----------------------------------------------------------------------===#
# File Async read_at / write_at / sync_all Tests on /tmp with Guaranteed Unlink
# ===-----------------------------------------------------------------------===#


def _run_file_roundtrip[I: Io](mut io: I, path: String) raises IoError:
    var opts = (
        OpenOptions()
        .with_read(True)
        .with_write(True)
        .with_create(True)
        .with_truncate(True)
    )
    var f = File[I.Fd].open(path, opts)

    var tx0 = Array[UInt8, 256](fill=UInt8(0))
    var tx1 = Array[UInt8, 128](fill=UInt8(0))
    var rx = Array[UInt8, 256](fill=UInt8(0))
    for i in range(256):
        tx0[i] = UInt8((i * 7 + 3) & 0xFF)
    for i in range(128):
        tx1[i] = UInt8((i * 13 + 9) & 0xFF)

    try:
        var w0 = f.write_at(
            io,
            Int64(0),
            tx0.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            256,
        )
        if w0 != 256:
            raise IoError.IO

        var w1 = f.write_at(
            io,
            Int64(8192),
            tx1.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            128,
        )
        if w1 != 128:
            raise IoError.IO

        f.sync_all(io, full_sync=False)
        f.sync_all(io, full_sync=True)

        var r0 = f.read_at(
            io,
            Int64(0),
            rx.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            256,
        )
        if r0 != 256:
            raise IoError.IO
        for i in range(256):
            if rx[i] != tx0[i]:
                raise IoError.INVAL

        var r1 = f.read_at(
            io,
            Int64(8192),
            rx.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            128,
        )
        if r1 != 128:
            raise IoError.IO
        for i in range(128):
            if rx[i] != tx1[i]:
                raise IoError.INVAL
    except err:
        f^.close(io)
        raise err

    f^.close(io)


def test_file_async_read_write_sync_cleanup() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var pid = getpid()
    var p_eager = String(t"/tmp/perno_file_eager_{pid}.bin")
    var p_proactor = String(t"/tmp/perno_file_proactor_{pid}.bin")
    var p_fiber = String(t"/tmp/perno_file_fiber_{pid}.bin")
    var p_sender = String(t"/tmp/perno_file_sender_{pid}.bin")
    _unlink_file(p_eager)
    _unlink_file(p_proactor)
    _unlink_file(p_fiber)
    _unlink_file(p_sender)

    try:
        var eager = EagerIo()
        _run_file_roundtrip(eager, p_eager)

        var shard_p = CoreShard[KqueueProactor](shard_id=UInt16(0))
        var pio = ProactorIo[KqueueProactor](shard_p)
        _run_file_roundtrip(pio, p_proactor)

        var shard_f = CoreShard[KqueueProactor](shard_id=UInt16(0))
        var exec = FiberExecutor[KqueueProactor](shard_f)
        var pf_ptr = Pointer(to=p_fiber).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _file_fiber(
            mut io: FiberIo[KqueueProactor],
        ) raises IoError {imm pf_ptr}:
            _run_file_roundtrip(io, pf_ptr[])

        exec.run_fiber(_file_fiber)

        # Also test Layer-0 FileWriteAtSender / FileSyncSender / FileReadAtSender via async_op
        var f_s = File[Int32].open(p_sender, O_RDWR | O_CREAT | O_TRUNC)
        var s_tx = Array[UInt8, 64](fill=UInt8(0x5C))
        var s_rx = Array[UInt8, 64](fill=UInt8(0))
        var pp = pio.proactor_ptr()
        var wn = pio.async_op(
            f_s.write_at_sender(
                pp[],
                Int64(4096),
                s_tx.unsafe_ptr()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[MutUntrackedOrigin](),
                64,
            )
        )
        assert_equal(wn, 64)
        _ = pio.async_op(f_s.fsync_sender(pp[], full_sync=True))
        var rn = pio.async_op(
            f_s.read_at_sender(
                pp[],
                Int64(4096),
                s_rx.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                64,
            )
        )
        assert_equal(rn, 64)
        for i in range(64):
            assert_equal(s_rx[i], UInt8(0x5C))
        _ = s_tx
        _ = s_rx
        f_s^.close(pio)

        _ = eager
        _ = exec
        _ = pio
        _ = shard_f
        _ = shard_p
    finally:
        _unlink_file(p_eager)
        _unlink_file(p_proactor)
        _unlink_file(p_fiber)
        _unlink_file(p_sender)

    assert_false(_file_exists(p_eager))
    assert_false(_file_exists(p_proactor))
    assert_false(_file_exists(p_fiber))
    assert_false(_file_exists(p_sender))


def _asap_tracked_proactor_io_loopback() raises -> Int:
    var shard = CoreShard[KqueueProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    # Deliberately NO `_ = shard`: origin tracking keeps `shard` alive!
    var listener = TcpListener[Int32].bind(SockAddr.loopback(0))
    var addr = listener.local_addr()
    var cli = TcpStream[Int32].connect(pio, addr)
    var srv = listener.accept(pio)
    var tx = Array[UInt8, 16](fill=UInt8(0x5A))
    var rx = Array[UInt8, 16](fill=UInt8(0))
    var nw = cli.send_all(
        pio,
        tx.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        16,
    )
    var nr = srv.recv(
        pio, rx.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), 16
    )
    cli^.close(pio)
    srv^.close(pio)
    listener^.close(pio)
    _ = tx
    _ = rx
    return nw + nr


def test_proactor_io_send_zc_wait_notif_and_origin_tracking() raises:
    # 1. ProactorIo.io_send(SEND_ZC, 4096) on SimProactor must wait for
    #    IORING_CQE_F_NOTIF before destroying stack WaitNode (pending_count == 0).
    var sim = SimProactor(seed=UInt64(9))
    var pair = sim.create_socket_pair()
    var pio = ProactorIo(sim)
    var tx_a = alloc(Layout[UInt8](length=4096))
    var tx_p = tx_a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    for i in range(4096):
        tx_p[unsafe_offset=i] = UInt8((i * 11 + 5) & 0xFF)
    var rx_a = alloc(Layout[UInt8](length=64))
    var rx_p = rx_a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    try:
        var sent = pio.io_send(pair[0], tx_p.unsafe_mut_cast[False](), 4096)
        assert_equal(sent, 4096)
        assert_equal(
            sim.pending_count(),
            0,
            (
                "ProactorIo.io_send must drain SEND_ZC CQE_F_NOTIF before"
                " returning"
            ),
        )
        var got = pio.io_recv(pair[1], rx_p, 64)
        assert_equal(got, 64)
        for i in range(64):
            assert_equal(rx_p[unsafe_offset=i], tx_p[unsafe_offset=i])
    finally:
        dealloc(rx_a^)
        dealloc(tx_a^)

    # 2. Origin-tracked ProactorIo(shard) prevents ASAP destruction without `_ = shard`
    comptime if CompilationTarget.is_macos():
        assert_equal(_asap_tracked_proactor_io_loopback(), 32)


def _generic_io_factories_and_spans[
    I: Io
](mut io: I, file_path: String) raises IoError -> Int:
    """Exercises BL-38 (Span overloads) & BL-39 (io factories) with ZERO `where I.Fd == Int32`.
    """
    # BL-39 + BL-32: TcpListener.bind(io, ...) + ClosingListener + ClosingStream
    var total_tcp: Int
    with TcpListener.bind(io, SockAddr.loopback(0)).closing(io) as listener:
        var addr = listener[].local_addr()
        with TcpStream.connect(io, addr).closing(io) as cli:
            with listener[].accept(io).closing(io) as srv:
                var tx = Array[UInt8, 32](fill=UInt8(0))
                var rx = Array[UInt8, 32](fill=UInt8(0))
                for i in range(32):
                    tx[i] = UInt8(0x20 + i)
                # BL-38: send_all + recv_exact + send + recv via Span (0 unsafe casts!)
                _ = cli[].send_all(io, Span(tx))
                srv[].recv_exact(io, Span(rx))
                for i in range(32):
                    if rx[i] != tx[i]:
                        raise IoError.INVAL
                var echoed = srv[].send(io, Span(rx))
                var rx2 = Array[UInt8, 32](fill=UInt8(0))
                var got = cli[].recv(io, Span(rx2))
                if echoed != 32 or got != 32:
                    raise IoError.IO
                for i in range(32):
                    if rx2[i] != tx[i]:
                        raise IoError.INVAL
                total_tcp = got

    # BL-39 + BL-38: UdpSocket.bind(io, ...) & UdpSocket.unbound(io) + Span send_to/recv_from
    var ua = UdpSocket.bind(io, SockAddr.loopback(0))
    var ub = UdpSocket.unbound(io)
    var addr_a = ua.local_addr()
    var u_tx = Array[UInt8, 16](fill=UInt8(0x6B))
    var u_rx = Array[UInt8, 16](fill=UInt8(0))
    var usent = ub.send_to(io, Span(u_tx), addr_a)
    var urec = ua.recv_from(io, Span(u_rx))
    ua^.close(io)
    ub^.close(io)
    if usent != 16 or urec[0] != 16 or u_rx[0] != UInt8(0x6B):
        raise IoError.INVAL

    # BL-39 + BL-38: File.open(io, ...) + Span write_at/read_at
    var opts = (
        OpenOptions()
        .with_read(True)
        .with_write(True)
        .with_create(True)
        .with_truncate(True)
    )
    var f = File.open(io, file_path, opts)
    var f_tx = Array[UInt8, 24](fill=UInt8(0x55))
    var f_rx = Array[UInt8, 24](fill=UInt8(0))
    var fw = f.write_at(io, Int64(0), Span(f_tx))
    f.sync_all(io, full_sync=False)
    var fr = f.read_at(io, Int64(0), Span(f_rx))
    f^.close(io)
    if fw != 24 or fr != 24 or f_rx[23] != UInt8(0x55):
        raise IoError.INVAL

    return total_tcp + urec[0] + fr


def _generic_buflease_ergonomics[I: Io](mut io: I) raises IoError -> Int:
    """Exercises BL-30 (`Io(BufferRecycler)`, `lease^.release(io)`, `lease^.scope(io)`, `next_scoped`, `next_or_eof`).
    """
    var total = 0
    with TcpListener.bind(io, SockAddr.loopback(0)).closing(io) as listener:
        var addr = listener[].local_addr()
        with TcpStream.connect(io, addr).closing(io) as cli:
            with listener[].accept(io).closing(io) as srv:
                var msg1 = Array[UInt8, 16](fill=UInt8(0xA1))
                var msg2 = Array[UInt8, 16](fill=UInt8(0xB2))
                var msg3 = Array[UInt8, 16](fill=UInt8(0xC3))

                # 1. next_or_eof + direct lease^.release(io)
                _ = cli[].send_all(io, Span(msg1))
                var rstream = srv[].recv_stream(io)
                var l1 = rstream.next_or_eof(io)
                total += l1.len
                l1^.release(io)

                # 2. next_or_eof + direct `with lease^.scope(io) as data:` (works inside `raises IoError`!)
                _ = cli[].send_all(io, Span(msg2))
                var l2 = rstream.next_or_eof(io)
                with l2^.scope(io) as data2:
                    if len(data2) != 16 or data2[0] != UInt8(0xB2):
                        raise IoError.INVAL
                    total += len(data2)

                # 3. next_scoped + `with chunk^ as data:` on normal exit AND error unwind!
                _ = cli[].send_all(io, Span(msg3))
                var saw_err = False
                try:
                    if case .some(var chunk) = rstream.next_scoped(io):
                        with chunk^ as data3:
                            if len(data3) != 16 or data3[0] != UInt8(0xC3):
                                raise IoError.INVAL
                            total += len(data3)
                            raise IoError.INVAL
                except err:
                    saw_err = err == IoError.INVAL
                if not saw_err:
                    raise IoError.IO

                # 4. Early break out of next_scoped while loop still recycles via __deinit__
                _ = cli[].send_all(io, Span(msg1))
                while case .some(var chunk) = rstream.next_scoped(io):
                    total += len(chunk.as_span())
                    break

                rstream^.cancel_and_drain(io)
    return total


def test_bl30_bl32_bl38_bl39_ergonomics_and_zero_leaks() raises:
    comptime if not CompilationTarget.is_macos():
        return

    var pid = getpid()
    var p_proactor = String(t"/tmp/perno_bl38_pio_{pid}.bin")
    var p_fiber = String(t"/tmp/perno_bl38_fio_{pid}.bin")
    _unlink_file(p_proactor)
    _unlink_file(p_fiber)

    try:
        # 1. Generic Io factories (BL-39), Span overloads (BL-38), BufLease+Io (BL-30) on ProactorIo
        var shard_p = CoreShard[KqueueProactor](shard_id=UInt16(0))
        var pio = ProactorIo(shard_p)
        assert_equal(
            _generic_io_factories_and_spans(pio, p_proactor), 32 + 16 + 24
        )
        assert_equal(_generic_buflease_ergonomics(pio), 64)
        assert_equal(shard_p.proactor_ref().active_lease_total(), 0)
        assert_true(shard_p.proactor_ref().verify_zero_leaks())

        # 2. Same generic functions on FiberIo + BL-32 ClosingStream/ClosingListener FD-close on raise
        var shard_f = CoreShard[KqueueProactor](shard_id=UInt16(0))
        var exec = FiberExecutor(shard_f)
        var pf_ptr = Pointer(to=p_fiber).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _fiber_ergonomics(
            mut io: FiberIo[KqueueProactor],
        ) raises {imm pf_ptr} -> Int:
            var s1 = _generic_io_factories_and_spans(io, pf_ptr[])
            var s2 = _generic_buflease_ergonomics(io)

            # Verify ClosingListener & ClosingStream actually close FDs on BOTH IoError and Error!
            var leaked_lfd: Int32 = -1
            var leaked_cfd: Int32 = -1
            var caught_err: Bool
            try:
                with ClosingListener(
                    TcpListener.bind(io, SockAddr.loopback(0)), io
                ) as l:
                    leaked_lfd = l[].fd
                    var addr = l[].local_addr()
                    with ClosingStream(TcpStream.connect(io, addr), io) as cli:
                        leaked_cfd = cli[].fd
                        raise Error("forced_unwind")
            except e:
                caught_err = String(e) == "forced_unwind"
            assert_true(caught_err)
            assert_true(
                fcntl(c_int(leaked_lfd), F_GETFL, 0) < c_int(0),
                "ClosingListener must close FD on raise Error",
            )
            assert_true(
                fcntl(c_int(leaked_cfd), F_GETFL, 0) < c_int(0),
                "ClosingStream must close FD on raise Error",
            )

            # Verify IoGroup.spawn supports standard `raises` (`Error`) + wait_all_raising
            var grp = IoGroup[FiberIo[KqueueProactor]]()

            def _raising_child(mut cio: FiberIo[KqueueProactor]) raises:
                cio.io_yield()
                raise Error("group_child_boom")

            grp.spawn(io, _raising_child)
            var got_child_err = False
            try:
                grp^.wait_all_raising(io)
            except e:
                got_child_err = String(e) == "group_child_boom"
            assert_true(got_child_err)

            # Verify wait_all maps generic `raises Error` child to IoError.IO
            var grp2 = IoGroup[FiberIo[KqueueProactor]]()
            grp2.spawn(io, _raising_child)
            var got_mapped_io = False
            try:
                grp2^.wait_all(io)
            except e:
                got_mapped_io = e == IoError.IO
            assert_true(got_mapped_io)

            return s1 + s2

        var fiber_sum = exec.run_fiber(_fiber_ergonomics)
        assert_equal(fiber_sum, 72 + 64)
        assert_equal(shard_f.proactor_ref().active_lease_total(), 0)
        assert_true(shard_f.proactor_ref().verify_zero_leaks())
    finally:
        _unlink_file(p_proactor)
        _unlink_file(p_fiber)


def _r2_clobber_stack() -> Int:
    var junk = Array[UInt64, 64](fill=UInt64(0xDEADBEEFCAFEBABE))
    var acc: UInt64 = 0
    for i in range(64):
        acc ^= junk[i]
    return Int(acc & 1)


def _r2_add_one(var x: Int) -> Int:
    return x + 1


def _r2_double(var x: Int) -> Int:
    return x * 2


def _r2_try_eager_recv(
    mut kq: KqueueProactor,
    fd: Int32,
    buf: MutPointer[UInt8, MutUntrackedOrigin],
) -> IoError:
    var eager = EagerIo()
    var kp = Pointer(to=kq).unsafe_origin_cast[MutUntrackedOrigin]()
    try:
        _ = eager.async_op(RecvSender[KqueueProactor](kp, fd, buf, 64))
        return IoError(0)
    except err:
        return err


def _r2_try_eager_then_recv(
    mut kq: KqueueProactor,
    fd: Int32,
    buf: MutPointer[UInt8, MutUntrackedOrigin],
) -> IoError:
    var eager = EagerIo()
    var kp = Pointer(to=kq).unsafe_origin_cast[MutUntrackedOrigin]()
    try:
        _ = eager.async_op(
            Then(RecvSender[KqueueProactor](kp, fd, buf, 64), _r2_add_one)
        )
        return IoError(0)
    except err:
        return err


def test_r2_edge_05_eager_io_async_op_no_dangling_uaf() raises:
    """R2-EDGE-05 regression: EagerIo.async_op rejects async senders without leaving dangling stack ops.
    """
    comptime if not CompilationTarget.is_macos():
        return

    var kq = KqueueProactor(ProactorConfig())
    var pio = ProactorIo(kq)
    var listener = TcpListener.bind(pio, SockAddr.loopback(0))
    var addr = listener.local_addr()
    var cli = TcpStream.connect(pio, addr)
    var srv = listener.accept(pio)

    var rx_buf = Array[UInt8, 64](fill=0)
    var rx_ptr = rx_buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. Direct StopAwareSender (RecvSender) -> CONCURRENCY_UNAVAILABLE & no waiter parked
    var err1 = _r2_try_eager_recv(kq, srv.fd, rx_ptr)
    assert_equal(err1, IoError.CONCURRENCY_UNAVAILABLE)
    assert_false(kq.adapter.fd_table.ensure_slot(srv.fd)[].has_read_waiter())
    assert_true(kq.adapter._canceled_ops.is_empty())

    # 2. Nested Then(RecvSender, fn) -> CONCURRENCY_UNAVAILABLE via pre-stopped StopToken & no waiter parked
    var err2 = _r2_try_eager_then_recv(kq, srv.fd, rx_ptr)
    assert_equal(err2, IoError.CONCURRENCY_UNAVAILABLE)
    assert_false(kq.adapter.fd_table.ensure_slot(srv.fd)[].has_read_waiter())
    assert_true(kq.adapter._canceled_ops.is_empty())

    # 3. Overwrite recycled stack frame and close + harvest (would SIGSEGV if any dangling op remained)
    _ = _r2_clobber_stack()
    srv^.close(pio)
    cli^.close(pio)
    listener^.close(pio)

    var now_ns: UInt64 = 1_000_000
    var wh = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _ = kq.harvest_completions(16, wh)
    assert_true(kq.verify_zero_leaks())

    # 4. Synchronous senders still work cleanly on EagerIo.async_op
    var eager = EagerIo()
    assert_equal(eager.async_op(Just(42)), 42)
    assert_equal(eager.async_op(Then(Just(21), _r2_double)), 42)

    _ = rx_buf
    _ = now_ns


def test_r2_edge_14_scoped_io_lease_post_exit_empty_span() raises:
    """R2-EDGE-14 regression: ScopedIoLease.as_span() and re-entry after __exit__ return empty span.
    """
    var sim = SimProactor(seed=7)
    var io = ProactorIo(sim)

    var b0 = sim.buf_ptr(UInt16(0))
    for i in range(8):
        b0[unsafe_offset=i] = UInt8(65 + i)

    var lease1 = sim.acquire_buf_lease(UInt16(0), UInt16(0), 8)
    var scoped = ScopedIoLease(lease1^, io)
    var before_len: Int
    var before_first: UInt8
    with scoped as s1:
        before_len = len(s1)
        before_first = s1[0]
    assert_equal(before_len, 8)
    assert_equal(before_first, UInt8(65))
    assert_false(scoped._active)

    # Recycle buffer for Connection 2 and overwrite with 'Z'
    var lease2 = sim.acquire_buf_lease(UInt16(0), UInt16(0), 8)
    for i in range(8):
        b0[unsafe_offset=i] = UInt8(90)

    # Post-__exit__ as_span() and second `with scoped as s2:` must return empty span (never Conn 2 data!)
    var stale_len = len(scoped.as_span())
    var reenter_len: Int
    with scoped as s2:
        reenter_len = len(s2)
    lease2^.release(io)

    assert_equal(stale_len, 0)
    assert_equal(reenter_len, 0)
    assert_true(sim.verify_zero_leaks())


# ===-----------------------------------------------------------------------===#
# Round 3 Zero-Cost UX Regression Tests (R3-UX-01, 02, 05, 06, 07, 08)
# ===-----------------------------------------------------------------------===#


def test_r3_ux_01_06_07_spans_stringspan_sockaddr_closing_file_udp() raises:
    """Verifies R3-UX-01 (MutSpan + StringSpan), R3-UX-06 (SockAddr), R3-UX-07 (ClosingFile/ClosingUdpSocket/OpenOptions/write_all_at/read_exact_at).
    """
    comptime if not CompilationTarget.is_macos():
        return

    # 1. R3-UX-06: SockAddr.parse, localhost/any, Int port, Equatable, IPv4 write_to
    var a1 = SockAddr.parse("127.0.0.1:8080")
    var port_int: Int = 8080
    var a2 = SockAddr.localhost(port_int)
    var a3 = SockAddr.loopback(port_int)
    assert_true(a1 == a2)
    assert_true(a2 == a3)
    assert_equal(String(a1), "127.0.0.1:8080")

    var any_a = SockAddr.any(9090)
    assert_equal(String(any_a), "0.0.0.0:9090")
    assert_false(a1 == any_a)

    var saw_bad_octet = False
    try:
        _ = SockAddr.parse("999.0.0.1:80")
    except err:
        saw_bad_octet = err == IoError.INVAL
    assert_true(saw_bad_octet)

    var saw_missing_port = False
    try:
        _ = SockAddr.parse("127.0.0.1")
    except err:
        saw_missing_port = err == IoError.INVAL
    assert_true(saw_missing_port)

    # 2. TCP StringSpan send/send_all, MutSpan recv/recv_exact, 0-arg recv_stream(),
    #    ClosingUdpSocket + ClosingFile (normal + raise unwind FD close), OpenOptions presets.
    var pid = getpid()
    var path = String(t"/tmp/perno_r3_ux_01_07_{pid}.bin")
    _unlink_file(path)

    var shard = CoreShard(shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _ux_body(mut io: FiberIo[]) raises {imm path} -> Int:
        var total = 0

        # TCP: StringSpan writes + MutSpan reads + 0-arg recv_stream()
        with TcpListener.bind(io, SockAddr.parse("127.0.0.1:0")).closing(
            io
        ) as l:
            var addr = l[].local_addr()
            with TcpStream.connect(io, addr).closing(io) as cli:
                with l[].accept(io).closing(io) as srv:
                    var owned_str = String("perno!")
                    _ = cli[].send(io, "hi ")
                    _ = cli[].send_all(io, owned_str)
                    var rx = List[UInt8](length=9, fill=UInt8(0))
                    srv[].recv_exact(io, Span(rx))
                    _ = srv[].send_all(io, Span(rx))
                    var rstream = cli[].recv_stream()
                    if case .some(var chunk) = rstream.next_scoped(io):
                        with chunk^ as data:
                            total += len(data)

        # UDP: ClosingUdpSocket + StringSpan send_to + MutSpan recv_from + Equatable peer_addr
        with UdpSocket.bind(io, SockAddr.localhost(0)).closing(io) as srv_u:
            var saddr = srv_u[].local_addr()
            with UdpSocket.bind(io, SockAddr.localhost(0)).closing(io) as cli_u:
                var caddr = cli_u[].local_addr()
                var sent = cli_u[].send_to(io, "udp-ping", saddr)
                if sent != 8:
                    raise Error("udp send_to length mismatch")
                var ubuf = List[UInt8](length=16, fill=UInt8(0))
                var res = srv_u[].recv_from(io, Span(ubuf))
                if res[0] != 8 or not (res[1] == caddr):
                    raise Error("udp recv_from mismatch")
                total += res[0]

        # ClosingUdpSocket closes FD on raise unwind
        var leaked_ufd: Int32 = -1
        var saw_uerr: Bool
        try:
            with UdpSocket.bind(io, SockAddr.localhost(0)).closing(io) as u:
                leaked_ufd = rebind[Int32](u[].fd)
                raise Error("udp_unwind")
        except e:
            saw_uerr = String(e) == "udp_unwind"
        if not saw_uerr or fcntl(c_int(leaked_ufd), F_GETFL, 0) >= c_int(0):
            raise Error("ClosingUdpSocket leaked FD on raise")

        # File: ClosingFile + OpenOptions presets + write_all_at/read_exact_at (Int offset & StringSpan)
        var opts_ro = OpenOptions.read_only()
        var opts_wc = OpenOptions.write_create().with_mode(0o600)
        var opts_rw = OpenOptions.read_write_create()
        var opts_ap = OpenOptions.append_create()
        if (
            not opts_ro.read
            or not opts_wc.write
            or not opts_rw.truncate
            or not opts_ap.append
        ):
            raise Error("OpenOptions presets mismatch")

        var leaked_ffd: Int32 = -1
        var saw_ferr: Bool
        try:
            with File.create(io, path).closing(io) as f:
                leaked_ffd = rebind[Int32](f[].fd)
                var off: Int = 0
                var nw = f[].write_all_at(io, off, "hello-")
                nw += f[].write_all_at(io, 6, String("file!"))
                f[].sync_all(io, full_sync=False)
                var fbuf = List[UInt8](length=11, fill=UInt8(0))
                f[].read_exact_at(io, off, Span(fbuf))
                if fbuf[0] != UInt8(ord("h")) or fbuf[10] != UInt8(ord("!")):
                    raise Error("File read_exact_at payload mismatch")
                total += nw
                raise Error("file_unwind")
        except e:
            saw_ferr = String(e) == "file_unwind"
        if not saw_ferr or fcntl(c_int(leaked_ffd), F_GETFL, 0) >= c_int(0):
            raise Error("ClosingFile leaked FD on raise")

        # Re-open read-only + exercise Span/StringSpan file senders
        with File.open_read(io, path).closing(io) as f_ro:
            var rbuf = List[UInt8](length=11, fill=UInt8(0))
            var nr = io.async_op(
                f_ro[].read_at_sender(io.proactor_ptr()[], 0, Span(rbuf))
            )
            if nr != 11:
                raise Error("File.read_at_sender Span mismatch")

        return total

    try:
        var tot = exec.run_fiber(_ux_body)
        assert_equal(tot, 9 + 8 + 11)
    finally:
        _unlink_file(path)
    _ = exec^
    _ = shard^


def test_r3_ux_02_iogroup_spawn_move_arg_and_for_io() raises:
    """Verifies R3-UX-02 (`IoGroup.for_io(io)` + `IoGroup.spawn(io, arg^, handler)`)
    moving non-Copyable `TcpStream` and loop indices with zero loop aliasing, plus
    `TcpListener.accept_stoppable(io, tok)` graceful shutdown."""
    comptime if not CompilationTarget.is_macos():
        return

    var shard = CoreShard(shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _multi_client_server(mut io: FiberIo[]) raises -> Int:
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var addr = listener[].local_addr()
            var stop_src = StopSource()
            var stop_tok = stop_src.token()
            var srv_grp = IoGroup.for_io(io)
            var total_echoed = 0

            def _accept_loop(
                mut sio: FiberIo[], var tok: StopToken
            ) raises {var listener, mut total_echoed}:
                var conn_grp = IoGroup.for_io(sio)
                while True:
                    var stream: TcpStream[DefaultProactor.Fd]
                    try:
                        stream = listener[].accept_stoppable(sio, tok)
                    except err:
                        if err == IoError.STOPPED or err == IoError.CANCELED:
                            break
                        raise err

                    def _handle_client(
                        mut cio: FiberIo[],
                        var conn: TcpStream[DefaultProactor.Fd],
                    ) raises {mut total_echoed}:
                        with conn^.closing(cio) as c:
                            var rstream = c[].recv_stream()
                            while case .some(var chunk) = rstream.next_scoped(
                                cio
                            ):
                                with chunk^ as data:
                                    total_echoed += c[].send_all(cio, data)

                    conn_grp.spawn(sio, stream^, _handle_client)
                conn_grp^.wait_all_raising(sio)

            srv_grp.spawn(io, stop_tok.copy(), _accept_loop)

            # Spawn 4 concurrent clients moving loop index `idx` by value (zero aliasing!)
            var cli_grp = IoGroup.for_io(io)
            var seen_mask = 0
            for idx in range(4):

                def _client(
                    mut cio: FiberIo[], var cid: Int
                ) raises {imm addr, mut seen_mask}:
                    with TcpStream.connect(cio, addr).closing(cio) as client:
                        var req = String(t"HELLO-{cid}")
                        _ = client[].send_all(cio, req)
                        var reply = List[UInt8](
                            length=req.byte_length(), fill=UInt8(0)
                        )
                        client[].recv_exact(cio, Span(reply))
                        if reply[6] != UInt8(ord("0") + cid):
                            raise Error("client echo cid mismatch")
                        seen_mask |= 1 << cid

                cli_grp.spawn(io, idx, _client)

            cli_grp^.wait_all_raising(io)
            if seen_mask != 0xF:
                raise Error(String(t"expected seen_mask=15, got {seen_mask}"))

            # Trigger graceful shutdown of accept_stoppable loop!
            _ = stop_src.request_stop(io.worker())
            srv_grp^.wait_all_raising(io)

            # Also verify `raises IoError` and infallible arg-spawn overloads
            var g2 = IoGroup.for_io(io)
            var acc = 0

            def _infallible_arg(mut cio: FiberIo[], var v: Int) {mut acc}:
                acc += v

            def _ioerr_arg(
                mut cio: FiberIo[], var v: Int
            ) raises IoError {mut acc}:
                acc += v
                if v < 0:
                    raise IoError.INVAL

            g2.spawn(io, 10, _infallible_arg)
            g2.spawn(io, 5, _ioerr_arg)
            g2^.wait_all(io)
            if acc != 15:
                raise Error("infallible/ioerr arg-spawn mismatch")

            return total_echoed

    var echoed = exec.run_fiber(_multi_client_server)
    assert_equal(echoed, 28)
    _ = exec^
    _ = shard^


def test_r3_ux_05_duration_sleep_recv_timeout_and_stop_slot() raises:
    """Verifies R3-UX-05 (`Io.sleep(Duration)`, `Io.yield_now()`, `TcpStream.recv_timeout`,
    `Span` sender overloads, and in-flight `OptionalStopSlot` on `RecvTimeoutOp` &
    `RecvBufferedTimeoutOp`)."""
    comptime if not CompilationTarget.is_macos():
        return

    var shard = CoreShard(shard_id=UInt16(0))
    var exec = FiberExecutor(shard)
    var clock = CalibratedClock()

    def _r3_ux_05_body(mut io: FiberIo[]) raises -> Int:
        io.yield_now()
        io.sleep(Duration.ms(2))

        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as l:
            var addr = l[].local_addr()
            with TcpStream.connect(io, addr).closing(io) as cli:
                with l[].accept(io).closing(io) as srv:
                    # 1. TcpStream.recv_timeout expires with TIMED_OUT when peer stays silent
                    var rx = List[UInt8](length=16, fill=UInt8(0))
                    var saw_tmo = False
                    try:
                        _ = srv[].recv_timeout(io, Span(rx), Duration.ms(5))
                    except err:
                        saw_tmo = err == IoError.TIMED_OUT
                    if not saw_tmo:
                        raise Error(
                            "expected IoError.TIMED_OUT from recv_timeout"
                        )

                    # 2. SendSender(StringSpan) + RecvSender(Span[mut=True]) + recv_timeout success
                    var sent = io.async_op(
                        cli[].send_sender(io.proactor_ptr()[], "ping-ok")
                    )
                    if sent != 7:
                        raise Error("send_sender(StringSpan) mismatch")
                    var got = srv[].recv_timeout(io, Span(rx), Duration.secs(1))
                    if got != 7:
                        raise Error("recv_timeout success mismatch")

                    var sent2 = io.async_op(
                        srv[].send_sender(io.proactor_ptr()[], Span(rx)[0:7])
                    )
                    if sent2 != 7:
                        raise Error("send_sender(Span) mismatch")
                    var rx2 = List[UInt8](length=7, fill=UInt8(0))
                    var got2 = io.async_op(
                        cli[].recv_sender(io.proactor_ptr()[], Span(rx2))
                    )
                    if got2 != 7:
                        raise Error("recv_sender(Span) mismatch")

                    # 3. In-flight OptionalStopSlot cancels 10s RecvTimeoutSender in < 200ms!
                    var stop1 = StopSource()
                    var tok1 = stop1.token()
                    var stop1_ptr = Pointer(to=stop1).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                    var grp1 = IoGroup.for_io(io)

                    def _cancel_after_2ms(
                        mut cio: FiberIo[],
                        var sp: MutPointer[StopSource, MutUntrackedOrigin],
                    ) raises:
                        cio.sleep(Duration.ms(2))
                        _ = sp[].request_stop(cio.worker())

                    grp1.spawn(io, stop1_ptr, _cancel_after_2ms)
                    var stopped1 = False
                    try:
                        _ = io.async_op(
                            WithStopToken(
                                srv[].recv_timeout_sender(
                                    io.proactor_ptr()[],
                                    Span(rx),
                                    Duration.secs(10),
                                ),
                                tok1,
                            )
                        )
                    except err:
                        stopped1 = (
                            err == IoError.STOPPED or err == IoError.CANCELED
                        )
                    grp1^.wait_all_raising(io)
                    _ = stop1
                    if not stopped1:
                        raise Error(
                            "RecvTimeoutSender OptionalStopSlot did not cancel"
                        )

                    # 4. In-flight OptionalStopSlot cancels 10s RecvBufferedTimeoutSender in < 200ms!
                    var stop2 = StopSource()
                    var tok2 = stop2.token()
                    var stop2_ptr = Pointer(to=stop2).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                    var grp2 = IoGroup.for_io(io)
                    grp2.spawn(io, stop2_ptr, _cancel_after_2ms)
                    var stopped2 = False
                    try:
                        var lease = io.async_op(
                            WithStopToken(
                                srv[].recv_buffered_timeout_sender(
                                    io.proactor_ptr()[],
                                    Duration.secs(10),
                                ),
                                tok2,
                            )
                        )
                        lease^.release(io)
                    except err:
                        stopped2 = (
                            err == IoError.STOPPED or err == IoError.CANCELED
                        )
                    grp2^.wait_all_raising(io)
                    _ = stop2
                    if not stopped2:
                        raise Error(
                            "RecvBufferedTimeoutSender OptionalStopSlot did not"
                            " cancel"
                        )

                    return got + got2

    var t0 = clock.now_ns()
    var total = exec.run_fiber(_r3_ux_05_body)
    var elapsed_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    assert_equal(total, 14)
    assert_true(
        elapsed_ms < 500.0,
        String(
            t"expected 10s RecvTimeout cancel in < 500ms, took {elapsed_ms} ms"
        ),
    )
    assert_true(
        shard.proactor_ptr()
        .unsafe_bitcast[KqueueProactor]()[]
        .verify_zero_leaks()
    )
    _ = exec^
    _ = shard^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
