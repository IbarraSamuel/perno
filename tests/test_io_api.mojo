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

from perno.core.algebra import then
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
    FileReadAtSender,
    FileSyncSender,
    FileWriteAtSender,
    Io,
    IoGroup,
    IoSelect,
    OpenOptions,
    ProactorIo,
    RecvStream,
    ReserveFd,
    ScopedIoGroup,
    SendLeaseSender,
    SendTimeoutSender,
    SockAddr,
    TaskTracker,
    TcpListener,
    TcpStream,
    UdpSocket,
    io_select,
)
from perno.io.fs import ClosingFile
from perno.io.tcp import (
    AcceptSender,
    ClosingListener,
    ClosingStream,
    ConnectSender,
    RecvBufferedSender,
    RecvBufferedTimeoutSender,
    RecvSender,
    RecvTimeoutSender,
    ScopedIoLease,
    SendSender,
)
from perno.sys.signal import (
    SIGUSR1,
    SIGUSR2,
    SignalSet,
    SignalWatcher,
    _SigWatcherRegistry,
    kill,
)
from perno.io.udp import ClosingUdpSocket
from perno.mem.clock import CalibratedClock
from perno.proactor import DefaultProactor
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimFaultConfig, SimProactor
from perno.proactor.traits import Proactor, ProactorConfig
from perno.sched.worker import CoreShard
from perno.sys.posix import getpid
from perno.sys.socket import (
    F_GETFL,
    O_CREAT,
    O_RDWR,
    O_TRUNC,
    SHUT_RD,
    SHUT_WR,
    fcntl,
)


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


def _proactor_verify_zero_leaks[P: Proactor](p: P) -> Bool:
    comptime match P:
        case == KqueueProactor:
            return rebind[KqueueProactor](p).verify_zero_leaks()
        case == IoUringProactor:
            return rebind[IoUringProactor](p).verify_zero_leaks()
        case _:
            return True


def _proactor_active_lease_total[P: Proactor](p: P) -> Int:
    comptime match P:
        case == KqueueProactor:
            return rebind[KqueueProactor](p).active_lease_total()
        case == IoUringProactor:
            return rebind[IoUringProactor](p).active_lease_total()
        case _:
            return 0


def _default_proactor_verify_zero_leaks(
    mut shard: CoreShard[DefaultProactor],
) -> Bool:
    comptime if CompilationTarget.is_macos():
        return (
            shard.proactor_ptr()
            .unsafe_bitcast[KqueueProactor]()[]
            .verify_zero_leaks()
        )
    else:
        return (
            shard.proactor_ptr()
            .unsafe_bitcast[IoUringProactor]()[]
            .verify_zero_leaks()
        )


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
    var f = File.open(file_path, opts)
    var nw = f.write_at(
        io,
        Int64(0),
        tx_file.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        64,
    )
    if nw != 64:
        raise Error(String(t"expected write_at=64, got {nw}"))
    f.sync_all(io, full_sync=False)
    var nr = f.read_at(
        io,
        Int64(0),
        rx_file.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        64,
    )
    if nr != 64:
        raise Error(String(t"expected read_at=64, got {nr}"))
    for i in range(64):
        if rx_file[i] != tx_file[i]:
            raise Error("File read_at payload mismatch in monomorphized_app")
    f^.close(io)

    # 3. UdpSocket loopback send_to -> recv_from -> close
    var srv = UdpSocket.bind(SockAddr.loopback(0))
    var srv_addr = srv.local_addr()
    var cli = UdpSocket.unbound()

    var msg = Array[UInt8, 16](fill=UInt8(0))
    for i in range(16):
        msg[i] = UInt8(0xA0 + i)
    var sent = cli.send_to(
        io,
        msg.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        16,
        srv_addr,
    )
    if sent != 16:
        raise Error(String(t"expected send_to=16, got {sent}"))

    var recv_buf = Array[UInt8, 32](fill=UInt8(0))
    var res = srv.recv_from(
        io,
        recv_buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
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


def _run_monomorphized_app_for_proactor[
    P: Proactor
](p_proactor: String, p_fiber: String) raises:
    # 2. ProactorIo[P]
    var shard_p = CoreShard[P](shard_id=UInt16(0))
    var proactor_io = ProactorIo[P](shard_p)
    var r2 = _monomorphized_app(proactor_io, p_proactor)
    assert_equal(r2, 42)
    _ = proactor_io
    _ = shard_p

    # 3. FiberIo[P]
    var shard_f = CoreShard[P](shard_id=UInt16(0))
    var exec = FiberExecutor[P](shard_f)
    var fiber_res = 0
    var res_ptr = Pointer(to=fiber_res).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var path_ptr = Pointer(to=p_fiber).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _fiber_runner(
        mut io: FiberIo[P],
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


def test_monomorphized_app_across_eager_proactor_fiber() raises:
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

        # 2 & 3. ProactorIo[DefaultProactor] & FiberIo[DefaultProactor]
        comptime if CompilationTarget.is_macos():
            _run_monomorphized_app_for_proactor[KqueueProactor](
                p_proactor, p_fiber
            )
        else:
            _run_monomorphized_app_for_proactor[IoUringProactor](
                p_proactor, p_fiber
            )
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
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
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
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.timer.header = Optional(hdr_ptr)
        var t_ptr = Pointer(to=self.timer).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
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
    var sum_p_ptr = Pointer(to=sum_p).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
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


def _run_io_group_and_io_select_race[P: Proactor]() raises:
    var shard = CoreShard[P](shard_id=UInt16(0))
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

    # 3. IoGroup & IoSelect inside FiberIo[P]
    var exec = FiberExecutor[P](shard)
    var fiber_sum = 0
    var fsum_ptr = Pointer(to=fiber_sum).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _fiber_group_select(
        mut io: FiberIo[P],
    ) raises IoError {imm fsum_ptr}:
        var grp_f = IoGroup[FiberIo[P]]()

        def _f_child_a(
            mut cio: FiberIo[P],
        ) raises IoError {imm fsum_ptr}:
            cio.io_yield()
            fsum_ptr[] += 7

        def _f_child_b(
            mut cio: FiberIo[P],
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
    assert_true(_proactor_verify_zero_leaks(shard.proactor_ref()))
    _ = fiber_sum
    _ = exec^
    _ = shard^


def test_io_group_and_io_select_race() raises:
    comptime if CompilationTarget.is_macos():
        _run_io_group_and_io_select_race[KqueueProactor]()
    else:
        _run_io_group_and_io_select_race[IoUringProactor]()


# ===-----------------------------------------------------------------------===#
# TcpListener / TcpStream / RecvStream + InFlightOp + BufLease Echo Tests
# ===-----------------------------------------------------------------------===#


def _run_tcp_echo_scenario[I: Io](mut io: I) raises IoError:
    var listener = TcpListener.bind(SockAddr.loopback(0), reuse_port=True)
    var bound_addr = listener.local_addr()
    if bound_addr.port() == UInt16(0):
        raise IoError.INVAL

    var grp = IoGroup[I]()
    var lfd = listener.fd

    def _server(mut sio: I) raises IoError {imm lfd}:
        var l_view = TcpListener.from_fd(lfd)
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
        var cli_stream = TcpStream.connect(cio, bound_addr)
        var tx = Array[UInt8, 128](fill=UInt8(0))
        for i in range(128):
            tx[i] = UInt8((i * 3 + 5) & 0xFF)
        var sent = cli_stream.send_all(
            cio,
            tx.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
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


def _run_tcp_echo_sequential[I: Io](mut io: I) raises IoError:
    """Single-stack sequential loopback echo exercising Layer-5 TCP & RecvStream on ProactorIo.
    """
    var listener = TcpListener.bind(SockAddr.loopback(0), reuse_port=True)
    var bound_addr = listener.local_addr()
    if bound_addr.port() == UInt16(0):
        raise IoError.INVAL

    var cli_stream = TcpStream.connect(io, bound_addr)
    var srv_stream = listener.accept(io)
    var tx = Array[UInt8, 128](fill=UInt8(0))
    for i in range(128):
        tx[i] = UInt8((i * 3 + 5) & 0xFF)
    var sent = cli_stream.send_all(
        io,
        tx.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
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


def _run_tcp_listener_stream_recv_stream_and_inflight_loopback[
    P: Proactor
]() raises:
    # 1. Layer-5 TcpListener / TcpStream / RecvStream + BufLease on ProactorIo[P]
    var shard_p = CoreShard[P](shard_id=UInt16(0))
    var pio = ProactorIo[P](shard_p)
    _run_tcp_echo_sequential(pio)
    assert_equal(_proactor_active_lease_total(shard_p.proactor_ref()), 0)
    assert_true(_proactor_verify_zero_leaks(shard_p.proactor_ref()))

    # 2. Concurrent Layer-5 IoGroup TcpListener / TcpStream / RecvStream + BufLease on FiberIo[P]
    var shard_f = CoreShard[P](shard_id=UInt16(0))
    var exec = FiberExecutor[P](shard_f)

    def _tcp_fiber_entry(mut io: FiberIo[P]) raises IoError:
        _run_tcp_echo_scenario(io)

    exec.run_fiber(_tcp_fiber_entry)
    assert_equal(_proactor_active_lease_total(shard_f.proactor_ref()), 0)
    assert_true(_proactor_verify_zero_leaks(shard_f.proactor_ref()))

    # 3. Direct Layer-0 InFlightOp + TcpListener.accept_sender + RecvBufferedSender + BufLease.scope
    var listener = TcpListener.bind(SockAddr.loopback(0))
    var addr = listener.local_addr()
    var cli_stream = TcpStream.connect(pio, addr)
    var acc_fd = pio.async_op(listener.accept_sender(shard_p.proactor_ref()))
    var srv_stream = TcpStream.from_fd(acc_fd)

    var tx_alloc = alloc(Layout[UInt8](length=64))
    var tx_ptr = tx_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    for i in range(64):
        tx_ptr[unsafe_offset=i] = UInt8(0x40 + i)

    try:
        var wh = shard_p.worker_handle()
        var cfd_i32 = cli_stream.fd
        var send_op = InFlightOp[MutUnsafeUntrackedOrigin, P](
            tx_ptr, 64, cfd_i32, OpKind.SEND
        )
        shard_p.proactor_ref().submit_send(
            send_op.header_ptr(),
            cfd_i32,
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
    assert_equal(_proactor_active_lease_total(shard_p.proactor_ref()), 0)
    assert_true(_proactor_verify_zero_leaks(shard_p.proactor_ref()))
    _ = exec
    _ = pio
    _ = shard_f
    _ = shard_p


def test_tcp_listener_stream_recv_stream_and_inflight_loopback() raises:
    comptime if CompilationTarget.is_macos():
        _run_tcp_listener_stream_recv_stream_and_inflight_loopback[
            KqueueProactor
        ]()
    else:
        _run_tcp_listener_stream_recv_stream_and_inflight_loopback[
            IoUringProactor
        ]()


# ===-----------------------------------------------------------------------===#
# UdpSocket Loopback Tests
# ===-----------------------------------------------------------------------===#


def _run_udp_burst[I: Io](mut io: I) raises IoError:
    var a = UdpSocket.bind(SockAddr.loopback(0))
    var b = UdpSocket.bind(SockAddr.loopback(0))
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
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            32,
            addr_b,
        )
        if n_sent != 32:
            raise IoError.IO
        var rec = b.recv_from(
            io,
            rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            32,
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
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            32,
            addr_a,
        )
        if n_back != 32:
            raise IoError.IO
        var rec_back = a.recv_from(
            io,
            rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            32,
        )
        if rec_back[0] != 32 or rec_back[1].port() != addr_b.port():
            raise IoError.INVAL
        for i in range(32):
            if rx[i] != tx[i]:
                raise IoError.INVAL

    a^.close(io)
    b^.close(io)


def _run_udp_socket_loopback_for_proactor[P: Proactor]() raises:
    var shard_p = CoreShard[P](shard_id=UInt16(0))
    var pio = ProactorIo[P](shard_p)
    _run_udp_burst(pio)

    var shard_f = CoreShard[P](shard_id=UInt16(0))
    var exec = FiberExecutor[P](shard_f)

    def _udp_fiber(mut io: FiberIo[P]) raises IoError:
        _run_udp_burst(io)

    exec.run_fiber(_udp_fiber)
    _ = exec
    _ = pio
    _ = shard_f
    _ = shard_p


def test_udp_socket_loopback_send_to_recv_from() raises:
    var eager = EagerIo()
    _run_udp_burst(eager)
    _ = eager

    comptime if CompilationTarget.is_macos():
        _run_udp_socket_loopback_for_proactor[KqueueProactor]()
    else:
        _run_udp_socket_loopback_for_proactor[IoUringProactor]()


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
    var f = File.open(path, opts)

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
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            256,
        )
        if w0 != 256:
            raise IoError.IO

        var w1 = f.write_at(
            io,
            Int64(8192),
            tx1.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            128,
        )
        if w1 != 128:
            raise IoError.IO

        f.sync_all(io, full_sync=False)
        f.sync_all(io, full_sync=True)

        var r0 = f.read_at(
            io,
            Int64(0),
            rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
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
            rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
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


def _run_file_async_for_proactor[
    P: Proactor
](p_proactor: String, p_fiber: String, p_sender: String) raises:
    var shard_p = CoreShard[P](shard_id=UInt16(0))
    var pio = ProactorIo[P](shard_p)
    _run_file_roundtrip(pio, p_proactor)

    var shard_f = CoreShard[P](shard_id=UInt16(0))
    var exec = FiberExecutor[P](shard_f)
    var pf_ptr = Pointer(to=p_fiber).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _file_fiber(
        mut io: FiberIo[P],
    ) raises IoError {imm pf_ptr}:
        _run_file_roundtrip(io, pf_ptr[])

    exec.run_fiber(_file_fiber)

    # Also test Layer-0 FileWriteAtSender / FileSyncSender / FileReadAtSender via async_op
    var f_s = File.open(p_sender, O_RDWR | O_CREAT | O_TRUNC)
    var s_tx = Array[UInt8, 64](fill=UInt8(0x5C))
    var s_rx = Array[UInt8, 64](fill=UInt8(0))
    var pp = pio.proactor_ptr()
    var wn = pio.async_op(
        f_s.write_at_sender(
            pp[],
            Int64(4096),
            s_tx.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            64,
        )
    )
    assert_equal(wn, 64)
    _ = pio.async_op(f_s.fsync_sender(pp[], full_sync=True))
    var rn = pio.async_op(
        f_s.read_at_sender(
            pp[],
            Int64(4096),
            s_rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            64,
        )
    )
    assert_equal(rn, 64)
    for i in range(64):
        assert_equal(s_rx[i], UInt8(0x5C))
    _ = s_tx
    _ = s_rx
    f_s^.close(pio)

    _ = exec
    _ = pio
    _ = shard_f
    _ = shard_p


def test_file_async_read_write_sync_cleanup() raises:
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
        _ = eager

        comptime if CompilationTarget.is_macos():
            _run_file_async_for_proactor[KqueueProactor](
                p_proactor, p_fiber, p_sender
            )
        else:
            _run_file_async_for_proactor[IoUringProactor](
                p_proactor, p_fiber, p_sender
            )
    finally:
        _unlink_file(p_eager)
        _unlink_file(p_proactor)
        _unlink_file(p_fiber)
        _unlink_file(p_sender)

    assert_false(_file_exists(p_eager))
    assert_false(_file_exists(p_proactor))
    assert_false(_file_exists(p_fiber))
    assert_false(_file_exists(p_sender))


def _asap_tracked_proactor_io_loopback_impl[P: Proactor]() raises -> Int:
    var shard = CoreShard[P](shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    # Deliberately NO `_ = shard`: origin tracking keeps `shard` alive!
    var listener = TcpListener.bind(SockAddr.loopback(0))
    var addr = listener.local_addr()
    var cli = TcpStream.connect(pio, addr)
    var srv = listener.accept(pio)
    var tx = Array[UInt8, 16](fill=UInt8(0x5A))
    var rx = Array[UInt8, 16](fill=UInt8(0))
    var nw = cli.send_all(
        pio,
        tx.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        16,
    )
    var nr = srv.recv(
        pio, rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](), 16
    )
    cli^.close(pio)
    srv^.close(pio)
    listener^.close(pio)
    _ = tx
    _ = rx
    return nw + nr


def _asap_tracked_proactor_io_loopback() raises -> Int:
    comptime if CompilationTarget.is_macos():
        return _asap_tracked_proactor_io_loopback_impl[KqueueProactor]()
    else:
        return _asap_tracked_proactor_io_loopback_impl[IoUringProactor]()


def test_proactor_io_send_zc_wait_notif_and_origin_tracking() raises:
    # 1. ProactorIo.io_send(SEND_ZC, 4096) on SimProactor must wait for
    #    IORING_CQE_F_NOTIF before destroying stack WaitNode (pending_count == 0).
    var sim = SimProactor(seed=UInt64(9))
    var pair = sim.create_socket_pair()
    var pio = ProactorIo(sim)
    var tx_a = alloc(Layout[UInt8](length=4096))
    var tx_p = tx_a.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    for i in range(4096):
        tx_p[unsafe_offset=i] = UInt8((i * 11 + 5) & 0xFF)
    var rx_a = alloc(Layout[UInt8](length=64))
    var rx_p = rx_a.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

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
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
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


def _run_bl30_bl32_bl38_bl39_for_proactor[
    P: Proactor
](p_proactor: String, p_fiber: String) raises:
    # 1. Generic Io factories (BL-39), Span overloads (BL-38), BufLease+Io (BL-30) on ProactorIo
    var shard_p = CoreShard[P](shard_id=UInt16(0))
    var pio = ProactorIo(shard_p)
    assert_equal(_generic_io_factories_and_spans(pio, p_proactor), 32 + 16 + 24)
    assert_equal(_generic_buflease_ergonomics(pio), 64)
    assert_equal(_proactor_active_lease_total(shard_p.proactor_ref()), 0)
    assert_true(_proactor_verify_zero_leaks(shard_p.proactor_ref()))

    # 2. Same generic functions on FiberIo + BL-32 ClosingStream/ClosingListener FD-close on raise
    var shard_f = CoreShard[P](shard_id=UInt16(0))
    var exec = FiberExecutor(shard_f)
    var pf_ptr = Pointer(to=p_fiber).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _fiber_ergonomics(
        mut io: FiberIo[P],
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
                leaked_lfd = rebind[Int32](l[].fd)
                var addr = l[].local_addr()
                with ClosingStream(TcpStream.connect(io, addr), io) as cli:
                    leaked_cfd = rebind[Int32](cli[].fd)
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
        var grp = IoGroup[FiberIo[P]]()

        def _raising_child(mut cio: FiberIo[P]) raises:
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
        var grp2 = IoGroup[FiberIo[P]]()
        grp2.spawn(io, _raising_child)
        var got_mapped_io = False
        try:
            grp2^.wait_all(io)
        except e:
            got_mapped_io = e == IoError.IO
        assert_true(got_mapped_io)

        return s1 + s2

    var fiber_sum = exec.run_fiber(
        _fiber_ergonomics, usable_stack_bytes=256 * 1024
    )
    assert_equal(fiber_sum, 72 + 64)
    assert_equal(_proactor_active_lease_total(shard_f.proactor_ref()), 0)
    assert_true(_proactor_verify_zero_leaks(shard_f.proactor_ref()))
    _ = exec^
    _ = shard_f^
    _ = pio
    _ = shard_p^


def test_bl30_bl32_bl38_bl39_ergonomics_and_zero_leaks() raises:
    var pid = getpid()
    var p_proactor = String(t"/tmp/perno_bl38_pio_{pid}.bin")
    var p_fiber = String(t"/tmp/perno_bl38_fio_{pid}.bin")
    _unlink_file(p_proactor)
    _unlink_file(p_fiber)

    try:
        comptime if CompilationTarget.is_macos():
            _run_bl30_bl32_bl38_bl39_for_proactor[KqueueProactor](
                p_proactor, p_fiber
            )
        else:
            _run_bl30_bl32_bl38_bl39_for_proactor[IoUringProactor](
                p_proactor, p_fiber
            )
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


def _r2_try_eager_recv[
    P: Proactor
](
    mut p: P,
    fd: Int32,
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
) -> IoError:
    var eager = EagerIo()
    var pp = Pointer(to=p).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    try:
        _ = eager.async_op(RecvSender[P](pp, fd, buf, 64))
        return IoError(0)
    except err:
        return err


def _r2_try_eager_then_recv[
    P: Proactor
](
    mut p: P,
    fd: Int32,
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
) -> IoError:
    var eager = EagerIo()
    var pp = Pointer(to=p).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    try:
        _ = eager.async_op(Then(RecvSender[P](pp, fd, buf, 64), _r2_add_one))
        return IoError(0)
    except err:
        return err


def _run_r2_edge_05_with_proactor[P: Proactor](mut p: P) raises:
    var pio = ProactorIo(p)
    var listener = TcpListener.bind(pio, SockAddr.loopback(0))
    var addr = listener.local_addr()
    var cli = TcpStream.connect(pio, addr)
    var srv = listener.accept(pio)

    var rx_buf = Array[UInt8, 64](fill=0)
    var rx_ptr = rx_buf.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    # 1. Direct StopAwareSender (RecvSender) -> CONCURRENCY_UNAVAILABLE & no waiter parked
    var err1 = _r2_try_eager_recv(p, srv.fd, rx_ptr)
    assert_equal(err1, IoError.CONCURRENCY_UNAVAILABLE)
    comptime if P == KqueueProactor:
        var kp = Pointer(to=p).unsafe_bitcast[KqueueProactor]()
        assert_false(
            kp[].adapter.fd_table.ensure_slot(srv.fd)[].has_read_waiter()
        )
        assert_true(kp[].adapter._canceled_ops.is_empty())

    # 2. Nested Then(RecvSender, fn) -> CONCURRENCY_UNAVAILABLE via pre-stopped StopToken & no waiter parked
    var err2 = _r2_try_eager_then_recv(p, srv.fd, rx_ptr)
    assert_equal(err2, IoError.CONCURRENCY_UNAVAILABLE)
    comptime if P == KqueueProactor:
        var kp = Pointer(to=p).unsafe_bitcast[KqueueProactor]()
        assert_false(
            kp[].adapter.fd_table.ensure_slot(srv.fd)[].has_read_waiter()
        )
        assert_true(kp[].adapter._canceled_ops.is_empty())

    # 3. Overwrite recycled stack frame and close + harvest (would SIGSEGV if any dangling op remained)
    _ = _r2_clobber_stack()
    srv^.close(pio)
    cli^.close(pio)
    listener^.close(pio)

    var now_ns: UInt64 = 1_000_000
    var wh = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _ = p.harvest_completions(16, wh)
    assert_true(_proactor_verify_zero_leaks(p))

    # 4. Synchronous senders still work cleanly on EagerIo.async_op
    var eager = EagerIo()
    assert_equal(eager.async_op(Just(42)), 42)
    assert_equal(eager.async_op(Then(Just(21), _r2_double)), 42)

    _ = rx_buf
    _ = now_ns


def test_r2_edge_05_eager_io_async_op_no_dangling_uaf() raises:
    """R2-EDGE-05 regression: EagerIo.async_op rejects async senders without leaving dangling stack ops.
    """
    comptime if CompilationTarget.is_macos():
        var p = KqueueProactor(ProactorConfig())
        _run_r2_edge_05_with_proactor(p)
    else:
        var p = IoUringProactor(ProactorConfig())
        p.init_for_shard(0)
        _run_r2_edge_05_with_proactor(p)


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
            if nr != 11 or rbuf[0] != UInt8(ord("h")):
                raise Error("File.read_at_sender Span mismatch")
            _ = rbuf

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
                    var stream: TcpStream
                    try:
                        stream = listener[].accept_stoppable(sio, tok)
                    except err:
                        if err == IoError.STOPPED or err == IoError.CANCELED:
                            break
                        raise err

                    def _handle_client(
                        mut cio: FiberIo[],
                        var conn: TcpStream,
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
                    if got2 != 7 or rx2[0] != UInt8(ord("p")):
                        raise Error("recv_sender(Span) mismatch")
                    _ = rx2

                    # 3. In-flight OptionalStopSlot cancels 10s RecvTimeoutSender in < 200ms!
                    var stop1 = StopSource()
                    var tok1 = stop1.token()
                    var stop1_ptr = Pointer(to=stop1).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                    var grp1 = IoGroup.for_io(io)

                    def _cancel_after_2ms(
                        mut cio: FiberIo[],
                        var sp: MutPointer[
                            StopSource, MutUnsafeUntrackedOrigin
                        ],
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
                    _ = rx
                    if not stopped1:
                        raise Error(
                            "RecvTimeoutSender OptionalStopSlot did not cancel"
                        )

                    # 4. In-flight OptionalStopSlot cancels 10s RecvBufferedTimeoutSender in < 200ms!
                    var stop2 = StopSource()
                    var tok2 = stop2.token()
                    var stop2_ptr = Pointer(to=stop2).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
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
    assert_true(_default_proactor_verify_zero_leaks(shard))
    _ = exec^
    _ = shard^


def test_wave1_iogroup_reaping_caps_fail_fast_and_scoped_nursery() raises:
    """Wave 1 (`3.2`, `11.5`, `1.5`): Zero-leak completed-task reaping over 1024+
    spawns, `max_concurrency` cap, fail-fast `StopSource`, `usable_stack_bytes`,
    and linear `with io.scope() as grp:` unwind join safety."""
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(mut io: FiberIo[SimProactor]) raises -> Int:
        # 1. Zero-leak reaping over 1,024 spawns (TaskTracker / IoGroup)
        var tracker = TaskTracker.for_io(io)
        var ran = 0
        var max_live = 0
        for i in range(1024):

            def _short(
                mut cio: FiberIo[SimProactor], var v: Int
            ) raises IoError {mut ran}:
                ran += v

            tracker.spawn(io, 1, _short)
            if (i & 15) == 15:
                io.yield_now()
                var cur_live = tracker.live_count()
                if cur_live > max_live:
                    max_live = cur_live
        tracker.join_all(io)
        if ran != 1024:
            raise Error(t"expected 1024 ran, got {ran}")
        if tracker.live_count() != 0:
            raise Error(t"expected live_count==0, got {tracker.live_count()}")
        if tracker.completed_count() != 1024:
            raise Error(
                t"expected completed_count==1024, got"
                t" {tracker.completed_count()}"
            )
        if max_live > 32:
            raise Error(t"completed tasks were not reaped! max_live={max_live}")

        # 2. max_concurrency=4 enforcement
        var capped = IoGroup.with_max_concurrency(io, 4)
        var active_now = 0
        var peak_active = 0
        for _ in range(20):

            def _worker(
                mut cio: FiberIo[SimProactor],
            ) raises IoError {mut active_now, mut peak_active}:
                active_now += 1
                if active_now > peak_active:
                    peak_active = active_now
                cio.yield_now()
                active_now -= 1

            capped.spawn(io, _worker, usable_stack_bytes=128 * 1024)
        capped^.close_and_wait(io)
        if peak_active > 4:
            raise Error(t"max_concurrency=4 violated: peak={peak_active}")

        # 3. Fail-fast cancellation via with_fail_fast(stop_src)
        var ff_stop = StopSource()
        var ff_tok = ff_stop.token()
        var saw_stop = False
        var ffg = IoGroup.with_fail_fast(io, ff_stop)

        def _failing_child(mut cio: FiberIo[SimProactor]) raises IoError:
            cio.yield_now()
            raise IoError.IO

        def _waiting_child(
            mut cio: FiberIo[SimProactor],
            var tok: StopToken,
        ) raises IoError {mut saw_stop}:
            for _ in range(100):
                if tok.stop_requested():
                    saw_stop = True
                    return
                cio.yield_now()

        ffg.spawn(io, ff_tok^, _waiting_child)
        ffg.spawn(io, _failing_child)
        var got_ff_err = False
        try:
            ffg^.wait_all(io)
        except err:
            got_ff_err = err == IoError.IO
        _ = ff_stop
        if not got_ff_err or not saw_stop:
            raise Error("fail-fast did not propagate error or trigger stop_src")

        # 4. Linear `with io.scope() as grp:` normal exit AND error-unwind join safety (11.5)
        var scoped_done = 0
        with io.scope() as grp:

            def _ok_task(
                mut cio: FiberIo[SimProactor],
            ) raises IoError {mut scoped_done}:
                cio.yield_now()
                scoped_done += 1

            grp[].spawn(io, _ok_task)
            grp[].spawn(io, _ok_task)
        if scoped_done != 2:
            raise Error("ScopedIoGroup normal exit did not join children")

        var child_joined_before_unwind = False
        var caught_parent_err = False
        try:
            with io.scope() as grp:
                var st = grp[].stop_token()

                def _unwind_child(
                    mut cio: FiberIo[SimProactor],
                    var tok: StopToken,
                ) raises IoError {mut child_joined_before_unwind}:
                    while not tok.stop_requested():
                        cio.yield_now()
                    child_joined_before_unwind = True

                grp[].spawn(io, st^, _unwind_child)
                io.yield_now()
                raise Error("parent boom")
        except:
            caught_parent_err = True
        if not caught_parent_err or not child_joined_before_unwind:
            raise Error(
                "ScopedIoGroup unwind failed to stop & join child before"
                " returning"
            )

        return ran

    var res = exec.run_fiber(_body)
    assert_equal(res, 1024)
    shard.proactor_ref().assert_invariants(strict_fds=True)
    _ = exec^
    _ = shard^


def test_wave1_send_lease_all_short_write_safety() raises:
    """Wave 1 (`13.3`): `TcpStream.send_lease` / `send_lease_all` and Layer-0
    `SendLeaseSender` must never drop unsent tail bytes under 100% short writes.
    """
    var faults = SimFaultConfig(short_io_pct=UInt8(100))
    var shard = CoreShard[SimProactor](
        shard_id=UInt16(0),
        config=ProactorConfig(seed=UInt64(777), sim_faults=faults),
    )
    var exec = FiberExecutor(shard)

    def _run(mut io: FiberIo[SimProactor]) raises -> Int:
        var total_ok = 0
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var addr = listener[].local_addr()
            with io.scope() as grp:

                def _client(
                    mut cio: FiberIo[SimProactor],
                    var target: SockAddr,
                ) raises IoError:
                    with TcpStream.connect(cio, target).closing(cio) as cli:
                        var payload = Array[UInt8, 256](fill=UInt8(0))
                        for i in range(256):
                            payload[i] = UInt8((i * 7 + 3) & 0xFF)
                        _ = cli[].send_all(cio, Span(payload))
                        var echoed = Array[UInt8, 256](fill=UInt8(0))
                        cli[].recv_exact(cio, Span(echoed))
                        for i in range(256):
                            if echoed[i] != payload[i]:
                                raise IoError.IO
                        # Second round exercising Layer-0 SendLeaseSender short-write loop
                        _ = cli[].send_all(cio, Span(payload))
                        var echoed2 = Array[UInt8, 256](fill=UInt8(0))
                        cli[].recv_exact(cio, Span(echoed2))
                        for i in range(256):
                            if echoed2[i] != payload[i]:
                                raise IoError.IO

                grp[].spawn(io, addr^, _client)
                with listener[].accept(io).closing(io) as srv:
                    var rstream = srv[].recv_stream(io)
                    # Round 1: echo via TcpStream.send_lease (delegates to send_lease_all)
                    var n1 = 0
                    while n1 < 256:
                        var lease = rstream.next_or_eof(io)
                        var expect = lease.len
                        var sent = srv[].send_lease(io, lease^)
                        if sent != expect:
                            raise Error(
                                t"send_lease short-write drop: sent {sent} !="
                                t" {expect}"
                            )
                        n1 += sent
                    # Round 2: echo via Layer-0 SendLeaseSender under 100% short writes
                    var n2 = 0
                    while n2 < 256:
                        var lease = rstream.next_or_eof(io)
                        var expect = lease.len
                        var sent = io.async_op(
                            srv[].send_lease_sender(io.proactor_ptr()[], lease^)
                        )
                        if sent != expect:
                            raise Error(
                                t"SendLeaseSender short-write drop: {sent} !="
                                t" {expect}"
                            )
                        n2 += sent
                    rstream^.cancel_and_drain(io)
                    total_ok = n1 + n2
                grp[].join_all(io)
        return total_ok

    var total = exec.run_fiber(_run)
    assert_equal(total, 512)
    shard.proactor_ref().assert_invariants(strict_fds=True)
    _ = exec^
    _ = shard^


def test_wave1_tcp_peer_addr_shutdown_keepalive_timeout_and_writev() raises:
    """Wave 1 (`2.5`): `local_addr`, `peer_addr`, half-close `shutdown(SHUT_WR)`,
    `set_keepalive`, `send_timeout`, and vectored `send_vectored_all`."""
    # 1. Deterministic SimProactor: local_addr, peer_addr, shutdown(SHUT_WR), send_timeout, send_vectored_all
    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var sim_exec = FiberExecutor(sim_shard)

    def _sim_body(mut io: FiberIo[SimProactor]) raises -> Int:
        var received = 0
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var laddr = listener[].local_addr()
            with io.scope() as grp:

                def _cli(
                    mut cio: FiberIo[SimProactor],
                    var target: SockAddr,
                ) raises:
                    with TcpStream.connect(cio, target).closing(cio) as cli:
                        var pa = cli[].peer_addr(cio)
                        if pa.port() != target.port():
                            raise Error("SimProactor peer_addr port mismatch")
                        var la = cli[].local_addr(cio)
                        if la.port() == 0:
                            raise Error("SimProactor local_addr port == 0")
                        var p1 = StaticString("HEAD:")
                        var p2 = StaticString("BODY:")
                        var p3 = StaticString("TAIL")
                        var slices: Array[type_of(p1.as_bytes()), 3] = [
                            p1.as_bytes(),
                            p2.as_bytes(),
                            p3.as_bytes(),
                        ]
                        var nw = cli[].send_vectored_all(cio, Span(slices))
                        if nw != 14:
                            raise Error(t"expected 14 vectored bytes, got {nw}")
                        var nw2 = cli[].send_timeout(
                            cio, StaticString("!"), Duration.secs(1)
                        )
                        if nw2 != 1:
                            raise Error("send_timeout mismatch")
                        # Half-close write side -> server sees EOF while client still reads reply!
                        cli[].shutdown_write(cio)
                        var ack = Array[UInt8, 2](fill=UInt8(0))
                        cli[].recv_exact(cio, Span(ack))
                        if ack[0] != UInt8(ord("O")) or ack[1] != UInt8(
                            ord("K")
                        ):
                            raise Error("half-close reverse reply mismatch")

                grp[].spawn(io, laddr^, _cli)
                with listener[].accept(io).closing(io) as srv:
                    var buf = Array[UInt8, 32](fill=UInt8(0))
                    while True:
                        var n = srv[].recv(
                            io,
                            buf.unsafe_ptr().unsafe_offset(received),
                            32 - received,
                        )
                        if n == 0:
                            break
                        received += n
                    _ = srv[].send_all(io, StaticString("OK"))
                grp[].join_all_raising(io)
        return received

    assert_equal(sim_exec.run_fiber(_sim_body), 15)
    sim_shard.proactor_ref().assert_invariants(strict_fds=True)
    _ = sim_exec^
    _ = sim_shard^

    # 2. Live POSIX loopback: peer_addr, local_addr, set_keepalive, set_nodelay, send_vectored_all, shutdown(SHUT_WR)
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var shard = CoreShard(shard_id=UInt16(0))
        var exec = FiberExecutor(shard)

        def _live_body(mut io: FiberIo[]) raises -> Int:
            var got = 0
            with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as l:
                var laddr = l[].local_addr()
                with io.scope() as grp:

                    def _c(mut cio: FiberIo[], var target: SockAddr) raises:
                        with TcpStream.connect(cio, target).closing(cio) as c:
                            c[].set_keepalive(
                                True, idle_secs=30, interval_secs=5, count=3
                            )
                            c[].set_nodelay(True)
                            var pa = c[].peer_addr()
                            var la = c[].local_addr()
                            if pa.port() != target.port() or la.port() == 0:
                                raise Error("POSIX addr mismatch")
                            var a = StaticString("VEC-")
                            var b = StaticString("WRITEV-OK")
                            var vecs: Array[type_of(a.as_bytes()), 2] = [
                                a.as_bytes(),
                                b.as_bytes(),
                            ]
                            var n = c[].send_vectored_all(cio, Span(vecs))
                            if n != 13:
                                raise Error("POSIX send_vectored_all mismatch")
                            c[].shutdown(cio, Int32(SHUT_WR))
                            var rep = Array[UInt8, 4](fill=UInt8(0))
                            c[].recv_exact(cio, Span(rep))
                            if rep[0] != UInt8(ord("D")):
                                raise Error("POSIX half-close reply mismatch")

                    grp[].spawn(io, laddr^, _c)
                    with l[].accept(io).closing(io) as s:
                        var spa = s[].peer_addr()
                        if spa.port() == 0:
                            raise Error("server peer_addr port == 0")
                        var buf = Array[UInt8, 32](fill=UInt8(0))
                        while True:
                            var n = s[].recv(
                                io,
                                buf.unsafe_ptr().unsafe_offset(got),
                                32 - got,
                            )
                            if n == 0:
                                break
                            got += n
                        _ = s[].send_all(io, StaticString("DONE"))
                    grp[].join_all_raising(io)
            return got

        assert_equal(exec.run_fiber(_live_body), 13)
        _ = exec^
        _ = shard^


def test_wave1_recv_stream_deadlines_stop_token_and_cancel_and_drain() raises:
    """Wave 1 (`2.8`): `RecvStream` idle timeouts, `StopToken`, `cancel()`, and `cancel_and_drain`.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _run(mut io: FiberIo[SimProactor]) raises -> Int:
        var checks = 0
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as l:
            var addr = l[].local_addr()
            with TcpStream.connect(io, addr).closing(io) as cli:
                with l[].accept(io).closing(io) as srv:
                    # 1. Idle timeout triggers IoError.TIMED_OUT deterministically
                    var rs1 = (
                        srv[].recv_stream(io).with_idle_timeout(Duration.ms(25))
                    )
                    var timed_out = False
                    try:
                        _ = rs1.next_scoped(io)
                    except err:
                        timed_out = err == IoError.TIMED_OUT
                    if not timed_out:
                        raise Error("RecvStream idle timeout did not fire")
                    checks += 1

                    # 2. StopToken cancellation triggers IoError.STOPPED
                    var ss = StopSource()
                    var tok = ss.token()
                    var ss_ptr = Pointer(to=ss).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                    with io.scope() as grp:

                        def _trigger(
                            mut cio: FiberIo[SimProactor],
                        ) raises IoError {var ss_ptr}:
                            cio.sleep(Duration.ms(10))
                            _ = ss_ptr[].request_stop(cio.worker())

                        grp[].spawn(io, _trigger)
                        var stopped = False
                        try:
                            _ = rs1.next_scoped_stoppable(io, tok)
                        except err:
                            stopped = err == IoError.STOPPED
                        if not stopped or not rs1.is_canceled():
                            raise Error("RecvStream StopToken did not cancel")
                        checks += 1
                    _ = ss

                    # 3. cancel() prevents subsequent reads
                    var rs2 = srv[].recv_stream(io)
                    rs2.cancel()
                    if not rs2.is_canceled():
                        raise Error("rs2.is_canceled() should be True")
                    var opt_after_cancel = rs2.next_scoped(io)
                    if Bool(opt_after_cancel):
                        raise Error("canceled RecvStream returned chunk")
                    checks += 1

                    rs1^.cancel_and_drain(io)
                    rs2^.cancel_and_drain(io)
                    _ = cli
        return checks

    assert_equal(exec.run_fiber(_run), 3)
    shard.proactor_ref().assert_invariants(strict_fds=True)
    _ = exec^
    _ = shard^


def test_wave1_composable_senders_udp_sim_and_accept_resilient() raises:
    """Wave 1 (`4.2`, `2.2`, `13.6`): Layer-0 TCP/File `ComposableSender` (`|`),
    File `StopAwareSender`, `UdpSocket` on `SimProactor` zero OS-FD leak, and
    `TcpListener.accept_resilient` + `ReserveFd`."""
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    var proactor_ptr = shard.proactor_ptr()

    # 1. File senders conform to ComposableSender (`| then(...)`) and StopAwareSender
    var vfd = proactor_ptr[].create_file(0)
    var tx = Array[UInt8, 8](fill=UInt8(0x5A))
    var rx = Array[UInt8, 8](fill=UInt8(0))

    def _double(n: Int) -> Int:
        return n * 2

    var w2 = pio.async_op(
        FileWriteAtSender[SimProactor](
            proactor_ptr,
            vfd,
            tx.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            8,
            Int64(0),
        )
        | then(_double)
    )
    assert_equal(w2, 16)

    var r2 = pio.async_op(
        FileReadAtSender[SimProactor](
            proactor_ptr,
            vfd,
            rx.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            8,
            Int64(0),
        )
        | then(_double)
    )
    assert_equal(r2, 16)
    assert_equal(rx[0], UInt8(0x5A))

    # FileSyncSender + pre-stopped WithStopToken -> IoError.STOPPED (4.2)
    var ss = StopSource()
    _ = ss.request_stop(pio.worker())
    var file_stopped = False
    try:
        _ = pio.async_op(
            WithStopToken(
                FileSyncSender[SimProactor](proactor_ptr, vfd, True), ss.token()
            )
        )
    except err:
        file_stopped = err == IoError.STOPPED
    assert_true(file_stopped)
    _ = ss
    proactor_ptr[].close_fd(vfd)

    # 2. TCP SendSender & SendTimeoutSender ComposableSender (`| then(...)`)
    var pair = proactor_ptr[].create_socket_pair()
    var ts_res = pio.async_op(
        SendTimeoutSender[SimProactor](
            proactor_ptr[], pair[0], Span(tx), Duration.secs(1)
        )
        | then(_double)
    )
    assert_equal(ts_res, 16)
    var rs_res = pio.async_op(
        RecvSender[SimProactor](proactor_ptr[], pair[1], Span(rx))
        | then(_double)
    )
    assert_equal(rs_res, 16)
    _ = tx
    _ = rx
    proactor_ptr[].close_fd(pair[0])
    proactor_ptr[].close_fd(pair[1])

    # 3. UdpSocket.bind / unbound on SimProactor opens virtual FDs only (0 OS FDs leaked!) (2.2)
    with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as u1:
        assert_true(u1[].local_addr().port() >= UInt16(1024))
        assert_equal(proactor_ptr[].open_fd_count(), 1)
        with UdpSocket.unbound(pio).closing(pio) as _:
            assert_equal(proactor_ptr[].open_fd_count(), 2)
    assert_equal(proactor_ptr[].open_fd_count(), 0)

    # 4. ReserveFd + TcpListener.accept_resilient on SimProactor (13.6)
    var reserve = ReserveFd()
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        assert_true(reserve.is_held())
    reserve.release_temporarily()
    assert_false(reserve.is_held())
    reserve.reacquire()
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        assert_true(reserve.is_held())

    var exec = FiberExecutor(shard)

    def _resilient_body(mut io: FiberIo[SimProactor]) raises -> Int:
        var res_fd = ReserveFd()
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as l:
            var addr = l[].local_addr()
            with io.scope() as grp:

                def _c(
                    mut cio: FiberIo[SimProactor],
                    var target: SockAddr,
                ) raises IoError:
                    with TcpStream.connect(cio, target).closing(cio) as c:
                        _ = c[].send_all(cio, StaticString("HI"))

                grp[].spawn(io, addr^, _c)
                with l[].accept_resilient(io, res_fd).closing(io) as s:
                    var b = Array[UInt8, 2](fill=UInt8(0))
                    s[].recv_exact(io, Span(b))
                    if b[0] != UInt8(ord("H")):
                        raise Error("accept_resilient payload mismatch")
                grp[].join_all(io)
        return 1

    assert_equal(exec.run_fiber(_resilient_body), 1)
    proactor_ptr[].assert_invariants(strict_fds=True)
    _ = reserve
    _ = exec^
    _ = pio
    _ = shard^


from perno.io.fs import (
    FileMetadata,
    create_dir,
    metadata,
    read_dir,
    remove_dir,
    remove_file,
    rename,
    sendfile_to,
    symlink_metadata,
)
from perno.sys.posix import verify_posix_abi


def _wave2_fs_cleanup[I: Io](mut io: I, base: String):
    var known_files: List[String] = [
        base + "/alpha.txt",
        base + "/beta.txt",
        base + "/trunc.bin",
        base + "/sendfile_128k.bin",
    ]
    for i in range(len(known_files)):
        try:
            remove_file(io, known_files[i])
        except:
            pass
    try:
        remove_dir(io, base + "/subdir")
    except:
        pass
    try:
        remove_dir(io, base)
    except:
        pass


def test_wave2_fs_metadata_and_dir_ops() raises:
    """Gap 2.6: `metadata`/`size`/`is_file`/`is_dir`, `create_dir`/`read_dir`/`rename`/`remove_file`/`remove_dir`.
    """
    verify_posix_abi()
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var shard = CoreShard(shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(mut io: FiberIo[]) raises -> Int:
        var base = "/tmp/perno_fs_" + String(Int(getpid()))
        _wave2_fs_cleanup(io, base)
        try:
            create_dir(io, base, 0o755)
            var dmeta = metadata(io, base)
            assert_true(dmeta.is_dir())
            assert_false(dmeta.is_file())
            assert_false(dmeta.is_symlink())
            assert_true(dmeta.mtime_ns > 0)

            var f1 = base + "/alpha.txt"
            var f2 = base + "/beta.txt"
            var sub = base + "/subdir"
            var payload = StaticString("hello wave2 async filesystem payload!")
            var expected_len = Int64(payload.byte_length())

            with File.open_async(
                io, f1, OpenOptions.read_write_create()
            ).closing(io) as f:
                var wrote = f[].write_all_at(io, 0, payload)
                assert_equal(wrote, Int(expected_len))
                var fmeta = f[].metadata(io)
                assert_equal(fmeta.size, expected_len)
                assert_true(fmeta.is_file())
                assert_false(fmeta.is_dir())
                assert_false(fmeta.is_symlink())
                assert_true(fmeta.mtime_ns > 0)
                assert_equal(f[].size(io), expected_len)

            var pmeta = metadata(io, f1)
            assert_equal(pmeta.size, expected_len)
            assert_true(pmeta.is_file())
            assert_false(pmeta.is_dir())

            var smeta = symlink_metadata(io, f1)
            assert_equal(smeta.size, expected_len)
            assert_true(smeta.is_file())
            assert_false(smeta.is_symlink())

            create_dir(io, sub)
            var entries = read_dir(io, base)
            assert_equal(len(entries), 2)
            var saw_alpha = False
            var saw_sub = False
            for i in range(len(entries)):
                assert_true(entries[i] != "." and entries[i] != "..")
                if entries[i] == "alpha.txt":
                    saw_alpha = True
                elif entries[i] == "subdir":
                    saw_sub = True
            assert_true(saw_alpha)
            assert_true(saw_sub)

            rename(io, f1, f2)
            var old_missing = False
            try:
                _ = metadata(io, f1)
            except err:
                old_missing = err == IoError.NOENT
            assert_true(old_missing)

            var renamed_meta = metadata(io, f2)
            assert_equal(renamed_meta.size, expected_len)
            assert_true(renamed_meta.is_file())

            var entries2 = read_dir(io, base)
            assert_equal(len(entries2), 2)
            var saw_beta = False
            for i in range(len(entries2)):
                assert_true(entries2[i] != "alpha.txt")
                if entries2[i] == "beta.txt":
                    saw_beta = True
            assert_true(saw_beta)

            remove_file(io, f2)
            var beta_missing = False
            try:
                _ = metadata(io, f2)
            except err:
                beta_missing = err == IoError.NOENT
            assert_true(beta_missing)

            remove_dir(io, sub)
            var entries3 = read_dir(io, base)
            assert_equal(len(entries3), 0)

            remove_dir(io, base)
            var base_missing = False
            try:
                _ = metadata(io, base)
            except err:
                base_missing = err == IoError.NOENT
            assert_true(base_missing)
        finally:
            _wave2_fs_cleanup(io, base)
        return 1

    assert_equal(exec.run_fiber(_body), 1)
    _ = exec^
    _ = shard^


def test_wave2_fs_set_len_read_to_end_and_open_async() raises:
    """Gap 2.6: `File.open_async`, `File.set_len`, and `File.read_to_end`."""
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var shard = CoreShard(shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(mut io: FiberIo[]) raises -> Int:
        var base = "/tmp/perno_fs_" + String(Int(getpid()))
        _wave2_fs_cleanup(io, base)
        try:
            create_dir(io, base, 0o755)
            var path = base + "/trunc.bin"

            var src = List[UInt8]()
            src.resize(4096, UInt8(0))
            for i in range(4096):
                src[i] = UInt8((i * 31 + 7) & 0xFF)

            with File.open_async(
                io, path, OpenOptions.read_write_create()
            ).closing(io) as f:
                var wrote = f[].write_all_at(io, 0, Span(src))
                assert_equal(wrote, 4096)
                assert_equal(f[].size(io), Int64(4096))

                f[].set_len(io, 1000)
                assert_equal(f[].size(io), Int64(1000))

                var out = List[UInt8]()
                var n = f[].read_to_end(io, out)
                assert_equal(n, 1000)
                assert_equal(len(out), 1000)
                for i in range(1000):
                    assert_equal(out[i], src[i])

                f[].set_len(io, Int64(2048))
                assert_equal(f[].size(io), Int64(2048))

                var out2 = List[UInt8]()
                var n2 = f[].read_to_end(io, out2)
                assert_equal(n2, 2048)
                assert_equal(len(out2), 2048)
                for i in range(1000):
                    assert_equal(out2[i], src[i])
                for i in range(1000, 2048):
                    assert_equal(out2[i], UInt8(0))

                f[].set_len(io, 0)
                assert_equal(f[].size(io), Int64(0))
                var empty_out = List[UInt8]()
                assert_equal(f[].read_to_end(io, empty_out), 0)
                assert_equal(len(empty_out), 0)

            with File.open_async(io, path, OpenOptions.read_only()).closing(
                io
            ) as ro:
                assert_equal(ro[].size(io), Int64(0))

            var missing_err = False
            try:
                var bad = File.open_async(
                    io, base + "/does_not_exist.bin", OpenOptions.read_only()
                )
                bad^.close(io)
            except err:
                missing_err = err == IoError.NOENT
            assert_true(missing_err)
        finally:
            _wave2_fs_cleanup(io, base)
        return 1

    assert_equal(exec.run_fiber(_body), 1)
    _ = exec^
    _ = shard^


def test_wave2_fs_sendfile_tcp_loopback() raises:
    """Gap 2.6: zero-copy `sendfile_to` of a 128 KiB file + offset slice over TCP loopback.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var shard = CoreShard(shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(mut io: FiberIo[]) raises -> Int:
        comptime FILE_BYTES: Int = 131072
        comptime SLICE_OFF: Int = 4096
        comptime SLICE_LEN: Int = 8192
        comptime TOTAL_RX: Int = FILE_BYTES + SLICE_LEN

        var base = "/tmp/perno_fs_" + String(Int(getpid()))
        _wave2_fs_cleanup(io, base)
        try:
            create_dir(io, base, 0o755)
            var path = base + "/sendfile_128k.bin"

            var expected = List[UInt8]()
            expected.resize(FILE_BYTES, UInt8(0))
            for i in range(FILE_BYTES):
                expected[i] = UInt8((i * 131 + (i >> 8) * 17 + 3) & 0xFF)

            with File.open_async(
                io, path, OpenOptions.read_write_create()
            ).closing(io) as wf:
                var wrote = wf[].write_all_at(io, 0, Span(expected))
                assert_equal(wrote, FILE_BYTES)

            var received = List[UInt8]()
            received.resize(TOTAL_RX, UInt8(0))
            var rx_ptr = Pointer(to=received).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()

            with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as l:
                var addr = l[].local_addr()
                with io.scope() as grp:

                    def _client_rx(
                        mut cio: FiberIo[],
                        var target: SockAddr,
                    ) raises IoError {var rx_ptr}:
                        with TcpStream.connect(cio, target).closing(cio) as c:
                            c[].recv_exact(cio, Span(rx_ptr[]))

                    grp[].spawn(io, addr^, _client_rx)
                    with l[].accept(io).closing(io) as srv:
                        with File.open_async(
                            io, path, OpenOptions.read_only()
                        ).closing(io) as rf:
                            var sent1 = sendfile_to(
                                io, rf[], srv[].fd, Int64(0), FILE_BYTES
                            )
                            assert_equal(sent1, FILE_BYTES)
                            var sent2 = sendfile_to(
                                io,
                                rf[],
                                srv[].fd,
                                Int64(SLICE_OFF),
                                SLICE_LEN,
                            )
                            assert_equal(sent2, SLICE_LEN)
                    grp[].join_all(io)

            for i in range(FILE_BYTES):
                assert_equal(received[i], expected[i])
            for i in range(SLICE_LEN):
                assert_equal(received[FILE_BYTES + i], expected[SLICE_OFF + i])
        finally:
            _wave2_fs_cleanup(io, base)
        return 1

    assert_equal(exec.run_fiber(_body), 1)
    _ = exec^
    _ = shard^


def test_wave2_fs_sim_proactor() raises:
    """Gap 2.6: `SimProactor` virtual file `metadata`/`size`/`read_to_end`/`sendfile_to` bounce + virtual FS path ops.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    var proactor_ptr = pio.proactor_ptr()

    # 1. ProactorIo[SimProactor] direct `file_size(fd)` path + virtual FS path ops
    var sim_payload = List[UInt8]()
    sim_payload.resize(512, UInt8(0))
    for i in range(512):
        sim_payload[i] = UInt8((i * 7 + 11) & 0xFF)

    with File.open_async(
        pio, "/sim/data.bin", OpenOptions.read_write_create()
    ).closing(pio) as sf:
        assert_equal(sf[].write_all_at(pio, 0, Span(sim_payload)), 512)
        var meta = sf[].metadata(pio)
        assert_equal(meta.size, Int64(512))
        assert_true(meta.is_file())
        assert_false(meta.is_dir())
        assert_equal(sf[].size(pio), Int64(512))

        var out = List[UInt8]()
        assert_equal(sf[].read_to_end(pio, out), 512)
        for i in range(512):
            assert_equal(out[i], sim_payload[i])

        sf[].set_len(pio, 10)
        assert_equal(sf[].size(pio), Int64(10))

    var pmeta = metadata(pio, "/sim/data.bin")
    assert_true(pmeta.is_file())
    assert_false(pmeta.is_dir())
    assert_equal(pmeta.size, Int64(10))

    create_dir(pio, "/sim/dir")
    var dmeta = metadata(pio, "/sim/dir")
    assert_true(dmeta.is_dir())
    assert_false(dmeta.is_file())

    # 2. FiberIo[SimProactor] generic probe + `sendfile_to` bounce over virtual TCP
    var exec = FiberExecutor(shard)

    def _sim_fiber(mut io: FiberIo[SimProactor]) raises -> Int:
        var buf = List[UInt8]()
        buf.resize(1024, UInt8(0))
        for i in range(1024):
            buf[i] = UInt8((i * 19 + 5) & 0xFF)

        with File.open_async(
            io, "/sim/bounce.bin", OpenOptions.read_write_create()
        ).closing(io) as wf:
            assert_equal(wf[].write_all_at(io, 0, Span(buf)), 1024)
            var m = wf[].metadata(io)
            assert_equal(m.size, Int64(1024))
            assert_true(m.is_file())
            assert_equal(wf[].size(io), Int64(1024))

        var rx = List[UInt8]()
        rx.resize(1024, UInt8(0))
        var rx_ptr = Pointer(to=rx).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as l:
            var addr = l[].local_addr()
            with io.scope() as grp:

                def _rx_task(
                    mut cio: FiberIo[SimProactor],
                    var target: SockAddr,
                ) raises IoError {var rx_ptr}:
                    with TcpStream.connect(cio, target).closing(cio) as c:
                        c[].recv_exact(cio, Span(rx_ptr[]))

                grp[].spawn(io, addr^, _rx_task)
                with l[].accept(io).closing(io) as srv:
                    with File.open_async(
                        io, "/sim/bounce.bin", OpenOptions.read_only()
                    ).closing(io) as rf:
                        var sent = sendfile_to(
                            io, rf[], srv[].fd, Int64(0), 1024
                        )
                        assert_equal(sent, 1024)
                grp[].join_all(io)

        for i in range(1024):
            assert_equal(rx[i], buf[i])
        return 1

    assert_equal(exec.run_fiber(_sim_fiber), 1)
    proactor_ptr[].assert_invariants(strict_fds=True)
    _ = exec^
    _ = pio
    _ = shard^


def test_wave2_net_sockaddr_ipv6_unix_roundtrip() raises:
    from perno.sys.socket import AF_INET, AF_INET6, AF_UNIX, verify_socket_abi

    verify_socket_abi()

    # IPv4 compatibility & predicates
    var v4 = SockAddr.parse("127.0.0.1:8080")
    assert_true(v4.is_ipv4())
    assert_false(v4.is_ipv6())
    assert_false(v4.is_unix())
    assert_equal(v4.family(), UInt16(AF_INET))
    assert_equal(v4.port(), UInt16(8080))
    assert_equal(v4, SockAddr.loopback(8080))
    assert_equal(String(v4), "127.0.0.1:8080")

    # IPv6 loopback, wildcard, RFC 5952 compression & round-trip
    var v6_lo = SockAddr.ipv6_loopback(8080)
    assert_true(v6_lo.is_ipv6())
    assert_false(v6_lo.is_ipv4())
    assert_false(v6_lo.is_unix())
    assert_equal(v6_lo.family(), UInt16(AF_INET6))
    assert_equal(v6_lo.port(), UInt16(8080))
    assert_equal(String(v6_lo), "[::1]:8080")
    assert_equal(SockAddr.parse("[::1]:8080"), v6_lo)

    var v6_any = SockAddr.any_ipv6(0)
    assert_equal(String(v6_any), "[::]:0")
    assert_equal(SockAddr.parse("[::]:0"), v6_any)

    var v6_full = SockAddr.parse(
        "[2001:0db8:0000:0000:0000:0000:0000:0001]:443"
    )
    assert_equal(String(v6_full), "[2001:db8::1]:443")
    assert_equal(SockAddr.parse(String(v6_full)), v6_full)

    var v6_longest = SockAddr.parse("[2001:db8:0:1:0:0:0:1]:80")
    assert_equal(String(v6_longest), "[2001:db8:0:1::1]:80")
    assert_equal(SockAddr.parse(String(v6_longest)), v6_longest)

    var v6_tie = SockAddr.parse("[2001:db8:0:0:1:0:0:1]:80")
    assert_equal(String(v6_tie), "[2001:db8::1:0:0:1]:80")
    assert_equal(SockAddr.parse(String(v6_tie)), v6_tie)

    var v6_single_zero = SockAddr.parse("[2001:db8:0:1:1:1:1:1]:80")
    assert_equal(String(v6_single_zero), "[2001:db8:0:1:1:1:1:1]:80")

    var v6_mapped = SockAddr.parse("[::ffff:192.0.2.128]:8080")
    assert_equal(String(v6_mapped), "[::ffff:192.0.2.128]:8080")
    assert_equal(v6_mapped, SockAddr.parse("[::ffff:c000:280]:8080"))

    var v6_scoped = SockAddr.parse("[fe80::1%4]:9000")
    assert_equal(String(v6_scoped), "[fe80::1%4]:9000")
    assert_equal(SockAddr.parse(String(v6_scoped)), v6_scoped)
    assert_true(v6_scoped != SockAddr.parse("[fe80::1%5]:9000"))

    # Invalid IPv6 strings rejected with IoError.INVAL
    var bad_v6_inputs = [
        "[:::]:80",
        "[1::2::3]:80",
        "[::1]",
        "[::1]:99999",
        "[:1]:80",
        "[1:]:80",
        "[1:2:3:4:5:6:7:8::]:80",
    ]
    for i in range(len(bad_v6_inputs)):
        var raised_inval = False
        try:
            _ = SockAddr.parse(bad_v6_inputs[i])
        except err:
            raised_inval = err == IoError.INVAL
        assert_true(raised_inval)

    # Unix SockAddr
    var u1 = SockAddr.unix("/tmp/perno_sockaddr_test.sock")
    assert_true(u1.is_unix())
    assert_false(u1.is_ipv4())
    assert_false(u1.is_ipv6())
    assert_equal(u1.family(), UInt16(AF_UNIX))
    assert_equal(u1.port(), UInt16(0))
    assert_equal(String(u1), "/tmp/perno_sockaddr_test.sock")
    assert_equal(u1, SockAddr.unix("/tmp/perno_sockaddr_test.sock"))
    assert_true(u1 != SockAddr.unix("/tmp/perno_sockaddr_other.sock"))

    var empty_u_inval = False
    try:
        _ = SockAddr.unix("")
    except err:
        empty_u_inval = err == IoError.INVAL
    assert_true(empty_u_inval)


def test_wave2_net_ipv6_tcp_loopback() raises:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var shard = CoreShard(shard_id=UInt16(0))
        var exec = FiberExecutor(shard)

        def _v6_body(mut io: FiberIo[]) raises -> Int:
            var echoed = 0
            with TcpListener.bind(io, SockAddr.ipv6_loopback(0)).closing(
                io
            ) as l:
                var laddr = l[].local_addr()
                if not laddr.is_ipv6() or laddr.port() == 0:
                    raise Error("IPv6 listener local_addr invalid")
                with io.scope() as grp:

                    def _client(
                        mut cio: FiberIo[], var target: SockAddr
                    ) raises:
                        with TcpStream.connect(cio, target).closing(cio) as c:
                            var pa = c[].peer_addr()
                            if not pa.is_ipv6() or pa.port() != target.port():
                                raise Error("IPv6 client peer_addr mismatch")
                            _ = c[].send_all(cio, StaticString("IPV6-ECHO-OK"))
                            var rep = Array[UInt8, 12](fill=UInt8(0))
                            c[].recv_exact(cio, Span(rep))
                            if rep[0] != UInt8(ord("I")) or rep[11] != UInt8(
                                ord("K")
                            ):
                                raise Error("IPv6 client reply mismatch")

                    grp[].spawn(io, laddr^, _client)
                    with l[].accept(io).closing(io) as s:
                        var spa = s[].peer_addr()
                        if not spa.is_ipv6() or spa.port() == 0:
                            raise Error("IPv6 server peer_addr invalid")
                        var buf = Array[UInt8, 12](fill=UInt8(0))
                        s[].recv_exact(io, Span(buf))
                        echoed = s[].send_all(io, Span(buf))
                    grp[].join_all_raising(io)
            return echoed

        assert_equal(exec.run_fiber(_v6_body), 12)
        _ = exec^
        _ = shard^


def test_wave2_net_unix_listener_and_pair() raises:
    from perno.io.unix import UnixListener, UnixStream

    # SimProactor must reject AF_UNIX cleanly with NOT_SUPPORTED
    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var sim_exec = FiberExecutor(sim_shard)

    def _sim_unix_check(mut io: FiberIo[SimProactor]) raises -> Int:
        var rejected = 0
        try:
            var _l = UnixListener.bind(io, "/tmp/sim_unused.sock")
        except err:
            if err == IoError.NOT_SUPPORTED:
                rejected += 1
        try:
            var _p = UnixStream.pair(io)
        except err:
            if err == IoError.NOT_SUPPORTED:
                rejected += 1
        return rejected

    assert_equal(sim_exec.run_fiber(_sim_unix_check), 2)
    _ = sim_exec^
    _ = sim_shard^

    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var sock_path = (
            String("/tmp/perno_unix_") + String(Int(getpid())) + String(".sock")
        )
        _unlink_file(sock_path)
        try:
            var shard = CoreShard(shard_id=UInt16(0))
            var exec = FiberExecutor(shard)

            def _unix_body(mut io: FiberIo[]) raises {imm sock_path} -> Int:
                var total = 0
                # 0. Verify stale socket file is unlinked by UnixListener.bind
                with UnixListener.bind(io, sock_path).closing(io) as _stale:
                    _ = _stale[].local_addr()

                # 1. UnixListener.bind + accept + UnixStream.connect echo + SHUT_WR half-close
                with UnixListener.bind(io, sock_path).closing(io) as l:
                    var la = l[].local_addr()
                    if not la.is_unix() or String(la) != sock_path:
                        raise Error("UnixListener local_addr mismatch")
                    with io.scope() as grp:

                        def _uclient(
                            mut cio: FiberIo[], var path: String
                        ) raises:
                            with UnixStream.connect(cio, path).closing(
                                cio
                            ) as c:
                                var payload = StaticString("UNIX-ECHO-1234")
                                _ = c[].send_all(cio, payload)
                                c[].shutdown(cio, Int32(SHUT_WR))
                                var rep = Array[UInt8, 14](fill=UInt8(0))
                                c[].recv_exact(cio, Span(rep))
                                if rep[0] != UInt8(ord("U")) or rep[
                                    13
                                ] != UInt8(ord("4")):
                                    raise Error("Unix client echo mismatch")

                        grp[].spawn(io, sock_path.copy(), _uclient)
                        with l[].accept(io).closing(io) as s:
                            var buf = Array[UInt8, 14](fill=UInt8(0))
                            s[].recv_exact(io, buf.unsafe_ptr(), 14)
                            var eof_buf = Array[UInt8, 4](fill=UInt8(0))
                            var eof_n = s[].recv(io, Span(eof_buf))
                            if eof_n != 0:
                                raise Error("Unix half-close EOF expected")
                            total += s[].send_all(io, buf.unsafe_ptr(), 14)
                        grp[].join_all_raising(io)

                # 2. UnixStream.pair bidirectional echo
                var a, b = UnixStream.pair(io)
                with a^.closing(io) as sa:
                    with io.scope() as grp:

                        def _peer(mut cio: FiberIo[], var s: UnixStream) raises:
                            with s^.closing(cio) as sb:
                                _ = sb[].send_all(
                                    cio, StaticString("PAIR-PING")
                                )
                                var ack = Array[UInt8, 8](fill=UInt8(0))
                                sb[].recv_exact(cio, Span(ack))
                                if ack[0] != UInt8(ord("P")) or ack[7] != UInt8(
                                    ord("G")
                                ):
                                    raise Error("UnixStream.pair ack mismatch")

                        grp[].spawn(io, b^, _peer)
                        var req = Array[UInt8, 9](fill=UInt8(0))
                        sa[].recv_exact(io, Span(req))
                        if req[0] != UInt8(ord("P")) or req[8] != UInt8(
                            ord("G")
                        ):
                            raise Error("UnixStream.pair ping mismatch")
                        total += sa[].send_all(io, StaticString("PAIRPONG"))
                        grp[].join_all_raising(io)
                return total

            assert_equal(exec.run_fiber(_unix_body), 22)
            _ = exec^
            _ = shard^
        finally:
            _unlink_file(sock_path)


def test_wave2_net_dns_resolve_and_connect_host() raises:
    from perno.io.dns import connect_host, resolve_host
    from perno.sys.socket import AF_INET, AF_INET6

    # 1. SimProactor deterministic resolution (literals + "localhost")
    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var sim_exec = FiberExecutor(sim_shard)

    def _sim_dns_body(mut io: FiberIo[SimProactor]) raises -> Int:
        var r_lo = resolve_host(io, String("localhost"), UInt16(80))
        if (
            len(r_lo) != 2
            or r_lo[0] != SockAddr.loopback(80)
            or r_lo[1] != SockAddr.ipv6_loopback(80)
        ):
            raise Error("sim localhost resolve mismatch")
        var r_lo4 = resolve_host(
            io, String("localhost"), UInt16(80), Int32(AF_INET)
        )
        if len(r_lo4) != 1 or r_lo4[0] != SockAddr.loopback(80):
            raise Error("sim localhost IPv4 resolve mismatch")
        var r_lit4 = resolve_host(io, String("10.0.0.1"), UInt16(9000))
        if len(r_lit4) != 1 or String(r_lit4[0]) != "10.0.0.1:9000":
            raise Error("sim ipv4 literal mismatch")
        var r_lit6 = resolve_host(io, String("::1"), UInt16(9001))
        if len(r_lit6) != 1 or r_lit6[0] != SockAddr.ipv6_loopback(9001):
            raise Error("sim ipv6 literal mismatch")
        var noent = False
        try:
            _ = resolve_host(io, String("example.invalid"), UInt16(80))
        except err:
            noent = err == IoError.NOENT
        if not noent:
            raise Error("sim unknown host did not raise NOENT")
        return 1

    assert_equal(sim_exec.run_fiber(_sim_dns_body), 1)
    _ = sim_exec^
    _ = sim_shard^

    # 2. Live POSIX: literal fast path, off-reactor getaddrinfo("localhost"), and connect_host
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var shard = CoreShard(shard_id=UInt16(0))
        var exec = FiberExecutor(shard)

        def _live_dns_body(mut io: FiberIo[]) raises -> Int:
            # Literal IPv4 / IPv6 fast paths (zero getaddrinfo calls)
            var lit4 = resolve_host(io, String("127.0.0.1"), UInt16(443))
            if len(lit4) != 1 or lit4[0] != SockAddr.loopback(443):
                raise Error("literal IPv4 fast path mismatch")
            var lit6 = resolve_host(io, String("::1"), UInt16(443))
            if len(lit6) != 1 or lit6[0] != SockAddr.ipv6_loopback(443):
                raise Error("literal IPv6 fast path mismatch")
            var lit6_b = resolve_host(io, String("[2001:db8::1]"), UInt16(8443))
            if len(lit6_b) != 1 or String(lit6_b[0]) != "[2001:db8::1]:8443":
                raise Error("bracketed literal IPv6 fast path mismatch")

            # Family mismatch on literal raises NOENT
            var fam_mismatch = False
            try:
                _ = resolve_host(
                    io, String("127.0.0.1"), UInt16(80), Int32(AF_INET6)
                )
            except err:
                fam_mismatch = err == IoError.NOENT
            if not fam_mismatch:
                raise Error("literal family mismatch did not raise NOENT")

            # Off-reactor getaddrinfo("localhost", 80)
            var lo_addrs = resolve_host(io, String("localhost"), UInt16(80))
            if len(lo_addrs) == 0:
                raise Error("resolve_host(localhost) returned empty list")
            var saw_loopback = False
            for i in range(len(lo_addrs)):
                if lo_addrs[i].port() != UInt16(80):
                    raise Error("resolve_host(localhost) port mismatch")
                if lo_addrs[i] == SockAddr.loopback(80) or lo_addrs[
                    i
                ] == SockAddr.ipv6_loopback(80):
                    saw_loopback = True
            if not saw_loopback:
                raise Error("resolve_host(localhost) had no loopback address")

            # connect_host("localhost", port) against local TCP listener
            var got = 0
            with TcpListener.bind(io, SockAddr.loopback(0)).closing(io) as l:
                var port = l[].local_addr().port()
                with io.scope() as grp:

                    def _dns_client(mut cio: FiberIo[], var p: UInt16) raises:
                        with connect_host(cio, String("localhost"), p).closing(
                            cio
                        ) as c:
                            _ = c[].send_all(cio, StaticString("DNS-OK"))
                            var rep = Array[UInt8, 6](fill=UInt8(0))
                            c[].recv_exact(cio, Span(rep))
                            if rep[0] != UInt8(ord("D")) or rep[5] != UInt8(
                                ord("K")
                            ):
                                raise Error("connect_host reply mismatch")

                    grp[].spawn(io, port, _dns_client)
                    with l[].accept(io).closing(io) as s:
                        var buf = Array[UInt8, 6](fill=UInt8(0))
                        s[].recv_exact(io, Span(buf))
                        got = s[].send_all(io, Span(buf))
                    grp[].join_all_raising(io)

            # connect_host("::1", v6_port) against local IPv6 listener
            with TcpListener.bind(io, SockAddr.ipv6_loopback(0)).closing(
                io
            ) as l6:
                var p6 = l6[].local_addr().port()
                with io.scope() as grp:

                    def _dns_v6_client(
                        mut cio: FiberIo[], var p: UInt16
                    ) raises:
                        with connect_host(
                            cio, String("::1"), p, Int32(AF_INET6)
                        ).closing(cio) as c:
                            _ = c[].send_all(cio, StaticString("V6"))

                    grp[].spawn(io, p6, _dns_v6_client)
                    with l6[].accept(io).closing(io) as s6:
                        var b2 = Array[UInt8, 2](fill=UInt8(0))
                        s6[].recv_exact(io, Span(b2))
                        if b2[0] != UInt8(ord("V")) or b2[1] != UInt8(ord("6")):
                            raise Error("connect_host IPv6 mismatch")
                        got += 2
                    grp[].join_all_raising(io)

            return got

        assert_equal(exec.run_fiber(_live_dns_body), 8)
        _ = exec^
        _ = shard^


def test_wave2_stream_bufreader_read_line_and_until() raises:
    from perno.io.stream import BufReader, MemStream

    var io = EagerIo()
    # 1-byte short reads across 4-byte buffer & multi-byte UTF-8 boundaries.
    var r = BufReader(
        MemStream("h\u00e9llo \U0001f389\nsecond line\ntrailing", max_read=1),
        capacity=4,
    )
    var line = String()
    var n1 = r.read_line(io, line)
    assert_equal(line, "h\u00e9llo \U0001f389\n")
    assert_equal(n1, line.byte_length())

    line.resize(0)
    assert_equal(r.read_line(io, line), 12)
    assert_equal(line, "second line\n")

    line.resize(0)
    assert_equal(r.read_line(io, line), 8)
    assert_equal(line, "trailing")

    # EOF returns 0 and leaves `line` untouched.
    assert_equal(r.read_line(io, line), 0)
    assert_equal(line, "trailing")

    # Invalid UTF-8 starting with continuation byte 0x80 restores `out`.
    var bad_bytes: List[UInt8] = [UInt8(0x80), UInt8(0xFF), UInt8(ord("\n"))]
    var r_bad = BufReader(MemStream(bad_bytes^, max_read=1), capacity=4)
    var keep = String("prefix:")
    var got_inval = False
    try:
        _ = r_bad.read_line(io, keep)
    except err:
        got_inval = err == IoError.INVAL
    assert_true(got_inval)
    assert_equal(keep, "prefix:")

    # read_until across chunk boundaries with 1-byte short reads.
    var r_u = BufReader(MemStream(",ab,cdef,tail", max_read=1), capacity=3)
    var out = List[UInt8]()
    assert_equal(r_u.read_until(io, UInt8(ord(",")), out), 1)
    assert_equal(len(out), 1)
    assert_equal(out[0], UInt8(ord(",")))

    out.clear()
    assert_equal(r_u.read_until(io, UInt8(ord(",")), out), 3)
    assert_equal(StringSpan(unsafe_from_utf8=Span(out)), "ab,")

    out.clear()
    assert_equal(r_u.read_until(io, UInt8(ord(",")), out), 5)
    assert_equal(StringSpan(unsafe_from_utf8=Span(out)), "cdef,")

    # Missing delimiter before EOF appends remaining bytes.
    out.clear()
    assert_equal(r_u.read_until(io, UInt8(ord(",")), out), 4)
    assert_equal(StringSpan(unsafe_from_utf8=Span(out)), "tail")
    assert_equal(r_u.read_until(io, UInt8(ord(",")), out), 0)

    var inner = r_u^.into_inner()
    assert_equal(inner.remaining(), 0)
    assert_true(inner.read_calls >= 13)


def test_wave2_stream_bufreader_fill_buf_consume_and_compaction() raises:
    from perno.io.stream import AsyncBufRead, BufReader, MemStream

    def _drain_via_trait[
        R: AsyncBufRead, I: Io
    ](mut reader: R, mut io: I, mut dst: List[UInt8]) raises IoError -> Int:
        var total = 0
        while True:
            var view = reader.fill_buf(io)
            var n = len(view)
            if n == 0:
                break
            var step = 2 if n > 2 else n
            dst.extend(view.unsafe_subspan(offset=0, length=step))
            reader.consume(step)
            total += step
        return total

    var io = EagerIo()
    var r = BufReader(MemStream("abcdefghijkl", max_read=5), capacity=6)

    # First fill_buf pulls 5 bytes; repeated fill_buf does not hit inner again.
    var v1 = r.fill_buf(io)
    assert_equal(len(v1), 5)
    assert_equal(StringSpan(unsafe_from_utf8=v1), "abcde")
    assert_equal(r.get_ref().read_calls, 1)

    r.consume(0)
    r.consume(-3)
    var v2 = r.fill_buf(io)
    assert_equal(len(v2), 5)
    assert_equal(r.get_ref().read_calls, 1)

    r.consume(3)
    assert_equal(r.buffered(), 2)
    var v3 = r.fill_buf(io)
    assert_equal(StringSpan(unsafe_from_utf8=v3), "de")
    assert_equal(r.get_ref().read_calls, 1)

    # Drain remainder via generic AsyncBufRead helper.
    var collected = List[UInt8]()
    var drained = _drain_via_trait(r, io, collected)
    assert_equal(drained, 9)
    assert_equal(StringSpan(unsafe_from_utf8=Span(collected)), "defghijkl")

    # fill_more compacts only when free tail is exhausted, raises NO_BUFS if full.
    var r2 = BufReader(MemStream("0123456789", max_read=4), capacity=6)
    assert_equal(r2.fill_more(io), 4)  # [0, 4) = "0123"
    r2.consume(3)  # [3, 4) = "3"
    assert_equal(r2.fill_more(io), 2)  # [3, 6) = "345" (fills tail, no compact)
    assert_equal(StringSpan(unsafe_from_utf8=r2.buffer()), "345")
    assert_equal(r2.fill_more(io), 3)  # compacts "345" -> [0, 3), reads "678"
    assert_equal(StringSpan(unsafe_from_utf8=r2.buffer()), "345678")
    assert_equal(r2.buffered(), 6)

    var got_nobufs = False
    try:
        _ = r2.fill_more(io)
    except err:
        got_nobufs = err == IoError.NO_BUFS
    assert_true(got_nobufs)

    # Large read with empty buffer bypasses internal buffer directly.
    var r3 = BufReader(MemStream("0123456789"), capacity=4)
    var big = Array[UInt8, 8](fill=UInt8(0))
    assert_equal(r3.read(io, Span(big)), 8)
    assert_equal(r3.buffered(), 0)
    assert_equal(r3.get_ref().read_calls, 1)
    assert_equal(StringSpan(unsafe_from_utf8=Span(big)), "01234567")


def test_wave2_stream_bufwriter_coalescing_and_short_writes() raises:
    from perno.io.stream import BufWriter, MemStream, write_all

    var io = EagerIo()
    var w = BufWriter(MemStream("", max_write=3), capacity=16)

    # Small writes coalesce in buffer with 0 inner writes.
    assert_equal(w.write(io, StaticString("aaa").as_bytes()), 3)
    assert_equal(w.write(io, StaticString("bbb").as_bytes()), 3)
    assert_equal(w.write(io, StaticString("ccc").as_bytes()), 3)
    assert_equal(w.write(io, StaticString("ddd").as_bytes()), 3)
    assert_equal(w.buffered(), 12)
    assert_equal(w.get_ref().write_calls, 0)

    # 6 more bytes exceed 16-byte capacity: flushes 12 via 4x3 short writes, buffers 6.
    assert_equal(w.write(io, StaticString("eeeeee").as_bytes()), 6)
    assert_equal(w.get_ref().write_calls, 4)
    assert_equal(w.buffered(), 6)
    assert_equal(
        StringSpan(unsafe_from_utf8=w.get_ref().output_span()), "aaabbbcccddd"
    )

    # Write >= capacity flushes pending 6 (2x3) then bypasses directly (short write 3).
    var big_s = StaticString("0123456789ABCDEFGHIJ")
    var n_bypass = w.write(io, big_s.as_bytes())
    assert_equal(n_bypass, 3)
    assert_equal(w.buffered(), 0)
    assert_equal(w.get_ref().write_calls, 7)

    # Finish writing remaining 17 bytes via write_all + explicit flush.
    write_all(w, io, big_s.as_bytes().unsafe_subspan(offset=3, length=17))
    w.flush(io)
    assert_equal(w.buffered(), 0)
    assert_equal(w.get_ref().flush_calls, 1)

    # Buffer tail, verify into_inner(io) flushes before unwrapping.
    assert_equal(w.write(io, StaticString("!END").as_bytes()), 4)
    assert_equal(w.buffered(), 4)
    var inner = w^.into_inner(io)
    assert_equal(inner.flush_calls, 2)
    assert_equal(
        StringSpan(unsafe_from_utf8=inner.output_span()),
        "aaabbbcccdddeeeeee0123456789ABCDEFGHIJ!END",
    )

    # shutdown_write flushes pending bytes and closes inner write half.
    var w2 = BufWriter(MemStream("", max_write=2), capacity=8)
    assert_equal(w2.write(io, StaticString("bye").as_bytes()), 3)
    w2.shutdown_write(io)
    assert_equal(w2.buffered(), 0)
    assert_true(w2.get_ref().write_shut)
    assert_equal(StringSpan(unsafe_from_utf8=w2.get_ref().output_span()), "bye")
    var got_pipe = False
    try:
        _ = w2.write(io, StaticString("01234567").as_bytes())
    except err:
        got_pipe = err == IoError.PIPE
    assert_true(got_pipe)


def test_wave2_stream_read_exact_and_write_all() raises:
    from perno.io.stream import MemStream, read_exact, write_all

    var io = EagerIo()
    var ms = MemStream("abcdefghij", max_read=2, max_write=2)
    var buf = Array[UInt8, 10](fill=UInt8(0))
    read_exact(ms, io, Span(buf))
    assert_equal(StringSpan(unsafe_from_utf8=Span(buf)), "abcdefghij")
    assert_equal(ms.read_calls, 5)

    # Short stream before filling buffer raises EOF.
    var ms_short = MemStream("abc", max_read=2)
    var got_eof = False
    try:
        read_exact(ms_short, io, Span(buf))
    except err:
        got_eof = err == IoError.EOF
    assert_true(got_eof)

    # write_all loops over short writes until complete.
    write_all(ms, io, StaticString("0123456789").as_bytes())
    assert_equal(ms.write_calls, 5)
    assert_equal(StringSpan(unsafe_from_utf8=ms.output_span()), "0123456789")


def test_wave2_stream_zero_alloc_steady_state() raises:
    from std.ffi import OwnedDLHandle
    from std.os import getenv
    from std.sys._assembly import inlined_assembly
    from perno.io.stream import (
        BufReader,
        BufWriter,
        MemStream,
        read_exact,
        write_all,
    )

    var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
    var preload_set = (
        getenv("DYLD_INSERT_LIBRARIES", "").byte_length() > 0
        or getenv("LD_PRELOAD", "").byte_length() > 0
    )

    var io = EagerIo()
    var reader = BufReader(
        MemStream("alpha\nbeta,gamma\ndelta\n", max_read=3), capacity=8
    )
    var writer = BufWriter(
        MemStream("", max_write=3, output_capacity=256), capacity=16
    )
    var line = String(capacity_bytes=128)
    var rec = List[UInt8](capacity=128)
    var tmp = Array[UInt8, 8](fill=UInt8(0))
    var payload = StaticString("0123456789abcdef").as_bytes()

    def _run_steady() raises {
        mut io, mut reader, mut writer, mut line, mut rec, mut tmp, imm payload
    }:
        for _ in range(50):
            line.resize(0)
            assert_equal(reader.read_line(io, line), 6)
            assert_equal(line, "alpha\n")

            rec.clear()
            assert_equal(reader.read_until(io, UInt8(ord(",")), rec), 5)

            var v = reader.fill_buf(io)
            assert_true(len(v) > 0)
            reader.consume(len(v))
            while reader.fill_more(io) > 0:
                reader.consume(reader.buffered())
            reader.get_ref().rewind()

            read_exact(reader, io, Span(tmp))
            while reader.read(io, Span(tmp)) > 0:
                pass
            reader.get_ref().rewind()

            _ = writer.write(io, payload.unsafe_subspan(offset=0, length=5))
            _ = writer.write(io, payload.unsafe_subspan(offset=5, length=5))
            write_all(writer, io, payload)
            writer.flush(io)
            assert_equal(len(writer.get_ref().output), 26)
            writer.get_ref().rewind()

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
                spy_active, "PERNO_REQUIRE_ALLOC_SPY=1 but alloc_spy missing"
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
            reset_fn()
            var probe = List[Int](capacity=16)
            probe.append(1)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](probe.unsafe_ptr())
            assert_true(count_fn() > UInt64(0))
            _ = probe^
            reset_fn()
            _run_steady()
            assert_equal(count_fn(), UInt64(0))
            return

    _run_steady()


from perno.io.stream import BufReader, BufWriter
from perno.io.tcp import (
    ClosingTcpListener,
    ClosingTcpStream,
    OwnedReadHalf,
    OwnedWriteHalf,
)
from perno.io.traits import Deadline, IdleEntry, IdleTracker


def test_wave2_tcp_into_split_concurrent_fibers_and_reunite() raises:
    """Wave 2 (`13.4`): `TcpStream.into_split()` enables concurrent reader +
    writer fibers with refcounted close, `BufReader`/`BufWriter` over halves,
    and `reunite()` back into `TcpStream` (plus mismatch detection)."""
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(mut io: FiberIo[SimProactor]) raises -> Int:
        var bytes_ok = 0
        with ClosingTcpListener.bind(io, SockAddr.localhost(0)) as listener:
            var laddr = listener.local_addr()
            with io.scope() as grp:

                def _peer(
                    mut pio: FiberIo[SimProactor], var target: SockAddr
                ) raises:
                    var conn = TcpStream.connect(pio, target)
                    var rd, wr = conn^.into_split()
                    if not rd.is_peer_of(wr):
                        raise Error("split halves should be peers")

                    # Full-duplex concurrent read + write fibers on ONE socket!
                    var rx_ok = False
                    with pio.scope() as inner:

                        def _writer_task(
                            mut wio: FiberIo[SimProactor],
                            var w: OwnedWriteHalf,
                        ) raises:
                            with w^.closing(wio) as wh:
                                _ = wh[].send_all(wio, "PING-1\nPING-2\n")
                                wh[].shutdown_write(wio)

                        def _reader_task(
                            mut rio: FiberIo[SimProactor],
                            var r: OwnedReadHalf,
                        ) raises {mut rx_ok}:
                            with r^.closing(rio) as rh:
                                var buf = Array[UInt8, 12](fill=UInt8(0))
                                rh[].recv_exact(rio, Span(buf))
                                if buf[0] == UInt8(ord("P")) and buf[
                                    11
                                ] == UInt8(ord("\n")):
                                    rx_ok = True

                        inner[].spawn(pio, wr^, _writer_task)
                        inner[].spawn(pio, rd^, _reader_task)
                    if not rx_ok:
                        raise Error("concurrent reader half missed reply")

                grp[].spawn(io, laddr^, _peer)

                # Server side: split, read via BufReader[OwnedReadHalf], write via OwnedWriteHalf, then reunite!
                var srv = listener.accept(io)
                var s_rd, s_wr = srv^.into_split()

                var br = BufReader(s_rd^, capacity=16)
                var line1 = String()
                var line2 = String()
                var n1 = br.read_line(io, line1)
                var n2 = br.read_line(io, line2)
                if line1 != "PING-1\n" or line2 != "PING-2\n":
                    raise Error(t"split BufReader mismatch: {line1} / {line2}")
                bytes_ok = n1 + n2
                _ = s_wr.send_all(io, "PONG-1\nPONG\n")

                var s_rd_back = br^.into_inner()
                var reunited = s_rd_back^.reunite(s_wr^)
                reunited^.close(io)
                grp[].join_all_raising(io)

            # Verify mismatched reunite() raises IoError.INVAL without leaking FDs
            var laddr2 = listener.local_addr()
            with io.scope() as grp2:

                def _c2(
                    mut cio: FiberIo[SimProactor], var target: SockAddr
                ) raises:
                    with ClosingTcpStream.connect(cio, target) as c1:
                        with ClosingTcpStream.connect(cio, target) as c2:
                            _ = c1.fd()
                            _ = c2.fd()
                            cio.yield_now()

                grp2[].spawn(io, laddr2^, _c2)
                var a = listener.accept(io)
                var b = listener.accept(io)
                var a_rd, a_wr = a^.into_split()
                var b_rd, b_wr = b^.into_split()
                var saw_inval = False
                try:
                    var bad = a_rd^.reunite(b_wr^)
                    bad^.close(io)
                except err:
                    saw_inval = err == IoError.INVAL
                a_wr^.close(io)
                b_rd^.close(io)
                if not saw_inval:
                    raise Error("mismatched reunite must raise IoError.INVAL")
                grp2[].join_all_raising(io)
        return bytes_ok

    assert_equal(exec.run_fiber(_body), 14)
    shard.proactor_ref().assert_invariants(strict_fds=True)
    _ = exec^
    _ = shard^


def test_wave2_tcp_stream_bufreader_bufwriter_and_linear_handles() raises:
    """Wave 2 (`2.1`, `11.4`): `TcpStream` conforms to `AsyncRead`/`AsyncWrite`,
    composes with `BufReader`/`BufWriter`, and linear `ClosingTcpListener` /
    `ClosingTcpStream` expose `[]`-free `ListenerHandle`/`StreamHandle` views.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(mut io: FiberIo[SimProactor]) raises -> Int:
        var total = 0
        # 1. Explicit linear `.close()` consumption on ClosingTcpListener / ClosingTcpStream
        var lin_l = ClosingTcpListener.bind(io, SockAddr.localhost(0))
        var lin_port = lin_l.listener.addr.port()
        lin_l^.close()
        if lin_port == 0:
            raise Error("ClosingTcpListener bound port == 0")

        # 2. `[]`-free `ListenerHandle` & `StreamHandle` + `BufReader[TcpStream]` / `BufWriter[TcpStream]`
        with ClosingTcpListener.bind(io, SockAddr.localhost(0)) as listener:
            var addr = listener.local_addr()
            with io.scope() as grp:

                def _cli(
                    mut cio: FiberIo[SimProactor], var target: SockAddr
                ) raises:
                    var s = TcpStream.connect(cio, target)
                    var bw = BufWriter(s^, capacity=64)
                    _ = bw.write(cio, StaticString("hello ").as_bytes())
                    _ = bw.write(cio, StaticString("world\n").as_bytes())
                    _ = bw.write(cio, StaticString("second-line\n").as_bytes())
                    var s_back = bw^.into_inner(cio)
                    s_back.shutdown_write(cio)
                    var ack = Array[UInt8, 2](fill=UInt8(0))
                    s_back.recv_exact(cio, Span(ack))
                    s_back^.close(cio)
                    if ack[0] != UInt8(ord("O")) or ack[1] != UInt8(ord("K")):
                        raise Error("BufWriter[TcpStream] ack mismatch")

                grp[].spawn(io, addr^, _cli)

                var srv = listener.accept(io)
                var br = BufReader(srv^, capacity=16)
                var l1 = String()
                var l2 = String()
                total += br.read_line(io, l1)
                total += br.read_line(io, l2)
                if l1 != "hello world\n" or l2 != "second-line\n":
                    raise Error(t"BufReader[TcpStream] mismatch: {l1} {l2}")
                var srv_back = br^.into_inner()
                with srv_back^.closing(io) as sh:
                    # `[]`-free forwarding method on StreamHandle!
                    _ = sh.send_all(io, "OK")
                grp[].join_all_raising(io)
        return total

    assert_equal(exec.run_fiber(_body), 24)
    shard.proactor_ref().assert_invariants(strict_fds=True)
    _ = exec^
    _ = shard^


def _idle_evict_counter_cb(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
):
    var counter = ctx.unsafe_bitcast[Int]()
    counter[] += 1


def test_wave2_deadline_io_and_idle_tracker() raises:
    """Wave 2 (`13.7`): Absolute `Deadline` (`recv_until`/`recv_exact_until`/
    `send_all_until`) bounds Slowloris trickle streams, and intrusive O(1)
    `IdleTracker` evicts stale entries with a single `TimingWheel` timer."""
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(mut io: FiberIo[SimProactor]) raises -> Int:
        var checks = 0

        # 1. Absolute Deadline bounds Slowloris trickle sender (1 byte every 30ms
        #    against a 50ms total deadline -> MUST time out before 4 bytes arrive!)
        with ClosingTcpListener.bind(io, SockAddr.localhost(0)) as listener:
            var addr = listener.local_addr()
            with io.scope() as grp:

                def _slowloris(
                    mut cio: FiberIo[SimProactor], var target: SockAddr
                ) raises:
                    with ClosingTcpStream.connect(cio, target) as cli:
                        var b = Array[UInt8, 1](fill=UInt8(ord("X")))
                        for _ in range(4):
                            try:
                                _ = cli.send_all(cio, Span(b))
                            except:
                                return
                            cio.sleep(Duration.ms(30))

                grp[].spawn(io, addr^, _slowloris)
                with listener.accept(io).closing(io) as srv:
                    var dl = Deadline.after(io, Duration.ms(50))
                    var rx = Array[UInt8, 4](fill=UInt8(0))
                    var timed_out = False
                    try:
                        srv.recv_exact_until(io, Span(rx), dl)
                    except err:
                        timed_out = err == IoError.TIMED_OUT
                    if not timed_out:
                        raise Error("recv_exact_until failed to stop Slowloris")
                    checks += 1

                    # Already-expired deadline raises TIMED_OUT immediately (0 I/O)
                    var expired_send = False
                    try:
                        _ = srv.send_all_until(io, "nope", dl)
                    except err:
                        expired_send = err == IoError.TIMED_OUT
                    if not expired_send:
                        raise Error(
                            "expired send_all_until did not raise TIMED_OUT"
                        )
                    checks += 1
                grp[].join_all_raising(io)

        # 2. Intrusive O(1) IdleTracker: single shared TimingWheel timer + LRU touch
        var tracker = IdleTracker(Duration.ms(50))
        var stop_a = StopSource()
        var stop_b = StopSource()
        var cb_hits = 0
        var e_a = IdleEntry(stop_a)
        var e_b = IdleEntry(
            _idle_evict_counter_cb,
            Pointer(to=cb_hits)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        e_b.stop_source = Optional(
            Pointer(to=stop_b).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        tracker.register(e_a, io)
        tracker.register(e_b, io)
        if tracker.active_count() != 2 or not tracker.is_timer_armed():
            raise Error("IdleTracker did not register both entries & arm timer")

        # After 30ms, touch e_a (moving it to MRU tail); e_b remains stale at LRU head
        io.sleep(Duration.ms(30))
        e_a.touch(io)

        # After another 30ms (60ms total): e_b (idle 60ms >= 50ms) MUST be evicted,
        # while e_a (idle 30ms < 50ms) MUST remain alive!
        io.sleep(Duration.ms(30))
        if not e_b.is_expired() or not stop_b.stop_requested() or cb_hits != 1:
            raise Error("IdleTracker did not evict stale entry e_b")
        if e_a.is_expired() or stop_a.stop_requested():
            raise Error("IdleTracker prematurely evicted touched entry e_a")
        if tracker.active_count() != 1 or tracker.evicted_count() != 1:
            raise Error("IdleTracker counts mismatch after first eviction")
        checks += 1

        # After another 35ms (e_a idle 65ms >= 50ms): single re-armed timer evicts e_a!
        io.sleep(Duration.ms(35))
        if not e_a.is_expired() or not stop_a.stop_requested():
            raise Error("IdleTracker did not re-arm and evict e_a")
        if tracker.active_count() != 0 or tracker.evicted_count() != 2:
            raise Error("IdleTracker counts mismatch after second eviction")
        checks += 1

        _ = e_a
        _ = e_b
        _ = stop_a
        _ = stop_b
        _ = tracker
        return checks

    assert_equal(exec.run_fiber(_body), 4)
    shard.proactor_ref().assert_invariants(strict_fds=True)
    _ = exec^
    _ = shard^


from perno.io.process import AsyncPipe, Command, ExitStatus, Stdio
from perno.io.udp import (
    RecvFromSender,
    RecvFromTimeoutSender,
    SendToSender,
    UdpSocket,
)


def test_wave3_udp_proactor_timeout_stop_connected_and_options() raises:
    """Gap 2.2: Event-driven proactor UDP (`recv_from`/`send_to`), `recv_from_timeout`,
    `recv_from_stoppable`, connected UDP, socket options, and Layer-0 `ComposableSender`s.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var shard = CoreShard(shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    var proactor_ptr = shard.proactor_ptr()

    with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as srv:
        var srv_addr = srv[].local_addr()
        # Verify broadcast + multicast socket options succeed cleanly
        srv[].set_broadcast(True)
        srv[].set_broadcast(False)
        srv[].set_multicast_loop_v4(True)
        srv[].set_multicast_ttl_v4(UInt8(1))

        with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as cli:
            var cli_addr = cli[].local_addr()

            # 1. Event-driven send_to / recv_from round-trip
            var sent = cli[].send_to(
                pio, StaticString("proactor-udp!"), srv_addr
            )
            assert_equal(sent, 13)
            var rx = Array[UInt8, 32](fill=UInt8(0))
            var got = srv[].recv_from(pio, Span(rx))
            assert_equal(got[0], 13)
            assert_equal(got[1].port(), cli_addr.port())
            assert_equal(rx[0], UInt8(ord("p")))
            assert_equal(rx[12], UInt8(ord("!")))

            # 2. recv_from_timeout triggers TIMED_OUT when no datagram arrives
            var timed_out = False
            try:
                _ = srv[].recv_from_timeout(pio, Span(rx), Duration.ms(15))
            except err:
                timed_out = err == IoError.TIMED_OUT
            assert_true(timed_out)

            # 3. recv_from_stoppable with pre-stopped StopToken -> STOPPED
            var ss = StopSource()
            _ = ss.request_stop(pio.worker())
            var stopped = False
            try:
                _ = srv[].recv_from_stoppable(pio, Span(rx), ss.token())
            except err:
                stopped = err == IoError.STOPPED
            assert_true(stopped)
            _ = ss

            # 4. Layer-0 ComposableSender (`| then(...)`) for SendToSender & RecvFromTimeoutSender
            var tx_l0: Array[UInt8, 4] = [
                UInt8(ord("L")),
                UInt8(ord("0")),
                UInt8(ord("U")),
                UInt8(ord("D")),
            ]
            var rx_l0 = Array[UInt8, 16](fill=UInt8(0))

            def _double_n(n: Int) -> Int:
                return n * 2

            def _extract_len(res: Tuple[Int, SockAddr]) -> Int:
                return res[0]

            var s_l0 = pio.async_op(
                cli[].send_to_sender(
                    proactor_ptr,
                    tx_l0.unsafe_ptr()
                    .unsafe_mut_cast[False]()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                    4,
                    srv_addr,
                )
                | then(_double_n)
            )
            assert_equal(s_l0, 8)
            var r_l0 = pio.async_op(
                srv[].recv_from_timeout_sender(
                    proactor_ptr,
                    rx_l0.unsafe_ptr().unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    16,
                    Duration.secs(1),
                )
                | then(_extract_len)
            )
            assert_equal(r_l0, 4)
            assert_equal(rx_l0[0], UInt8(ord("L")))
            assert_equal(rx_l0[3], UInt8(ord("D")))
            _ = tx_l0
            _ = rx_l0

            # 5. Connected UDP: connect -> send -> recv + peer_addr
            cli[].connect(pio, srv_addr)
            assert_equal(cli[].peer_addr(pio).port(), srv_addr.port())
            assert_equal(cli[].send(pio, StaticString("connected")), 9)
            var rx_c = Array[UInt8, 16](fill=UInt8(0))
            var got_c = srv[].recv_from(pio, Span(rx_c))
            assert_equal(got_c[0], 9)
            assert_equal(rx_c[0], UInt8(ord("c")))
            assert_equal(rx_c[8], UInt8(ord("d")))

    _ = pio
    _ = shard^


def test_wave3_async_pipe_and_subprocess_command() raises:
    """Gap 2.7: Proactor-backed `AsyncPipe` (`AsyncRead`/`AsyncWrite` + `BufReader`),
    `Command` `/bin/echo`, `/bin/cat` stdin->stdout piping, and `wait_stoppable` kill-on-cancel.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var shard = CoreShard(shard_id=UInt16(0))
    var pio = ProactorIo(shard)

    # 1. Standalone AsyncPipe.pair + write_all + read_to_end
    var r_pipe, w_pipe = AsyncPipe.pair(pio)
    with r_pipe^.closing(pio) as rp:
        with w_pipe^.closing(pio) as wp:
            wp[].write_all(pio, StaticString("line-one\nline-two\n"))
            wp[].close(pio)
        var collected = List[UInt8]()
        var n_read = rp[].read_to_end(pio, collected)
        assert_equal(n_read, 18)
        assert_equal(collected[0], UInt8(ord("l")))
        assert_equal(collected[8], UInt8(ord("\n")))

    # 2. Command("/bin/echo") -> output()
    var out = Command("/bin/echo").with_arg("hello-perno-wave3").output(pio)
    assert_true(out.status.success())
    assert_equal(out.status.code().value(), Int32(0))
    assert_equal(out.stdout_string(), String("hello-perno-wave3\n"))

    # 3. Command("/bin/cat") with piped stdin -> stdout streaming
    var cat_cmd = Command("/bin/cat")
    cat_cmd.stdin(Stdio.PIPED)
    cat_cmd.stdout(Stdio.PIPED)
    cat_cmd.stderr(Stdio.NULL)
    var child = cat_cmd.spawn(pio)
    if case .some(var c_in) = child.take_stdin():
        c_in.write_all(pio, StaticString("streamed-through-cat\n"))
        c_in.close(pio)
    var cat_out = child.wait_with_output(pio)
    assert_true(cat_out.status.success())
    assert_equal(cat_out.stdout_string(), String("streamed-through-cat\n"))

    # 4. StopToken kill-on-cancel on long-running `/bin/sleep 30` (zero zombies)
    var sleep_cmd = Command("/bin/sleep")
    sleep_cmd.arg("30")
    sleep_cmd.stdin(Stdio.NULL)
    sleep_cmd.stdout(Stdio.NULL)
    sleep_cmd.stderr(Stdio.NULL)
    var sleeper = sleep_cmd.spawn(pio)
    var ss = StopSource()
    _ = ss.request_stop(pio.worker())
    var was_stopped = False
    try:
        _ = sleeper.wait_stoppable(pio, ss.token())
    except err:
        was_stopped = err == IoError.STOPPED
    assert_true(was_stopped)
    # Child was killed and reaped (try_wait returns cached ExitStatus immediately)
    assert_true(Bool(sleeper.try_wait()))
    _ = ss
    _ = pio
    _ = shard^


def test_p0_5b_recv_buffered_timeout_delivers_concurrent_data() raises:
    """P0-5b: `RecvBufferedTimeoutOp._try_complete` must deliver valid `io_res > 0`
    payloads (returning `BufLease` without leaking or dropping bytes) even when a
    timeout or `StopToken` fires concurrently with data arrival, and report
    `TIMED_OUT` / `STOPPED` only when the I/O was canceled (`IoError.CANCELED`).
    """
    var cfg = ProactorConfig(
        seed=UInt64(0x5B01),
        sim_faults=SimFaultConfig(
            min_delay_ns=UInt64(10_000_000),
            max_delay_ns=UInt64(10_000_000),
            cancel_race_pct=100,
        ),
    )
    var shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    var exec = FiberExecutor(shard)
    var sim = shard.proactor_ptr()

    def _body(mut io: FiberIo[SimProactor]) raises {imm sim} -> Int:
        var pair = sim[].create_socket_pair()
        var fd_a = pair[0]
        var fd_b = pair[1]

        # 1. Concurrent timeout (1ms) + data arrival (10ms delay, cancel_race_pct=100):
        #    Timer fires at 1ms, sets timed_out=True, calls submit_cancel, and SimProactor
        #    races the completion with the 10-byte payload. Must deliver BufLease, NOT TIMED_OUT!
        var payload1 = StaticString("hello-race")
        sim[].push_rx_bytes(fd_b, payload1.unsafe_ptr(), payload1.byte_length())
        var lease1 = io.async_op(
            RecvBufferedTimeoutSender(io.proactor_ptr()[], fd_b, Duration.ms(1))
        )
        var got1 = lease1.len
        var ok1 = got1 == 10
        if ok1:
            var sp1 = lease1.as_span()
            var p1 = payload1.as_bytes()
            for i in range(10):
                if sp1[i] != p1[i]:
                    ok1 = False
                    break
        lease1^.release(io)
        if not ok1:
            sim[].close_fd(fd_a)
            sim[].close_fd(fd_b)
            raise Error(
                t"concurrent timeout+data payload mismatch (got1={got1})"
            )

        # 2. Concurrent StopToken (1ms) + data arrival (10ms delay, cancel_race_pct=100):
        #    Must deliver BufLease containing all 10 bytes, NOT drop bytes and report STOPPED!
        var payload2 = StaticString("stop-race!")
        sim[].push_rx_bytes(fd_b, payload2.unsafe_ptr(), payload2.byte_length())
        var ss_race = StopSource()
        var tok_race = ss_race.token()
        var ss_race_ptr = Pointer(to=ss_race).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp_race = IoGroup.for_io(io)

        def _stop_after_1ms(
            mut cio: FiberIo[SimProactor],
            var sp: MutPointer[StopSource, MutUnsafeUntrackedOrigin],
        ) raises:
            cio.sleep(Duration.ms(1))
            _ = sp[].request_stop(cio.worker())

        grp_race.spawn(io, ss_race_ptr, _stop_after_1ms)
        var lease2 = io.async_op(
            WithStopToken(
                RecvBufferedTimeoutSender(
                    io.proactor_ptr()[], fd_b, Duration.ms(50)
                ),
                tok_race,
            )
        )
        var got2 = lease2.len
        var ok2 = got2 == 10
        if ok2:
            var sp2 = lease2.as_span()
            var p2 = payload2.as_bytes()
            for i in range(10):
                if sp2[i] != p2[i]:
                    ok2 = False
                    break
        lease2^.release(io)
        grp_race^.wait_all_raising(io)
        _ = ss_race
        if not ok2:
            sim[].close_fd(fd_a)
            sim[].close_fd(fd_b)
            raise Error(t"concurrent stop+data payload mismatch (got2={got2})")

        # 3. True timeout (idle socket, no data arrives): must report IoError.TIMED_OUT
        var saw_tmo = False
        try:
            var l_tmo = io.async_op(
                RecvBufferedTimeoutSender(
                    io.proactor_ptr()[], fd_b, Duration.ms(1)
                )
            )
            l_tmo^.release(io)
        except err:
            saw_tmo = err == IoError.TIMED_OUT
        if not saw_tmo:
            sim[].close_fd(fd_a)
            sim[].close_fd(fd_b)
            raise Error("expected IoError.TIMED_OUT on idle buffered recv")

        # 4. True StopToken cancel (idle socket, no data arrives): must report IoError.STOPPED
        var ss_idle = StopSource()
        var tok_idle = ss_idle.token()
        var ss_idle_ptr = Pointer(to=ss_idle).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp_idle = IoGroup.for_io(io)
        grp_idle.spawn(io, ss_idle_ptr, _stop_after_1ms)
        var saw_stop = False
        try:
            var l_stop = io.async_op(
                WithStopToken(
                    RecvBufferedTimeoutSender(
                        io.proactor_ptr()[], fd_b, Duration.ms(50)
                    ),
                    tok_idle,
                )
            )
            l_stop^.release(io)
        except err:
            saw_stop = err == IoError.STOPPED
        grp_idle^.wait_all_raising(io)
        _ = ss_idle
        if not saw_stop:
            sim[].close_fd(fd_a)
            sim[].close_fd(fd_b)
            raise Error("expected IoError.STOPPED on idle buffered recv stop")

        # 5. Peer close -> EOF (even if timeout fires concurrently with 10ms EOF CQE)
        sim[].close_fd(fd_a)
        var saw_eof = False
        try:
            var l_eof = io.async_op(
                RecvBufferedTimeoutSender(
                    io.proactor_ptr()[], fd_b, Duration.ms(1)
                )
            )
            l_eof^.release(io)
        except err:
            saw_eof = err == IoError.EOF
        sim[].close_fd(fd_b)
        if not saw_eof:
            raise Error("expected IoError.EOF on peer close")

        return got1 + got2

    assert_equal(exec.run_fiber(_body), 20)
    assert_true(sim[].verify_zero_leaks())
    sim[].assert_invariants(strict_fds=True)
    _ = exec^
    _ = shard^


def test_p1_6a_layer0_tcp_senders_deliver_set_stopped_on_stop_token() raises:
    """P1-6a: `AcceptOp`, `ConnectOp`, `RecvOp`, `SendOp`, and `RecvBufferedOp`
    must deliver `set_stopped` (`IoError.STOPPED`) when canceled via an in-flight
    `StopToken`, and `RecvBufferedOp` must not drop valid `res > 0` data."""
    var cfg = ProactorConfig(
        seed=UInt64(0x6A01),
        sim_faults=SimFaultConfig(
            min_delay_ns=UInt64(5_000_000),
            max_delay_ns=UInt64(5_000_000),
        ),
    )
    var shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    var exec = FiberExecutor(shard)
    var sim = shard.proactor_ptr()

    def _stop_after_1ms(
        mut cio: FiberIo[SimProactor],
        var sp: MutPointer[StopSource, MutUnsafeUntrackedOrigin],
    ) raises:
        cio.sleep(Duration.ms(1))
        _ = sp[].request_stop(cio.worker())

    def _body(mut io: FiberIo[SimProactor]) raises {imm sim} -> Int:
        var checked = 0

        # 1. AcceptSender canceled in-flight -> IoError.STOPPED
        var lfd = sim[].virtual_tcp_bind(UInt16(0))
        var ss1 = StopSource()
        var tok1 = ss1.token()
        var ss1_p = Pointer(to=ss1).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var g1 = IoGroup.for_io(io)
        g1.spawn(io, ss1_p, _stop_after_1ms)
        var got_stop1 = False
        try:
            _ = io.async_op(
                WithStopToken(
                    AcceptSender[SimProactor](io.proactor_ptr(), lfd),
                    tok1,
                )
            )
        except err:
            got_stop1 = err == IoError.STOPPED
        g1^.wait_all_raising(io)
        sim[].close_fd(lfd)
        _ = ss1
        assert_true(got_stop1, "AcceptOp did not deliver set_stopped")
        checked += 1

        # 2. ConnectSender canceled in-flight -> IoError.STOPPED
        var pair_c = sim[].create_socket_pair()
        var c_addr = SockAddr.loopback(UInt16(9999))
        var ss2 = StopSource()
        var tok2 = ss2.token()
        var ss2_p = Pointer(to=ss2).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var g2 = IoGroup.for_io(io)
        g2.spawn(io, ss2_p, _stop_after_1ms)
        var got_stop2 = False
        try:
            _ = io.async_op(
                WithStopToken(
                    ConnectSender[SimProactor](
                        io.proactor_ptr(), pair_c[0], c_addr
                    ),
                    tok2,
                )
            )
        except err:
            got_stop2 = err == IoError.STOPPED
        g2^.wait_all_raising(io)
        sim[].close_fd(pair_c[0])
        sim[].close_fd(pair_c[1])
        _ = ss2
        assert_true(got_stop2, "ConnectOp did not deliver set_stopped")
        checked += 1

        # 3. RecvSender canceled in-flight -> IoError.STOPPED
        var pair = sim[].create_socket_pair()
        var fd_a = pair[0]
        var fd_b = pair[1]
        var rx_buf = Array[UInt8, 16](fill=UInt8(0))
        var ss3 = StopSource()
        var tok3 = ss3.token()
        var ss3_p = Pointer(to=ss3).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var g3 = IoGroup.for_io(io)
        g3.spawn(io, ss3_p, _stop_after_1ms)
        var got_stop3 = False
        try:
            _ = io.async_op(
                WithStopToken(
                    RecvSender[SimProactor](
                        io.proactor_ptr()[], fd_b, Span(rx_buf)
                    ),
                    tok3,
                )
            )
        except err:
            got_stop3 = err == IoError.STOPPED
        g3^.wait_all_raising(io)
        _ = ss3
        _ = rx_buf
        assert_true(got_stop3, "RecvOp did not deliver set_stopped")
        checked += 1

        # 4. RecvBufferedSender canceled in-flight -> IoError.STOPPED
        var ss4 = StopSource()
        var tok4 = ss4.token()
        var ss4_p = Pointer(to=ss4).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var g4 = IoGroup.for_io(io)
        g4.spawn(io, ss4_p, _stop_after_1ms)
        var got_stop4 = False
        try:
            var lease = io.async_op(
                WithStopToken(
                    RecvBufferedSender[SimProactor](
                        io.proactor_ptr(), fd_b, UInt16(0)
                    ),
                    tok4,
                )
            )
            lease^.release(io)
        except err:
            got_stop4 = err == IoError.STOPPED
        g4^.wait_all_raising(io)
        _ = ss4
        assert_true(got_stop4, "RecvBufferedOp did not deliver set_stopped")
        checked += 1

        # 5. SendSender backpressured and canceled in-flight -> IoError.STOPPED
        sim[].set_rx_buf_cap(fd_b, 4)
        var tx_buf = Array[UInt8, 4](fill=UInt8(0x55))
        _ = io.async_op(
            SendSender[SimProactor](io.proactor_ptr()[], fd_a, Span(tx_buf))
        )
        var ss5 = StopSource()
        var tok5 = ss5.token()
        var ss5_p = Pointer(to=ss5).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var g5 = IoGroup.for_io(io)
        g5.spawn(io, ss5_p, _stop_after_1ms)
        var got_stop5 = False
        try:
            _ = io.async_op(
                WithStopToken(
                    SendSender[SimProactor](
                        io.proactor_ptr()[], fd_a, Span(tx_buf)
                    ),
                    tok5,
                )
            )
        except err:
            got_stop5 = err == IoError.STOPPED
        g5^.wait_all_raising(io)
        _ = ss5
        _ = tx_buf
        sim[].close_fd(fd_a)
        sim[].close_fd(fd_b)
        assert_true(got_stop5, "SendOp did not deliver set_stopped")
        checked += 1

        return checked

    assert_equal(exec.run_fiber(_body), 5)
    assert_true(sim[].verify_zero_leaks())
    sim[].assert_invariants(strict_fds=True)
    _ = exec^
    _ = shard^


def test_p1_6d_signal_watcher_out_of_order_drop_preserves_active_watcher() raises:
    """P1-6d: Out-of-order drop of overlapping `SignalWatcher`s must keep active
    watchers armed and preserve independent pipe slots in `_SigWatcherRegistry`.
    """
    # 1. Unit-test multi-slot pipe registry out-of-order claim/release (Linux fallback path).
    var reg = _SigWatcherRegistry()
    var bit_u1 = UInt64(1) << UInt64(Int(SIGUSR1) - 1)
    var bit_u2 = UInt64(1) << UInt64(Int(SIGUSR2) - 1)
    var slot_a = reg.claim_pipe_slot(c_int(10), bit_u1)
    var slot_b = reg.claim_pipe_slot(c_int(12), bit_u1 | bit_u2)
    assert_true(slot_a >= 0 and slot_b >= 0 and slot_a != slot_b)

    # Drop A first (out of order): slot B must remain untouched and active!
    reg.release_pipe_slot(slot_a)
    assert_equal(reg._wfd_atomic(slot_a)[].load(), UInt64(0))
    assert_equal(reg._mask_atomic(slot_a)[].load(), UInt64(0))
    assert_equal(reg._wfd_atomic(slot_b)[].load(), UInt64(13))
    assert_equal(reg._mask_atomic(slot_b)[].load(), bit_u1 | bit_u2)

    # Drop B second: both slots cleanly zeroed (no stale restore of closed fd 10!)
    reg.release_pipe_slot(slot_b)
    assert_equal(reg._wfd_atomic(slot_b)[].load(), UInt64(0))
    assert_equal(reg._mask_atomic(slot_b)[].load(), UInt64(0))
    _ = reg

    # 2. Live overlapping SignalWatchers dropped out of order on host OS.
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var set_a = SignalSet()
    set_a.add(SIGUSR1)
    var set_b = SignalSet()
    set_b.add(SIGUSR1)
    set_b.add(SIGUSR2)

    var wa = SignalWatcher(set_a)
    var wb = SignalWatcher(set_b)

    # Close/drop watcher A FIRST (out of order) while watcher B is still active!
    wa._cleanup()

    # Watcher B must STILL safely catch SIGUSR1 without SIG_DFL killing the process!
    assert_equal(kill(getpid(), SIGUSR1), c_int(0))
    var got1 = wb.wait(200)
    assert_equal(got1, SIGUSR1)

    assert_equal(kill(getpid(), SIGUSR2), c_int(0))
    var got2 = wb.wait(200)
    assert_equal(got2, SIGUSR2)
    _ = wb
    _ = wa


def test_p2_21a_owned_split_halves_drop_order_closes_fd() raises:
    """P2-21a: Dropping `OwnedReadHalf` or `OwnedWriteHalf` last (after closing or
    dropping the peer half) closes the underlying OS FD cleanly with zero leak and
    zero double-close, regardless of drop order.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _run(mut io: FiberIo[DefaultProactor]) raises -> Int:
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var laddr = listener.local_addr()

            # Spawn acceptor serving 6 short-lived connections.
            with io.scope() as grp:

                def _accept_six(
                    mut sio: FiberIo[DefaultProactor],
                    var l_fd: Int32,
                ) raises:
                    var l = TcpListener(l_fd, SockAddr())
                    for _ in range(6):
                        with l.accept(sio).closing(sio) as s:
                            var buf = Array[UInt8, 8](fill=UInt8(0))
                            _ = s.read(sio, Span(buf))

                grp[].spawn(io, listener.fd(), _accept_six)

                def _drop_read(var h: OwnedReadHalf):
                    pass

                def _drop_write(var h: OwnedWriteHalf):
                    pass

                # Order 1: wr^.close(io), then drop rd (`OwnedReadHalf` dropped last)
                var c1 = TcpStream.connect(io, laddr)
                var fd1 = c1.fd
                var rd1, wr1 = c1^.into_split(io)
                wr1^.close(io)
                assert_true(
                    fcntl(c_int(fd1), F_GETFL, 0) >= c_int(0),
                    "FD must stay open while OwnedReadHalf is still live",
                )
                _drop_read(rd1^)
                assert_true(
                    fcntl(c_int(fd1), F_GETFL, 0) < c_int(0),
                    "FD must close when OwnedReadHalf is dropped last",
                )

                # Order 2: rd^.close(io), then drop wr (`OwnedWriteHalf` dropped last)
                var c2 = TcpStream.connect(io, laddr)
                var fd2 = c2.fd
                var rd2, wr2 = c2^.into_split(io)
                rd2^.close(io)
                assert_true(
                    fcntl(c_int(fd2), F_GETFL, 0) >= c_int(0),
                    "FD must stay open while OwnedWriteHalf is still live",
                )
                _drop_write(wr2^)
                assert_true(
                    fcntl(c_int(fd2), F_GETFL, 0) < c_int(0),
                    "FD must close when OwnedWriteHalf is dropped last",
                )

                # Order 3: drop wr first (no .close), then drop rd last
                var c3 = TcpStream.connect(io, laddr)
                var fd3 = c3.fd
                var rd3, wr3 = c3^.into_split(io)
                _drop_write(wr3^)
                assert_true(
                    fcntl(c_int(fd3), F_GETFL, 0) >= c_int(0),
                    "FD must stay open after first half drops",
                )
                _drop_read(rd3^)
                assert_true(
                    fcntl(c_int(fd3), F_GETFL, 0) < c_int(0),
                    "FD must close after read half drops last",
                )

                # Order 4: drop rd first (no .close), then drop wr last
                var c4 = TcpStream.connect(io, laddr)
                var fd4 = c4.fd
                var rd4, wr4 = c4^.into_split(io)
                _drop_read(rd4^)
                assert_true(
                    fcntl(c_int(fd4), F_GETFL, 0) >= c_int(0),
                    "FD must stay open after read half drops first",
                )
                _drop_write(wr4^)
                assert_true(
                    fcntl(c_int(fd4), F_GETFL, 0) < c_int(0),
                    "FD must close after write half drops last",
                )

                # Order 5: legacy 0-arg into_split(), drop wr then drop rd last
                var c5 = TcpStream.connect(io, laddr)
                var fd5 = c5.fd
                var rd5, wr5 = c5^.into_split()
                _drop_write(wr5^)
                assert_true(fcntl(c_int(fd5), F_GETFL, 0) >= c_int(0))
                _drop_read(rd5^)
                assert_true(fcntl(c_int(fd5), F_GETFL, 0) < c_int(0))

                # Order 6: linear ClosingReadHalf + ClosingWriteHalf (no double-close)
                var c6 = TcpStream.connect(io, laddr)
                var fd6 = c6.fd
                var rd6, wr6 = c6^.into_split(io)
                with rd6^.closing(io) as rh:
                    assert_equal(rh.fd(), fd6)
                    with wr6^.closing(io) as wh:
                        assert_equal(wh.fd(), fd6)
                    assert_true(
                        fcntl(c_int(fd6), F_GETFL, 0) >= c_int(0),
                        "FD must stay open while ClosingReadHalf is still live",
                    )

                # Wait for `_accept_six` to finish accepting/closing all 6
                # server sockets before checking `fd6`: on Linux io_uring the
                # kernel can recycle `fd6` into a concurrent `accept()` during
                # the async close tick of `rh`.
                grp[].join_all_raising(io)
                assert_true(
                    fcntl(c_int(fd6), F_GETFL, 0) < c_int(0),
                    "FD must close once both closing guards exit",
                )
        return 1

    assert_equal(exec.run_fiber(_run), 1)
    _ = exec^
    _ = shard^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
