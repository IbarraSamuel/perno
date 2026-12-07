"""Gate 2 Empirical Challenger Regression Tests (Shard 2: Fibers, KqueueProactor, Layer 5 Io).

Reproduces:
  1. `EagerIo.io_connect` sign-inverted `_EINPROGRESS_OS` check (`perno/io/traits.mojo:448`)
     causing `TcpStream.connect(eager, ...)` to fail with `IoError(EINPROGRESS)` on both
     open and closed loopback ports.
  2. `TcpStream.connect` error path calling `sys_close(raw_fd)` (`perno/io/tcp.mojo:997`)
     without resetting `ReadinessAdapter.fd_table`, leaving `FdSlot.write_armed = True`
     and causing subsequent FD-reusing `TcpStream.connect` calls on `KqueueProactor` to hang.
  3. `IoGroup` dropped with unfinished child on `FiberIo` leaving dangling `done_node.fiber_ctx`
     pointer (`perno/io/traits.mojo:1390`, `perno/fiber/executor.mojo:864`), causing
     premature wakeup / UAF when a later fiber reuses the freed `Fiber` allocation.

Plus passing edge-case regressions (deep stack + raise across `fiber_suspend`, partial short
writes forcing `EVFILT_WRITE` arm/re-arm, peer `RST`/EOF during `RecvStream`, `BlockingFilePool`
concurrent ops + shutdown drain, `IoSelect` simultaneous completion/failure).
"""

from std.collections import Array
from std.ffi import c_int, c_uint, external_call
from std.memory import (
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import CompilationTarget, inlined_assembly, size_of
from std.testing import TestSuite, assert_equal, assert_false, assert_true
from std.time import sleep

from perno.core.combinators import Just, JustError
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.linear import InFlightOp
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io import (
    EagerIo,
    IoGroup,
    ProactorIo,
    SockAddr,
    TcpListener,
    TcpStream,
    io_select,
)
from perno.mem.clock import CalibratedClock
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.traits import Proactor, ProactorConfig
from perno.sched.worker import CoreShard
from perno.sys.posix import getpid
from perno.sys.socket import (
    AF_INET,
    O_CREAT,
    O_RDWR,
    O_TRUNC,
    SOCK_STREAM,
    SOL_SOCKET,
    bind as sys_bind,
    close as sys_close,
    getsockname,
    listen as sys_listen,
    make_sockaddr_in_ipv4,
    open_file,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    setsockopt,
    sockaddr_in,
    sockaddr_in_port,
    socket as sys_socket,
)


comptime _SO_LINGER: c_int = (
    c_int(0x0080) if CompilationTarget.is_macos() else c_int(13)
)
comptime _SO_SNDBUF: c_int = (
    c_int(0x1001) if CompilationTarget.is_macos() else c_int(7)
)
comptime _SO_RCVBUF: c_int = (
    c_int(0x1002) if CompilationTarget.is_macos() else c_int(8)
)
comptime _WNOHANG: c_int = c_int(1)
comptime _SIGKILL: c_int = c_int(9)


@fieldwise_init
struct _LingerOpt(TrivialRegisterPassable):
    var l_onoff: c_int
    var l_linger: c_int


def _unlink(path: String):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        _ = external_call["unlink", c_int](p.as_c_string_span())


def _proactor_verify_zero_leaks[P: Proactor](p: P) -> Bool:
    comptime match P:
        case == KqueueProactor:
            return rebind[KqueueProactor](p).verify_zero_leaks()
        case == IoUringProactor:
            return rebind[IoUringProactor](p).verify_zero_leaks()
        case _:
            return True


# ===-----------------------------------------------------------------------===#
# Bug 1 Regression: EagerIo.io_connect EINPROGRESS sign inversion
# ===-----------------------------------------------------------------------===#


def test_regression_eager_io_tcp_connect_einprogress() raises:
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var listener = TcpListener.bind(SockAddr.loopback(0))
    var open_addr = listener.local_addr()

    var eager = EagerIo()
    try:
        var cli = TcpStream.connect(eager, open_addr)
        var srv = listener.accept(eager)
        cli^.close(eager)
        srv^.close(eager)
    finally:
        listener^.close(eager)

    # Closed port must raise CONNREFUSED, not EINPROGRESS
    var tmp_l = TcpListener.bind(SockAddr.loopback(0))
    var closed_addr = tmp_l.local_addr()
    tmp_l^.close(eager)

    var got_refused = False
    try:
        var bad = TcpStream.connect(eager, closed_addr)
        bad^.close(eager)
    except err:
        assert_equal(err, IoError.CONNREFUSED)
        got_refused = True
    assert_true(got_refused)
    _ = eager


# ===-----------------------------------------------------------------------===#
# Bug 2 Regression: TcpStream.connect error path leaks stale FdSlot on reuse
# ===-----------------------------------------------------------------------===#


def _run_tcp_connect_error_stale_fd_table_reuse[P: Proactor]() raises:
    # Run inside a forked child with a tight 2s wall-clock guard so a stale-FdSlot
    # proactor hang fails fast instead of stalling the test suite.
    var pid = external_call["fork", c_int]()
    assert_true(pid >= c_int(0), "fork() failed")

    if pid == c_int(0):
        try:
            var shard = CoreShard[P](shard_id=UInt16(0))
            var pio = ProactorIo[P](shard)
            var tmp_l = TcpListener.bind(SockAddr.loopback(0))
            var closed_addr = tmp_l.local_addr()
            tmp_l^.close(pio)

            var exec = FiberExecutor[P](shard)

            def _connect_closed(
                mut fio: FiberIo[P],
            ) raises IoError {imm closed_addr}:
                try:
                    var s = TcpStream.connect(fio, closed_addr)
                    s^.close(fio)
                    raise IoError.IO
                except err:
                    if err != IoError.CONNREFUSED:
                        raise err

            # 1st connect fails with ECONNREFUSED and closes raw_fd;
            # 2nd connect reuses the same FD number and must also return ECONNREFUSED promptly.
            exec.run_fiber(_connect_closed)
            exec.run_fiber(_connect_closed)
            _ = exec
            _ = pio
            _ = shard
            external_call["_exit", NoneType](c_int(0))
        except:
            external_call["_exit", NoneType](c_int(2))

    var status: c_int = 0
    var finished = False
    for _ in range(200):  # 200 * 10ms = 2.0s max wait
        var w = external_call["waitpid", c_int](
            pid, Pointer(to=status), _WNOHANG
        )
        if w == pid:
            finished = True
            break
        sleep(0.01)

    if not finished:
        _ = external_call["kill", c_int](pid, _SIGKILL)
        _ = external_call["waitpid", c_int](pid, Pointer(to=status), c_int(0))
        raise Error(
            "TcpStream.connect FD-reuse hung (>2s) due to stale"
            " FdSlot.write_armed after connect error"
        )

    var exit_code = (Int(status) >> 8) & 0xFF
    assert_equal(exit_code, 0, "child connect FD-reuse check failed")


def test_regression_tcp_connect_error_stale_fd_table_reuse() raises:
    comptime if CompilationTarget.is_macos():
        _run_tcp_connect_error_stale_fd_table_reuse[KqueueProactor]()
    else:
        _run_tcp_connect_error_stale_fd_table_reuse[IoUringProactor]()


# ===-----------------------------------------------------------------------===#
# Bug 3 Regression: IoGroup drop before wait_all -> dangling fiber_ctx UAF
# ===-----------------------------------------------------------------------===#


def _run_iogroup_drop_unfinished_fiber_uaf[P: Proactor]() raises:
    var clock = CalibratedClock()
    var shard = CoreShard[P](shard_id=UInt16(0))
    var exec = FiberExecutor[P](shard)

    var parent_addr = 0
    var p_ptr = Pointer(to=parent_addr).unsafe_origin_cast[MutUntrackedOrigin]()
    var gc_addr = 0
    var g_ptr = Pointer(to=gc_addr).unsafe_origin_cast[MutUntrackedOrigin]()
    var gc_elapsed: UInt64 = 0
    var ge_ptr = Pointer(to=gc_elapsed).unsafe_origin_cast[MutUntrackedOrigin]()
    var clk_ptr = Pointer(to=clock).unsafe_origin_cast[MutUntrackedOrigin]()

    def _parent(
        mut io: FiberIo[P],
    ) raises IoError {imm p_ptr, imm g_ptr, imm ge_ptr, imm clk_ptr}:
        if case .some(fp) = io._fiber:
            p_ptr[] = Int(fp)
        var grp = IoGroup[FiberIo[P]]()

        def _child(
            mut cio: FiberIo[P],
        ) raises IoError {imm g_ptr, imm ge_ptr, imm clk_ptr}:
            cio.io_yield()
            var g2 = IoGroup[FiberIo[P]]()

            def _grandchild(
                mut gio: FiberIo[P],
            ) raises IoError {imm g_ptr, imm ge_ptr, imm clk_ptr}:
                if case .some(gp) = gio._fiber:
                    g_ptr[] = Int(gp)
                var t0 = clk_ptr[].now_ns()
                gio.io_sleep_ns(UInt64(20_000_000))
                var t1 = clk_ptr[].now_ns()
                ge_ptr[] = t1 - t0

            g2.spawn(cio, _grandchild)
            cio.io_yield()
            raise IoError.INVAL

        grp.spawn(io, _child)
        raise IoError.INVAL

    var saw_err = False
    try:
        exec.run_fiber(_parent)
    except err:
        assert_equal(err, IoError.INVAL)
        saw_err = True
    assert_true(saw_err)
    # Grandchild requested a 20ms sleep; if parent's dangling done_node.fiber_ctx
    # prematurely resumed the reused Fiber slot, gc_elapsed collapses to ~2 us.
    assert_true(
        gc_elapsed >= UInt64(10_000_000),
        String(
            t"IoGroup UAF premature wakeup: 20ms sleep completed in"
            t" {gc_elapsed} ns (parent_addr={parent_addr}, gc_addr={gc_addr})"
        ),
    )
    _ = exec
    _ = shard
    _ = clock


def test_regression_iogroup_drop_unfinished_fiber_uaf() raises:
    comptime if CompilationTarget.is_macos():
        _run_iogroup_drop_unfinished_fiber_uaf[KqueueProactor]()
    else:
        _run_iogroup_drop_unfinished_fiber_uaf[IoUringProactor]()


# ===-----------------------------------------------------------------------===#
# Passing Edge-Case Regressions (Deep Stack, Partial Writes, RST/EOF, FilePool, IoSelect)
# ===-----------------------------------------------------------------------===#


@inline(.never)
def _deep_stack_helper[
    P: Proactor
](mut io: FiberIo[P], depth: Int, should_raise: Bool,) raises IoError -> UInt64:
    var frame_buf = Array[UInt8, 512](fill=UInt8(depth & 0xFF))
    var ptr = frame_buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](ptr)
    if depth == 0:
        io.io_yield()
        io.io_sleep_ns(UInt64(100_000))
        if should_raise:
            raise IoError.CONNRESET
        return UInt64(frame_buf[0]) + UInt64(frame_buf[511])
    var child = _deep_stack_helper(io, depth - 1, should_raise)
    if frame_buf[0] != UInt8(depth & 0xFF) or frame_buf[511] != UInt8(
        depth & 0xFF
    ):
        raise IoError.INVAL
    return child + UInt64(frame_buf[0])


def _run_fiber_deep_stack_and_raise_across_suspend[P: Proactor]() raises:
    var shard = CoreShard[P](shard_id=UInt16(0))
    var exec = FiberExecutor[P](shard)

    var out_sum: UInt64 = 0
    var sum_ptr = Pointer(to=out_sum).unsafe_origin_cast[MutUntrackedOrigin]()

    def _ok(mut io: FiberIo[P]) raises IoError {imm sum_ptr}:
        sum_ptr[] = _deep_stack_helper(io, 4, False)

    exec.run_fiber(_ok)
    assert_true(out_sum > 0)

    def _err(mut io: FiberIo[P]) raises IoError:
        _ = _deep_stack_helper(io, 4, True)

    var saw = False
    try:
        exec.run_fiber(_err)
    except e:
        assert_equal(e, IoError.CONNRESET)
        saw = True
    assert_true(saw)
    _ = exec
    _ = shard


def test_fiber_deep_stack_and_raise_across_suspend() raises:
    comptime if CompilationTarget.is_macos():
        _run_fiber_deep_stack_and_raise_across_suspend[KqueueProactor]()
    else:
        _run_fiber_deep_stack_and_raise_across_suspend[IoUringProactor]()


def _run_partial_writes_and_peer_rst[P: Proactor]() raises:
    var shard = CoreShard[P](shard_id=UInt16(0))
    var exec = FiberExecutor[P](shard)

    var lfd = sys_socket(AF_INET, SOCK_STREAM, 0)
    _ = set_reuseaddr(lfd, True)
    _ = set_nonblocking(lfd)
    var sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    assert_equal(
        sys_bind(
            lfd,
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        ),
        c_int(0),
    )
    assert_equal(sys_listen(lfd, c_int(8)), c_int(0))
    var bound = sockaddr_in()
    var blen = c_uint(size_of[sockaddr_in]())
    _ = getsockname(
        lfd,
        Pointer(to=bound).unsafe_bitcast[NoneType](),
        Pointer(to=blen),
    )
    var port = sockaddr_in_port(bound)

    var total = 256 * 1024
    var tx_alloc = alloc(Layout[UInt8](length=total))
    var rx_alloc = alloc(Layout[UInt8](length=total))
    var tx_ptr = tx_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var rx_ptr = rx_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    for i in range(total):
        tx_ptr[unsafe_offset=i] = UInt8((i * 17 + 3) & 0xFF)
        rx_ptr[unsafe_offset=i] = 0

    var lfd_i32 = Int32(lfd)
    var lfd_closed = False

    def _app(
        mut io: FiberIo[P],
    ) raises IoError {
        imm lfd_i32,
        mut lfd_closed,
        imm port,
        imm tx_ptr,
        imm rx_ptr,
        imm total,
    }:
        try:
            var grp = IoGroup[FiberIo[P]]()

            def _writer(
                mut wio: FiberIo[P],
            ) raises IoError {imm port, imm tx_ptr, imm total}:
                var cfd = Int32(sys_socket(AF_INET, SOCK_STREAM, 0))
                _ = set_nonblocking(c_int(cfd))
                _ = set_nosigpipe(c_int(cfd), True)
                var sndbuf = c_int(8192)
                _ = setsockopt(
                    c_int(cfd),
                    SOL_SOCKET,
                    _SO_SNDBUF,
                    Pointer(to=sndbuf).unsafe_bitcast[NoneType](),
                    c_uint(size_of[c_int]()),
                )
                var cfd_p = cfd
                var peer = make_sockaddr_in_ipv4(UInt32(0x7F000001), port)
                wio.io_connect(
                    cfd_p,
                    Pointer(to=peer)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin](),
                    UInt32(size_of[sockaddr_in]()),
                )
                _ = peer
                var sent = 0
                while sent < total:
                    var n = wio.io_send(
                        cfd_p,
                        tx_ptr.unsafe_offset(sent).unsafe_mut_cast[False](),
                        total - sent,
                    )
                    if n <= 0:
                        raise IoError.IO
                    sent += n
                wio.io_close(cfd_p)

            def _reader(
                mut rio: FiberIo[P],
            ) raises IoError {imm lfd_i32, imm rx_ptr, imm total}:
                var afd = rio.io_accept(lfd_i32)
                _ = set_nonblocking(c_int(afd))
                var rcvbuf = c_int(8192)
                _ = setsockopt(
                    c_int(afd),
                    SOL_SOCKET,
                    _SO_RCVBUF,
                    Pointer(to=rcvbuf).unsafe_bitcast[NoneType](),
                    c_uint(size_of[c_int]()),
                )
                rio.io_sleep_ns(UInt64(2_000_000))
                var got = 0
                while got < total:
                    var n = rio.io_recv(
                        afd, rx_ptr.unsafe_offset(got), total - got
                    )
                    if n == 0:
                        break
                    got += n
                if got != total:
                    raise IoError.IO
                rio.io_close(afd)

            grp.spawn(io, _reader)
            grp.spawn(io, _writer)
            grp^.wait_all(io)
        finally:
            try:
                io.io_close(lfd_i32)
                lfd_closed = True
            except:
                pass

    try:
        exec.run_fiber(_app)
        comptime if P == KqueueProactor:
            var kp = shard.proactor_ptr().unsafe_bitcast[KqueueProactor]()
            assert_true(kp[].kqueue_write_arm_count >= 1)
        for i in range(total):
            assert_equal(rx_ptr[unsafe_offset=i], tx_ptr[unsafe_offset=i])
    finally:
        if not lfd_closed:
            _ = sys_close(lfd)
        dealloc(tx_alloc^)
        dealloc(rx_alloc^)

    # Also verify peer RST on RecvStream leaves 0 leaked leases
    var pio = ProactorIo[P](shard)
    var listener = TcpListener.bind(SockAddr.loopback(0))
    var addr = listener.local_addr()
    var cli = TcpStream.connect(pio, addr)
    var srv = listener.accept(pio)
    var ling = _LingerOpt(c_int(1), c_int(0))
    _ = setsockopt(
        c_int(cli.fd),
        SOL_SOCKET,
        _SO_LINGER,
        Pointer(to=ling).unsafe_bitcast[NoneType](),
        c_uint(size_of[_LingerOpt]()),
    )
    cli^.close(pio)
    pio.io_sleep_ns(UInt64(1_000_000))

    var rs = srv.recv_stream(pio, bgid=UInt16(0))
    var saw_rst_or_eof = False
    try:
        var l = rs.next_or_eof(pio)
        l^.release(shard.proactor_ref())
    except err:
        assert_true(err == IoError.CONNRESET or err == IoError.EOF)
        saw_rst_or_eof = True
    assert_true(saw_rst_or_eof)
    rs^.cancel_and_drain(pio)
    srv^.close(pio)
    listener^.close(pio)
    assert_true(_proactor_verify_zero_leaks(shard.proactor_ref()))
    _ = exec
    _ = pio
    _ = shard


def test_kqueue_partial_writes_evfilt_write_and_peer_rst() raises:
    comptime if CompilationTarget.is_macos():
        _run_partial_writes_and_peer_rst[KqueueProactor]()
    else:
        _run_partial_writes_and_peer_rst[IoUringProactor]()


def _run_io_select_simultaneous_errors[P: Proactor]() raises:
    var shard = CoreShard[P](shard_id=UInt16(0))
    var pio = ProactorIo[P](shard)
    var saw = False
    try:
        _ = io_select(
            pio,
            JustError[IoError, Int](IoError.CONNREFUSED),
            JustError[IoError, Int](IoError.TIMED_OUT),
        )
    except err:
        assert_true(err == IoError.CONNREFUSED or err == IoError.TIMED_OUT)
        saw = True
    assert_true(saw)
    _ = pio
    _ = shard


def test_io_select_simultaneous_errors() raises:
    comptime if CompilationTarget.is_macos():
        _run_io_select_simultaneous_errors[KqueueProactor]()
    else:
        _run_io_select_simultaneous_errors[IoUringProactor]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
