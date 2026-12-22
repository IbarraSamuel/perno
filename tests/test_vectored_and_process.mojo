"""Regression suite for Phase 2 Wave 2B (`P2-M5`: Gaps `2.5` & `2.7`).

Verifies:
1. `TcpStream.{send_stoppable, send_all_stoppable, recv_stoppable}` normal completion,
   pre-stopped short-circuit, live parked `StopToken` cancellation, and `alloc_spy == 0`.
2. True vectored I/O (`TcpStream.{writev, writev_all, send_vectored, readv, recv_vectored}`
   + `OwnedReadHalf`/`OwnedWriteHalf`/`StreamHandle` forwarding) across `DefaultProactor`
   and `SimProactor` (with `FAULT_SHORT_IO` & `rx_buf_cap` backpressure, `alloc_spy == 0`).
3. Event-driven `Child.wait` & `Child.wait_stoppable` (`EVFILT_PROC`/`NOTE_EXIT` on Darwin,
   `pidfd_open` + `io_uring`/`epoll` on Linux): rapid exit, slow exit, stop-token cancel
   -> zero zombies and zero leaked FDs.
4. `async_stdin()`, `async_stdout()`, `async_stderr()` non-blocking stdio wrappers preserving
   and restoring original `O_NONBLOCK` FD flags without closing process FDs 0/1/2.
"""

from std.collections import Array
from std.ffi import OwnedDLHandle, c_int, c_size_t, external_call
from std.memory import MutPointer, Pointer
from std.os import getenv
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.stop import StopSource, StopToken
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io.process import (
    AsyncPipe,
    Child,
    Command,
    Stdio,
    async_stderr,
    async_stdin,
    async_stdout,
)
from perno.io.tcp import SockAddr, TcpListener, TcpStream
from perno.io.traits import Io, ProactorIo
from perno.proactor import DefaultProactor
from perno.proactor.linux_epoll import EpollProactor
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import (
    FAULT_SHORT_IO,
    Proactor,
    ProactorConfig,
    SimFaultConfig,
)
from perno.sched.worker import CoreShard
from perno.sys.posix import errno_val
from perno.sys.socket import F_GETFL, O_NONBLOCK, fcntl, iovec
from tests.support.alloc_spy_guard import assert_alloc_spy_required


comptime _F_GETFD: c_int = 1
comptime _WNOHANG: c_int = 1
comptime _ECHILD: Int32 = 10


struct _GlobalAllocSpy(Deinitable, not Movable):
    var active: Bool
    var thread_spy: Bool
    var _dl: Optional[OwnedDLHandle]

    def __init__(out self) raises:
        var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
        var preload_set = (
            getenv("DYLD_INSERT_LIBRARIES", "") != ""
            or getenv("LD_PRELOAD", "") != ""
        )
        if not require_spy and not preload_set:
            self.active = False
            self.thread_spy = False
            self._dl = None
            return
        var dl = OwnedDLHandle()
        var has_thread = dl.check_symbol(
            "perno_alloc_spy_thread_count"
        ) and dl.check_symbol("perno_alloc_spy_thread_reset")
        var has_global = dl.check_symbol(
            "perno_alloc_spy_count"
        ) and dl.check_symbol("perno_alloc_spy_reset")
        var spy_active = has_thread or has_global
        assert_alloc_spy_required(spy_active)
        self.active = spy_active
        self.thread_spy = has_thread
        self._dl = Optional(dl^)

    def reset(self) raises:
        if self.active:
            var f = (
                self._dl.value()
                .get_function[NoneType](
                    "perno_alloc_spy_thread_reset"
                ) if self.thread_spy else self._dl.value()
                .get_function[NoneType]("perno_alloc_spy_reset")
            )
            f()

    def count(self) raises -> UInt64:
        if not self.active:
            return UInt64(0)
        var f = (
            self._dl.value()
            .get_function[UInt64](
                "perno_alloc_spy_thread_count"
            ) if self.thread_spy else self._dl.value()
            .get_function[UInt64]("perno_alloc_spy_count")
        )
        var n = f()
        if n != UInt64(0) and self._dl.value().check_symbol(
            "perno_alloc_spy_dump_recent"
        ):
            self._dl.value().get_function[NoneType](
                "perno_alloc_spy_dump_recent"
            )()
        return n


def _count_open_fds(limit: Int = 256) -> Int:
    var count = 0
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        for fd in range(limit):
            if fcntl(c_int(fd), _F_GETFD, 0) >= 0:
                count += 1
    return count


def _assert_not_zombie(pid: Int32) raises:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var status = c_int(0)
        var wp = external_call["waitpid", c_int](
            c_int(pid), Pointer(to=status), _WNOHANG
        )
        assert_equal(Int(wp), -1)
        assert_equal(errno_val(), _ECHILD)


def _verify_zero_leaks[
    P: Proactor
](proactor_ptr: MutPointer[P, MutUnsafeUntrackedOrigin]) -> Bool:
    comptime match P:
        case == SimProactor:
            return proactor_ptr.unsafe_bitcast[
                SimProactor
            ]()[].verify_zero_leaks()
        case == KqueueProactor:
            return proactor_ptr.unsafe_bitcast[
                KqueueProactor
            ]()[].verify_zero_leaks()
        case == EpollProactor:
            return proactor_ptr.unsafe_bitcast[
                EpollProactor
            ]()[].verify_zero_leaks()
        case == IoUringProactor:
            return proactor_ptr.unsafe_bitcast[
                IoUringProactor
            ]()[].verify_zero_leaks()
        case _:
            return True


def test_tcp_stoppable_completion_and_cancel_zero_alloc() raises:
    """Gap 2.5: `TcpStream.{send,send_all,recv}_stoppable` normal + cancel (`alloc_spy == 0`).
    """
    var spy = _GlobalAllocSpy()
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)
    var spy_ptr = (
        Pointer(to=spy).as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )

    def _entry(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm spy_ptr} -> Int:
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var laddr = listener[].local_addr()

            # 1. Warmup accept + connect + stoppable round-trip + pre-stopped check + 0-alloc loop
            with io.scope() as grp:

                def _client_work(
                    mut cio: FiberIo[DefaultProactor], var target: SockAddr
                ) raises IoError:
                    with TcpStream.connect(cio, target).closing(cio) as cli:
                        var unstopped = StopSource()
                        var tok = unstopped.token()
                        var payload = StaticString("stoppable-tcp-payload!")
                        # Warmup call
                        _ = cli[].send_all_stoppable(cio, payload, tok)
                        var ack = Array[UInt8, 4](fill=UInt8(0))
                        var n_ack = cli[].recv_stoppable(cio, Span(ack), tok)
                        if n_ack <= 0:
                            raise IoError.IO

                        # Steady-state round-trips under stop token
                        for _ in range(4):
                            _ = cli[].send_all_stoppable(cio, payload, tok)
                            var r = Array[UInt8, 4](fill=UInt8(0))
                            _ = cli[].recv_stoppable(cio, Span(r), tok)

                        # Pre-stopped token short-circuits immediately
                        var pre = StopSource()
                        _ = pre.request_stop(cio.worker())
                        var stopped_send = False
                        try:
                            _ = cli[].send_stoppable(cio, payload, pre.token())
                        except err:
                            stopped_send = err == IoError.STOPPED
                        if not stopped_send:
                            raise IoError.IO
                        var stopped_all = False
                        try:
                            _ = cli[].send_all_stoppable(
                                cio, payload, pre.token()
                            )
                        except err:
                            stopped_all = err == IoError.STOPPED
                        _ = unstopped
                        _ = pre
                        if not stopped_all:
                            raise IoError.IO

                grp[].spawn(io, laddr^, _client_work)
                with listener[].accept(io).closing(io) as srv:
                    var unstopped = StopSource()
                    var tok = unstopped.token()
                    var buf = Array[UInt8, 32](fill=UInt8(0))
                    # Receive warmup (22 bytes) + send ack
                    var got_w = 0
                    while got_w < 22:
                        got_w += srv[].recv_stoppable(
                            io, Span(buf)[got_w:22], tok
                        )
                    _ = srv[].send_stoppable(io, StaticString("OK!"), tok)

                    # Zero-alloc check across steady-state stoppable send/recv
                    for round in range(4):
                        if round == 1:
                            spy_ptr[].reset()
                        var got = 0
                        while got < 22:
                            got += srv[].recv_stoppable(
                                io, Span(buf)[got:22], tok
                            )
                        if buf[0] != UInt8(ord("s")) or buf[21] != UInt8(
                            ord("!")
                        ):
                            raise Error("stoppable round-trip payload mismatch")
                        _ = srv[].send_all_stoppable(
                            io, StaticString("ACK!"), tok
                        )
                    var allocs = spy_ptr[].count()
                    _ = unstopped
                    assert_equal(allocs, UInt64(0))
                grp[].join_all_raising(io)

            # 2. Live parked `recv_stoppable` cancelled in-flight via `StopToken` (`alloc_spy == 0`)
            var laddr2 = listener[].local_addr()
            with io.scope() as grp2:
                var ss = StopSource()
                var ss_ptr = Pointer(to=ss).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()

                def _canceler_client(
                    mut cio: FiberIo[DefaultProactor], var target: SockAddr
                ) raises IoError {var ss_ptr}:
                    with TcpStream.connect(cio, target).closing(cio) as cli:
                        cio.sleep(Duration.ms(10))
                        _ = ss_ptr[].request_stop(cio.worker())
                        cio.sleep(Duration.ms(15))
                        _ = cli

                grp2[].spawn(io, laddr2^, _canceler_client)
                with listener[].accept(io).closing(io) as srv:
                    var rbuf = Array[UInt8, 64](fill=UInt8(0))
                    # Warm `recv_stoppable` error path first on pre-stopped token
                    var pre = StopSource()
                    _ = pre.request_stop(io.worker())
                    try:
                        _ = srv[].recv_stoppable(io, Span(rbuf), pre.token())
                    except:
                        pass
                    _ = pre

                    spy_ptr[].reset()
                    var was_stopped = False
                    try:
                        _ = srv[].recv_stoppable(io, Span(rbuf), ss.token())
                    except err:
                        was_stopped = err == IoError.STOPPED
                    var cancel_allocs = spy_ptr[].count()
                    assert_true(was_stopped)
                    assert_equal(cancel_allocs, UInt64(0))
                grp2[].join_all_raising(io)
                _ = ss
        return 1

    var done = exec.run_fiber(_entry)
    assert_equal(done, 1)
    assert_true(_verify_zero_leaks(shard.proactor_ptr()))
    _ = spy
    _ = exec^
    _ = shard^


def _run_vectored_roundtrip[
    P: Proactor
](mut shard: CoreShard[P], check_alloc_spy: Bool) raises:
    var spy = _GlobalAllocSpy()
    var exec = FiberExecutor(shard)
    var spy_ptr = (
        Pointer(to=spy).as_imm().unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )

    def _entry(
        mut io: FiberIo[P],
    ) raises {imm spy_ptr, imm check_alloc_spy} -> Int:
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var laddr = listener[].local_addr()
            with io.scope() as grp:

                def _sender_client(
                    mut cio: FiberIo[P], var target: SockAddr
                ) raises IoError:
                    with TcpStream.connect(cio, target).closing(cio) as cli:
                        # Split half check: writev on OwnedWriteHalf + send_vectored_all on TcpStream
                        var p1 = Array[UInt8, 7](fill=UInt8(0))
                        var p2 = Array[UInt8, 11](fill=UInt8(0))
                        var p3 = Array[UInt8, 19](fill=UInt8(0))
                        for i in range(7):
                            p1[i] = UInt8(0x10 + i)
                        for i in range(11):
                            p2[i] = UInt8(0x30 + i)
                        for i in range(19):
                            p3[i] = UInt8(0x70 + i)

                        # Warmup small vectored exchange before measuring alloc_spy
                        var w_s = StaticString("WARM")
                        _ = cli[].send_all(cio, w_s)
                        var w_ack = Array[UInt8, 1](fill=UInt8(0))
                        cli[].recv_exact(cio, Span(w_ack))

                        # Vectored write across 3 non-contiguous slices (37 bytes total)
                        var s1 = Span[UInt8, ImmUnsafeUntrackedOrigin](
                            unsafe_ptr=p1.unsafe_ptr()
                            .as_imm()
                            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                            length=7,
                        )
                        var s2 = Span[UInt8, ImmUnsafeUntrackedOrigin](
                            unsafe_ptr=p2.unsafe_ptr()
                            .as_imm()
                            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                            length=11,
                        )
                        var s3 = Span[UInt8, ImmUnsafeUntrackedOrigin](
                            unsafe_ptr=p3.unsafe_ptr()
                            .as_imm()
                            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                            length=19,
                        )
                        var slices: Array[
                            Span[UInt8, ImmUnsafeUntrackedOrigin], 3
                        ] = [
                            s1,
                            s2,
                            s3,
                        ]
                        var n = cli[].send_vectored_all(cio, Span(slices))
                        _ = p1
                        _ = p2
                        _ = p3
                        if n != 37:
                            raise IoError.IO

                        # Also exercise explicit `writev_all` with iovecs (>37 bytes)
                        var q1 = Array[UInt8, 16](fill=UInt8(0xAA))
                        var q2 = Array[UInt8, 24](fill=UInt8(0xBB))
                        var iovs: Array[iovec, 2] = [
                            iovec(
                                Optional(
                                    q1.unsafe_ptr()
                                    .unsafe_bitcast[NoneType]()
                                    .unsafe_origin_cast[
                                        MutUnsafeUntrackedOrigin
                                    ]()
                                ),
                                c_size_t(16),
                            ),
                            iovec(
                                Optional(
                                    q2.unsafe_ptr()
                                    .unsafe_bitcast[NoneType]()
                                    .unsafe_origin_cast[
                                        MutUnsafeUntrackedOrigin
                                    ]()
                                ),
                                c_size_t(24),
                            ),
                        ]
                        var n2 = cli[].writev_all(cio, Span(iovs))
                        _ = q1
                        _ = q2
                        if n2 != 40:
                            raise IoError.IO

                grp[].spawn(io, laddr^, _sender_client)
                with listener[].accept(io).closing(io) as srv:
                    # Warmup handshake
                    var wbuf = Array[UInt8, 4](fill=UInt8(0))
                    srv[].recv_exact(io, Span(wbuf))
                    var ack = Array[UInt8, 1](fill=UInt8(1))
                    _ = srv[].send_all(io, Span(ack))

                    # Prepare mismatched-size scatter targets summing to 37 bytes (5 + 12 + 20)
                    var r1 = Array[UInt8, 5](fill=UInt8(0))
                    var r2 = Array[UInt8, 12](fill=UInt8(0))
                    var r3 = Array[UInt8, 20](fill=UInt8(0))

                    if check_alloc_spy:
                        spy_ptr[].reset()

                    var got1 = 0
                    while got1 < 37:
                        var cur_iovs = Array[iovec, 3](fill=iovec())
                        var cnt = 0
                        if got1 < 5:
                            cur_iovs[cnt] = iovec(
                                Optional(
                                    r1.unsafe_ptr()
                                    .unsafe_offset(got1)
                                    .unsafe_bitcast[NoneType]()
                                    .unsafe_origin_cast[
                                        MutUnsafeUntrackedOrigin
                                    ]()
                                ),
                                c_size_t(5 - got1),
                            )
                            cnt += 1
                        if got1 < 17:
                            var off2 = 0 if got1 < 5 else (got1 - 5)
                            cur_iovs[cnt] = iovec(
                                Optional(
                                    r2.unsafe_ptr()
                                    .unsafe_offset(off2)
                                    .unsafe_bitcast[NoneType]()
                                    .unsafe_origin_cast[
                                        MutUnsafeUntrackedOrigin
                                    ]()
                                ),
                                c_size_t(12 - off2),
                            )
                            cnt += 1
                        var off3 = 0 if got1 < 17 else (got1 - 17)
                        cur_iovs[cnt] = iovec(
                            Optional(
                                r3.unsafe_ptr()
                                .unsafe_offset(off3)
                                .unsafe_bitcast[NoneType]()
                                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                            ),
                            c_size_t(20 - off3),
                        )
                        cnt += 1
                        var nr = srv[].readv(io, Span(cur_iovs)[0:cnt])
                        if nr <= 0:
                            raise Error("unexpected EOF in readv")
                        got1 += nr

                    if check_alloc_spy:
                        assert_equal(spy_ptr[].count(), UInt64(0))

                    # Verify reassembled 37 bytes across mismatched scatter boundary
                    var flat = Array[UInt8, 37](fill=UInt8(0))
                    for i in range(5):
                        flat[i] = r1[i]
                    for i in range(12):
                        flat[5 + i] = r2[i]
                    for i in range(20):
                        flat[17 + i] = r3[i]
                    for i in range(7):
                        assert_equal(flat[i], UInt8(0x10 + i))
                    for i in range(11):
                        assert_equal(flat[7 + i], UInt8(0x30 + i))
                    for i in range(19):
                        assert_equal(flat[18 + i], UInt8(0x70 + i))

                    # Verify second batch via `recv_vectored` loop (40 bytes)
                    var d1 = Array[UInt8, 10](fill=UInt8(0))
                    var d2 = Array[UInt8, 30](fill=UInt8(0))
                    var got2 = 0
                    var all2 = Array[UInt8, 40](fill=UInt8(0))
                    while got2 < 40:
                        var s_d1 = Span[
                            mut=True, UInt8, MutUnsafeUntrackedOrigin
                        ](
                            unsafe_ptr=d1.unsafe_ptr().unsafe_origin_cast[
                                MutUnsafeUntrackedOrigin
                            ](),
                            length=10,
                        )
                        var s_d2 = Span[
                            mut=True, UInt8, MutUnsafeUntrackedOrigin
                        ](
                            unsafe_ptr=d2.unsafe_ptr().unsafe_origin_cast[
                                MutUnsafeUntrackedOrigin
                            ](),
                            length=30,
                        )
                        var rem1 = 10 - got2 if got2 < 10 else 0
                        var vbufs: Array[
                            Span[mut=True, UInt8, MutUnsafeUntrackedOrigin], 2
                        ] = [
                            s_d1[0:0],
                            s_d2,
                        ]
                        var n_chunk: Int
                        if got2 == 0:
                            vbufs[0] = s_d1
                            vbufs[1] = s_d2
                            n_chunk = srv[].recv_vectored(io, Span(vbufs))
                        else:
                            # Read remainder into d2 slice via recv_vectored
                            var tail_off = got2 - 10 if got2 >= 10 else 0
                            if got2 < 10:
                                var one: Array[
                                    Span[
                                        mut=True,
                                        UInt8,
                                        MutUnsafeUntrackedOrigin,
                                    ],
                                    2,
                                ] = [
                                    s_d1[got2:],
                                    s_d2,
                                ]
                                n_chunk = srv[].recv_vectored(io, Span(one))
                            else:
                                var one: Array[
                                    Span[
                                        mut=True,
                                        UInt8,
                                        MutUnsafeUntrackedOrigin,
                                    ],
                                    1,
                                ] = [
                                    s_d2[tail_off:],
                                ]
                                n_chunk = srv[].recv_vectored(io, Span(one))
                        if n_chunk <= 0:
                            raise Error("unexpected EOF in recv_vectored")
                        if got2 == 0:
                            var c1 = n_chunk if n_chunk <= 10 else 10
                            for i in range(c1):
                                all2[i] = d1[i]
                            if n_chunk > 10:
                                for i in range(n_chunk - 10):
                                    all2[10 + i] = d2[i]
                        elif got2 < 10:
                            var c1 = n_chunk if n_chunk <= rem1 else rem1
                            for i in range(c1):
                                all2[got2 + i] = d1[got2 + i]
                            if n_chunk > rem1:
                                for i in range(n_chunk - rem1):
                                    all2[10 + i] = d2[i]
                        else:
                            var tail_off = got2 - 10
                            for i in range(n_chunk):
                                all2[10 + tail_off + i] = d2[tail_off + i]
                        got2 += n_chunk
                    for i in range(16):
                        assert_equal(all2[i], UInt8(0xAA))
                    for i in range(24):
                        assert_equal(all2[16 + i], UInt8(0xBB))
                    _ = r1
                    _ = r2
                    _ = r3
                    _ = d1
                    _ = d2
                grp[].join_all_raising(io)
        return 1

    var done = exec.run_fiber(_entry)
    assert_equal(done, 1)
    _ = spy


def test_vectored_io_default_proactor_zero_alloc() raises:
    """Gap 2.5: Multi-iovec `writev`/`readv`/`send_vectored`/`recv_vectored` on `DefaultProactor` (`alloc_spy == 0`).
    """
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    _run_vectored_roundtrip(shard, True)
    assert_true(_verify_zero_leaks(shard.proactor_ptr()))
    _ = shard^


def test_vectored_io_sim_proactor_short_io_and_backpressure() raises:
    """Gap 2.5: Multi-iovec scatter/gather on `SimProactor` with `FAULT_SHORT_IO` & `rx_buf_cap` backpressure.
    """
    var cfg = ProactorConfig(
        sim_faults=SimFaultConfig(
            fault_mask=FAULT_SHORT_IO,
            short_io_pct=80,
            rx_buf_cap=12,
        )
    )
    var shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    _run_vectored_roundtrip(shard, False)
    assert_true(_verify_zero_leaks(shard.proactor_ptr()))
    _ = shard^


def test_event_driven_child_wait_and_cancel_no_zombies_no_fd_leak() raises:
    """Gap 2.7: Event-driven `Child.wait` & `wait_stoppable` (rapid exit, slow exit, stop cancel -> 0 zombies, 0 leaked FDs).
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var fds_before = _count_open_fds()
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    comptime if CompilationTarget.is_linux():
        shard.proactor_ptr().unsafe_bitcast[
            IoUringProactor
        ]()[].ensure_shard_initialized()
    var fds_with_shard_before = _count_open_fds()
    var exec = FiberExecutor(shard)

    def _entry(mut io: FiberIo[DefaultProactor]) raises -> Int:
        # 1. Rapid exit (handles race where child exits before/during registration)
        for _ in range(5):
            var cmd = Command("/bin/sh")
            cmd.arg("-c")
            cmd.arg("exit 0")
            cmd.stdin(Stdio.NULL)
            cmd.stdout(Stdio.NULL)
            cmd.stderr(Stdio.NULL)
            var child = cmd.spawn(io)
            var cpid = child.id()
            var st = child.wait(io)
            assert_true(st.success())
            assert_equal(st.code().value(), Int32(0))
            _assert_not_zombie(cpid)

        # 2. Slow exit with sibling fiber running concurrently
        with io.scope() as grp:
            var ticked = 0
            var ticked_ptr = Pointer(to=ticked).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()

            def _ticker(
                mut cio: FiberIo[DefaultProactor], arg: Int
            ) raises IoError {var ticked_ptr}:
                for _ in range(3):
                    cio.sleep(Duration.ms(10))
                    ticked_ptr[] += 1

            grp[].spawn(io, 0, _ticker)
            var scmd = Command("/bin/sleep")
            scmd.arg("0.04")
            scmd.stdin(Stdio.NULL)
            scmd.stdout(Stdio.NULL)
            scmd.stderr(Stdio.NULL)
            var schild = scmd.spawn(io)
            var spid = schild.id()
            var sst = schild.wait(io)
            assert_true(sst.success())
            _assert_not_zombie(spid)
            grp[].join_all_raising(io)
            assert_true(ticked >= 1)

        # 3. Live async `wait_stoppable` cancelled in-flight by sibling fiber (`pidfd` / `EVFILT_PROC` cancelled cleanly)
        with io.scope() as grp2:
            var ss = StopSource()
            var ss_ptr = Pointer(to=ss).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()

            def _canceler(
                mut cio: FiberIo[DefaultProactor], arg: Int
            ) raises IoError {var ss_ptr}:
                cio.sleep(Duration.ms(15))
                _ = ss_ptr[].request_stop(cio.worker())

            grp2[].spawn(io, 0, _canceler)

            var lcmd = Command("/bin/sleep")
            lcmd.arg("30")
            lcmd.stdin(Stdio.NULL)
            lcmd.stdout(Stdio.NULL)
            lcmd.stderr(Stdio.NULL)
            var lchild = lcmd.spawn(io)
            var lpid = lchild.id()
            var stopped = False
            try:
                _ = lchild.wait_stoppable(io, ss.token())
            except err:
                stopped = err == IoError.STOPPED
            assert_true(stopped)
            assert_true(Bool(lchild.try_wait()))
            _assert_not_zombie(lpid)
            grp2[].join_all_raising(io)
            _ = ss

        return 1

    var ok = exec.run_fiber(_entry)
    assert_equal(ok, 1)
    assert_true(_verify_zero_leaks(shard.proactor_ptr()))
    var fds_with_shard_after = _count_open_fds()
    assert_equal(fds_with_shard_after, fds_with_shard_before)
    _ = exec^
    _ = shard^

    var fds_after = _count_open_fds()
    assert_equal(fds_after, fds_before)


def test_async_stdio_preserves_fd_flags_and_fds() raises:
    """Gap 2.7: `async_stdin`/`async_stdout`/`async_stderr` save and restore `O_NONBLOCK` without closing FDs 0/1/2.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var io = ProactorIo(shard)

    var fl0_before = fcntl(c_int(0), F_GETFL, 0)
    var fl1_before = fcntl(c_int(1), F_GETFL, 0)
    var fl2_before = fcntl(c_int(2), F_GETFL, 0)
    assert_true(fl0_before >= 0)
    assert_true(fl1_before >= 0)
    assert_true(fl2_before >= 0)

    var p_in = async_stdin()
    assert_equal(p_in.fd, Int32(0))
    assert_true((fcntl(c_int(0), F_GETFL, 0) & O_NONBLOCK) != 0)
    p_in.close(io)
    assert_equal(fcntl(c_int(0), F_GETFL, 0), fl0_before)
    assert_true(fcntl(c_int(0), _F_GETFD, 0) >= 0)

    var p_out = async_stdout()
    assert_equal(p_out.fd, Int32(1))
    assert_true((fcntl(c_int(1), F_GETFL, 0) & O_NONBLOCK) != 0)
    p_out.close(io)
    assert_equal(fcntl(c_int(1), F_GETFL, 0), fl1_before)
    assert_true(fcntl(c_int(1), _F_GETFD, 0) >= 0)

    with async_stderr().closing(io) as p_err:
        assert_equal(rebind[Int32](p_err[].fd), Int32(2))
        assert_true((fcntl(c_int(2), F_GETFL, 0) & O_NONBLOCK) != 0)
    assert_equal(fcntl(c_int(2), F_GETFL, 0), fl2_before)
    assert_true(fcntl(c_int(2), _F_GETFD, 0) >= 0)

    _ = io
    _ = shard^


def test_p1_6c_process_dual_pipe_event_driven_and_command_env_cwd() raises:
    """P1-6c:
    1) `Child.wait_with_output` drains large (>128 KiB) simultaneous stdout +
       stderr without deadlocking or 100us sleep-polling on both `ProactorIo`
       and `FiberIo`.
    2) `Command.env`, `Command.env_clear`, and `Command.current_dir` configure
       child environment and working directory without mutating parent cwd."""
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    # 1. Dual-pipe large simultaneous stdout + stderr on ProactorIo (IoSelect)
    var shard_p = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard_p)
    var sh_script = String(
        "i=0; while [ $i -lt 2048 ]; do printf"
        " 'OUT-0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\\n';"
        " printf"
        " 'ERR-fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210\\n'"
        " >&2; i=$((i + 1)); done"
    )
    var out_p = (
        Command("/bin/sh").with_arg("-c").with_arg(sh_script).output(pio)
    )
    assert_true(out_p.status.success())
    assert_equal(len(out_p.stdout), 2048 * 69)
    assert_equal(len(out_p.stderr), 2048 * 69)

    # 2. Command.env / env_clear / current_dir on ProactorIo
    var env_out = (
        Command("/bin/sh")
        .with_arg("-c")
        .with_arg('printf \'%s|%s\' "$PERNO_P1_ENV_A" "$PERNO_P1_ENV_B"')
        .with_env("PERNO_P1_ENV_A", "alpha")
        .with_env("PERNO_P1_ENV_B", "beta")
        .with_env("PERNO_P1_ENV_A", "alpha-override")
        .output(pio)
    )
    assert_true(env_out.status.success())
    assert_equal(env_out.stdout_string(), String("alpha-override|beta"))

    var cleared_out = (
        Command("/usr/bin/env")
        .with_env_clear()
        .with_env("ONLY_THIS", "yes42")
        .output(pio)
    )
    assert_true(cleared_out.status.success())
    var cleared_str = cleared_out.stdout_string()
    assert_true("ONLY_THIS=yes42" in cleared_str)
    assert_true("HOME=" not in cleared_str)

    var cwd_out = (
        Command("/bin/pwd").with_arg("-P").with_current_dir("/tmp").output(pio)
    )
    assert_true(cwd_out.status.success())
    var cwd_str = String(cwd_out.stdout_string().strip())
    assert_true(cwd_str == "/tmp" or cwd_str == "/private/tmp")

    # 3. Dual-pipe large simultaneous stdout + stderr + env + current_dir on FiberIo
    var shard_f = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec_f = FiberExecutor(shard_f)

    def _fiber_proc_body(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm sh_script} -> Int:
        var out_f = (
            Command("/bin/sh")
            .with_arg("-c")
            .with_arg(sh_script)
            .with_env("PERNO_FIBER_ENV", "ok")
            .with_current_dir("/tmp")
            .output(io)
        )
        assert_true(out_f.status.success())
        assert_equal(len(out_f.stdout), 2048 * 69)
        assert_equal(len(out_f.stderr), 2048 * 69)
        return len(out_f.stdout) + len(out_f.stderr)

    assert_equal(exec_f.run_fiber(_fiber_proc_body), 2 * 2048 * 69)

    _ = exec_f^
    _ = shard_f^
    _ = pio
    _ = shard_p^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
