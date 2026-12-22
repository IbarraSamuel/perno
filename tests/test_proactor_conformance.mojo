"""Parameterized live `Proactor` conformance suite across Sim, Kqueue, Epoll, and io_uring (`12.6`).

Exercises the identical 6-pillar conformance matrix against every live `Proactor`
available on the current OS:
  1. Loopback TCP accept / connect / bidirectional send & recv
  2. Buffered receive (`recv_buffered`) + linear `BufLease` zero-leak verification
  3. Async file I/O (`write_all_at` / `sync_all` / `read_at`, incl. `BlockingFilePool`)
  4. Doorbell wake (`make_doorbell` / `wake()`)
  5. Event-driven proactor UDP (`send_to` / `recv_from` / timeout / stop cancel)
  6. Cancel race (parked `RecvSender` canceled via `StopToken`, zero stranded ops)
"""

from std.collections import Array
from std.ffi import c_int, external_call
from std.memory import MutPointer, Pointer
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true

from perno.core.combinators import WithStopToken
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.stop import StopSource
from perno.core.waker import PARK_PARKED, PARK_RUNNING
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io.fs import File, OpenOptions
from perno.io.tcp import RecvSender, SockAddr, TcpListener, TcpStream
from perno.io.traits import Io, ProactorIo
from perno.io.udp import UdpSocket
from perno.proactor.linux_epoll import (
    EpollProactor,
    LinuxProactorKind,
    probe_linux_proactor_kind,
)
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor, ProactorConfig, SimFaultConfig
from perno.sched.worker import CoreShard


def _getpid() -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["getpid", c_int]())
    else:
        return 0


def _unlink_best_effort(path: String):
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path.copy()
        _ = external_call["unlink", c_int](p.as_c_string_span())
        _ = p


def _verify_proactor_zero_leaks[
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


def _run_proactor_conformance[
    P: Proactor
](mut shard: CoreShard[P], file_path: String, is_os_file: Bool) raises:
    """Runs all 6 conformance pillars on a live `CoreShard[P]`."""
    var proactor_ptr = shard.proactor_ptr()

    # Pillar 1, 2, 3, 6 via FiberExecutor[P] (concurrent TCP, BufLease, File I/O, Cancel Race)
    var exec = FiberExecutor(shard)

    var file_path_ptr = Pointer(to=file_path).unsafe_origin_cast[
        ImmUnsafeUntrackedOrigin
    ]()

    def _fiber_pillars(
        mut io: FiberIo[P],
    ) raises {var proactor_ptr, imm file_path_ptr, imm is_os_file} -> Int:
        var passed = 0

        # Pillar 1: Loopback TCP accept + connect + bidirectional multi-chunk echo
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var laddr = listener[].local_addr()
            with io.scope() as grp:

                def _client_tcp(
                    mut cio: FiberIo[P], var target: SockAddr
                ) raises IoError:
                    with TcpStream.connect(cio, target).closing(cio) as cli:
                        _ = cli[].send_all(
                            cio, StaticString("conformance-ping-0123456789")
                        )
                        var reply = Array[UInt8, 16](fill=UInt8(0))
                        cli[].recv_exact(cio, Span(reply))
                        if reply[0] != UInt8(ord("P")) or reply[15] != UInt8(
                            ord("!")
                        ):
                            raise IoError.IO

                grp[].spawn(io, laddr^, _client_tcp)
                with listener[].accept(io).closing(io) as srv:
                    var rx = Array[UInt8, 27](fill=UInt8(0))
                    srv[].recv_exact(io, Span(rx))
                    if rx[0] != UInt8(ord("c")) or rx[26] != UInt8(ord("9")):
                        raise Error("TCP payload mismatch")
                    _ = srv[].send_all(io, StaticString("PONG-0123456789!"))
                grp[].join_all_raising(io)
            passed += 1

            # Pillar 2: recv_buffered + linear BufLease zero-leak round-trip
            var laddr2 = listener[].local_addr()
            with io.scope() as grp2:

                def _client_buf(
                    mut cio: FiberIo[P], var target: SockAddr
                ) raises IoError:
                    with TcpStream.connect(cio, target).closing(cio) as cli:
                        _ = cli[].send_all(
                            cio, StaticString("buffered-lease-ok")
                        )

                grp2[].spawn(io, laddr2^, _client_buf)
                with listener[].accept(io).closing(io) as srv:
                    var got_total = 0
                    var first_byte: UInt8 = 0
                    while got_total < 17:
                        var lease = io.io_recv_buffered(srv[].fd, UInt16(0))
                        with lease^.scope(io) as data:
                            if got_total == 0 and len(data) > 0:
                                first_byte = data[0]
                            got_total += len(data)
                    if got_total != 17 or first_byte != UInt8(ord("b")):
                        raise Error("BufLease payload mismatch")
                grp2[].join_all_raising(io)
            passed += 1

            # Pillar 6: Cancel race on parked RecvSender via StopToken
            var laddr3 = listener[].local_addr()
            with io.scope() as grp3:
                var ss = StopSource()
                var tok = ss.token()
                var ss_ptr = Pointer(to=ss).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()

                def _silent_client(
                    mut cio: FiberIo[P], var target: SockAddr
                ) raises IoError {var ss_ptr}:
                    with TcpStream.connect(cio, target).closing(cio) as cli:
                        cio.sleep(Duration.ms(5))
                        _ = ss_ptr[].request_stop(cio.worker())
                        cio.sleep(Duration.ms(10))
                        _ = cli

                grp3[].spawn(io, laddr3^, _silent_client)
                with listener[].accept(io).closing(io) as srv:
                    var buf = Array[UInt8, 32](fill=UInt8(0))
                    var stopped = False
                    try:
                        _ = io.async_op(
                            WithStopToken(
                                RecvSender[P](
                                    proactor_ptr[], srv[].fd, Span(buf)
                                ),
                                tok,
                            )
                        )
                    except err:
                        stopped = (
                            err == IoError.STOPPED or err == IoError.CANCELED
                        )
                    _ = buf
                    if not stopped:
                        raise Error("Cancel race did not cancel parked recv")
                grp3[].join_all_raising(io)
                _ = ss
            passed += 1

        # Pillar 3: Async File I/O (write_all_at -> sync_all -> read_at)
        var fpath = file_path_ptr[].copy()
        try:
            with File.open(io, fpath, OpenOptions.read_write_create()).closing(
                io
            ) as f:
                var wrote = f[].write_all_at(
                    io, Int64(0), StaticString("perno-conformance-file-data")
                )
                if wrote != 27:
                    raise Error("File write length mismatch")
                f[].sync_all(io)
                var rbuf = Array[UInt8, 27](fill=UInt8(0))
                var got = 0
                while got < 27:
                    var n = f[].read_at(
                        io,
                        Int64(got),
                        rbuf.unsafe_ptr().unsafe_offset(got),
                        27 - got,
                    )
                    if n <= 0:
                        raise Error("Unexpected file EOF")
                    got += n
                if rbuf[0] != UInt8(ord("p")) or rbuf[26] != UInt8(ord("a")):
                    raise Error("File read content mismatch")
                _ = rbuf
            passed += 1
        finally:
            if is_os_file:
                _unlink_best_effort(fpath)

        return passed

    assert_equal(exec.run_fiber(_fiber_pillars), 4)
    _ = exec^

    # Pillar 4: Doorbell wake (tests Dekker PARK_PARKED -> wake_fn -> PARK_RUNNING)
    var db = shard.doorbell()
    shard.park_state_ptr()[].store(PARK_PARKED)
    db.ring_if_parked()
    shard.park_state_ptr()[].store(PARK_RUNNING)
    _ = shard.run_one_tick()

    # Pillar 5: Event-driven ProactorIo UDP send_to / recv_from / timeout / stop
    var pio = ProactorIo(shard)
    with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as usrv:
        var uaddr = usrv[].local_addr()
        with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as ucli:
            var sent = ucli[].send_to(pio, StaticString("udp-conform"), uaddr)
            assert_equal(sent, 11)
            var urx = Array[UInt8, 32](fill=UInt8(0))
            var ugot = usrv[].recv_from(pio, Span(urx))
            assert_equal(ugot[0], 11)
            assert_equal(ugot[1].port(), ucli[].local_addr().port())
            assert_equal(urx[0], UInt8(ord("u")))
            assert_equal(urx[10], UInt8(ord("m")))

            var to_fired = False
            try:
                _ = usrv[].recv_from_timeout(pio, Span(urx), Duration.ms(10))
            except err:
                to_fired = err == IoError.TIMED_OUT
            assert_true(to_fired)

            var ss2 = StopSource()
            _ = ss2.request_stop(pio.worker())
            var st_fired = False
            try:
                _ = usrv[].recv_from_stoppable(pio, Span(urx), ss2.token())
            except err:
                st_fired = err == IoError.STOPPED
            assert_true(st_fired)
            _ = ss2
    _ = pio

    assert_true(
        _verify_proactor_zero_leaks(shard.proactor_ptr()),
        "Proactor conformance left leaked leases or inflight ops",
    )


def test_conformance_sim_proactor() raises:
    """Runs all 6 conformance pillars on `SimProactor` (clean + fault-injected).
    """
    var shard_clean = CoreShard[SimProactor](shard_id=UInt16(0))
    _run_proactor_conformance(
        shard_clean, String("/sim/conformance_clean.bin"), is_os_file=False
    )
    shard_clean.proactor_ref().assert_invariants(strict_fds=True)
    _ = shard_clean^

    var fault_cfg = ProactorConfig(
        seed=UInt64(0xC0FFEE_2026),
        sim_faults=SimFaultConfig(
            short_io_pct=30,
            reorder_pct=25,
            delayed_notif_pct=50,
            min_delay_ns=500,
            max_delay_ns=20_000,
        ),
    )
    var shard_fault = CoreShard[SimProactor](
        shard_id=UInt16(0), config=fault_cfg
    )
    _run_proactor_conformance(
        shard_fault, String("/sim/conformance_fault.bin"), is_os_file=False
    )
    shard_fault.proactor_ref().assert_invariants(strict_fds=True)
    _ = shard_fault^


def test_conformance_kqueue_proactor() raises:
    """Runs all 6 conformance pillars live on Darwin `KqueueProactor`."""
    comptime if not CompilationTarget.is_macos():
        return
    var shard = CoreShard[KqueueProactor](shard_id=UInt16(0))
    var path = "/tmp/perno_conform_kq_" + String(_getpid()) + ".bin"
    _run_proactor_conformance(shard, path, is_os_file=True)
    _ = shard^


def test_conformance_epoll_proactor_linux() raises:
    """Runs all 6 conformance pillars live on Linux `EpollProactor` (no `is_macos()` gate).
    """
    comptime if not CompilationTarget.is_linux():
        return
    var cfg = ProactorConfig(allow_epoll_fallback=True)
    var shard = CoreShard[EpollProactor](shard_id=UInt16(0), config=cfg)
    var path = "/tmp/perno_conform_epoll_" + String(_getpid()) + ".bin"
    _run_proactor_conformance(shard, path, is_os_file=True)
    _ = shard^


def test_conformance_io_uring_proactor_linux() raises:
    """Runs all 6 conformance pillars live on Linux `IoUringProactor` when kernel supports io_uring.
    """
    comptime if not CompilationTarget.is_linux():
        return
    var kind = probe_linux_proactor_kind(
        ProactorConfig(allow_epoll_fallback=True)
    )
    if kind != LinuxProactorKind.IO_URING:
        return
    var shard = CoreShard[IoUringProactor](shard_id=UInt16(0))
    var path = "/tmp/perno_conform_uring_" + String(_getpid()) + ".bin"
    _run_proactor_conformance(shard, path, is_os_file=True)
    _ = shard^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
