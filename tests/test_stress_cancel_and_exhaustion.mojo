"""Stress suite: 128-fiber cancel storm, OS FD-delta == 0 check, and buffer-pool saturation (`12.6`)."""

from std.collections import Array, List
from std.memory import MutPointer, Pointer
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true

from perno.core.combinators import WithStopToken
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import IntrusiveOpHeader, OpKind, OpStateCode
from perno.core.linear import BufLease, InFlightOp
from perno.core.stop import StopSource, StopToken
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io.process import AsyncPipe, Command
from perno.io.tcp import RecvSender, SockAddr, TcpListener, TcpStream
from perno.io.traits import Io, ProactorIo
from perno.io.udp import UdpSocket
from perno.proactor import DefaultProactor
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor, ProactorConfig, SimFaultConfig
from perno.sched.worker import CoreShard
from perno.sys.posix import (
    closedir as posix_closedir,
    dirent_name,
    opendir as posix_opendir,
    readdir as posix_readdir,
)


def _count_open_os_fds() raises -> Int:
    """Counts open OS file descriptors via `/dev/fd` (macOS) or `/proc/self/fd` (Linux).
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return 0
    var dir_path = String(
        "/dev/fd" if CompilationTarget.is_macos() else "/proc/self/fd"
    )
    var dirp = posix_opendir(dir_path)
    guard case .some(d) = dirp else:
        raise Error("Failed to open FD directory")
    var count = 0
    while True:
        var ent = posix_readdir(d)
        guard case .some(e) = ent else:
            break
        var name = dirent_name(e)
        if name != "." and name != "..":
            count += 1
    _ = posix_closedir(d)
    return count


def _default_verify_zero_leaks(
    p: MutPointer[DefaultProactor, MutUntrackedOrigin]
) -> Bool:
    comptime if CompilationTarget.is_macos():
        return p.unsafe_bitcast[KqueueProactor]()[].verify_zero_leaks()
    else:
        return p.unsafe_bitcast[IoUringProactor]()[].verify_zero_leaks()


def _default_active_leases(
    p: MutPointer[DefaultProactor, MutUntrackedOrigin]
) -> Int:
    comptime if CompilationTarget.is_macos():
        return p.unsafe_bitcast[KqueueProactor]()[].active_lease_total()
    else:
        return p.unsafe_bitcast[IoUringProactor]()[].active_lease_total()


def _run_128_fiber_cancel_storm[P: Proactor](mut shard: CoreShard[P]) raises:
    """Spawns 128 concurrent fibers under staggered `StopSource` cancellation.
    """
    var exec = FiberExecutor(shard)
    var proactor_ptr = shard.proactor_ptr()

    def _storm(mut io: FiberIo[P]) raises {var proactor_ptr} -> Int:
        var completed = 0
        var completed_ptr = Pointer(to=completed).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var ss = StopSource()
        var ss_ptr = Pointer(to=ss).unsafe_origin_cast[MutUntrackedOrigin]()

        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var laddr = listener[].local_addr()
            var laddr_ptr = Pointer(to=laddr).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            with io.scope() as grp:
                # 64 client/timer fibers + 64 server accept/recv fibers = 128 fibers!
                for i in range(64):
                    var tok = ss.token()

                    def _client_worker(
                        mut cio: FiberIo[P], var t: StopToken
                    ) raises IoError {
                        var completed_ptr,
                        var laddr_ptr,
                        var proactor_ptr,
                        imm i,
                    }:
                        if (i & 1) == 0:
                            cio.sleep(Duration.ms(1 + (i % 4)))
                            completed_ptr[] += 1
                        else:
                            var target = laddr_ptr[].copy()
                            try:
                                with TcpStream.connect(cio, target).closing(
                                    cio
                                ) as c:
                                    var b = Array[UInt8, 16](fill=UInt8(0))
                                    try:
                                        _ = cio.async_op(
                                            WithStopToken(
                                                RecvSender[P](
                                                    proactor_ptr[],
                                                    c[].fd,
                                                    Span(b),
                                                ),
                                                t,
                                            )
                                        )
                                    except _:
                                        pass
                                    _ = b
                            except _:
                                pass
                            completed_ptr[] += 1

                    grp[].spawn(io, tok^, _client_worker)

                    # Spawn paired server-side accepter/holder fiber (64 more = 128 total!)
                    var tok2 = ss.token()
                    var lfd = listener[].fd

                    def _srv_worker(
                        mut cio: FiberIo[P], var t: StopToken
                    ) raises IoError {
                        var completed_ptr,
                        var proactor_ptr,
                        imm i,
                        imm lfd,
                    }:
                        if (i & 1) == 0:
                            cio.sleep(Duration.ms(2 + (i % 5)))
                            completed_ptr[] += 1
                        else:
                            try:
                                var afd = cio.io_accept_stoppable(lfd, t)
                                var s = TcpStream[P.Fd](afd)
                                with s^.closing(cio) as cs:
                                    var b = Array[UInt8, 16](fill=UInt8(0))
                                    try:
                                        _ = cio.async_op(
                                            WithStopToken(
                                                RecvSender[P](
                                                    proactor_ptr[],
                                                    cs[].fd,
                                                    Span(b),
                                                ),
                                                t,
                                            )
                                        )
                                    except _:
                                        pass
                                    _ = b
                            except _:
                                pass
                            completed_ptr[] += 1

                    grp[].spawn(io, tok2^, _srv_worker)

                # Trigger global stop storm after letting fibers park on proactor
                io.sleep(Duration.ms(8))
                _ = ss_ptr[].request_stop(io.worker())
                grp[].join_all_raising(io)
            _ = laddr

        _ = ss
        return completed

    assert_equal(exec.run_fiber(_storm), 128)
    _ = exec^


def test_stress_128_fiber_cancel_storm_default_proactor() raises:
    """128-fiber cancel storm on host `DefaultProactor` with OS FD-delta == 0 check.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return
    var fds_before_shard = _count_open_os_fds()
    var shard = CoreShard(shard_id=UInt16(0))
    comptime if CompilationTarget.is_linux():
        # Trigger lazy `io_uring_setup()` before sampling the storm baseline so
        # the proactor's own `ring_fd` is excluded from the storm delta and
        # verified closed on teardown below.
        shard.proactor_ptr().unsafe_bitcast[
            IoUringProactor
        ]()[].ensure_shard_initialized()
    var fds_before_storm = _count_open_os_fds()
    _run_128_fiber_cancel_storm(shard)
    var fds_after_storm = _count_open_os_fds()
    assert_equal(
        fds_after_storm,
        fds_before_storm,
        "128-fiber cancel storm leaked OS file descriptors",
    )
    assert_true(_default_verify_zero_leaks(shard.proactor_ptr()))
    _ = shard^
    var fds_after_teardown = _count_open_os_fds()
    assert_equal(
        fds_after_teardown,
        fds_before_shard,
        "CoreShard teardown leaked proactor OS file descriptors",
    )


def test_stress_128_fiber_cancel_storm_sim_chaos() raises:
    """128-fiber cancel storm on `SimProactor` under `SimFaultConfig.chaos()`.
    """
    var cfg = ProactorConfig(
        seed=UInt64(0x5708_0128),
        sim_faults=SimFaultConfig(
            short_io_pct=30,
            reorder_pct=35,
            cancel_race_pct=30,
            delayed_notif_pct=50,
            min_delay_ns=500,
            max_delay_ns=30_000,
        ),
    )
    var shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    _run_128_fiber_cancel_storm(shard)
    shard.proactor_ref().assert_invariants(strict_fds=True)
    _ = shard^


def test_stress_os_fd_delta_zero_across_lifecycle() raises:
    """Verifies exact OS FD-delta == 0 across 25 cycles of TCP, UDP, AsyncPipe, and Command.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var shard = CoreShard(shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    # Warm up one cycle so any lazy pool/doorbell FDs are opened before baseline
    with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as _:
        pass
    var fds_before = _count_open_os_fds()

    for _ in range(25):
        # 1. TCP listener + stream loopback
        with TcpListener.bind(pio, SockAddr.localhost(0)).closing(pio) as l:
            with TcpStream.connect(pio, l[].local_addr()).closing(pio) as c:
                with l[].accept(pio).closing(pio) as s:
                    _ = c[].send_all(pio, StaticString("ok"))
                    var b = Array[UInt8, 2](fill=UInt8(0))
                    s[].recv_exact(pio, Span(b))

        # 2. UDP loopback
        with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as u1:
            with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as u2:
                _ = u2[].send_to(pio, StaticString("dg"), u1[].local_addr())
                var b = Array[UInt8, 4](fill=UInt8(0))
                _ = u1[].recv_from(pio, Span(b))

        # 3. AsyncPipe pair
        var rp, wp = AsyncPipe.pair(pio)
        with rp^.closing(pio) as r:
            with wp^.closing(pio) as w:
                w[].write_all(pio, StaticString("p"))
                var b = Array[UInt8, 4](fill=UInt8(0))
                _ = r[].read(pio, Span(b))

        # 4. Subprocess spawn + wait_with_output
        var out = Command("/bin/echo").with_arg("fd0").output(pio)
        assert_true(out.status.success())

    var fds_after = _count_open_os_fds()
    assert_equal(
        fds_after,
        fds_before,
        (
            "OS FD delta must be strictly 0 across TCP/UDP/Pipe/Subprocess"
            " lifecycle"
        ),
    )
    assert_true(_default_verify_zero_leaks(shard.proactor_ptr()))
    _ = pio
    _ = shard^


def test_stress_buffer_pool_saturation_and_recovery() raises:
    """Saturates a tiny 4-buffer `ProactorConfig` pool across concurrent fibers and verifies full recovery.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var tiny_cfg = ProactorConfig(pbuf_ring_entries=4, pbuf_size=256)
    var shard = CoreShard(shard_id=UInt16(0), config=tiny_cfg)
    var exec = FiberExecutor(shard)
    var proactor_ptr = shard.proactor_ptr()

    def _sat_body(
        mut io: FiberIo[],
    ) raises {var proactor_ptr} -> Int:
        var recovered_chunks = 0
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as l:
            var laddr = l[].local_addr()
            with io.scope() as grp:

                def _sender(
                    mut cio: FiberIo[], var target: SockAddr
                ) raises IoError:
                    with TcpStream.connect(cio, target).closing(cio) as cli:
                        for round in range(6):
                            var msg = Array[UInt8, 64](
                                fill=UInt8(ord("A") + round)
                            )
                            _ = cli[].send_all(cio, Span(msg))
                            cio.sleep(Duration.ms(4))

                grp[].spawn(io, laddr^, _sender)
                with l[].accept(io).closing(io) as srv:
                    # Acquire 4 linear BufLeases simultaneously (100% pool saturation!)
                    var l0 = io.io_recv_buffered(srv[].fd, UInt16(0))
                    recovered_chunks += 1
                    try:
                        var l1 = io.io_recv_buffered(srv[].fd, UInt16(0))
                        recovered_chunks += 1
                        try:
                            var l2 = io.io_recv_buffered(srv[].fd, UInt16(0))
                            recovered_chunks += 1
                            try:
                                var l3 = io.io_recv_buffered(
                                    srv[].fd, UInt16(0)
                                )
                                recovered_chunks += 1
                                # Pool is now 4/4 saturated!
                                var peak = _default_active_leases(proactor_ptr)
                                if peak != 4:
                                    l3^.release(io)
                                    raise Error("Expected 4/4 active leases")
                                # Release l3 & l2, then acquire 2 more to verify recycling & recovery
                                l3^.release(io)
                            except err:
                                l2^.release(io)
                                raise err
                            l2^.release(io)
                        except err:
                            l1^.release(io)
                            raise err
                        l1^.release(io)
                    except err:
                        l0^.release(io)
                        raise err
                    l0^.release(io)

                    # Drain remaining bytes after pool recovery (handles TCP coalescing cleanly)
                    while True:
                        try:
                            var lx = io.io_recv_buffered(srv[].fd, UInt16(0))
                            recovered_chunks += 1
                            lx^.release(io)
                        except err:
                            if err == IoError.EOF:
                                break
                            raise err
                grp[].join_all_raising(io)
        return recovered_chunks

    var chunks = exec.run_fiber(_sat_body)
    assert_true(chunks >= 5)
    assert_true(_default_verify_zero_leaks(shard.proactor_ptr()))
    assert_equal(_default_active_leases(shard.proactor_ptr()), 0)
    _ = exec^
    _ = shard^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
