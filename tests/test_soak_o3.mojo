"""Sustained `-O3 -D ASSERT=all` I/O, fiber, slab, and multi-shard compute soak test (`12.6`).

Asserts:
  1. Zero FD leaks across 1,000+ live `DefaultProactor` TCP/UDP/fiber cycles.
  2. Zero `BufLease` / `Proactor` / `SlabAllocator` leaks across 3,000+ `SimProactor`
     fiber + `RecvStream` + `IoGroup` + `TimingWheel` cycles.
  3. Bounded RSS growth (`ru_maxrss`) across 6,000+ total I/O and compute iterations.
"""

from std.collections import Array
from std.ffi import c_int, external_call
from std.memory import Pointer
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true

from perno import (
    Duration,
    FiberIo,
    IoGroup,
    Runtime,
    RuntimeConfig,
    SockAddr,
    TcpListener,
    TcpStream,
    UdpSocket,
)
from perno.spi import (
    CoreShard,
    FiberExecutor,
    ProactorIo,
    SimProactor,
    SlabAllocator,
)
from perno.core.traits import SendInt
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.traits import Proactor
from perno.sync.channels import CoreMpscChannel, CoreSpscChannel
from perno.sys.posix import RUSAGE_SELF, getrusage, rusage_t
from perno.sys.socket import close as sys_close


def _current_rss_kb() -> Int64:
    var ru = rusage_t()
    if getrusage(RUSAGE_SELF, Pointer(to=ru)) != 0:
        return 0
    comptime if CompilationTarget.is_macos():
        return ru.ru_maxrss // 1024
    else:
        return ru.ru_maxrss


def _probe_next_fd() -> Int32:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var fd = external_call["dup", c_int](c_int(0))
        if fd >= c_int(0):
            _ = sys_close(fd)
        return Int32(fd)
    else:
        return Int32(0)


def _proactor_verify_zero_leaks[P: Proactor](p: P) -> Bool:
    comptime match P:
        case == KqueueProactor:
            return rebind[KqueueProactor](p).verify_zero_leaks()
        case == IoUringProactor:
            return rebind[IoUringProactor](p).verify_zero_leaks()
        case == SimProactor:
            return rebind[SimProactor](p).verify_zero_leaks()
        case _:
            return True


def _proactor_active_lease_total[P: Proactor](p: P) -> Int:
    comptime match P:
        case == KqueueProactor:
            return rebind[KqueueProactor](p).active_lease_total()
        case == IoUringProactor:
            return rebind[IoUringProactor](p).active_lease_total()
        case == SimProactor:
            return rebind[SimProactor](p).active_lease_total()
        case _:
            return 0


def _soak_sim_fibers_and_slab(iters: Int) raises:
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor[SimProactor](shard)
    var slab = SlabAllocator(shard_id=UInt16(0))

    def _sim_cycle(mut io: FiberIo[SimProactor]) raises -> Int:
        var echoed = 0
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var addr = listener[].local_addr()
            with io.scope() as grp:

                def _cli(
                    mut cio: FiberIo[SimProactor], var target: SockAddr
                ) raises:
                    with TcpStream.connect(cio, target).closing(cio) as c:
                        _ = c[].send_all(cio, StaticString("SOAK-PING"))
                        var rx = Array[UInt8, 9](fill=UInt8(0))
                        c[].recv_exact(cio, Span(rx))
                        if rx[0] != UInt8(ord("S")) or rx[8] != UInt8(ord("G")):
                            raise Error("sim soak payload mismatch")

                grp[].spawn(io, addr^, _cli)
                with listener[].accept(io).closing(io) as srv:
                    var rstream = srv[].recv_stream()
                    if case .some(var chunk) = rstream.next_scoped(io):
                        with chunk^ as data:
                            echoed = srv[].send_all(io, data)
                    rstream^.cancel_and_drain(io)
                grp[].join_all_raising(io)
        io.sleep(Duration.us(10))
        return echoed

    for _ in range(iters):
        assert_equal(exec.run_fiber(_sim_cycle), 9)
        if case .some(ptr) = slab.alloc_class(2):
            slab.free_class(2, ptr)
        else:
            raise Error("SlabAllocator.alloc_class(2) failed during soak")

    assert_equal(_proactor_active_lease_total(shard.proactor_ref()), 0)
    assert_true(_proactor_verify_zero_leaks(shard.proactor_ref()))
    _ = slab^
    _ = exec^
    _ = shard^


def _soak_live_io_proactor[P: Proactor](iters: Int) raises:
    var shard = CoreShard[P](shard_id=UInt16(0))
    var exec = FiberExecutor[P](shard)

    def _live_cycle(mut io: FiberIo[P]) raises -> Int:
        var total = 0
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(
            io
        ) as listener:
            var addr = listener[].local_addr()
            with io.scope() as grp:

                def _cli(mut cio: FiberIo[P], var target: SockAddr) raises:
                    with TcpStream.connect(cio, target).closing(cio) as c:
                        _ = c[].send_all(cio, StaticString("LIVE-SOAK"))
                        var rx = Array[UInt8, 9](fill=UInt8(0))
                        c[].recv_exact(cio, Span(rx))
                        if rx[0] != UInt8(ord("L")) or rx[8] != UInt8(ord("K")):
                            raise Error("live tcp soak payload mismatch")

                grp[].spawn(io, addr^, _cli)
                with listener[].accept(io).closing(io) as srv:
                    var rstream = srv[].recv_stream()
                    if case .some(var chunk) = rstream.next_scoped(io):
                        with chunk^ as data:
                            total = srv[].send_all(io, data)
                    rstream^.cancel_and_drain(io)
                grp[].join_all_raising(io)

        with UdpSocket.bind(io, SockAddr.localhost(0)).closing(io) as u_srv:
            var uaddr = u_srv[].local_addr()
            with UdpSocket.unbound(io).closing(io) as u_cli:
                var sent = u_cli[].send_to(io, StaticString("UDP4"), uaddr)
                if sent != 4:
                    raise Error("live udp soak send_to mismatch")
                var ubuf = Array[UInt8, 8](fill=UInt8(0))
                var rec = u_srv[].recv_from(io, Span(ubuf))
                if rec[0] != 4 or ubuf[0] != UInt8(ord("U")):
                    raise Error("live udp soak recv_from mismatch")
                total += rec[0]

        return total

    for _ in range(iters):
        assert_equal(exec.run_fiber(_live_cycle), 9 + 4)

    assert_equal(_proactor_active_lease_total(shard.proactor_ref()), 0)
    assert_true(_proactor_verify_zero_leaks(shard.proactor_ref()))
    _ = exec^
    _ = shard^


def _soak_live_io(iters: Int) raises:
    comptime if CompilationTarget.is_macos():
        _soak_live_io_proactor[KqueueProactor](iters)
    elif CompilationTarget.is_linux():
        _soak_live_io_proactor[IoUringProactor](iters)


def _soak_compute_and_channels(iters: Int) raises:
    comptime ELEMS = 4096
    var data = List[Int](capacity=ELEMS)
    for i in range(ELEMS):
        data.append(i & 255)
    var data_ptr = data.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    var spsc = CoreSpscChannel[SendInt, 64]()
    var mpsc = CoreMpscChannel[SendInt]()
    var slab = SlabAllocator(shard_id=UInt16(0))

    with Runtime[SimProactor](RuntimeConfig(num_p_shards=2)) as rt:
        for round_idx in range(iters):

            def _chunk_add(lo: Int, hi: Int) {imm data_ptr}:
                for idx in range(lo, hi):
                    data_ptr[unsafe_offset=idx] += 1

            def _chunk_sum(lo: Int, hi: Int) {imm data_ptr} -> Int:
                var acc = 0
                for idx in range(lo, hi):
                    acc += data_ptr[unsafe_offset=idx]
                return acc

            def _merge(a: Int, b: Int) -> Int:
                return a + b

            if (round_idx & 15) == 0:
                rt[].parallel_for_chunks(0, ELEMS, 512, _chunk_add)
                var total = rt[].parallel_reduce(
                    0, ELEMS, 0, _chunk_sum, _merge
                )
                assert_true(total > 0)

            assert_true(spsc.try_send(SendInt(round_idx)))
            if case .some(v) = spsc.try_recv():
                assert_equal(v.value, round_idx)
            else:
                raise Error("SPSC soak missed item")

            assert_true(mpsc.send_slab(slab, SendInt(round_idx)))
            if case .some(mv) = mpsc.try_recv_slab(slab):
                assert_equal(mv.value, round_idx)
            else:
                raise Error("MPSC slab soak missed item")

    _ = slab^
    _ = mpsc^
    _ = spsc^
    _ = data^


def test_o3_assert_all_sustained_soak_bounded_rss_and_zero_leaks() raises:
    # 1. Warmup phase to settle one-time runtime/thread-pool/allocator pages.
    _soak_sim_fibers_and_slab(150)
    _soak_live_io(100)
    _soak_compute_and_channels(200)

    var fd_baseline = _probe_next_fd()
    var rss_baseline_kb = _current_rss_kb()
    assert_true(rss_baseline_kb > 0)

    # 2. Sustained multi-thousand-iteration soak (6,000+ iterations total).
    _soak_sim_fibers_and_slab(3000)
    _soak_live_io(1000)
    _soak_compute_and_channels(2000)

    var fd_after = _probe_next_fd()
    var rss_after_kb = _current_rss_kb()

    var fd_drift = fd_after - fd_baseline
    var rss_growth_kb = rss_after_kb - rss_baseline_kb
    var max_allowed_growth_kb: Int64 = (
        rss_baseline_kb // 2 if (rss_baseline_kb // 2) > 32_768 else 32_768
    )

    print(
        t"soak_o3: fd_baseline={fd_baseline} fd_after={fd_after}"
        t" rss_baseline_kb={rss_baseline_kb} rss_after_kb={rss_after_kb}"
        t" growth_kb={rss_growth_kb}"
    )

    assert_true(
        fd_drift <= Int32(4),
        String(t"FD leak detected in soak: {fd_baseline} -> {fd_after}"),
    )
    assert_true(
        rss_growth_kb <= max_allowed_growth_kb,
        String(
            t"Unbounded RSS growth in soak: {rss_growth_kb} KiB >"
            t" {max_allowed_growth_kb} KiB"
        ),
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
