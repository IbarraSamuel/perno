"""Gap 2.2, 11.4, 11.8 Test Suite: IPv6 UdpSocket, UdpHandle []-free ergonomics, and zero-alloc batch UDP."""

from std.collections import Array, Span
from std.ffi import OwnedDLHandle
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.os import getenv
from std.sys import size_of
from std.testing import TestSuite, assert_equal, assert_true

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io.tcp import SockAddr
from perno.io.traits import Io, ProactorIo
from perno.io.udp import UdpHandle, UdpSocket
from perno.proactor import DefaultProactor
from perno.proactor.sim import SimFaultConfig, SimProactor
from perno.proactor.traits import ProactorConfig
from perno.sched.worker import CoreShard
from perno.sys.socket import AF_INET6
from tests.support.alloc_spy_guard import assert_alloc_spy_required


struct _ThreadAllocSpy(Deinitable, not Movable):
    var active: Bool
    var _thread_spy: Bool
    var _dl: Optional[OwnedDLHandle]

    def __init__(out self) raises:
        var require_spy = getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1"
        var preload_set = (
            getenv("DYLD_INSERT_LIBRARIES", "") != ""
            or getenv("LD_PRELOAD", "") != ""
        )
        if not require_spy and not preload_set:
            self.active = False
            self._thread_spy = False
            self._dl = None
            return
        var dl = OwnedDLHandle()
        var thread_spy = dl.check_symbol(
            "perno_alloc_spy_thread_count"
        ) and dl.check_symbol("perno_alloc_spy_thread_reset")
        var spy_active = thread_spy or (
            dl.check_symbol("perno_alloc_spy_count")
            and dl.check_symbol("perno_alloc_spy_reset")
        )
        assert_alloc_spy_required(spy_active)
        self.active = spy_active
        self._thread_spy = thread_spy
        self._dl = Optional(dl^)

    def reset(self) raises:
        if self.active:
            var f = (
                self._dl.value()
                .get_function[NoneType](
                    "perno_alloc_spy_thread_reset"
                ) if self._thread_spy else self._dl.value()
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
            ) if self._thread_spy else self._dl.value()
            .get_function[UInt64]("perno_alloc_spy_count")
        )
        return f()


def test_legacy_udp_ipv6_bind_and_unbound() raises:
    """Gap 2.2 & 11.8: Legacy no-io UdpSocket.bind dispatches dynamically on addr.family() (AF_INET6) and UdpSocket.unbound accepts family.
    """
    assert_equal(size_of[UdpHandle[MutUnsafeUntrackedOrigin]](), 8)

    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard)

    var srv_raw = UdpSocket.bind(SockAddr.ipv6_loopback(0))
    var cli_raw = UdpSocket.unbound(Int32(AF_INET6))
    with srv_raw^.closing(pio) as srv:
        with cli_raw^.closing(pio) as cli:
            var srv_addr = srv.local_addr()
            assert_true(srv_addr.is_ipv6())
            assert_true(srv_addr.port() > UInt16(0))
            assert_equal(srv[].fd, srv.fd())

            var n_tx = cli.send_to(pio, StaticString("v6-legacy"), srv_addr)
            assert_equal(n_tx, 9)

            var rx = Array[UInt8, 32](fill=UInt8(0))
            var got = srv.recv_from(pio, Span(rx))
            assert_equal(got[0], 9)
            assert_true(got[1].is_ipv6())
            assert_equal(rx[0], UInt8(ord("v")))
            assert_equal(rx[8], UInt8(ord("y")))

    _ = pio
    _ = shard^


def test_udp_handle_bracket_free_and_ipv6_fiber_roundtrip() raises:
    """Gap 2.2 & 11.4: UdpHandle []-free forwarding and legacy s[].* compatibility over IPv6 [::1] in FiberIo.
    """
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _run(mut io: FiberIo[DefaultProactor]) raises -> Int:
        with UdpSocket.bind(io, SockAddr.ipv6_loopback(0)).closing(io) as srv:
            with UdpSocket.bind(io, SockAddr.ipv6_loopback(0)).closing(
                io
            ) as cli:
                var srv_addr = srv.local_addr(io)
                var cli_addr = cli.local_addr(io)
                assert_true(srv_addr.is_ipv6())
                assert_true(cli_addr.is_ipv6())

                # []-free send_to & recv_from
                assert_equal(
                    cli.send_to(io, StaticString("hello-v6"), srv_addr), 8
                )
                var rx = Array[UInt8, 16](fill=UInt8(0))
                var res = srv.recv_from(io, Span(rx))
                assert_equal(res[0], 8)
                assert_equal(res[1].port(), cli_addr.port())
                assert_equal(rx[0], UInt8(ord("h")))
                assert_equal(rx[7], UInt8(ord("6")))

                # Legacy s[].* compatibility
                assert_equal(
                    srv[].send_to(io, StaticString("ack-v6"), cli_addr), 6
                )
                var rx2 = Array[UInt8, 16](fill=UInt8(0))
                var res2 = cli[].recv_from_timeout(
                    io, Span(rx2), Duration.secs(2)
                )
                assert_equal(res2[0], 6)
                assert_equal(rx2[0], UInt8(ord("a")))
                assert_equal(rx2[5], UInt8(ord("6")))
                return 1

    assert_equal(exec.run_fiber(_run), 1)
    _ = exec^
    _ = shard^


def _verify_batch_roundtrip[
    I: Io
](
    mut io: I,
    bind_addr: SockAddr,
    spy_ptr: MutPointer[_ThreadAllocSpy, MutUnsafeUntrackedOrigin],
    check_zero_alloc: Bool,
) raises:
    with UdpSocket.bind(io, bind_addr).closing(io) as srv:
        with UdpSocket.bind(io, bind_addr).closing(io) as cli:
            var srv_addr = srv.local_addr(io)
            var cli_addr = cli.local_addr(io)

            var tx0: Array[UInt8, 8] = [0x10, 0x11, 0x12, 0x13, 0, 0, 0, 0]
            var tx1: Array[UInt8, 8] = [0x20, 0x21, 0x22, 0x23, 0x24, 0, 0, 0]
            var tx2: Array[UInt8, 8] = [
                0x30,
                0x31,
                0x32,
                0x33,
                0x34,
                0x35,
                0,
                0,
            ]
            var tx3: Array[UInt8, 8] = [
                0x40,
                0x41,
                0x42,
                0x43,
                0x44,
                0x45,
                0x46,
                0,
            ]
            var tx4: Array[UInt8, 8] = [0x50, 0x51, 0x52, 0, 0, 0, 0, 0]
            var tx5: Array[UInt8, 8] = [0x60, 0x61, 0x62, 0x63, 0, 0, 0, 0]

            var tx_spans = Array[Span[UInt8, MutUnsafeUntrackedOrigin], 6](
                fill=Span[UInt8, MutUnsafeUntrackedOrigin]()
            )
            tx_spans[0] = Span(tx0)[0:4].unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            tx_spans[1] = Span(tx1)[0:5].unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            tx_spans[2] = Span(tx2)[0:6].unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            tx_spans[3] = Span(tx3)[0:7].unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            tx_spans[4] = Span(tx4)[0:3].unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            tx_spans[5] = Span(tx5)[0:4].unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()

            var dsts = Array[SockAddr, 6](fill=srv_addr.copy())

            var rx0 = Array[UInt8, 16](fill=UInt8(0))
            var rx1 = Array[UInt8, 16](fill=UInt8(0))
            var rx2 = Array[UInt8, 16](fill=UInt8(0))
            var rx3 = Array[UInt8, 16](fill=UInt8(0))
            var rx4 = Array[UInt8, 16](fill=UInt8(0))
            var rx5 = Array[UInt8, 16](fill=UInt8(0))

            var rx_spans = Array[
                Span[mut=True, UInt8, MutUnsafeUntrackedOrigin], 6
            ](fill=Span[mut=True, UInt8, MutUnsafeUntrackedOrigin]())
            rx_spans[0] = Span(rx0).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            rx_spans[1] = Span(rx1).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            rx_spans[2] = Span(rx2).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            rx_spans[3] = Span(rx3).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            rx_spans[4] = Span(rx4).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            rx_spans[5] = Span(rx5).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()

            var out_lens = Array[Int, 6](fill=0)
            var out_addrs = Array[SockAddr, 6](fill=SockAddr())

            # Validation checks: empty batch returns 0, short output spans raise INVAL
            assert_equal(
                cli.send_batch(io, Span(tx_spans)[0:0], Span(dsts)[0:0]), 0
            )
            assert_equal(
                srv.recv_batch(
                    io,
                    Span(rx_spans)[0:0],
                    Span(out_lens)[0:0],
                    Span(out_addrs)[0:0],
                ),
                0,
            )
            var bad_lens_err = False
            try:
                _ = srv.recv_batch(
                    io, Span(rx_spans), Span(out_lens)[0:2], Span(out_addrs)
                )
            except err:
                bad_lens_err = String(err) == String(IoError.INVAL)
            assert_true(bad_lens_err)

            var bad_addrs_err = False
            try:
                _ = cli.send_batch(io, Span(tx_spans), Span(dsts)[0:2])
            except err:
                bad_addrs_err = String(err) == String(IoError.INVAL)
            assert_true(bad_addrs_err)

            # Warmup 1 single-destination batch before arming alloc_spy
            var warm_tx = cli.send_batch(io, Span(tx_spans)[0:1], srv_addr)
            assert_equal(warm_tx, 1)
            var warm_rx = srv.recv_batch(
                io,
                Span(rx_spans)[0:1],
                Span(out_lens)[0:1],
                Span(out_addrs)[0:1],
            )
            assert_equal(warm_rx, 1)
            assert_equal(out_lens[0], 4)

            if check_zero_alloc:
                spy_ptr[].reset()

            var sent_total = 0
            while sent_total < 6:
                sent_total += cli.send_batch(
                    io, Span(tx_spans)[sent_total:6], Span(dsts)[sent_total:6]
                )
            assert_equal(sent_total, 6)

            var got_total = 0
            while got_total < 6:
                got_total += srv.recv_batch(
                    io,
                    Span(rx_spans)[got_total:6],
                    Span(out_lens)[got_total:6],
                    Span(out_addrs)[got_total:6],
                )
            assert_equal(got_total, 6)

            if check_zero_alloc:
                var allocs = spy_ptr[].count()
                assert_equal(allocs, UInt64(0))

            var expected_lens = [4, 5, 6, 7, 3, 4]
            for i in range(6):
                assert_equal(out_lens[i], expected_lens[i])
                assert_equal(out_addrs[i].port(), cli_addr.port())
            assert_equal(rx0[0], UInt8(0x10))
            assert_equal(rx1[4], UInt8(0x24))
            assert_equal(rx2[5], UInt8(0x35))
            assert_equal(rx3[6], UInt8(0x46))
            assert_equal(rx4[2], UInt8(0x52))
            assert_equal(rx5[3], UInt8(0x63))

            _ = tx0
            _ = tx1
            _ = tx2
            _ = tx3
            _ = tx4
            _ = tx5
            _ = rx0
            _ = rx1
            _ = rx2
            _ = rx3
            _ = rx4
            _ = rx5


def test_udp_batch_send_recv_zero_alloc_ipv4_and_ipv6() raises:
    """Gap 2.2: Batch UDP send_batch/recv_batch on IPv4 & IPv6 [::1] with PERNO_REQUIRE_ALLOC_SPY=1 (alloc_spy == 0).
    """
    var spy = _ThreadAllocSpy()
    var spy_ptr = Pointer(to=spy).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    # 1. ProactorIo[DefaultProactor]: IPv4 + IPv6 batch with alloc_spy == 0
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    _verify_batch_roundtrip(pio, SockAddr.localhost(0), spy_ptr, True)
    _verify_batch_roundtrip(pio, SockAddr.ipv6_loopback(0), spy_ptr, True)
    _ = pio
    _ = shard^

    # 2. FiberIo[DefaultProactor]: IPv6 batch with alloc_spy == 0
    var f_shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var f_exec = FiberExecutor(f_shard)

    def _run_fiber(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm spy_ptr} -> Int:
        _verify_batch_roundtrip(io, SockAddr.ipv6_loopback(0), spy_ptr, True)
        return 1

    assert_equal(f_exec.run_fiber(_run_fiber), 1)
    _ = f_exec^
    _ = f_shard^
    _ = spy


def test_udp_batch_sim_proactor_dst() raises:
    """Gap 2.2: Deterministic batch UDP send_batch/recv_batch on SimProactor DST.
    """
    var spy = _ThreadAllocSpy()
    var spy_ptr = Pointer(to=spy).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    var cfg = ProactorConfig(
        seed=UInt64(0x2201),
        sim_faults=SimFaultConfig(min_delay_ns=500, max_delay_ns=2_000),
    )
    var s1 = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    var pio = ProactorIo(s1)
    _verify_batch_roundtrip(pio, SockAddr.localhost(0), spy_ptr, False)
    s1.proactor_ref().assert_invariants(strict_fds=True)
    _ = pio
    _ = s1^

    var s2 = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    var exec = FiberExecutor(s2)

    def _run_sim_fiber(
        mut io: FiberIo[SimProactor],
    ) raises {imm spy_ptr} -> Int:
        _verify_batch_roundtrip(io, SockAddr.localhost(0), spy_ptr, False)
        return 1

    assert_equal(exec.run_fiber(_run_sim_fiber), 1)
    s2.proactor_ref().assert_invariants(strict_fds=True)
    _ = exec^
    _ = s2^
    _ = spy


def test_p2_21a_udp_unbound_ipv6_via_io() raises:
    """P2-21a: `UdpSocket.unbound(io, AF_INET6)` & `UdpSocket.unbound_v6(io)` work across
    live POSIX (`ProactorIo`/`FiberIo`) and `SimProactor` DST while keeping `unbound(io)` IPv4 default.
    """
    # 1. Live ProactorIo[DefaultProactor]: unbound(io, AF_INET6), unbound_v6(io), default unbound(io) IPv4
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var pio = ProactorIo(shard)
    with UdpSocket.bind(pio, SockAddr.ipv6_loopback(0)).closing(pio) as srv6:
        var srv6_addr = srv6.local_addr(pio)
        assert_true(srv6_addr.is_ipv6())
        with UdpSocket.unbound(pio, Int32(AF_INET6)).closing(pio) as cli6:
            assert_equal(
                cli6.send_to(pio, StaticString("v6-pio"), srv6_addr), 6
            )
            var rx = Array[UInt8, 16](fill=UInt8(0))
            var got = srv6.recv_from(pio, Span(rx))
            assert_equal(got[0], 6)
            assert_true(got[1].is_ipv6())
            assert_equal(rx[0], UInt8(ord("v")))
            assert_equal(rx[5], UInt8(ord("o")))
        with UdpSocket.unbound_v6(pio).closing(pio) as cli6b:
            assert_equal(
                cli6b.send_to(pio, StaticString("v6-hlp"), srv6_addr), 6
            )
            var rx2 = Array[UInt8, 16](fill=UInt8(0))
            var got2 = srv6.recv_from(pio, Span(rx2))
            assert_equal(got2[0], 6)
            assert_true(got2[1].is_ipv6())
    # Default IPv4 backward compatibility
    with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as srv4:
        var srv4_addr = srv4.local_addr(pio)
        with UdpSocket.unbound(pio).closing(pio) as cli4:
            assert_equal(cli4.send_to(pio, StaticString("v4-ok"), srv4_addr), 5)
            var rx4 = Array[UInt8, 16](fill=UInt8(0))
            var got4 = srv4.recv_from(pio, Span(rx4))
            assert_equal(got4[0], 5)
            assert_true(not got4[1].is_ipv6())
    _ = pio
    _ = shard^

    # 2. Live FiberIo[DefaultProactor]
    var fshard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var fexec = FiberExecutor(fshard)

    def _run_v6_fiber(mut io: FiberIo[DefaultProactor]) raises -> Int:
        with UdpSocket.bind(io, SockAddr.ipv6_loopback(0)).closing(io) as srv:
            var srv_addr = srv.local_addr(io)
            with UdpSocket.unbound_v6(io).closing(io) as cli:
                assert_equal(
                    cli.send_to(io, StaticString("fib-v6"), srv_addr), 6
                )
                var rx = Array[UInt8, 16](fill=UInt8(0))
                var got = srv.recv_from(io, Span(rx))
                assert_equal(got[0], 6)
                assert_true(got[1].is_ipv6())
        return 1

    assert_equal(fexec.run_fiber(_run_v6_fiber), 1)
    _ = fexec^
    _ = fshard^

    # 3. SimProactor DST (`ProactorIo[SimProactor]` + `FiberIo[SimProactor]`, strict_fds=True)
    var s1 = CoreShard[SimProactor](shard_id=UInt16(0))
    var spio = ProactorIo(s1)
    with UdpSocket.bind(spio, SockAddr.ipv6_loopback(0)).closing(spio) as srv:
        var srv_addr = srv.local_addr(spio)
        assert_true(srv_addr.is_ipv6())
        with UdpSocket.unbound(spio, Int32(AF_INET6)).closing(spio) as cli:
            assert_equal(cli.send_to(spio, StaticString("sim-v6"), srv_addr), 6)
            var rx = Array[UInt8, 16](fill=UInt8(0))
            var got = srv.recv_from(spio, Span(rx))
            assert_equal(got[0], 6)
            assert_true(got[1].is_ipv6())
    s1.proactor_ref().assert_invariants(strict_fds=True)
    _ = spio
    _ = s1^

    var s2 = CoreShard[SimProactor](shard_id=UInt16(0))
    var sexec = FiberExecutor(s2)

    def _run_sim_v6(mut io: FiberIo[SimProactor]) raises -> Int:
        with UdpSocket.bind(io, SockAddr.ipv6_loopback(0)).closing(io) as srv:
            var srv_addr = srv.local_addr(io)
            with UdpSocket.unbound_v6(io).closing(io) as cli:
                assert_equal(
                    cli.send_to(io, StaticString("sf-v6"), srv_addr), 5
                )
                var rx = Array[UInt8, 16](fill=UInt8(0))
                var got = srv.recv_from(io, Span(rx))
                assert_equal(got[0], 5)
                assert_true(got[1].is_ipv6())
        return 1

    assert_equal(sexec.run_fiber(_run_sim_v6), 1)
    s2.proactor_ref().assert_invariants(strict_fds=True)
    _ = sexec^
    _ = s2^


def test_p2_21a_udp_recv_batch_sim_no_1ms_clock_advance() raises:
    """P2-21a: `UdpSocket.recv_batch` on `SimProactor` drains queued datagrams without
    spuriously advancing virtual clock by 1 ms on partial batches, and waits event-driven when empty.
    """
    var cfg = ProactorConfig(
        seed=UInt64(0x21A0),
        sim_faults=SimFaultConfig(min_delay_ns=500, max_delay_ns=2_000),
    )

    # 1. Partial batch on ProactorIo[SimProactor] (2 datagrams into 6 slots, then 1 into 6 slots)
    var s1 = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    var pio = ProactorIo(s1)
    with UdpSocket.bind(pio, SockAddr.localhost(0)).closing(pio) as srv:
        with UdpSocket.unbound(pio).closing(pio) as cli:
            var srv_addr = srv.local_addr(pio)
            assert_equal(cli.send_to(pio, StaticString("pkt1"), srv_addr), 4)
            assert_equal(cli.send_to(pio, StaticString("pkt22"), srv_addr), 5)

            var rx0 = Array[UInt8, 16](fill=UInt8(0))
            var rx1 = Array[UInt8, 16](fill=UInt8(0))
            var rx2 = Array[UInt8, 16](fill=UInt8(0))
            var rx3 = Array[UInt8, 16](fill=UInt8(0))
            var rx4 = Array[UInt8, 16](fill=UInt8(0))
            var rx5 = Array[UInt8, 16](fill=UInt8(0))
            var rx_spans = Array[
                Span[mut=True, UInt8, MutUnsafeUntrackedOrigin], 6
            ](fill=Span[mut=True, UInt8, MutUnsafeUntrackedOrigin]())
            rx_spans[0] = Span(rx0).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            rx_spans[1] = Span(rx1).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            rx_spans[2] = Span(rx2).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            rx_spans[3] = Span(rx3).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            rx_spans[4] = Span(rx4).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            rx_spans[5] = Span(rx5).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var out_lens = Array[Int, 6](fill=0)
            var out_addrs = Array[SockAddr, 6](fill=SockAddr())

            var t0 = s1.proactor_ref().virtual_now_ns
            var got = srv.recv_batch(
                pio, Span(rx_spans), Span(out_lens), Span(out_addrs)
            )
            var t1 = s1.proactor_ref().virtual_now_ns
            assert_equal(got, 2)
            assert_equal(out_lens[0], 4)
            assert_equal(out_lens[1], 5)
            # Must NOT advance virtual clock by 1 ms (only <= max_delay_ns for first recv_from).
            assert_true(
                t1 - t0 <= UInt64(2_000),
                (
                    "recv_batch partial drain must not advance virtual clock by"
                    " 1 ms"
                ),
            )

            # Single datagram into 6 slots
            assert_equal(cli.send_to(pio, StaticString("one"), srv_addr), 3)
            var t2 = s1.proactor_ref().virtual_now_ns
            var got1 = srv.recv_batch(
                pio, Span(rx_spans), Span(out_lens), Span(out_addrs)
            )
            var t3 = s1.proactor_ref().virtual_now_ns
            assert_equal(got1, 1)
            assert_equal(out_lens[0], 3)
            assert_true(t3 - t2 <= UInt64(2_000))

            _ = rx0
            _ = rx1
            _ = rx2
            _ = rx3
            _ = rx4
            _ = rx5
    s1.proactor_ref().assert_invariants(strict_fds=True)
    _ = pio
    _ = s1^

    # 2. Event-driven wait on empty queue in FiberIo[SimProactor] (no 1ms overshoot)
    var s2 = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    var exec = FiberExecutor(s2)

    def _run_event_driven(mut io: FiberIo[SimProactor]) raises -> Int:
        with UdpSocket.bind(io, SockAddr.localhost(0)).closing(io) as srv:
            var srv_addr = srv.local_addr(io)
            with io.scope() as grp:

                def _sender(
                    mut sio: FiberIo[SimProactor], var dst: SockAddr
                ) raises:
                    # Yield once so receiver parks in `recv_from_waiters` (event-driven wait),
                    # without invoking a 1 ms TimingWheel sleep tick.
                    sio.yield_now()
                    with UdpSocket.unbound(sio).closing(sio) as cli:
                        _ = cli.send_to(sio, StaticString("a1"), dst)
                        _ = cli.send_to(sio, StaticString("b22"), dst)

                grp[].spawn(io, srv_addr^, _sender)

                var rx0 = Array[UInt8, 16](fill=UInt8(0))
                var rx1 = Array[UInt8, 16](fill=UInt8(0))
                var rx2 = Array[UInt8, 16](fill=UInt8(0))
                var rx3 = Array[UInt8, 16](fill=UInt8(0))
                var rx_spans = Array[
                    Span[mut=True, UInt8, MutUnsafeUntrackedOrigin], 4
                ](fill=Span[mut=True, UInt8, MutUnsafeUntrackedOrigin]())
                rx_spans[0] = Span(rx0).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                rx_spans[1] = Span(rx1).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                rx_spans[2] = Span(rx2).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                rx_spans[3] = Span(rx3).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var out_lens = Array[Int, 4](fill=0)
                var out_addrs = Array[SockAddr, 4](fill=SockAddr())

                var total = 0
                while total < 2:
                    total += srv.recv_batch(
                        io,
                        Span(rx_spans)[total:4],
                        Span(out_lens)[total:4],
                        Span(out_addrs)[total:4],
                    )
                assert_equal(total, 2)
                assert_equal(out_lens[0], 2)
                assert_equal(out_lens[1], 3)
                grp[].join_all_raising(io)
                _ = rx0
                _ = rx1
                _ = rx2
                _ = rx3
        return 1

    var t_start = s2.proactor_ref().virtual_now_ns
    assert_equal(exec.run_fiber(_run_event_driven), 1)
    var t_end = s2.proactor_ref().virtual_now_ns
    assert_true(
        t_end - t_start < UInt64(250_000),
        (
            "event-driven FiberIo recv_batch must not incur 1 ms virtual-clock"
            " advance"
        ),
    )
    s2.proactor_ref().assert_invariants(strict_fds=True)
    _ = exec^
    _ = s2^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
