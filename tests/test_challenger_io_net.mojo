"""Gate 2 Empirical Challenger Shard 2 Regression Tests.

Reproduces real bugs uncovered during adversarial Gate 2 probing:
1. `AsyncDnsResolver.resolve_into` (`perno/io/dns.mojo:985-995`, Gap 2.4):
   With default `family = AF_UNSPEC`, IPv4-only (or IPv6-only) hosts that return
   an empty `ANCOUNT=0` answer for the missing family never populate that
   family's cache slot, causing `hit4 >= 0 and hit6 >= 0` to stay False and
   forcing every subsequent `resolve_into` / `resolve` call to miss the cache,
   re-query the network, and violate `alloc_spy == 0` on cache hits.
2. `UnixStream.recv_fd` / `recv_fds` / `try_recv_fd` (`perno/io/unix.mojo:137,715,792`, Gap 2.3):
   When a peer sends more FDs than `len(out_fds)` (e.g. 3 FDs into `recv_fd`
   where `cap=1`), `recvmsg` externalizes the FDs into the receiver's FD table
   before truncating `cmsghdr` (`cmsg_len=24 > actual_ctrl_len=16`), and
   `_parse_scm_rights_fds` breaks on `offset + clen > actual_ctrl_len` without
   closing any of the externalized FDs before raising `IoError.NO_BUFS`, leaking
   all 3 FDs permanently.
"""

from std.collections import Array, List
from std.ffi import OwnedDLHandle, c_int
from std.memory import MutPointer, Pointer
from std.os import getenv
from std.sys import CompilationTarget
from std.testing import TestSuite, assert_equal, assert_true

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io import (
    AsyncDnsResolver,
    AsyncPipe,
    DNS_TYPE_A,
    SockAddr,
    UdpSocket,
    UnixStream,
)
from perno.proactor import DefaultProactor
from perno.sched.worker import CoreShard
from perno.sys.socket import fcntl
from tests.support.alloc_spy_guard import assert_alloc_spy_required


comptime _F_GETFD: c_int = 1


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


def _count_open_fds(limit: Int = 512) -> Int:
    var count = 0
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        for fd in range(limit):
            if fcntl(c_int(fd), _F_GETFD, 0) >= 0:
                count += 1
    return count


def test_regression_dns_v4only_af_unspec_ttl_cache_hit() raises:
    """Bug 2.4: `AsyncDnsResolver.resolve_into` with default `AF_UNSPEC` must hit the TTL cache with 0 network queries and `alloc_spy == 0` for IPv4-only hosts.
    """
    var spy = _ThreadAllocSpy()
    var spy_ptr = Pointer(to=spy).unsafe_origin_cast[MutUntrackedOrigin]()
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _entry(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm spy_ptr} -> Int:
        var udp_srv = UdpSocket.bind(io, SockAddr.loopback(0))
        var ns_port = udp_srv.local_addr(io).port()
        with udp_srv^.closing(io) as us:
            var queries = 0
            var q_ptr = Pointer(to=queries).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var srv_fd = us.fd()

            def _srv(
                mut sio: FiberIo[DefaultProactor], dummy: Int
            ) raises {var q_ptr, var srv_fd}:
                _ = dummy
                var u = UdpSocket(srv_fd)
                for _ in range(2):
                    var rx = Array[UInt8, 512](fill=UInt8(0))
                    var recvd = u.recv_from_timeout(
                        sio, Span(rx), Duration.secs(1)
                    )
                    var rlen = recvd[0]
                    var peer = recvd[1].copy()
                    q_ptr[] += 1
                    var pos = 12
                    while pos < rlen and rx[pos] != 0:
                        pos += 1 + Int(rx[pos])
                    pos += 1
                    var qtype = (UInt16(rx[pos]) << 8) | UInt16(rx[pos + 1])
                    var rsp = List[UInt8](capacity=rlen + 16)
                    for k in range(rlen):
                        rsp.append(rx[k])
                    rsp[2] = 0x81
                    rsp[3] = 0x80
                    if qtype == DNS_TYPE_A:
                        rsp[6] = 0
                        rsp[7] = 1
                        rsp.append(0xC0)
                        rsp.append(12)
                        rsp.append(0)
                        rsp.append(1)
                        rsp.append(0)
                        rsp.append(1)
                        rsp.append(0)
                        rsp.append(0)
                        rsp.append(0)
                        rsp.append(60)
                        rsp.append(0)
                        rsp.append(4)
                        rsp.append(10)
                        rsp.append(0)
                        rsp.append(0)
                        rsp.append(9)
                    else:
                        # Valid DNS NOERROR with ANCOUNT = 0 for AAAA
                        rsp[6] = 0
                        rsp[7] = 0
                    _ = u.send_to(sio, Span(rsp), peer)

            var resolver = AsyncDnsResolver(
                nameserver=SockAddr.loopback(ns_port),
                timeout=Duration.ms(250),
            )
            var out = List[SockAddr](capacity=8)
            with io.scope() as grp:
                grp[].spawn(io, 0, _srv)
                var got1 = resolver.resolve_into(
                    io, "v4only.internal", UInt16(80), out
                )
                assert_equal(got1, 1)
                grp[].join_all_raising(io)
            assert_equal(queries, 2)

            # Second lookup with default AF_UNSPEC must hit cache cleanly.
            spy_ptr[].reset()
            var q_before = queries
            var got2 = resolver.resolve_into(
                io, "v4only.internal", UInt16(80), out
            )
            var allocs2 = spy_ptr[].count()
            assert_equal(queries, q_before)
            assert_equal(allocs2, UInt64(0))
            assert_equal(got2, 1)
            assert_true(resolver.cache_hits >= 1)
        return 1

    assert_equal(exec.run_fiber(_entry), 1)
    _ = spy
    _ = exec^
    _ = shard^


def test_regression_scm_rights_overflow_zero_fd_leak() raises:
    """Bug 2.3: Receiving more `SCM_RIGHTS` FDs than `out_fds` capacity must raise `IoError.NO_BUFS` without leaking FDs.
    """
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var fds_before = _count_open_fds()
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _entry(mut io: FiberIo[DefaultProactor]) raises -> Int:
        var u0, u1 = UnixStream.pair(io)
        with u0^.closing(io) as sender:
            with u1^.closing(io) as receiver:
                var rp, wp = AsyncPipe.pair(io)
                with rp^.closing(io) as _:
                    with wp^.closing(io) as w2:
                        var three: Array[Int32, 3] = [w2.fd(), w2.fd(), w2.fd()]
                        sender.send_fds(io, Span(three), tag=UInt8(1))

                var overflow_err = False
                try:
                    _ = receiver.recv_fd(io)
                except err:
                    overflow_err = err == IoError.NO_BUFS
                assert_true(overflow_err)
        return 1

    assert_equal(exec.run_fiber(_entry), 1)
    _ = exec^
    _ = shard^
    assert_equal(_count_open_fds(), fds_before)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
