"""Gap 2.4 & 2.6 Test Suite: Pool-backed DNS & Async FS + RFC 1035 AsyncDnsResolver + io_uring Path SQEs."""

from std.collections import Array, List
from std.ffi import OwnedDLHandle, c_int, external_call
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.os import getenv
from std.sys import CompilationTarget, size_of
from std.time import sleep as std_sleep
from std.testing import TestSuite, assert_equal, assert_false, assert_true

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import IntrusiveOpHeader, OpStateCode, WorkerHandle
from perno.core.stop import StopSource, StopToken
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.mem.clock import CalibratedClock
from perno.io import (
    AsyncDnsResolver,
    DNS_TYPE_A,
    DNS_TYPE_AAAA,
    File,
    Io,
    IoGroup,
    OpenOptions,
    ProactorIo,
    SockAddr,
    TcpListener,
    TcpStream,
    UdpSocket,
    create_dir,
    encode_dns_query,
    metadata,
    parse_dns_response,
    read_dir,
    remove_dir,
    remove_file,
    rename,
    resolve_host,
    skip_dns_name,
    symlink_metadata,
)
from perno.io.dns import (
    DNS_FLAG_QR,
    DNS_FLAG_RD,
    DNS_FLAG_TC,
    DNS_RCODE_FORMERR,
    DNS_RCODE_NOTIMP,
    DNS_RCODE_NXDOMAIN,
    DNS_RCODE_REFUSED,
    DNS_RCODE_SERVFAIL,
    _resolve_host_with_impl,
    resolve_host_with,
)
from perno.sys.thread import Thread
from perno.proactor import DefaultProactor
from perno.proactor.linux_uring import (
    IoUringProactor,
    LinuxKernelVersion,
    uring_prep_ftruncate,
    uring_prep_mkdirat,
    uring_prep_openat,
    uring_prep_renameat,
    uring_prep_statx,
    uring_prep_unlinkat,
)
from perno.proactor.sim import SimProactor
from perno.proactor.traits import BlockingWorkFn
from perno.proactor.traits import Proactor, ProactorStatBuf
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.sched.worker import CoreShard
from perno.sys.linux_uring import (
    AT_FDCWD_LINUX,
    AT_REMOVEDIR_LINUX,
    AT_SYMLINK_NOFOLLOW_LINUX,
    IORING_OP_FTRUNCATE,
    IORING_OP_MKDIRAT,
    IORING_OP_OPENAT,
    IORING_OP_RENAMEAT,
    IORING_OP_STATX,
    IORING_OP_UNLINKAT,
    STATX_BASIC_STATS,
    io_uring_sqe,
    statx_t,
    verify_linux_uring_abi,
)
from perno.sys.posix import getpid
from perno.sys.socket import AF_INET, AF_INET6, AF_UNSPEC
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


def _current_thread_id_u64() -> UInt64:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_self", UInt64]()
    else:
        return UInt64(0)


def _write_u16_be(mut buf: List[UInt8], v: UInt16):
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8(v & 0xFF))


def _write_u32_be(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8((v >> 24) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8(v & 0xFF))


def _build_mock_dns_response(
    tx_id: UInt16,
    qname: String,
    qtype: UInt16,
    rcode: UInt16,
    truncated: Bool,
    include_compressed_a: Bool,
    include_aaaa: Bool,
    ttl_secs: UInt32 = UInt32(60),
    ip_octet4: UInt8 = UInt8(42),
) raises -> List[UInt8]:
    var tmp_q = List[UInt8]()
    encode_dns_query(tx_id, qname, qtype, tmp_q)
    var pkt = List[UInt8](capacity=len(tmp_q) + 128)
    for i in range(len(tmp_q)):
        pkt.append(tmp_q[i])

    var flags: UInt16 = DNS_FLAG_QR | DNS_FLAG_RD | (rcode & UInt16(0x0F))
    if truncated:
        flags |= DNS_FLAG_TC
    pkt[2] = UInt8((flags >> 8) & 0xFF)
    pkt[3] = UInt8(flags & 0xFF)

    if truncated or rcode != 0:
        return pkt^

    var ancount: UInt16 = 0
    if include_compressed_a:
        ancount += 2
    if include_aaaa:
        ancount += 1
    pkt[6] = UInt8((ancount >> 8) & 0xFF)
    pkt[7] = UInt8(ancount & 0xFF)

    if include_compressed_a:
        # Answer 1: pointer to question name at offset 12 (0xC00C) -> A record
        pkt.append(UInt8(0xC0))
        pkt.append(UInt8(12))
        _write_u16_be(pkt, DNS_TYPE_A)
        _write_u16_be(pkt, UInt16(1))
        _write_u32_be(pkt, ttl_secs)
        _write_u16_be(pkt, UInt16(4))
        pkt.append(UInt8(10))
        pkt.append(UInt8(20))
        pkt.append(UInt8(30))
        pkt.append(ip_octet4)

        # Answer 2: nested compression pointer pointing to Answer 1's pointer
        var ans1_name_off = len(tmp_q)
        pkt.append(UInt8(0xC0 | ((ans1_name_off >> 8) & 0x3F)))
        pkt.append(UInt8(ans1_name_off & 0xFF))
        _write_u16_be(pkt, DNS_TYPE_A)
        _write_u16_be(pkt, UInt16(1))
        _write_u32_be(pkt, ttl_secs + UInt32(30))
        _write_u16_be(pkt, UInt16(4))
        pkt.append(UInt8(10))
        pkt.append(UInt8(20))
        pkt.append(UInt8(30))
        pkt.append(ip_octet4 + UInt8(1))

    if include_aaaa:
        pkt.append(UInt8(0xC0))
        pkt.append(UInt8(12))
        _write_u16_be(pkt, DNS_TYPE_AAAA)
        _write_u16_be(pkt, UInt16(1))
        _write_u32_be(pkt, ttl_secs)
        _write_u16_be(pkt, UInt16(16))
        for k in range(15):
            pkt.append(UInt8(0x20 if k == 0 else (0x01 if k == 1 else 0)))
        pkt.append(ip_octet4)

    return pkt^


struct _BurstDnsCtx(Copyable, Movable):
    var idx: Int
    var count_ptr: MutPointer[Int, MutUnsafeUntrackedOrigin]
    var fail_ptr: MutPointer[Int, MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        idx: Int,
        count_ptr: MutPointer[Int, MutUnsafeUntrackedOrigin],
        fail_ptr: MutPointer[Int, MutUnsafeUntrackedOrigin],
    ):
        self.idx = idx
        self.count_ptr = count_ptr
        self.fail_ptr = fail_ptr


def _dns_burst_worker[
    P: Proactor
](mut io: FiberIo[P], var ctx: _BurstDnsCtx) raises -> None:
    var host = "localhost" if (ctx.idx & 1) == 0 else "127.0.0.1"
    try:
        var addrs = resolve_host(io, host, UInt16(8080), Int32(AF_INET))
        if len(addrs) > 0:
            ctx.count_ptr[] += 1
        else:
            ctx.fail_ptr[] += 1
    except _:
        ctx.fail_ptr[] += 1


def test_default_runtime_blocking_offload_and_dns_burst() raises:
    """Gap 2.4: Default RuntimeConfig (num_e_workers=0) lazily offloads blocking work off P-cores and handles 120 concurrent resolve_host lookups within bounded pool threads.
    """
    # 1. Default RuntimeConfig() with num_e_workers=0 must NOT execute SpawnBlocking on P-core thread
    var cfg = RuntimeConfig()
    cfg.num_p_shards = 1
    assert_equal(cfg.num_e_workers, 0)
    var rt = Runtime[DefaultProactor](cfg)
    rt.start()

    def _check_offload_tid(mut io: FiberIo[DefaultProactor]) raises -> Bool:
        var p_tid = _current_thread_id_u64()

        def _blocking_tid() -> UInt64:
            return _current_thread_id_u64()

        var b_tid = io.spawn_blocking(_blocking_tid)
        return b_tid != p_tid

    assert_true(rt.run_fiber(_check_offload_tid))

    # 2. 120 concurrent resolve_host lookups inside FiberIo[DefaultProactor]
    var ok_count = 0
    var fail_count = 0
    var ok_ptr = Pointer(to=ok_count).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var fail_ptr = Pointer(to=fail_count).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _run_burst(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm ok_ptr, imm fail_ptr} -> Int:
        with io.scope() as grp:
            for i in range(120):
                grp[].spawn(
                    io,
                    _BurstDnsCtx(i, ok_ptr, fail_ptr),
                    _dns_burst_worker[DefaultProactor],
                )
            grp[].join_all_raising(io)
        return ok_ptr[]

    var completed = rt.run_fiber(_run_burst)
    assert_equal(completed, 120)
    assert_equal(ok_count, 120)
    assert_equal(fail_count, 0)

    rt.shutdown()
    _ = rt^


def _check_parse_error(
    pkt: Span[UInt8, _],
    tx_id: UInt16,
    qtype: UInt16,
    expected: IoError,
    mut out: List[SockAddr],
) -> Bool:
    try:
        _ = parse_dns_response(pkt, tx_id, qtype, UInt16(80), out)
        return False
    except err:
        return err == expected


def _check_skip_error(
    pkt: Span[UInt8, _], start: Int, expected: IoError
) -> Bool:
    try:
        _ = skip_dns_name(pkt, start)
        return False
    except err:
        return err == expected


def test_rfc1035_wire_codec_a_aaaa_compression_rcodes() raises:
    """Gap 2.4 Part 2: RFC 1035 query encoding, compression pointers, A/AAAA parsing, TC & RCODE mapping.
    """
    var q = List[UInt8]()
    encode_dns_query(UInt16(0xBEEF), "api.example.com.", DNS_TYPE_A, q)
    assert_equal(q[0], UInt8(0xBE))
    assert_equal(q[1], UInt8(0xEF))
    assert_equal(Int(q[12]), 3)  # "api"
    assert_equal(Int(q[16]), 7)  # "example"
    assert_equal(Int(q[24]), 3)  # "com"
    assert_equal(Int(q[28]), 0)  # root NUL

    # Invalid hostname rejected
    var bad_name = False
    try:
        encode_dns_query(UInt16(1), "bad..example.com", DNS_TYPE_A, q)
    except err:
        bad_name = err == IoError.INVAL
    assert_true(bad_name)

    # Compression pointer + multiple A RRs
    var resp_a = _build_mock_dns_response(
        UInt16(0xBEEF),
        "api.example.com",
        DNS_TYPE_A,
        UInt16(0),
        False,
        True,
        False,
        ttl_secs=UInt32(45),
        ip_octet4=UInt8(7),
    )
    var addrs = List[SockAddr]()
    var parsed_a = parse_dns_response(
        Span(resp_a), UInt16(0xBEEF), DNS_TYPE_A, UInt16(443), addrs
    )
    assert_false(parsed_a[0])
    assert_equal(parsed_a[1], UInt32(45))
    assert_equal(len(addrs), 2)
    assert_equal(
        addrs[0], SockAddr.from_ipv4_octets(10, 20, 30, 7, UInt16(443))
    )
    assert_equal(
        addrs[1], SockAddr.from_ipv4_octets(10, 20, 30, 8, UInt16(443))
    )

    # AAAA response
    var resp_aaaa = _build_mock_dns_response(
        UInt16(0xCAFE),
        "v6.example.com",
        DNS_TYPE_AAAA,
        UInt16(0),
        False,
        False,
        True,
        ttl_secs=UInt32(120),
        ip_octet4=UInt8(9),
    )
    addrs.clear()
    var parsed_v6 = parse_dns_response(
        Span(resp_aaaa), UInt16(0xCAFE), DNS_TYPE_AAAA, UInt16(80), addrs
    )
    assert_false(parsed_v6[0])
    assert_equal(parsed_v6[1], UInt32(120))
    assert_equal(len(addrs), 1)
    assert_true(addrs[0].is_ipv6())
    assert_equal(addrs[0].port(), UInt16(80))

    # TC bit set -> returns truncated=True cleanly
    var resp_tc = _build_mock_dns_response(
        UInt16(0x1234),
        "tc.example.com",
        DNS_TYPE_A,
        UInt16(0),
        True,
        False,
        False,
    )
    addrs.clear()
    var parsed_tc = parse_dns_response(
        Span(resp_tc), UInt16(0x1234), DNS_TYPE_A, UInt16(80), addrs
    )
    assert_true(parsed_tc[0])
    assert_equal(len(addrs), 0)

    # RCODE mappings
    var resp_nx = _build_mock_dns_response(
        UInt16(1),
        "nx.test",
        DNS_TYPE_A,
        DNS_RCODE_NXDOMAIN,
        False,
        False,
        False,
    )
    assert_true(
        _check_parse_error(
            Span(resp_nx), UInt16(1), DNS_TYPE_A, IoError.NOENT, addrs
        )
    )

    var resp_sf = _build_mock_dns_response(
        UInt16(2),
        "sf.test",
        DNS_TYPE_A,
        DNS_RCODE_SERVFAIL,
        False,
        False,
        False,
    )
    assert_true(
        _check_parse_error(
            Span(resp_sf), UInt16(2), DNS_TYPE_A, IoError.AGAIN, addrs
        )
    )

    var resp_rf = _build_mock_dns_response(
        UInt16(3), "rf.test", DNS_TYPE_A, DNS_RCODE_REFUSED, False, False, False
    )
    assert_true(
        _check_parse_error(
            Span(resp_rf), UInt16(3), DNS_TYPE_A, IoError.ACCES, addrs
        )
    )

    var resp_fe = _build_mock_dns_response(
        UInt16(4), "fe.test", DNS_TYPE_A, DNS_RCODE_FORMERR, False, False, False
    )
    assert_true(
        _check_parse_error(
            Span(resp_fe), UInt16(4), DNS_TYPE_A, IoError.INVAL, addrs
        )
    )

    var resp_ni = _build_mock_dns_response(
        UInt16(5), "ni.test", DNS_TYPE_A, DNS_RCODE_NOTIMP, False, False, False
    )
    assert_true(
        _check_parse_error(
            Span(resp_ni), UInt16(5), DNS_TYPE_A, IoError.NOT_SUPPORTED, addrs
        )
    )

    # Self-referential compression pointer loop rejected
    var loop_pkt = List[UInt8]()
    loop_pkt.resize(14, UInt8(0))
    loop_pkt[12] = UInt8(0xC0)
    loop_pkt[13] = UInt8(12)
    assert_true(_check_skip_error(Span(loop_pkt), 12, IoError.INVAL))


struct _MockDnsState(Movable):
    var udp_queries: Int
    var tcp_queries: Int
    var force_tc: Bool
    var ttl_secs: UInt32
    var ip_octet4: UInt8

    def __init__(out self):
        self.udp_queries = 0
        self.tcp_queries = 0
        self.force_tc = False
        self.ttl_secs = UInt32(60)
        self.ip_octet4 = UInt8(55)


def _extract_tx_qname_type(
    pkt: Span[UInt8, _]
) -> Tuple[UInt16, String, UInt16]:
    var tx_id = (UInt16(pkt[0]) << 8) | UInt16(pkt[1])
    var pos = 12
    var name = String("")
    while pos < len(pkt):
        var l = Int(pkt[pos])
        pos += 1
        if l == 0:
            break
        if name.byte_length() > 0:
            name += "."
        for k in range(l):
            name += chr(Int(pkt[pos + k]))
        pos += l
    var qtype = DNS_TYPE_A
    if pos + 2 <= len(pkt):
        qtype = (UInt16(pkt[pos]) << 8) | UInt16(pkt[pos + 1])
    return (tx_id, name^, qtype)


def _run_mock_dns_roundtrip[
    P: Proactor
](
    mut io: FiberIo[P],
    mut udp_srv: UdpSocket,
    mut tcp_srv: TcpListener,
    state_ptr: MutPointer[_MockDnsState, MutUnsafeUntrackedOrigin],
    mut resolver: AsyncDnsResolver,
    host: String,
    port: UInt16,
    qtype_family: Int32,
) raises -> List[SockAddr]:
    var udp_ptr = Pointer(to=udp_srv).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var tcp_ptr = Pointer(to=tcp_srv).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _srv_task(
        mut sio: FiberIo[P], var dummy: Int
    ) raises {imm udp_ptr, imm tcp_ptr, imm state_ptr}:
        _ = dummy
        var rx = Array[UInt8, 512](fill=UInt8(0))
        var recvd = udp_ptr[].recv_from_timeout(sio, Span(rx), Duration.secs(2))
        var rlen = recvd[0]
        var peer = recvd[1].copy()
        state_ptr[].udp_queries += 1
        var info = _extract_tx_qname_type(Span(rx)[0:rlen])
        var tx_id = info[0]
        var qname = info[1]
        var qtype = info[2]
        var is_v6 = qtype == DNS_TYPE_AAAA
        var force_tc = state_ptr[].force_tc
        var rsp = _build_mock_dns_response(
            tx_id,
            qname,
            qtype,
            UInt16(0),
            force_tc,
            not is_v6 and not force_tc,
            is_v6 and not force_tc,
            ttl_secs=state_ptr[].ttl_secs,
            ip_octet4=state_ptr[].ip_octet4,
        )
        _ = udp_ptr[].send_to(sio, Span(rsp), peer)
        if force_tc:
            var cli = tcp_ptr[].accept(sio)
            with cli^.closing(sio) as c:
                var len2 = Array[UInt8, 2](fill=UInt8(0))
                c[].recv_exact(sio, Span(len2))
                var mlen = (Int(len2[0]) << 8) | Int(len2[1])
                var req_tcp = List[UInt8](capacity=mlen)
                req_tcp.resize(mlen, UInt8(0))
                c[].recv_exact(sio, Span(req_tcp))
                state_ptr[].tcp_queries += 1
                var tinfo = _extract_tx_qname_type(Span(req_tcp))
                var trsp = _build_mock_dns_response(
                    tinfo[0],
                    tinfo[1],
                    tinfo[2],
                    UInt16(0),
                    False,
                    tinfo[2] == DNS_TYPE_A,
                    tinfo[2] == DNS_TYPE_AAAA,
                    ttl_secs=state_ptr[].ttl_secs,
                    ip_octet4=state_ptr[].ip_octet4 + UInt8(10),
                )
                var frame = List[UInt8](capacity=len(trsp) + 2)
                frame.append(UInt8((len(trsp) >> 8) & 0xFF))
                frame.append(UInt8(len(trsp) & 0xFF))
                for k in range(len(trsp)):
                    frame.append(trsp[k])
                _ = c[].send_all(sio, Span(frame))

    var out_res = List[SockAddr]()
    with io.scope() as grp:
        grp[].spawn(io, 0, _srv_task)
        out_res = resolver.resolve(io, host, port, qtype_family)
        grp[].join_all_raising(io)
    return out_res^


def test_async_dns_udp_tcp_fallback_and_zero_alloc_ttl_cache() raises:
    """Gap 2.4 Part 2: Live loopback mock UDP/TCP DNS server on DefaultProactor + alloc_spy == 0 cache hits + LRU eviction.
    """
    var spy = _ThreadAllocSpy()
    var spy_ptr = Pointer(to=spy).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(mut io: FiberIo[DefaultProactor]) raises {imm spy_ptr}:
        var udp_srv = UdpSocket.bind(io, SockAddr.loopback(0))
        var ns_port = udp_srv.local_addr(io).port()
        # Bind TCP listener on same port for RFC 1035 TC->TCP fallback!
        var tcp_srv = TcpListener.bind(
            io, SockAddr.loopback(ns_port), reuse_port=True
        )
        with udp_srv^.closing(io) as us:
            with tcp_srv^.closing(io) as ts:
                var state = _MockDnsState()
                var st_ptr = Pointer(to=state).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var resolver = AsyncDnsResolver(
                    nameserver=SockAddr.loopback(ns_port),
                    timeout=Duration.secs(2),
                    max_cache_entries=2,
                )

                # 1. UDP A query -> populates TTL cache
                var r1 = _run_mock_dns_roundtrip(
                    io,
                    us[],
                    ts[],
                    st_ptr,
                    resolver,
                    "service.internal",
                    UInt16(8080),
                    Int32(AF_INET),
                )
                assert_equal(state.udp_queries, 1)
                assert_equal(state.tcp_queries, 0)
                assert_equal(len(r1), 2)
                assert_equal(
                    r1[0],
                    SockAddr.from_ipv4_octets(10, 20, 30, 55, UInt16(8080)),
                )

                # 2. Cache hit check: alloc_spy == 0 AND 0 network packets!
                var pre_out = List[SockAddr](capacity=8)
                # Warm up list capacity if any, then assert zero allocations on hits
                _ = resolver.resolve_into(
                    io,
                    "service.internal",
                    UInt16(9090),
                    pre_out,
                    Int32(AF_INET),
                )
                assert_equal(len(pre_out), 2)
                assert_equal(pre_out[0].port(), UInt16(9090))

                spy_ptr[].reset()
                var n_hit = resolver.resolve_into(
                    io,
                    "SERVICE.INTERNAL",
                    UInt16(7070),
                    pre_out,
                    Int32(AF_INET),
                )
                var one_hit = resolver.resolve_one(
                    io, "service.internal", UInt16(6060), Int32(AF_INET)
                )
                var allocs_on_hit = spy_ptr[].count()
                assert_equal(allocs_on_hit, UInt64(0))
                assert_equal(n_hit, 2)
                assert_equal(pre_out[0].port(), UInt16(7070))
                assert_equal(one_hit.port(), UInt16(6060))
                assert_equal(state.udp_queries, 1)
                assert_true(resolver.cache_hits >= 3)

                # 3. TC -> TCP fallback query
                state.force_tc = True
                var r_tcp = _run_mock_dns_roundtrip(
                    io,
                    us[],
                    ts[],
                    st_ptr,
                    resolver,
                    "big.internal",
                    UInt16(443),
                    Int32(AF_INET),
                )
                assert_equal(state.udp_queries, 2)
                assert_equal(state.tcp_queries, 1)
                assert_equal(
                    r_tcp[0],
                    SockAddr.from_ipv4_octets(10, 20, 30, 65, UInt16(443)),
                )

                # 4. Bounded LRU eviction (max_cache_entries == 2): inserting 3rd domain evicts oldest
                state.force_tc = False
                _ = _run_mock_dns_roundtrip(
                    io,
                    us[],
                    ts[],
                    st_ptr,
                    resolver,
                    "third.internal",
                    UInt16(80),
                    Int32(AF_INET),
                )
                assert_equal(resolver.cache_size(), 2)

    exec.run_fiber(_body)
    _ = spy
    _ = exec^
    _ = shard^


def test_async_dns_sim_proactor_dst_ttl_expiry() raises:
    """Gap 2.4 Part 2: AsyncDnsResolver deterministic DST under SimProactor including virtual UDP/TCP + virtual clock TTL expiry + localhost fallback.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(mut io: FiberIo[SimProactor]) raises -> None:
        var udp_srv = UdpSocket.bind(io, SockAddr.loopback(5353))
        var tcp_srv = TcpListener.bind(io, SockAddr.loopback(5353))
        with udp_srv^.closing(io) as us:
            with tcp_srv^.closing(io) as ts:
                var state = _MockDnsState()
                state.ttl_secs = UInt32(5)
                var st_ptr = Pointer(to=state).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var resolver = AsyncDnsResolver(
                    nameserver=SockAddr.loopback(5353),
                    timeout=Duration.secs(2),
                )

                # 1. Virtual UDP query on SimProactor (TTL = 5s)
                var r1 = _run_mock_dns_roundtrip(
                    io,
                    us[],
                    ts[],
                    st_ptr,
                    resolver,
                    "dst.example",
                    UInt16(80),
                    Int32(AF_INET),
                )
                assert_equal(state.udp_queries, 1)
                assert_equal(len(r1), 2)

                # 2. Cache hit at +2s (virtual clock < TTL)
                io.io_sleep_ns(UInt64(2_000_000_000))
                var hit = resolver.resolve_one(
                    io, "dst.example", UInt16(80), Int32(AF_INET)
                )
                assert_equal(
                    hit, SockAddr.from_ipv4_octets(10, 20, 30, 55, UInt16(80))
                )
                assert_equal(state.udp_queries, 1)
                assert_equal(resolver.cache_hits, 1)

                # 3. Advance virtual clock +4s -> total 6s >= 5s TTL -> expired!
                io.io_sleep_ns(UInt64(4_000_000_000))
                state.ip_octet4 = UInt8(88)
                state.force_tc = True
                var r2 = _run_mock_dns_roundtrip(
                    io,
                    us[],
                    ts[],
                    st_ptr,
                    resolver,
                    "dst.example",
                    UInt16(80),
                    Int32(AF_INET),
                )
                assert_equal(state.udp_queries, 2)
                assert_equal(state.tcp_queries, 1)
                assert_equal(
                    r2[0],
                    SockAddr.from_ipv4_octets(10, 20, 30, 98, UInt16(80)),
                )

                # 4. Deterministic localhost fallback on SimProactor
                var loc = resolve_host(io, "localhost", UInt16(9000))
                assert_equal(loc[0], SockAddr.loopback(9000))

    exec.run_fiber(_body)
    _ = exec^
    _ = shard^


def _exercise_all_fs_ops[I: Io](mut io: I, root: String) raises:
    create_dir(io, root)
    var sub = root + "/sub"
    create_dir(io, sub)
    var dmeta = metadata(io, sub)
    assert_true(dmeta.is_dir())
    assert_false(dmeta.is_file())

    var p1 = sub + "/alpha.bin"
    var p2 = sub + "/beta.bin"
    var payload = List[UInt8](capacity=32)
    for i in range(32):
        payload.append(UInt8(i + 1))

    with File.open_async(io, p1, OpenOptions.read_write_create()).closing(
        io
    ) as f:
        assert_equal(f[].write_all_at(io, 0, Span(payload)), 32)
        f[].sync_all(io)
        f[].set_len(io, 16)
        assert_equal(f[].size(io), Int64(16))
        f[].set_len(io, 24)
        assert_equal(f[].size(io), Int64(24))

    var m1 = metadata(io, p1)
    assert_true(m1.is_file())
    assert_equal(m1.size, Int64(24))
    var sm1 = symlink_metadata(io, p1)
    assert_true(sm1.is_file())
    assert_equal(sm1.size, Int64(24))

    var entries = read_dir(io, sub)
    assert_equal(len(entries), 1)
    assert_equal(entries[0], String("alpha.bin"))

    rename(io, p1, p2)
    var missing_old = False
    try:
        _ = metadata(io, p1)
    except err:
        missing_old = err == IoError.NOENT
    assert_true(missing_old)

    var m2 = metadata(io, p2)
    assert_equal(m2.size, Int64(24))

    with File.open_async(io, p2, OpenOptions.read_only()).closing(io) as rf:
        var out = List[UInt8]()
        assert_equal(rf[].read_to_end(io, out), 24)
        for i in range(16):
            assert_equal(out[i], payload[i])
        for i in range(16, 24):
            assert_equal(out[i], UInt8(0))

    remove_file(io, p2)
    var entries_after = read_dir(io, sub)
    assert_equal(len(entries_after), 0)

    remove_dir(io, sub)
    remove_dir(io, root)


def test_async_fs_ops_default_and_sim() raises:
    """Gap 2.6: All async FS ops (open_async, metadata, symlink_metadata, set_len, create_dir, read_dir, rename, remove_file, remove_dir) work across ProactorIo/FiberIo on DefaultProactor & SimProactor.
    """
    var pid = Int(getpid())

    # 1. ProactorIo[DefaultProactor]
    var s1 = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var pio1 = ProactorIo(s1)
    _exercise_all_fs_ops(pio1, String("/tmp/perno_fs_pio_") + String(pid))
    _ = s1^

    # 2. FiberIo[DefaultProactor]
    var s2 = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var e2 = FiberExecutor(s2)

    def _fs_default_fiber(mut io: FiberIo[DefaultProactor]) raises -> Int:
        _exercise_all_fs_ops(
            io, String("/tmp/perno_fs_fiber_") + String(Int(getpid()))
        )
        return 1

    assert_equal(e2.run_fiber(_fs_default_fiber), 1)
    _ = e2^
    _ = s2^

    # 3. ProactorIo[SimProactor]
    var s3 = CoreShard[SimProactor](shard_id=UInt16(0))
    var pio3 = ProactorIo(s3)
    _exercise_all_fs_ops(pio3, "/simfs_pio")
    _ = s3^

    # 4. FiberIo[SimProactor]
    var s4 = CoreShard[SimProactor](shard_id=UInt16(0))
    var e4 = FiberExecutor(s4)

    def _fs_sim_fiber(mut io: FiberIo[SimProactor]) raises -> Int:
        _exercise_all_fs_ops(io, "/simfs_fiber")
        return 1

    assert_equal(e4.run_fiber(_fs_sim_fiber), 1)
    _ = e4^
    _ = s4^


def test_io_uring_path_sqe_prep_and_abi() raises:
    """Gap 2.6: Linux statx_t / IORING_OP_FTRUNCATE ABI and io_uring path SQE preparation helpers.
    """
    verify_linux_uring_abi()
    assert_equal(size_of[statx_t](), 256)
    assert_equal(IORING_OP_FTRUNCATE, UInt8(55))

    var s1 = io_uring_sqe()
    uring_prep_openat(
        s1, UInt64(0x1000), Int32(0o102), Int32(0o644), UInt64(11)
    )
    assert_equal(s1.opcode, IORING_OP_OPENAT)
    assert_equal(s1.fd, AT_FDCWD_LINUX)
    assert_equal(s1.addr, UInt64(0x1000))
    assert_equal(s1.len, UInt32(0o644))
    assert_equal(s1.op_flags, UInt32(0o102))
    assert_equal(s1.user_data, UInt64(11))

    var s2 = io_uring_sqe()
    uring_prep_statx(s2, UInt64(0x2000), UInt64(0x3000), False, UInt64(22))
    assert_equal(s2.opcode, IORING_OP_STATX)
    assert_equal(s2.fd, AT_FDCWD_LINUX)
    assert_equal(s2.addr, UInt64(0x2000))
    assert_equal(s2.off, UInt64(0x3000))
    assert_equal(s2.len, STATX_BASIC_STATS)
    assert_equal(s2.op_flags, UInt32(AT_SYMLINK_NOFOLLOW_LINUX))
    assert_equal(s2.user_data, UInt64(22))

    var s3 = io_uring_sqe()
    uring_prep_mkdirat(s3, UInt64(0x4000), Int32(0o755), UInt64(33))
    assert_equal(s3.opcode, IORING_OP_MKDIRAT)
    assert_equal(s3.fd, AT_FDCWD_LINUX)
    assert_equal(s3.addr, UInt64(0x4000))
    assert_equal(s3.len, UInt32(0o755))

    var s4 = io_uring_sqe()
    uring_prep_unlinkat(s4, UInt64(0x5000), True, UInt64(44))
    assert_equal(s4.opcode, IORING_OP_UNLINKAT)
    assert_equal(s4.fd, AT_FDCWD_LINUX)
    assert_equal(s4.op_flags, UInt32(AT_REMOVEDIR_LINUX))

    var s5 = io_uring_sqe()
    uring_prep_renameat(s5, UInt64(0x6000), UInt64(0x7000), UInt64(55))
    assert_equal(s5.opcode, IORING_OP_RENAMEAT)
    assert_equal(s5.fd, AT_FDCWD_LINUX)
    assert_equal(s5.addr, UInt64(0x6000))
    assert_equal(s5.off, UInt64(0x7000))
    assert_equal(s5.len, ~UInt32(99))

    var s6 = io_uring_sqe()
    uring_prep_ftruncate(s6, Int32(9), Int64(4096), UInt64(66))
    assert_equal(s6.opcode, IORING_OP_FTRUNCATE)
    assert_equal(s6.fd, Int32(9))
    assert_equal(s6.off, UInt64(4096))
    assert_equal(s6.user_data, UInt64(66))

    # Synthetic IoUringProactor path op state transitions
    var ur = IoUringProactor()
    ur.init_synthetic_plan(LinuxKernelVersion(6, 12, 0))
    assert_true(ur.plan.use_ftruncate)
    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(
        Pointer(to=now_ns).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var dummy_path = "synth\0"
    var cstr = (
        dummy_path.as_bytes()
        .unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    )
    var sbuf = ProactorStatBuf()
    var op = IntrusiveOpHeader()
    var op_ptr = Pointer(to=op).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    ur.submit_statx(
        op_ptr,
        cstr,
        True,
        Pointer(to=sbuf).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        wh,
    )
    assert_equal(op.state, OpStateCode.SUBMITTED)
    assert_true(ur.process_cqe(UInt64(Int(op_ptr)), 0, 0, wh))
    assert_equal(op.state, OpStateCode.DONE)
    assert_true(ur.verify_zero_leaks())
    _ = dummy_path
    _ = ur^


def test_async_dns_v6only_af_unspec_and_ipv6_ns_zero_alloc_cache() raises:
    """Gap 2.4: IPv6-only AF_UNSPEC zero-alloc TTL cache hit, IPv6 nameserver UDP query, and negative TTL expiry.
    """
    var spy = _ThreadAllocSpy()
    var spy_ptr = Pointer(to=spy).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _body(mut io: FiberIo[DefaultProactor]) raises {imm spy_ptr}:
        # 1. IPv6-only host under AF_UNSPEC on IPv4 nameserver -> caches empty A + populated AAAA
        var udp_srv = UdpSocket.bind(io, SockAddr.loopback(0))
        var ns_port = udp_srv.local_addr(io).port()
        with udp_srv^.closing(io) as us:
            var queries = 0
            var q_ptr = Pointer(to=queries).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var srv_fd = us.fd()

            def _v6only_srv(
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
                    assert_true(rlen >= 12)
                    var peer = recvd[1].copy()
                    q_ptr[] += 1
                    var pos = 12
                    while pos < rlen and rx[pos] != 0:
                        pos += 1 + Int(rx[pos])
                    pos += 1
                    var qtype = (UInt16(rx[pos]) << 8) | UInt16(rx[pos + 1])
                    var rsp = List[UInt8](capacity=rlen + 28)
                    for k in range(rlen):
                        rsp.append(rx[k])
                    rsp[2] = 0x81
                    rsp[3] = 0x80
                    if qtype == DNS_TYPE_AAAA:
                        rsp[6] = 0
                        rsp[7] = 1
                        rsp.append(0xC0)
                        rsp.append(12)
                        rsp.append(0)
                        rsp.append(28)
                        rsp.append(0)
                        rsp.append(1)
                        rsp.append(0)
                        rsp.append(0)
                        rsp.append(0)
                        rsp.append(60)
                        rsp.append(0)
                        rsp.append(16)
                        # 2001:0db8::7
                        rsp.append(0x20)
                        rsp.append(0x01)
                        rsp.append(0x0D)
                        rsp.append(0xB8)
                        for _ in range(11):
                            rsp.append(0)
                        rsp.append(7)
                    else:
                        # Valid NOERROR with ANCOUNT = 0 for A
                        rsp[6] = 0
                        rsp[7] = 0
                    _ = u.send_to(sio, Span(rsp), peer)

            var resolver = AsyncDnsResolver(
                nameserver=SockAddr.loopback(ns_port),
                timeout=Duration.ms(500),
            )
            var out = List[SockAddr](capacity=8)
            with io.scope() as grp:
                grp[].spawn(io, 0, _v6only_srv)
                var got1 = resolver.resolve_into(
                    io, "v6only.internal", UInt16(443), out
                )
                assert_equal(got1, 1)
                assert_true(out[0].is_ipv6())
                assert_equal(out[0].port(), UInt16(443))
                grp[].join_all_raising(io)
            assert_equal(queries, 2)

            # Second resolve_into & resolve_one with AF_UNSPEC: 0 queries & alloc_spy == 0
            spy_ptr[].reset()
            var got2 = resolver.resolve_into(
                io, "v6only.internal", UInt16(8443), out
            )
            var one2 = resolver.resolve_one(io, "v6only.internal", UInt16(9443))
            var allocs2 = spy_ptr[].count()
            assert_equal(allocs2, UInt64(0))
            assert_equal(queries, 2)
            assert_equal(got2, 1)
            assert_true(out[0].is_ipv6())
            assert_equal(out[0].port(), UInt16(8443))
            assert_true(one2.is_ipv6())
            assert_equal(one2.port(), UInt16(9443))
            assert_true(resolver.cache_hits >= 2)

        # 2. IPv6 nameserver [::1] UDP query path
        var udp6_srv = UdpSocket.bind(io, SockAddr.ipv6_loopback(0))
        var ns6_port = udp6_srv.local_addr(io).port()
        with udp6_srv^.closing(io) as us6:
            var ns6_queries = 0
            var q6_ptr = Pointer(to=ns6_queries).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var srv6_fd = us6.fd()

            def _ns6_srv(
                mut sio: FiberIo[DefaultProactor], dummy: Int
            ) raises {var q6_ptr, var srv6_fd}:
                _ = dummy
                var u6 = UdpSocket(srv6_fd)
                var rx = Array[UInt8, 512](fill=UInt8(0))
                var recvd = u6.recv_from_timeout(
                    sio, Span(rx), Duration.secs(1)
                )
                var rlen = recvd[0]
                assert_true(rlen >= 12)
                var peer = recvd[1].copy()
                q6_ptr[] += 1
                var tx_id = (UInt16(rx[0]) << 8) | UInt16(rx[1])
                var rsp = _build_mock_dns_response(
                    tx_id,
                    "ns6.internal",
                    DNS_TYPE_A,
                    UInt16(0),
                    False,
                    True,
                    False,
                    ttl_secs=UInt32(30),
                    ip_octet4=UInt8(42),
                )
                _ = u6.send_to(sio, Span(rsp), peer)

            var r_ns6 = AsyncDnsResolver(
                nameserver=SockAddr.ipv6_loopback(ns6_port),
                timeout=Duration.ms(500),
            )
            var out6 = List[SockAddr](capacity=4)
            with io.scope() as grp6:
                grp6[].spawn(io, 0, _ns6_srv)
                var got_ns6 = r_ns6.resolve_into(
                    io, "ns6.internal", UInt16(80), out6, Int32(AF_INET)
                )
                assert_equal(got_ns6, 2)
                assert_equal(
                    out6[0],
                    SockAddr.from_ipv4_octets(10, 20, 30, 42, UInt16(80)),
                )
                grp6[].join_all_raising(io)
            assert_equal(ns6_queries, 1)

    exec.run_fiber(_body)
    _ = spy
    _ = exec^
    _ = shard^

    # 3. Negative (ANCOUNT=0) TTL expiry under SimProactor DST
    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var sim_exec = FiberExecutor(sim_shard)

    def _sim_neg_body(mut io: FiberIo[SimProactor]) raises -> None:
        var udp_srv = UdpSocket.bind(io, SockAddr.loopback(5354))
        with udp_srv^.closing(io) as us:
            var queries = 0
            var q_ptr = Pointer(to=queries).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var srv_fd = us.fd()

            def _sim_v4_only_srv(
                mut sio: FiberIo[SimProactor], n_reqs: Int
            ) raises {var q_ptr, var srv_fd}:
                var u = UdpSocket(srv_fd)
                for _ in range(n_reqs):
                    var rx = Array[UInt8, 512](fill=UInt8(0))
                    var recvd = u.recv_from(sio, Span(rx))
                    var rlen = recvd[0]
                    assert_true(rlen >= 12)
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
                        rsp.append(10)
                        rsp.append(0)
                        rsp.append(4)
                        rsp.append(10)
                        rsp.append(0)
                        rsp.append(0)
                        rsp.append(5)
                    else:
                        rsp[6] = 0
                        rsp[7] = 0
                    _ = u.send_to(sio, Span(rsp), peer)

            var resolver = AsyncDnsResolver(
                nameserver=SockAddr.loopback(5354),
                timeout=Duration.secs(1),
                negative_ttl_secs=UInt64(3),
            )
            var out = List[SockAddr](capacity=4)
            with io.scope() as grp:
                grp[].spawn(io, 2, _sim_v4_only_srv)
                assert_equal(
                    resolver.resolve_into(io, "negttl.sim", UInt16(80), out),
                    1,
                )
                grp[].join_all_raising(io)
            assert_equal(queries, 2)

            # Within negative_ttl_secs (3s): AF_UNSPEC hits cache with 0 wire queries
            io.io_sleep_ns(UInt64(1_000_000_000))
            assert_equal(
                resolver.resolve_into(io, "negttl.sim", UInt16(80), out), 1
            )
            assert_equal(queries, 2)

            # After 3s negative TTL expires (while A 10s TTL is still valid): only expired AAAA re-queries (1 packet)
            io.io_sleep_ns(UInt64(3_000_000_000))
            with io.scope() as grp2:
                grp2[].spawn(io, 1, _sim_v4_only_srv)
                assert_equal(
                    resolver.resolve_into(io, "negttl.sim", UInt16(80), out),
                    1,
                )
                grp2[].join_all_raising(io)
            assert_equal(queries, 3)

    sim_exec.run_fiber(_sim_neg_body)
    _ = sim_exec^
    _ = sim_shard^


def _slow_dns_test_worker(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Int32:
    _ = ctx
    std_sleep(0.35)
    return IoError.NOENT.code


def _fast_dns_test_worker(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Int32:
    _ = ctx
    return IoError.NOENT.code


def test_p1_6b_resolve_host_with_cancelable_and_async_dns_timeout_preserved() raises:
    """P1-6b:
    1) `AsyncDnsResolver.resolve_with` must NOT mutate `self.timeout` across
       successful, timed-out, or stopped calls.
    2) `resolve_host_with` must resume the calling fiber immediately when
       `timeout` or `stop_token` fires instead of stalling until a slow
       blocking DNS lookup finishes, without stack UAF."""
    # 1. AsyncDnsResolver.resolve_with preserves self.timeout (never mutates it)
    var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var sim_exec = FiberExecutor(sim_shard)

    def _sim_timeout_body(mut io: FiberIo[SimProactor]) raises:
        var orig_tmo = Duration.secs(5)
        var resolver = AsyncDnsResolver(
            nameserver=SockAddr.loopback(UInt16(5353)), timeout=orig_tmo
        )
        # Literal fast path with shorter per-call timeout
        var addrs = resolver.resolve_with(
            io, "127.0.0.1", UInt16(8080), timeout=Optional(Duration.ms(25))
        )
        assert_equal(len(addrs), 1)
        assert_equal(resolver.timeout.as_ns(), orig_tmo.as_ns())

        # Unanswered UDP query timing out at 20ms must still keep self.timeout == 5s
        var timed_out = False
        try:
            _ = resolver.resolve_with(
                io,
                "silent.sim",
                UInt16(8080),
                family=Int32(AF_INET),
                timeout=Optional(Duration.ms(20)),
            )
        except err:
            timed_out = err == IoError.TIMED_OUT
        assert_true(timed_out)
        assert_equal(resolver.timeout.as_ns(), orig_tmo.as_ns())

        # Pre-stopped call must still keep self.timeout == 5s
        var ss = StopSource()
        _ = ss.request_stop(io.worker())
        var stopped = False
        try:
            _ = resolver.resolve_with(
                io,
                "silent.sim",
                UInt16(8080),
                timeout=Optional(Duration.ms(10)),
                stop_token=ss.token(),
            )
        except err:
            stopped = err == IoError.STOPPED
        assert_true(stopped)
        assert_equal(resolver.timeout.as_ns(), orig_tmo.as_ns())
        _ = ss

    sim_exec.run_fiber(_sim_timeout_body)
    _ = sim_exec^
    _ = sim_shard^

    # 2. Detached cancelable resolve_host_with wakes immediately on timeout & stop_token
    comptime if not (
        CompilationTarget.is_macos() or CompilationTarget.is_linux()
    ):
        return

    var live_shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var live_exec = FiberExecutor(live_shard)
    var clock = CalibratedClock()

    def _live_body(mut io: FiberIo[DefaultProactor]) raises {imm clock}:
        # 2a. Slow 350ms blocking DNS worker with 20ms timeout must wake in < 180ms
        var t0 = clock.now_ns()
        var saw_tmo = False
        try:
            _ = _resolve_host_with_impl(
                io,
                String("slow.invalid"),
                UInt16(80),
                Int32(AF_INET),
                Optional(Duration.ms(20)),
                StopToken(),
                Optional[BlockingWorkFn](_slow_dns_test_worker),
            )
        except err:
            saw_tmo = err == IoError.TIMED_OUT
        var dt_tmo_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
        assert_true(saw_tmo, "expected IoError.TIMED_OUT from slow DNS worker")
        assert_true(
            dt_tmo_ms < 200.0,
            String(
                t"resolve_host_with stalled past 20ms timeout ({dt_tmo_ms} ms)"
            ),
        )

        # 2b. Slow 350ms blocking DNS worker with 15ms StopToken cancel must wake in < 180ms
        var ss = StopSource()
        var tok = ss.token()
        var ss_ptr = Pointer(to=ss).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp = IoGroup.for_io(io)

        def _stop_after_15ms(
            mut cio: FiberIo[DefaultProactor],
            var sp: MutPointer[StopSource, MutUnsafeUntrackedOrigin],
        ) raises:
            cio.sleep(Duration.ms(15))
            _ = sp[].request_stop(cio.worker())

        grp.spawn(io, ss_ptr, _stop_after_15ms)
        var t1 = clock.now_ns()
        var saw_stop = False
        try:
            _ = _resolve_host_with_impl(
                io,
                String("slow.invalid"),
                UInt16(80),
                Int32(AF_INET),
                Optional(Duration.secs(5)),
                tok,
                Optional[BlockingWorkFn](_slow_dns_test_worker),
            )
        except err:
            saw_stop = err == IoError.STOPPED
        var dt_stop_ms = Float64(clock.now_ns() - t1) / 1_000_000.0
        grp^.wait_all_raising(io)
        _ = ss
        assert_true(saw_stop, "expected IoError.STOPPED from slow DNS worker")
        assert_true(
            dt_stop_ms < 200.0,
            String(
                t"resolve_host_with stalled past 15ms stop ({dt_stop_ms} ms)"
            ),
        )

        # 2c. Real resolve_host_with("localhost") with generous timeout succeeds
        var lo = resolve_host_with(
            io,
            String("localhost"),
            UInt16(8080),
            Int32(AF_INET),
            Optional(Duration.secs(5)),
        )
        assert_true(len(lo) >= 1)
        assert_equal(lo[0].port(), UInt16(8080))

        # 2d. Fast worker error propagates cleanly without leaking state
        var saw_noent = False
        try:
            _ = _resolve_host_with_impl(
                io,
                String("fast.invalid"),
                UInt16(80),
                Int32(AF_INET),
                Optional(Duration.secs(5)),
                StopToken(),
                Optional[BlockingWorkFn](_fast_dns_test_worker),
            )
        except err:
            saw_noent = err == IoError.NOENT
        assert_true(saw_noent)

    live_exec.run_fiber(_live_body)
    # Give detached 350ms test workers time to finish cleanly before process exit
    std_sleep(0.4)
    _ = live_exec^
    _ = live_shard^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
