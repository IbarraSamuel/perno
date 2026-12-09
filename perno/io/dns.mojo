"""Layer 5 non-blocking async DNS resolution (`resolve_host`, `connect_host`, `AsyncDnsResolver`).

- Literal IPv4/IPv6 fast path: parses locally with zero syscalls and zero
  thread offload.
- Hostnames (`resolve_host` / `connect_host`): runs POSIX `getaddrinfo`
  **off the reactor thread** via `io.io_blocking` (bounded persistent
  `BlockingFilePool` / `BlockingPoolHandle`, zero per-call `Thread.spawn`),
  cooperatively suspending the caller so the P-core shard never stalls. Always
  frees results with `freeaddrinfo`.
- Opt-in pure-async RFC 1035 resolver (`AsyncDnsResolver`, `2.4`): async UDP
  (`UdpSocket`) with automatic 2-byte-length-prefixed TCP (`TcpStream`)
  fallback on `TC` truncation, name compression pointer decoding, A/AAAA
  support, and a bounded zero-allocation (`alloc_spy == 0` on cache hit) TTL
  cache driven by `io.io_now_ns()`.
- Deterministic DST under `SimProactor` (`io.io_is_simulated()`): resolves
  literals, custom virtual DNS records (`add_dns_record`), and `"localhost"`
  deterministically via `io.io_sim_dns_lookup` with TTL expiry, `NXDOMAIN`,
  lookup delay, and failover fault injection without touching host DNS;
  supports virtual UDP/TCP mock nameservers in `AsyncDnsResolver`.
- Zero TLS (`LD-5`).
"""

from std.collections import Array, List
from std.ffi import c_int
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.sys import CompilationTarget, inlined_assembly, size_of

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.stop import StopToken, TimeoutStopGuard
from perno.io.tcp import SockAddr, TcpStream
from perno.io.traits import Io
from perno.io.udp import UdpSocket
from perno.sys.posix import errno_val
from perno.sys.socket import (
    AF_INET,
    AF_INET6,
    AF_UNSPEC,
    EAI_ADDRFAMILY,
    EAI_AGAIN,
    EAI_BADFLAGS,
    EAI_FAIL,
    EAI_FAMILY,
    EAI_MEMORY,
    EAI_NODATA,
    EAI_NONAME,
    EAI_OVERFLOW,
    EAI_SERVICE,
    EAI_SOCKTYPE,
    EAI_SYSTEM,
    SOCK_STREAM,
    addrinfo,
    addrinfo_addr,
    addrinfo_addrlen,
    addrinfo_family,
    addrinfo_next,
    freeaddrinfo,
    getaddrinfo,
    htons,
    make_addrinfo_hints,
    sockaddr_in,
    sockaddr_in6,
    sockaddr_in6_linux,
    sockaddr_in6_macos,
    sockaddr_in_linux,
    sockaddr_in_macos,
    sockaddr_storage,
)


def _map_eai_error(code: c_int, sys_errno: Int32) -> IoError:
    """Maps a `getaddrinfo` `EAI_*` return code to a Perno `IoError`."""
    if code == EAI_AGAIN:
        return IoError.AGAIN
    if code == EAI_MEMORY:
        return IoError.NOMEM
    if code == EAI_BADFLAGS or code == EAI_SOCKTYPE or code == EAI_OVERFLOW:
        return IoError.INVAL
    if code == EAI_FAMILY:
        return IoError.NOT_SUPPORTED
    if (
        code == EAI_NONAME
        or code == EAI_NODATA
        or code == EAI_SERVICE
        or code == EAI_ADDRFAMILY
    ):
        return IoError.NOENT
    if code == EAI_SYSTEM:
        if sys_errno != 0:
            return IoError.from_errno(sys_errno)
        return IoError.IO
    if code == EAI_FAIL:
        return IoError.IO
    return IoError.IO


def _append_unique(mut out: List[SockAddr], var addr: SockAddr):
    for i in range(len(out)):
        if out[i] == addr:
            return
    out.append(addr^)


struct _DnsResolveReq(not Movable):
    var host: String
    var family: c_int
    var port: UInt16
    var out: MutPointer[List[SockAddr], MutUntrackedOrigin]

    def __init__(
        out self,
        var host: String,
        family: c_int,
        port: UInt16,
        out_list: MutPointer[List[SockAddr], MutUntrackedOrigin],
    ):
        self.host = host^
        self.family = family
        self.port = port
        self.out = out_list


def _dns_resolve_worker(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int32:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var req = ctx.unsafe_bitcast[_DnsResolveReq]()
        var hints = make_addrinfo_hints(
            family=req[].family,
            socktype=SOCK_STREAM,
            protocol=0,
            flags=0,
        )
        var res_opt: Optional[MutOpaquePointer[MutUntrackedOrigin]] = None
        var rc = getaddrinfo(req[].host, Pointer(to=hints), Pointer(to=res_opt))
        if rc != 0:
            var sys_err = errno_val() if rc == EAI_SYSTEM else Int32(0)
            return _map_eai_error(rc, sys_err).code

        if case .some(head) = res_opt:
            var cur_opt: Optional[
                MutOpaquePointer[MutUntrackedOrigin]
            ] = Optional(head)
            var port_be = htons(req[].port)
            while True:
                if case .some(cur) = cur_opt:
                    ref ai = cur.unsafe_bitcast[addrinfo]()[]
                    var fam = addrinfo_family(ai)
                    var alen = addrinfo_addrlen(ai)
                    if case .some(sa_raw) = addrinfo_addr(ai):
                        if (
                            fam == AF_INET
                            and Int(alen) >= size_of[sockaddr_in]()
                        ):
                            var storage = sockaddr_storage()
                            comptime if CompilationTarget.is_macos():
                                var sa = sa_raw.unsafe_bitcast[
                                    sockaddr_in_macos
                                ]()[].copy()
                                sa.sin_port = port_be
                                Pointer(to=storage).unsafe_bitcast[
                                    sockaddr_in_macos
                                ]().unsafe_write(sa^)
                            else:
                                var sa = sa_raw.unsafe_bitcast[
                                    sockaddr_in_linux
                                ]()[].copy()
                                sa.sin_port = port_be
                                Pointer(to=storage).unsafe_bitcast[
                                    sockaddr_in_linux
                                ]().unsafe_write(sa^)
                            _append_unique(
                                req[].out[],
                                SockAddr(
                                    storage, UInt32(size_of[sockaddr_in]())
                                ),
                            )
                        elif (
                            fam == AF_INET6
                            and Int(alen) >= size_of[sockaddr_in6]()
                        ):
                            var storage = sockaddr_storage()
                            comptime if CompilationTarget.is_macos():
                                var sa6 = sa_raw.unsafe_bitcast[
                                    sockaddr_in6_macos
                                ]()[].copy()
                                sa6.sin6_port = port_be
                                Pointer(to=storage).unsafe_bitcast[
                                    sockaddr_in6_macos
                                ]().unsafe_write(sa6^)
                            else:
                                var sa6 = sa_raw.unsafe_bitcast[
                                    sockaddr_in6_linux
                                ]()[].copy()
                                sa6.sin6_port = port_be
                                Pointer(to=storage).unsafe_bitcast[
                                    sockaddr_in6_linux
                                ]().unsafe_write(sa6^)
                            _append_unique(
                                req[].out[],
                                SockAddr(
                                    storage, UInt32(size_of[sockaddr_in6]())
                                ),
                            )
                    cur_opt = addrinfo_next(ai)
                else:
                    break
            freeaddrinfo(head)

        var count = len(req[].out[])
        if count == 0:
            return IoError.NOENT.code
        return Int32(count)
    else:
        return IoError.NOT_SUPPORTED.code


def resolve_host[
    I: Io
](
    mut io: I,
    host: String,
    port: UInt16,
    family: Int32 = Int32(AF_UNSPEC),
) raises IoError -> List[SockAddr]:
    """Resolves `host:port` asynchronously without stalling the reactor thread (`2.4`).

    - Literal IPv4/IPv6 addresses return immediately with zero syscalls.
    - Under `SimProactor` (`io.io_is_simulated()`), only literals and
      `"localhost"` (`127.0.0.1` / `::1`) resolve deterministically.
    - Otherwise offloads `getaddrinfo` onto the bounded persistent blocking pool
      via `io.io_blocking` and frees results with `freeaddrinfo`.
    """
    if host.byte_length() == 0:
        raise IoError.INVAL

    # Literal IPv4 / IPv6 fast path (zero syscalls, no worker offload).
    try:
        var lit = SockAddr.parse_ip(host, port)
        if family != Int32(AF_UNSPEC):
            if family == Int32(AF_INET) and not lit.is_ipv4():
                raise IoError.NOENT
            if family == Int32(AF_INET6) and not lit.is_ipv6():
                raise IoError.NOENT
            if family != Int32(AF_INET) and family != Int32(AF_INET6):
                raise IoError.NOT_SUPPORTED
        var out = List[SockAddr](capacity=1)
        out.append(lit^)
        return out^
    except err:
        if err != IoError.INVAL:
            raise err

    # Deterministic DST path on `SimProactor` (`6.3`).
    if io.io_is_simulated():
        if (
            family != Int32(AF_UNSPEC)
            and family != Int32(AF_INET)
            and family != Int32(AF_INET6)
        ):
            raise IoError.NOT_SUPPORTED
        var sim_res = io.io_sim_dns_lookup(host)
        var eff_port = port if port != UInt16(0) else sim_res[1]
        var out = List[SockAddr](capacity=len(sim_res[0]))
        for i in range(len(sim_res[0])):
            var sa = SockAddr.parse_ip(sim_res[0][i], eff_port)
            if family == Int32(AF_INET) and not sa.is_ipv4():
                continue
            if family == Int32(AF_INET6) and not sa.is_ipv6():
                continue
            _append_unique(out, sa^)
        if len(out) == 0:
            raise IoError.NOENT
        return out^

    var results = List[SockAddr]()
    var req = _DnsResolveReq(
        host.copy(),
        c_int(family),
        port,
        Pointer(to=results).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var ctx = (
        Pointer(to=req)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](ctx)
    _ = io.io_blocking(_dns_resolve_worker, ctx)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](ctx)
    _ = req
    return results^


def resolve_host_with[
    I: Io
](
    mut io: I,
    host: String,
    port: UInt16,
    family: Int32 = Int32(AF_UNSPEC),
    timeout: Optional[Duration] = None,
    stop_token: StopToken = StopToken(),
) raises IoError -> List[SockAddr]:
    """Resolves `host:port` asynchronously with optional `timeout` and `stop_token`.

    - Literal IPv4/IPv6 addresses return immediately with zero syscalls.
    - Checks `stop_token` before starting and after lookup, and enforces
      `timeout` via `TimeoutStopGuard` / `io.io_now_ns()`.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    if host.byte_length() == 0:
        raise IoError.INVAL

    # Literal IPv4 / IPv6 fast path (zero syscalls, no worker offload).
    try:
        var lit = SockAddr.parse_ip(host, port)
        if family != Int32(AF_UNSPEC):
            if family == Int32(AF_INET) and not lit.is_ipv4():
                raise IoError.NOENT
            if family == Int32(AF_INET6) and not lit.is_ipv6():
                raise IoError.NOENT
            if family != Int32(AF_INET) and family != Int32(AF_INET6):
                raise IoError.NOT_SUPPORTED
        var out = List[SockAddr](capacity=1)
        out.append(lit^)
        return out^
    except err:
        if err != IoError.INVAL:
            raise err

    var deadline_ns: Optional[UInt64] = None
    if case .some(dur) = timeout:
        deadline_ns = Optional(io.io_now_ns() + dur.as_ns())

    var tmo_guard = TimeoutStopGuard()
    if not tmo_guard.arm_optional(io.worker(), timeout, stop_token):
        tmo_guard.disarm(io.worker())
        raise IoError.STOPPED
    try:
        var addrs = resolve_host(io, host, port, family)
        tmo_guard.disarm(io.worker())
        if tmo_guard.was_outer_stopped() or stop_token.stop_requested():
            raise IoError.STOPPED
        if tmo_guard.was_timed_out():
            raise IoError.TIMED_OUT
        if case .some(dl) = deadline_ns:
            if io.io_now_ns() >= dl:
                raise IoError.TIMED_OUT
        return addrs^
    except err:
        tmo_guard.disarm(io.worker())
        if tmo_guard.was_outer_stopped() or stop_token.stop_requested():
            raise IoError.STOPPED
        if tmo_guard.was_timed_out():
            raise IoError.TIMED_OUT
        raise err


def connect_host[
    I: Io
](
    mut io: I,
    host: String,
    port: UInt16,
    family: Int32 = Int32(AF_UNSPEC),
) raises IoError -> TcpStream:
    """Resolves `host:port` via `resolve_host` and connects to the first reachable address (`2.4`).
    """
    var addrs = resolve_host(io, host, port, family)
    if len(addrs) == 0:
        raise IoError.NOENT
    var last_err = IoError.CONNREFUSED
    for i in range(len(addrs)):
        try:
            return TcpStream.connect(io, addrs[i])
        except err:
            last_err = err
    raise last_err


# ===-----------------------------------------------------------------------===#
# Opt-In Pure-Async RFC 1035 DNS Wire Codec & Bounded TTL Cache (`2.4` Part 2)
# ===-----------------------------------------------------------------------===#

comptime DNS_TYPE_A: UInt16 = 1
comptime DNS_TYPE_CNAME: UInt16 = 5
comptime DNS_TYPE_SOA: UInt16 = 6
comptime DNS_TYPE_AAAA: UInt16 = 28
comptime DNS_CLASS_IN: UInt16 = 1

comptime DNS_FLAG_QR: UInt16 = 0x8000
comptime DNS_FLAG_TC: UInt16 = 0x0200
comptime DNS_FLAG_RD: UInt16 = 0x0100
comptime DNS_RCODE_MASK: UInt16 = 0x000F
comptime DNS_RCODE_OK: UInt16 = 0
comptime DNS_RCODE_FORMERR: UInt16 = 1
comptime DNS_RCODE_SERVFAIL: UInt16 = 2
comptime DNS_RCODE_NXDOMAIN: UInt16 = 3
comptime DNS_RCODE_NOTIMP: UInt16 = 4
comptime DNS_RCODE_REFUSED: UInt16 = 5

comptime DNS_CACHE_CAP: Int = 64
comptime DNS_CACHE_MAX_NAME_LEN: Int = 255
comptime DNS_CACHE_MAX_ADDRS: Int = 8
comptime DNS_DEFAULT_MAX_TTL_SECS: UInt64 = 3600
comptime DNS_DEFAULT_NEGATIVE_TTL_SECS: UInt64 = 60


@inline(.always)
def _dns_read_u16_be(pkt: Span[UInt8, _], off: Int) -> UInt16:
    return (UInt16(pkt[off]) << 8) | UInt16(pkt[off + 1])


@inline(.always)
def _dns_read_u32_be(pkt: Span[UInt8, _], off: Int) -> UInt32:
    return (
        (UInt32(pkt[off]) << 24)
        | (UInt32(pkt[off + 1]) << 16)
        | (UInt32(pkt[off + 2]) << 8)
        | UInt32(pkt[off + 3])
    )


@inline(.always)
def _dns_write_u16_be(
    buf: MutPointer[UInt8, MutUntrackedOrigin], off: Int, v: UInt16
):
    buf[unsafe_offset=off] = UInt8((v >> 8) & 0xFF)
    buf[unsafe_offset=off + 1] = UInt8(v & 0xFF)


@inline(.always)
def _dns_ascii_lower(b: UInt8) -> UInt8:
    if b >= UInt8(ord("A")) and b <= UInt8(ord("Z")):
        return b + UInt8(32)
    return b


def _dns_trimmed_len(name_bytes: Span[UInt8, _]) -> Int:
    var n = len(name_bytes)
    while n > 0 and name_bytes[n - 1] == UInt8(ord(".")):
        n -= 1
    return n


def encode_dns_query_into(
    tx_id: UInt16,
    name: String,
    qtype: UInt16,
    buf: MutPointer[UInt8, MutUntrackedOrigin],
    cap: Int,
) raises IoError -> Int:
    """Encodes an RFC 1035 DNS query packet directly into `buf[0..cap]`.

    Returns encoded packet length in bytes. Raises `IoError.INVAL` if `name`
    or buffer capacity is invalid. Zero heap allocations.
    """
    var bytes = name.as_bytes()
    var end = _dns_trimmed_len(bytes)
    if end <= 0 or end > DNS_CACHE_MAX_NAME_LEN:
        raise IoError.INVAL
    if cap < 12 + end + 2 + 4:
        raise IoError.INVAL

    # 12-byte RFC 1035 header
    _dns_write_u16_be(buf, 0, tx_id)
    _dns_write_u16_be(buf, 2, DNS_FLAG_RD)
    _dns_write_u16_be(buf, 4, UInt16(1))  # QDCOUNT = 1
    _dns_write_u16_be(buf, 6, UInt16(0))  # ANCOUNT = 0
    _dns_write_u16_be(buf, 8, UInt16(0))  # NSCOUNT = 0
    _dns_write_u16_be(buf, 10, UInt16(0))  # ARCOUNT = 0

    var out_pos = 12
    var label_start = 0
    for i in range(end + 1):
        var at_sep = (i == end) or (bytes[i] == UInt8(ord(".")))
        if at_sep:
            var label_len = i - label_start
            if label_len <= 0 or label_len > 63:
                raise IoError.INVAL
            if out_pos + 1 + label_len + 5 > cap:
                raise IoError.INVAL
            buf[unsafe_offset=out_pos] = UInt8(label_len)
            out_pos += 1
            for j in range(label_start, i):
                var c = bytes[j]
                if c == 0:
                    raise IoError.INVAL
                buf[unsafe_offset=out_pos] = c
                out_pos += 1
            label_start = i + 1

    buf[unsafe_offset=out_pos] = UInt8(0)
    out_pos += 1
    _dns_write_u16_be(buf, out_pos, qtype)
    _dns_write_u16_be(buf, out_pos + 2, DNS_CLASS_IN)
    return out_pos + 4


def encode_dns_query(
    tx_id: UInt16, name: String, qtype: UInt16, mut out: List[UInt8]
) raises IoError:
    """Encodes an RFC 1035 DNS query packet for `(tx_id, name, qtype)` into `out`.
    """
    var tmp = Array[UInt8, 512](fill=UInt8(0))
    var ptr = tmp.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var n = encode_dns_query_into(tx_id, name, qtype, ptr, 512)
    out.clear()
    for i in range(n):
        out.append(tmp[i])


def skip_dns_name(pkt: Span[UInt8, _], start_off: Int) raises IoError -> Int:
    """Advances past an RFC 1035 domain name (including compression pointers).

    Validates compression pointer targets and rejects cycles/truncation with
    `IoError.INVAL`.
    """
    var n = len(pkt)
    if start_off < 0 or start_off >= n:
        raise IoError.INVAL
    var cur = start_off
    var end_off = -1
    var steps = 0
    while True:
        if cur >= n or steps > 128:
            raise IoError.INVAL
        steps += 1
        var tag = Int(pkt[cur])
        if tag == 0:
            if end_off < 0:
                end_off = cur + 1
            return end_off
        var kind = tag & 0xC0
        if kind == 0xC0:
            if cur + 1 >= n:
                raise IoError.INVAL
            if end_off < 0:
                end_off = cur + 2
            var target = ((tag & 0x3F) << 8) | Int(pkt[cur + 1])
            if target >= n:
                raise IoError.INVAL
            cur = target
        elif kind == 0:
            var label_len = tag
            cur += 1 + label_len
            if cur > n:
                raise IoError.INVAL
        else:
            raise IoError.INVAL


def _map_dns_rcode(rcode: UInt16) -> IoError:
    if rcode == DNS_RCODE_NXDOMAIN:
        return IoError.NOENT
    if rcode == DNS_RCODE_FORMERR:
        return IoError.INVAL
    if rcode == DNS_RCODE_SERVFAIL:
        return IoError.AGAIN
    if rcode == DNS_RCODE_NOTIMP:
        return IoError.NOT_SUPPORTED
    if rcode == DNS_RCODE_REFUSED:
        return IoError.ACCES
    return IoError.IO


def parse_dns_response(
    pkt: Span[UInt8, _],
    expected_tx_id: UInt16,
    qtype: UInt16,
    port: UInt16,
    mut out_addrs: List[SockAddr],
) raises IoError -> Tuple[Bool, UInt32]:
    """Parses an RFC 1035 DNS response packet into `out_addrs`.

    Returns `(truncated, min_ttl_secs)`:
      - If the `TC` (truncated) bit is set, returns `(True, 0)` cleanly so
        callers can fall back to TCP DNS transport.
      - Maps DNS RCODEs (`NXDOMAIN -> NOENT`, `SERVFAIL -> AGAIN`, etc.).
      - Handles compression pointers and extracts matching A (`rdlen=4`) and
        AAAA (`rdlen=16`) RRs when `rclass == IN`.
    """
    var n = len(pkt)
    if n < 12:
        raise IoError.INVAL
    var rx_id = _dns_read_u16_be(pkt, 0)
    if rx_id != expected_tx_id:
        raise IoError.INVAL
    var flags = _dns_read_u16_be(pkt, 2)
    if (flags & DNS_FLAG_QR) == 0:
        raise IoError.INVAL
    if (flags & DNS_FLAG_TC) != 0:
        return (True, UInt32(0))
    var rcode = flags & DNS_RCODE_MASK
    if rcode != DNS_RCODE_OK:
        raise _map_dns_rcode(rcode)

    var qdcount = Int(_dns_read_u16_be(pkt, 4))
    var ancount = Int(_dns_read_u16_be(pkt, 6))
    var nscount = Int(_dns_read_u16_be(pkt, 8))
    var off = 12

    for _ in range(qdcount):
        off = skip_dns_name(pkt, off)
        if off + 4 > n:
            raise IoError.INVAL
        off += 4

    var min_ttl = UInt32.max
    var found_any = False
    for _ in range(ancount):
        off = skip_dns_name(pkt, off)
        if off + 10 > n:
            raise IoError.INVAL
        var rtype = _dns_read_u16_be(pkt, off)
        var rclass = _dns_read_u16_be(pkt, off + 2)
        var ttl = _dns_read_u32_be(pkt, off + 4)
        var rdlen = Int(_dns_read_u16_be(pkt, off + 8))
        off += 10
        if off + rdlen > n:
            raise IoError.INVAL

        if rclass == DNS_CLASS_IN and rtype == qtype:
            if rtype == DNS_TYPE_A and rdlen == 4:
                var ip = _dns_read_u32_be(pkt, off)
                _append_unique(out_addrs, SockAddr.ipv4(ip, port))
                if ttl < min_ttl:
                    min_ttl = ttl
                found_any = True
            elif rtype == DNS_TYPE_AAAA and rdlen == 16:
                var ip6 = Array[UInt8, 16](fill=UInt8(0))
                for k in range(16):
                    ip6[k] = pkt[off + k]
                _append_unique(out_addrs, SockAddr.ipv6(ip6, port))
                if ttl < min_ttl:
                    min_ttl = ttl
                found_any = True
        off += rdlen

    if not found_any:
        var found_soa = False
        var soa_ttl = UInt32.max
        for _ in range(nscount):
            if off >= n:
                break
            off = skip_dns_name(pkt, off)
            if off + 10 > n:
                raise IoError.INVAL
            var rtype = _dns_read_u16_be(pkt, off)
            var rclass = _dns_read_u16_be(pkt, off + 2)
            var ttl = _dns_read_u32_be(pkt, off + 4)
            var rdlen = Int(_dns_read_u16_be(pkt, off + 8))
            off += 10
            if off + rdlen > n:
                raise IoError.INVAL
            if rclass == DNS_CLASS_IN and rtype == DNS_TYPE_SOA:
                var rdata_end = off + rdlen
                var p = skip_dns_name(pkt, off)
                p = skip_dns_name(pkt, p)
                if p + 20 > rdata_end:
                    raise IoError.INVAL
                var soa_min = _dns_read_u32_be(pkt, p + 16)
                var eff = ttl if ttl < soa_min else soa_min
                if eff < soa_ttl:
                    soa_ttl = eff
                found_soa = True
            off += rdlen
        min_ttl = soa_ttl if found_soa else UInt32(0)
    return (False, min_ttl)


@inline(.always)
def _sockaddr_with_port(addr: SockAddr, port: UInt16) -> SockAddr:
    var out = addr.copy()
    var be = htons(port)
    if out.is_ipv4():
        comptime if CompilationTarget.is_macos():
            Pointer(to=out.storage).unsafe_bitcast[
                sockaddr_in_macos
            ]()[].sin_port = be
        else:
            Pointer(to=out.storage).unsafe_bitcast[
                sockaddr_in_linux
            ]()[].sin_port = be
    elif out.is_ipv6():
        comptime if CompilationTarget.is_macos():
            Pointer(to=out.storage).unsafe_bitcast[
                sockaddr_in6_macos
            ]()[].sin6_port = be
        else:
            Pointer(to=out.storage).unsafe_bitcast[
                sockaddr_in6_linux
            ]()[].sin6_port = be
    return out^


struct _DnsCacheEntry(Copyable, Defaultable, Movable):
    var valid: Bool
    var qtype: UInt16
    var name_len: UInt16
    var addr_count: UInt8
    var name_bytes: Array[UInt8, DNS_CACHE_MAX_NAME_LEN]
    var addrs: Array[SockAddr, DNS_CACHE_MAX_ADDRS]
    var expires_ns: UInt64
    var last_used_seq: UInt64

    def __init__(out self):
        self.valid = False
        self.qtype = 0
        self.name_len = 0
        self.addr_count = 0
        self.name_bytes = Array[UInt8, DNS_CACHE_MAX_NAME_LEN](fill=UInt8(0))
        self.addrs = Array[SockAddr, DNS_CACHE_MAX_ADDRS](fill=SockAddr())
        self.expires_ns = 0
        self.last_used_seq = 0

    def matches(
        self, name_bytes: Span[UInt8, _], n_len: Int, qtype: UInt16
    ) -> Bool:
        if not self.valid or self.qtype != qtype or Int(self.name_len) != n_len:
            return False
        for i in range(n_len):
            if self.name_bytes[i] != _dns_ascii_lower(name_bytes[i]):
                return False
        return True


struct AsyncDnsResolver(Copyable, Movable):
    """Opt-in pure-async RFC 1035 DNS resolver with UDP+TCP fallback and bounded TTL cache (`2.4`).

    - Sends A (`1`) / AAAA (`28`) queries asynchronously via `UdpSocket`.
    - Automatically falls back to 2-byte length-prefixed `TcpStream` when the
      `TC` (truncated) bit is set in the UDP response.
    - Bounded inline TTL cache (`max_entries <= 64`) achieves **zero heap
      allocations** (`alloc_spy == 0`) on `resolve_into` / `resolve_one` cache
      hits and expires entries against `io.io_now_ns()`.
    """

    var nameserver: SockAddr
    var timeout: Duration
    var max_ttl_secs: UInt64
    var negative_ttl_secs: UInt64
    var cache_hits: Int
    var cache_misses: Int
    var _cap: Int
    var _tx_seq: UInt16
    var _lru_seq: UInt64
    var _cache: List[_DnsCacheEntry]

    def __init__(
        out self,
        nameserver: SockAddr = SockAddr.from_ipv4_octets(
            1, 1, 1, 1, UInt16(53)
        ),
        timeout: Duration = Duration.secs(2),
        max_cache_entries: Int = DNS_CACHE_CAP,
        max_ttl_secs: UInt64 = DNS_DEFAULT_MAX_TTL_SECS,
        negative_ttl_secs: UInt64 = DNS_DEFAULT_NEGATIVE_TTL_SECS,
    ):
        self.nameserver = nameserver.copy()
        self.timeout = timeout
        self.max_ttl_secs = max_ttl_secs
        self.negative_ttl_secs = negative_ttl_secs
        self.cache_hits = 0
        self.cache_misses = 0
        var c = max_cache_entries
        if c < 1:
            c = 1
        if c > DNS_CACHE_CAP:
            c = DNS_CACHE_CAP
        self._cap = c
        self._tx_seq = UInt16(0x1024)
        self._lru_seq = 0
        self._cache = List[_DnsCacheEntry](capacity=c)
        for _ in range(c):
            self._cache.append(_DnsCacheEntry())

    @inline(.always)
    def clear_cache(mut self):
        for i in range(self._cap):
            self._cache[i].valid = False
        self.cache_hits = 0
        self.cache_misses = 0

    def cache_size(self) -> Int:
        var count = 0
        for i in range(self._cap):
            if self._cache[i].valid:
                count += 1
        return count

    @inline(.always)
    def _next_tx_id(mut self) -> UInt16:
        self._tx_seq += UInt16(1)
        if self._tx_seq == 0:
            self._tx_seq = UInt16(1)
        return self._tx_seq

    def _lookup_cache(
        mut self,
        name_bytes: Span[UInt8, _],
        n_len: Int,
        qtype: UInt16,
        port: UInt16,
        now_ns: UInt64,
        mut out_addrs: List[SockAddr],
    ) -> Int:
        """Looks up `(name, qtype)` in the bounded cache without allocating.

        Returns number of addresses appended to `out_addrs` on hit, or `-1` on miss/expiry.
        """
        for i in range(self._cap):
            if self._cache[i].matches(name_bytes, n_len, qtype):
                if now_ns >= self._cache[i].expires_ns:
                    self._cache[i].valid = False
                    return -1
                self._lru_seq += 1
                self._cache[i].last_used_seq = self._lru_seq
                var cnt = Int(self._cache[i].addr_count)
                for k in range(cnt):
                    _append_unique(
                        out_addrs,
                        _sockaddr_with_port(self._cache[i].addrs[k], port),
                    )
                return cnt
        return -1

    def _lookup_cache_one(
        mut self,
        name_bytes: Span[UInt8, _],
        n_len: Int,
        qtype: UInt16,
        port: UInt16,
        now_ns: UInt64,
    ) -> Optional[SockAddr]:
        for i in range(self._cap):
            if self._cache[i].matches(name_bytes, n_len, qtype):
                if now_ns >= self._cache[i].expires_ns:
                    self._cache[i].valid = False
                    return None
                if self._cache[i].addr_count == 0:
                    return None
                self._lru_seq += 1
                self._cache[i].last_used_seq = self._lru_seq
                return _sockaddr_with_port(self._cache[i].addrs[0], port)
        return None

    def _insert_cache(
        mut self,
        name_bytes: Span[UInt8, _],
        n_len: Int,
        qtype: UInt16,
        ttl_secs: UInt32,
        now_ns: UInt64,
        addrs: List[SockAddr],
        start_idx: Int,
    ):
        if ttl_secs == 0 or start_idx > len(addrs):
            return
        if n_len <= 0 or n_len > DNS_CACHE_MAX_NAME_LEN:
            return
        var eff_ttl = UInt64(ttl_secs)
        if eff_ttl > self.max_ttl_secs:
            eff_ttl = self.max_ttl_secs
        if eff_ttl == 0:
            return
        var expires = now_ns + eff_ttl * UInt64(1_000_000_000)

        var slot = -1
        var first_free = -1
        var oldest_seq = UInt64.max
        var oldest_slot = 0
        for i in range(self._cap):
            if self._cache[i].matches(name_bytes, n_len, qtype):
                slot = i
                break
            if not self._cache[i].valid:
                if first_free < 0:
                    first_free = i
            elif self._cache[i].last_used_seq < oldest_seq:
                oldest_seq = self._cache[i].last_used_seq
                oldest_slot = i
        if slot < 0:
            slot = first_free if first_free >= 0 else oldest_slot

        self._lru_seq += 1
        self._cache[slot].valid = True
        self._cache[slot].qtype = qtype
        self._cache[slot].name_len = UInt16(n_len)
        for i in range(n_len):
            self._cache[slot].name_bytes[i] = _dns_ascii_lower(name_bytes[i])
        var n_store = len(addrs) - start_idx
        if n_store > DNS_CACHE_MAX_ADDRS:
            n_store = DNS_CACHE_MAX_ADDRS
        self._cache[slot].addr_count = UInt8(n_store)
        for k in range(n_store):
            self._cache[slot].addrs[k] = _sockaddr_with_port(
                addrs[start_idx + k], UInt16(0)
            )
        self._cache[slot].expires_ns = expires
        self._cache[slot].last_used_seq = self._lru_seq

    def _query_tcp[
        I: Io
    ](
        mut self,
        mut io: I,
        qbuf_ptr: MutPointer[UInt8, MutUntrackedOrigin],
        qlen: Int,
        tx_id: UInt16,
        qtype: UInt16,
        port: UInt16,
        mut out_addrs: List[SockAddr],
    ) raises IoError -> UInt32:
        var conn = TcpStream.connect(io, self.nameserver)
        var tmo_ns = self.timeout.as_ns()
        var use_tmo = io.supports_concurrency() and tmo_ns > 0
        with conn^.closing(io) as c:
            var frame = Array[UInt8, 514](fill=UInt8(0))
            frame[0] = UInt8((qlen >> 8) & 0xFF)
            frame[1] = UInt8(qlen & 0xFF)
            for i in range(qlen):
                frame[2 + i] = qbuf_ptr[unsafe_offset=i]
            _ = c[].send_all(io, Span(frame)[0 : 2 + qlen])

            var hdr2 = Array[UInt8, 2](fill=UInt8(0))
            var got_hdr = 0
            while got_hdr < 2:
                var n = (
                    c[]
                    .recv_timeout(
                        io,
                        Span(hdr2)[got_hdr:2],
                        self.timeout,
                    ) if use_tmo else c[]
                    .recv(io, Span(hdr2)[got_hdr:2])
                )
                if n <= 0:
                    raise IoError.EOF
                got_hdr += n
            var msg_len = (Int(hdr2[0]) << 8) | Int(hdr2[1])
            if msg_len < 12:
                raise IoError.INVAL

            var rx_vec = List[UInt8](capacity=msg_len)
            rx_vec.resize(msg_len, UInt8(0))
            var got = 0
            while got < msg_len:
                var n = (
                    c[]
                    .recv_timeout(
                        io,
                        Span(rx_vec)[got:msg_len],
                        self.timeout,
                    ) if use_tmo else c[]
                    .recv(io, Span(rx_vec)[got:msg_len])
                )
                if n <= 0:
                    raise IoError.EOF
                got += n
            var parsed = parse_dns_response(
                Span(rx_vec), tx_id, qtype, port, out_addrs
            )
            if parsed[0]:
                raise IoError.IO
            return parsed[1]

    def _query_wire[
        I: Io
    ](
        mut self,
        mut io: I,
        name: String,
        qtype: UInt16,
        port: UInt16,
        mut out_addrs: List[SockAddr],
    ) raises IoError -> UInt32:
        var qbuf = Array[UInt8, 512](fill=UInt8(0))
        var qptr = qbuf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var tx_id = self._next_tx_id()
        var qlen = encode_dns_query_into(tx_id, name, qtype, qptr, 512)

        var truncated = False
        var min_ttl = UInt32(0)
        var start_len = len(out_addrs)

        var sock = UdpSocket.bind(
            io, SockAddr.any_ipv6(0)
        ) if self.nameserver.is_ipv6() and not io.io_is_simulated() else UdpSocket.unbound(
            io
        )
        with sock^.closing(io) as s:
            _ = s.send_to(io, Span(qbuf)[0:qlen], self.nameserver)
            var rxbuf = Array[UInt8, 2048](fill=UInt8(0))
            var attempts = 0
            while attempts < 4:
                attempts += 1
                var recv_res = s.recv_from_timeout(
                    io, Span(rxbuf), self.timeout
                ) if io.supports_concurrency() and self.timeout.as_ns() > 0 else s.recv_from(
                    io, Span(rxbuf)
                )
                var rlen = recv_res[0]
                if rlen < 12:
                    continue
                if _dns_read_u16_be(Span(rxbuf)[0:rlen], 0) != tx_id:
                    continue
                var parsed = parse_dns_response(
                    Span(rxbuf)[0:rlen], tx_id, qtype, port, out_addrs
                )
                truncated = parsed[0]
                min_ttl = parsed[1]
                break

        if truncated:
            out_addrs.resize(start_len, SockAddr())
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](qptr)
            min_ttl = self._query_tcp(
                io, qptr, qlen, tx_id, qtype, port, out_addrs
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](qptr)
        _ = qbuf
        return min_ttl

    def resolve_into[
        I: Io
    ](
        mut self,
        mut io: I,
        host: String,
        port: UInt16,
        mut out_addrs: List[SockAddr],
        family: Int32 = Int32(AF_UNSPEC),
    ) raises IoError -> Int:
        """Resolves `host:port` into caller-supplied `out_addrs` (`alloc_spy == 0` on cache hits).
        """
        out_addrs.clear()
        if host.byte_length() == 0:
            raise IoError.INVAL

        # Literal IP fast path (zero syscalls, zero allocations when capacity >= 1)
        try:
            var lit = SockAddr.parse_ip(host, port)
            if family != Int32(AF_UNSPEC):
                if family == Int32(AF_INET) and not lit.is_ipv4():
                    raise IoError.NOENT
                if family == Int32(AF_INET6) and not lit.is_ipv6():
                    raise IoError.NOENT
                if family != Int32(AF_INET) and family != Int32(AF_INET6):
                    raise IoError.NOT_SUPPORTED
            out_addrs.append(lit^)
            return 1
        except err:
            if err != IoError.INVAL:
                raise err

        var h_bytes = host.as_bytes()
        var n_len = _dns_trimmed_len(h_bytes)
        if n_len <= 0 or n_len > DNS_CACHE_MAX_NAME_LEN:
            raise IoError.INVAL
        var now_ns = io.io_now_ns()

        var want_v4 = family == Int32(AF_UNSPEC) or family == Int32(AF_INET)
        var want_v6 = family == Int32(AF_UNSPEC) or family == Int32(AF_INET6)
        if not want_v4 and not want_v6:
            raise IoError.NOT_SUPPORTED

        # Fast-path cache probe (zero heap allocations when `out_addrs` has capacity)
        var hit4 = -1
        var hit6 = -1
        if want_v4 and not want_v6:
            hit4 = self._lookup_cache(
                h_bytes, n_len, DNS_TYPE_A, port, now_ns, out_addrs
            )
            if hit4 >= 0:
                self.cache_hits += 1
                if hit4 > 0:
                    return len(out_addrs)
                raise IoError.NOENT
        elif want_v6 and not want_v4:
            hit6 = self._lookup_cache(
                h_bytes, n_len, DNS_TYPE_AAAA, port, now_ns, out_addrs
            )
            if hit6 >= 0:
                self.cache_hits += 1
                if hit6 > 0:
                    return len(out_addrs)
                raise IoError.NOENT
        else:
            hit4 = self._lookup_cache(
                h_bytes, n_len, DNS_TYPE_A, port, now_ns, out_addrs
            )
            hit6 = self._lookup_cache(
                h_bytes, n_len, DNS_TYPE_AAAA, port, now_ns, out_addrs
            )
            if hit4 >= 0 and hit6 >= 0:
                self.cache_hits += 1
                if (hit4 + hit6) > 0:
                    return len(out_addrs)
                raise IoError.NOENT

        self.cache_misses += 1
        var had_nxdomain = False
        var last_err = IoError.NOENT
        var got_any = len(out_addrs) > 0

        if want_v4 and hit4 < 0:
            var base_idx = len(out_addrs)
            try:
                var ttl4 = self._query_wire(
                    io, host, DNS_TYPE_A, port, out_addrs
                )
                if len(out_addrs) > base_idx:
                    got_any = True
                    self._insert_cache(
                        h_bytes,
                        n_len,
                        DNS_TYPE_A,
                        ttl4,
                        now_ns,
                        out_addrs,
                        base_idx,
                    )
                elif self.negative_ttl_secs > 0:
                    var neg_ttl4 = UInt32(self.negative_ttl_secs)
                    if ttl4 > 0 and UInt64(ttl4) < self.negative_ttl_secs:
                        neg_ttl4 = ttl4
                    self._insert_cache(
                        h_bytes,
                        n_len,
                        DNS_TYPE_A,
                        neg_ttl4,
                        now_ns,
                        out_addrs,
                        base_idx,
                    )
            except err:
                if err == IoError.NOENT:
                    had_nxdomain = True
                elif err == IoError.NOT_SUPPORTED and io.io_is_simulated():
                    pass
                else:
                    last_err = err
                    if not want_v6 and not got_any:
                        raise err

        if want_v6 and hit6 < 0:
            var base_idx = len(out_addrs)
            try:
                var ttl6 = self._query_wire(
                    io, host, DNS_TYPE_AAAA, port, out_addrs
                )
                if len(out_addrs) > base_idx:
                    got_any = True
                    self._insert_cache(
                        h_bytes,
                        n_len,
                        DNS_TYPE_AAAA,
                        ttl6,
                        now_ns,
                        out_addrs,
                        base_idx,
                    )
                elif self.negative_ttl_secs > 0:
                    var neg_ttl6 = UInt32(self.negative_ttl_secs)
                    if ttl6 > 0 and UInt64(ttl6) < self.negative_ttl_secs:
                        neg_ttl6 = ttl6
                    self._insert_cache(
                        h_bytes,
                        n_len,
                        DNS_TYPE_AAAA,
                        neg_ttl6,
                        now_ns,
                        out_addrs,
                        base_idx,
                    )
            except err:
                if err == IoError.NOENT:
                    had_nxdomain = True
                elif not got_any:
                    last_err = err

        if got_any:
            return len(out_addrs)
        if io.io_is_simulated() and host == "localhost":
            if want_v4:
                out_addrs.append(SockAddr.loopback(port))
            elif want_v6:
                out_addrs.append(SockAddr.ipv6_loopback(port))
            return len(out_addrs)
        if had_nxdomain:
            raise IoError.NOENT
        raise last_err

    def resolve_one[
        I: Io
    ](
        mut self,
        mut io: I,
        host: String,
        port: UInt16,
        family: Int32 = Int32(AF_UNSPEC),
    ) raises IoError -> SockAddr:
        """Resolves the first `SockAddr` for `host:port` (`alloc_spy == 0` on cache hits).
        """
        if host.byte_length() == 0:
            raise IoError.INVAL
        try:
            var lit = SockAddr.parse_ip(host, port)
            if family == Int32(AF_INET) and not lit.is_ipv4():
                raise IoError.NOENT
            if family == Int32(AF_INET6) and not lit.is_ipv6():
                raise IoError.NOENT
            return lit^
        except err:
            if err != IoError.INVAL:
                raise err

        var h_bytes = host.as_bytes()
        var n_len = _dns_trimmed_len(h_bytes)
        if n_len > 0 and n_len <= DNS_CACHE_MAX_NAME_LEN:
            var now_ns = io.io_now_ns()
            if family == Int32(AF_UNSPEC) or family == Int32(AF_INET):
                if case .some(hit) = self._lookup_cache_one(
                    h_bytes, n_len, DNS_TYPE_A, port, now_ns
                ):
                    self.cache_hits += 1
                    return hit.copy()
            if family == Int32(AF_UNSPEC) or family == Int32(AF_INET6):
                if case .some(hit) = self._lookup_cache_one(
                    h_bytes, n_len, DNS_TYPE_AAAA, port, now_ns
                ):
                    self.cache_hits += 1
                    return hit.copy()

        var tmp = List[SockAddr](capacity=4)
        _ = self.resolve_into(io, host, port, tmp, family)
        if len(tmp) == 0:
            raise IoError.NOENT
        return tmp[0].copy()

    def resolve[
        I: Io
    ](
        mut self,
        mut io: I,
        host: String,
        port: UInt16,
        family: Int32 = Int32(AF_UNSPEC),
    ) raises IoError -> List[SockAddr]:
        """Resolves `host:port` to all matching `SockAddr`s via async UDP/TCP + TTL cache.
        """
        var out = List[SockAddr](capacity=4)
        _ = self.resolve_into(io, host, port, out, family)
        return out^

    def resolve_with[
        I: Io
    ](
        mut self,
        mut io: I,
        host: String,
        port: UInt16,
        family: Int32 = Int32(AF_UNSPEC),
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> List[SockAddr]:
        """Resolves `host:port` via async UDP/TCP + TTL cache with `timeout` and `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var saved_tmo = self.timeout
        if case .some(dur) = timeout:
            if dur.as_ns() < self.timeout.as_ns():
                self.timeout = dur
        var tmo_guard = TimeoutStopGuard()
        if not tmo_guard.arm_optional(io.worker(), timeout, stop_token):
            tmo_guard.disarm(io.worker())
            self.timeout = saved_tmo
            raise IoError.STOPPED
        var deadline_ns: Optional[UInt64] = None
        if case .some(dur) = timeout:
            deadline_ns = Optional(io.io_now_ns() + dur.as_ns())
        try:
            var out = self.resolve(io, host, port, family)
            tmo_guard.disarm(io.worker())
            self.timeout = saved_tmo
            if tmo_guard.was_outer_stopped() or stop_token.stop_requested():
                raise IoError.STOPPED
            if tmo_guard.was_timed_out():
                raise IoError.TIMED_OUT
            if case .some(dl) = deadline_ns:
                if io.io_now_ns() >= dl:
                    raise IoError.TIMED_OUT
            return out^
        except err:
            tmo_guard.disarm(io.worker())
            self.timeout = saved_tmo
            if tmo_guard.was_outer_stopped() or stop_token.stop_requested():
                raise IoError.STOPPED
            if tmo_guard.was_timed_out():
                raise IoError.TIMED_OUT
            raise err
