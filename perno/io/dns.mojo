"""Layer 5 non-blocking async DNS resolution (`resolve_host`, `connect_host`).

- Literal IPv4/IPv6 fast path: parses locally with zero syscalls and zero
  thread offload.
- Hostnames: runs POSIX `getaddrinfo` **off the reactor thread** via
  `run_blocking` (`perno.io.blocking`), cooperatively suspending the caller so
  the shard never stalls. Always frees results with `freeaddrinfo`.
- Deterministic DST under `SimProactor` (`io.io_is_simulated()`): resolves
  literals and `"localhost"` deterministically without touching host DNS.
- Zero TLS (`LD-5`).
"""

from std.collections import List
from std.ffi import c_int
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.sys import CompilationTarget, size_of

from perno.core.error import IoError
from perno.io.blocking import run_blocking
from perno.io.tcp import SockAddr, TcpStream
from perno.io.traits import Io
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


def _dns_resolve_worker(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Int64:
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
            return Int64(_map_eai_error(rc, sys_err).code)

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
            return Int64(IoError.NOENT.code)
        return Int64(count)
    else:
        return Int64(IoError.NOT_SUPPORTED.code)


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
    - Otherwise offloads `getaddrinfo` via `run_blocking` and frees results
      with `freeaddrinfo`.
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

    # Deterministic DST path on `SimProactor`.
    if io.io_is_simulated():
        if host == "localhost":
            var out = List[SockAddr](capacity=1)
            if family == Int32(AF_UNSPEC) or family == Int32(AF_INET):
                out.append(SockAddr.loopback(port))
                return out^
            if family == Int32(AF_INET6):
                out.append(SockAddr.ipv6_loopback(port))
                return out^
            raise IoError.NOT_SUPPORTED
        raise IoError.NOENT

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
    _ = run_blocking(io, _dns_resolve_worker, ctx)
    _ = req
    return results^


def connect_host[
    I: Io
](
    mut io: I,
    host: String,
    port: UInt16,
    family: Int32 = Int32(AF_UNSPEC),
) raises IoError -> TcpStream[I.Fd]:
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
