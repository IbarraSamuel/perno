"""Layer 5 monomorphized TCP APIs (`SockAddr`, `TcpListener`, `TcpStream`, `RecvStream`) and Layer 0 Senders."""

from std.atomic import Atomic, Ordering
from std.builtin.rebind import downcast
from std.collections import Array
from std.ffi import c_int, c_size_t, c_uint
from std.memory import (
    Allocation,
    ImmOpaquePointer,
    ImmPointer,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
    forget_deinit,
)
from std.net import Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6
from std.sys import CompilationTarget, align_of, inlined_assembly, size_of

from perno.bytes import BufChain
from perno.core.algebra import ComposableSender
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.linear import BufLease
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver, Send, Sender, Sync
from perno.io.stream import (
    AsyncClose,
    AsyncRead,
    AsyncWrite,
    AsyncWriteVectored,
    SplittableStream,
)
from perno.io.traits import Deadline, Io, take_proactor_lease_or_raise
from perno.mem.slab import SlabAllocator, size_class_for_bytes
from perno.proactor.traits import Proactor
from perno.sys.linux_uring import IORING_CQE_F_MORE, IORING_CQE_F_NOTIF
from perno.sys.posix import errno_val
from perno.sys.socket import (
    AF_INET,
    AF_INET6,
    AF_UNIX,
    MSG_DONTWAIT,
    O_CLOEXEC,
    O_RDONLY,
    SHUT_RD,
    SHUT_RDWR,
    SHUT_WR,
    SOCK_CLOEXEC_LINUX,
    SOCK_NONBLOCK_LINUX,
    SOCK_STREAM,
    SUN_PATH_MAX,
    SUN_PATH_OFFSET,
    bind as sys_bind,
    close as sys_close,
    getpeername,
    getsockname,
    iovec,
    listen as sys_listen,
    make_sockaddr_in6,
    make_sockaddr_in_ipv4,
    make_sockaddr_un,
    ntohl,
    ntohs,
    open_file,
    recv as sys_recv,
    set_ipv6_only,
    set_keepalive as sys_set_keepalive,
    set_keepalive_params as sys_set_keepalive_params,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_reuseport,
    set_tcp_nodelay,
    shutdown as sys_shutdown,
    sockaddr_in,
    sockaddr_in6,
    sockaddr_in6_linux,
    sockaddr_in6_macos,
    sockaddr_in6_port,
    sockaddr_in_linux,
    sockaddr_in_macos,
    sockaddr_in_port,
    sockaddr_storage,
    sockaddr_un,
    sockaddr_un_linux,
    sockaddr_un_macos,
    socket as sys_socket,
)


# ===-----------------------------------------------------------------------===#
# `SockAddr` Platform-Normalized Address Wrapper
# ===-----------------------------------------------------------------------===#


def _parse_ipv4_octets_bytes(
    bytes: Span[UInt8, _], start: Int, end: Int
) raises IoError -> UInt32:
    """Zero-allocation parser for an IPv4 dotted-quad `a.b.c.d` byte slice."""
    if start >= end:
        raise IoError.INVAL
    var octets = Array[UInt8, 4](fill=UInt8(0))
    var oct_idx = 0
    var cur = 0
    var digits = 0
    for i in range(start, end):
        var ch = bytes[i]
        if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
            cur = cur * 10 + Int(ch - UInt8(ord("0")))
            digits += 1
            if cur > 255 or digits > 3:
                raise IoError.INVAL
        elif ch == UInt8(ord(".")):
            if digits == 0 or oct_idx >= 3:
                raise IoError.INVAL
            octets[oct_idx] = UInt8(cur)
            oct_idx += 1
            cur = 0
            digits = 0
        else:
            raise IoError.INVAL
    if digits == 0 or oct_idx != 3:
        raise IoError.INVAL
    octets[3] = UInt8(cur)
    return (
        (UInt32(octets[0]) << 24)
        | (UInt32(octets[1]) << 16)
        | (UInt32(octets[2]) << 8)
        | UInt32(octets[3])
    )


def _hex_nibble(ch: UInt8) -> Int:
    if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
        return Int(ch - UInt8(ord("0")))
    if ch >= UInt8(ord("a")) and ch <= UInt8(ord("f")):
        return 10 + Int(ch - UInt8(ord("a")))
    if ch >= UInt8(ord("A")) and ch <= UInt8(ord("F")):
        return 10 + Int(ch - UInt8(ord("A")))
    return -1


def _parse_ipv6_bytes(
    bytes: Span[UInt8, _], start: Int, end: Int
) raises IoError -> Array[UInt8, 16]:
    """Zero-allocation RFC 4291 / RFC 5952 IPv6 address parser (supports `::` and IPv4 tails).
    """
    if start >= end:
        raise IoError.INVAL
    var head = Array[UInt16, 8](fill=UInt16(0))
    var head_len = 0
    var tail = Array[UInt16, 8](fill=UInt16(0))
    var tail_len = 0
    var has_double_colon = False
    var i = start

    if bytes[i] == UInt8(ord(":")):
        if i + 1 >= end or bytes[i + 1] != UInt8(ord(":")):
            raise IoError.INVAL
        has_double_colon = True
        i += 2

    while i < end:
        # Check if this group is an embedded IPv4 dotted-quad tail.
        var has_dot = False
        var scan = i
        while scan < end and bytes[scan] != UInt8(ord(":")):
            if bytes[scan] == UInt8(ord(".")):
                has_dot = True
                break
            scan += 1

        if has_dot:
            var v4 = _parse_ipv4_octets_bytes(bytes, i, end)
            if head_len + tail_len + 2 > 8:
                raise IoError.INVAL
            var hi = UInt16((v4 >> 16) & 0xFFFF)
            var lo = UInt16(v4 & 0xFFFF)
            if has_double_colon:
                tail[tail_len] = hi
                tail[tail_len + 1] = lo
                tail_len += 2
            else:
                head[head_len] = hi
                head[head_len + 1] = lo
                head_len += 2
            break

        var val: UInt32 = 0
        var digits = 0
        while i < end:
            var nib = _hex_nibble(bytes[i])
            if nib < 0:
                break
            val = (val << 4) | UInt32(nib)
            digits += 1
            if digits > 4:
                raise IoError.INVAL
            i += 1

        if digits == 0 or head_len + tail_len >= 8:
            raise IoError.INVAL
        if has_double_colon:
            tail[tail_len] = UInt16(val)
            tail_len += 1
        else:
            head[head_len] = UInt16(val)
            head_len += 1

        if i < end:
            if bytes[i] != UInt8(ord(":")):
                raise IoError.INVAL
            i += 1
            if i == end:
                raise IoError.INVAL
            if bytes[i] == UInt8(ord(":")):
                if has_double_colon:
                    raise IoError.INVAL
                has_double_colon = True
                i += 1
                if i < end and bytes[i] == UInt8(ord(":")):
                    raise IoError.INVAL

    if has_double_colon:
        if head_len + tail_len >= 8:
            raise IoError.INVAL
    else:
        if head_len != 8:
            raise IoError.INVAL

    var out = Array[UInt8, 16](fill=UInt8(0))
    for k in range(head_len):
        out[2 * k] = UInt8((head[k] >> 8) & 0xFF)
        out[2 * k + 1] = UInt8(head[k] & 0xFF)
    var tail_start = 8 - tail_len
    for k in range(tail_len):
        var idx = tail_start + k
        out[2 * idx] = UInt8((tail[k] >> 8) & 0xFF)
        out[2 * idx + 1] = UInt8(tail[k] & 0xFF)
    return out^


def _parse_port_bytes(
    bytes: Span[UInt8, _], start: Int, end: Int
) raises IoError -> UInt16:
    if start >= end:
        raise IoError.INVAL
    var port_val = 0
    var port_digits = 0
    for i in range(start, end):
        var ch = bytes[i]
        if ch < UInt8(ord("0")) or ch > UInt8(ord("9")):
            raise IoError.INVAL
        port_val = port_val * 10 + Int(ch - UInt8(ord("0")))
        port_digits += 1
        if port_val > 65535 or port_digits > 5:
            raise IoError.INVAL
    return UInt16(port_val)


def _write_hex_u16(val: UInt16, mut writer: Some[Writer]):
    if val == 0:
        writer.write("0")
        return
    comptime HEX: StaticString = "0123456789abcdef"
    var hex_bytes = HEX.as_bytes()
    var started = False
    for shift in range(12, -1, -4):
        var nib = Int((val >> UInt16(shift)) & 0xF)
        if nib != 0 or started:
            started = True
            var c = hex_bytes[nib]
            writer.write(
                StringSpan(
                    unsafe_from_utf8=Span(unsafe_ptr=Pointer(to=c), length=1)
                )
            )


def _write_ipv6_addr(addr: Array[UInt8, 16], mut writer: Some[Writer]):
    """Formats an IPv6 address in canonical RFC 5952 compressed lowercase hex.
    """
    var segs = Array[UInt16, 8](fill=UInt16(0))
    for i in range(8):
        segs[i] = (UInt16(addr[2 * i]) << 8) | UInt16(addr[2 * i + 1])

    # RFC 5952 §5: dotted-quad notation for IPv4-mapped `::ffff:a.b.c.d`.
    if (
        segs[0] == 0
        and segs[1] == 0
        and segs[2] == 0
        and segs[3] == 0
        and segs[4] == 0
        and segs[5] == 0xFFFF
    ):
        writer.write(
            "::ffff:",
            addr[12],
            ".",
            addr[13],
            ".",
            addr[14],
            ".",
            addr[15],
        )
        return

    var best_start = -1
    var best_len = 0
    var cur_start = -1
    var cur_len = 0
    for i in range(8):
        if segs[i] == 0:
            if cur_start < 0:
                cur_start = i
                cur_len = 1
            else:
                cur_len += 1
            if cur_len > best_len:
                best_start = cur_start
                best_len = cur_len
        else:
            cur_start = -1
            cur_len = 0

    if best_len < 2:
        best_start = -1
        best_len = 0

    var idx = 0
    while idx < 8:
        if idx == best_start:
            writer.write("::")
            idx += best_len
            continue
        if idx > 0 and idx != best_start + best_len:
            writer.write(":")
        _write_hex_u16(segs[idx], writer)
        idx += 1


struct SockAddr(Copyable, Defaultable, Equatable, Movable, Writable):
    """OS-normalized `sockaddr_storage` + length wrapper supporting IPv4, IPv6, and Unix domain addresses.
    """

    var storage: sockaddr_storage
    var addr_len: UInt32

    def __init__(out self):
        self.storage = sockaddr_storage()
        self.addr_len = UInt32(size_of[sockaddr_in]())

    def __init__(out self, storage: sockaddr_storage, addr_len: UInt32):
        self.storage = storage.copy()
        self.addr_len = addr_len

    @staticmethod
    def ipv4(addr_host_order: UInt32, port_host_order: UInt16) -> Self:
        var out = Self()
        var sa = make_sockaddr_in_ipv4(addr_host_order, port_host_order)
        var dst = Pointer(to=out.storage).unsafe_bitcast[sockaddr_in]()
        dst.unsafe_write(sa^)
        out.addr_len = UInt32(size_of[sockaddr_in]())
        return out^

    @staticmethod
    def ipv6(
        addr: Array[UInt8, 16],
        port: UInt16 = 0,
        flowinfo: UInt32 = 0,
        scope_id: UInt32 = 0,
    ) -> Self:
        """Constructs an IPv6 `SockAddr` from 16 network-order bytes and host-order `port`.
        """
        var out = Self()
        var sa = make_sockaddr_in6(addr, port, flowinfo, scope_id)
        var dst = Pointer(to=out.storage).unsafe_bitcast[sockaddr_in6]()
        dst.unsafe_write(sa^)
        out.addr_len = UInt32(size_of[sockaddr_in6]())
        return out^

    @staticmethod
    @inline(.always)
    def ipv6(
        addr: Array[UInt8, 16],
        port: Int,
        flowinfo: UInt32 = 0,
        scope_id: UInt32 = 0,
    ) -> Self:
        return Self.ipv6(addr, UInt16(port), flowinfo, scope_id)

    @staticmethod
    def ipv6_loopback(port: UInt16 = 0) -> Self:
        """Returns the IPv6 loopback address `[::1]:port`."""
        var bytes = Array[UInt8, 16](fill=UInt8(0))
        bytes[15] = UInt8(1)
        return Self.ipv6(bytes, port)

    @staticmethod
    @inline(.always)
    def ipv6_loopback(port: Int) -> Self:
        """Returns the IPv6 loopback address `[::1]:port`."""
        return Self.ipv6_loopback(UInt16(port))

    @staticmethod
    def any_ipv6(port: UInt16 = 0) -> Self:
        """Returns the IPv6 wildcard address `[::]:port`."""
        var bytes = Array[UInt8, 16](fill=UInt8(0))
        return Self.ipv6(bytes, port)

    @staticmethod
    @inline(.always)
    def any_ipv6(port: Int) -> Self:
        """Returns the IPv6 wildcard address `[::]:port`."""
        return Self.any_ipv6(UInt16(port))

    @staticmethod
    def unix(path: StringSpan) raises IoError -> Self:
        """Constructs a Unix domain (`AF_UNIX`) `SockAddr` from a filesystem path.

        Raises `IoError.INVAL` if `path` is empty, contains an interior NUL
        byte, or does not fit in `sockaddr_un.sun_path` (`104` bytes on macOS,
        `108` bytes on Linux, including the trailing NUL).
        """
        var bytes = path.as_bytes()
        var n = len(bytes)
        if n == 0:
            raise IoError.INVAL
        var abstract_ns = bytes[0] == 0
        if abstract_ns:
            comptime if CompilationTarget.is_macos():
                raise IoError.INVAL
            if n > SUN_PATH_MAX:
                raise IoError.INVAL
        else:
            if n >= SUN_PATH_MAX:
                raise IoError.INVAL
            for i in range(n):
                if bytes[i] == 0:
                    raise IoError.INVAL
        var built = make_sockaddr_un(bytes)
        var out = Self()
        var dst = Pointer(to=out.storage).unsafe_bitcast[sockaddr_un]()
        dst.unsafe_write(built[0].copy())
        out.addr_len = built[1]
        return out^

    @staticmethod
    @inline(.always)
    def loopback(port: UInt16 = 0) -> Self:
        return Self.ipv4(UInt32(0x7F000001), port)

    @staticmethod
    @inline(.always)
    def loopback(port: Int) -> Self:
        return Self.ipv4(UInt32(0x7F000001), UInt16(port))

    @staticmethod
    @inline(.always)
    def localhost(port: UInt16 = 0) -> Self:
        """Alias for `SockAddr.loopback(port)` (`127.0.0.1:port`)."""
        return Self.loopback(port)

    @staticmethod
    @inline(.always)
    def localhost(port: Int) -> Self:
        """Alias for `SockAddr.loopback(port)` (`127.0.0.1:port`)."""
        return Self.loopback(UInt16(port))

    @staticmethod
    @inline(.always)
    def any_ipv4(port: UInt16 = 0) -> Self:
        return Self.ipv4(UInt32(0x00000000), port)

    @staticmethod
    @inline(.always)
    def any_ipv4(port: Int) -> Self:
        return Self.ipv4(UInt32(0x00000000), UInt16(port))

    @staticmethod
    @inline(.always)
    def any(port: UInt16 = 0) -> Self:
        """Alias for `SockAddr.any_ipv4(port)` (`0.0.0.0:port`)."""
        return Self.any_ipv4(port)

    @staticmethod
    @inline(.always)
    def any(port: Int) -> Self:
        """Alias for `SockAddr.any_ipv4(port)` (`0.0.0.0:port`)."""
        return Self.any_ipv4(UInt16(port))

    @staticmethod
    def from_ipv4_octets(
        a: UInt8, b: UInt8, c: UInt8, d: UInt8, port: UInt16
    ) -> Self:
        var ip = (
            (UInt32(a) << 24) | (UInt32(b) << 16) | (UInt32(c) << 8) | UInt32(d)
        )
        return Self.ipv4(ip, port)

    @staticmethod
    @inline(.always)
    def from_std_v4(addr: SocketAddrV4) -> Self:
        """Converts a `std.net.SocketAddrV4` into a `SockAddr` with zero heap allocations.
        """
        return Self.ipv4(addr.ip().bits(), addr.port())

    @staticmethod
    @inline(.always)
    def from_std_v6(addr: SocketAddrV6) -> Self:
        """Converts a `std.net.SocketAddrV6` into a `SockAddr` with zero heap allocations.
        """
        return Self.ipv6(
            addr.ip().octets(), addr.port(), addr.flowinfo(), addr.scope_id()
        )

    @staticmethod
    @inline(.always)
    def from_std_socket_addr(addr: SocketAddr) -> Self:
        """Converts a `std.net.SocketAddr` into a `SockAddr` with zero heap allocations.
        """
        match addr:
            case .v4(v4):
                return Self.from_std_v4(v4)
            case .v6(v6):
                return Self.from_std_v6(v6)

    def to_std_socket_addr(self) raises IoError -> SocketAddr:
        """Converts an IPv4 or IPv6 `SockAddr` into a `std.net.SocketAddr` (0 heap allocs).

        Raises `IoError.INVAL` for `AF_UNIX` or non-IP address families.
        """
        var fam = self.family()
        if fam == UInt16(AF_INET):
            var ip_host: UInt32
            var port_host: UInt16
            comptime if CompilationTarget.is_macos():
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in_macos
                ]()[]
                ip_host = ntohl(sa.sin_addr.s_addr)
                port_host = ntohs(sa.sin_port)
            else:
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in_linux
                ]()[]
                ip_host = ntohl(sa.sin_addr.s_addr)
                port_host = ntohs(sa.sin_port)
            return SocketAddr.v4(
                SocketAddrV4(Ipv4Addr(bits=ip_host), port_host)
            )
        if fam == UInt16(AF_INET6):
            var addr_bytes: Array[UInt8, 16]
            var port_host: UInt16
            var flowinfo: UInt32
            var scope_id: UInt32
            comptime if CompilationTarget.is_macos():
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in6_macos
                ]()[]
                addr_bytes = sa.sin6_addr.s6_addr.copy()
                port_host = ntohs(sa.sin6_port)
                flowinfo = ntohl(sa.sin6_flowinfo)
                scope_id = sa.sin6_scope_id
            else:
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in6_linux
                ]()[]
                addr_bytes = sa.sin6_addr.s6_addr.copy()
                port_host = ntohs(sa.sin6_port)
                flowinfo = ntohl(sa.sin6_flowinfo)
                scope_id = sa.sin6_scope_id
            return SocketAddr.v6(
                SocketAddrV6(
                    Ipv6Addr(octets=addr_bytes^),
                    port_host,
                    flowinfo=flowinfo,
                    scope_id=scope_id,
                )
            )
        raise IoError.INVAL

    @staticmethod
    def parse_ip(host: StringSpan, port: UInt16 = 0) raises IoError -> Self:
        """Parses a bare IPv4 (`127.0.0.1`) or IPv6 (`::1` / `[::1]`) literal with `port`.
        """
        var bytes = host.as_bytes()
        var n = len(bytes)
        if n == 0:
            raise IoError.INVAL
        var start = 0
        var end = n
        var bracketed = False
        if bytes[0] == UInt8(ord("[")):
            if n < 3 or bytes[n - 1] != UInt8(ord("]")):
                raise IoError.INVAL
            start = 1
            end = n - 1
            bracketed = True
        var has_colon = False
        var percent_pos = -1
        for i in range(start, end):
            if bytes[i] == UInt8(ord(":")):
                has_colon = True
            elif bytes[i] == UInt8(ord("%")) and percent_pos < 0:
                percent_pos = i
        if has_colon or bracketed:
            var addr_end = end
            var scope_id: UInt32 = 0
            if percent_pos >= 0:
                addr_end = percent_pos
                if percent_pos + 1 >= end:
                    raise IoError.INVAL
                var s_val: UInt64 = 0
                for j in range(percent_pos + 1, end):
                    var c = bytes[j]
                    if c < UInt8(ord("0")) or c > UInt8(ord("9")):
                        raise IoError.INVAL
                    s_val = s_val * 10 + UInt64(c - UInt8(ord("0")))
                    if s_val > UInt64(0xFFFFFFFF):
                        raise IoError.INVAL
                scope_id = UInt32(s_val)
            var v6 = _parse_ipv6_bytes(bytes, start, addr_end)
            return Self.ipv6(v6, port, scope_id=scope_id)
        var v4 = _parse_ipv4_octets_bytes(bytes, start, end)
        return Self.ipv4(v4, port)

    @staticmethod
    def parse(text: StringSpan) raises IoError -> Self:
        """Zero-allocation parser for IPv4 `a.b.c.d:port` and IPv6 `[addr]:port`.
        """
        var bytes = text.as_bytes()
        var n = len(bytes)
        if n > 0 and bytes[0] == UInt8(ord("[")):
            var close_idx = -1
            for i in range(1, n):
                if bytes[i] == UInt8(ord("]")):
                    close_idx = i
                    break
            if close_idx < 2 or close_idx + 2 >= n:
                raise IoError.INVAL
            if bytes[close_idx + 1] != UInt8(ord(":")):
                raise IoError.INVAL
            var port_val = _parse_port_bytes(bytes, close_idx + 2, n)
            var addr_end = close_idx
            var scope_id: UInt32 = 0
            for i in range(1, close_idx):
                if bytes[i] == UInt8(ord("%")):
                    addr_end = i
                    if i + 1 >= close_idx:
                        raise IoError.INVAL
                    var s_val: UInt64 = 0
                    for j in range(i + 1, close_idx):
                        var c = bytes[j]
                        if c < UInt8(ord("0")) or c > UInt8(ord("9")):
                            raise IoError.INVAL
                        s_val = s_val * 10 + UInt64(c - UInt8(ord("0")))
                        if s_val > UInt64(0xFFFFFFFF):
                            raise IoError.INVAL
                    scope_id = UInt32(s_val)
                    break
            var v6 = _parse_ipv6_bytes(bytes, 1, addr_end)
            return Self.ipv6(v6, port_val, scope_id=scope_id)

        var octets = Array[UInt8, 4](fill=UInt8(0))
        var oct_idx = 0
        var cur = 0
        var digits = 0
        var seen_colon = False
        var port_val = 0
        var port_digits = 0

        for i in range(n):
            var ch = bytes[i]
            if not seen_colon:
                if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
                    cur = cur * 10 + Int(ch - UInt8(ord("0")))
                    digits += 1
                    if cur > 255 or digits > 3:
                        raise IoError.INVAL
                elif ch == UInt8(ord(".")):
                    if digits == 0 or oct_idx >= 3:
                        raise IoError.INVAL
                    octets[oct_idx] = UInt8(cur)
                    oct_idx += 1
                    cur = 0
                    digits = 0
                elif ch == UInt8(ord(":")):
                    if digits == 0 or oct_idx != 3:
                        raise IoError.INVAL
                    octets[3] = UInt8(cur)
                    seen_colon = True
                else:
                    raise IoError.INVAL
            else:
                if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
                    port_val = port_val * 10 + Int(ch - UInt8(ord("0")))
                    port_digits += 1
                    if port_val > 65535 or port_digits > 5:
                        raise IoError.INVAL
                else:
                    raise IoError.INVAL

        if not seen_colon or port_digits == 0:
            raise IoError.INVAL
        return Self.from_ipv4_octets(
            octets[0], octets[1], octets[2], octets[3], UInt16(port_val)
        )

    @staticmethod
    def is_ipv4_literal(bytes: Span[UInt8, _]) -> Bool:
        """Zero-allocation predicate for canonical dotted-quad IPv4 literals (rejects leading zeros).
        """
        var n = len(bytes)
        if n < 7 or n > 15:
            return False
        var octets = 0
        var cur = 0
        var digits = 0
        for i in range(n):
            var b = bytes[i]
            if b >= UInt8(ord("0")) and b <= UInt8(ord("9")):
                if digits == 1 and cur == 0:
                    return False
                cur = cur * 10 + Int(b - UInt8(ord("0")))
                digits += 1
                if cur > 255 or digits > 3:
                    return False
            elif b == UInt8(ord(".")):
                if digits == 0 or octets >= 3:
                    return False
                octets += 1
                cur = 0
                digits = 0
            else:
                return False
        return digits > 0 and octets == 3

    @staticmethod
    @inline(.always)
    def is_ipv4_literal(host: StringSpan) -> Bool:
        """Zero-allocation predicate for canonical dotted-quad IPv4 literals."""
        return Self.is_ipv4_literal(host.as_bytes())

    @staticmethod
    def is_ipv6_literal(bytes: Span[UInt8, _]) -> Bool:
        """Zero-allocation predicate for bare RFC 4291 IPv6 literals (supports `::` and IPv4 tails).
        """
        var n = len(bytes)
        if n < 2 or n > 45:
            return False
        var colons = 0
        var double_colons = 0
        var groups = 0
        var i = 0
        if bytes[0] == UInt8(ord(":")):
            if n < 2 or bytes[1] != UInt8(ord(":")):
                return False
            double_colons = 1
            colons = 2
            i = 2
        while i < n:
            var has_dot = False
            var scan = i
            while scan < n and bytes[scan] != UInt8(ord(":")):
                if bytes[scan] == UInt8(ord(".")):
                    has_dot = True
                    break
                scan += 1
            if has_dot:
                if not Self.is_ipv4_literal(bytes[i:n]):
                    return False
                groups += 2
                break
            var digits = 0
            while i < n and _hex_nibble(bytes[i]) >= 0:
                digits += 1
                if digits > 4:
                    return False
                i += 1
            if digits == 0:
                return False
            groups += 1
            if i < n:
                if bytes[i] != UInt8(ord(":")):
                    return False
                colons += 1
                i += 1
                if i == n:
                    return False
                if bytes[i] == UInt8(ord(":")):
                    if double_colons > 0:
                        return False
                    double_colons = 1
                    colons += 1
                    i += 1
                    if i < n and bytes[i] == UInt8(ord(":")):
                        return False
        if colons < 2:
            return False
        if double_colons > 0:
            return groups < 8
        return groups == 8

    @staticmethod
    @inline(.always)
    def is_ipv6_literal(host: StringSpan) -> Bool:
        """Zero-allocation predicate for bare RFC 4291 IPv6 literals."""
        return Self.is_ipv6_literal(host.as_bytes())

    @staticmethod
    def is_ip_literal(bytes: Span[UInt8, _]) -> Bool:
        """Zero-allocation predicate for IPv4, bare IPv6, or bracketed `[ipv6]` literals.
        """
        var n = len(bytes)
        if (
            n >= 4
            and bytes[0] == UInt8(ord("["))
            and bytes[n - 1] == UInt8(ord("]"))
        ):
            return Self.is_ipv6_literal(bytes[1 : n - 1])
        return Self.is_ipv4_literal(bytes) or Self.is_ipv6_literal(bytes)

    @staticmethod
    @inline(.always)
    def is_ip_literal(host: StringSpan) -> Bool:
        """Zero-allocation predicate for IPv4, bare IPv6, or bracketed `[ipv6]` literals.
        """
        return Self.is_ip_literal(host.as_bytes())

    @inline(.always)
    def family(self) -> UInt16:
        comptime if CompilationTarget.is_macos():
            return UInt16(self.storage.ss_family)
        else:
            return self.storage.ss_family

    @inline(.always)
    def is_ipv4(self) -> Bool:
        return self.family() == UInt16(AF_INET)

    @inline(.always)
    def is_ipv6(self) -> Bool:
        return self.family() == UInt16(AF_INET6)

    @inline(.always)
    def is_unix(self) -> Bool:
        return self.family() == UInt16(AF_UNIX)

    @inline(.always)
    def ipv4_bits(self) -> Optional[UInt32]:
        """Returns host-order 32-bit IPv4 address if `AF_INET`, else `None` (0 allocs).
        """
        if not self.is_ipv4():
            return None
        comptime if CompilationTarget.is_macos():
            ref sa = Pointer(to=self.storage).unsafe_bitcast[
                sockaddr_in_macos
            ]()[]
            return Optional(ntohl(sa.sin_addr.s_addr))
        else:
            ref sa = Pointer(to=self.storage).unsafe_bitcast[
                sockaddr_in_linux
            ]()[]
            return Optional(ntohl(sa.sin_addr.s_addr))

    @inline(.always)
    def ipv4_octets(self) -> Optional[Array[UInt8, 4]]:
        """Returns 4 network-order IPv4 octets `[a, b, c, d]` if `AF_INET`, else `None` (0 allocs).
        """
        if case .some(bits) = self.ipv4_bits():
            var out = Array[UInt8, 4](fill=UInt8(0))
            out[0] = UInt8((bits >> 24) & 0xFF)
            out[1] = UInt8((bits >> 16) & 0xFF)
            out[2] = UInt8((bits >> 8) & 0xFF)
            out[3] = UInt8(bits & 0xFF)
            return Optional(out^)
        return None

    @inline(.always)
    def ipv6_octets(self) -> Optional[Array[UInt8, 16]]:
        """Returns 16 network-order IPv6 octets if `AF_INET6`, else `None` (0 allocs).
        """
        if not self.is_ipv6():
            return None
        comptime if CompilationTarget.is_macos():
            ref sa = Pointer(to=self.storage).unsafe_bitcast[
                sockaddr_in6_macos
            ]()[]
            return Optional(sa.sin6_addr.s6_addr.copy())
        else:
            ref sa = Pointer(to=self.storage).unsafe_bitcast[
                sockaddr_in6_linux
            ]()[]
            return Optional(sa.sin6_addr.s6_addr.copy())

    @inline(.always)
    def unmap_ipv4(self) -> Self:
        """Canonicalizes IPv4-mapped IPv6 (`::ffff:a.b.c.d`) into IPv4, leaving others unchanged.
        """
        if case .some(oct) = self.ipv6_octets():
            var is_mapped = True
            for i in range(10):
                if oct[i] != 0:
                    is_mapped = False
                    break
            if is_mapped and oct[10] == 0xFF and oct[11] == 0xFF:
                return Self.from_ipv4_octets(
                    oct[12], oct[13], oct[14], oct[15], self.port()
                )
        return self.copy()

    @inline(.always)
    def is_loopback(self) -> Bool:
        """Returns `True` for `127.0.0.0/8`, `::1`, or IPv4-mapped `::ffff:127.0.0.0/8`.
        """
        var canon = self.unmap_ipv4()
        if case .some(v4) = canon.ipv4_bits():
            return ((v4 >> 24) & 0xFF) == 127
        if case .some(v6) = canon.ipv6_octets():
            for i in range(15):
                if v6[i] != 0:
                    return False
            return v6[15] == 1
        return False

    @inline(.always)
    def port(self) -> UInt16:
        var fam = self.family()
        if fam == UInt16(AF_INET):
            var sa_ptr = Pointer(to=self.storage).unsafe_bitcast[sockaddr_in]()
            return sockaddr_in_port(sa_ptr[])
        if fam == UInt16(AF_INET6):
            var sa6_ptr = Pointer(to=self.storage).unsafe_bitcast[
                sockaddr_in6
            ]()
            return sockaddr_in6_port(sa6_ptr[])
        return UInt16(0)

    def _unix_path_len(self) -> Tuple[Int, Bool]:
        """Returns `(byte_len, is_abstract)` for an `AF_UNIX` `SockAddr`."""
        var raw_len = Int(self.addr_len) - SUN_PATH_OFFSET
        if raw_len <= 0:
            return (0, False)
        if raw_len > SUN_PATH_MAX:
            raw_len = SUN_PATH_MAX
        var p = (
            Pointer(to=self.storage)
            .unsafe_bitcast[UInt8]()
            .unsafe_offset(SUN_PATH_OFFSET)
        )
        if p[unsafe_offset=0] == 0:
            if raw_len == 1:
                return (0, False)
            return (raw_len, True)
        var n = 0
        while n < raw_len and p[unsafe_offset=n] != 0:
            n += 1
        return (n, False)

    def unix_path(self) -> String:
        """Returns the path of an `AF_UNIX` address (or empty string if unnamed/non-Unix).
        """
        if not self.is_unix():
            return String("")
        var info = self._unix_path_len()
        var n = info[0]
        if n == 0:
            return String("")
        var p = (
            Pointer(to=self.storage)
            .unsafe_bitcast[UInt8]()
            .unsafe_offset(SUN_PATH_OFFSET)
        )
        if info[1]:
            var out = String("@")
            out += String(
                from_utf8_lossy=Span(
                    unsafe_ptr=p.unsafe_offset(1), length=n - 1
                )
            )
            return out^
        return String(from_utf8_lossy=Span(unsafe_ptr=p, length=n))

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        var fam = self.family()
        if fam != other.family():
            return False
        if fam == UInt16(AF_INET):
            comptime if CompilationTarget.is_macos():
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in_macos
                ]()[]
                ref sb = Pointer(to=other.storage).unsafe_bitcast[
                    sockaddr_in_macos
                ]()[]
                return (
                    sa.sin_port == sb.sin_port
                    and sa.sin_addr.s_addr == sb.sin_addr.s_addr
                )
            else:
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in_linux
                ]()[]
                ref sb = Pointer(to=other.storage).unsafe_bitcast[
                    sockaddr_in_linux
                ]()[]
                return (
                    sa.sin_port == sb.sin_port
                    and sa.sin_addr.s_addr == sb.sin_addr.s_addr
                )
        if fam == UInt16(AF_INET6):
            comptime if CompilationTarget.is_macos():
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in6_macos
                ]()[]
                ref sb = Pointer(to=other.storage).unsafe_bitcast[
                    sockaddr_in6_macos
                ]()[]
                if (
                    sa.sin6_port != sb.sin6_port
                    or sa.sin6_flowinfo != sb.sin6_flowinfo
                    or sa.sin6_scope_id != sb.sin6_scope_id
                ):
                    return False
                for i in range(16):
                    if sa.sin6_addr.s6_addr[i] != sb.sin6_addr.s6_addr[i]:
                        return False
                return True
            else:
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in6_linux
                ]()[]
                ref sb = Pointer(to=other.storage).unsafe_bitcast[
                    sockaddr_in6_linux
                ]()[]
                if (
                    sa.sin6_port != sb.sin6_port
                    or sa.sin6_flowinfo != sb.sin6_flowinfo
                    or sa.sin6_scope_id != sb.sin6_scope_id
                ):
                    return False
                for i in range(16):
                    if sa.sin6_addr.s6_addr[i] != sb.sin6_addr.s6_addr[i]:
                        return False
                return True
        if fam == UInt16(AF_UNIX):
            var ia = self._unix_path_len()
            var ib = other._unix_path_len()
            if ia[0] != ib[0] or ia[1] != ib[1]:
                return False
            var pa = (
                Pointer(to=self.storage)
                .unsafe_bitcast[UInt8]()
                .unsafe_offset(SUN_PATH_OFFSET)
            )
            var pb = (
                Pointer(to=other.storage)
                .unsafe_bitcast[UInt8]()
                .unsafe_offset(SUN_PATH_OFFSET)
            )
            for i in range(ia[0]):
                if pa[unsafe_offset=i] != pb[unsafe_offset=i]:
                    return False
            return True
        if self.addr_len != other.addr_len:
            return False
        var pa = Pointer(to=self.storage).unsafe_bitcast[UInt8]()
        var pb = Pointer(to=other.storage).unsafe_bitcast[UInt8]()
        var cmp_len = Int(self.addr_len)
        if cmp_len > size_of[sockaddr_storage]():
            cmp_len = size_of[sockaddr_storage]()
        for i in range(cmp_len):
            if pa[unsafe_offset=i] != pb[unsafe_offset=i]:
                return False
        return True

    def write_to(self, mut writer: Some[Writer]):
        var fam = self.family()
        if fam == UInt16(AF_INET):
            var ip: UInt32
            comptime if CompilationTarget.is_macos():
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in_macos
                ]()[]
                ip = ntohl(sa.sin_addr.s_addr)
            else:
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in_linux
                ]()[]
                ip = ntohl(sa.sin_addr.s_addr)
            writer.write(
                (ip >> 24) & 0xFF,
                ".",
                (ip >> 16) & 0xFF,
                ".",
                (ip >> 8) & 0xFF,
                ".",
                ip & 0xFF,
                ":",
                self.port(),
            )
        elif fam == UInt16(AF_INET6):
            var addr_bytes: Array[UInt8, 16]
            var scope_id: UInt32
            comptime if CompilationTarget.is_macos():
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in6_macos
                ]()[]
                addr_bytes = sa.sin6_addr.s6_addr.copy()
                scope_id = sa.sin6_scope_id
            else:
                ref sa = Pointer(to=self.storage).unsafe_bitcast[
                    sockaddr_in6_linux
                ]()[]
                addr_bytes = sa.sin6_addr.s6_addr.copy()
                scope_id = sa.sin6_scope_id
            writer.write("[")
            _write_ipv6_addr(addr_bytes, writer)
            if scope_id != 0:
                writer.write("%", scope_id)
            writer.write("]:", self.port())
        elif fam == UInt16(AF_UNIX):
            writer.write(self.unix_path())
        else:
            writer.write(
                "SockAddr(family=",
                fam,
                ", port=",
                self.port(),
                ", len=",
                self.addr_len,
                ")",
            )


@inline(.always)
def _octets_to_u64_be(octets: Array[UInt8, 16], off: Int) -> UInt64:
    return (
        (UInt64(octets[off]) << 56)
        | (UInt64(octets[off + 1]) << 48)
        | (UInt64(octets[off + 2]) << 40)
        | (UInt64(octets[off + 3]) << 32)
        | (UInt64(octets[off + 4]) << 24)
        | (UInt64(octets[off + 5]) << 16)
        | (UInt64(octets[off + 6]) << 8)
        | UInt64(octets[off + 7])
    )


@inline(.always)
def _u64_pair_to_octets(hi: UInt64, lo: UInt64) -> Array[UInt8, 16]:
    var out = Array[UInt8, 16](fill=UInt8(0))
    out[0] = UInt8((hi >> 56) & 0xFF)
    out[1] = UInt8((hi >> 48) & 0xFF)
    out[2] = UInt8((hi >> 40) & 0xFF)
    out[3] = UInt8((hi >> 32) & 0xFF)
    out[4] = UInt8((hi >> 24) & 0xFF)
    out[5] = UInt8((hi >> 16) & 0xFF)
    out[6] = UInt8((hi >> 8) & 0xFF)
    out[7] = UInt8(hi & 0xFF)
    out[8] = UInt8((lo >> 56) & 0xFF)
    out[9] = UInt8((lo >> 48) & 0xFF)
    out[10] = UInt8((lo >> 40) & 0xFF)
    out[11] = UInt8((lo >> 32) & 0xFF)
    out[12] = UInt8((lo >> 24) & 0xFF)
    out[13] = UInt8((lo >> 16) & 0xFF)
    out[14] = UInt8((lo >> 8) & 0xFF)
    out[15] = UInt8(lo & 0xFF)
    return out^


struct CidrRange(
    Copyable, Equatable, Movable, Send, Sync, TrivialRegisterPassable, Writable
):
    """Zero-allocation IPv4/IPv6 CIDR network range (`a.b.c.d/p` or `v6/p`).

    Stores canonical masked network bits in two `UInt64` registers so
    `10.1.2.3/8 == 10.0.0.0/8` and matching executes in O(1) register ops. By
    default `contains(addr)` unmaps IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`)
    when matching IPv4 CIDRs to prevent dual-stack proxy/allowlist bypasses.
    """

    var _hi: UInt64
    var _lo: UInt64
    var _prefix_len: UInt8
    var _is_v4: Bool

    @inline(.always)
    def __init__(
        out self,
        hi: UInt64,
        lo: UInt64,
        prefix_len: UInt8,
        is_v4: Bool,
    ):
        self._hi = hi
        self._lo = lo
        self._prefix_len = prefix_len
        self._is_v4 = is_v4

    @staticmethod
    def ipv4(bits: UInt32, prefix_len: UInt8) raises IoError -> Self:
        """Constructs a canonical IPv4 CIDR range (`prefix_len` in `0..32`)."""
        if prefix_len > 32:
            raise IoError.INVAL
        var masked: UInt32
        if prefix_len == 0:
            masked = UInt32(0)
        else:
            masked = bits & (~UInt32(0) << UInt32(32 - Int(prefix_len)))
        return Self(UInt64(masked), UInt64(0), prefix_len, True)

    @staticmethod
    def ipv6(
        octets: Array[UInt8, 16], prefix_len: UInt8
    ) raises IoError -> Self:
        """Constructs a canonical IPv6 CIDR range (`prefix_len` in `0..128`)."""
        if prefix_len > 128:
            raise IoError.INVAL
        var raw_hi = _octets_to_u64_be(octets, 0)
        var raw_lo = _octets_to_u64_be(octets, 8)
        var p = Int(prefix_len)
        var hi: UInt64
        var lo: UInt64
        if p == 0:
            hi = UInt64(0)
            lo = UInt64(0)
        elif p <= 64:
            hi = raw_hi & (~UInt64(0) << UInt64(64 - p))
            lo = UInt64(0)
        else:
            hi = raw_hi
            lo = raw_lo & (~UInt64(0) << UInt64(128 - p))
        return Self(hi, lo, prefix_len, False)

    @staticmethod
    def parse(text: StringSpan) raises IoError -> Self:
        """Zero-allocation strict CIDR parser (`10.0.0.0/8`, `2001:db8::/32`).

        Rejects missing/duplicate `/`, invalid prefix lengths (`>32` v4, `>128`
        v6, multi-digit leading zeros), non-canonical IPv4 octets (leading
        zeros), brackets, scope IDs, whitespace, and trailing garbage.
        """
        var bytes = text.as_bytes()
        var n = len(bytes)
        if n < 3:
            raise IoError.INVAL
        var slash_idx = -1
        var has_colon = False
        for i in range(n):
            var c = bytes[i]
            if c == UInt8(ord("/")):
                if slash_idx >= 0:
                    raise IoError.INVAL
                slash_idx = i
            elif c == UInt8(ord(":")):
                if slash_idx < 0:
                    has_colon = True
        if slash_idx <= 0 or slash_idx + 1 >= n:
            raise IoError.INVAL
        var plen_digits = n - (slash_idx + 1)
        if plen_digits > 3:
            raise IoError.INVAL
        if plen_digits > 1 and bytes[slash_idx + 1] == UInt8(ord("0")):
            raise IoError.INVAL
        var plen_val = 0
        for i in range(slash_idx + 1, n):
            var c = bytes[i]
            if c < UInt8(ord("0")) or c > UInt8(ord("9")):
                raise IoError.INVAL
            plen_val = plen_val * 10 + Int(c - UInt8(ord("0")))
        var ip_slice = bytes[0:slash_idx]
        if has_colon:
            if plen_val > 128:
                raise IoError.INVAL
            if not SockAddr.is_ipv6_literal(ip_slice):
                raise IoError.INVAL
            var v6 = _parse_ipv6_bytes(bytes, 0, slash_idx)
            return Self.ipv6(v6, UInt8(plen_val))
        if plen_val > 32:
            raise IoError.INVAL
        if not SockAddr.is_ipv4_literal(ip_slice):
            raise IoError.INVAL
        var v4 = _parse_ipv4_octets_bytes(bytes, 0, slash_idx)
        return Self.ipv4(v4, UInt8(plen_val))

    @inline(.always)
    def is_ipv4(self) -> Bool:
        return self._is_v4

    @inline(.always)
    def is_ipv6(self) -> Bool:
        return not self._is_v4

    @inline(.always)
    def prefix_len(self) -> UInt8:
        return self._prefix_len

    @inline(.always)
    def contains_ipv4(self, bits: UInt32) -> Bool:
        """Returns `True` if this is an IPv4 CIDR containing host-order `bits`.
        """
        if not self._is_v4:
            return False
        if self._prefix_len == 0:
            return True
        var mask = ~UInt32(0) << UInt32(32 - Int(self._prefix_len))
        return UInt64(bits & mask) == self._hi

    @inline(.always)
    def contains_ipv6(self, octets: Array[UInt8, 16]) -> Bool:
        """Returns `True` if this is an IPv6 CIDR containing `octets`."""
        if self._is_v4:
            return False
        var p = Int(self._prefix_len)
        if p == 0:
            return True
        var raw_hi = _octets_to_u64_be(octets, 0)
        if p <= 64:
            var hi_mask = ~UInt64(0) << UInt64(64 - p)
            return (raw_hi & hi_mask) == self._hi
        var raw_lo = _octets_to_u64_be(octets, 8)
        var lo_mask = ~UInt64(0) << UInt64(128 - p)
        return raw_hi == self._hi and (raw_lo & lo_mask) == self._lo

    @inline(.always)
    def contains(self, addr: SockAddr, unmap_v4_mapped: Bool = True) -> Bool:
        """Returns `True` if `addr`'s IP falls within this CIDR range (0 allocs).

        When `unmap_v4_mapped=True` (default) and `self` is an IPv4 CIDR,
        IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) are canonicalized to IPv4
        before matching. Explicit IPv6 CIDRs still match `addr.ipv6_octets()`.
        """
        if self._is_v4:
            var target = addr.unmap_ipv4() if unmap_v4_mapped else addr.copy()
            if case .some(v4) = target.ipv4_bits():
                return self.contains_ipv4(v4)
            return False
        if case .some(v6) = addr.ipv6_octets():
            return self.contains_ipv6(v6)
        return False

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return (
            self._is_v4 == other._is_v4
            and self._prefix_len == other._prefix_len
            and self._hi == other._hi
            and self._lo == other._lo
        )

    def write_to(self, mut writer: Some[Writer]):
        if self._is_v4:
            var ip = UInt32(self._hi)
            writer.write(
                (ip >> 24) & 0xFF,
                ".",
                (ip >> 16) & 0xFF,
                ".",
                (ip >> 8) & 0xFF,
                ".",
                ip & 0xFF,
                "/",
                self._prefix_len,
            )
        else:
            var oct = _u64_pair_to_octets(self._hi, self._lo)
            _write_ipv6_addr(oct, writer)
            writer.write("/", self._prefix_len)


def _query_local_addr(fd: Int32) raises IoError -> SockAddr:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var sa = sockaddr_storage()
        var slen = c_uint(size_of[sockaddr_storage]())
        var rc = getsockname(
            c_int(fd),
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            Pointer(to=slen),
        )
        if rc != 0:
            raise IoError.from_errno(errno_val())
        return SockAddr(sa, UInt32(slen))
    else:
        raise IoError.NOT_SUPPORTED


def _query_peer_addr(fd: Int32) raises IoError -> SockAddr:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var sa = sockaddr_storage()
        var slen = c_uint(size_of[sockaddr_storage]())
        var rc = getpeername(
            c_int(fd),
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            Pointer(to=slen),
        )
        if rc != 0:
            raise IoError.from_errno(errno_val())
        return SockAddr(sa, UInt32(slen))
    else:
        raise IoError.NOT_SUPPORTED


comptime _VECTORED_STACK_CAP: Int = 16


struct ReserveFd(Deinitable, not Movable):
    """Reserved `/dev/null` file descriptor for EMFILE/ENFILE accept-loop recovery (`13.6`).

    When `TcpListener.accept_resilient` hits `EMFILE`/`ENFILE`, it temporarily
    releases the reserve FD during bounded backoff and reacquires it afterward
    so the process can recover cleanly under FD exhaustion.
    """

    var _fd: c_int

    def __init__(out self):
        self._fd = c_int(-1)
        self.reacquire()

    @inline(.always)
    def is_held(self) -> Bool:
        return self._fd >= c_int(0)

    def release_temporarily(mut self):
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            if self._fd >= c_int(0):
                _ = sys_close(self._fd)
                self._fd = c_int(-1)

    def reacquire(mut self):
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            if self._fd < c_int(0):
                var fd = open_file(String("/dev/null"), O_RDONLY | O_CLOEXEC, 0)
                if fd >= c_int(0):
                    self._fd = fd

    def __deinit__(deinit self):
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            if self._fd >= c_int(0):
                _ = sys_close(self._fd)


# ===-----------------------------------------------------------------------===#
# Layer-0 P2300 Senders & OperationStates (Zero Vtables)
# ===-----------------------------------------------------------------------===#


struct AcceptOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var listen_fd: Int32
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.ACCEPT, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.listen_fd = listen_fd
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_accept_multi(hdr_ptr, self.listen_fd, worker)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, res)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct AcceptSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = Int32
    comptime Error = IoError
    comptime OpState[R: Receiver] = AcceptOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var listen_fd: Int32

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
    ):
        self.proactor = proactor
        self.listen_fd = listen_fd

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.listen_fd, receiver^)


struct ConnectOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var has_recv: Bool
    var stopped: Bool
    var addr: SockAddr
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        addr: SockAddr,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.CONNECT, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.has_recv = True
        self.stopped = False
        self.addr = addr.copy()
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        var addr_ptr = (
            Pointer(to=self.addr.storage)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        self.proactor[].submit_connect(
            hdr_ptr, self.fd, addr_ptr, self.addr.addr_len, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, NoneType())

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct ConnectSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = ConnectOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var addr: SockAddr

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        addr: SockAddr,
    ):
        self.proactor = proactor
        self.fd = fd
        self.addr = addr.copy()

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.fd, self.addr, receiver^)


struct RecvOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var fd: Int32
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.RECV, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.buf = buf
        self.length = length
        self.fd = fd
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_recv(
            hdr_ptr, self.fd, self.buf, self.length, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct RecvSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Int32,
        buf: Span[mut=True, UInt8, _],
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.length = len(buf)

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.buf, self.length, receiver^
        )


struct RecvBufferedOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.RECV_BUFFERED, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_recv_buffered(
            hdr_ptr, self.fd, self.bgid, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            elif res == 0:
                r^.set_error(worker, IoError.EOF)
            else:
                try:
                    var lease = take_proactor_lease_or_raise(
                        self_ptr[].proactor, self_ptr[].bgid, res, flags
                    )
                    r^.set_value(worker, lease^)
                except err:
                    r^.set_error(worker, err)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct RecvBufferedSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = BufLease
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvBufferedOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16 = 0,
    ):
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.fd, self.bgid, receiver^)


struct SendOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var fd: Int32
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.SEND, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.buf = buf
        self.length = length
        self.fd = fd
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if (
            hdr_ptr[].state != OpStateCode.DONE
            and hdr_ptr[].state != OpStateCode.WAIT_NOTIF
        ):
            self_ptr[].stopped = True
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_send(
            hdr_ptr, self.fd, self.buf, self.length, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        if (flags & IORING_CQE_F_NOTIF) != 0:
            if self_ptr[].header.state != OpStateCode.WAIT_NOTIF:
                self_ptr[].header.res = res
            self_ptr[].header.flags = flags
            self_ptr[].header.state = OpStateCode.DONE
        else:
            self_ptr[].header.res = res
            self_ptr[].header.flags = flags
            if (
                self_ptr[].header.op_kind == OpKind.SEND_ZC
                and (flags & IORING_CQE_F_MORE) != 0
            ):
                self_ptr[].header.state = OpStateCode.WAIT_NOTIF
                return
            self_ptr[].header.state = OpStateCode.DONE

        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            var final_res = self_ptr[].header.res
            if self_ptr[].stopped and final_res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif final_res < 0:
                r^.set_error(worker, IoError(final_res))
            else:
                r^.set_value(worker, Int(final_res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct SendSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = SendOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Int32,
        data: Span[UInt8, _],
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        self.length = len(data)

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Int32,
        data: StringSpan,
    ):
        var sp = data.as_bytes()
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = (
            sp.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        self.length = len(sp)

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.buf, self.length, receiver^
        )


struct SendLeaseOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-copy `BufLease` sender op looping partial writes until the entire lease is sent (`13.3`).
    """

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var lease: MaybeUninit[BufLease]
    var fd: Int32
    var sent_offset: Int
    var total_len: Int
    var has_lease: Bool
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        var lease: BufLease,
        var recv: Self.R,
    ):
        var total = lease.len
        self.header = IntrusiveOpHeader(OpKind.SEND, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.lease = MaybeUninit[BufLease](lease^)
        self.fd = fd
        self.sent_offset = 0
        self.total_len = total
        self.has_lease = True
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        self_ptr[].stopped = True
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if (
            hdr_ptr[].state != OpStateCode.DONE
            and hdr_ptr[].state != OpStateCode.WAIT_NOTIF
        ):
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.header.state = OpStateCode.DONE
                        if self.has_lease:
                            self.has_lease = False
                            var l = (
                                self.lease.unsafe_ptr().unsafe_take_pointee()
                            )
                            l^.release(self.proactor[])
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        if self.total_len <= 0:
            self.header.state = OpStateCode.DONE
            if self.has_lease:
                self.has_lease = False
                var l = self.lease.unsafe_ptr().unsafe_take_pointee()
                l^.release(self.proactor[])
            if self.has_recv:
                self.has_recv = False
                var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                r^.set_value(worker, 0)
            return
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        var lp = self.lease.unsafe_ptr()
        var buf_ptr = (
            lp[]
            .ptr.unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        self.proactor[].submit_send(
            hdr_ptr, self.fd, buf_ptr, self.total_len, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        if (flags & IORING_CQE_F_NOTIF) != 0:
            if self_ptr[].header.state != OpStateCode.WAIT_NOTIF:
                self_ptr[].header.res = res
            self_ptr[].header.flags = flags
            self_ptr[].header.state = OpStateCode.DONE
        else:
            self_ptr[].header.res = res
            self_ptr[].header.flags = flags
            if (
                self_ptr[].header.op_kind == OpKind.SEND_ZC
                and (flags & IORING_CQE_F_MORE) != 0
            ):
                self_ptr[].header.state = OpStateCode.WAIT_NOTIF
                return
            self_ptr[].header.state = OpStateCode.DONE

        var final_res = self_ptr[].header.res
        if (
            final_res > 0
            and self_ptr[].has_lease
            and self_ptr[].has_recv
            and not self_ptr[].stopped
        ):
            self_ptr[].sent_offset += Int(final_res)
            if self_ptr[].sent_offset < self_ptr[].total_len:
                var lp = self_ptr[].lease.unsafe_ptr()
                var rem_ptr = (
                    lp[]
                    .ptr.unsafe_offset(self_ptr[].sent_offset)
                    .unsafe_mut_cast[False]()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )
                var rem_len = self_ptr[].total_len - self_ptr[].sent_offset
                self_ptr[].header.op_kind = OpKind.SEND
                self_ptr[].header.res = 0
                self_ptr[].header.flags = 0
                self_ptr[].header.state = OpStateCode.SUBMITTED
                self_ptr[].proactor[].submit_send(
                    op, self_ptr[].fd, rem_ptr, rem_len, worker
                )
                return

        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._stop_slot.unregister_if_registered()
        if self_ptr[].has_lease:
            self_ptr[].has_lease = False
            var l = self_ptr[].lease.unsafe_ptr().unsafe_take_pointee()
            l^.release(self_ptr[].proactor[])
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if self_ptr[].stopped and final_res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif final_res < 0:
                r^.set_error(worker, IoError(final_res))
            elif (
                final_res == 0 and self_ptr[].sent_offset < self_ptr[].total_len
            ):
                r^.set_error(worker, IoError.EOF)
            else:
                r^.set_value(worker, self_ptr[].sent_offset)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_lease:
            var l = self.lease.unsafe_ptr().unsafe_take_pointee()
            l^.release(self.proactor[])
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.lease^)
        forget_deinit(self.recv^)


struct SendLeaseSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = SendLeaseOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var lease: MaybeUninit[BufLease]
    var has_lease: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        var lease: BufLease,
    ):
        self.proactor = proactor
        self.fd = fd
        self.lease = MaybeUninit[BufLease](lease^)
        self.has_lease = True

    def __init__(out self, *, deinit move: Self):
        self.proactor = move.proactor
        self.fd = move.fd
        self.lease = MaybeUninit[BufLease]()
        self.has_lease = move.has_lease
        if move.has_lease:
            self.lease.unsafe_write(
                move.lease.unsafe_ptr().unsafe_take_pointee()
            )
        forget_deinit(move.lease^)

    def __deinit__(deinit self):
        if self.has_lease:
            var l = self.lease.unsafe_ptr().unsafe_take_pointee()
            l^.release(self.proactor[])
        forget_deinit(self.lease^)

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        var l = self.lease.unsafe_ptr().unsafe_take_pointee()
        forget_deinit(self.lease^)
        op = Self.OpState[R](self.proactor, self.fd, l^, receiver^)


struct CloseOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var has_recv: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.CLOSE, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.has_recv = True

    def start(mut self, mut worker: WorkerHandle):
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_requested():
                    self.header.state = OpStateCode.DONE
                    self.has_recv = False
                    var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                    r^.set_stopped(worker)
                    return
        var hdr_ptr = (
            Pointer(to=self)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            .unsafe_bitcast[IntrusiveOpHeader]()
        )
        self.proactor[].submit_close(hdr_ptr, self.fd, worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        self_ptr[].header.res = res
        self_ptr[].header.flags = flags
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, NoneType())

    def __deinit__(deinit self):
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct CloseSender[P: Proactor](ComposableSender):
    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = CloseOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
    ):
        self.proactor = proactor
        self.fd = fd

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.proactor, self.fd, receiver^)


struct _TcpTimeoutTimerBox(Defaultable, not Movable):
    """Offset-0 `IntrusiveOpHeader` overlay for `RecvTimeoutOp` / `RecvBufferedTimeoutOp`.
    """

    var hdr: IntrusiveOpHeader
    var owner: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var on_fire: def(
        MutOpaquePointer[MutUnsafeUntrackedOrigin], mut WorkerHandle
    ) thin -> None

    def __init__(out self):
        self.hdr = IntrusiveOpHeader(OpKind.TIMEOUT, Self._cb)
        self.owner = MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=8
        )
        self.on_fire = Self._noop

    @staticmethod
    def _noop(
        o: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut w: WorkerHandle
    ):
        pass

    @staticmethod
    def _cb(
        hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var box = hdr_ptr.unsafe_bitcast[Self]()
        box[].on_fire(box[].owner, worker)


struct RecvTimeoutOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation cancel- and stop-aware `recv` with `TimingWheel` deadline.
    """

    var io_header: IntrusiveOpHeader
    var timer_box: _TcpTimeoutTimerBox
    var timer_node: TimerNode
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64
    var io_done: Bool
    var timer_done: Bool
    var timed_out: Bool
    var stopped: Bool
    var io_res: Int32
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
        var recv: Self.R,
    ):
        self.io_header = IntrusiveOpHeader(OpKind.RECV, Self._on_io)
        self.timer_box = _TcpTimeoutTimerBox()
        self.timer_node = TimerNode()
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.timeout_ns = timeout_ns
        self.io_done = False
        self.timer_done = False
        self.timed_out = False
        self.stopped = False
        self.io_res = 0
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        if not sp[].io_done:
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if hdr_ptr[].state != OpStateCode.DONE:
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    @staticmethod
    def _on_io(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        sp[].io_header.res = res
        sp[].io_header.flags = flags
        sp[].io_header.state = OpStateCode.DONE
        sp[].io_res = res
        sp[].io_done = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        sp[]._try_complete(worker)

    @staticmethod
    def _on_timeout(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        sp[].timer_done = True
        if not sp[].io_done:
            sp[].timed_out = True
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if hdr_ptr[].state != OpStateCode.DONE:
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    def _try_complete(mut self, mut worker: WorkerHandle):
        if not self.io_done or not self.timer_done or not self.has_recv:
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        self.has_recv = False
        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
        if self.stopped and self.io_res == IoError.CANCELED.code:
            r^.set_stopped(worker)
        elif self.timed_out and self.io_res == IoError.CANCELED.code:
            r^.set_error(worker, IoError.TIMED_OUT)
        elif self.io_res < 0:
            r^.set_error(worker, IoError(self.io_res))
        else:
            r^.set_value(worker, Int(self.io_res))

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.io_header.state = OpStateCode.DONE
                        self.io_done = True
                        self.timer_done = True
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        self.timer_box.owner = self_ptr.unsafe_bitcast[NoneType]()
        self.timer_box.on_fire = Self._on_timeout
        var thdr = Pointer(to=self.timer_box.hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var tnode = Pointer(to=self.timer_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        tnode[].header = Optional(thdr)
        worker.schedule_timer(tnode, self.timeout_ns)

        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.io_header.state = OpStateCode.SUBMITTED
        self.proactor[].submit_recv(
            hdr_ptr, self.fd, self.buf, self.length, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                not self.io_done
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct RecvTimeoutSender[P: Proactor](ComposableSender, StopAwareSender):
    """Zero-allocation `recv` sender with `TimingWheel` cancellation timeout."""

    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvTimeoutOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Int32,
        buf: Span[mut=True, UInt8, _],
        timeout_ns: UInt64,
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.length = len(buf)
        self.timeout_ns = timeout_ns

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Int32,
        buf: Span[mut=True, UInt8, _],
        timeout: Duration,
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.length = len(buf)
        self.timeout_ns = timeout.as_ns()

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.timeout_ns = timeout_ns

    @inline(.always)
    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout: Duration,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.timeout_ns = timeout.as_ns()

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor,
            self.fd,
            self.buf,
            self.length,
            self.timeout_ns,
            receiver^,
        )


struct RecvBufferedTimeoutOp[P: Proactor, R: Receiver](
    not Movable, OperationState
):
    """Zero-allocation cancel- and stop-aware buffered `recv` yielding linear `BufLease`.
    """

    var io_header: IntrusiveOpHeader
    var timer_box: _TcpTimeoutTimerBox
    var timer_node: TimerNode
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16
    var timeout_ns: UInt64
    var io_done: Bool
    var timer_done: Bool
    var timed_out: Bool
    var stopped: Bool
    var io_res: Int32
    var io_flags: UInt32
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        timeout_ns: UInt64,
        var recv: Self.R,
    ):
        self.io_header = IntrusiveOpHeader(OpKind.RECV_BUFFERED, Self._on_io)
        self.timer_box = _TcpTimeoutTimerBox()
        self.timer_node = TimerNode()
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid
        self.timeout_ns = timeout_ns
        self.io_done = False
        self.timer_done = False
        self.timed_out = False
        self.stopped = False
        self.io_res = 0
        self.io_flags = 0
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        if not sp[].io_done:
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if hdr_ptr[].state != OpStateCode.DONE:
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    @staticmethod
    def _on_io(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        sp[].io_header.res = res
        sp[].io_header.flags = flags
        sp[].io_header.state = OpStateCode.DONE
        sp[].io_res = res
        sp[].io_flags = flags
        sp[].io_done = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        sp[]._try_complete(worker)

    @staticmethod
    def _on_timeout(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        sp[].timer_done = True
        if not sp[].io_done:
            sp[].timed_out = True
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if hdr_ptr[].state != OpStateCode.DONE:
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    def _try_complete(mut self, mut worker: WorkerHandle):
        if not self.io_done or not self.timer_done or not self.has_recv:
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        self.has_recv = False
        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
        if self.stopped and self.io_res == IoError.CANCELED.code:
            r^.set_stopped(worker)
        elif self.timed_out and self.io_res == IoError.CANCELED.code:
            r^.set_error(worker, IoError.TIMED_OUT)
        elif self.io_res < 0:
            r^.set_error(worker, IoError(self.io_res))
        elif self.io_res == 0:
            r^.set_error(worker, IoError.EOF)
        else:
            try:
                var lease = take_proactor_lease_or_raise(
                    self.proactor, self.bgid, self.io_res, self.io_flags
                )
                r^.set_value(worker, lease^)
            except err:
                r^.set_error(worker, err)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.io_header.state = OpStateCode.DONE
                        self.io_done = True
                        self.timer_done = True
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        self.timer_box.owner = self_ptr.unsafe_bitcast[NoneType]()
        self.timer_box.on_fire = Self._on_timeout
        var thdr = Pointer(to=self.timer_box.hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var tnode = Pointer(to=self.timer_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        tnode[].header = Optional(thdr)
        worker.schedule_timer(tnode, self.timeout_ns)

        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.io_header.state = OpStateCode.SUBMITTED
        self.proactor[].submit_recv_buffered(
            hdr_ptr, self.fd, self.bgid, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                not self.io_done
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct RecvBufferedTimeoutSender[P: Proactor](
    ComposableSender, StopAwareSender
):
    """Zero-allocation buffered `recv` sender with `TimingWheel` timeout returning `BufLease`.
    """

    comptime Value = BufLease
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvBufferedTimeoutOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16
    var timeout_ns: UInt64

    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Int32,
        timeout_ns: UInt64,
        bgid: UInt16 = 0,
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.fd = fd
        self.bgid = bgid
        self.timeout_ns = timeout_ns

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Int32,
        timeout: Duration,
        bgid: UInt16 = 0,
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.fd = fd
        self.bgid = bgid
        self.timeout_ns = timeout.as_ns()

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        timeout_ns: UInt64,
        bgid: UInt16 = 0,
    ):
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid
        self.timeout_ns = timeout_ns

    @inline(.always)
    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        timeout: Duration,
        bgid: UInt16 = 0,
    ):
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid
        self.timeout_ns = timeout.as_ns()

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.bgid, self.timeout_ns, receiver^
        )


struct SendTimeoutOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation Layer-0 `send` with `TimingWheel` deadline + `StopToken` (`2.5`).
    """

    var io_header: IntrusiveOpHeader
    var timer_box: _TcpTimeoutTimerBox
    var timer_node: TimerNode
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64
    var io_done: Bool
    var timer_done: Bool
    var timed_out: Bool
    var stopped: Bool
    var io_res: Int32
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
        var recv: Self.R,
    ):
        self.io_header = IntrusiveOpHeader(OpKind.SEND, Self._on_io)
        self.timer_box = _TcpTimeoutTimerBox()
        self.timer_node = TimerNode()
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.timeout_ns = timeout_ns
        self.io_done = False
        self.timer_done = False
        self.timed_out = False
        self.stopped = False
        self.io_res = 0
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        if not sp[].io_done:
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if (
                hdr_ptr[].state != OpStateCode.DONE
                and hdr_ptr[].state != OpStateCode.WAIT_NOTIF
            ):
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    @staticmethod
    def _on_io(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        if (flags & IORING_CQE_F_NOTIF) != 0:
            if sp[].io_header.state != OpStateCode.WAIT_NOTIF:
                sp[].io_header.res = res
            sp[].io_header.flags = flags
            sp[].io_header.state = OpStateCode.DONE
        else:
            sp[].io_header.res = res
            sp[].io_header.flags = flags
            if (
                sp[].io_header.op_kind == OpKind.SEND_ZC
                and (flags & IORING_CQE_F_MORE) != 0
            ):
                sp[].io_header.state = OpStateCode.WAIT_NOTIF
                return
            sp[].io_header.state = OpStateCode.DONE
        sp[].io_res = sp[].io_header.res
        sp[].io_done = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        sp[]._try_complete(worker)

    @staticmethod
    def _on_timeout(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        sp[].timer_done = True
        if not sp[].io_done:
            sp[].timed_out = True
            var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
            if (
                hdr_ptr[].state != OpStateCode.DONE
                and hdr_ptr[].state != OpStateCode.WAIT_NOTIF
            ):
                hdr_ptr[].state = OpStateCode.CANCEL_PENDING
                sp[].proactor[].submit_cancel(hdr_ptr)
        sp[]._try_complete(worker)

    def _try_complete(mut self, mut worker: WorkerHandle):
        if not self.io_done or not self.timer_done or not self.has_recv:
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        self.has_recv = False
        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
        if self.stopped and self.io_res == IoError.CANCELED.code:
            r^.set_stopped(worker)
        elif self.timed_out and self.io_res == IoError.CANCELED.code:
            r^.set_error(worker, IoError.TIMED_OUT)
        elif self.io_res < 0:
            r^.set_error(worker, IoError(self.io_res))
        else:
            r^.set_value(worker, Int(self.io_res))

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self.has_recv:
                var tok = (
                    self.recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self.io_header.state = OpStateCode.DONE
                        self.io_done = True
                        self.timer_done = True
                        self.has_recv = False
                        var r = self.recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    self._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        self.timer_box.owner = self_ptr.unsafe_bitcast[NoneType]()
        self.timer_box.on_fire = Self._on_timeout
        var thdr = Pointer(to=self.timer_box.hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var tnode = Pointer(to=self.timer_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        tnode[].header = Optional(thdr)
        worker.schedule_timer(tnode, self.timeout_ns)

        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.io_header.state = OpStateCode.SUBMITTED
        self.proactor[].submit_send(
            hdr_ptr, self.fd, self.buf, self.length, worker
        )
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                not self.io_done
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct SendTimeoutSender[P: Proactor](ComposableSender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = SendTimeoutOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Int32,
        data: Span[UInt8, _],
        timeout_ns: UInt64,
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        self.length = len(data)
        self.timeout_ns = timeout_ns

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Int32,
        data: Span[UInt8, _],
        timeout: Duration,
    ):
        self = Self(proactor, fd, data, timeout.as_ns())

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Int32,
        data: StringSpan,
        timeout: Duration,
    ):
        self = Self(proactor, fd, data.as_bytes(), timeout.as_ns())

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.timeout_ns = timeout_ns

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor,
            self.fd,
            self.buf,
            self.length,
            self.timeout_ns,
            receiver^,
        )


# ===-----------------------------------------------------------------------===#
# Layer-5 Concrete `TcpListener`, `TcpStream`, `RecvStream` (`Int32` FDs)
# ===-----------------------------------------------------------------------===#


struct TcpListener(Movable):
    """Non-blocking TCP listener supporting Layer 0 Senders & Layer 5 `Io`."""

    var fd: Int32
    var addr: SockAddr
    var _closed: Bool

    def __init__(out self, fd: Int32, addr: SockAddr):
        self.fd = fd
        self.addr = addr.copy()
        self._closed = False

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self.addr = move.addr^
        self._closed = move._closed

    @staticmethod
    def from_fd(fd: Int32, addr: SockAddr = SockAddr()) -> Self:
        return Self(fd, addr)

    @staticmethod
    def bind(
        addr: SockAddr, reuse_port: Bool = True, backlog: Int32 = 128
    ) raises IoError -> Self:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var domain = c_int(addr.family())
            if domain == c_int(0):
                domain = AF_INET
            var sock_type = SOCK_STREAM
            comptime if CompilationTarget.is_linux():
                sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
            var raw_fd = sys_socket(domain, sock_type, 0)
            if raw_fd < 0:
                raise IoError.from_errno(errno_val())
            if domain == AF_INET6:
                _ = set_ipv6_only(raw_fd, True)
            if domain != AF_UNIX:
                _ = set_reuseaddr(raw_fd, True)
                if reuse_port:
                    _ = set_reuseport(raw_fd, True)
            comptime if CompilationTarget.is_macos():
                _ = set_nonblocking(raw_fd)
                _ = set_nosigpipe(raw_fd, True)
            if domain != AF_UNIX:
                _ = set_tcp_nodelay(raw_fd, True)

            var sa = addr.copy()
            var rc_b = sys_bind(
                raw_fd,
                Pointer(to=sa.storage).unsafe_bitcast[NoneType](),
                c_uint(sa.addr_len),
            )
            deinit(sa^)
            if rc_b != 0:
                var err = IoError.from_errno(errno_val())
                _ = sys_close(raw_fd)
                raise err

            if sys_listen(raw_fd, c_int(backlog)) != 0:
                var err = IoError.from_errno(errno_val())
                _ = sys_close(raw_fd)
                raise err

            var bound = _query_local_addr(Int32(raw_fd))
            return Self(Int32(raw_fd), bound)
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def bind[
        I: Io
    ](
        mut io: I,
        addr: SockAddr,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
    ) raises IoError -> TcpListener:
        """Binds a non-blocking TCP listener via `io` (supports both POSIX backends and `SimProactor` DST).
        """
        var bound = io.io_tcp_bind(
            addr.storage, addr.addr_len, reuse_port, backlog
        )
        return TcpListener(bound[0], SockAddr(bound[1], bound[2]))

    def local_addr(self) raises IoError -> SockAddr:
        if self.addr.port() != UInt16(0):
            return self.addr.copy()
        return _query_local_addr(self.fd)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingListener[
        io_origin=io_origin, I=I
    ]:
        """Moves this listener into a linear `with` guard closing the FD on normal and `raise` exits.
        """
        var l = TcpListener(self.fd, self.addr)
        l._closed = self._closed
        return ClosingListener[io_origin=io_origin, I=I](l^, io)

    def accept_sender[P: Proactor](self, mut proactor: P) -> AcceptSender[P]:
        var pp = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return AcceptSender[P](pp, self.fd)

    def accept[I: Io](mut self, mut io: I) raises IoError -> TcpStream:
        var client_fd = io.io_accept(self.fd)
        return TcpStream(client_fd, simulated=io.io_is_simulated())

    @inline(.always)
    def accept_stoppable[
        I: Io
    ](mut self, mut io: I, stop_token: StopToken) raises IoError -> TcpStream:
        """Accepts the next connection or raises `IoError.STOPPED` / `IoError.CANCELED` when `stop_token` triggers.
        """
        var client_fd = io.io_accept_stoppable(self.fd, stop_token)
        return TcpStream(client_fd, simulated=io.io_is_simulated())

    def accept_resilient[
        I: Io
    ](
        mut self,
        mut io: I,
        stop_token: StopToken = StopToken(),
        initial_backoff_ns: UInt64 = 5_000_000,
        max_backoff_ns: UInt64 = 100_000_000,
    ) raises IoError -> TcpStream:
        """Production accept wrapper retrying transient accept errors (`13.6`).

        - Retries `ECONNABORTED`, `ECONNRESET`, `EINTR`, `EAGAIN` immediately.
        - Backs off exponentially (`initial_backoff_ns -> max_backoff_ns`) on
          resource-exhaustion errors (`EMFILE`, `ENFILE`, `ENOBUFS`, `ENOMEM`)
          instead of aborting the listener or burning 100% CPU.
        - Respects `stop_token` cooperatively between retries and during `accept`.
        """
        var backoff = initial_backoff_ns if initial_backoff_ns > 0 else UInt64(
            5_000_000
        )
        var cap = max_backoff_ns if max_backoff_ns >= backoff else backoff
        while True:
            if stop_token.stop_requested():
                raise IoError.STOPPED
            try:
                if stop_token.stop_possible():
                    return self.accept_stoppable(io, stop_token)
                return self.accept(io)
            except err:
                if (
                    err == IoError.CONNABORTED
                    or err == IoError.CONNRESET
                    or err == IoError.INTR
                    or err == IoError.AGAIN
                ):
                    continue
                if (
                    err == IoError.MFILE
                    or err == IoError.NFILE
                    or err == IoError.NO_BUFS
                    or err == IoError.NOMEM
                ):
                    if stop_token.stop_requested():
                        raise IoError.STOPPED
                    io.io_sleep_ns(backoff)
                    var next_b = backoff * 2
                    backoff = next_b if next_b <= cap else cap
                    continue
                raise err

    def accept_resilient[
        I: Io
    ](
        mut self,
        mut io: I,
        mut reserve: ReserveFd,
        stop_token: StopToken = StopToken(),
        initial_backoff_ns: UInt64 = 5_000_000,
        max_backoff_ns: UInt64 = 100_000_000,
    ) raises IoError -> TcpStream:
        """Production accept wrapper using a `ReserveFd` for EMFILE/ENFILE recovery (`13.6`).
        """
        var backoff = initial_backoff_ns if initial_backoff_ns > 0 else UInt64(
            5_000_000
        )
        var cap = max_backoff_ns if max_backoff_ns >= backoff else backoff
        while True:
            if stop_token.stop_requested():
                reserve.reacquire()
                raise IoError.STOPPED
            try:
                if stop_token.stop_possible():
                    var conn = self.accept_stoppable(io, stop_token)
                    reserve.reacquire()
                    return conn^
                var conn = self.accept(io)
                reserve.reacquire()
                return conn^
            except err:
                if (
                    err == IoError.CONNABORTED
                    or err == IoError.CONNRESET
                    or err == IoError.INTR
                    or err == IoError.AGAIN
                ):
                    continue
                if (
                    err == IoError.MFILE
                    or err == IoError.NFILE
                    or err == IoError.NO_BUFS
                    or err == IoError.NOMEM
                ):
                    reserve.release_temporarily()
                    if stop_token.stop_requested():
                        reserve.reacquire()
                        raise IoError.STOPPED
                    io.io_sleep_ns(backoff)
                    reserve.reacquire()
                    var next_b = backoff * 2
                    backoff = next_b if next_b <= cap else cap
                    continue
                reserve.reacquire()
                raise err

    def close[I: Io](deinit self, mut io: I) raises IoError:
        if not self._closed:
            io.io_close(self.fd)


struct TcpStream(
    AsyncClose,
    AsyncRead,
    AsyncWrite,
    AsyncWriteVectored,
    Movable,
    SplittableStream,
):
    """TCP stream supporting Layer 0 Senders & Layer 5 `Io`."""

    comptime ReadHalf = OwnedReadHalf
    comptime WriteHalf = OwnedWriteHalf

    var fd: Int32
    var _closed: Bool
    var _simulated: Bool

    def __init__(out self, fd: Int32, simulated: Bool = False):
        self.fd = fd
        self._closed = False
        self._simulated = simulated

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self._closed = move._closed
        self._simulated = move._simulated

    @staticmethod
    def from_fd(fd: Int32) -> Self:
        return Self(fd)

    @staticmethod
    def connect[I: Io](mut io: I, addr: SockAddr) raises IoError -> TcpStream:
        """Connects a TCP stream via `io` (supports both POSIX backends and `SimProactor` DST).
        """
        var fd = io.io_tcp_connect(addr.storage, addr.addr_len)
        return TcpStream(fd, simulated=io.io_is_simulated())

    @staticmethod
    def connect_with[
        I: Io
    ](
        mut io: I,
        addr: SockAddr,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> TcpStream:
        """Connects a TCP stream honoring optional `timeout` and `stop_token`.
        """
        var fd = io.io_tcp_connect_with(
            addr.storage, addr.addr_len, timeout, stop_token
        )
        return TcpStream(fd, simulated=io.io_is_simulated())

    def recv_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) -> RecvSender[P]:
        var pp = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return RecvSender[P](
            pp,
            self.fd,
            buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            length,
        )

    @inline(.always)
    def recv_sender[
        P: Proactor
    ](self, mut proactor: P, buf: Span[mut=True, UInt8, _]) -> RecvSender[P]:
        return RecvSender[P](proactor, self.fd, buf)

    def recv_buffered_sender[
        P: Proactor
    ](self, mut proactor: P, bgid: UInt16 = 0) -> RecvBufferedSender[P]:
        var pp = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return RecvBufferedSender[P](pp, self.fd, bgid)

    def recv_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: Span[mut=True, UInt8, _],
        timeout_ns: UInt64,
    ) -> RecvTimeoutSender[P]:
        return RecvTimeoutSender[P](proactor, self.fd, buf, timeout_ns)

    @inline(.always)
    def recv_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: Span[mut=True, UInt8, _],
        timeout: Duration,
    ) -> RecvTimeoutSender[P]:
        return RecvTimeoutSender[P](proactor, self.fd, buf, timeout)

    def recv_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: MutPointer[UInt8, _],
        length: Int,
        timeout_ns: UInt64,
    ) -> RecvTimeoutSender[P]:
        var pp = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return RecvTimeoutSender[P](
            pp,
            self.fd,
            buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            length,
            timeout_ns,
        )

    @inline(.always)
    def recv_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: MutPointer[UInt8, _],
        length: Int,
        timeout: Duration,
    ) -> RecvTimeoutSender[P]:
        return self.recv_timeout_sender(proactor, buf, length, timeout.as_ns())

    def recv_buffered_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        timeout_ns: UInt64,
        bgid: UInt16 = 0,
    ) -> RecvBufferedTimeoutSender[P]:
        return RecvBufferedTimeoutSender[P](proactor, self.fd, timeout_ns, bgid)

    @inline(.always)
    def recv_buffered_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        timeout: Duration,
        bgid: UInt16 = 0,
    ) -> RecvBufferedTimeoutSender[P]:
        return RecvBufferedTimeoutSender[P](proactor, self.fd, timeout, bgid)

    def send_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) -> SendSender[P]:
        var pp = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return SendSender[P](
            pp,
            self.fd,
            buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            length,
        )

    @inline(.always)
    def send_sender[
        P: Proactor
    ](self, mut proactor: P, data: Span[UInt8, _]) -> SendSender[P]:
        return SendSender[P](proactor, self.fd, data)

    @inline(.always)
    def send_sender[
        P: Proactor
    ](self, mut proactor: P, data: StringSpan) -> SendSender[P]:
        return SendSender[P](proactor, self.fd, data)

    def send_lease_sender[
        P: Proactor
    ](self, mut proactor: P, var lease: BufLease) -> SendLeaseSender[P]:
        var pp = Pointer(to=proactor).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return SendLeaseSender[P](pp, self.fd, lease^)

    @inline(.always)
    def send_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        data: Span[UInt8, _],
        timeout: Duration,
    ) -> SendTimeoutSender[P]:
        return SendTimeoutSender[P](proactor, self.fd, data, timeout)

    @inline(.always)
    def send_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        data: Span[UInt8, _],
        timeout_ns: UInt64,
    ) -> SendTimeoutSender[P]:
        return SendTimeoutSender[P](proactor, self.fd, data, timeout_ns)

    @inline(.always)
    def send_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        data: StringSpan,
        timeout: Duration,
    ) -> SendTimeoutSender[P]:
        return SendTimeoutSender[P](proactor, self.fd, data, timeout)

    def local_addr(self) raises IoError -> SockAddr:
        """Returns the socket's local bound address via `getsockname` (`2.5`).
        """
        return _query_local_addr(self.fd)

    def local_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        """Returns the socket's local bound address via `io` (POSIX + `SimProactor` DST).
        """
        var res = io.io_local_addr(self.fd)
        return SockAddr(res[0], res[1])

    def peer_addr(self) raises IoError -> SockAddr:
        """Returns the remote peer address via `getpeername` (`2.5`)."""
        return _query_peer_addr(self.fd)

    def peer_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        """Returns the remote peer address via `io` (POSIX + `SimProactor` DST).
        """
        var res = io.io_peer_addr(self.fd)
        return SockAddr(res[0], res[1])

    def shutdown(mut self, how: Int32 = Int32(SHUT_WR)) raises IoError:
        """Performs TCP half-close (`SHUT_RD=0`, `SHUT_WR=1`, `SHUT_RDWR=2`) on a POSIX socket.
        """
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var rc = sys_shutdown(c_int(self.fd), c_int(how))
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def shutdown[
        I: Io
    ](mut self, mut io: I, how: Int32 = Int32(SHUT_WR)) raises IoError:
        """Performs TCP half-close (`SHUT_RD`, `SHUT_WR`, `SHUT_RDWR`) via `io` (POSIX + `SimProactor`).
        """
        io.io_shutdown(self.fd, how)

    @inline(.always)
    def shutdown_write[I: Io](mut self, mut io: I) raises IoError:
        """Closes the write half (`SHUT_WR`), sending TCP FIN while keeping reads open.
        """
        io.io_shutdown(self.fd, Int32(SHUT_WR))

    @inline(.always)
    def read[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        """`AsyncRead` conformance delegating to `io.io_recv` with zero overhead.
        """
        var ptr = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_recv(self.fd, ptr, len(buf))
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def read_with[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Reads up to `len(buf)` bytes honoring optional `timeout` and `stop_token`.
        """
        var ptr = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_recv_with(self.fd, ptr, len(buf), timeout, stop_token)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def write[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        """`AsyncWrite` conformance delegating to `io.io_send` with zero overhead.
        """
        var ptr = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_send(self.fd, ptr, len(data))
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def write_with[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Writes up to `len(data)` bytes honoring optional `timeout` and `stop_token`.
        """
        var ptr = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_send_with(self.fd, ptr, len(data), timeout, stop_token)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    def write_all_with[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Writes every byte in `data` under a single shared `timeout` deadline and `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var total = len(data)
        if total == 0:
            return 0
        var deadline_ns: Optional[UInt64] = None
        if case .some(dur) = timeout:
            deadline_ns = Optional(io.io_now_ns() + dur.as_ns())
        var offset = 0
        var ptr = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        while offset < total:
            if stop_token.stop_requested():
                raise IoError.STOPPED
            var rem_opt: Optional[Duration] = None
            if case .some(dl) = deadline_ns:
                var now = io.io_now_ns()
                if now >= dl:
                    raise IoError.TIMED_OUT
                rem_opt = Optional(Duration.from_ns(dl - now))
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_send_with(
                self.fd,
                ptr.unsafe_offset(offset),
                total - offset,
                rem_opt,
                stop_token,
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n == 0:
                raise IoError.EOF
            offset += n
        return offset

    @inline(.always)
    def flush[I: Io](mut self, mut io: I) raises IoError:
        """`AsyncWrite` flush (no-op on unbuffered `TcpStream`)."""
        pass

    @inline(.always)
    def shutdown_read[I: Io](mut self, mut io: I) raises IoError:
        """Closes the read half (`SHUT_RD`)."""
        io.io_shutdown(self.fd, Int32(SHUT_RD))

    def set_keepalive(
        self,
        enabled: Bool,
        idle_secs: Int32 = 0,
        interval_secs: Int32 = 0,
        count: Int32 = 0,
    ) raises IoError:
        """Enables/disables `SO_KEEPALIVE` and optional idle/interval/probe-count parameters (`2.5`).
        """
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var fd_c = c_int(self.fd)
            if sys_set_keepalive(fd_c, enabled) != 0:
                raise IoError.from_errno(errno_val())
            if enabled and (idle_secs > 0 or interval_secs > 0 or count > 0):
                if (
                    sys_set_keepalive_params(
                        fd_c,
                        Int(idle_secs),
                        Int(interval_secs),
                        Int(count),
                    )
                    != 0
                ):
                    raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    def set_nodelay(self, enabled: Bool) raises IoError:
        """Enables/disables `TCP_NODELAY`."""
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            if set_tcp_nodelay(c_int(self.fd), enabled) != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingStream[
        io_origin=io_origin, I=I
    ]:
        """Moves this stream into a linear `with` guard closing the FD on normal and `raise` exits.
        """
        var s = TcpStream(self.fd)
        s._closed = self._closed
        return ClosingStream[io_origin=io_origin, I=I](s^, io)

    @inline(.always)
    def recv_stream(self, bgid: UInt16 = 0) -> RecvStream:
        """Creates a buffered `RecvStream` over this socket (`bgid=0` default).
        """
        return RecvStream(self.fd, bgid)

    def recv_stream[I: Io](mut self, mut io: I, bgid: UInt16 = 0) -> RecvStream:
        return RecvStream(self.fd, bgid)

    def recv[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        var ptr = buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_recv(self.fd, ptr, length)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def recv[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        return self.recv_span(io, buf)

    @inline(.always)
    def recv_span[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        var ptr = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_recv(self.fd, ptr, len(buf))
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def recv_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        timeout: Duration,
    ) raises IoError -> Int:
        """Receives up to `len(buf)` bytes or raises `IoError.TIMED_OUT` after `timeout`.
        """
        return self.recv_timeout(io, buf, timeout.as_ns())

    @inline(.always)
    def recv_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        """Receives up to `len(buf)` bytes or raises `IoError.TIMED_OUT` after `timeout_ns`.
        """
        var ptr = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_recv_timeout(self.fd, ptr, len(buf), timeout_ns)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def recv_exact[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError:
        var got = 0
        var total = len(buf)
        var base_ptr = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        while got < total:
            var ptr = base_ptr.unsafe_offset(got)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_recv(self.fd, ptr, total - got)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n <= 0:
                raise IoError.EOF
            got += n

    def recv_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        """Receives up to `length` bytes or stops cleanly on `stop_token` (0 heap allocs).
        """
        var ptr = buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_recv_stoppable(self.fd, ptr, length, stop_token)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def recv_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self.recv_stoppable(io, buf.unsafe_ptr(), len(buf), stop_token)

    def readv[
        I: Io
    ](
        mut self, mut io: I, iovs: Span[mut=True, iovec, _]
    ) raises IoError -> Int:
        """Vectored scatter-gather read via `io.io_readv` (0 heap allocs)."""
        var n_iov = len(iovs)
        if n_iov == 0:
            return 0
        var local_iov = Array[iovec, _VECTORED_STACK_CAP](fill=iovec())
        var cnt = 0
        var k = 0
        while k < n_iov and cnt < _VECTORED_STACK_CAP:
            if Int(iovs[k].iov_len) > 0:
                local_iov[cnt] = iovs[k].copy()
                cnt += 1
            k += 1
        if cnt == 0:
            return 0
        var iov_ptr = local_iov.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](iov_ptr)
        var n = io.io_readv(self.fd, iov_ptr, cnt)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](iov_ptr)
        deinit(local_iov^)
        return n

    def recv_vectored[
        I: Io, origin: MutOrigin
    ](
        mut self, mut io: I, bufs: Span[Span[mut=True, UInt8, origin], _]
    ) raises IoError -> Int:
        """Vectored scatter-gather read over a `Span` of mutable byte `Span`s (0 heap allocs).
        """
        var n_bufs = len(bufs)
        if n_bufs == 0:
            return 0
        var cnt = (
            n_bufs if n_bufs <= _VECTORED_STACK_CAP else _VECTORED_STACK_CAP
        )
        var iovs = Array[iovec, _VECTORED_STACK_CAP](fill=iovec())
        for i in range(cnt):
            var sp = bufs[i]
            var p = (
                sp.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            iovs[i] = iovec(Optional(p), c_size_t(len(sp)))
        return self.readv(io, Span(iovs)[0:cnt])

    def send[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        var ptr = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_send(self.fd, ptr, length)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def send[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return self.send(
            io, data.unsafe_ptr().unsafe_mut_cast[False](), len(data)
        )

    @inline(.always)
    def send[
        I: Io
    ](mut self, mut io: I, data: StringSpan) raises IoError -> Int:
        return self.send(io, data.as_bytes())

    def send_all[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        var offset = 0
        var ptr = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        while offset < length:
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_send(
                self.fd, ptr.unsafe_offset(offset), length - offset
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n == 0:
                raise IoError.EOF
            offset += n
        return offset

    @inline(.always)
    def send_all[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return self.send_all(
            io, data.unsafe_ptr().unsafe_mut_cast[False](), len(data)
        )

    @inline(.always)
    def send_all[
        I: Io
    ](mut self, mut io: I, data: StringSpan) raises IoError -> Int:
        return self.send_all(io, data.as_bytes())

    def send_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        """Sends up to `length` bytes or stops cleanly on `stop_token` (0 heap allocs).
        """
        var ptr = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_send_stoppable(self.fd, ptr, length, stop_token)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self.send_stoppable(
            io,
            data.unsafe_ptr().unsafe_mut_cast[False](),
            len(data),
            stop_token,
        )

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        mut self, mut io: I, data: StringSpan, stop_token: StopToken
    ) raises IoError -> Int:
        return self.send_stoppable(io, data.as_bytes(), stop_token)

    def send_all_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        """Loops partial writes until all `length` bytes are sent or `stop_token` cancels (0 heap allocs).
        """
        var offset = 0
        var ptr = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        while offset < length:
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_send_stoppable(
                self.fd, ptr.unsafe_offset(offset), length - offset, stop_token
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n == 0:
                raise IoError.EOF
            offset += n
        return offset

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self.send_all_stoppable(
            io,
            data.unsafe_ptr().unsafe_mut_cast[False](),
            len(data),
            stop_token,
        )

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        mut self, mut io: I, data: StringSpan, stop_token: StopToken
    ) raises IoError -> Int:
        return self.send_all_stoppable(io, data.as_bytes(), stop_token)

    @inline(.always)
    def send_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        timeout: Duration,
    ) raises IoError -> Int:
        """Sends up to `len(data)` bytes or raises `IoError.TIMED_OUT` after `timeout` (`2.5`).
        """
        return self.send_timeout(io, data, timeout.as_ns())

    @inline(.always)
    def send_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        """Sends up to `len(data)` bytes or raises `IoError.TIMED_OUT` after `timeout_ns` (`2.5`).
        """
        var ptr = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_send_timeout(self.fd, ptr, len(data), timeout_ns)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def send_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        data: StringSpan,
        timeout: Duration,
    ) raises IoError -> Int:
        return self.send_timeout(io, data.as_bytes(), timeout.as_ns())

    def send_all_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        timeout: Duration,
    ) raises IoError -> Int:
        """Sends all bytes of `data` within a single shared deadline `timeout` (`2.5`).
        """
        var total = len(data)
        if total == 0:
            return 0
        var start_ns = io.worker().now_ns()
        var budget = timeout.as_ns()
        var deadline = start_ns + budget
        var offset = 0
        var ptr = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        while offset < total:
            var now = io.worker().now_ns()
            if now >= deadline:
                raise IoError.TIMED_OUT
            var rem_ns = deadline - now
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_send_timeout(
                self.fd, ptr.unsafe_offset(offset), total - offset, rem_ns
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n == 0:
                raise IoError.EOF
            offset += n
        return offset

    def writev[
        I: Io
    ](mut self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        """Vectored scatter-gather write routed cleanly through `io.io_writev` (0 heap allocs).
        """
        var n_iov = len(iovs)
        if n_iov == 0:
            return 0
        var local_iov = Array[iovec, _VECTORED_STACK_CAP](fill=iovec())
        var cnt = 0
        var k = 0
        while k < n_iov and cnt < _VECTORED_STACK_CAP:
            if Int(iovs[k].iov_len) > 0:
                local_iov[cnt] = iovs[k].copy()
                cnt += 1
            k += 1
        if cnt == 0:
            return 0
        var iov_imm = (
            local_iov.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](iov_imm)
        var n = io.io_writev(self.fd, iov_imm, cnt)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](iov_imm)
        deinit(local_iov^)
        return n

    def writev_with[
        I: Io
    ](
        mut self,
        mut io: I,
        iovs: Span[iovec, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Vectored write routed through `io.io_writev_with` honoring `timeout` and `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var n_iov = len(iovs)
        if n_iov == 0:
            return 0
        var local_iov = Array[iovec, _VECTORED_STACK_CAP](fill=iovec())
        var cnt = 0
        var k = 0
        while k < n_iov and cnt < _VECTORED_STACK_CAP:
            if Int(iovs[k].iov_len) > 0:
                local_iov[cnt] = iovs[k].copy()
                cnt += 1
            k += 1
        if cnt == 0:
            return 0
        var iov_imm = (
            local_iov.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](iov_imm)
        var n = io.io_writev_with(self.fd, iov_imm, cnt, timeout, stop_token)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](iov_imm)
        deinit(local_iov^)
        return n

    @inline(.always)
    def write_vectored[
        I: Io
    ](mut self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        """`AsyncWriteVectored` conformance delegating to `writev`."""
        return self.writev(io, iovs)

    @inline(.always)
    def write_vectored_with[
        I: Io
    ](
        mut self,
        mut io: I,
        iovs: Span[iovec, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Vectored write honoring optional `timeout` and `stop_token`."""
        return self.writev_with(io, iovs, timeout, stop_token)

    def writev_all[
        I: Io
    ](mut self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        """Vectored write looping via `io.io_writev` until every byte across `iovs` is sent (0 heap allocs).
        """
        return self.writev_all_with(io, iovs, None, StopToken())

    def writev_all_with[
        I: Io
    ](
        mut self,
        mut io: I,
        iovs: Span[iovec, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Vectored write looping until every byte across `iovs` is sent under a single deadline and `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var n_iov = len(iovs)
        var deadline_ns: Optional[UInt64] = None
        if case .some(dur) = timeout:
            deadline_ns = Optional(io.io_now_ns() + dur.as_ns())
        var idx = 0
        var slice_off = 0
        var total_sent = 0
        while idx < n_iov:
            var cur_len = Int(iovs[idx].iov_len)
            if slice_off >= cur_len:
                idx += 1
                slice_off = 0
                continue
            if stop_token.stop_requested():
                raise IoError.STOPPED
            var local_iov = Array[iovec, _VECTORED_STACK_CAP](fill=iovec())
            var cnt = 0
            var k = idx
            var first_off = slice_off
            while k < n_iov and cnt < _VECTORED_STACK_CAP:
                var klen = Int(iovs[k].iov_len) - first_off
                if klen > 0:
                    if case .some(base) = iovs[k].iov_base:
                        var adj = (
                            base.unsafe_bitcast[UInt8]()
                            .unsafe_offset(first_off)
                            .unsafe_bitcast[NoneType]()
                        )
                        local_iov[cnt] = iovec(Optional(adj), c_size_t(klen))
                        cnt += 1
                k += 1
                first_off = 0
            if cnt == 0:
                idx += 1
                slice_off = 0
                continue
            var rem_opt: Optional[Duration] = None
            if case .some(dl) = deadline_ns:
                var now = io.io_now_ns()
                if now >= dl:
                    deinit(local_iov^)
                    raise IoError.TIMED_OUT
                rem_opt = Optional(Duration.from_ns(dl - now))
            var iov_imm = (
                local_iov.unsafe_ptr()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            inlined_assembly[
                "",
                NoneType,
                constraints="r,~{memory}",
                has_side_effect=True,
            ](iov_imm)
            var sent = io.io_writev_with(
                self.fd, iov_imm, cnt, rem_opt, stop_token
            )
            inlined_assembly[
                "",
                NoneType,
                constraints="r,~{memory}",
                has_side_effect=True,
            ](iov_imm)
            deinit(local_iov^)
            if sent == 0:
                raise IoError.EOF
            total_sent += sent
            var adv = sent
            while adv > 0 and idx < n_iov:
                var rem_cur = Int(iovs[idx].iov_len) - slice_off
                if rem_cur <= 0:
                    idx += 1
                    slice_off = 0
                    continue
                if adv < rem_cur:
                    slice_off += adv
                    adv = 0
                else:
                    adv -= rem_cur
                    idx += 1
                    slice_off = 0
        return total_sent

    def write_chain_with[
        I: Io
    ](
        mut self,
        mut io: I,
        mut chain: BufChain,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Drains `chain` via vectored `io.io_writev_with` under a single shared deadline and `stop_token` (0 heap allocs).
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if chain.is_empty():
            return 0
        var deadline_ns: Optional[UInt64] = None
        if case .some(dur) = timeout:
            deadline_ns = Optional(io.io_now_ns() + dur.as_ns())
        var total = 0
        var iov_buf = Array[iovec, _VECTORED_STACK_CAP](fill=iovec())
        var iov_ptr = iov_buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var iov_imm = iov_ptr.unsafe_mut_cast[False]().unsafe_origin_cast[
            ImmUnsafeUntrackedOrigin
        ]()
        while not chain.is_empty():
            if stop_token.stop_requested():
                deinit(iov_buf^)
                raise IoError.STOPPED
            var cnt = chain.fill_iovecs(iov_ptr, _VECTORED_STACK_CAP)
            if cnt == 0:
                break
            var rem_opt: Optional[Duration] = None
            if case .some(dl) = deadline_ns:
                var now = io.io_now_ns()
                if now >= dl:
                    deinit(iov_buf^)
                    raise IoError.TIMED_OUT
                rem_opt = Optional(Duration.from_ns(dl - now))
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](iov_imm)
            var n = io.io_writev_with(
                self.fd, iov_imm, cnt, rem_opt, stop_token
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](iov_imm)
            if n <= 0:
                deinit(iov_buf^)
                raise IoError.EOF
            chain.advance(n)
            total += n
        deinit(iov_buf^)
        return total

    @inline(.always)
    def write_chain[
        I: Io
    ](mut self, mut io: I, mut chain: BufChain) raises IoError -> Int:
        """Drains `chain` via vectored `io.io_writev` (0 heap allocs)."""
        return self.write_chain_with(io, chain, None, StopToken())

    def send_vectored[
        I: Io, origin: Origin
    ](
        mut self, mut io: I, bufs: Span[Span[UInt8, origin], _]
    ) raises IoError -> Int:
        """Vectored scatter-gather send over a `Span` of byte `Span`s (`2.5`, 0 heap allocs).
        """
        var n_bufs = len(bufs)
        if n_bufs == 0:
            return 0
        var cnt = (
            n_bufs if n_bufs <= _VECTORED_STACK_CAP else _VECTORED_STACK_CAP
        )
        var iovs = Array[iovec, _VECTORED_STACK_CAP](fill=iovec())
        for i in range(cnt):
            var sp = bufs[i]
            var p = (
                sp.unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            iovs[i] = iovec(Optional(p), c_size_t(len(sp)))
        return self.writev(io, Span(iovs)[0:cnt])

    def send_vectored_all[
        I: Io, origin: Origin
    ](
        mut self, mut io: I, bufs: Span[Span[UInt8, origin], _]
    ) raises IoError -> Int:
        """Sends all bytes across every slice in `bufs` using vectored `sendmsg` + async fallback (`2.5`).
        """
        var n_bufs = len(bufs)
        var total = 0
        var base_idx = 0
        while base_idx < n_bufs:
            var rem = n_bufs - base_idx
            var cnt = rem if rem <= _VECTORED_STACK_CAP else _VECTORED_STACK_CAP
            var iovs = Array[iovec, _VECTORED_STACK_CAP](fill=iovec())
            for i in range(cnt):
                var sp = bufs[base_idx + i]
                var p = (
                    sp.unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                iovs[i] = iovec(Optional(p), c_size_t(len(sp)))
            total += self.writev_all(io, Span(iovs)[0:cnt])
            base_idx += cnt
        return total

    def send_lease_all[
        I: Io
    ](mut self, mut io: I, var lease: BufLease) raises IoError -> Int:
        """Sends every byte of `lease` (looping partial writes) before releasing it (`13.3`).
        """
        var ptr = lease.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[
            ImmUnsafeUntrackedOrigin
        ]()
        var length = lease.len
        var offset = 0
        try:
            while offset < length:
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](ptr)
                var n = io.io_send(
                    self.fd, ptr.unsafe_offset(offset), length - offset
                )
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](ptr)
                if n == 0:
                    raise IoError.EOF
                offset += n
            lease^.release(io)
            return offset
        except err:
            lease^.release(io)
            raise err

    @inline(.always)
    def send_lease[
        I: Io
    ](mut self, mut io: I, var lease: BufLease) raises IoError -> Int:
        """Sends the entire `lease` safely (never drops short-write tails) and releases it (`13.3`).
        """
        return self.send_lease_all(io, lease^)

    def recv_until[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        deadline: Deadline,
    ) raises IoError -> Int:
        """Receives up to `len(buf)` bytes before absolute `deadline` (`13.7`).
        """
        if deadline.is_never():
            return self.recv_span(io, buf)
        var rem = deadline.remaining_ns(io.worker().now_ns())
        if rem == 0:
            raise IoError.TIMED_OUT
        return self.recv_timeout(io, buf, rem)

    def recv_exact_until[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        deadline: Deadline,
    ) raises IoError:
        """Reads exactly `len(buf)` bytes before absolute `deadline` (`13.7`).
        """
        var got = 0
        var total = len(buf)
        var base_ptr = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        while got < total:
            var n: Int
            if deadline.is_never():
                var ptr = base_ptr.unsafe_offset(got)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](ptr)
                n = io.io_recv(self.fd, ptr, total - got)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](ptr)
            else:
                var rem = deadline.remaining_ns(io.worker().now_ns())
                if rem == 0:
                    raise IoError.TIMED_OUT
                var ptr = base_ptr.unsafe_offset(got)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](ptr)
                n = io.io_recv_timeout(self.fd, ptr, total - got, rem)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](ptr)
            if n <= 0:
                raise IoError.EOF
            got += n

    def send_until[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        deadline: Deadline,
    ) raises IoError -> Int:
        """Sends up to `len(data)` bytes before absolute `deadline` (`13.7`)."""
        if deadline.is_never():
            return self.send(io, data)
        var rem = deadline.remaining_ns(io.worker().now_ns())
        if rem == 0:
            raise IoError.TIMED_OUT
        return self.send_timeout(io, data, rem)

    def send_all_until[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        deadline: Deadline,
    ) raises IoError -> Int:
        """Sends all bytes of `data` before absolute `deadline` (`13.7`)."""
        var total = len(data)
        if total == 0:
            return 0
        if deadline.is_never():
            return self.send_all(io, data)
        var offset = 0
        var ptr = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        while offset < total:
            var rem = deadline.remaining_ns(io.worker().now_ns())
            if rem == 0:
                raise IoError.TIMED_OUT
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_send_timeout(
                self.fd, ptr.unsafe_offset(offset), total - offset, rem
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n == 0:
                raise IoError.EOF
            offset += n
        return offset

    @inline(.always)
    def send_all_until[
        I: Io
    ](
        mut self, mut io: I, data: StringSpan, deadline: Deadline
    ) raises IoError -> Int:
        return self.send_all_until(io, data.as_bytes(), deadline)

    def into_split[
        I: Io
    ](deinit self, mut io: I) raises IoError -> Tuple[
        OwnedReadHalf, OwnedWriteHalf
    ]:
        """Splits this `TcpStream` into owned read & write halves via shard slab (`alloc_spy == 0`).

        Allocates `_SplitStreamState` from `io.io_shard_slab_ptr()` when
        available (falling back to heap `alloc` if the `Io` has no slab).
        Conforms to `SplittableStream`.
        """
        var fd_val = self.fd
        var closed_val = self._closed
        var close_on_drop = not (self._simulated or io.io_is_simulated())
        if closed_val or fd_val < 0:
            raise IoError.BADF
        var alloc_res = _alloc_split_state(io)
        var sp = alloc_res[0]
        var slab_opt = alloc_res[1]

        def _mk_state() {
            imm fd_val, imm closed_val, imm close_on_drop, imm slab_opt
        } -> _SplitStreamState:
            return _SplitStreamState(
                fd_val, closed_val, close_on_drop, slab_opt
            )

        sp.unsafe_write(init_with=_mk_state)
        return (
            OwnedReadHalf(fd_val, Optional(sp)),
            OwnedWriteHalf(fd_val, Optional(sp)),
        )

    def into_split(
        deinit self,
    ) -> Tuple[OwnedReadHalf, OwnedWriteHalf]:
        """Legacy 0-arg overload splitting this `TcpStream` via heap allocation (`13.4`).

        Prefer `into_split(io)` for zero-malloc (`alloc_spy == 0`) shard-slab allocation.
        """
        var sa = alloc(Layout[_SplitStreamState](length=1))
        var sp = sa.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var fd_val = self.fd
        var closed_val = self._closed
        var close_on_drop = not self._simulated
        var no_slab = Optional[
            MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]
        ](None)

        def _mk_state() {
            imm fd_val, imm closed_val, imm close_on_drop, imm no_slab
        } -> _SplitStreamState:
            return _SplitStreamState(fd_val, closed_val, close_on_drop, no_slab)

        sp.unsafe_write(init_with=_mk_state)
        _ = sa^.unsafe_leak()
        return (
            OwnedReadHalf(fd_val, Optional(sp)),
            OwnedWriteHalf(fd_val, Optional(sp)),
        )

    def close[I: Io](deinit self, mut io: I) raises IoError:
        if not self._closed:
            io.io_close(self.fd)


# ===-----------------------------------------------------------------------===#
# Full-Duplex `OwnedReadHalf` / `OwnedWriteHalf` (`13.4`)
# ===-----------------------------------------------------------------------===#


struct _SplitStreamState(not Movable):
    """Shared refcounted state coordinating close/reunite of split TCP halves.
    """

    var ref_count: Atomic[UInt8]
    var fd: Int32
    var closed: Bool
    var close_on_drop: Bool
    var slab: Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]]

    @inline(.always)
    def __init__(
        out self,
        fd: Int32,
        closed: Bool,
        close_on_drop: Bool = True,
        slab: Optional[
            MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self.ref_count = Atomic[UInt8](UInt8(2))
        self.fd = fd
        self.closed = closed
        self.close_on_drop = close_on_drop
        self.slab = slab


@inline(.always)
def _alloc_split_state[
    I: Io
](mut io: I) -> Tuple[
    MutPointer[_SplitStreamState, MutUnsafeUntrackedOrigin],
    Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]],
]:
    comptime assert size_of[_SplitStreamState]() <= 64
    comptime cls = size_class_for_bytes(size_of[_SplitStreamState]())
    comptime if cls >= 0 and align_of[_SplitStreamState]() <= 64:
        var slab_opt = io.io_shard_slab_ptr()
        if case .some(slab) = slab_opt:
            if case .some(blk) = slab[].alloc_class(cls):
                return (blk.unsafe_bitcast[_SplitStreamState](), slab_opt)
    var sa = alloc(Layout[_SplitStreamState](length=1))
    return (
        sa^.unsafe_leak().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]](None),
    )


@inline(.always)
def _free_split_state(
    sp: MutPointer[_SplitStreamState, MutUnsafeUntrackedOrigin]
):
    var slab_opt = sp[].slab
    sp.unsafe_deinit_pointee()
    comptime cls = size_class_for_bytes(size_of[_SplitStreamState]())
    comptime if cls >= 0 and align_of[_SplitStreamState]() <= 64:
        if case .some(slab) = slab_opt:
            slab[].free_class(cls, sp.unsafe_bitcast[NoneType]())
            return
    dealloc(
        Allocation(
            unsafe_owned_ptr=sp,
            layout=Layout[_SplitStreamState](length=1),
        )
    )


struct OwnedReadHalf(AsyncClose, AsyncRead, Deinitable, Movable):
    """Owned read half from `TcpStream.into_split()` (`13.4`)."""

    var fd: Int32
    var _state: Optional[
        MutPointer[_SplitStreamState, MutUnsafeUntrackedOrigin]
    ]

    @inline(.always)
    def __init__(
        out self,
        fd: Int32,
        state: Optional[
            MutPointer[_SplitStreamState, MutUnsafeUntrackedOrigin]
        ],
    ):
        self.fd = fd
        self._state = state

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self._state = move._state

    def __deinit__(deinit self):
        if case .some(sp) = self._state:
            if sp[].ref_count.fetch_sub[ordering=Ordering.acquire_release](
                UInt8(1)
            ) == UInt8(1):
                var should_close = (
                    not sp[].closed
                    and sp[].close_on_drop
                    and sp[].fd >= Int32(0)
                )
                var fd = sp[].fd
                _free_split_state(sp)
                if should_close:
                    comptime if (
                        CompilationTarget.is_macos()
                        or CompilationTarget.is_linux()
                    ):
                        _ = sys_close(c_int(fd))

    @inline(.always)
    def is_peer_of(self, other: OwnedWriteHalf) -> Bool:
        if case .some(a) = self._state:
            if case .some(b) = other._state:
                return Int(a) == Int(b)
        return False

    @inline(.always)
    def read[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        var ptr = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_recv(self.fd, ptr, len(buf))
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def read_with[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.read_with(io, buf, timeout, stop_token)

    @inline(.always)
    def recv[
        I: Io
    ](
        mut self, mut io: I, buf: MutPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.recv(io, buf, length)

    @inline(.always)
    def recv[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        return self.read(io, buf)

    @inline(.always)
    def recv_exact[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError:
        var s = TcpStream(self.fd)
        s.recv_exact(io, buf)

    @inline(.always)
    def recv_timeout[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _], timeout: Duration
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.recv_timeout(io, buf, timeout)

    @inline(.always)
    def recv_timeout[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _], timeout_ns: UInt64
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.recv_timeout(io, buf, timeout_ns)

    @inline(.always)
    def recv_until[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _], deadline: Deadline
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.recv_until(io, buf, deadline)

    @inline(.always)
    def recv_exact_until[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _], deadline: Deadline
    ) raises IoError:
        var s = TcpStream(self.fd)
        s.recv_exact_until(io, buf, deadline)

    @inline(.always)
    def recv_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.recv_stoppable(io, buf, length, stop_token)

    @inline(.always)
    def recv_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        stop_token: StopToken,
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.recv_stoppable(io, buf, stop_token)

    @inline(.always)
    def readv[
        I: Io
    ](
        mut self, mut io: I, iovs: Span[mut=True, iovec, _]
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.readv(io, iovs)

    @inline(.always)
    def recv_vectored[
        I: Io, origin: MutOrigin
    ](
        mut self, mut io: I, bufs: Span[Span[mut=True, UInt8, origin], _]
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.recv_vectored(io, bufs)

    @inline(.always)
    def recv_stream(self, bgid: UInt16 = 0) -> RecvStream:
        return RecvStream(self.fd, bgid)

    @inline(.always)
    def shutdown_read[I: Io](mut self, mut io: I) raises IoError:
        io.io_shutdown(self.fd, Int32(SHUT_RD))

    @inline(.always)
    def local_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        var res = io.io_local_addr(self.fd)
        return SockAddr(res[0], res[1])

    @inline(.always)
    def peer_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        var res = io.io_peer_addr(self.fd)
        return SockAddr(res[0], res[1])

    def reunite(
        var self, var write_half: OwnedWriteHalf
    ) raises IoError -> TcpStream:
        """Reunites matching read and write halves back into the original `TcpStream`.
        """
        if not self.is_peer_of(write_half):
            raise IoError.INVAL
        var fd = self.fd
        var closed = False
        var simulated = False
        if case .some(var sp) = self._state:
            closed = sp[].closed
            simulated = not sp[].close_on_drop
            self._state = None
            write_half._state = None
            _free_split_state(sp)
        var s = TcpStream(fd, simulated=simulated)
        s._closed = closed
        return s^

    def close[I: Io](deinit self, mut io: I) raises IoError:
        """Releases this half; closes the underlying FD when the last half closes.
        """
        if case .some(sp) = self._state:
            if sp[].ref_count.fetch_sub[ordering=Ordering.acquire_release](
                UInt8(1)
            ) == UInt8(1):
                var was_closed = sp[].closed
                var fd = sp[].fd
                _free_split_state(sp)
                if not was_closed:
                    io.io_close(fd)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingReadHalf[
        io_origin=io_origin, I=I
    ]:
        return ClosingReadHalf[io_origin=io_origin, I=I](self^, io)


struct OwnedWriteHalf(
    AsyncClose, AsyncWrite, AsyncWriteVectored, Deinitable, Movable
):
    """Owned write half from `TcpStream.into_split()` (`13.4`)."""

    var fd: Int32
    var _state: Optional[
        MutPointer[_SplitStreamState, MutUnsafeUntrackedOrigin]
    ]

    @inline(.always)
    def __init__(
        out self,
        fd: Int32,
        state: Optional[
            MutPointer[_SplitStreamState, MutUnsafeUntrackedOrigin]
        ],
    ):
        self.fd = fd
        self._state = state

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self._state = move._state

    def __deinit__(deinit self):
        if case .some(sp) = self._state:
            if sp[].ref_count.fetch_sub[ordering=Ordering.acquire_release](
                UInt8(1)
            ) == UInt8(1):
                var should_close = (
                    not sp[].closed
                    and sp[].close_on_drop
                    and sp[].fd >= Int32(0)
                )
                var fd = sp[].fd
                _free_split_state(sp)
                if should_close:
                    comptime if (
                        CompilationTarget.is_macos()
                        or CompilationTarget.is_linux()
                    ):
                        _ = sys_close(c_int(fd))

    @inline(.always)
    def is_peer_of(self, other: OwnedReadHalf) -> Bool:
        if case .some(a) = self._state:
            if case .some(b) = other._state:
                return Int(a) == Int(b)
        return False

    @inline(.always)
    def write[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        var ptr = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_send(self.fd, ptr, len(data))
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def write_with[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.write_with(io, data, timeout, stop_token)

    @inline(.always)
    def write_all_with[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.write_all_with(io, data, timeout, stop_token)

    @inline(.always)
    def flush[I: Io](mut self, mut io: I) raises IoError:
        pass

    @inline(.always)
    def shutdown_write[I: Io](mut self, mut io: I) raises IoError:
        io.io_shutdown(self.fd, Int32(SHUT_WR))

    @inline(.always)
    def shutdown[
        I: Io
    ](mut self, mut io: I, how: Int32 = Int32(SHUT_WR)) raises IoError:
        io.io_shutdown(self.fd, how)

    @inline(.always)
    def send[
        I: Io
    ](
        mut self, mut io: I, buf: ImmPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send(io, buf, length)

    @inline(.always)
    def send[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return self.write(io, data)

    @inline(.always)
    def send[
        I: Io
    ](mut self, mut io: I, data: StringSpan) raises IoError -> Int:
        return self.write(io, data.as_bytes())

    @inline(.always)
    def send_all[
        I: Io
    ](
        mut self, mut io: I, buf: ImmPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_all(io, buf, length)

    @inline(.always)
    def send_all[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_all(io, data)

    @inline(.always)
    def send_all[
        I: Io
    ](mut self, mut io: I, data: StringSpan) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_all(io, data)

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_stoppable(io, buf, length, stop_token)

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        mut self, mut io: I, data: Span[UInt8, _], stop_token: StopToken
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_stoppable(io, data, stop_token)

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        mut self, mut io: I, data: StringSpan, stop_token: StopToken
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_stoppable(io, data, stop_token)

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_all_stoppable(io, buf, length, stop_token)

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        mut self, mut io: I, data: Span[UInt8, _], stop_token: StopToken
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_all_stoppable(io, data, stop_token)

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        mut self, mut io: I, data: StringSpan, stop_token: StopToken
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_all_stoppable(io, data, stop_token)

    @inline(.always)
    def send_timeout[
        I: Io
    ](
        mut self, mut io: I, data: Span[UInt8, _], timeout: Duration
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_timeout(io, data, timeout)

    @inline(.always)
    def send_timeout[
        I: Io
    ](
        mut self, mut io: I, data: StringSpan, timeout: Duration
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_timeout(io, data, timeout)

    @inline(.always)
    def send_all_timeout[
        I: Io
    ](
        mut self, mut io: I, data: Span[UInt8, _], timeout: Duration
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_all_timeout(io, data, timeout)

    @inline(.always)
    def send_until[
        I: Io
    ](
        mut self, mut io: I, data: Span[UInt8, _], deadline: Deadline
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_until(io, data, deadline)

    @inline(.always)
    def send_all_until[
        I: Io
    ](
        mut self, mut io: I, data: Span[UInt8, _], deadline: Deadline
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_all_until(io, data, deadline)

    @inline(.always)
    def send_all_until[
        I: Io
    ](
        mut self, mut io: I, data: StringSpan, deadline: Deadline
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_all_until(io, data, deadline)

    @inline(.always)
    def writev[
        I: Io
    ](mut self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.writev(io, iovs)

    @inline(.always)
    def writev_with[
        I: Io
    ](
        mut self,
        mut io: I,
        iovs: Span[iovec, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.writev_with(io, iovs, timeout, stop_token)

    @inline(.always)
    def write_vectored[
        I: Io
    ](mut self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.write_vectored(io, iovs)

    @inline(.always)
    def write_vectored_with[
        I: Io
    ](
        mut self,
        mut io: I,
        iovs: Span[iovec, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.write_vectored_with(io, iovs, timeout, stop_token)

    @inline(.always)
    def writev_all[
        I: Io
    ](mut self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.writev_all(io, iovs)

    @inline(.always)
    def writev_all_with[
        I: Io
    ](
        mut self,
        mut io: I,
        iovs: Span[iovec, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.writev_all_with(io, iovs, timeout, stop_token)

    @inline(.always)
    def write_chain[
        I: Io
    ](mut self, mut io: I, mut chain: BufChain) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.write_chain(io, chain)

    @inline(.always)
    def write_chain_with[
        I: Io
    ](
        mut self,
        mut io: I,
        mut chain: BufChain,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.write_chain_with(io, chain, timeout, stop_token)

    @inline(.always)
    def send_vectored[
        I: Io, origin: Origin
    ](
        mut self, mut io: I, bufs: Span[Span[UInt8, origin], _]
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_vectored(io, bufs)

    @inline(.always)
    def send_vectored_all[
        I: Io, origin: Origin
    ](
        mut self, mut io: I, bufs: Span[Span[UInt8, origin], _]
    ) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_vectored_all(io, bufs)

    @inline(.always)
    def send_lease[
        I: Io
    ](mut self, mut io: I, var lease: BufLease) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_lease(io, lease^)

    @inline(.always)
    def send_lease_all[
        I: Io
    ](mut self, mut io: I, var lease: BufLease) raises IoError -> Int:
        var s = TcpStream(self.fd)
        return s.send_lease_all(io, lease^)

    @inline(.always)
    def local_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        var res = io.io_local_addr(self.fd)
        return SockAddr(res[0], res[1])

    @inline(.always)
    def peer_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        var res = io.io_peer_addr(self.fd)
        return SockAddr(res[0], res[1])

    @inline(.always)
    def reunite(
        var self, var read_half: OwnedReadHalf
    ) raises IoError -> TcpStream:
        return read_half^.reunite(self^)

    def close[I: Io](deinit self, mut io: I) raises IoError:
        """Releases this half; closes the underlying FD when the last half closes.
        """
        if case .some(sp) = self._state:
            if sp[].ref_count.fetch_sub[ordering=Ordering.acquire_release](
                UInt8(1)
            ) == UInt8(1):
                var was_closed = sp[].closed
                var fd = sp[].fd
                _free_split_state(sp)
                if not was_closed:
                    io.io_close(fd)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingWriteHalf[
        io_origin=io_origin, I=I
    ]:
        return ClosingWriteHalf[io_origin=io_origin, I=I](self^, io)


struct ReadHalfHandle[origin: MutOrigin](TrivialRegisterPassable):
    """Zero-cost 8-byte `[]`-free forwarding view over a guarded `OwnedReadHalf` (`11.4`).
    """

    var _ptr: MutPointer[OwnedReadHalf, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[OwnedReadHalf, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] OwnedReadHalf:
        return self._ptr[]

    @inline(.always)
    def fd(self) -> Int32:
        return self._ptr[].fd

    @inline(.always)
    def local_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        return self._ptr[].local_addr(io)

    @inline(.always)
    def peer_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        return self._ptr[].peer_addr(io)

    @inline(.always)
    def shutdown_read[I: Io](self, mut io: I) raises IoError:
        self._ptr[].shutdown_read(io)

    @inline(.always)
    def recv_stream(self, bgid: UInt16 = 0) -> RecvStream:
        return self._ptr[].recv_stream(bgid)

    @inline(.always)
    def read[
        I: Io
    ](self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        return self._ptr[].read(io, buf)

    @inline(.always)
    def read_with[
        I: Io
    ](
        self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ptr[].read_with(io, buf, timeout, stop_token)

    @inline(.always)
    def recv[
        I: Io
    ](
        self, mut io: I, buf: MutPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        return self._ptr[].recv(io, buf, length)

    @inline(.always)
    def recv[
        I: Io
    ](self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        return self._ptr[].recv(io, buf)

    @inline(.always)
    def recv_exact[
        I: Io
    ](self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError:
        self._ptr[].recv_exact(io, buf)

    @inline(.always)
    def recv_timeout[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], timeout: Duration
    ) raises IoError -> Int:
        return self._ptr[].recv_timeout(io, buf, timeout)

    @inline(.always)
    def recv_timeout[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], timeout_ns: UInt64
    ) raises IoError -> Int:
        return self._ptr[].recv_timeout(io, buf, timeout_ns)

    @inline(.always)
    def recv_until[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], deadline: Deadline
    ) raises IoError -> Int:
        return self._ptr[].recv_until(io, buf, deadline)

    @inline(.always)
    def recv_exact_until[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], deadline: Deadline
    ) raises IoError:
        self._ptr[].recv_exact_until(io, buf, deadline)

    @inline(.always)
    def recv_stoppable[
        I: Io
    ](
        self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self._ptr[].recv_stoppable(io, buf, length, stop_token)

    @inline(.always)
    def recv_stoppable[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], stop_token: StopToken
    ) raises IoError -> Int:
        return self._ptr[].recv_stoppable(io, buf, stop_token)

    @inline(.always)
    def readv[
        I: Io
    ](self, mut io: I, iovs: Span[mut=True, iovec, _]) raises IoError -> Int:
        return self._ptr[].readv(io, iovs)

    @inline(.always)
    def recv_vectored[
        I: Io, buf_origin: MutOrigin
    ](
        self, mut io: I, bufs: Span[Span[mut=True, UInt8, buf_origin], _]
    ) raises IoError -> Int:
        return self._ptr[].recv_vectored(io, bufs)


struct WriteHalfHandle[origin: MutOrigin](TrivialRegisterPassable):
    """Zero-cost 8-byte `[]`-free forwarding view over a guarded `OwnedWriteHalf` (`11.4`).
    """

    var _ptr: MutPointer[OwnedWriteHalf, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[OwnedWriteHalf, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] OwnedWriteHalf:
        return self._ptr[]

    @inline(.always)
    def fd(self) -> Int32:
        return self._ptr[].fd

    @inline(.always)
    def local_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        return self._ptr[].local_addr(io)

    @inline(.always)
    def peer_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        return self._ptr[].peer_addr(io)

    @inline(.always)
    def write[
        I: Io
    ](self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return self._ptr[].write(io, data)

    @inline(.always)
    def write_with[
        I: Io
    ](
        self,
        mut io: I,
        data: Span[UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ptr[].write_with(io, data, timeout, stop_token)

    @inline(.always)
    def write_all_with[
        I: Io
    ](
        self,
        mut io: I,
        data: Span[UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ptr[].write_all_with(io, data, timeout, stop_token)

    @inline(.always)
    def write_vectored[
        I: Io
    ](self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        return self._ptr[].write_vectored(io, iovs)

    @inline(.always)
    def write_chain[
        I: Io
    ](self, mut io: I, mut chain: BufChain) raises IoError -> Int:
        return self._ptr[].write_chain(io, chain)

    @inline(.always)
    def write_chain_with[
        I: Io
    ](
        self,
        mut io: I,
        mut chain: BufChain,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ptr[].write_chain_with(io, chain, timeout, stop_token)

    @inline(.always)
    def flush[I: Io](self, mut io: I) raises IoError:
        self._ptr[].flush(io)

    @inline(.always)
    def shutdown_write[I: Io](self, mut io: I) raises IoError:
        self._ptr[].shutdown_write(io)

    @inline(.always)
    def shutdown[
        I: Io
    ](self, mut io: I, how: Int32 = Int32(SHUT_WR)) raises IoError:
        self._ptr[].shutdown(io, how)

    @inline(.always)
    def send[
        I: Io
    ](
        self, mut io: I, buf: ImmPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        return self._ptr[].send(io, buf, length)

    @inline(.always)
    def send[
        I: Io
    ](self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return self._ptr[].send(io, data)

    @inline(.always)
    def send[I: Io](self, mut io: I, data: StringSpan) raises IoError -> Int:
        return self._ptr[].send(io, data)

    @inline(.always)
    def send_all[
        I: Io
    ](
        self, mut io: I, buf: ImmPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        return self._ptr[].send_all(io, buf, length)

    @inline(.always)
    def send_all[
        I: Io
    ](self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return self._ptr[].send_all(io, data)

    @inline(.always)
    def send_all[
        I: Io
    ](self, mut io: I, data: StringSpan) raises IoError -> Int:
        return self._ptr[].send_all(io, data)

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self._ptr[].send_stoppable(io, buf, length, stop_token)

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], stop_token: StopToken
    ) raises IoError -> Int:
        return self._ptr[].send_stoppable(io, data, stop_token)

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        self, mut io: I, data: StringSpan, stop_token: StopToken
    ) raises IoError -> Int:
        return self._ptr[].send_stoppable(io, data, stop_token)

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self._ptr[].send_all_stoppable(io, buf, length, stop_token)

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], stop_token: StopToken
    ) raises IoError -> Int:
        return self._ptr[].send_all_stoppable(io, data, stop_token)

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        self, mut io: I, data: StringSpan, stop_token: StopToken
    ) raises IoError -> Int:
        return self._ptr[].send_all_stoppable(io, data, stop_token)

    @inline(.always)
    def send_timeout[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], timeout: Duration
    ) raises IoError -> Int:
        return self._ptr[].send_timeout(io, data, timeout)

    @inline(.always)
    def send_timeout[
        I: Io
    ](
        self, mut io: I, data: StringSpan, timeout: Duration
    ) raises IoError -> Int:
        return self._ptr[].send_timeout(io, data, timeout)

    @inline(.always)
    def send_all_timeout[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], timeout: Duration
    ) raises IoError -> Int:
        return self._ptr[].send_all_timeout(io, data, timeout)

    @inline(.always)
    def send_until[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], deadline: Deadline
    ) raises IoError -> Int:
        return self._ptr[].send_until(io, data, deadline)

    @inline(.always)
    def send_all_until[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], deadline: Deadline
    ) raises IoError -> Int:
        return self._ptr[].send_all_until(io, data, deadline)

    @inline(.always)
    def send_all_until[
        I: Io
    ](
        self, mut io: I, data: StringSpan, deadline: Deadline
    ) raises IoError -> Int:
        return self._ptr[].send_all_until(io, data, deadline)

    @inline(.always)
    def writev[
        I: Io
    ](self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        return self._ptr[].writev(io, iovs)

    @inline(.always)
    def writev_all[
        I: Io
    ](self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        return self._ptr[].writev_all(io, iovs)

    @inline(.always)
    def send_vectored[
        I: Io, buf_origin: Origin
    ](
        self, mut io: I, bufs: Span[Span[UInt8, buf_origin], _]
    ) raises IoError -> Int:
        return self._ptr[].send_vectored(io, bufs)

    @inline(.always)
    def send_vectored_all[
        I: Io, buf_origin: Origin
    ](
        self, mut io: I, bufs: Span[Span[UInt8, buf_origin], _]
    ) raises IoError -> Int:
        return self._ptr[].send_vectored_all(io, bufs)

    @inline(.always)
    def send_lease[
        I: Io
    ](self, mut io: I, var lease: BufLease) raises IoError -> Int:
        return self._ptr[].send_lease(io, lease^)

    @inline(.always)
    def send_lease_all[
        I: Io
    ](self, mut io: I, var lease: BufLease) raises IoError -> Int:
        return self._ptr[].send_lease_all(io, lease^)


struct ClosingReadHalf[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingReadHalf must be consumed via `with rd^.closing(io) as r:` or"
        " `.close()`"
    ),
    Movable,
):
    var half: OwnedReadHalf
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var half: OwnedReadHalf,
        ref[Self.io_origin] io: Self.I,
    ):
        self.half = half^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> ReadHalfHandle[origin_of(self.half)] __accesses(none Self.io_origin):
        return ReadHalfHandle[origin_of(self.half)](Pointer(to=self.half))

    @inline(.always)
    def __exit__(deinit self):
        try:
            self.half^.close(self._io[])
        except:
            pass

    @inline(.always)
    def close(deinit self) raises IoError:
        self.half^.close(self._io[])


struct ClosingWriteHalf[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingWriteHalf must be consumed via `with wr^.closing(io) as w:` or"
        " `.close()`"
    ),
    Movable,
):
    var half: OwnedWriteHalf
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var half: OwnedWriteHalf,
        ref[Self.io_origin] io: Self.I,
    ):
        self.half = half^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> WriteHalfHandle[origin_of(self.half)] __accesses(none Self.io_origin):
        return WriteHalfHandle[origin_of(self.half)](Pointer(to=self.half))

    @inline(.always)
    def __exit__(deinit self):
        try:
            self.half^.close(self._io[])
        except:
            pass

    @inline(.always)
    def close(deinit self) raises IoError:
        self.half^.close(self._io[])


# ===-----------------------------------------------------------------------===#
# `[]`-Free Forwarding Views (`StreamHandle`, `ListenerHandle`) & Linear
# `ClosingTcpStream` / `ClosingTcpListener` (`11.4`)
# ===-----------------------------------------------------------------------===#


struct StreamHandle[origin: MutOrigin](TrivialRegisterPassable):
    """Zero-cost 8-byte `[]`-free forwarding view over a guarded `TcpStream` (`11.4`).

    Supports both `stream.send_all(io, ...)` (zero `[]` derefs!) and legacy
    `stream[].send_all(io, ...)` via `__getitem__` with identical register ABI.
    """

    var _ptr: MutPointer[TcpStream, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[TcpStream, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] TcpStream:
        return self._ptr[]

    @inline(.always)
    def fd(self) -> Int32:
        return self._ptr[].fd

    @inline(.always)
    def local_addr(self) raises IoError -> SockAddr:
        return self._ptr[].local_addr()

    @inline(.always)
    def local_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        return self._ptr[].local_addr(io)

    @inline(.always)
    def peer_addr(self) raises IoError -> SockAddr:
        return self._ptr[].peer_addr()

    @inline(.always)
    def peer_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        return self._ptr[].peer_addr(io)

    @inline(.always)
    def set_keepalive(
        self,
        enabled: Bool,
        idle_secs: Int32 = 0,
        interval_secs: Int32 = 0,
        count: Int32 = 0,
    ) raises IoError:
        self._ptr[].set_keepalive(enabled, idle_secs, interval_secs, count)

    @inline(.always)
    def set_nodelay(self, enabled: Bool) raises IoError:
        self._ptr[].set_nodelay(enabled)

    @inline(.always)
    def shutdown[
        I: Io
    ](self, mut io: I, how: Int32 = Int32(SHUT_WR)) raises IoError:
        self._ptr[].shutdown(io, how)

    @inline(.always)
    def shutdown_write[I: Io](self, mut io: I) raises IoError:
        self._ptr[].shutdown_write(io)

    @inline(.always)
    def shutdown_read[I: Io](self, mut io: I) raises IoError:
        self._ptr[].shutdown_read(io)

    @inline(.always)
    def recv_stream(self, bgid: UInt16 = 0) -> RecvStream:
        return self._ptr[].recv_stream(bgid)

    @inline(.always)
    def recv_stream[I: Io](self, mut io: I, bgid: UInt16 = 0) -> RecvStream:
        return self._ptr[].recv_stream(io, bgid)

    @inline(.always)
    def read[
        I: Io
    ](self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        return self._ptr[].read(io, buf)

    @inline(.always)
    def read_with[
        I: Io
    ](
        self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ptr[].read_with(io, buf, timeout, stop_token)

    @inline(.always)
    def write[
        I: Io
    ](self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return self._ptr[].write(io, data)

    @inline(.always)
    def write_with[
        I: Io
    ](
        self,
        mut io: I,
        data: Span[UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ptr[].write_with(io, data, timeout, stop_token)

    @inline(.always)
    def write_all_with[
        I: Io
    ](
        self,
        mut io: I,
        data: Span[UInt8, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ptr[].write_all_with(io, data, timeout, stop_token)

    @inline(.always)
    def write_vectored[
        I: Io
    ](self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        return self._ptr[].write_vectored(io, iovs)

    @inline(.always)
    def write_chain[
        I: Io
    ](self, mut io: I, mut chain: BufChain) raises IoError -> Int:
        return self._ptr[].write_chain(io, chain)

    @inline(.always)
    def write_chain_with[
        I: Io
    ](
        self,
        mut io: I,
        mut chain: BufChain,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ptr[].write_chain_with(io, chain, timeout, stop_token)

    @inline(.always)
    def flush[I: Io](self, mut io: I) raises IoError:
        self._ptr[].flush(io)

    @inline(.always)
    def recv[
        I: Io
    ](
        self, mut io: I, buf: MutPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        return self._ptr[].recv(io, buf, length)

    @inline(.always)
    def recv[
        I: Io
    ](self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        return self._ptr[].recv(io, buf)

    @inline(.always)
    def recv_exact[
        I: Io
    ](self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError:
        self._ptr[].recv_exact(io, buf)

    @inline(.always)
    def recv_timeout[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], timeout: Duration
    ) raises IoError -> Int:
        return self._ptr[].recv_timeout(io, buf, timeout)

    @inline(.always)
    def recv_until[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], deadline: Deadline
    ) raises IoError -> Int:
        return self._ptr[].recv_until(io, buf, deadline)

    @inline(.always)
    def recv_exact_until[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], deadline: Deadline
    ) raises IoError:
        self._ptr[].recv_exact_until(io, buf, deadline)

    @inline(.always)
    def recv_stoppable[
        I: Io
    ](
        self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self._ptr[].recv_stoppable(io, buf, length, stop_token)

    @inline(.always)
    def recv_stoppable[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], stop_token: StopToken
    ) raises IoError -> Int:
        return self._ptr[].recv_stoppable(io, buf, stop_token)

    @inline(.always)
    def readv[
        I: Io
    ](self, mut io: I, iovs: Span[mut=True, iovec, _]) raises IoError -> Int:
        return self._ptr[].readv(io, iovs)

    @inline(.always)
    def recv_vectored[
        I: Io, buf_origin: MutOrigin
    ](
        self, mut io: I, bufs: Span[Span[mut=True, UInt8, buf_origin], _]
    ) raises IoError -> Int:
        return self._ptr[].recv_vectored(io, bufs)

    @inline(.always)
    def send[
        I: Io
    ](
        self, mut io: I, buf: ImmPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        return self._ptr[].send(io, buf, length)

    @inline(.always)
    def send[
        I: Io
    ](self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return self._ptr[].send(io, data)

    @inline(.always)
    def send[I: Io](self, mut io: I, data: StringSpan) raises IoError -> Int:
        return self._ptr[].send(io, data)

    @inline(.always)
    def send_all[
        I: Io
    ](
        self, mut io: I, buf: ImmPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        return self._ptr[].send_all(io, buf, length)

    @inline(.always)
    def send_all[
        I: Io
    ](self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return self._ptr[].send_all(io, data)

    @inline(.always)
    def send_all[
        I: Io
    ](self, mut io: I, data: StringSpan) raises IoError -> Int:
        return self._ptr[].send_all(io, data)

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self._ptr[].send_stoppable(io, buf, length, stop_token)

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], stop_token: StopToken
    ) raises IoError -> Int:
        return self._ptr[].send_stoppable(io, data, stop_token)

    @inline(.always)
    def send_stoppable[
        I: Io
    ](
        self, mut io: I, data: StringSpan, stop_token: StopToken
    ) raises IoError -> Int:
        return self._ptr[].send_stoppable(io, data, stop_token)

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self._ptr[].send_all_stoppable(io, buf, length, stop_token)

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], stop_token: StopToken
    ) raises IoError -> Int:
        return self._ptr[].send_all_stoppable(io, data, stop_token)

    @inline(.always)
    def send_all_stoppable[
        I: Io
    ](
        self, mut io: I, data: StringSpan, stop_token: StopToken
    ) raises IoError -> Int:
        return self._ptr[].send_all_stoppable(io, data, stop_token)

    @inline(.always)
    def send_timeout[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], timeout: Duration
    ) raises IoError -> Int:
        return self._ptr[].send_timeout(io, data, timeout)

    @inline(.always)
    def send_timeout[
        I: Io
    ](
        self, mut io: I, data: StringSpan, timeout: Duration
    ) raises IoError -> Int:
        return self._ptr[].send_timeout(io, data, timeout)

    @inline(.always)
    def send_all_timeout[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], timeout: Duration
    ) raises IoError -> Int:
        return self._ptr[].send_all_timeout(io, data, timeout)

    @inline(.always)
    def send_until[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], deadline: Deadline
    ) raises IoError -> Int:
        return self._ptr[].send_until(io, data, deadline)

    @inline(.always)
    def send_all_until[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], deadline: Deadline
    ) raises IoError -> Int:
        return self._ptr[].send_all_until(io, data, deadline)

    @inline(.always)
    def send_all_until[
        I: Io
    ](
        self, mut io: I, data: StringSpan, deadline: Deadline
    ) raises IoError -> Int:
        return self._ptr[].send_all_until(io, data, deadline)

    @inline(.always)
    def writev[
        I: Io
    ](self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        return self._ptr[].writev(io, iovs)

    @inline(.always)
    def writev_all[
        I: Io
    ](self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        return self._ptr[].writev_all(io, iovs)

    @inline(.always)
    def send_vectored[
        I: Io, buf_origin: Origin
    ](
        self, mut io: I, bufs: Span[Span[UInt8, buf_origin], _]
    ) raises IoError -> Int:
        return self._ptr[].send_vectored(io, bufs)

    @inline(.always)
    def send_vectored_all[
        I: Io, buf_origin: Origin
    ](
        self, mut io: I, bufs: Span[Span[UInt8, buf_origin], _]
    ) raises IoError -> Int:
        return self._ptr[].send_vectored_all(io, bufs)

    @inline(.always)
    def send_lease[
        I: Io
    ](self, mut io: I, var lease: BufLease) raises IoError -> Int:
        return self._ptr[].send_lease(io, lease^)

    @inline(.always)
    def send_lease_all[
        I: Io
    ](self, mut io: I, var lease: BufLease) raises IoError -> Int:
        return self._ptr[].send_lease_all(io, lease^)


struct ListenerHandle[origin: MutOrigin](TrivialRegisterPassable):
    """Zero-cost 8-byte `[]`-free forwarding view over a guarded `TcpListener` (`11.4`).
    """

    var _ptr: MutPointer[TcpListener, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[TcpListener, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] TcpListener:
        return self._ptr[]

    @inline(.always)
    def fd(self) -> Int32:
        return self._ptr[].fd

    @inline(.always)
    def local_addr(self) raises IoError -> SockAddr:
        return self._ptr[].local_addr()

    @inline(.always)
    def accept[I: Io](self, mut io: I) raises IoError -> TcpStream:
        return self._ptr[].accept(io)

    @inline(.always)
    def accept_stoppable[
        I: Io
    ](self, mut io: I, stop_token: StopToken) raises IoError -> TcpStream:
        return self._ptr[].accept_stoppable(io, stop_token)

    @inline(.always)
    def accept_resilient[
        I: Io
    ](
        self,
        mut io: I,
        mut reserve_fd: ReserveFd,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> TcpStream:
        return self._ptr[].accept_resilient(io, reserve_fd, stop_token)

    @inline(.always)
    def accept_resilient[
        I: Io
    ](
        self,
        mut io: I,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> TcpStream:
        return self._ptr[].accept_resilient(io, stop_token)


struct ClosingStream[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingStream / ClosingTcpStream must be consumed via a `with`"
        " statement (e.g. `with conn^.closing(io) as stream:`) or explicit"
        " `.close()` so the socket FD is never leaked"
    ),
    Movable,
):
    """Linear (`not Deinitable`), origin-tracked TCP stream guard & handle (`11.4`).
    """

    var stream: TcpStream
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var stream: TcpStream,
        ref[Self.io_origin] io: Self.I,
    ):
        var s = TcpStream(stream.fd)
        s._closed = stream._closed
        self.stream = s^
        self._io = Pointer(to=io)

    @staticmethod
    @inline(.always)
    def connect(
        ref[Self.io_origin] io: Self.I, addr: SockAddr
    ) raises IoError -> Self:
        """Connects directly into a linear `not Deinitable` `ClosingTcpStream`.
        """
        var s = TcpStream.connect(io, addr)
        return Self(s^, io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> StreamHandle[origin_of(self.stream)] __accesses(none Self.io_origin):
        return StreamHandle[origin_of(self.stream)](Pointer(to=self.stream))

    @inline(.always)
    def __exit__(deinit self):
        if not self.stream._closed:
            var fd = self.stream.fd
            try:
                self._io[].io_close(fd)
            except:
                pass

    @inline(.always)
    def close(deinit self) raises IoError:
        """Explicitly consumes and closes this linear stream handle."""
        if not self.stream._closed:
            var fd = self.stream.fd
            self._io[].io_close(fd)


comptime ClosingTcpStream = ClosingStream


struct ClosingListener[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingListener / ClosingTcpListener must be consumed via a `with`"
        " statement (e.g. `with listener^.closing(io) as l:`) or explicit"
        " `.close()` so the listener FD is never leaked"
    ),
    Movable,
):
    """Linear (`not Deinitable`), origin-tracked TCP listener guard & handle (`11.4`).
    """

    var listener: TcpListener
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var listener: TcpListener,
        ref[Self.io_origin] io: Self.I,
    ):
        var l = TcpListener(listener.fd, listener.addr)
        l._closed = listener._closed
        self.listener = l^
        self._io = Pointer(to=io)

    @staticmethod
    @inline(.always)
    def bind(
        ref[Self.io_origin] io: Self.I,
        addr: SockAddr,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
    ) raises IoError -> Self:
        """Binds directly into a linear `not Deinitable` `ClosingTcpListener`.
        """
        var l = TcpListener.bind(io, addr, reuse_port, backlog)
        return Self(l^, io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> ListenerHandle[origin_of(self.listener)] __accesses(
        none Self.io_origin
    ):
        return ListenerHandle[origin_of(self.listener)](
            Pointer(to=self.listener)
        )

    @inline(.always)
    def __exit__(deinit self):
        if not self.listener._closed:
            var fd = self.listener.fd
            try:
                self._io[].io_close(fd)
            except:
                pass

    @inline(.always)
    def close(deinit self) raises IoError:
        """Explicitly consumes and closes this linear listener handle."""
        if not self.listener._closed:
            var fd = self.listener.fd
            self._io[].io_close(fd)


comptime ClosingTcpListener = ClosingListener


struct ScopedIoLease[io_origin: MutOrigin, //, I: Io](Deinitable, Movable):
    """`Deinitable`, origin-tracked `with` guard recycling a `BufLease` via `io: I`.

    Designed for `Optional[ScopedIoLease[...]]` returned by `RecvStream.next_scoped(io)`,
    enabling `while case .some(var chunk) = rstream.next_scoped(io): with chunk^ as data:`
    with automatic buffer recycling on normal exit, `break`, `return`, or `raise`.
    """

    var _lease: MaybeUninit[BufLease]
    var _io: MutPointer[Self.I, Self.io_origin]
    var _active: Bool

    @inline(.always)
    def __init__(
        out self,
        var lease: BufLease,
        ref[Self.io_origin] io: Self.I,
    ):
        self._lease = MaybeUninit[BufLease](lease^)
        self._io = Pointer(to=io)
        self._active = True

    @inline(.always)
    def __init__(
        out self, *, deinit move: Self
    ) __accesses(none Self.io_origin):
        self._lease = MaybeUninit[BufLease]()
        self._io = move._io
        self._active = move._active
        if move._active:
            self._lease.unsafe_write(
                move._lease.unsafe_ptr().unsafe_take_pointee()
            )
        forget_deinit(move._lease^)

    @inline(.always)
    def as_span(
        ref self,
    ) -> Span[UInt8, origin_of(self)] __accesses(none Self.io_origin):
        if not self._active:
            return Span[UInt8, origin_of(self)]()
        return Span[UInt8, origin_of(self)](
            unsafe_ptr=self._lease.unsafe_ptr()[]
            .ptr.unsafe_mut_cast[origin_of(self).mut]()
            .unsafe_origin_cast[origin_of(self)](),
            length=self._lease.unsafe_ptr()[].len,
        )

    @inline(.always)
    def __enter__(
        ref self,
    ) -> Span[UInt8, origin_of(self)] __accesses(none Self.io_origin):
        return self.as_span()

    @inline(.always)
    def __exit__(mut self):
        if self._active:
            self._active = False
            var lease = self._lease.unsafe_ptr().unsafe_take_pointee()
            lease^.release(self._io[])

    @inline(.always)
    def __deinit__(deinit self):
        if self._active:
            var lease = self._lease.unsafe_ptr().unsafe_take_pointee()
            lease^.release(self._io[])
        forget_deinit(self._lease^)


struct RecvStream(Movable):
    """Buffered zero-copy `BufLease` stream over a connected `TcpStream`.

    Supports idle timeouts (`with_idle_timeout` / `*_timeout`), cooperative
    cancellation (`with_stop_token` / `*_stoppable` / `cancel()`), and
    non-blocking drain on `cancel_and_drain(io)` (`2.8`).
    """

    var fd: Int32
    var bgid: UInt16
    var _eof: Bool
    var _canceled: Bool
    var _idle_timeout_ns: UInt64
    var _stop_token: StopToken

    def __init__(out self, fd: Int32, bgid: UInt16 = 0):
        self.fd = fd
        self.bgid = bgid
        self._eof = False
        self._canceled = False
        self._idle_timeout_ns = 0
        self._stop_token = StopToken()

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self.bgid = move.bgid
        self._eof = move._eof
        self._canceled = move._canceled
        self._idle_timeout_ns = move._idle_timeout_ns
        self._stop_token = move._stop_token^

    @inline(.always)
    def with_idle_timeout(var self, timeout: Duration) -> Self:
        """Sets a per-chunk idle deadline enforced on `next_or_eof` / `next_scoped` (`2.8`).
        """
        self._idle_timeout_ns = timeout.as_ns()
        return self^

    @inline(.always)
    def with_idle_timeout_ns(var self, timeout_ns: UInt64) -> Self:
        self._idle_timeout_ns = timeout_ns
        return self^

    @inline(.always)
    def with_stop_token(var self, stop_token: StopToken) -> Self:
        """Attaches a cooperative `StopToken` enforced on `next_or_eof` / `next_scoped` (`2.8`).
        """
        self._stop_token = stop_token.copy()
        return self^

    @inline(.always)
    def is_eof(self) -> Bool:
        return self._eof

    @inline(.always)
    def is_canceled(self) -> Bool:
        return self._canceled

    @inline(.always)
    def cancel(mut self):
        """Marks this stream canceled so subsequent reads terminate immediately.
        """
        self._canceled = True
        self._eof = True

    @inline(.always)
    def _read_next_raw[
        I: Io
    ](
        mut self,
        mut io: I,
        timeout_ns: UInt64,
        stop_token: StopToken,
    ) raises IoError -> BufLease:
        var has_stop = stop_token.stop_possible()
        if timeout_ns > 0 and has_stop:
            return io.io_recv_buffered_timeout_stoppable(
                self.fd, self.bgid, timeout_ns, stop_token
            )
        if timeout_ns > 0:
            return io.io_recv_buffered_timeout(self.fd, self.bgid, timeout_ns)
        if has_stop:
            return io.io_recv_buffered_stoppable(self.fd, self.bgid, stop_token)
        return io.io_recv_buffered(self.fd, self.bgid)

    @deprecated(
        "use next_scoped(io) for `while case .some(var chunk)` loops or"
        " next_or_eof(io) for direct linear BufLease"
    )
    def next[I: Io](mut self, mut io: I) raises IoError -> Optional[BufLease]:
        if self._eof or self._canceled:
            return None
        try:
            var tok = self._stop_token.copy()
            var lease = self._read_next_raw(io, self._idle_timeout_ns, tok)
            return Optional(lease^)
        except err:
            if err == IoError.EOF:
                self._eof = True
                return None
            if err == IoError.CANCELED or err == IoError.STOPPED:
                self._canceled = True
                self._eof = True
                return None
            raise err

    @inline(.always)
    def next_or_eof[I: Io](mut self, mut io: I) raises IoError -> BufLease:
        """Receives the next `BufLease` directly, raising `IoError.EOF` at end-of-stream.
        """
        var tok = self._stop_token.copy()
        return self.next_or_eof_timeout_stoppable(
            io, self._idle_timeout_ns, tok
        )

    @inline(.always)
    def next_or_eof_timeout[
        I: Io
    ](mut self, mut io: I, timeout: Duration) raises IoError -> BufLease:
        """Receives the next `BufLease` or raises `IoError.TIMED_OUT` after `timeout` (`2.8`).
        """
        var tok = self._stop_token.copy()
        return self.next_or_eof_timeout_stoppable(io, timeout.as_ns(), tok)

    @inline(.always)
    def next_or_eof_timeout[
        I: Io
    ](mut self, mut io: I, timeout_ns: UInt64) raises IoError -> BufLease:
        var tok = self._stop_token.copy()
        return self.next_or_eof_timeout_stoppable(io, timeout_ns, tok)

    @inline(.always)
    def next_or_eof_stoppable[
        I: Io
    ](mut self, mut io: I, stop_token: StopToken) raises IoError -> BufLease:
        """Receives the next `BufLease`, stopping cooperatively when `stop_token` triggers (`2.8`).
        """
        return self.next_or_eof_timeout_stoppable(
            io, self._idle_timeout_ns, stop_token
        )

    def next_or_eof_timeout_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        timeout_ns: UInt64,
        stop_token: StopToken,
    ) raises IoError -> BufLease:
        """Receives the next `BufLease` with both an idle deadline and `StopToken` (`2.8`).
        """
        if self._canceled:
            raise IoError.STOPPED if stop_token.stop_possible() else IoError.EOF
        if self._eof:
            raise IoError.EOF
        try:
            return self._read_next_raw(io, timeout_ns, stop_token)
        except err:
            if err == IoError.EOF:
                self._eof = True
                raise IoError.EOF
            if err == IoError.STOPPED:
                self._canceled = True
                raise IoError.STOPPED
            if err == IoError.CANCELED:
                self._canceled = True
                self._eof = True
                raise IoError.EOF
            raise err

    @inline(.always)
    def next_or_eof_timeout_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        timeout: Duration,
        stop_token: StopToken,
    ) raises IoError -> BufLease:
        return self.next_or_eof_timeout_stoppable(
            io, timeout.as_ns(), stop_token
        )

    @inline(.always)
    def next_scoped[
        io_origin: MutOrigin, //, I: Io
    ](mut self, ref[io_origin] io: I) raises IoError -> Optional[
        ScopedIoLease[io_origin=io_origin, I=I]
    ]:
        """Returns a `Deinitable` `Optional[ScopedIoLease]` for zero-leak `with` loops.
        """
        var tok = self._stop_token.copy()
        return self.next_scoped_timeout_stoppable(
            io, self._idle_timeout_ns, tok
        )

    @inline(.always)
    def next_scoped_timeout[
        io_origin: MutOrigin, //, I: Io
    ](
        mut self, ref[io_origin] io: I, timeout: Duration
    ) raises IoError -> Optional[ScopedIoLease[io_origin=io_origin, I=I]]:
        """Scoped buffered read with idle `Duration` deadline (`2.8`)."""
        var tok = self._stop_token.copy()
        return self.next_scoped_timeout_stoppable(io, timeout.as_ns(), tok)

    @inline(.always)
    def next_scoped_timeout[
        io_origin: MutOrigin, //, I: Io
    ](
        mut self, ref[io_origin] io: I, timeout_ns: UInt64
    ) raises IoError -> Optional[ScopedIoLease[io_origin=io_origin, I=I]]:
        var tok = self._stop_token.copy()
        return self.next_scoped_timeout_stoppable(io, timeout_ns, tok)

    @inline(.always)
    def next_scoped_stoppable[
        io_origin: MutOrigin, //, I: Io
    ](
        mut self, ref[io_origin] io: I, stop_token: StopToken
    ) raises IoError -> Optional[ScopedIoLease[io_origin=io_origin, I=I]]:
        """Scoped buffered read with cooperative `StopToken` (`2.8`)."""
        return self.next_scoped_timeout_stoppable(
            io, self._idle_timeout_ns, stop_token
        )

    def next_scoped_timeout_stoppable[
        io_origin: MutOrigin, //, I: Io
    ](
        mut self,
        ref[io_origin] io: I,
        timeout_ns: UInt64,
        stop_token: StopToken,
    ) raises IoError -> Optional[ScopedIoLease[io_origin=io_origin, I=I]]:
        """Scoped buffered read with both idle deadline and `StopToken` (`2.8`).
        """
        if self._eof or self._canceled:
            return None
        try:
            var lease = self._read_next_raw(io, timeout_ns, stop_token)
            return Optional(ScopedIoLease[io_origin=io_origin, I=I](lease^, io))
        except err:
            if err == IoError.EOF:
                self._eof = True
                return None
            if err == IoError.STOPPED:
                self._canceled = True
                raise IoError.STOPPED
            if err == IoError.CANCELED:
                self._canceled = True
                self._eof = True
                return None
            raise err

    @inline(.always)
    def next_scoped_timeout_stoppable[
        io_origin: MutOrigin, //, I: Io
    ](
        mut self,
        ref[io_origin] io: I,
        timeout: Duration,
        stop_token: StopToken,
    ) raises IoError -> Optional[ScopedIoLease[io_origin=io_origin, I=I]]:
        return self.next_scoped_timeout_stoppable(
            io, timeout.as_ns(), stop_token
        )

    def cancel_and_drain[
        I: Io
    ](deinit self, mut io: I, shutdown_read: Bool = False):
        """Marks stream canceled and non-blockingly drains already-queued unread socket bytes (`2.8`).
        """
        var was_eof = self._eof or self._canceled
        if not was_eof:
            comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
                if not io.io_is_simulated():
                    var scratch = Array[UInt8, 1024](fill=UInt8(0))
                    var sp = scratch.unsafe_ptr().unsafe_bitcast[NoneType]()
                    var raw_fd = c_int(self.fd)
                    # Bounded non-blocking drain (up to 16 KiB) so closing the
                    # socket after early abort avoids unnecessary TCP RSTs.
                    for _ in range(16):
                        var n = sys_recv(raw_fd, sp, 1024, MSG_DONTWAIT)
                        if n <= 0:
                            break
                    deinit(scratch^)
        if shutdown_read:
            try:
                io.io_shutdown(self.fd, Int32(SHUT_RD))
            except:
                pass
