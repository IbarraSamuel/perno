"""OS-divergent BSD/POSIX socket ABI structs, constants, and syscall wrappers."""

from std.collections import Array
from std.ffi import c_int, c_size_t, c_ssize_t, c_uint, external_call
from std.memory import (
    ImmOpaquePointer,
    MutOpaquePointer,
    MutPointer,
    OpaquePointer,
)
from std.sys import CompilationTarget, align_of, size_of


# ===-----------------------------------------------------------------------===#
# Address families, socket types, protocols, and flags
# ===-----------------------------------------------------------------------===#

comptime AF_UNIX: c_int = 1
comptime AF_INET: c_int = 2
comptime AF_INET6: c_int = 30 if CompilationTarget.is_macos() else 10

comptime SOCK_STREAM: c_int = 1
comptime SOCK_DGRAM: c_int = 2
comptime SOCK_NONBLOCK_LINUX: c_int = 0x800
comptime SOCK_CLOEXEC_LINUX: c_int = 0x80000

comptime IPPROTO_IP: c_int = 0
comptime IPPROTO_TCP: c_int = 6
comptime IPPROTO_UDP: c_int = 17

comptime SOL_SOCKET: c_int = 0xFFFF if CompilationTarget.is_macos() else 1
comptime SO_REUSEADDR: c_int = 0x0004 if CompilationTarget.is_macos() else 2
comptime SO_REUSEPORT: c_int = 0x0200 if CompilationTarget.is_macos() else 15
comptime SO_ERROR: c_int = 0x1007 if CompilationTarget.is_macos() else 4
comptime SO_NOSIGPIPE: c_int = 0x1022 if CompilationTarget.is_macos() else 0
comptime SO_KEEPALIVE: c_int = 0x0008 if CompilationTarget.is_macos() else 9

comptime TCP_NODELAY: c_int = 1

comptime MSG_DONTWAIT: c_int = 0x80 if CompilationTarget.is_macos() else 0x40
comptime MSG_NOSIGNAL: c_int = 0x80000 if CompilationTarget.is_macos() else 0x4000

comptime F_GETFL: c_int = 3
comptime F_SETFL: c_int = 4
comptime F_FULLFSYNC: c_int = 51 if CompilationTarget.is_macos() else 0

comptime O_RDONLY: c_int = 0
comptime O_WRONLY: c_int = 1
comptime O_RDWR: c_int = 2
comptime O_NONBLOCK: c_int = 0x0004 if CompilationTarget.is_macos() else 0x0800
comptime O_CREAT: c_int = 0x0200 if CompilationTarget.is_macos() else 0x0040
comptime O_TRUNC: c_int = 0x0400 if CompilationTarget.is_macos() else 0x0200
comptime O_APPEND: c_int = 0x0008 if CompilationTarget.is_macos() else 0x0400
comptime O_CLOEXEC: c_int = 0x1000000 if CompilationTarget.is_macos() else 0x80000

comptime SHUT_RD: c_int = 0
comptime SHUT_WR: c_int = 1
comptime SHUT_RDWR: c_int = 2


# ===-----------------------------------------------------------------------===#
# Byte-order helpers (little-endian hosts: x86_64 & aarch64)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def htons(val: UInt16) -> UInt16:
    """Converts a 16-bit host integer to network byte order (big-endian)."""
    return ((val & 0x00FF) << 8) | ((val & 0xFF00) >> 8)


@inline(.always)
def ntohs(val: UInt16) -> UInt16:
    """Converts a 16-bit network integer to host byte order."""
    return htons(val)


@inline(.always)
def htonl(val: UInt32) -> UInt32:
    """Converts a 32-bit host integer to network byte order (big-endian)."""
    return (
        ((val & 0x000000FF) << 24)
        | ((val & 0x0000FF00) << 8)
        | ((val & 0x00FF0000) >> 8)
        | ((val & 0xFF000000) >> 24)
    )


@inline(.always)
def ntohl(val: UInt32) -> UInt32:
    """Converts a 32-bit network integer to host byte order."""
    return htonl(val)


# ===-----------------------------------------------------------------------===#
# OS-divergent socket ABI structs
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct in_addr(Defaultable, TrivialRegisterPassable):
    """IPv4 address (`struct in_addr`, 4 bytes, align 4)."""

    var s_addr: UInt32

    def __init__(out self):
        self.s_addr = 0


@fieldwise_init
struct in6_addr(Copyable, Defaultable, Movable):
    """IPv6 address (`struct in6_addr`, 16 bytes)."""

    var s6_addr: Array[UInt8, 16]

    def __init__(out self):
        self.s6_addr = Array[UInt8, 16](fill=0)


@fieldwise_init
struct sockaddr_in_macos(Copyable, Defaultable, Movable):
    """Darwin `struct sockaddr_in` (16 bytes, align 4)."""

    var sin_len: UInt8
    var sin_family: UInt8
    var sin_port: UInt16
    var sin_addr: in_addr
    var sin_zero: Array[UInt8, 8]

    def __init__(out self):
        self.sin_len = 16
        self.sin_family = UInt8(AF_INET)
        self.sin_port = 0
        self.sin_addr = in_addr()
        self.sin_zero = Array[UInt8, 8](fill=0)


@fieldwise_init
struct sockaddr_in_linux(Copyable, Defaultable, Movable):
    """Linux `struct sockaddr_in` (16 bytes, align 4)."""

    var sin_family: UInt16
    var sin_port: UInt16
    var sin_addr: in_addr
    var sin_zero: Array[UInt8, 8]

    def __init__(out self):
        self.sin_family = UInt16(AF_INET)
        self.sin_port = 0
        self.sin_addr = in_addr()
        self.sin_zero = Array[UInt8, 8](fill=0)


comptime sockaddr_in = sockaddr_in_macos if CompilationTarget.is_macos() else sockaddr_in_linux


@fieldwise_init
struct sockaddr_in6_macos(Copyable, Defaultable, Movable):
    """Darwin `struct sockaddr_in6` (28 bytes, align 4)."""

    var sin6_len: UInt8
    var sin6_family: UInt8
    var sin6_port: UInt16
    var sin6_flowinfo: UInt32
    var sin6_addr: in6_addr
    var sin6_scope_id: UInt32

    def __init__(out self):
        self.sin6_len = 28
        self.sin6_family = UInt8(AF_INET6)
        self.sin6_port = 0
        self.sin6_flowinfo = 0
        self.sin6_addr = in6_addr()
        self.sin6_scope_id = 0


@fieldwise_init
struct sockaddr_in6_linux(Copyable, Defaultable, Movable):
    """Linux `struct sockaddr_in6` (28 bytes, align 4)."""

    var sin6_family: UInt16
    var sin6_port: UInt16
    var sin6_flowinfo: UInt32
    var sin6_addr: in6_addr
    var sin6_scope_id: UInt32

    def __init__(out self):
        self.sin6_family = UInt16(AF_INET6)
        self.sin6_port = 0
        self.sin6_flowinfo = 0
        self.sin6_addr = in6_addr()
        self.sin6_scope_id = 0


comptime sockaddr_in6 = sockaddr_in6_macos if CompilationTarget.is_macos() else sockaddr_in6_linux


@fieldwise_init
struct sockaddr_storage_macos(Copyable, Defaultable, Movable):
    """Darwin `struct sockaddr_storage` (128 bytes, align 8)."""

    var ss_len: UInt8
    var ss_family: UInt8
    var _pad1: Array[UInt8, 6]
    var _ss_align: Int64
    var _pad2: Array[UInt8, 112]

    def __init__(out self):
        self.ss_len = 0
        self.ss_family = 0
        self._pad1 = Array[UInt8, 6](fill=0)
        self._ss_align = 0
        self._pad2 = Array[UInt8, 112](fill=0)


@fieldwise_init
struct sockaddr_storage_linux(Copyable, Defaultable, Movable):
    """Linux `struct sockaddr_storage` (128 bytes, align 8)."""

    var ss_family: UInt16
    var _pad1: Array[UInt8, 6]
    var _ss_align: UInt64
    var _pad2: Array[UInt8, 112]

    def __init__(out self):
        self.ss_family = 0
        self._pad1 = Array[UInt8, 6](fill=0)
        self._ss_align = 0
        self._pad2 = Array[UInt8, 112](fill=0)


comptime sockaddr_storage = sockaddr_storage_macos if CompilationTarget.is_macos() else sockaddr_storage_linux


@fieldwise_init
struct iovec(Copyable, Defaultable, Movable):
    """POSIX `struct iovec` (16 bytes, align 8)."""

    var iov_base: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var iov_len: c_size_t

    def __init__(out self):
        self.iov_base = None
        self.iov_len = 0


@fieldwise_init
struct msghdr_macos(Copyable, Defaultable, Movable):
    """Darwin `struct msghdr` (48 bytes, align 8)."""

    var msg_name: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var msg_namelen: c_uint
    var _pad0: c_uint
    var msg_iov: Optional[MutPointer[iovec, MutUntrackedOrigin]]
    var msg_iovlen: c_int
    var _pad1: c_int
    var msg_control: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var msg_controllen: c_uint
    var msg_flags: c_int

    def __init__(out self):
        self.msg_name = None
        self.msg_namelen = 0
        self._pad0 = 0
        self.msg_iov = None
        self.msg_iovlen = 0
        self._pad1 = 0
        self.msg_control = None
        self.msg_controllen = 0
        self.msg_flags = 0


@fieldwise_init
struct msghdr_linux(Copyable, Defaultable, Movable):
    """Linux `struct msghdr` (56 bytes, align 8)."""

    var msg_name: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var msg_namelen: c_uint
    var _pad0: c_uint
    var msg_iov: Optional[MutPointer[iovec, MutUntrackedOrigin]]
    var msg_iovlen: c_size_t
    var msg_control: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var msg_controllen: c_size_t
    var msg_flags: c_int
    var _pad1: c_int

    def __init__(out self):
        self.msg_name = None
        self.msg_namelen = 0
        self._pad0 = 0
        self.msg_iov = None
        self.msg_iovlen = 0
        self.msg_control = None
        self.msg_controllen = 0
        self.msg_flags = 0
        self._pad1 = 0


comptime msghdr = msghdr_macos if CompilationTarget.is_macos() else msghdr_linux


@inline(.always)
def make_sockaddr_in_ipv4(
    addr_host_order: UInt32, port_host_order: UInt16
) -> sockaddr_in:
    """Constructs a platform-native `sockaddr_in` from host-order IPv4 and port.
    """
    comptime if CompilationTarget.is_macos():
        var sa = sockaddr_in_macos()
        sa.sin_port = htons(port_host_order)
        sa.sin_addr = in_addr(htonl(addr_host_order))
        return rebind[sockaddr_in](sa).copy()
    else:
        var sa = sockaddr_in_linux()
        sa.sin_port = htons(port_host_order)
        sa.sin_addr = in_addr(htonl(addr_host_order))
        return rebind[sockaddr_in](sa).copy()


@inline(.always)
def sockaddr_in_port(sa: sockaddr_in) -> UInt16:
    """Extracts host-order TCP/UDP port from a platform-native `sockaddr_in`."""
    comptime if CompilationTarget.is_macos():
        return ntohs(rebind[sockaddr_in_macos](sa).sin_port)
    else:
        return ntohs(rebind[sockaddr_in_linux](sa).sin_port)


# ===-----------------------------------------------------------------------===#
# Guarded POSIX socket & file descriptor syscalls
# ===-----------------------------------------------------------------------===#


@inline(.always)
def socket(domain: c_int, sock_type: c_int, protocol: c_int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["socket", c_int](domain, sock_type, protocol)
    else:
        return -1


@inline(.always)
def bind(fd: c_int, addr: ImmOpaquePointer[_], addrlen: c_uint) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["bind", c_int](fd, addr, addrlen)
    else:
        return -1


@inline(.always)
def listen(fd: c_int, backlog: c_int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["listen", c_int](fd, backlog)
    else:
        return -1


@inline(.always)
def accept(
    fd: c_int,
    addr: Optional[MutOpaquePointer[MutUntrackedOrigin]],
    addrlen: Optional[MutPointer[c_uint, MutUntrackedOrigin]],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["accept", c_int](fd, addr, addrlen)
    else:
        return -1


@inline(.always)
def connect(fd: c_int, addr: ImmOpaquePointer[_], addrlen: c_uint) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["connect", c_int](fd, addr, addrlen)
    else:
        return -1


@inline(.always)
def recv(
    fd: c_int,
    buf: MutOpaquePointer[_],
    length: Int,
    flags: c_int,
) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(
            external_call["recv", c_ssize_t](fd, buf, c_size_t(length), flags)
        )
    else:
        return -1


@inline(.always)
def send(
    fd: c_int,
    buf: ImmOpaquePointer[_],
    length: Int,
    flags: c_int,
) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(
            external_call["send", c_ssize_t](fd, buf, c_size_t(length), flags)
        )
    else:
        return -1


@inline(.always)
def sendmsg(fd: c_int, msg: MutPointer[msghdr, _], flags: c_int) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["sendmsg", c_ssize_t](fd, msg, flags))
    else:
        return -1


@inline(.always)
def recvmsg(fd: c_int, msg: MutPointer[msghdr, _], flags: c_int) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["recvmsg", c_ssize_t](fd, msg, flags))
    else:
        return -1


@inline(.always)
def recvfrom(
    fd: c_int,
    buf: MutOpaquePointer[_],
    length: Int,
    flags: c_int,
    src_addr: Optional[MutOpaquePointer[MutUntrackedOrigin]],
    addrlen: Optional[MutPointer[c_uint, MutUntrackedOrigin]],
) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(
            external_call["recvfrom", c_ssize_t](
                fd, buf, c_size_t(length), flags, src_addr, addrlen
            )
        )
    else:
        return -1


@inline(.always)
def sendto(
    fd: c_int,
    buf: ImmOpaquePointer[_],
    length: Int,
    flags: c_int,
    dest_addr: ImmOpaquePointer[_],
    addrlen: c_uint,
) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(
            external_call["sendto", c_ssize_t](
                fd, buf, c_size_t(length), flags, dest_addr, addrlen
            )
        )
    else:
        return -1


@inline(.always)
def setsockopt(
    fd: c_int,
    level: c_int,
    optname: c_int,
    optval: ImmOpaquePointer[_],
    optlen: c_uint,
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["setsockopt", c_int](
            fd, level, optname, optval, optlen
        )
    else:
        return -1


@inline(.always)
def getsockopt(
    fd: c_int,
    level: c_int,
    optname: c_int,
    optval: MutOpaquePointer[_],
    optlen: MutPointer[c_uint, _],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["getsockopt", c_int](
            fd, level, optname, optval, optlen
        )
    else:
        return -1


@inline(.always)
def getsockname(
    fd: c_int,
    addr: MutOpaquePointer[_],
    addrlen: MutPointer[c_uint, _],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["getsockname", c_int](fd, addr, addrlen)
    else:
        return -1


@inline(.always)
def getpeername(
    fd: c_int,
    addr: MutOpaquePointer[_],
    addrlen: MutPointer[c_uint, _],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["getpeername", c_int](fd, addr, addrlen)
    else:
        return -1


@inline(.always)
def shutdown(fd: c_int, how: c_int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["shutdown", c_int](fd, how)
    else:
        return -1


@inline(.always)
def fcntl(fd: c_int, cmd: c_int, arg: c_int = 0) -> c_int:
    """POSIX variadic `fcntl` (`num_fixed_args=2` required on ARM64 Darwin)."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["fcntl", c_int, num_fixed_args=2](fd, cmd, arg)
    else:
        return -1


@inline(.always)
def close(fd: c_int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["close", c_int](fd)
    else:
        return -1


@inline(.always)
def open_file(path: String, flags: c_int, mode: c_int = 0o644) -> c_int:
    """POSIX variadic `open` (`num_fixed_args=2` required on ARM64 Darwin)."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["open", c_int, num_fixed_args=2](
            p.as_c_string_span(), flags, mode
        )
    else:
        return -1


@inline(.always)
def pread(
    fd: c_int, buf: MutOpaquePointer[_], count: Int, offset: Int64
) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(
            external_call["pread", c_ssize_t](fd, buf, c_size_t(count), offset)
        )
    else:
        return -1


@inline(.always)
def pwrite(
    fd: c_int, buf: ImmOpaquePointer[_], count: Int, offset: Int64
) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(
            external_call["pwrite", c_ssize_t](fd, buf, c_size_t(count), offset)
        )
    else:
        return -1


@inline(.always)
def fsync(fd: c_int) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["fsync", c_int](fd)
    else:
        return -1


@inline(.always)
def f_fullfsync(fd: c_int) -> c_int:
    """Performs `fcntl(fd, F_FULLFSYNC)` on macOS, falling back to `fsync` elsewhere.
    """
    comptime if CompilationTarget.is_macos():
        return fcntl(fd, F_FULLFSYNC, 0)
    else:
        return fsync(fd)


@inline(.always)
def set_nonblocking(fd: c_int) -> c_int:
    """Sets `O_NONBLOCK` on an open file/socket descriptor."""
    var flags = fcntl(fd, F_GETFL, 0)
    if flags < 0:
        return flags
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK)


@inline(.always)
def set_tcp_nodelay(fd: c_int, enabled: Bool = True) -> c_int:
    """Sets `TCP_NODELAY` on a TCP socket."""
    var val: c_int = 1 if enabled else 0
    return setsockopt(
        fd,
        IPPROTO_TCP,
        TCP_NODELAY,
        Pointer(to=val).unsafe_bitcast[NoneType](),
        c_uint(size_of[c_int]()),
    )


@inline(.always)
def set_reuseaddr(fd: c_int, enabled: Bool = True) -> c_int:
    """Sets `SO_REUSEADDR` on a socket."""
    var val: c_int = 1 if enabled else 0
    return setsockopt(
        fd,
        SOL_SOCKET,
        SO_REUSEADDR,
        Pointer(to=val).unsafe_bitcast[NoneType](),
        c_uint(size_of[c_int]()),
    )


@inline(.always)
def set_reuseport(fd: c_int, enabled: Bool = True) -> c_int:
    """Sets `SO_REUSEPORT` on a socket."""
    var val: c_int = 1 if enabled else 0
    return setsockopt(
        fd,
        SOL_SOCKET,
        SO_REUSEPORT,
        Pointer(to=val).unsafe_bitcast[NoneType](),
        c_uint(size_of[c_int]()),
    )


@inline(.always)
def set_nosigpipe(fd: c_int, enabled: Bool = True) -> c_int:
    """Sets `SO_NOSIGPIPE` on macOS (no-op on Linux where `MSG_NOSIGNAL` is used).
    """
    comptime if CompilationTarget.is_macos():
        var val: c_int = 1 if enabled else 0
        return setsockopt(
            fd,
            SOL_SOCKET,
            SO_NOSIGPIPE,
            Pointer(to=val).unsafe_bitcast[NoneType](),
            c_uint(size_of[c_int]()),
        )
    else:
        return 0


def verify_socket_abi():
    """Compile-time assertions for Darwin/Linux socket struct layouts and constants.
    """
    comptime assert size_of[in_addr]() == 4
    comptime assert align_of[in_addr]() == 4
    comptime assert size_of[in6_addr]() == 16
    comptime assert size_of[sockaddr_in_macos]() == 16
    comptime assert align_of[sockaddr_in_macos]() == 4
    comptime assert size_of[sockaddr_in_linux]() == 16
    comptime assert align_of[sockaddr_in_linux]() == 4
    comptime assert size_of[sockaddr_in6_macos]() == 28
    comptime assert align_of[sockaddr_in6_macos]() == 4
    comptime assert size_of[sockaddr_in6_linux]() == 28
    comptime assert align_of[sockaddr_in6_linux]() == 4
    comptime assert size_of[sockaddr_storage_macos]() == 128
    comptime assert align_of[sockaddr_storage_macos]() == 8
    comptime assert size_of[sockaddr_storage_linux]() == 128
    comptime assert align_of[sockaddr_storage_linux]() == 8
    comptime assert size_of[iovec]() == 16
    comptime assert align_of[iovec]() == 8
    comptime assert size_of[msghdr_macos]() == 48
    comptime assert align_of[msghdr_macos]() == 8
    comptime assert size_of[msghdr_linux]() == 56
    comptime assert align_of[msghdr_linux]() == 8
    comptime assert size_of[sockaddr_in]() == 16
    comptime assert size_of[sockaddr_in6]() == 28
    comptime assert size_of[sockaddr_storage]() == 128
    comptime if CompilationTarget.is_macos():
        comptime assert size_of[msghdr]() == 48
        comptime assert SOL_SOCKET == 0xFFFF
        comptime assert SO_REUSEPORT == 0x0200
        comptime assert O_NONBLOCK == 0x0004
    else:
        comptime assert size_of[msghdr]() == 56
        comptime assert SOL_SOCKET == 1
        comptime assert SO_REUSEPORT == 15
        comptime assert O_NONBLOCK == 0x0800
