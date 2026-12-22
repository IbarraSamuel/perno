"""OS-divergent BSD/POSIX socket ABI structs, constants, and syscall wrappers."""

from std.collections import Array
from std.ffi import (
    CStringSpan,
    c_char,
    c_int,
    c_size_t,
    c_ssize_t,
    c_uint,
    external_call,
)
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
    OpaquePointer,
)
from std.sys import CompilationTarget, align_of, size_of

from perno.sys.posix import timespec_t


# ===-----------------------------------------------------------------------===#
# Address families, socket types, protocols, and flags
# ===-----------------------------------------------------------------------===#

comptime AF_UNSPEC: c_int = 0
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
comptime IPPROTO_IPV6: c_int = 41

# `<netinet/in.h>`: Darwin `IPV6_V6ONLY = 27`; Linux `IPV6_V6ONLY = 26`.
comptime IPV6_V6ONLY: c_int = 27 if CompilationTarget.is_macos() else 26

# `<netdb.h>` `addrinfo.ai_flags` (Darwin vs glibc/musl values differ).
comptime AI_PASSIVE: c_int = 0x1
comptime AI_CANONNAME: c_int = 0x2
comptime AI_NUMERICHOST: c_int = 0x4
comptime AI_NUMERICSERV: c_int = 0x1000 if CompilationTarget.is_macos() else 0x400
comptime AI_ADDRCONFIG: c_int = 0x400 if CompilationTarget.is_macos() else 0x20
comptime AI_V4MAPPED: c_int = 0x800 if CompilationTarget.is_macos() else 0x8

# `<netdb.h>` `getaddrinfo` error codes: Darwin uses small positive values,
# glibc/musl use negative values.
comptime EAI_AGAIN: c_int = 2 if CompilationTarget.is_macos() else -3
comptime EAI_BADFLAGS: c_int = 3 if CompilationTarget.is_macos() else -1
comptime EAI_FAIL: c_int = 4 if CompilationTarget.is_macos() else -4
comptime EAI_FAMILY: c_int = 5 if CompilationTarget.is_macos() else -6
comptime EAI_MEMORY: c_int = 6 if CompilationTarget.is_macos() else -10
comptime EAI_NODATA: c_int = 7 if CompilationTarget.is_macos() else -5
comptime EAI_NONAME: c_int = 8 if CompilationTarget.is_macos() else -2
comptime EAI_SERVICE: c_int = 9 if CompilationTarget.is_macos() else -8
comptime EAI_SOCKTYPE: c_int = 10 if CompilationTarget.is_macos() else -7
comptime EAI_SYSTEM: c_int = 11 if CompilationTarget.is_macos() else -11
comptime EAI_OVERFLOW: c_int = 14 if CompilationTarget.is_macos() else -12
# Darwin has no distinct `EAI_ADDRFAMILY` (obsolete `1`); glibc uses `-9`.
comptime EAI_ADDRFAMILY: c_int = 1 if CompilationTarget.is_macos() else -9

comptime SOL_SOCKET: c_int = 0xFFFF if CompilationTarget.is_macos() else 1
comptime SO_REUSEADDR: c_int = 0x0004 if CompilationTarget.is_macos() else 2
comptime SO_REUSEPORT: c_int = 0x0200 if CompilationTarget.is_macos() else 15
comptime SO_ERROR: c_int = 0x1007 if CompilationTarget.is_macos() else 4
comptime SO_NOSIGPIPE: c_int = 0x1022 if CompilationTarget.is_macos() else 0
comptime SO_KEEPALIVE: c_int = 0x0008 if CompilationTarget.is_macos() else 9

comptime TCP_NODELAY: c_int = 1
comptime TCP_KEEPIDLE: c_int = 0x10 if CompilationTarget.is_macos() else 4
comptime TCP_KEEPINTVL: c_int = 0x101 if CompilationTarget.is_macos() else 5
comptime TCP_KEEPCNT: c_int = 0x102 if CompilationTarget.is_macos() else 6

comptime MSG_DONTWAIT: c_int = 0x80 if CompilationTarget.is_macos() else 0x40
comptime MSG_NOSIGNAL: c_int = 0x80000 if CompilationTarget.is_macos() else 0x4000
comptime MSG_WAITFORONE: c_int = 0 if CompilationTarget.is_macos() else 0x10000

comptime SCM_RIGHTS: c_int = 1

comptime F_GETFL: c_int = 3
comptime F_SETFL: c_int = 4
comptime F_FULLFSYNC: c_int = 51 if CompilationTarget.is_macos() else 0

comptime O_RDONLY: c_int = 0
comptime O_WRONLY: c_int = 1
comptime O_RDWR: c_int = 2
comptime O_NONBLOCK: c_int = 0x0004 if CompilationTarget.is_macos() else 0x0800
comptime O_CREAT: c_int = 0x0200 if CompilationTarget.is_macos() else 0x0040
comptime O_EXCL: c_int = 0x0800 if CompilationTarget.is_macos() else 0x0080
comptime O_TRUNC: c_int = 0x0400 if CompilationTarget.is_macos() else 0x0200
comptime O_APPEND: c_int = 0x0008 if CompilationTarget.is_macos() else 0x0400
comptime O_CLOEXEC: c_int = 0x1000000 if CompilationTarget.is_macos() else 0x80000
comptime O_DIRECTORY: c_int = c_int(
    0x100000 if CompilationTarget.is_macos() else (
        0x10000 if CompilationTarget.is_x86() else 0x4000
    )
)
comptime O_NOFOLLOW: c_int = c_int(
    0x0100 if CompilationTarget.is_macos() else (
        0x20000 if CompilationTarget.is_x86() else 0x8000
    )
)
comptime AT_REMOVEDIR: c_int = (
    0x0080 if CompilationTarget.is_macos() else 0x0200
)

comptime POLLIN: Int16 = 0x0001
comptime POLLOUT: Int16 = 0x0004
comptime POLLERR: Int16 = 0x0008
comptime POLLHUP: Int16 = 0x0010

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

comptime SUN_PATH_MAX_MACOS: Int = 104
comptime SUN_PATH_MAX_LINUX: Int = 108
comptime SUN_PATH_MAX: Int = (
    SUN_PATH_MAX_MACOS if CompilationTarget.is_macos() else SUN_PATH_MAX_LINUX
)
"""Capacity of `sockaddr_un.sun_path` in bytes (including the NUL terminator)."""

comptime SUN_PATH_OFFSET: Int = 2
"""`offsetof(struct sockaddr_un, sun_path)` on both Darwin and Linux."""


@fieldwise_init
struct sockaddr_un_macos(Copyable, Defaultable, Movable):
    """Darwin `struct sockaddr_un` (106 bytes, align 1)."""

    var sun_len: UInt8
    var sun_family: UInt8
    var sun_path: Array[UInt8, SUN_PATH_MAX_MACOS]

    def __init__(out self):
        self.sun_len = UInt8(SUN_PATH_OFFSET)
        self.sun_family = UInt8(AF_UNIX)
        self.sun_path = Array[UInt8, SUN_PATH_MAX_MACOS](fill=0)


@fieldwise_init
struct sockaddr_un_linux(Copyable, Defaultable, Movable):
    """Linux `struct sockaddr_un` (110 bytes, align 2)."""

    var sun_family: UInt16
    var sun_path: Array[UInt8, SUN_PATH_MAX_LINUX]

    def __init__(out self):
        self.sun_family = UInt16(AF_UNIX)
        self.sun_path = Array[UInt8, SUN_PATH_MAX_LINUX](fill=0)


comptime sockaddr_un = sockaddr_un_macos if CompilationTarget.is_macos() else sockaddr_un_linux


@fieldwise_init
struct addrinfo_macos(Copyable, Defaultable, Movable):
    """Darwin `struct addrinfo` (48 bytes; `ai_canonname` precedes `ai_addr`).
    """

    var ai_flags: c_int
    var ai_family: c_int
    var ai_socktype: c_int
    var ai_protocol: c_int
    var ai_addrlen: c_uint
    var _pad0: c_uint
    var ai_canonname: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var ai_addr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var ai_next: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(out self):
        self.ai_flags = 0
        self.ai_family = 0
        self.ai_socktype = 0
        self.ai_protocol = 0
        self.ai_addrlen = 0
        self._pad0 = 0
        self.ai_canonname = None
        self.ai_addr = None
        self.ai_next = None


@fieldwise_init
struct addrinfo_linux(Copyable, Defaultable, Movable):
    """Linux `struct addrinfo` (48 bytes; `ai_addr` precedes `ai_canonname`)."""

    var ai_flags: c_int
    var ai_family: c_int
    var ai_socktype: c_int
    var ai_protocol: c_int
    var ai_addrlen: c_uint
    var _pad0: c_uint
    var ai_addr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var ai_canonname: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var ai_next: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(out self):
        self.ai_flags = 0
        self.ai_family = 0
        self.ai_socktype = 0
        self.ai_protocol = 0
        self.ai_addrlen = 0
        self._pad0 = 0
        self.ai_addr = None
        self.ai_canonname = None
        self.ai_next = None


comptime addrinfo = addrinfo_macos if CompilationTarget.is_macos() else addrinfo_linux


@fieldwise_init
struct iovec(Copyable, Defaultable, Movable):
    """POSIX `struct iovec` (16 bytes, align 8)."""

    var iov_base: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var iov_len: c_size_t

    def __init__(out self):
        self.iov_base = None
        self.iov_len = 0


@fieldwise_init
struct msghdr_macos(Copyable, Defaultable, Movable):
    """Darwin `struct msghdr` (48 bytes, align 8)."""

    var msg_name: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var msg_namelen: c_uint
    var _pad0: c_uint
    var msg_iov: Optional[MutPointer[iovec, MutUnsafeUntrackedOrigin]]
    var msg_iovlen: c_int
    var _pad1: c_int
    var msg_control: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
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

    var msg_name: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var msg_namelen: c_uint
    var _pad0: c_uint
    var msg_iov: Optional[MutPointer[iovec, MutUnsafeUntrackedOrigin]]
    var msg_iovlen: c_size_t
    var msg_control: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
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


@fieldwise_init
struct mmsghdr_linux(Copyable, Defaultable, Movable):
    """Linux `struct mmsghdr` (64 bytes, align 8)."""

    var msg_hdr: msghdr_linux
    var msg_len: c_uint
    var _pad0: c_uint

    def __init__(out self):
        self.msg_hdr = msghdr_linux()
        self.msg_len = 0
        self._pad0 = 0


comptime mmsghdr = mmsghdr_linux


@fieldwise_init
struct cmsghdr_macos(Copyable, Defaultable, Movable):
    """Darwin `struct cmsghdr` (12 bytes, align 4)."""

    var cmsg_len: c_uint
    var cmsg_level: c_int
    var cmsg_type: c_int

    def __init__(out self):
        self.cmsg_len = 0
        self.cmsg_level = 0
        self.cmsg_type = 0


@fieldwise_init
struct cmsghdr_linux(Copyable, Defaultable, Movable):
    """Linux `struct cmsghdr` (16 bytes, align 8)."""

    var cmsg_len: c_size_t
    var cmsg_level: c_int
    var cmsg_type: c_int

    def __init__(out self):
        self.cmsg_len = 0
        self.cmsg_level = 0
        self.cmsg_type = 0


comptime cmsghdr = cmsghdr_macos if CompilationTarget.is_macos() else cmsghdr_linux


@inline(.always)
def cmsg_align(length: Int) -> Int:
    """Rounds `length` up to platform `CMSG_ALIGN` boundary (4 B Darwin, 8 B Linux LP64).
    """
    comptime if CompilationTarget.is_macos():
        return (length + 3) & ~3
    else:
        return (length + 7) & ~7


@inline(.always)
def cmsg_space(length: Int) -> Int:
    """Returns total control buffer bytes needed for `length` payload bytes (`CMSG_SPACE`).
    """
    return cmsg_align(size_of[cmsghdr]()) + cmsg_align(length)


@inline(.always)
def cmsg_len(length: Int) -> Int:
    """Returns `cmsghdr.cmsg_len` value for `length` payload bytes (`CMSG_LEN`).
    """
    return cmsg_align(size_of[cmsghdr]()) + length


@inline(.always)
def cmsg_firsthdr(
    msg: MutPointer[msghdr, _]
) -> Optional[MutPointer[cmsghdr, MutUnsafeUntrackedOrigin]]:
    """Returns pointer to the first `cmsghdr` in `msg`, or `None` if absent (`CMSG_FIRSTHDR`).
    """
    comptime if CompilationTarget.is_macos():
        var m = msg.unsafe_bitcast[msghdr_macos]()
        if Int(m[].msg_controllen) < size_of[cmsghdr_macos]():
            return None
        if case .some(ctrl) = m[].msg_control:
            return Optional(
                ctrl.unsafe_bitcast[cmsghdr]().unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        return None
    else:
        var m = msg.unsafe_bitcast[msghdr_linux]()
        if Int(m[].msg_controllen) < size_of[cmsghdr_linux]():
            return None
        if case .some(ctrl) = m[].msg_control:
            return Optional(
                ctrl.unsafe_bitcast[cmsghdr]().unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
        return None


@inline(.always)
def cmsg_data(
    cmsg: MutPointer[cmsghdr, _]
) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
    """Returns pointer to payload bytes immediately following `cmsghdr` (`CMSG_DATA`).
    """
    return (
        cmsg.unsafe_bitcast[UInt8]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .unsafe_offset(cmsg_align(size_of[cmsghdr]()))
    )


@inline(.always)
def make_cmsghdr(
    length: Int,
    level: c_int = SOL_SOCKET,
    cmsg_type: c_int = SCM_RIGHTS,
) -> cmsghdr:
    """Constructs a platform-native `cmsghdr` with the given `cmsg_len`, `cmsg_level`, and `cmsg_type`.
    """
    comptime if CompilationTarget.is_macos():
        var c = cmsghdr_macos()
        c.cmsg_len = c_uint(length)
        c.cmsg_level = level
        c.cmsg_type = cmsg_type
        return rebind[cmsghdr](c).copy()
    else:
        var c = cmsghdr_linux()
        c.cmsg_len = c_size_t(length)
        c.cmsg_level = level
        c.cmsg_type = cmsg_type
        return rebind[cmsghdr](c).copy()


@inline(.always)
def cmsghdr_len(cmsg: cmsghdr) -> Int:
    comptime if CompilationTarget.is_macos():
        return Int(rebind[cmsghdr_macos](cmsg).cmsg_len)
    else:
        return Int(rebind[cmsghdr_linux](cmsg).cmsg_len)


@inline(.always)
def cmsghdr_level(cmsg: cmsghdr) -> c_int:
    comptime if CompilationTarget.is_macos():
        return rebind[cmsghdr_macos](cmsg).cmsg_level
    else:
        return rebind[cmsghdr_linux](cmsg).cmsg_level


@inline(.always)
def cmsghdr_type(cmsg: cmsghdr) -> c_int:
    comptime if CompilationTarget.is_macos():
        return rebind[cmsghdr_macos](cmsg).cmsg_type
    else:
        return rebind[cmsghdr_linux](cmsg).cmsg_type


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


@inline(.always)
def sockaddr_in6_port(sa: sockaddr_in6) -> UInt16:
    """Extracts host-order TCP/UDP port from a platform-native `sockaddr_in6`.
    """
    comptime if CompilationTarget.is_macos():
        return ntohs(rebind[sockaddr_in6_macos](sa).sin6_port)
    else:
        return ntohs(rebind[sockaddr_in6_linux](sa).sin6_port)


@inline(.always)
def make_addrinfo_hints(
    family: c_int = AF_UNSPEC,
    socktype: c_int = SOCK_STREAM,
    protocol: c_int = 0,
    flags: c_int = 0,
) -> addrinfo:
    """Constructs a platform-native `addrinfo` hints struct."""
    comptime if CompilationTarget.is_macos():
        var h = addrinfo_macos()
        h.ai_flags = flags
        h.ai_family = family
        h.ai_socktype = socktype
        h.ai_protocol = protocol
        return rebind[addrinfo](h).copy()
    else:
        var h = addrinfo_linux()
        h.ai_flags = flags
        h.ai_family = family
        h.ai_socktype = socktype
        h.ai_protocol = protocol
        return rebind[addrinfo](h).copy()


@inline(.always)
def addrinfo_family(ai: addrinfo) -> c_int:
    comptime if CompilationTarget.is_macos():
        return rebind[addrinfo_macos](ai).ai_family
    else:
        return rebind[addrinfo_linux](ai).ai_family


@inline(.always)
def addrinfo_addrlen(ai: addrinfo) -> c_uint:
    comptime if CompilationTarget.is_macos():
        return rebind[addrinfo_macos](ai).ai_addrlen
    else:
        return rebind[addrinfo_linux](ai).ai_addrlen


@inline(.always)
def addrinfo_addr(
    ai: addrinfo,
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    comptime if CompilationTarget.is_macos():
        return rebind[addrinfo_macos](ai).ai_addr
    else:
        return rebind[addrinfo_linux](ai).ai_addr


@inline(.always)
def addrinfo_next(
    ai: addrinfo,
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    comptime if CompilationTarget.is_macos():
        return rebind[addrinfo_macos](ai).ai_next
    else:
        return rebind[addrinfo_linux](ai).ai_next


@inline(.always)
def sockaddr_storage_family(ss: sockaddr_storage) -> c_int:
    """Returns the address family (`AF_INET`, `AF_INET6`, `AF_UNIX`, ...) of `ss`.
    """
    comptime if CompilationTarget.is_macos():
        return c_int(rebind[sockaddr_storage_macos](ss).ss_family)
    else:
        return c_int(rebind[sockaddr_storage_linux](ss).ss_family)


@inline(.always)
def make_sockaddr_in6(
    addr: Array[UInt8, 16],
    port_host_order: UInt16,
    flowinfo: UInt32 = 0,
    scope_id: UInt32 = 0,
) -> sockaddr_in6:
    """Constructs a platform-native `sockaddr_in6` from network-order address bytes.
    """
    comptime if CompilationTarget.is_macos():
        var sa = sockaddr_in6_macos()
        sa.sin6_port = htons(port_host_order)
        sa.sin6_flowinfo = htonl(flowinfo)
        sa.sin6_addr = in6_addr(addr.copy())
        sa.sin6_scope_id = scope_id
        return rebind[sockaddr_in6](sa).copy()
    else:
        var sa = sockaddr_in6_linux()
        sa.sin6_port = htons(port_host_order)
        sa.sin6_flowinfo = htonl(flowinfo)
        sa.sin6_addr = in6_addr(addr.copy())
        sa.sin6_scope_id = scope_id
        return rebind[sockaddr_in6](sa).copy()


def make_sockaddr_un(path: Span[UInt8, _]) -> Tuple[sockaddr_un, UInt32]:
    """Constructs a platform-native `sockaddr_un` and its exact `socklen_t`.

    `path` must be shorter than `SUN_PATH_MAX` bytes (callers validate). A
    leading NUL byte selects the Linux abstract namespace (no NUL terminator is
    counted in that case).
    """
    var n = len(path)
    if n > SUN_PATH_MAX - 1:
        n = SUN_PATH_MAX - 1
    var abstract_ns = n > 0 and path[0] == 0
    var addr_len = UInt32(SUN_PATH_OFFSET + n + (0 if abstract_ns else 1))
    comptime if CompilationTarget.is_macos():
        var sa = sockaddr_un_macos()
        for i in range(n):
            sa.sun_path[i] = path[i]
        sa.sun_len = UInt8(addr_len)
        return (rebind[sockaddr_un](sa).copy(), addr_len)
    else:
        var sa = sockaddr_un_linux()
        for i in range(n):
            sa.sun_path[i] = path[i]
        return (rebind[sockaddr_un](sa).copy(), addr_len)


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
    addr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    addrlen: Optional[MutPointer[c_uint, MutUnsafeUntrackedOrigin]],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["accept", c_int](fd, addr, addrlen)
    else:
        return -1


@inline(.always)
def accept4(
    fd: c_int,
    addr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    addrlen: Optional[MutPointer[c_uint, MutUnsafeUntrackedOrigin]],
    flags: c_int,
) -> c_int:
    """Linux `accept4(fd, addr, addrlen, flags)` (falls back to `accept` on macOS).
    """
    comptime if CompilationTarget.is_linux():
        return external_call["accept4", c_int](fd, addr, addrlen, flags)
    elif CompilationTarget.is_macos():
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
def recvmmsg(
    fd: c_int,
    msgvec: MutPointer[mmsghdr, _],
    vlen: c_uint,
    flags: c_int,
    timeout: Optional[MutPointer[timespec_t, MutUnsafeUntrackedOrigin]] = None,
) -> c_int:
    """Linux `recvmmsg(fd, msgvec, vlen, flags, timeout)` (returns `-1` outside Linux).
    """
    comptime assert size_of[mmsghdr]() == 64
    comptime if CompilationTarget.is_linux():
        return external_call["recvmmsg", c_int](
            fd, msgvec, vlen, flags, timeout
        )
    else:
        return -1


@inline(.always)
def sendmmsg(
    fd: c_int,
    msgvec: MutPointer[mmsghdr, _],
    vlen: c_uint,
    flags: c_int,
) -> c_int:
    """Linux `sendmmsg(fd, msgvec, vlen, flags)` (returns `-1` outside Linux).
    """
    comptime assert size_of[mmsghdr]() == 64
    comptime if CompilationTarget.is_linux():
        return external_call["sendmmsg", c_int](fd, msgvec, vlen, flags)
    else:
        return -1


@inline(.always)
def writev(fd: c_int, iov: ImmPointer[iovec, _], iovcnt: c_int) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["writev", c_ssize_t](fd, iov, iovcnt))
    else:
        return -1


@inline(.always)
def readv(fd: c_int, iov: MutPointer[iovec, _], iovcnt: c_int) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["readv", c_ssize_t](fd, iov, iovcnt))
    else:
        return -1


@inline(.always)
def recvfrom(
    fd: c_int,
    buf: MutOpaquePointer[_],
    length: Int,
    flags: c_int,
    src_addr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    addrlen: Optional[MutPointer[c_uint, MutUnsafeUntrackedOrigin]],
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
def socketpair(
    domain: c_int, sock_type: c_int, protocol: c_int, sv: MutPointer[c_int, _]
) -> c_int:
    """POSIX `socketpair(domain, type, protocol, int sv[2])`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["socketpair", c_int](
            domain, sock_type, protocol, sv
        )
    else:
        return -1


def getaddrinfo(
    node: String,
    hints: ImmPointer[addrinfo, _],
    res: MutPointer[Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]], _],
) -> c_int:
    """Blocking `getaddrinfo(node, NULL, hints, res)` (service is always NULL).

    Returns `0` on success or an `EAI_*` code. On success `res[]` holds the
    head of a `struct addrinfo` list that must be released with `freeaddrinfo`.
    """
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var n = node.copy()
        var service: Optional[ImmOpaquePointer[ImmUnsafeUntrackedOrigin]] = None
        var rc = external_call["getaddrinfo", c_int](
            n.as_c_string_span(), service, hints, res
        )
        _ = n
        return rc
    else:
        return EAI_FAIL


@inline(.always)
def freeaddrinfo(res: MutOpaquePointer[_]):
    """Releases a `struct addrinfo` list returned by `getaddrinfo`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        external_call["freeaddrinfo", NoneType](res)


def gai_strerror(code: c_int) -> String:
    """Returns the libc description of a `getaddrinfo` `EAI_*` error code."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = external_call[
            "gai_strerror",
            Optional[ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]],
        ](code)
        if case .some(ptr) = p:
            return String(unsafe_from_utf8_ptr=ptr)
        return String("unknown getaddrinfo error")
    else:
        return String("getaddrinfo unsupported")


@inline(.always)
def set_ipv6_only(fd: c_int, enabled: Bool = True) -> c_int:
    """Sets `IPV6_V6ONLY` on an `AF_INET6` socket."""
    var val: c_int = 1 if enabled else 0
    return setsockopt(
        fd,
        IPPROTO_IPV6,
        IPV6_V6ONLY,
        Pointer(to=val).unsafe_bitcast[NoneType](),
        c_uint(size_of[c_int]()),
    )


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
def openat_cstr(
    dirfd: c_int,
    path_cstr: ImmPointer[UInt8, _],
    flags: c_int,
    mode: c_int = 0o644,
) -> c_int:
    """POSIX variadic `openat` (`num_fixed_args=3` required on ARM64 Darwin)."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["openat", c_int, num_fixed_args=3](
            dirfd,
            CStringSpan(unsafe_from_ptr=path_cstr.unsafe_bitcast[c_char]()),
            flags,
            mode,
        )
    else:
        return -1


@inline(.always)
def openat_file(
    dirfd: c_int, path: String, flags: c_int, mode: c_int = 0o644
) -> c_int:
    """POSIX variadic `openat(dirfd, path, flags, mode)`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["openat", c_int, num_fixed_args=3](
            dirfd, p.as_c_string_span(), flags, mode
        )
    else:
        return -1


@inline(.always)
def unlinkat_cstr(
    dirfd: c_int, path_cstr: ImmPointer[UInt8, _], flags: c_int = 0
) -> c_int:
    """POSIX `unlinkat(dirfd, path, flags)`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["unlinkat", c_int](
            dirfd,
            CStringSpan(unsafe_from_ptr=path_cstr.unsafe_bitcast[c_char]()),
            flags,
        )
    else:
        return -1


@inline(.always)
def unlinkat_file(dirfd: c_int, path: String, flags: c_int = 0) -> c_int:
    """POSIX `unlinkat(dirfd, path, flags)`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["unlinkat", c_int](
            dirfd, p.as_c_string_span(), flags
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


@inline(.always)
def set_keepalive(fd: c_int, enabled: Bool = True) -> c_int:
    """Sets `SO_KEEPALIVE` on a socket."""
    var val: c_int = 1 if enabled else 0
    return setsockopt(
        fd,
        SOL_SOCKET,
        SO_KEEPALIVE,
        Pointer(to=val).unsafe_bitcast[NoneType](),
        c_uint(size_of[c_int]()),
    )


@inline(.always)
def set_keepalive_params(
    fd: c_int,
    idle_secs: Int = 0,
    interval_secs: Int = 0,
    count: Int = 0,
) -> c_int:
    """Configures TCP keepalive idle/interval/probe-count options (non-zero fields only).
    """
    if idle_secs > 0:
        var v = c_int(idle_secs)
        var rc = setsockopt(
            fd,
            IPPROTO_TCP,
            TCP_KEEPIDLE,
            Pointer(to=v).unsafe_bitcast[NoneType](),
            c_uint(size_of[c_int]()),
        )
        if rc != 0:
            return rc
    if interval_secs > 0:
        var v = c_int(interval_secs)
        var rc = setsockopt(
            fd,
            IPPROTO_TCP,
            TCP_KEEPINTVL,
            Pointer(to=v).unsafe_bitcast[NoneType](),
            c_uint(size_of[c_int]()),
        )
        if rc != 0:
            return rc
    if count > 0:
        var v = c_int(count)
        var rc = setsockopt(
            fd,
            IPPROTO_TCP,
            TCP_KEEPCNT,
            Pointer(to=v).unsafe_bitcast[NoneType](),
            c_uint(size_of[c_int]()),
        )
        if rc != 0:
            return rc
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
    comptime assert size_of[mmsghdr_linux]() == 64
    comptime assert align_of[mmsghdr_linux]() == 8
    comptime assert size_of[mmsghdr]() == 64
    comptime assert size_of[cmsghdr_macos]() == 12
    comptime assert align_of[cmsghdr_macos]() == 4
    comptime assert size_of[cmsghdr_linux]() == 16
    comptime assert align_of[cmsghdr_linux]() == 8
    comptime assert SCM_RIGHTS == 1
    comptime assert size_of[sockaddr_in]() == 16
    comptime assert size_of[sockaddr_in6]() == 28
    comptime assert size_of[sockaddr_storage]() == 128
    comptime assert size_of[sockaddr_un_macos]() == 106
    comptime assert size_of[sockaddr_un_linux]() == 110
    comptime assert align_of[sockaddr_un_linux]() == 2
    comptime assert size_of[sockaddr_un]() <= size_of[sockaddr_storage]()
    comptime assert size_of[addrinfo_macos]() == 48
    comptime assert size_of[addrinfo_linux]() == 48
    comptime assert align_of[addrinfo]() == 8
    comptime if CompilationTarget.is_macos():
        comptime assert size_of[msghdr]() == 48
        comptime assert size_of[cmsghdr]() == 12
        comptime assert SOL_SOCKET == 0xFFFF
        comptime assert SO_REUSEPORT == 0x0200
        comptime assert O_NONBLOCK == 0x0004
    else:
        comptime assert size_of[msghdr]() == 56
        comptime assert size_of[cmsghdr]() == 16
        comptime assert MSG_WAITFORONE == 0x10000
        comptime assert SOL_SOCKET == 1
        comptime assert SO_REUSEPORT == 15
        comptime assert O_NONBLOCK == 0x0800
