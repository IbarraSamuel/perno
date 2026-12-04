"""Layer 5 monomorphized `UdpSocket[Fd]` API."""

from std.ffi import c_int, c_uint
from std.memory import (
    ImmPointer,
    MutPointer,
    Pointer,
)
from std.sys import CompilationTarget, inlined_assembly, size_of

from perno.core.error import IoError
from perno.io.tcp import (
    SockAddr,
    _fd_to_int32,
    _int32_to_fd,
    _query_local_addr,
)
from perno.io.traits import _POLLIN, _POLLOUT, Io, _wait_fd_poll
from perno.sys.posix import errno_val
from perno.sys.socket import (
    AF_INET,
    MSG_NOSIGNAL,
    SOCK_DGRAM,
    bind as sys_bind,
    close as sys_close,
    recvfrom,
    sendto,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_reuseport,
    sockaddr_storage,
    socket as sys_socket,
)


comptime _UDP_SEND_FLAGS: c_int = (
    c_int(0) if CompilationTarget.is_macos() else MSG_NOSIGNAL
)


struct UdpSocket[Fd: TrivialRegisterPassable = Int32](Movable):
    """Monomorphized non-blocking UDP socket supporting Layer 5 `Io`."""

    var fd: Self.Fd
    var _closed: Bool

    def __init__(out self, fd: Self.Fd):
        self.fd = fd
        self._closed = False

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self._closed = move._closed

    @staticmethod
    def from_fd(fd: Self.Fd) -> Self:
        return Self(fd)

    @staticmethod
    def unbound() raises IoError -> Self:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_fd = sys_socket(AF_INET, SOCK_DGRAM, 0)
            if raw_fd < 0:
                raise IoError.from_errno(errno_val())
            _ = set_nonblocking(raw_fd)
            _ = set_nosigpipe(raw_fd, True)
            return Self(_int32_to_fd[Self.Fd](Int32(raw_fd)))
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def unbound[I: Io](mut io: I) raises IoError -> UdpSocket[I.Fd]:
        """Creates an unbound non-blocking UDP socket typed to `I.Fd`."""
        return UdpSocket[I.Fd].unbound()

    @staticmethod
    def bind(addr: SockAddr, reuse_port: Bool = False) raises IoError -> Self:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_fd = sys_socket(AF_INET, SOCK_DGRAM, 0)
            if raw_fd < 0:
                raise IoError.from_errno(errno_val())
            _ = set_reuseaddr(raw_fd, True)
            if reuse_port:
                _ = set_reuseport(raw_fd, True)
            _ = set_nonblocking(raw_fd)
            _ = set_nosigpipe(raw_fd, True)

            var sa = addr.copy()
            var rc = sys_bind(
                raw_fd,
                Pointer(to=sa.storage).unsafe_bitcast[NoneType](),
                c_uint(sa.addr_len),
            )
            _ = sa
            if rc != 0:
                var err = IoError.from_errno(errno_val())
                _ = sys_close(raw_fd)
                raise err
            return Self(_int32_to_fd[Self.Fd](Int32(raw_fd)))
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def bind[
        I: Io
    ](
        mut io: I, addr: SockAddr, reuse_port: Bool = False
    ) raises IoError -> UdpSocket[I.Fd]:
        """Binds a non-blocking UDP socket typed to `I.Fd` (no `where I.Fd == Int32` needed).
        """
        return UdpSocket[I.Fd].bind(addr, reuse_port)

    def local_addr(self) raises IoError -> SockAddr:
        return _query_local_addr(_fd_to_int32(self.fd))

    def recv_from[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Tuple[Int, SockAddr] where (I.Fd == Self.Fd):
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var sys_fd = c_int(_fd_to_int32(self.fd))
            var spins = 0
            var buf_ptr = buf.unsafe_origin_cast[MutUntrackedOrigin]()
            while True:
                var src = sockaddr_storage()
                var srclen = c_uint(size_of[sockaddr_storage]())
                var src_ptr = (
                    Pointer(to=src)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                var len_ptr = Pointer(to=srclen).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](buf_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](src_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](len_ptr)
                var n = recvfrom(
                    sys_fd,
                    buf_ptr.unsafe_bitcast[NoneType](),
                    length,
                    0,
                    Optional(src_ptr),
                    Optional(len_ptr),
                )
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](buf_ptr)
                if n >= 0:
                    return (n, SockAddr(src, UInt32(srclen)))
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    if io.supports_concurrency():
                        if spins < 4:
                            io.io_yield()
                        else:
                            io.io_sleep_ns(UInt64(50_000))
                        spins += 1
                    else:
                        _wait_fd_poll(sys_fd, _POLLIN)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def recv_from[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _]
    ) raises IoError -> Tuple[Int, SockAddr] where (I.Fd == Self.Fd):
        return self.recv_from(io, buf.unsafe_ptr(), len(buf))

    def send_to[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        addr: SockAddr,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var sys_fd = c_int(_fd_to_int32(self.fd))
            var sa = addr.copy()
            var spins = 0
            var buf_ptr = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
            var sa_ptr = Pointer(to=sa.storage).unsafe_bitcast[NoneType]()
            while True:
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](buf_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](sa_ptr)
                var n = sendto(
                    sys_fd,
                    buf_ptr.unsafe_bitcast[NoneType](),
                    length,
                    _UDP_SEND_FLAGS,
                    sa_ptr,
                    c_uint(sa.addr_len),
                )
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](buf_ptr)
                if n >= 0:
                    _ = sa
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    if io.supports_concurrency():
                        if spins < 4:
                            io.io_yield()
                        else:
                            io.io_sleep_ns(UInt64(50_000))
                        spins += 1
                    else:
                        _wait_fd_poll(sys_fd, _POLLOUT)
                    continue
                _ = sa
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def send_to[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        addr: SockAddr,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.send_to(
            io, data.unsafe_ptr().unsafe_mut_cast[False](), len(data), addr
        )

    @inline(.always)
    def send_to[
        I: Io
    ](
        mut self,
        mut io: I,
        data: StringSpan,
        addr: SockAddr,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.send_to(io, data.as_bytes(), addr)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingUdpSocket[
        io_origin=io_origin, I=I
    ] where (I.Fd == Self.Fd):
        """Moves this UDP socket into a linear `with` guard closing the FD on normal and `raise` exits.
        """
        var u = UdpSocket[I.Fd](rebind[I.Fd](self.fd))
        u._closed = self._closed
        return ClosingUdpSocket[io_origin=io_origin, I=I](u^, io)

    def close[
        I: Io
    ](deinit self, mut io: I) raises IoError where I.Fd == Self.Fd:
        if not self._closed:
            io.io_close(rebind[I.Fd](self.fd))


struct ClosingUdpSocket[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingUdpSocket must be consumed via a `with` statement (e.g. `with"
        " sock^.closing(io) as s:` so the socket FD is closed on normal and"
        " `raise` exits)"
    ),
    Movable,
):
    """Linear, origin-tracked `with` guard closing `UdpSocket` on normal or `raise` exit.
    """

    var socket: UdpSocket[Self.I.Fd]
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__[
        Fd: TrivialRegisterPassable
    ](
        out self,
        var socket: UdpSocket[Fd],
        ref[Self.io_origin] io: Self.I,
    ) where (Self.I.Fd == Fd):
        var u = UdpSocket[Self.I.Fd](rebind[Self.I.Fd](socket.fd))
        u._closed = socket._closed
        self.socket = u^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> MutPointer[UdpSocket[Self.I.Fd], origin_of(self.socket)] __accesses(
        none Self.io_origin
    ):
        return Pointer(to=self.socket)

    @inline(.always)
    def __exit__(deinit self):
        if not self.socket._closed:
            var fd = self.socket.fd
            try:
                self._io[].io_close(fd)
            except:
                pass
