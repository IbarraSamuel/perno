"""Layer 5 Unix domain sockets (`UnixListener`, `UnixStream`, `ClosingUnixListener`, `ClosingUnixStream`).

Built directly on `Io`'s generic `io_accept`, `io_connect`, `io_recv`,
`io_send`, `io_shutdown`, and `io_close` primitives (zero TLS per `LD-5`).
"""

from std.collections import Array
from std.ffi import c_int, c_uint, external_call
from std.memory import (
    ImmPointer,
    MutPointer,
    Pointer,
)
from std.sys import CompilationTarget, inlined_assembly, size_of

from perno.core.error import IoError
from perno.core.stop import StopToken
from perno.io.tcp import (
    SockAddr,
    _fd_to_int32,
    _query_local_addr,
    _query_peer_addr,
)
from perno.io.traits import Io
from perno.sys.posix import errno_val
from perno.sys.socket import (
    AF_UNIX,
    SHUT_RD,
    SHUT_RDWR,
    SHUT_WR,
    SOCK_CLOEXEC_LINUX,
    SOCK_NONBLOCK_LINUX,
    SOCK_STREAM,
    bind as sys_bind,
    close as sys_close,
    listen as sys_listen,
    set_nonblocking,
    set_nosigpipe,
    shutdown as sys_shutdown,
    socket as sys_socket,
    socketpair as sys_socketpair,
)


@inline(.always)
def _unlink_socket_path(path: StringSpan):
    """Best-effort unlink of a stale filesystem Unix socket before `bind`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var bytes = path.as_bytes()
        if len(bytes) == 0 or bytes[0] == 0:
            return
        var p = String(path)
        _ = external_call["unlink", c_int](p.as_c_string_span())
        _ = p


struct UnixListener[Fd: TrivialRegisterPassable = Int32](Movable):
    """Monomorphized non-blocking `AF_UNIX` stream listener (`2.3`)."""

    var fd: Self.Fd
    var addr: SockAddr
    var _closed: Bool

    def __init__(out self, fd: Self.Fd, addr: SockAddr):
        self.fd = fd
        self.addr = addr.copy()
        self._closed = False

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self.addr = move.addr^
        self._closed = move._closed

    @staticmethod
    def from_fd(fd: Self.Fd, addr: SockAddr = SockAddr()) -> Self:
        return Self(fd, addr)

    @staticmethod
    def bind[
        I: Io
    ](
        mut io: I,
        path: StringSpan,
        backlog: Int32 = 128,
    ) raises IoError -> UnixListener[I.Fd]:
        """Binds a non-blocking `AF_UNIX` listener at `path`, unlinking any stale socket file first.
        """
        if io.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var addr = SockAddr.unix(path)
            _unlink_socket_path(path)
            var sock_type = SOCK_STREAM
            comptime if CompilationTarget.is_linux():
                sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
            var raw_fd = sys_socket(AF_UNIX, sock_type, 0)
            if raw_fd < 0:
                raise IoError.from_errno(errno_val())
            comptime if CompilationTarget.is_macos():
                _ = set_nonblocking(raw_fd)
                _ = set_nosigpipe(raw_fd, True)

            var sa = addr.storage.copy()
            var rc_b = sys_bind(
                raw_fd,
                Pointer(to=sa).unsafe_bitcast[NoneType](),
                c_uint(addr.addr_len),
            )
            _ = sa
            if rc_b != 0:
                var err = IoError.from_errno(errno_val())
                _ = sys_close(raw_fd)
                raise err

            if sys_listen(raw_fd, c_int(backlog)) != 0:
                var err = IoError.from_errno(errno_val())
                _ = sys_close(raw_fd)
                raise err

            return UnixListener[I.Fd](rebind[I.Fd](Int32(raw_fd)), addr)
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def local_addr(self) raises IoError -> SockAddr:
        if self.addr.is_unix():
            return self.addr.copy()
        return _query_local_addr(_fd_to_int32(self.fd))

    def accept[
        I: Io
    ](mut self, mut io: I) raises IoError -> UnixStream[Self.Fd] where (
        I.Fd == Self.Fd
    ):
        """Accepts the next incoming Unix domain stream connection."""
        var client_fd = io.io_accept(rebind[I.Fd](self.fd))
        return UnixStream[Self.Fd](rebind[Self.Fd](client_fd))

    @inline(.always)
    def accept_stoppable[
        I: Io
    ](mut self, mut io: I, stop_token: StopToken) raises IoError -> UnixStream[
        Self.Fd
    ] where (I.Fd == Self.Fd):
        """Accepts the next connection or raises `IoError.STOPPED` / `IoError.CANCELED`.
        """
        var client_fd = io.io_accept_stoppable(
            rebind[I.Fd](self.fd), stop_token
        )
        return UnixStream[Self.Fd](rebind[Self.Fd](client_fd))

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingUnixListener[
        io_origin=io_origin, I=I
    ] where (I.Fd == Self.Fd):
        """Moves this listener into a linear `with` guard closing the FD on exit.
        """
        var l = UnixListener[I.Fd](rebind[I.Fd](self.fd), self.addr)
        l._closed = self._closed
        return ClosingUnixListener[io_origin=io_origin, I=I](l^, io)

    def close[
        I: Io
    ](deinit self, mut io: I) raises IoError where I.Fd == Self.Fd:
        if not self._closed:
            io.io_close(rebind[I.Fd](self.fd))


struct UnixStream[Fd: TrivialRegisterPassable = Int32](Movable):
    """Monomorphized non-blocking `AF_UNIX` stream socket (`2.3`)."""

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
    def connect[
        I: Io
    ](mut io: I, path: StringSpan) raises IoError -> UnixStream[I.Fd]:
        """Connects a non-blocking `AF_UNIX` stream socket to `path`."""
        if io.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var addr = SockAddr.unix(path)
            var sock_type = SOCK_STREAM
            comptime if CompilationTarget.is_linux():
                sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
            var raw_fd = sys_socket(AF_UNIX, sock_type, 0)
            if raw_fd < 0:
                raise IoError.from_errno(errno_val())
            comptime if CompilationTarget.is_macos():
                _ = set_nonblocking(raw_fd)
                _ = set_nosigpipe(raw_fd, True)

            var typed_fd = rebind[I.Fd](Int32(raw_fd))
            var sa = addr.storage.copy()
            var addr_ptr = (
                Pointer(to=sa)
                .unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUntrackedOrigin]()
            )
            try:
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](addr_ptr)
                io.io_connect(typed_fd, addr_ptr, addr.addr_len)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](addr_ptr)
            except err:
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](addr_ptr)
                _ = sa
                try:
                    io.io_close(typed_fd)
                except:
                    _ = sys_close(raw_fd)
                raise err
            _ = sa
            return UnixStream[I.Fd](typed_fd)
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def pair[
        I: Io
    ](mut io: I) raises IoError -> Tuple[UnixStream[I.Fd], UnixStream[I.Fd]]:
        """Creates an unnamed connected pair of non-blocking `AF_UNIX` streams via `socketpair`.
        """
        if io.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var sock_type = SOCK_STREAM
            comptime if CompilationTarget.is_linux():
                sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
            var sv = Array[c_int, 2](fill=c_int(-1))
            var rc = sys_socketpair(AF_UNIX, sock_type, 0, sv.unsafe_ptr())
            if rc != 0:
                raise IoError.from_errno(errno_val())
            comptime if CompilationTarget.is_macos():
                _ = set_nonblocking(sv[0])
                _ = set_nonblocking(sv[1])
                _ = set_nosigpipe(sv[0], True)
                _ = set_nosigpipe(sv[1], True)
            var a = UnixStream[I.Fd](rebind[I.Fd](Int32(sv[0])))
            var b = UnixStream[I.Fd](rebind[I.Fd](Int32(sv[1])))
            return (a^, b^)
        else:
            raise IoError.NOT_SUPPORTED

    def local_addr(self) raises IoError -> SockAddr:
        return _query_local_addr(_fd_to_int32(self.fd))

    def peer_addr(self) raises IoError -> SockAddr:
        return _query_peer_addr(_fd_to_int32(self.fd))

    def shutdown(mut self, how: Int32 = Int32(SHUT_WR)) raises IoError:
        """Performs socket half-close (`SHUT_RD`, `SHUT_WR`, `SHUT_RDWR`)."""
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var rc = sys_shutdown(c_int(_fd_to_int32(self.fd)), c_int(how))
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def shutdown[
        I: Io
    ](mut self, mut io: I, how: Int32 = Int32(SHUT_WR)) raises IoError where (
        I.Fd == Self.Fd
    ):
        io.io_shutdown(rebind[I.Fd](self.fd), how)

    @inline(.always)
    def shutdown_write[
        I: Io
    ](mut self, mut io: I) raises IoError where I.Fd == Self.Fd:
        io.io_shutdown(rebind[I.Fd](self.fd), Int32(SHUT_WR))

    @inline(.always)
    def shutdown_read[
        I: Io
    ](mut self, mut io: I) raises IoError where I.Fd == Self.Fd:
        io.io_shutdown(rebind[I.Fd](self.fd), Int32(SHUT_RD))

    def recv[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        var ptr = buf.unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_recv(rebind[I.Fd](self.fd), ptr, length)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def recv[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _]
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.recv(io, buf.unsafe_ptr(), len(buf))

    def recv_exact[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) raises IoError where (I.Fd == Self.Fd):
        var got = 0
        var typed_fd = rebind[I.Fd](self.fd)
        var base_ptr = buf.unsafe_origin_cast[MutUntrackedOrigin]()
        while got < length:
            var ptr = base_ptr.unsafe_offset(got)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_recv(typed_fd, ptr, length - got)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n <= 0:
                raise IoError.EOF
            got += n

    @inline(.always)
    def recv_exact[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError where (
        I.Fd == Self.Fd
    ):
        self.recv_exact(io, buf.unsafe_ptr(), len(buf))

    def send[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        var ptr = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_send(rebind[I.Fd](self.fd), ptr, length)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def send[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int where (
        I.Fd == Self.Fd
    ):
        return self.send(
            io, data.unsafe_ptr().unsafe_mut_cast[False](), len(data)
        )

    @inline(.always)
    def send[
        I: Io
    ](mut self, mut io: I, data: StringSpan) raises IoError -> Int where (
        I.Fd == Self.Fd
    ):
        return self.send(io, data.as_bytes())

    def send_all[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        var offset = 0
        var typed_fd = rebind[I.Fd](self.fd)
        var ptr = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
        while offset < length:
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_send(
                typed_fd, ptr.unsafe_offset(offset), length - offset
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
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int where (
        I.Fd == Self.Fd
    ):
        return self.send_all(
            io, data.unsafe_ptr().unsafe_mut_cast[False](), len(data)
        )

    @inline(.always)
    def send_all[
        I: Io
    ](mut self, mut io: I, data: StringSpan) raises IoError -> Int where (
        I.Fd == Self.Fd
    ):
        return self.send_all(io, data.as_bytes())

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingUnixStream[
        io_origin=io_origin, I=I
    ] where (I.Fd == Self.Fd):
        """Moves this stream into a linear `with` guard closing the FD on exit.
        """
        var s = UnixStream[I.Fd](rebind[I.Fd](self.fd))
        s._closed = self._closed
        return ClosingUnixStream[io_origin=io_origin, I=I](s^, io)

    def close[
        I: Io
    ](deinit self, mut io: I) raises IoError where I.Fd == Self.Fd:
        if not self._closed:
            io.io_close(rebind[I.Fd](self.fd))


struct ClosingUnixStream[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingUnixStream must be consumed via a `with` statement (e.g. `with"
        " conn^.closing(io) as stream:` so the socket FD is closed on normal"
        " and `raise` exits)"
    ),
    Movable,
):
    """Linear, origin-tracked `with` guard closing `UnixStream` on exit."""

    var stream: UnixStream[Self.I.Fd]
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__[
        Fd: TrivialRegisterPassable
    ](
        out self,
        var stream: UnixStream[Fd],
        ref[Self.io_origin] io: Self.I,
    ) where (Self.I.Fd == Fd):
        var s = UnixStream[Self.I.Fd](rebind[Self.I.Fd](stream.fd))
        s._closed = stream._closed
        self.stream = s^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> MutPointer[UnixStream[Self.I.Fd], origin_of(self.stream)] __accesses(
        none Self.io_origin
    ):
        return Pointer(to=self.stream)

    @inline(.always)
    def __exit__(deinit self):
        if not self.stream._closed:
            var fd = self.stream.fd
            try:
                self._io[].io_close(fd)
            except:
                pass


struct ClosingUnixListener[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingUnixListener must be consumed via a `with` statement (e.g."
        " `with listener^.closing(io) as l:` so the listener FD is closed on"
        " normal and `raise` exits)"
    ),
    Movable,
):
    """Linear, origin-tracked `with` guard closing `UnixListener` on exit."""

    var listener: UnixListener[Self.I.Fd]
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__[
        Fd: TrivialRegisterPassable
    ](
        out self,
        var listener: UnixListener[Fd],
        ref[Self.io_origin] io: Self.I,
    ) where (Self.I.Fd == Fd):
        var l = UnixListener[Self.I.Fd](
            rebind[Self.I.Fd](listener.fd), listener.addr
        )
        l._closed = listener._closed
        self.listener = l^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> MutPointer[
        UnixListener[Self.I.Fd], origin_of(self.listener)
    ] __accesses(none Self.io_origin):
        return Pointer(to=self.listener)

    @inline(.always)
    def __exit__(deinit self):
        if not self.listener._closed:
            var fd = self.listener.fd
            try:
                self._io[].io_close(fd)
            except:
                pass
