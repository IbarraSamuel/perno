"""Layer 5 Unix domain sockets (`UnixListener`, `UnixStream`, `ClosingUnixListener`, `ClosingUnixStream`).

Built directly on `Io`'s generic `io_accept`, `io_connect`, `io_recv`,
`io_send`, `io_shutdown`, and `io_close` primitives (zero TLS per `LD-5`).
"""

from std.collections import Array
from std.ffi import c_int, c_size_t, c_uint, external_call
from std.memory import (
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
    Pointer,
)
from std.sys import CompilationTarget, inlined_assembly, size_of

from perno.bytes import BufChain
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.stop import StopToken
from perno.io.stream import (
    AsyncClose,
    AsyncRead,
    AsyncWrite,
    AsyncWriteVectored,
)
from perno.io.tcp import (
    SockAddr,
    _query_local_addr,
    _query_peer_addr,
)
from perno.io.traits import Io
from perno.sys.posix import errno_val
from perno.sys.socket import (
    AF_UNIX,
    MSG_DONTWAIT,
    MSG_NOSIGNAL,
    SCM_RIGHTS,
    SHUT_RD,
    SHUT_RDWR,
    SHUT_WR,
    SOCK_CLOEXEC_LINUX,
    SOCK_NONBLOCK_LINUX,
    SOCK_STREAM,
    SOL_SOCKET,
    bind as sys_bind,
    close as sys_close,
    cmsg_align,
    cmsg_data,
    cmsg_firsthdr,
    cmsg_len,
    cmsg_space,
    cmsghdr,
    cmsghdr_len,
    cmsghdr_level,
    cmsghdr_type,
    fcntl,
    iovec,
    listen as sys_listen,
    make_cmsghdr,
    msghdr,
    msghdr_linux,
    msghdr_macos,
    recvmsg as sys_recvmsg,
    sendmsg as sys_sendmsg,
    set_nonblocking,
    set_nosigpipe,
    shutdown as sys_shutdown,
    socket as sys_socket,
    socketpair as sys_socketpair,
)


comptime MAX_SCM_RIGHTS_FDS: Int = 28
"""Maximum file descriptors transferred in a single stack-buffered `SCM_RIGHTS` message."""

comptime _SCM_CTRL_U64_WORDS: Int = 16
comptime _SCM_CTRL_RECV_U64_WORDS: Int = 256
comptime _SCM_CTRL_RECV_BUF_BYTES: Int = _SCM_CTRL_RECV_U64_WORDS * 8
comptime _MSG_CTRUNC: c_int = 0x20 if CompilationTarget.is_macos() else 0x8
comptime _UNIX_SEND_FLAGS: c_int = (
    c_int(0) if CompilationTarget.is_macos() else MSG_NOSIGNAL
)
comptime _UNIX_F_SETFD: c_int = 2
comptime _UNIX_FD_CLOEXEC: c_int = 1


@inline(.always)
def _build_unix_cmsg_msghdr(
    iov_ptr: MutPointer[iovec, MutUnsafeUntrackedOrigin],
    ctrl_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ctrl_len: Int,
) -> msghdr:
    """Constructs a platform-native `msghdr` with one `iovec` and ancillary `msg_control`.
    """
    comptime if CompilationTarget.is_macos():
        var m = msghdr_macos()
        m.msg_iov = Optional(iov_ptr)
        m.msg_iovlen = c_int(1)
        m.msg_control = Optional(ctrl_ptr)
        m.msg_controllen = c_uint(ctrl_len)
        return rebind[msghdr](m).copy()
    else:
        var m = msghdr_linux()
        m.msg_iov = Optional(iov_ptr)
        m.msg_iovlen = c_size_t(1)
        m.msg_control = Optional(ctrl_ptr)
        m.msg_controllen = c_size_t(ctrl_len)
        return rebind[msghdr](m).copy()


@inline(.always)
def _extract_msghdr_controllen(msg: msghdr) -> Int:
    comptime if CompilationTarget.is_macos():
        return Int(rebind[msghdr_macos](msg).msg_controllen)
    else:
        return Int(rebind[msghdr_linux](msg).msg_controllen)


@inline(.always)
def _extract_msghdr_flags(msg: msghdr) -> c_int:
    comptime if CompilationTarget.is_macos():
        return rebind[msghdr_macos](msg).msg_flags
    else:
        return rebind[msghdr_linux](msg).msg_flags


def _parse_scm_rights_fds(
    msg_ptr: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    out_fds: Span[mut=True, Int32, _],
) raises IoError -> Int:
    """Extracts `SCM_RIGHTS` FDs from a received `msghdr`, setting `FD_CLOEXEC` and preventing leaks.
    """
    var actual_ctrl_len = _extract_msghdr_controllen(msg_ptr[])
    var flags = _extract_msghdr_flags(msg_ptr[])
    var out_cap = len(out_fds)
    var written = 0
    var overflow = False
    var hdr_aligned = cmsg_align(size_of[cmsghdr]())

    if case .some(first_ptr) = cmsg_firsthdr(msg_ptr):
        var ctrl_base = first_ptr.unsafe_bitcast[UInt8]()
        var offset = 0
        while offset + size_of[cmsghdr]() <= actual_ctrl_len:
            var cur = ctrl_base.unsafe_offset(offset).unsafe_bitcast[cmsghdr]()
            var clen = cmsghdr_len(cur[])
            if clen < size_of[cmsghdr]():
                break
            var cmsg_end = offset + clen
            var truncated_cmsg = False
            if cmsg_end > actual_ctrl_len:
                cmsg_end = actual_ctrl_len
                truncated_cmsg = True
                overflow = True
            if (
                cmsghdr_level(cur[]) == SOL_SOCKET
                and cmsghdr_type(cur[]) == SCM_RIGHTS
            ):
                var data_start = offset + hdr_aligned
                if cmsg_end > data_start:
                    var data_bytes = cmsg_end - data_start
                    var num_fds = data_bytes // size_of[c_int]()
                    var data_ptr = cmsg_data(cur).unsafe_bitcast[c_int]()
                    for i in range(num_fds):
                        var rfd = data_ptr[unsafe_offset=i]
                        if rfd >= 0:
                            _ = fcntl(rfd, _UNIX_F_SETFD, _UNIX_FD_CLOEXEC)
                        if (
                            written < out_cap
                            and (flags & _MSG_CTRUNC) == 0
                            and not truncated_cmsg
                        ):
                            out_fds[written] = Int32(rfd)
                            written += 1
                        else:
                            if rfd >= 0:
                                _ = sys_close(rfd)
                            overflow = True
            if truncated_cmsg:
                break
            offset += cmsg_align(clen)

    if (flags & _MSG_CTRUNC) != 0 or overflow:
        for i in range(written):
            if out_fds[i] >= 0:
                _ = sys_close(c_int(out_fds[i]))
                out_fds[i] = -1
        raise IoError.NO_BUFS
    if written == 0:
        raise IoError.IO
    return written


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


struct UnixListener(Movable):
    """Monomorphized non-blocking `AF_UNIX` stream listener (`Int32` FDs, `2.3`).
    """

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
    def bind[
        I: Io
    ](
        mut io: I,
        path: StringSpan,
        backlog: Int32 = 128,
    ) raises IoError -> UnixListener:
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

            return UnixListener(Int32(raw_fd), addr)
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def local_addr(self) raises IoError -> SockAddr:
        if self.addr.is_unix():
            return self.addr.copy()
        return _query_local_addr(self.fd)

    def accept[I: Io](mut self, mut io: I) raises IoError -> UnixStream:
        """Accepts the next incoming Unix domain stream connection."""
        var client_fd = io.io_accept(self.fd)
        return UnixStream(client_fd)

    @inline(.always)
    def accept_stoppable[
        I: Io
    ](mut self, mut io: I, stop_token: StopToken) raises IoError -> UnixStream:
        """Accepts the next connection or raises `IoError.STOPPED` / `IoError.CANCELED`.
        """
        var client_fd = io.io_accept_stoppable(self.fd, stop_token)
        return UnixStream(client_fd)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingUnixListener[
        io_origin=io_origin, I=I
    ]:
        """Moves this listener into a linear `with` guard closing the FD on exit.
        """
        var l = UnixListener(self.fd, self.addr)
        l._closed = self._closed
        return ClosingUnixListener[io_origin=io_origin, I=I](l^, io)

    def close[I: Io](deinit self, mut io: I) raises IoError:
        if not self._closed:
            io.io_close(self.fd)


struct UnixStream(
    AsyncClose, AsyncRead, AsyncWrite, AsyncWriteVectored, Movable
):
    """Monomorphized non-blocking `AF_UNIX` stream socket (`Int32` FDs, `2.3`).
    """

    var fd: Int32
    var _closed: Bool

    def __init__(out self, fd: Int32):
        self.fd = fd
        self._closed = False

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self._closed = move._closed

    @staticmethod
    def from_fd(fd: Int32) -> Self:
        return Self(fd)

    @staticmethod
    def connect[
        I: Io
    ](mut io: I, path: StringSpan) raises IoError -> UnixStream:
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

            var typed_fd = Int32(raw_fd)
            var sa = addr.storage.copy()
            var addr_ptr = (
                Pointer(to=sa)
                .unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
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
            return UnixStream(typed_fd)
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def pair[I: Io](mut io: I) raises IoError -> Tuple[UnixStream, UnixStream]:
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
            var a = UnixStream(Int32(sv[0]))
            var b = UnixStream(Int32(sv[1]))
            return (a^, b^)
        else:
            raise IoError.NOT_SUPPORTED

    def local_addr(self) raises IoError -> SockAddr:
        return _query_local_addr(self.fd)

    def peer_addr(self) raises IoError -> SockAddr:
        return _query_peer_addr(self.fd)

    def shutdown(mut self, how: Int32 = Int32(SHUT_WR)) raises IoError:
        """Performs socket half-close (`SHUT_RD`, `SHUT_WR`, `SHUT_RDWR`)."""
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
        io.io_shutdown(self.fd, how)

    @inline(.always)
    def shutdown_write[I: Io](mut self, mut io: I) raises IoError:
        io.io_shutdown(self.fd, Int32(SHUT_WR))

    @inline(.always)
    def shutdown_read[I: Io](mut self, mut io: I) raises IoError:
        io.io_shutdown(self.fd, Int32(SHUT_RD))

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
        return self.recv(io, buf.unsafe_ptr(), len(buf))

    @inline(.always)
    def read[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
        """`AsyncRead` conformance delegating to `io.io_recv`."""
        return self.recv(io, buf.unsafe_ptr(), len(buf))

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

    def recv_exact[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) raises IoError:
        var got = 0
        var base_ptr = buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        while got < length:
            var ptr = base_ptr.unsafe_offset(got)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_recv(self.fd, ptr, length - got)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n <= 0:
                raise IoError.EOF
            got += n

    @inline(.always)
    def recv_exact[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError:
        self.recv_exact(io, buf.unsafe_ptr(), len(buf))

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

    @inline(.always)
    def write[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        """`AsyncWrite` conformance delegating to `io.io_send`."""
        return self.send(
            io, data.unsafe_ptr().unsafe_mut_cast[False](), len(data)
        )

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

    @inline(.always)
    def flush[I: Io](mut self, mut io: I) raises IoError:
        """`AsyncWrite` flush (no-op on unbuffered `UnixStream`)."""
        pass

    def write_vectored[
        I: Io
    ](mut self, mut io: I, iovs: Span[iovec, _]) raises IoError -> Int:
        """`AsyncWriteVectored` conformance via `io.io_writev` (0 heap allocs).
        """
        return self.write_vectored_with(io, iovs, None, StopToken())

    def write_vectored_with[
        I: Io
    ](
        mut self,
        mut io: I,
        iovs: Span[iovec, _],
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Vectored write via `io.io_writev_with` honoring `timeout` and `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var n_iov = len(iovs)
        if n_iov == 0:
            return 0
        var local_iov = Array[iovec, 16](fill=iovec())
        var cnt = 0
        var k = 0
        while k < n_iov and cnt < 16:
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

    def write_chain_with[
        I: Io
    ](
        mut self,
        mut io: I,
        mut chain: BufChain,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        """Drains `chain` via vectored `io.io_writev_with` under a single shared deadline and `stop_token`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if chain.is_empty():
            return 0
        var deadline_ns: Optional[UInt64] = None
        if case .some(dur) = timeout:
            deadline_ns = Optional(io.io_now_ns() + dur.as_ns())
        var total = 0
        var iov_buf = Array[iovec, 16](fill=iovec())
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
            var cnt = chain.fill_iovecs(iov_ptr, 16)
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
        """Drains `chain` via vectored `io.io_writev`."""
        return self.write_chain_with(io, chain, None, StopToken())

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

    def send_fds[
        I: Io
    ](mut self, mut io: I, fds: Span[Int32, _], tag: UInt8 = 1) raises IoError:
        """Sends `fds` (1..28 descriptors) with a 1-byte `tag` via `SCM_RIGHTS` (`0` heap allocs).
        """
        if self._closed:
            raise IoError.BADF
        if io.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        var n_fds = len(fds)
        if n_fds <= 0 or n_fds > MAX_SCM_RIGHTS_FDS:
            raise IoError.INVAL
        for i in range(n_fds):
            if fds[i] < 0:
                raise IoError.BADF
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var payload = tag
            var payload_ptr = (
                Pointer(to=payload)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var iov = iovec(Optional(payload_ptr), c_size_t(1))
            var ctrl = Array[UInt64, _SCM_CTRL_U64_WORDS](fill=UInt64(0))
            var ctrl_len = cmsg_space(n_fds * size_of[c_int]())
            var ctrl_ptr = (
                ctrl.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var msg = _build_unix_cmsg_msghdr(iov_ptr, ctrl_ptr, ctrl_len)
            var msg_ptr = Pointer(to=msg).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            if case .some(cmsg) = cmsg_firsthdr(msg_ptr):
                cmsg[] = make_cmsghdr(
                    cmsg_len(n_fds * size_of[c_int]()), SOL_SOCKET, SCM_RIGHTS
                )
                var data_ptr = cmsg_data(cmsg).unsafe_bitcast[c_int]()
                for i in range(n_fds):
                    data_ptr[unsafe_offset=i] = c_int(fds[i])
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](payload_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](iov_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctrl_ptr)
            var sent = io.io_send_to(self.fd, msg_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctrl_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](iov_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](payload_ptr)
            deinit(msg^)
            deinit(ctrl^)
            deinit(iov^)
            _ = payload
            if sent <= 0:
                raise IoError.PIPE
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def send_fd[
        I: Io
    ](mut self, mut io: I, fd: Int32, tag: UInt8 = 1) raises IoError:
        """Sends a single file descriptor `fd` with 1-byte `tag` via `SCM_RIGHTS` (`0` heap allocs).
        """
        var one: Array[Int32, 1] = [fd]
        self.send_fds(io, Span(one), tag)
        deinit(one^)

    def try_send_fd(mut self, fd: Int32, tag: UInt8 = 1) raises IoError -> Bool:
        """Non-blocking single-attempt `SCM_RIGHTS` send; returns `False` on `EAGAIN`/`EWOULDBLOCK`.
        """
        if self._closed or fd < 0:
            raise IoError.BADF
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var payload = tag
            var payload_ptr = (
                Pointer(to=payload)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var iov = iovec(Optional(payload_ptr), c_size_t(1))
            var ctrl = Array[UInt64, _SCM_CTRL_U64_WORDS](fill=UInt64(0))
            var ctrl_len = cmsg_space(size_of[c_int]())
            var ctrl_ptr = (
                ctrl.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var msg = _build_unix_cmsg_msghdr(iov_ptr, ctrl_ptr, ctrl_len)
            var msg_ptr = Pointer(to=msg).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            if case .some(cmsg) = cmsg_firsthdr(msg_ptr):
                cmsg[] = make_cmsghdr(
                    cmsg_len(size_of[c_int]()), SOL_SOCKET, SCM_RIGHTS
                )
                var data_ptr = cmsg_data(cmsg).unsafe_bitcast[c_int]()
                data_ptr[unsafe_offset=0] = c_int(fd)
            while True:
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](payload_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](iov_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](ctrl_ptr)
                var n = sys_sendmsg(
                    c_int(self.fd), msg_ptr, _UNIX_SEND_FLAGS | MSG_DONTWAIT
                )
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](ctrl_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](iov_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](payload_ptr)
                if n > 0:
                    deinit(msg^)
                    deinit(ctrl^)
                    deinit(iov^)
                    _ = payload
                    return True
                if n == 0:
                    deinit(msg^)
                    deinit(ctrl^)
                    deinit(iov^)
                    _ = payload
                    raise IoError.PIPE
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    deinit(msg^)
                    deinit(ctrl^)
                    deinit(iov^)
                    _ = payload
                    return False
                deinit(msg^)
                deinit(ctrl^)
                deinit(iov^)
                _ = payload
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def recv_fds[
        I: Io
    ](
        mut self, mut io: I, out_fds: Span[mut=True, Int32, _]
    ) raises IoError -> Tuple[Int, UInt8]:
        """Receives up to `len(out_fds)` (`<= 28`) file descriptors via `SCM_RIGHTS`, returning `(count, tag)` (`0` heap allocs).
        """
        if self._closed:
            raise IoError.BADF
        if io.io_is_simulated():
            raise IoError.NOT_SUPPORTED
        var cap = len(out_fds)
        if cap <= 0 or cap > MAX_SCM_RIGHTS_FDS:
            raise IoError.INVAL
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var tag_byte: UInt8 = 0
            var tag_ptr = (
                Pointer(to=tag_byte)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var iov = iovec(Optional(tag_ptr), c_size_t(1))
            var ctrl = Array[UInt64, _SCM_CTRL_RECV_U64_WORDS](fill=UInt64(0))
            var ctrl_len = _SCM_CTRL_RECV_BUF_BYTES
            var ctrl_ptr = (
                ctrl.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var msg = _build_unix_cmsg_msghdr(iov_ptr, ctrl_ptr, ctrl_len)
            var msg_ptr = Pointer(to=msg).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](tag_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](iov_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctrl_ptr)
            var n = io.io_recv_from(self.fd, msg_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctrl_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](iov_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](tag_ptr)
            if n == 0:
                deinit(msg^)
                deinit(ctrl^)
                deinit(iov^)
                raise IoError.EOF
            var count = _parse_scm_rights_fds(msg_ptr, out_fds)
            var out_tag = tag_byte
            deinit(msg^)
            deinit(ctrl^)
            deinit(iov^)
            return (count, out_tag)
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def recv_fd_with_tag[
        I: Io
    ](mut self, mut io: I) raises IoError -> Tuple[Int32, UInt8]:
        """Receives a single `SCM_RIGHTS` file descriptor and its 1-byte `tag` (`0` heap allocs).
        """
        var one = Array[Int32, 1](fill=Int32(-1))
        var res = self.recv_fds(io, Span(one))
        var fd = one[0]
        deinit(one^)
        return (fd, res[1])

    @inline(.always)
    def recv_fd[I: Io](mut self, mut io: I) raises IoError -> Int32:
        """Receives a single `SCM_RIGHTS` file descriptor (`0` heap allocs)."""
        return self.recv_fd_with_tag(io)[0]

    def try_recv_fd(mut self) raises IoError -> Optional[Int32]:
        """Non-blocking single-attempt `SCM_RIGHTS` receive; returns `None` on `EAGAIN`/`EWOULDBLOCK`.
        """
        if self._closed:
            raise IoError.BADF
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var tag_byte: UInt8 = 0
            var tag_ptr = (
                Pointer(to=tag_byte)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var iov = iovec(Optional(tag_ptr), c_size_t(1))
            var ctrl = Array[UInt64, _SCM_CTRL_RECV_U64_WORDS](fill=UInt64(0))
            var ctrl_len = _SCM_CTRL_RECV_BUF_BYTES
            var ctrl_ptr = (
                ctrl.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var msg = _build_unix_cmsg_msghdr(iov_ptr, ctrl_ptr, ctrl_len)
            var msg_ptr = Pointer(to=msg).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            while True:
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](tag_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](iov_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](ctrl_ptr)
                var n = sys_recvmsg(c_int(self.fd), msg_ptr, MSG_DONTWAIT)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](ctrl_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](iov_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](tag_ptr)
                if n == 0:
                    deinit(msg^)
                    deinit(ctrl^)
                    deinit(iov^)
                    _ = tag_byte
                    raise IoError.EOF
                if n > 0:
                    var one = Array[Int32, 1](fill=Int32(-1))
                    _ = _parse_scm_rights_fds(msg_ptr, Span(one))
                    var fd = one[0]
                    deinit(one^)
                    deinit(msg^)
                    deinit(ctrl^)
                    deinit(iov^)
                    _ = tag_byte
                    return Optional(fd)
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    deinit(msg^)
                    deinit(ctrl^)
                    deinit(iov^)
                    _ = tag_byte
                    return None
                deinit(msg^)
                deinit(ctrl^)
                deinit(iov^)
                _ = tag_byte
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingUnixStream[
        io_origin=io_origin, I=I
    ]:
        """Moves this stream into a linear `with` guard closing the FD on exit.
        """
        var s = UnixStream(self.fd)
        s._closed = self._closed
        return ClosingUnixStream[io_origin=io_origin, I=I](s^, io)

    def close[I: Io](deinit self, mut io: I) raises IoError:
        if not self._closed:
            io.io_close(self.fd)


struct UnixStreamHandle[origin: MutOrigin](TrivialRegisterPassable):
    """Zero-cost 8-byte `[]`-free forwarding view over a guarded `UnixStream` (`11.4`).

    Supports both `stream.send_all(io, ...)` (zero `[]` derefs!) and legacy
    `stream[].send_all(io, ...)` via `__getitem__` with identical register ABI.
    """

    var _ptr: MutPointer[UnixStream, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[UnixStream, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] UnixStream:
        return self._ptr[]

    @inline(.always)
    def fd(self) -> Int32:
        return self._ptr[].fd

    @inline(.always)
    def local_addr(self) raises IoError -> SockAddr:
        return self._ptr[].local_addr()

    @inline(.always)
    def peer_addr(self) raises IoError -> SockAddr:
        return self._ptr[].peer_addr()

    @inline(.always)
    def shutdown(self, how: Int32 = Int32(SHUT_WR)) raises IoError:
        self._ptr[].shutdown(how)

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
    def recv_exact[
        I: Io
    ](self, mut io: I, buf: MutPointer[UInt8, _], length: Int) raises IoError:
        self._ptr[].recv_exact(io, buf, length)

    @inline(.always)
    def recv_exact[
        I: Io
    ](self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError:
        self._ptr[].recv_exact(io, buf)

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
    def flush[I: Io](self, mut io: I) raises IoError:
        self._ptr[].flush(io)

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
    def send_fds[
        I: Io
    ](self, mut io: I, fds: Span[Int32, _], tag: UInt8 = 1) raises IoError:
        self._ptr[].send_fds(io, fds, tag)

    @inline(.always)
    def send_fd[
        I: Io
    ](self, mut io: I, fd: Int32, tag: UInt8 = 1) raises IoError:
        self._ptr[].send_fd(io, fd, tag)

    @inline(.always)
    def try_send_fd(self, fd: Int32, tag: UInt8 = 1) raises IoError -> Bool:
        return self._ptr[].try_send_fd(fd, tag)

    @inline(.always)
    def recv_fds[
        I: Io
    ](
        self, mut io: I, out_fds: Span[mut=True, Int32, _]
    ) raises IoError -> Tuple[Int, UInt8]:
        return self._ptr[].recv_fds(io, out_fds)

    @inline(.always)
    def recv_fd_with_tag[
        I: Io
    ](self, mut io: I) raises IoError -> Tuple[Int32, UInt8]:
        return self._ptr[].recv_fd_with_tag(io)

    @inline(.always)
    def recv_fd[I: Io](self, mut io: I) raises IoError -> Int32:
        return self._ptr[].recv_fd(io)

    @inline(.always)
    def try_recv_fd(self) raises IoError -> Optional[Int32]:
        return self._ptr[].try_recv_fd()


struct UnixListenerHandle[origin: MutOrigin](TrivialRegisterPassable):
    """Zero-cost 8-byte `[]`-free forwarding view over a guarded `UnixListener` (`11.4`).
    """

    var _ptr: MutPointer[UnixListener, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[UnixListener, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] UnixListener:
        return self._ptr[]

    @inline(.always)
    def fd(self) -> Int32:
        return self._ptr[].fd

    @inline(.always)
    def local_addr(self) raises IoError -> SockAddr:
        return self._ptr[].local_addr()

    @inline(.always)
    def accept[I: Io](self, mut io: I) raises IoError -> UnixStream:
        return self._ptr[].accept(io)

    @inline(.always)
    def accept_stoppable[
        I: Io
    ](self, mut io: I, stop_token: StopToken) raises IoError -> UnixStream:
        return self._ptr[].accept_stoppable(io, stop_token)


struct ClosingUnixStream[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingUnixStream must be consumed via a `with` statement (e.g. `with"
        " conn^.closing(io) as stream:` so the socket FD is closed on normal"
        " and `raise` exits)"
    ),
    Movable,
):
    """Linear, origin-tracked `with` guard closing `UnixStream` on exit."""

    var stream: UnixStream
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var stream: UnixStream,
        ref[Self.io_origin] io: Self.I,
    ):
        var s = UnixStream(stream.fd)
        s._closed = stream._closed
        self.stream = s^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> UnixStreamHandle[origin_of(self.stream)] __accesses(
        none Self.io_origin
    ):
        return UnixStreamHandle[origin_of(self.stream)](Pointer(to=self.stream))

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
        """Explicitly consumes and closes this linear Unix stream handle."""
        if not self.stream._closed:
            var fd = self.stream.fd
            self._io[].io_close(fd)


struct ClosingUnixListener[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingUnixListener must be consumed via a `with` statement (e.g."
        " `with listener^.closing(io) as l:` so the listener FD is closed on"
        " normal and `raise` exits)"
    ),
    Movable,
):
    """Linear, origin-tracked `with` guard closing `UnixListener` on exit."""

    var listener: UnixListener
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var listener: UnixListener,
        ref[Self.io_origin] io: Self.I,
    ):
        var l = UnixListener(listener.fd, listener.addr)
        l._closed = listener._closed
        self.listener = l^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> UnixListenerHandle[origin_of(self.listener)] __accesses(
        none Self.io_origin
    ):
        return UnixListenerHandle[origin_of(self.listener)](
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
        """Explicitly consumes and closes this linear Unix listener handle."""
        if not self.listener._closed:
            var fd = self.listener.fd
            self._io[].io_close(fd)
