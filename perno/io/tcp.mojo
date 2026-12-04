"""Layer 5 monomorphized TCP APIs (`SockAddr`, `TcpListener`, `TcpStream`, `RecvStream`) and Layer 0 Senders."""

from std.builtin.rebind import downcast
from std.collections import Array
from std.ffi import c_int, c_uint
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    forget_deinit,
)
from std.sys import CompilationTarget, inlined_assembly, size_of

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
from perno.core.traits import OperationState, Receiver, Sender
from perno.io.traits import Io, take_proactor_lease_or_raise
from perno.proactor.traits import Proactor
from perno.sys.linux_uring import IORING_CQE_F_MORE, IORING_CQE_F_NOTIF
from perno.sys.posix import errno_val
from perno.sys.socket import (
    AF_INET,
    SOCK_STREAM,
    bind as sys_bind,
    close as sys_close,
    getsockname,
    listen as sys_listen,
    make_sockaddr_in_ipv4,
    ntohl,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_reuseport,
    set_tcp_nodelay,
    sockaddr_in,
    sockaddr_in_linux,
    sockaddr_in_macos,
    sockaddr_in_port,
    sockaddr_storage,
    socket as sys_socket,
)


# ===-----------------------------------------------------------------------===#
# `SockAddr` Platform-Normalized Address Wrapper
# ===-----------------------------------------------------------------------===#


struct SockAddr(Copyable, Defaultable, Equatable, Movable, Writable):
    """OS-normalized `sockaddr_storage` + length wrapper (IPv4 / IPv6 / Unix).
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
    def parse(text: StringSpan) raises IoError -> Self:
        """Zero-allocation IPv4 `a.b.c.d:port` parser."""
        var bytes = text.as_bytes()
        var n = len(bytes)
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

    @inline(.always)
    def port(self) -> UInt16:
        var sa_ptr = Pointer(to=self.storage).unsafe_bitcast[sockaddr_in]()
        return sockaddr_in_port(sa_ptr[])

    @inline(.always)
    def family(self) -> UInt16:
        comptime if CompilationTarget.is_macos():
            return UInt16(self.storage.ss_family)
        else:
            return self.storage.ss_family

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        if self.addr_len != other.addr_len or self.family() != other.family():
            return False
        if self.family() == UInt16(AF_INET):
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
        if self.family() == UInt16(AF_INET):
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
        else:
            writer.write(
                "SockAddr(family=",
                self.family(),
                ", port=",
                self.port(),
                ", len=",
                self.addr_len,
                ")",
            )


def _fd_to_int32[Fd: TrivialRegisterPassable](fd: Fd) -> Int32:
    comptime if Fd == Int32:
        return rebind[Int32](fd)
    elif Fd == UInt:
        return Int32(rebind[UInt](fd))
    else:
        return rebind[Int32](fd)


def _int32_to_fd[Fd: TrivialRegisterPassable](fd: Int32) -> Fd:
    comptime if Fd == Int32:
        return rebind[Fd](fd)
    elif Fd == UInt:
        return rebind[Fd](UInt(Int(fd)))
    else:
        return rebind[Fd](fd)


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


# ===-----------------------------------------------------------------------===#
# Layer-0 P2300 Senders & OperationStates (Zero Vtables)
# ===-----------------------------------------------------------------------===#


struct AcceptOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var listen_fd: Self.P.Fd
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        listen_fd: Self.P.Fd,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.ACCEPT, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.listen_fd = listen_fd
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, _int32_to_fd[Self.P.Fd](res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct AcceptSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Self.P.Fd
    comptime Error = IoError
    comptime OpState[R: Receiver] = AcceptOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var listen_fd: Self.P.Fd

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        listen_fd: Self.P.Fd,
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
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var has_recv: Bool
    var addr: SockAddr
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        addr: SockAddr,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.CONNECT, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.has_recv = True
        self.addr = addr.copy()
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
            .unsafe_origin_cast[ImmUntrackedOrigin]()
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
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, NoneType())

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct ConnectSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = ConnectOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var addr: SockAddr

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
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
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var fd: Self.P.Fd
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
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
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, Int(res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct RecvSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Self.P.Fd,
        buf: Span[mut=True, UInt8, _],
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        self.length = len(buf)

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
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
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var bgid: UInt16
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        bgid: UInt16,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.RECV_BUFFERED, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
            if res < 0:
                r^.set_error(worker, IoError(res))
                return
            try:
                var lease = take_proactor_lease_or_raise(
                    self_ptr[].proactor, self_ptr[].bgid, res, flags
                )
                comptime if conforms_to(Self.R, StopTokenProvider):
                    if (
                        Pointer(to=self_ptr[]._stop_slot._tok)
                        .unsafe_bitcast[StopToken]()[]
                        .stop_requested()
                    ):
                        lease^.release(self_ptr[].proactor[])
                        r^.set_error(worker, IoError.CANCELED)
                        return
                r^.set_value(worker, lease^)
            except err:
                r^.set_error(worker, err)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct RecvBufferedSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = BufLease
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvBufferedOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var bgid: UInt16

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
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
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var buf: ImmPointer[UInt8, ImmUntrackedOrigin]
    var length: Int
    var fd: Self.P.Fd
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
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
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if (
            hdr_ptr[].state != OpStateCode.DONE
            and hdr_ptr[].state != OpStateCode.WAIT_NOTIF
        ):
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
            if final_res < 0:
                r^.set_error(worker, IoError(final_res))
            else:
                r^.set_value(worker, Int(final_res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct SendSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = SendOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: ImmPointer[UInt8, ImmUntrackedOrigin]
    var length: Int

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Self.P.Fd,
        data: Span[UInt8, _],
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = (
            data.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        self.length = len(data)

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Self.P.Fd,
        data: StringSpan,
    ):
        var sp = data.as_bytes()
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = (
            sp.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        self.length = len(sp)

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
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
    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var lease: MaybeUninit[BufLease]
    var fd: Self.P.Fd
    var has_lease: Bool
    var has_recv: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        var lease: BufLease,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.SEND, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.lease = MaybeUninit[BufLease](lease^)
        self.fd = fd
        self.has_lease = True
        self.has_recv = True
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var self_ptr = ctx.unsafe_bitcast[Self]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        if (
            hdr_ptr[].state != OpStateCode.DONE
            and hdr_ptr[].state != OpStateCode.WAIT_NOTIF
        ):
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            self_ptr[].proactor[].submit_cancel(hdr_ptr)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        var lp = self.lease.unsafe_ptr()
        var buf_ptr = (
            lp[]
            .ptr.unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        var buf_len = lp[].len
        self.proactor[].submit_send(hdr_ptr, self.fd, buf_ptr, buf_len, worker)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                self.header.state != OpStateCode.DONE
                and self.has_recv
                and self._stop_slot.stop_possible()
            ):
                _ = self._stop_slot.register(worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
        if self_ptr[].has_lease:
            self_ptr[].has_lease = False
            var l = self_ptr[].lease.unsafe_ptr().unsafe_take_pointee()
            l^.release(self_ptr[].proactor[])
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].recv.unsafe_ptr().unsafe_take_pointee()
            var final_res = self_ptr[].header.res
            if final_res < 0:
                r^.set_error(worker, IoError(final_res))
            else:
                r^.set_value(worker, Int(final_res))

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


struct SendLeaseSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = SendLeaseOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var lease: MaybeUninit[BufLease]
    var has_lease: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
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
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var has_recv: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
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
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[IntrusiveOpHeader]()
        )
        self.proactor[].submit_close(hdr_ptr, self.fd, worker)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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


struct CloseSender[P: Proactor](Sender):
    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = CloseOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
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
    var owner: MutOpaquePointer[MutUntrackedOrigin]
    var on_fire: def(
        MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
    ) thin -> None

    def __init__(out self):
        self.hdr = IntrusiveOpHeader(OpKind.TIMEOUT, Self._cb)
        self.owner = MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8)
        self.on_fire = Self._noop

    @staticmethod
    def _noop(o: MutOpaquePointer[MutUntrackedOrigin], mut w: WorkerHandle):
        pass

    @staticmethod
    def _cb(
        hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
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
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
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
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUntrackedOrigin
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
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
                    MutUntrackedOrigin
                ]()
            )
        sp[]._try_complete(worker)

    @staticmethod
    def _on_timeout(
        owner: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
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
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
            MutUntrackedOrigin
        ]()
        var tnode = Pointer(to=self.timer_node).unsafe_origin_cast[
            MutUntrackedOrigin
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


struct RecvTimeoutSender[P: Proactor](Sender, StopAwareSender):
    """Zero-allocation `recv` sender with `TimingWheel` cancellation timeout."""

    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvTimeoutOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Self.P.Fd,
        buf: Span[mut=True, UInt8, _],
        timeout_ns: UInt64,
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        self.length = len(buf)
        self.timeout_ns = timeout_ns

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Self.P.Fd,
        buf: Span[mut=True, UInt8, _],
        timeout: Duration,
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.fd = fd
        self.buf = buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        self.length = len(buf)
        self.timeout_ns = timeout.as_ns()

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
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
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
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
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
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
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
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
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        if not sp[].timer_done:
            sp[].timer_done = True
            worker.cancel_timer(
                Pointer(to=sp[].timer_node).unsafe_origin_cast[
                    MutUntrackedOrigin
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
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
                    MutUntrackedOrigin
                ]()
            )
        sp[]._try_complete(worker)

    @staticmethod
    def _on_timeout(
        owner: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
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
        if self.stopped:
            if self.io_res > 0:
                try:
                    var late_lease = take_proactor_lease_or_raise(
                        self.proactor, self.bgid, self.io_res, self.io_flags
                    )
                    late_lease^.release(self.proactor[])
                except:
                    pass
            r^.set_stopped(worker)
            return
        if self.timed_out:
            if self.io_res > 0:
                try:
                    var late_lease = take_proactor_lease_or_raise(
                        self.proactor, self.bgid, self.io_res, self.io_flags
                    )
                    late_lease^.release(self.proactor[])
                except:
                    pass
            r^.set_error(worker, IoError.TIMED_OUT)
            return
        if self.io_res < 0:
            r^.set_error(worker, IoError(self.io_res))
            return
        try:
            var lease = take_proactor_lease_or_raise(
                self.proactor, self.bgid, self.io_res, self.io_flags
            )
            r^.set_value(worker, lease^)
        except err:
            r^.set_error(worker, err)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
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
            MutUntrackedOrigin
        ]()
        var tnode = Pointer(to=self.timer_node).unsafe_origin_cast[
            MutUntrackedOrigin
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


struct RecvBufferedTimeoutSender[P: Proactor](Sender, StopAwareSender):
    """Zero-allocation buffered `recv` sender with `TimingWheel` timeout returning `BufLease`.
    """

    comptime Value = BufLease
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvBufferedTimeoutOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var bgid: UInt16
    var timeout_ns: UInt64

    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Self.P.Fd,
        timeout_ns: UInt64,
        bgid: UInt16 = 0,
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.fd = fd
        self.bgid = bgid
        self.timeout_ns = timeout_ns

    @inline(.always)
    def __init__(
        out self,
        mut proactor: Self.P,
        fd: Self.P.Fd,
        timeout: Duration,
        bgid: UInt16 = 0,
    ):
        self.proactor = Pointer(to=proactor).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.fd = fd
        self.bgid = bgid
        self.timeout_ns = timeout.as_ns()

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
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
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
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


# ===-----------------------------------------------------------------------===#
# Layer-5 Monomorphized `TcpListener[Fd]`, `TcpStream[Fd]`, `RecvStream[Fd]`
# ===-----------------------------------------------------------------------===#


struct TcpListener[Fd: TrivialRegisterPassable = Int32](Movable):
    """Monomorphized non-blocking TCP listener supporting Layer 0 Senders & Layer 5 `Io`.
    """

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
    def bind(
        addr: SockAddr, reuse_port: Bool = True, backlog: Int32 = 128
    ) raises IoError -> Self:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_fd = sys_socket(AF_INET, SOCK_STREAM, 0)
            if raw_fd < 0:
                raise IoError.from_errno(errno_val())
            _ = set_reuseaddr(raw_fd, True)
            if reuse_port:
                _ = set_reuseport(raw_fd, True)
            _ = set_nonblocking(raw_fd)
            _ = set_nosigpipe(raw_fd, True)
            _ = set_tcp_nodelay(raw_fd, True)

            var sa = addr.copy()
            var rc_b = sys_bind(
                raw_fd,
                Pointer(to=sa.storage).unsafe_bitcast[NoneType](),
                c_uint(sa.addr_len),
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

            var bound = _query_local_addr(Int32(raw_fd))
            return Self(_int32_to_fd[Self.Fd](Int32(raw_fd)), bound)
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
    ) raises IoError -> TcpListener[I.Fd]:
        """Binds a non-blocking TCP listener via `io` (supports both POSIX backends and `SimProactor` DST).
        """
        var bound = io.io_tcp_bind(
            addr.storage, addr.addr_len, reuse_port, backlog
        )
        return TcpListener[I.Fd](bound[0], SockAddr(bound[1], bound[2]))

    def local_addr(self) raises IoError -> SockAddr:
        if self.addr.port() != UInt16(0):
            return self.addr.copy()
        return _query_local_addr(_fd_to_int32(self.fd))

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingListener[
        io_origin=io_origin, I=I
    ] where (I.Fd == Self.Fd):
        """Moves this listener into a linear `with` guard closing the FD on normal and `raise` exits.
        """
        var l = TcpListener[I.Fd](rebind[I.Fd](self.fd), self.addr)
        l._closed = self._closed
        return ClosingListener[io_origin=io_origin, I=I](l^, io)

    def accept_sender[
        P: Proactor
    ](self, mut proactor: P) -> AcceptSender[P] where P.Fd == Self.Fd:
        var pp = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
        return AcceptSender[P](pp, rebind[P.Fd](self.fd))

    def accept[
        I: Io
    ](mut self, mut io: I) raises IoError -> TcpStream[Self.Fd] where (
        I.Fd == Self.Fd
    ):
        var client_fd = io.io_accept(rebind[I.Fd](self.fd))
        return TcpStream[Self.Fd](rebind[Self.Fd](client_fd))

    @inline(.always)
    def accept_stoppable[
        I: Io
    ](mut self, mut io: I, stop_token: StopToken) raises IoError -> TcpStream[
        Self.Fd
    ] where (I.Fd == Self.Fd):
        """Accepts the next connection or raises `IoError.STOPPED` / `IoError.CANCELED` when `stop_token` triggers.
        """
        var client_fd = io.io_accept_stoppable(
            rebind[I.Fd](self.fd), stop_token
        )
        return TcpStream[Self.Fd](rebind[Self.Fd](client_fd))

    def close[
        I: Io
    ](deinit self, mut io: I) raises IoError where I.Fd == Self.Fd:
        if not self._closed:
            io.io_close(rebind[I.Fd](self.fd))


struct TcpStream[Fd: TrivialRegisterPassable = Int32](Movable):
    """Monomorphized TCP stream supporting Layer 0 Senders & Layer 5 `Io`."""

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
    ](mut io: I, addr: SockAddr) raises IoError -> TcpStream[I.Fd]:
        """Connects a TCP stream via `io` (supports both POSIX backends and `SimProactor` DST).
        """
        var fd = io.io_tcp_connect(addr.storage, addr.addr_len)
        return TcpStream[I.Fd](fd)

    def recv_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) -> RecvSender[P] where (P.Fd == Self.Fd):
        var pp = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
        return RecvSender[P](
            pp,
            rebind[P.Fd](self.fd),
            buf.unsafe_origin_cast[MutUntrackedOrigin](),
            length,
        )

    @inline(.always)
    def recv_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: Span[mut=True, UInt8, _],
    ) -> RecvSender[
        P
    ] where (P.Fd == Self.Fd):
        return RecvSender[P](proactor, rebind[P.Fd](self.fd), buf)

    def recv_buffered_sender[
        P: Proactor
    ](self, mut proactor: P, bgid: UInt16 = 0) -> RecvBufferedSender[P] where (
        P.Fd == Self.Fd
    ):
        var pp = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
        return RecvBufferedSender[P](pp, rebind[P.Fd](self.fd), bgid)

    def recv_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: Span[mut=True, UInt8, _],
        timeout_ns: UInt64,
    ) -> RecvTimeoutSender[P] where (P.Fd == Self.Fd):
        return RecvTimeoutSender[P](
            proactor, rebind[P.Fd](self.fd), buf, timeout_ns
        )

    @inline(.always)
    def recv_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: Span[mut=True, UInt8, _],
        timeout: Duration,
    ) -> RecvTimeoutSender[P] where (P.Fd == Self.Fd):
        return RecvTimeoutSender[P](
            proactor, rebind[P.Fd](self.fd), buf, timeout
        )

    def recv_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: MutPointer[UInt8, _],
        length: Int,
        timeout_ns: UInt64,
    ) -> RecvTimeoutSender[P] where (P.Fd == Self.Fd):
        var pp = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
        return RecvTimeoutSender[P](
            pp,
            rebind[P.Fd](self.fd),
            buf.unsafe_origin_cast[MutUntrackedOrigin](),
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
    ) -> RecvTimeoutSender[P] where (P.Fd == Self.Fd):
        return self.recv_timeout_sender(proactor, buf, length, timeout.as_ns())

    def recv_buffered_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        timeout_ns: UInt64,
        bgid: UInt16 = 0,
    ) -> RecvBufferedTimeoutSender[P] where (P.Fd == Self.Fd):
        return RecvBufferedTimeoutSender[P](
            proactor, rebind[P.Fd](self.fd), timeout_ns, bgid
        )

    @inline(.always)
    def recv_buffered_timeout_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        timeout: Duration,
        bgid: UInt16 = 0,
    ) -> RecvBufferedTimeoutSender[P] where (P.Fd == Self.Fd):
        return RecvBufferedTimeoutSender[P](
            proactor, rebind[P.Fd](self.fd), timeout, bgid
        )

    def send_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) -> SendSender[P] where (P.Fd == Self.Fd):
        var pp = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
        return SendSender[P](
            pp,
            rebind[P.Fd](self.fd),
            buf.unsafe_origin_cast[ImmUntrackedOrigin](),
            length,
        )

    @inline(.always)
    def send_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        data: Span[UInt8, _],
    ) -> SendSender[P] where (
        P.Fd == Self.Fd
    ):
        return SendSender[P](proactor, rebind[P.Fd](self.fd), data)

    @inline(.always)
    def send_sender[
        P: Proactor
    ](
        self,
        mut proactor: P,
        data: StringSpan,
    ) -> SendSender[P] where (
        P.Fd == Self.Fd
    ):
        return SendSender[P](proactor, rebind[P.Fd](self.fd), data)

    def send_lease_sender[
        P: Proactor
    ](self, mut proactor: P, var lease: BufLease) -> SendLeaseSender[P] where (
        P.Fd == Self.Fd
    ):
        var pp = Pointer(to=proactor).unsafe_origin_cast[MutUntrackedOrigin]()
        return SendLeaseSender[P](pp, rebind[P.Fd](self.fd), lease^)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingStream[
        io_origin=io_origin, I=I
    ] where (I.Fd == Self.Fd):
        """Moves this stream into a linear `with` guard closing the FD on normal and `raise` exits.
        """
        var s = TcpStream[I.Fd](rebind[I.Fd](self.fd))
        s._closed = self._closed
        return ClosingStream[io_origin=io_origin, I=I](s^, io)

    @inline(.always)
    def recv_stream(self, bgid: UInt16 = 0) -> RecvStream[Self.Fd]:
        """Creates a buffered `RecvStream` over this socket (`bgid=0` default).
        """
        return RecvStream[Self.Fd](self.fd, bgid)

    def recv_stream[
        I: Io
    ](mut self, mut io: I, bgid: UInt16 = 0) -> RecvStream[Self.Fd] where (
        I.Fd == Self.Fd
    ):
        return RecvStream[Self.Fd](self.fd, bgid)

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
        return self.recv_span(io, buf)

    @inline(.always)
    def recv_span[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _]
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        var ptr = buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_recv(rebind[I.Fd](self.fd), ptr, len(buf))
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
    ) raises IoError -> Int where (I.Fd == Self.Fd):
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
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        """Receives up to `len(buf)` bytes or raises `IoError.TIMED_OUT` after `timeout_ns`.
        """
        var ptr = buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        var n = io.io_recv_timeout(
            rebind[I.Fd](self.fd), ptr, len(buf), timeout_ns
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](ptr)
        return n

    @inline(.always)
    def recv_exact[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError where (
        I.Fd == Self.Fd
    ):
        var got = 0
        var total = len(buf)
        var typed_fd = rebind[I.Fd](self.fd)
        var base_ptr = buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        while got < total:
            var ptr = base_ptr.unsafe_offset(got)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            var n = io.io_recv(typed_fd, ptr, total - got)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ptr)
            if n <= 0:
                raise IoError.EOF
            got += n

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

    def send_lease[
        I: Io
    ](mut self, mut io: I, var lease: BufLease) raises IoError -> Int where (
        I.Fd == Self.Fd
    ):
        var ptr = lease.ptr.unsafe_mut_cast[False]().unsafe_origin_cast[
            ImmUntrackedOrigin
        ]()
        var length = lease.len
        try:
            var sent = io.io_send(rebind[I.Fd](self.fd), ptr, length)
            lease^.release(io)
            return sent
        except err:
            lease^.release(io)
            raise err

    def close[
        I: Io
    ](deinit self, mut io: I) raises IoError where I.Fd == Self.Fd:
        if not self._closed:
            io.io_close(rebind[I.Fd](self.fd))


struct ClosingStream[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingStream must be consumed via a `with` statement (e.g. `with"
        " conn^.closing(io) as stream:` so the socket FD is closed on normal"
        " and `raise` exits)"
    ),
    Movable,
):
    """Linear, origin-tracked `with` guard closing `TcpStream` on normal or `raise` exit.
    """

    var stream: TcpStream[Self.I.Fd]
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__[
        Fd: TrivialRegisterPassable
    ](
        out self,
        var stream: TcpStream[Fd],
        ref[Self.io_origin] io: Self.I,
    ) where (Self.I.Fd == Fd):
        var s = TcpStream[Self.I.Fd](rebind[Self.I.Fd](stream.fd))
        s._closed = stream._closed
        self.stream = s^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> MutPointer[TcpStream[Self.I.Fd], origin_of(self.stream)] __accesses(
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


struct ClosingListener[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingListener must be consumed via a `with` statement (e.g. `with"
        " listener^.closing(io) as l:` so the listener FD is closed on normal"
        " and `raise` exits)"
    ),
    Movable,
):
    """Linear, origin-tracked `with` guard closing `TcpListener` on normal or `raise` exit.
    """

    var listener: TcpListener[Self.I.Fd]
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__[
        Fd: TrivialRegisterPassable
    ](
        out self,
        var listener: TcpListener[Fd],
        ref[Self.io_origin] io: Self.I,
    ) where (Self.I.Fd == Fd):
        var l = TcpListener[Self.I.Fd](
            rebind[Self.I.Fd](listener.fd), listener.addr
        )
        l._closed = listener._closed
        self.listener = l^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> MutPointer[
        TcpListener[Self.I.Fd], origin_of(self.listener)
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


struct RecvStream[Fd: TrivialRegisterPassable = Int32](Movable):
    """Buffered zero-copy `BufLease` stream over a connected `TcpStream`."""

    var fd: Self.Fd
    var bgid: UInt16
    var _eof: Bool
    var _canceled: Bool

    def __init__(out self, fd: Self.Fd, bgid: UInt16 = 0):
        self.fd = fd
        self.bgid = bgid
        self._eof = False
        self._canceled = False

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self.bgid = move.bgid
        self._eof = move._eof
        self._canceled = move._canceled

    @deprecated(
        "use next_scoped(io) for `while case .some(var chunk)` loops or"
        " next_or_eof(io) for direct linear BufLease"
    )
    def next[
        I: Io
    ](mut self, mut io: I) raises IoError -> Optional[BufLease] where (
        I.Fd == Self.Fd
    ):
        if self._eof or self._canceled:
            return None
        try:
            var lease = io.io_recv_buffered(rebind[I.Fd](self.fd), self.bgid)
            return Optional(lease^)
        except err:
            if err == IoError.EOF or err == IoError.CANCELED:
                self._eof = True
                return None
            raise err

    @inline(.always)
    def next_or_eof[
        I: Io
    ](mut self, mut io: I) raises IoError -> BufLease where I.Fd == Self.Fd:
        """Receives the next `BufLease` directly, raising `IoError.EOF` at end-of-stream.
        """
        if self._eof or self._canceled:
            raise IoError.EOF
        try:
            return io.io_recv_buffered(rebind[I.Fd](self.fd), self.bgid)
        except err:
            if err == IoError.EOF or err == IoError.CANCELED:
                self._eof = True
                raise IoError.EOF
            raise err

    @inline(.always)
    def next_scoped[
        io_origin: MutOrigin, //, I: Io
    ](mut self, ref[io_origin] io: I) raises IoError -> Optional[
        ScopedIoLease[io_origin=io_origin, I=I]
    ] where (I.Fd == Self.Fd):
        """Returns a `Deinitable` `Optional[ScopedIoLease]` for zero-leak `with` loops.
        """
        if self._eof or self._canceled:
            return None
        try:
            var lease = io.io_recv_buffered(rebind[I.Fd](self.fd), self.bgid)
            return Optional(ScopedIoLease[io_origin=io_origin, I=I](lease^, io))
        except err:
            if err == IoError.EOF or err == IoError.CANCELED:
                self._eof = True
                return None
            raise err

    def cancel_and_drain[I: Io](deinit self, mut io: I) where I.Fd == Self.Fd:
        pass
