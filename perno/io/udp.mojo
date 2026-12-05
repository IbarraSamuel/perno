"""Layer 5 monomorphized `UdpSocket[Fd]` API & Layer-0 proactor-backed UDP Senders (gap `2.2`)."""

from std.builtin.rebind import downcast
from std.ffi import c_int, c_size_t, c_uint
from std.memory import (
    ImmPointer,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    forget_deinit,
)
from std.sys import CompilationTarget, inlined_assembly, size_of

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
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver
from perno.io.tcp import (
    SockAddr,
    _fd_to_int32,
    _int32_to_fd,
    _query_local_addr,
)
from perno.io.traits import Io, _IoTimeoutTimerBox
from perno.proactor.traits import Proactor
from perno.sys.posix import errno_val
from perno.sys.socket import (
    AF_INET,
    IPPROTO_IP,
    SOCK_DGRAM,
    SOL_SOCKET,
    bind as sys_bind,
    close as sys_close,
    htonl,
    in_addr,
    iovec,
    msghdr,
    msghdr_linux,
    msghdr_macos,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_reuseport,
    setsockopt,
    sockaddr_storage,
    socket as sys_socket,
)


# Platform-divergent UDP multicast / broadcast socket option constants.
comptime SO_BROADCAST: c_int = 0x0020 if CompilationTarget.is_macos() else 6
comptime IP_MULTICAST_TTL: c_int = 10 if CompilationTarget.is_macos() else 33
comptime IP_MULTICAST_LOOP: c_int = 11 if CompilationTarget.is_macos() else 34
comptime IP_ADD_MEMBERSHIP: c_int = 12 if CompilationTarget.is_macos() else 35
comptime IP_DROP_MEMBERSHIP: c_int = 13 if CompilationTarget.is_macos() else 36


@fieldwise_init
struct _ip_mreq(Defaultable, TrivialRegisterPassable):
    """POSIX `struct ip_mreq` (8 bytes, align 4) for IPv4 multicast membership.
    """

    var imr_multiaddr: in_addr
    var imr_interface: in_addr

    def __init__(out self):
        self.imr_multiaddr = in_addr(0)
        self.imr_interface = in_addr(0)


@inline(.always)
def _build_udp_msghdr(
    iov_ptr: MutPointer[iovec, MutUntrackedOrigin],
    name_ptr: MutOpaquePointer[MutUntrackedOrigin],
    name_len: UInt32,
) -> msghdr:
    """Constructs a platform-native `msghdr` referencing one `iovec` and peer address buffer.
    """
    comptime if CompilationTarget.is_macos():
        var m = msghdr_macos()
        m.msg_name = Optional(name_ptr)
        m.msg_namelen = c_uint(name_len)
        m.msg_iov = Optional(iov_ptr)
        m.msg_iovlen = c_int(1)
        return rebind[msghdr](m).copy()
    else:
        var m = msghdr_linux()
        m.msg_name = Optional(name_ptr)
        m.msg_namelen = c_uint(name_len)
        m.msg_iov = Optional(iov_ptr)
        m.msg_iovlen = c_size_t(1)
        return rebind[msghdr](m).copy()


@inline(.always)
def _extract_msghdr_namelen(msg: msghdr) -> UInt32:
    """Reads `msg.msg_namelen` written back by `recvmsg` / `IORING_OP_RECVMSG`.
    """
    comptime if CompilationTarget.is_macos():
        return UInt32(rebind[msghdr_macos](msg).msg_namelen)
    else:
        return UInt32(rebind[msghdr_linux](msg).msg_namelen)


@inline(.always)
def _parse_ipv4_net_order(host: StringSpan) raises IoError -> UInt32:
    """Parses a dotted-quad IPv4 address string into network byte order."""
    var bytes = host.as_bytes()
    var n = len(bytes)
    if n == 0:
        raise IoError.INVAL
    var acc: UInt32 = 0
    var cur = 0
    var digits = 0
    var octets = 0
    for i in range(n):
        var ch = bytes[i]
        if ch >= UInt8(ord("0")) and ch <= UInt8(ord("9")):
            cur = cur * 10 + Int(ch - UInt8(ord("0")))
            digits += 1
            if cur > 255 or digits > 3:
                raise IoError.INVAL
        elif ch == UInt8(ord(".")):
            if digits == 0 or octets >= 3:
                raise IoError.INVAL
            acc = (acc << 8) | UInt32(cur)
            octets += 1
            cur = 0
            digits = 0
        else:
            raise IoError.INVAL
    if digits == 0 or octets != 3:
        raise IoError.INVAL
    acc = (acc << 8) | UInt32(cur)
    return htonl(acc)


# ===-----------------------------------------------------------------------===#
# Layer-0 Proactor-Backed UDP Senders (`ComposableSender` + `StopAwareSender`)
# ===-----------------------------------------------------------------------===#


struct RecvFromOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation proactor-backed `recvmsg` operation producing `(Int, SockAddr)`.
    """

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var src: sockaddr_storage
    var iov: iovec
    var msg: msghdr
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.RECV_FROM, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.src = sockaddr_storage()
        self.iov = iovec()
        self.msg = msghdr()
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            sp[].proactor[].submit_cancel(hdr_ptr)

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
        self.iov = iovec(
            Optional(self.buf.unsafe_bitcast[NoneType]()),
            c_size_t(self.length),
        )
        var iov_ptr = Pointer(to=self.iov).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var src_ptr = (
            Pointer(to=self.src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self.msg = _build_udp_msghdr(
            iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
        )
        var msg_ptr = Pointer(to=self.msg).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_recv_from(hdr_ptr, self.fd, msg_ptr, worker)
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
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        sp[].header.res = res
        sp[].header.flags = flags
        sp[].header.state = OpStateCode.DONE
        if sp[].has_recv:
            sp[].has_recv = False
            var r = sp[].recv.unsafe_ptr().unsafe_take_pointee()
            if sp[].stopped and res == IoError.CANCELED.code:
                r^.set_stopped(worker)
            elif res < 0:
                r^.set_error(worker, IoError(res))
            else:
                var namelen = _extract_msghdr_namelen(sp[].msg)
                r^.set_value(worker, (Int(res), SockAddr(sp[].src, namelen)))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct RecvFromSender[P: Proactor](ComposableSender, StopAwareSender):
    """Layer-0 zero-allocation proactor-backed UDP `recv_from` sender."""

    comptime Value = Tuple[Int, SockAddr]
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvFromOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int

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


struct RecvFromTimeoutOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation proactor-backed `recvmsg` with `TimingWheel` timeout."""

    var io_header: IntrusiveOpHeader
    var timer_box: _IoTimeoutTimerBox
    var timer_node: TimerNode
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64
    var src: sockaddr_storage
    var iov: iovec
    var msg: msghdr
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
        self.io_header = IntrusiveOpHeader(OpKind.RECV_FROM, Self._on_io)
        self.timer_box = _IoTimeoutTimerBox()
        self.timer_node = TimerNode()
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.timeout_ns = timeout_ns
        self.src = sockaddr_storage()
        self.iov = iovec()
        self.msg = msghdr()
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
            var namelen = _extract_msghdr_namelen(self.msg)
            r^.set_value(
                worker, (Int(self.io_res), SockAddr(self.src, namelen))
            )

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

        self.iov = iovec(
            Optional(self.buf.unsafe_bitcast[NoneType]()),
            c_size_t(self.length),
        )
        var iov_ptr = Pointer(to=self.iov).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var src_ptr = (
            Pointer(to=self.src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self.msg = _build_udp_msghdr(
            iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
        )
        var msg_ptr = Pointer(to=self.msg).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.io_header.state = OpStateCode.SUBMITTED
        self.proactor[].submit_recv_from(hdr_ptr, self.fd, msg_ptr, worker)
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


struct RecvFromTimeoutSender[P: Proactor](ComposableSender, StopAwareSender):
    """Layer-0 zero-allocation proactor-backed UDP `recv_from` sender with timeout.
    """

    comptime Value = Tuple[Int, SockAddr]
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvFromTimeoutOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64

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


struct SendToOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation proactor-backed `sendmsg` operation producing bytes sent.
    """

    var header: IntrusiveOpHeader
    var recv: MaybeUninit[Self.R]
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: ImmPointer[UInt8, ImmUntrackedOrigin]
    var length: Int
    var dst: SockAddr
    var iov: iovec
    var msg: msghdr
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        length: Int,
        dst: SockAddr,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.SEND_TO, Self._on_complete)
        self.recv = MaybeUninit[Self.R](recv^)
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.dst = dst.copy()
        self.iov = iovec()
        self.msg = msghdr()
        self.has_recv = True
        self.stopped = False
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            sp[].proactor[].submit_cancel(hdr_ptr)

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
        self.iov = iovec(
            Optional(
                self.buf.unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            ),
            c_size_t(self.length),
        )
        var iov_ptr = Pointer(to=self.iov).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var dst_ptr = (
            Pointer(to=self.dst.storage)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self.msg = _build_udp_msghdr(iov_ptr, dst_ptr, self.dst.addr_len)
        var msg_ptr = Pointer(to=self.msg).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        self.proactor[].submit_send_to(hdr_ptr, self.fd, msg_ptr, worker)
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
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        sp[].header.res = res
        sp[].header.flags = flags
        sp[].header.state = OpStateCode.DONE
        if sp[].has_recv:
            sp[].has_recv = False
            var r = sp[].recv.unsafe_ptr().unsafe_take_pointee()
            if sp[].stopped and res == IoError.CANCELED.code:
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


struct SendToSender[P: Proactor](ComposableSender, StopAwareSender):
    """Layer-0 zero-allocation proactor-backed UDP `send_to` sender."""

    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = SendToOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Self.P.Fd
    var buf: ImmPointer[UInt8, ImmUntrackedOrigin]
    var length: Int
    var dst: SockAddr

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        length: Int,
        dst: SockAddr,
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.dst = dst.copy()

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.buf, self.length, self.dst, receiver^
        )


# ===-----------------------------------------------------------------------===#
# Layer-5 `UdpSocket[Fd]` & Linear `ClosingUdpSocket`
# ===-----------------------------------------------------------------------===#


struct UdpSocket[Fd: TrivialRegisterPassable = Int32](Movable):
    """Monomorphized non-blocking UDP socket supporting Layer 5 `Io` and proactor-backed `recvmsg`/`sendmsg`.
    """

    var fd: Self.Fd
    var _bound_addr: Optional[SockAddr]
    var _peer_addr: Optional[SockAddr]
    var _closed: Bool

    def __init__(
        out self,
        fd: Self.Fd,
        bound_addr: Optional[SockAddr] = None,
        peer_addr: Optional[SockAddr] = None,
    ):
        self.fd = fd
        self._bound_addr = bound_addr.copy()
        self._peer_addr = peer_addr.copy()
        self._closed = False

    def __init__(out self, *, deinit move: Self):
        self.fd = move.fd
        self._bound_addr = move._bound_addr^
        self._peer_addr = move._peer_addr^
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
        """Creates an unbound non-blocking UDP socket routed through `io` (zero OS FD leak on `SimProactor`).
        """
        var fd = io.io_udp_unbound()
        return UdpSocket[I.Fd](fd)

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
            var bound = _query_local_addr(Int32(raw_fd))
            return Self(_int32_to_fd[Self.Fd](Int32(raw_fd)), Optional(bound^))
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def bind[
        I: Io
    ](
        mut io: I, addr: SockAddr, reuse_port: Bool = False
    ) raises IoError -> UdpSocket[I.Fd]:
        """Binds a non-blocking UDP socket via `io` (supports both POSIX backends and `SimProactor` DST).
        """
        var bound = io.io_udp_bind(addr.storage, addr.addr_len, reuse_port)
        return UdpSocket[I.Fd](bound[0], Optional(SockAddr(bound[1], bound[2])))

    def local_addr(self) raises IoError -> SockAddr:
        if case .some(ref ba) = self._bound_addr:
            return ba.copy()
        return _query_local_addr(_fd_to_int32(self.fd))

    def local_addr[
        I: Io
    ](self, mut io: I) raises IoError -> SockAddr where I.Fd == Self.Fd:
        if case .some(ref ba) = self._bound_addr:
            return ba.copy()
        var res = io.io_local_addr(rebind[I.Fd](self.fd))
        return SockAddr(res[0], res[1])

    def peer_addr[
        I: Io
    ](self, mut io: I) raises IoError -> SockAddr where I.Fd == Self.Fd:
        if case .some(ref pa) = self._peer_addr:
            return pa.copy()
        var res = io.io_peer_addr(rebind[I.Fd](self.fd))
        return SockAddr(res[0], res[1])

    # ===-------------------------------------------------------------------===#
    # Event-Driven Proactor-Backed `recv_from` / `send_to`
    # ===-------------------------------------------------------------------===#

    def recv_from[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Tuple[Int, SockAddr] where (I.Fd == Self.Fd):
        """Receives a single datagram and sender address via `io.io_recv_from` (event-driven, zero polling spin).
        """
        var buf_ptr = buf.unsafe_origin_cast[MutUntrackedOrigin]()
        var src = sockaddr_storage()
        var iov = iovec(
            Optional(buf_ptr.unsafe_bitcast[NoneType]()),
            c_size_t(length),
        )
        var iov_ptr = Pointer(to=iov).unsafe_origin_cast[MutUntrackedOrigin]()
        var src_ptr = (
            Pointer(to=src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var msg = _build_udp_msghdr(
            iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
        )
        var msg_ptr = Pointer(to=msg).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        var n = io.io_recv_from(rebind[I.Fd](self.fd), msg_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](src_ptr)
        var namelen = _extract_msghdr_namelen(msg)
        var peer = SockAddr(src, namelen)
        _ = iov
        _ = msg
        return (n, peer^)

    @inline(.always)
    def recv_from[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _]
    ) raises IoError -> Tuple[Int, SockAddr] where (I.Fd == Self.Fd):
        return self.recv_from(io, buf.unsafe_ptr(), len(buf))

    def recv_from_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        timeout: Duration,
    ) raises IoError -> Tuple[Int, SockAddr] where (I.Fd == Self.Fd):
        """Receives a single datagram with a `TimingWheel`-backed deadline (`IoError.TIMED_OUT`).
        """
        var buf_ptr = buf.unsafe_origin_cast[MutUntrackedOrigin]()
        var src = sockaddr_storage()
        var iov = iovec(
            Optional(buf_ptr.unsafe_bitcast[NoneType]()),
            c_size_t(length),
        )
        var iov_ptr = Pointer(to=iov).unsafe_origin_cast[MutUntrackedOrigin]()
        var src_ptr = (
            Pointer(to=src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var msg = _build_udp_msghdr(
            iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
        )
        var msg_ptr = Pointer(to=msg).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        var n = io.io_recv_from_timeout(
            rebind[I.Fd](self.fd), msg_ptr, timeout.as_ns()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](src_ptr)
        var namelen = _extract_msghdr_namelen(msg)
        var peer = SockAddr(src, namelen)
        _ = iov
        _ = msg
        return (n, peer^)

    @inline(.always)
    def recv_from_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        timeout: Duration,
    ) raises IoError -> Tuple[Int, SockAddr] where (I.Fd == Self.Fd):
        return self.recv_from_timeout(io, buf.unsafe_ptr(), len(buf), timeout)

    def recv_from_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Tuple[Int, SockAddr] where (I.Fd == Self.Fd):
        """Receives a single datagram cancellable via `stop_token` (`IoError.STOPPED`).
        """
        var buf_ptr = buf.unsafe_origin_cast[MutUntrackedOrigin]()
        var src = sockaddr_storage()
        var iov = iovec(
            Optional(buf_ptr.unsafe_bitcast[NoneType]()),
            c_size_t(length),
        )
        var iov_ptr = Pointer(to=iov).unsafe_origin_cast[MutUntrackedOrigin]()
        var src_ptr = (
            Pointer(to=src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var msg = _build_udp_msghdr(
            iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
        )
        var msg_ptr = Pointer(to=msg).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        var n = io.io_recv_from_stoppable(
            rebind[I.Fd](self.fd), msg_ptr, stop_token
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](src_ptr)
        var namelen = _extract_msghdr_namelen(msg)
        var peer = SockAddr(src, namelen)
        _ = iov
        _ = msg
        return (n, peer^)

    @inline(.always)
    def recv_from_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        stop_token: StopToken,
    ) raises IoError -> Tuple[Int, SockAddr] where (I.Fd == Self.Fd):
        return self.recv_from_stoppable(
            io, buf.unsafe_ptr(), len(buf), stop_token
        )

    def send_to[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        addr: SockAddr,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        """Sends a single datagram to `addr` via `io.io_send_to` (event-driven, zero polling spin).
        """
        var buf_ptr = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
        var sa = addr.copy()
        var iov = iovec(
            Optional(
                buf_ptr.unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            ),
            c_size_t(length),
        )
        var iov_ptr = Pointer(to=iov).unsafe_origin_cast[MutUntrackedOrigin]()
        var dst_ptr = (
            Pointer(to=sa.storage)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var msg = _build_udp_msghdr(iov_ptr, dst_ptr, sa.addr_len)
        var msg_ptr = Pointer(to=msg).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        var n = io.io_send_to(rebind[I.Fd](self.fd), msg_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        _ = iov
        _ = msg
        _ = sa
        return n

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

    # ===-------------------------------------------------------------------===#
    # Connected UDP (`connect` / `send` / `recv` / `recv_timeout`)
    # ===-------------------------------------------------------------------===#

    def connect[
        I: Io
    ](mut self, mut io: I, addr: SockAddr) raises IoError where I.Fd == Self.Fd:
        """Associates a default remote peer address for `send`/`recv`."""
        var sa = addr.copy()
        var addr_ptr = (
            Pointer(to=sa.storage)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](addr_ptr)
        io.io_connect(rebind[I.Fd](self.fd), addr_ptr, sa.addr_len)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](addr_ptr)
        self._peer_addr = Optional(sa^)

    @inline(.always)
    def send[
        I: Io
    ](
        mut self, mut io: I, buf: ImmPointer[UInt8, _], length: Int
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        """Sends a datagram on a connected UDP socket via `io.io_send`."""
        return io.io_send(rebind[I.Fd](self.fd), buf, length)

    @inline(.always)
    def send[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int where (
        I.Fd == Self.Fd
    ):
        return io.io_send(
            rebind[I.Fd](self.fd),
            data.unsafe_ptr().unsafe_mut_cast[False](),
            len(data),
        )

    @inline(.always)
    def send[
        I: Io
    ](mut self, mut io: I, data: StringSpan) raises IoError -> Int where (
        I.Fd == Self.Fd
    ):
        return self.send(io, data.as_bytes())

    @inline(.always)
    def recv[
        I: Io
    ](
        mut self, mut io: I, buf: MutPointer[UInt8, _], length: Int
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        """Receives a datagram on a connected UDP socket via `io.io_recv`."""
        return io.io_recv(
            rebind[I.Fd](self.fd),
            buf.unsafe_origin_cast[MutUntrackedOrigin](),
            length,
        )

    @inline(.always)
    def recv[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _]
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.recv(io, buf.unsafe_ptr(), len(buf))

    @inline(.always)
    def recv_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        timeout: Duration,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        """Receives a datagram on a connected UDP socket with deadline."""
        return io.io_recv_timeout(
            rebind[I.Fd](self.fd),
            buf.unsafe_origin_cast[MutUntrackedOrigin](),
            length,
            timeout.as_ns(),
        )

    @inline(.always)
    def recv_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        timeout: Duration,
    ) raises IoError -> Int where (I.Fd == Self.Fd):
        return self.recv_timeout(io, buf.unsafe_ptr(), len(buf), timeout)

    # ===-------------------------------------------------------------------===#
    # Broadcast & IPv4 Multicast Socket Options
    # ===-------------------------------------------------------------------===#

    def set_broadcast(self, enabled: Bool) raises IoError:
        """Enables or disables `SO_BROADCAST` on this UDP socket."""
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var val: c_int = 1 if enabled else 0
            var rc = setsockopt(
                c_int(_fd_to_int32(self.fd)),
                SOL_SOCKET,
                SO_BROADCAST,
                Pointer(to=val).unsafe_bitcast[NoneType](),
                c_uint(size_of[c_int]()),
            )
            _ = val
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    def set_multicast_loop_v4(self, enabled: Bool) raises IoError:
        """Configures `IP_MULTICAST_LOOP` for IPv4 multicast packets."""
        comptime if CompilationTarget.is_macos():
            var val: UInt8 = 1 if enabled else 0
            var rc = setsockopt(
                c_int(_fd_to_int32(self.fd)),
                IPPROTO_IP,
                IP_MULTICAST_LOOP,
                Pointer(to=val).unsafe_bitcast[NoneType](),
                c_uint(size_of[UInt8]()),
            )
            _ = val
            if rc != 0:
                raise IoError.from_errno(errno_val())
        elif CompilationTarget.is_linux():
            var val: c_int = 1 if enabled else 0
            var rc = setsockopt(
                c_int(_fd_to_int32(self.fd)),
                IPPROTO_IP,
                IP_MULTICAST_LOOP,
                Pointer(to=val).unsafe_bitcast[NoneType](),
                c_uint(size_of[c_int]()),
            )
            _ = val
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    def set_multicast_ttl_v4(self, ttl: UInt8) raises IoError:
        """Configures `IP_MULTICAST_TTL` hop limit for IPv4 multicast packets.
        """
        comptime if CompilationTarget.is_macos():
            var val = ttl
            var rc = setsockopt(
                c_int(_fd_to_int32(self.fd)),
                IPPROTO_IP,
                IP_MULTICAST_TTL,
                Pointer(to=val).unsafe_bitcast[NoneType](),
                c_uint(size_of[UInt8]()),
            )
            _ = val
            if rc != 0:
                raise IoError.from_errno(errno_val())
        elif CompilationTarget.is_linux():
            var val = c_int(Int(ttl))
            var rc = setsockopt(
                c_int(_fd_to_int32(self.fd)),
                IPPROTO_IP,
                IP_MULTICAST_TTL,
                Pointer(to=val).unsafe_bitcast[NoneType](),
                c_uint(size_of[c_int]()),
            )
            _ = val
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    def join_multicast_v4(
        self, multiaddr_host_order: UInt32, interface_host_order: UInt32 = 0
    ) raises IoError:
        """Joins an IPv4 multicast group (`IP_ADD_MEMBERSHIP`)."""
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var mreq = _ip_mreq(
                in_addr(htonl(multiaddr_host_order)),
                in_addr(htonl(interface_host_order)),
            )
            var rc = setsockopt(
                c_int(_fd_to_int32(self.fd)),
                IPPROTO_IP,
                IP_ADD_MEMBERSHIP,
                Pointer(to=mreq).unsafe_bitcast[NoneType](),
                c_uint(size_of[_ip_mreq]()),
            )
            _ = mreq
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    def join_multicast_v4(
        self, multiaddr: StringSpan, interface: StringSpan = "0.0.0.0"
    ) raises IoError:
        """Joins an IPv4 multicast group by dotted-quad address string."""
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var mreq = _ip_mreq(
                in_addr(_parse_ipv4_net_order(multiaddr)),
                in_addr(_parse_ipv4_net_order(interface)),
            )
            var rc = setsockopt(
                c_int(_fd_to_int32(self.fd)),
                IPPROTO_IP,
                IP_ADD_MEMBERSHIP,
                Pointer(to=mreq).unsafe_bitcast[NoneType](),
                c_uint(size_of[_ip_mreq]()),
            )
            _ = mreq
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    def leave_multicast_v4(
        self, multiaddr_host_order: UInt32, interface_host_order: UInt32 = 0
    ) raises IoError:
        """Leaves an IPv4 multicast group (`IP_DROP_MEMBERSHIP`)."""
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var mreq = _ip_mreq(
                in_addr(htonl(multiaddr_host_order)),
                in_addr(htonl(interface_host_order)),
            )
            var rc = setsockopt(
                c_int(_fd_to_int32(self.fd)),
                IPPROTO_IP,
                IP_DROP_MEMBERSHIP,
                Pointer(to=mreq).unsafe_bitcast[NoneType](),
                c_uint(size_of[_ip_mreq]()),
            )
            _ = mreq
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    def leave_multicast_v4(
        self, multiaddr: StringSpan, interface: StringSpan = "0.0.0.0"
    ) raises IoError:
        """Leaves an IPv4 multicast group by dotted-quad address string."""
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var mreq = _ip_mreq(
                in_addr(_parse_ipv4_net_order(multiaddr)),
                in_addr(_parse_ipv4_net_order(interface)),
            )
            var rc = setsockopt(
                c_int(_fd_to_int32(self.fd)),
                IPPROTO_IP,
                IP_DROP_MEMBERSHIP,
                Pointer(to=mreq).unsafe_bitcast[NoneType](),
                c_uint(size_of[_ip_mreq]()),
            )
            _ = mreq
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    # ===-------------------------------------------------------------------===#
    # Layer-0 Sender Constructors
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def recv_from_sender[
        P: Proactor
    ](
        self,
        proactor: MutPointer[P, MutUntrackedOrigin],
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
    ) -> RecvFromSender[P] where (P.Fd == Self.Fd):
        return RecvFromSender[P](proactor, rebind[P.Fd](self.fd), buf, length)

    @inline(.always)
    def recv_from_timeout_sender[
        P: Proactor
    ](
        self,
        proactor: MutPointer[P, MutUntrackedOrigin],
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        timeout: Duration,
    ) -> RecvFromTimeoutSender[P] where (P.Fd == Self.Fd):
        return RecvFromTimeoutSender[P](
            proactor, rebind[P.Fd](self.fd), buf, length, timeout.as_ns()
        )

    @inline(.always)
    def send_to_sender[
        P: Proactor
    ](
        self,
        proactor: MutPointer[P, MutUntrackedOrigin],
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        length: Int,
        dst: SockAddr,
    ) -> SendToSender[P] where (P.Fd == Self.Fd):
        return SendToSender[P](
            proactor, rebind[P.Fd](self.fd), buf, length, dst
        )

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingUdpSocket[
        io_origin=io_origin, I=I
    ] where (I.Fd == Self.Fd):
        """Moves this UDP socket into a linear `with` guard closing the FD on normal and `raise` exits.
        """
        var u = UdpSocket[I.Fd](
            rebind[I.Fd](self.fd), self._bound_addr, self._peer_addr
        )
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
        var u = UdpSocket[Self.I.Fd](
            rebind[Self.I.Fd](socket.fd),
            socket._bound_addr,
            socket._peer_addr,
        )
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
