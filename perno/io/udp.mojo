"""Layer 5 monomorphized `UdpSocket` & `UdpHandle` API + Layer-0 proactor-backed UDP Senders (gaps `2.2`, `11.4`, `11.8`)."""

from std.builtin.rebind import downcast
from std.collections import Array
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
    _query_local_addr,
)
from perno.io.traits import Io, _IoTimeoutTimerBox
from perno.proactor.traits import Proactor
from perno.sys.posix import errno_val
from perno.sys.socket import (
    AF_INET,
    AF_INET6,
    AF_UNIX,
    IPPROTO_IP,
    MSG_DONTWAIT,
    MSG_NOSIGNAL,
    SOCK_CLOEXEC_LINUX,
    SOCK_DGRAM,
    SOCK_NONBLOCK_LINUX,
    SOL_SOCKET,
    bind as sys_bind,
    close as sys_close,
    htonl,
    in_addr,
    iovec,
    mmsghdr,
    msghdr,
    msghdr_linux,
    msghdr_macos,
    recvmsg,
    recvmmsg,
    sendmsg,
    sendmmsg,
    set_ipv6_only,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_reuseport,
    setsockopt,
    sockaddr_storage,
    socket as sys_socket,
)


comptime UDP_BATCH_MAX: Int = 64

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
    iov_ptr: MutPointer[iovec, MutUnsafeUntrackedOrigin],
    name_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    name_len: UInt32,
    msg_flags: c_int = 0,
) -> msghdr:
    """Constructs a platform-native `msghdr` referencing one `iovec` and peer address buffer.
    """
    comptime if CompilationTarget.is_macos():
        var m = msghdr_macos()
        m.msg_name = Optional(name_ptr)
        m.msg_namelen = c_uint(name_len)
        m.msg_iov = Optional(iov_ptr)
        m.msg_iovlen = c_int(1)
        m.msg_flags = msg_flags
        return rebind[msghdr](m).copy()
    else:
        var m = msghdr_linux()
        m.msg_name = Optional(name_ptr)
        m.msg_namelen = c_uint(name_len)
        m.msg_iov = Optional(iov_ptr)
        m.msg_iovlen = c_size_t(1)
        m.msg_flags = msg_flags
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
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var src: sockaddr_storage
    var iov: iovec
    var msg: msghdr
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
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            sp[].proactor[].submit_cancel(hdr_ptr)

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
        self.iov = iovec(
            Optional(self.buf.unsafe_bitcast[NoneType]()),
            c_size_t(self.length),
        )
        var iov_ptr = Pointer(to=self.iov).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var src_ptr = (
            Pointer(to=self.src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        self.msg = _build_udp_msghdr(
            iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
        )
        var msg_ptr = Pointer(to=self.msg).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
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

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int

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


struct RecvFromTimeoutOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation proactor-backed `recvmsg` with `TimingWheel` timeout."""

    var io_header: IntrusiveOpHeader
    var timer_box: _IoTimeoutTimerBox
    var timer_node: TimerNode
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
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
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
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
            var namelen = _extract_msghdr_namelen(self.msg)
            r^.set_value(
                worker, (Int(self.io_res), SockAddr(self.src, namelen))
            )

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

        self.iov = iovec(
            Optional(self.buf.unsafe_bitcast[NoneType]()),
            c_size_t(self.length),
        )
        var iov_ptr = Pointer(to=self.iov).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var src_ptr = (
            Pointer(to=self.src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        self.msg = _build_udp_msghdr(
            iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
        )
        var msg_ptr = Pointer(to=self.msg).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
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

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var length: Int
    var timeout_ns: UInt64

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
    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var dst: SockAddr
    var iov: iovec
    var msg: msghdr
    var has_recv: Bool
    var stopped: Bool
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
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
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].stopped = True
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        if hdr_ptr[].state != OpStateCode.DONE:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            sp[].proactor[].submit_cancel(hdr_ptr)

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
        self.iov = iovec(
            Optional(
                self.buf.unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            ),
            c_size_t(self.length),
        )
        var iov_ptr = Pointer(to=self.iov).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var dst_ptr = (
            Pointer(to=self.dst.storage)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        self.msg = _build_udp_msghdr(iov_ptr, dst_ptr, self.dst.addr_len)
        var msg_ptr = Pointer(to=self.msg).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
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

    var proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]
    var length: Int
    var dst: SockAddr

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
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
# Layer-5 `UdpSocket`, `UdpHandle` & Linear `ClosingUdpSocket`
# ===-----------------------------------------------------------------------===#


struct UdpSocket(Movable):
    """Monomorphized non-blocking UDP socket supporting Layer 5 `Io`, batch `recvmmsg`/`sendmmsg`, and proactor-backed `recvmsg`/`sendmsg`.
    """

    var fd: Int32
    var _bound_addr: Optional[SockAddr]
    var _peer_addr: Optional[SockAddr]
    var _closed: Bool

    def __init__(
        out self,
        fd: Int32,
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
    def from_fd(fd: Int32) -> Self:
        return Self(fd)

    @staticmethod
    def unbound(family: Int32 = Int32(AF_INET)) raises IoError -> Self:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var domain = c_int(family)
            var sock_type = SOCK_DGRAM
            comptime if CompilationTarget.is_linux():
                sock_type |= SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX
            var raw_fd = sys_socket(domain, sock_type, 0)
            if raw_fd < 0:
                raise IoError.from_errno(errno_val())
            if domain == AF_INET6:
                _ = set_ipv6_only(raw_fd, True)
            comptime if CompilationTarget.is_macos():
                _ = set_nonblocking(raw_fd)
                _ = set_nosigpipe(raw_fd, True)
            return Self(Int32(raw_fd))
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def unbound[
        I: Io
    ](mut io: I, family: Int32 = Int32(AF_INET)) raises IoError -> UdpSocket:
        """Creates an unbound non-blocking UDP socket routed through `io` (zero OS FD leak on `SimProactor`).

        Defaults to IPv4 (`AF_INET`); pass `Int32(AF_INET6)` (or call
        `UdpSocket.unbound_v6(io)`) for IPv6.
        """
        if family == Int32(AF_INET):
            return UdpSocket(io.io_udp_unbound())
        return UdpSocket(io.io_udp_unbound_family(family))

    @staticmethod
    def unbound_v6[I: Io](mut io: I) raises IoError -> UdpSocket:
        """Creates an unbound non-blocking IPv6 UDP socket routed through `io`.
        """
        return UdpSocket.unbound(io, Int32(AF_INET6))

    @staticmethod
    def bind(addr: SockAddr, reuse_port: Bool = False) raises IoError -> Self:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var domain = c_int(addr.family())
            if domain == c_int(0):
                domain = AF_INET
            var sock_type = SOCK_DGRAM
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

            var sa = addr.copy()
            var rc = sys_bind(
                raw_fd,
                Pointer(to=sa.storage).unsafe_bitcast[NoneType](),
                c_uint(sa.addr_len),
            )
            deinit(sa^)
            if rc != 0:
                var err = IoError.from_errno(errno_val())
                _ = sys_close(raw_fd)
                raise err
            var bound = _query_local_addr(Int32(raw_fd))
            return Self(Int32(raw_fd), Optional(bound^))
        else:
            raise IoError.NOT_SUPPORTED

    @staticmethod
    def bind[
        I: Io
    ](
        mut io: I, addr: SockAddr, reuse_port: Bool = False
    ) raises IoError -> UdpSocket:
        """Binds a non-blocking UDP socket via `io` (supports both POSIX backends and `SimProactor` DST).
        """
        var bound = io.io_udp_bind(addr.storage, addr.addr_len, reuse_port)
        return UdpSocket(bound[0], Optional(SockAddr(bound[1], bound[2])))

    def local_addr(self) raises IoError -> SockAddr:
        if case .some(ref ba) = self._bound_addr:
            return ba.copy()
        return _query_local_addr(self.fd)

    def local_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        if case .some(ref ba) = self._bound_addr:
            return ba.copy()
        var res = io.io_local_addr(self.fd)
        return SockAddr(res[0], res[1])

    def peer_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        if case .some(ref pa) = self._peer_addr:
            return pa.copy()
        var res = io.io_peer_addr(self.fd)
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
    ) raises IoError -> Tuple[Int, SockAddr]:
        """Receives a single datagram and sender address via `io.io_recv_from` (event-driven, zero polling spin).
        """
        var buf_ptr = buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var src = sockaddr_storage()
        var iov = iovec(
            Optional(buf_ptr.unsafe_bitcast[NoneType]()),
            c_size_t(length),
        )
        var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var src_ptr = (
            Pointer(to=src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var msg = _build_udp_msghdr(
            iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
        )
        var msg_ptr = Pointer(to=msg).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        var n = io.io_recv_from(self.fd, msg_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](src_ptr)
        var namelen = _extract_msghdr_namelen(msg)
        var peer = SockAddr(src, namelen)
        deinit(iov^)
        deinit(msg^)
        return (n, peer^)

    @inline(.always)
    def recv_from[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _]
    ) raises IoError -> Tuple[Int, SockAddr]:
        return self.recv_from(io, buf.unsafe_ptr(), len(buf))

    def recv_from_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        timeout: Duration,
    ) raises IoError -> Tuple[Int, SockAddr]:
        """Receives a single datagram with a `TimingWheel`-backed deadline (`IoError.TIMED_OUT`).
        """
        var buf_ptr = buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var src = sockaddr_storage()
        var iov = iovec(
            Optional(buf_ptr.unsafe_bitcast[NoneType]()),
            c_size_t(length),
        )
        var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var src_ptr = (
            Pointer(to=src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var msg = _build_udp_msghdr(
            iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
        )
        var msg_ptr = Pointer(to=msg).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        var n = io.io_recv_from_timeout(self.fd, msg_ptr, timeout.as_ns())
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](src_ptr)
        var namelen = _extract_msghdr_namelen(msg)
        var peer = SockAddr(src, namelen)
        deinit(iov^)
        deinit(msg^)
        return (n, peer^)

    @inline(.always)
    def recv_from_timeout[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        timeout: Duration,
    ) raises IoError -> Tuple[Int, SockAddr]:
        return self.recv_from_timeout(io, buf.unsafe_ptr(), len(buf), timeout)

    def recv_from_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Tuple[Int, SockAddr]:
        """Receives a single datagram cancellable via `stop_token` (`IoError.STOPPED`).
        """
        var buf_ptr = buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var src = sockaddr_storage()
        var iov = iovec(
            Optional(buf_ptr.unsafe_bitcast[NoneType]()),
            c_size_t(length),
        )
        var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var src_ptr = (
            Pointer(to=src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var msg = _build_udp_msghdr(
            iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
        )
        var msg_ptr = Pointer(to=msg).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        var n = io.io_recv_from_stoppable(self.fd, msg_ptr, stop_token)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](src_ptr)
        var namelen = _extract_msghdr_namelen(msg)
        var peer = SockAddr(src, namelen)
        deinit(iov^)
        deinit(msg^)
        return (n, peer^)

    @inline(.always)
    def recv_from_stoppable[
        I: Io
    ](
        mut self,
        mut io: I,
        buf: Span[mut=True, UInt8, _],
        stop_token: StopToken,
    ) raises IoError -> Tuple[Int, SockAddr]:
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
    ) raises IoError -> Int:
        """Sends a single datagram to `addr` via `io.io_send_to` (event-driven, zero polling spin).
        """
        var buf_ptr = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        var sa = addr.copy()
        var iov = iovec(
            Optional(
                buf_ptr.unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            ),
            c_size_t(length),
        )
        var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var dst_ptr = (
            Pointer(to=sa.storage)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var msg = _build_udp_msghdr(iov_ptr, dst_ptr, sa.addr_len)
        var msg_ptr = Pointer(to=msg).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        var n = io.io_send_to(self.fd, msg_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        deinit(iov^)
        deinit(msg^)
        deinit(sa^)
        return n

    @inline(.always)
    def send_to[
        I: Io
    ](
        mut self,
        mut io: I,
        data: Span[UInt8, _],
        addr: SockAddr,
    ) raises IoError -> Int:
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
    ) raises IoError -> Int:
        return self.send_to(io, data.as_bytes(), addr)

    # ===-------------------------------------------------------------------===#
    # Batch UDP (`recvmmsg` / `sendmmsg` on Linux, bounded fallback elsewhere)
    # ===-------------------------------------------------------------------===#

    def _try_recv_from_sim[
        I: Io
    ](
        mut self, mut io: I, buf: Span[mut=True, UInt8, _]
    ) raises IoError -> Optional[Tuple[Int, SockAddr]]:
        """Non-blocking simulated UDP drain (`MSG_DONTWAIT`) that does not advance virtual time.
        """
        var buf_ptr = buf.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var src = sockaddr_storage()
        var iov = iovec(
            Optional(buf_ptr.unsafe_bitcast[NoneType]()),
            c_size_t(len(buf)),
        )
        var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var src_ptr = (
            Pointer(to=src)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var msg = _build_udp_msghdr(
            iov_ptr,
            src_ptr,
            UInt32(size_of[sockaddr_storage]()),
            msg_flags=MSG_DONTWAIT,
        )
        var msg_ptr = Pointer(to=msg).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](msg_ptr)
        var n: Int
        try:
            n = io.io_recv_from(self.fd, msg_ptr)
        except err:
            deinit(iov^)
            deinit(msg^)
            if err.is_would_block():
                return None
            raise err
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](src_ptr)
        var namelen = _extract_msghdr_namelen(msg)
        var peer = SockAddr(src, namelen)
        deinit(iov^)
        deinit(msg^)
        return Optional((n, peer^))

    def recv_batch[
        I: Io, buf_origin: MutOrigin
    ](
        mut self,
        mut io: I,
        bufs: Span[Span[mut=True, UInt8, buf_origin], _],
        out_lens: Span[mut=True, Int, _],
        out_addrs: Span[mut=True, SockAddr, _],
    ) raises IoError -> Int:
        """Receives up to `min(len(bufs), UDP_BATCH_MAX)` datagrams into caller-provided buffers (`2.2`, `alloc_spy == 0`).

        Uses Linux `recvmmsg(..., MSG_DONTWAIT, NULL)` (with cooperative `io_recv_from`
        park on empty queue), bounded non-blocking `recvmsg` loop on macOS, and
        deterministic zero-clock-advance virtual batch drain on `SimProactor`.
        """
        var n = len(bufs)
        if n == 0:
            return 0
        if len(out_lens) < n or len(out_addrs) < n:
            raise IoError.INVAL
        var cnt = n if n <= UDP_BATCH_MAX else UDP_BATCH_MAX

        if io.io_is_simulated():
            var first = self.recv_from(io, bufs[0])
            out_lens[0] = first[0]
            out_addrs[0] = first[1].copy()
            var received = 1
            while received < cnt:
                var nxt_opt = self._try_recv_from_sim(io, bufs[received])
                if case .some(var nxt) = nxt_opt^:
                    out_lens[received] = nxt[0]
                    out_addrs[received] = nxt[1].copy()
                    received += 1
                else:
                    break
            return received

        comptime if CompilationTarget.is_linux():
            var iovs = Array[iovec, UDP_BATCH_MAX](fill=iovec())
            var src_addrs = Array[sockaddr_storage, UDP_BATCH_MAX](
                fill=sockaddr_storage()
            )
            var msgs = Array[mmsghdr, UDP_BATCH_MAX](fill=mmsghdr())
            for i in range(cnt):
                var sp = bufs[i]
                var p = (
                    sp.unsafe_ptr()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                iovs[i] = iovec(Optional(p), c_size_t(len(sp)))
                var iov_p = Pointer(to=iovs[i]).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var src_p = (
                    Pointer(to=src_addrs[i])
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                var mh = msghdr_linux()
                mh.msg_name = Optional(src_p)
                mh.msg_namelen = c_uint(size_of[sockaddr_storage]())
                mh.msg_iov = Optional(iov_p)
                mh.msg_iovlen = c_size_t(1)
                msgs[i] = mmsghdr(mh^, c_uint(0), c_uint(0))

            var msgs_ptr = msgs.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var iovs_ptr = iovs.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var srcs_ptr = src_addrs.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            while True:
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](iovs_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](srcs_ptr)
                var rc = recvmmsg(
                    c_int(self.fd),
                    msgs_ptr,
                    c_uint(cnt),
                    MSG_DONTWAIT,
                    None,
                )
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](msgs_ptr)
                if rc > 0:
                    var got = Int(rc)
                    for i in range(got):
                        out_lens[i] = Int(msgs[i].msg_len)
                        out_addrs[i] = SockAddr(
                            src_addrs[i], UInt32(msgs[i].msg_hdr.msg_namelen)
                        )
                    deinit(msgs^)
                    deinit(src_addrs^)
                    deinit(iovs^)
                    return got
                if rc == 0:
                    deinit(msgs^)
                    deinit(src_addrs^)
                    deinit(iovs^)
                    return 0
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    break
                deinit(msgs^)
                deinit(src_addrs^)
                deinit(iovs^)
                raise err

            var first = self.recv_from(io, bufs[0])
            out_lens[0] = first[0]
            out_addrs[0] = first[1].copy()
            var received = 1
            if cnt > 1:
                while True:
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](iovs_ptr)
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](srcs_ptr)
                    var rc2 = recvmmsg(
                        c_int(self.fd),
                        msgs_ptr.unsafe_offset(1),
                        c_uint(cnt - 1),
                        MSG_DONTWAIT,
                        None,
                    )
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](msgs_ptr)
                    if rc2 > 0:
                        var extra = Int(rc2)
                        for j in range(extra):
                            var idx = 1 + j
                            out_lens[idx] = Int(msgs[idx].msg_len)
                            out_addrs[idx] = SockAddr(
                                src_addrs[idx],
                                UInt32(msgs[idx].msg_hdr.msg_namelen),
                            )
                        received += extra
                        break
                    if rc2 == 0:
                        break
                    var err2 = IoError.from_errno(errno_val())
                    if err2 == IoError.INTR:
                        continue
                    break
            deinit(msgs^)
            deinit(src_addrs^)
            deinit(iovs^)
            return received

        elif CompilationTarget.is_macos():
            var received = 0
            while received < cnt:
                var sp = bufs[received]
                var buf_ptr = sp.unsafe_ptr().unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var src = sockaddr_storage()
                var iov = iovec(
                    Optional(buf_ptr.unsafe_bitcast[NoneType]()),
                    c_size_t(len(sp)),
                )
                var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var src_ptr = (
                    Pointer(to=src)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                var msg = _build_udp_msghdr(
                    iov_ptr, src_ptr, UInt32(size_of[sockaddr_storage]())
                )
                var msg_ptr = (
                    Pointer(to=msg)
                    .unsafe_bitcast[msghdr]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                var n_got: Int
                var got_err = IoError.OK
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
                    ](msg_ptr)
                    n_got = recvmsg(c_int(self.fd), msg_ptr, MSG_DONTWAIT)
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
                    if n_got >= 0:
                        break
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.INTR:
                        continue
                    got_err = err
                    break
                if n_got >= 0:
                    var namelen = _extract_msghdr_namelen(msg)
                    out_lens[received] = n_got
                    out_addrs[received] = SockAddr(src, namelen)
                    deinit(iov^)
                    deinit(msg^)
                    received += 1
                    continue
                deinit(iov^)
                deinit(msg^)
                if got_err.is_would_block():
                    if received == 0:
                        var first = self.recv_from(io, bufs[0])
                        out_lens[0] = first[0]
                        out_addrs[0] = first[1].copy()
                        received = 1
                        continue
                    break
                if received > 0:
                    break
                raise got_err
            return received
        else:
            raise IoError.NOT_SUPPORTED

    def send_batch[
        I: Io, buf_origin: Origin
    ](
        mut self,
        mut io: I,
        bufs: Span[Span[UInt8, buf_origin], _],
        addrs: Span[SockAddr, _],
    ) raises IoError -> Int:
        """Sends up to `min(len(bufs), UDP_BATCH_MAX)` datagrams in one batch (`2.2`, `alloc_spy == 0`).

        Pass `len(addrs) == len(bufs)` for destination-addressed datagrams or
        an empty `addrs` span for connected UDP sockets. Uses Linux `sendmmsg`,
        bounded `sendmsg` loop fallback on macOS, and `SimProactor` virtual UDP.
        """
        var n = len(bufs)
        if n == 0:
            return 0
        var connected = len(addrs) == 0
        if not connected and len(addrs) != n:
            raise IoError.INVAL
        var cnt = n if n <= UDP_BATCH_MAX else UDP_BATCH_MAX

        if io.io_is_simulated():
            var sent = 0
            for i in range(cnt):
                if connected:
                    _ = self.send(io, bufs[i])
                else:
                    _ = self.send_to(io, bufs[i], addrs[i])
                sent += 1
            return sent

        comptime if CompilationTarget.is_linux():
            var iovs = Array[iovec, UDP_BATCH_MAX](fill=iovec())
            var dst_addrs = Array[SockAddr, UDP_BATCH_MAX](fill=SockAddr())
            var msgs = Array[mmsghdr, UDP_BATCH_MAX](fill=mmsghdr())
            for i in range(cnt):
                var sp = bufs[i]
                var p = (
                    sp.unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                iovs[i] = iovec(Optional(p), c_size_t(len(sp)))
                var iov_p = Pointer(to=iovs[i]).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var mh = msghdr_linux()
                if not connected:
                    dst_addrs[i] = addrs[i].copy()
                    var dst_p = (
                        Pointer(to=dst_addrs[i].storage)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    mh.msg_name = Optional(dst_p)
                    mh.msg_namelen = c_uint(dst_addrs[i].addr_len)
                mh.msg_iov = Optional(iov_p)
                mh.msg_iovlen = c_size_t(1)
                msgs[i] = mmsghdr(mh^, c_uint(0), c_uint(0))

            var msgs_ptr = msgs.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var iovs_ptr = iovs.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var dsts_ptr = dst_addrs.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var send_flags = MSG_DONTWAIT | MSG_NOSIGNAL
            while True:
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](iovs_ptr)
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](dsts_ptr)
                var rc = sendmmsg(
                    c_int(self.fd),
                    msgs_ptr,
                    c_uint(cnt),
                    send_flags,
                )
                inlined_assembly[
                    "",
                    NoneType,
                    constraints="r,~{memory}",
                    has_side_effect=True,
                ](msgs_ptr)
                if rc > 0:
                    var sent = Int(rc)
                    deinit(msgs^)
                    deinit(dst_addrs^)
                    deinit(iovs^)
                    return sent
                if rc == 0:
                    deinit(msgs^)
                    deinit(dst_addrs^)
                    deinit(iovs^)
                    return 0
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    break
                deinit(msgs^)
                deinit(dst_addrs^)
                deinit(iovs^)
                raise err

            if connected:
                _ = self.send(io, bufs[0])
            else:
                _ = self.send_to(io, bufs[0], addrs[0])
            var sent = 1
            if cnt > 1:
                while True:
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](iovs_ptr)
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](dsts_ptr)
                    var rc2 = sendmmsg(
                        c_int(self.fd),
                        msgs_ptr.unsafe_offset(1),
                        c_uint(cnt - 1),
                        send_flags,
                    )
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](msgs_ptr)
                    if rc2 > 0:
                        sent += Int(rc2)
                        break
                    if rc2 == 0:
                        break
                    var err2 = IoError.from_errno(errno_val())
                    if err2 == IoError.INTR:
                        continue
                    break
            deinit(msgs^)
            deinit(dst_addrs^)
            deinit(iovs^)
            return sent

        elif CompilationTarget.is_macos():
            var sent = 0
            while sent < cnt:
                var sp = bufs[sent]
                var buf_ptr = (
                    sp.unsafe_ptr()
                    .unsafe_mut_cast[True]()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                var sa = addrs[sent].copy() if not connected else SockAddr()
                var iov = iovec(Optional(buf_ptr), c_size_t(len(sp)))
                var iov_ptr = Pointer(to=iov).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var msg: msghdr
                if not connected:
                    var dst_ptr = (
                        Pointer(to=sa.storage)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    msg = _build_udp_msghdr(iov_ptr, dst_ptr, sa.addr_len)
                else:
                    var mm = msghdr_macos()
                    mm.msg_iov = Optional(iov_ptr)
                    mm.msg_iovlen = c_int(1)
                    msg = rebind[msghdr](mm).copy()
                var msg_ptr = (
                    Pointer(to=msg)
                    .unsafe_bitcast[msghdr]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                var n_sent: Int
                var send_err = IoError.OK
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
                    ](msg_ptr)
                    n_sent = sendmsg(c_int(self.fd), msg_ptr, MSG_DONTWAIT)
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](msg_ptr)
                    if n_sent >= 0:
                        break
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.INTR:
                        continue
                    send_err = err
                    break
                deinit(iov^)
                deinit(msg^)
                deinit(sa^)
                if n_sent >= 0:
                    sent += 1
                    continue
                if send_err.is_would_block():
                    if sent == 0:
                        if connected:
                            _ = self.send(io, bufs[0])
                        else:
                            _ = self.send_to(io, bufs[0], addrs[0])
                        sent = 1
                        continue
                    break
                if sent > 0:
                    break
                raise send_err
            return sent
        else:
            raise IoError.NOT_SUPPORTED

    def send_batch[
        I: Io, buf_origin: Origin
    ](
        mut self,
        mut io: I,
        bufs: Span[Span[UInt8, buf_origin], _],
        addr: SockAddr,
    ) raises IoError -> Int:
        """Convenience overload sending all datagrams in `bufs` to the same destination `addr` (`2.2`, `alloc_spy == 0`).
        """
        var n = len(bufs)
        if n == 0:
            return 0
        var cnt = n if n <= UDP_BATCH_MAX else UDP_BATCH_MAX
        var dsts = Array[SockAddr, UDP_BATCH_MAX](fill=addr.copy())
        var sent = self.send_batch(io, bufs[0:cnt], Span(dsts)[0:cnt])
        deinit(dsts^)
        return sent

    # ===-------------------------------------------------------------------===#
    # Connected UDP (`connect` / `send` / `recv` / `recv_timeout`)
    # ===-------------------------------------------------------------------===#

    def connect[I: Io](mut self, mut io: I, addr: SockAddr) raises IoError:
        """Associates a default remote peer address for `send`/`recv`."""
        var sa = addr.copy()
        var addr_ptr = (
            Pointer(to=sa.storage)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](addr_ptr)
        io.io_connect(self.fd, addr_ptr, sa.addr_len)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](addr_ptr)
        self._peer_addr = Optional(sa^)

    @inline(.always)
    def send[
        I: Io
    ](
        mut self, mut io: I, buf: ImmPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        """Sends a datagram on a connected UDP socket via `io.io_send`."""
        return io.io_send(self.fd, buf, length)

    @inline(.always)
    def send[
        I: Io
    ](mut self, mut io: I, data: Span[UInt8, _]) raises IoError -> Int:
        return io.io_send(
            self.fd,
            data.unsafe_ptr().unsafe_mut_cast[False](),
            len(data),
        )

    @inline(.always)
    def send[
        I: Io
    ](mut self, mut io: I, data: StringSpan) raises IoError -> Int:
        return self.send(io, data.as_bytes())

    @inline(.always)
    def recv[
        I: Io
    ](
        mut self, mut io: I, buf: MutPointer[UInt8, _], length: Int
    ) raises IoError -> Int:
        """Receives a datagram on a connected UDP socket via `io.io_recv`."""
        return io.io_recv(
            self.fd,
            buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            length,
        )

    @inline(.always)
    def recv[
        I: Io
    ](mut self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Int:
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
    ) raises IoError -> Int:
        """Receives a datagram on a connected UDP socket with deadline."""
        return io.io_recv_timeout(
            self.fd,
            buf.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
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
    ) raises IoError -> Int:
        return self.recv_timeout(io, buf.unsafe_ptr(), len(buf), timeout)

    # ===-------------------------------------------------------------------===#
    # Broadcast & IPv4 Multicast Socket Options
    # ===-------------------------------------------------------------------===#

    def set_broadcast(self, enabled: Bool) raises IoError:
        """Enables or disables `SO_BROADCAST` on this UDP socket."""
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var val: c_int = 1 if enabled else 0
            var rc = setsockopt(
                c_int(self.fd),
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
                c_int(self.fd),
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
                c_int(self.fd),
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
                c_int(self.fd),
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
                c_int(self.fd),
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
                c_int(self.fd),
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
                c_int(self.fd),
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
                c_int(self.fd),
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
                c_int(self.fd),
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
        proactor: MutPointer[P, MutUnsafeUntrackedOrigin],
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) -> RecvFromSender[P]:
        return RecvFromSender[P](proactor, self.fd, buf, length)

    @inline(.always)
    def recv_from_timeout_sender[
        P: Proactor
    ](
        self,
        proactor: MutPointer[P, MutUnsafeUntrackedOrigin],
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout: Duration,
    ) -> RecvFromTimeoutSender[P]:
        return RecvFromTimeoutSender[P](
            proactor, self.fd, buf, length, timeout.as_ns()
        )

    @inline(.always)
    def send_to_sender[
        P: Proactor
    ](
        self,
        proactor: MutPointer[P, MutUnsafeUntrackedOrigin],
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        dst: SockAddr,
    ) -> SendToSender[P]:
        return SendToSender[P](proactor, self.fd, buf, length, dst)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingUdpSocket[
        io_origin=io_origin, I=I
    ]:
        """Moves this UDP socket into a linear `with` guard closing the FD on normal and `raise` exits.
        """
        var u = UdpSocket(self.fd, self._bound_addr, self._peer_addr)
        u._closed = self._closed
        return ClosingUdpSocket[io_origin=io_origin, I=I](u^, io)

    def close[I: Io](deinit self, mut io: I) raises IoError:
        if not self._closed:
            io.io_close(self.fd)


struct UdpHandle[origin: MutOrigin](TrivialRegisterPassable):
    """Zero-cost 8-byte `[]`-free forwarding view over a guarded `UdpSocket` (`11.4`).

    Supports both `sock.send_to(io, ...)` (zero `[]` derefs!) and legacy
    `sock[].send_to(io, ...)` via `__getitem__` with identical register ABI.
    """

    var _ptr: MutPointer[UdpSocket, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[UdpSocket, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] UdpSocket:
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
    def peer_addr[I: Io](self, mut io: I) raises IoError -> SockAddr:
        return self._ptr[].peer_addr(io)

    @inline(.always)
    def recv_from[
        I: Io
    ](
        self, mut io: I, buf: MutPointer[UInt8, _], length: Int
    ) raises IoError -> Tuple[Int, SockAddr]:
        return self._ptr[].recv_from(io, buf, length)

    @inline(.always)
    def recv_from[
        I: Io
    ](self, mut io: I, buf: Span[mut=True, UInt8, _]) raises IoError -> Tuple[
        Int, SockAddr
    ]:
        return self._ptr[].recv_from(io, buf)

    @inline(.always)
    def recv_from_timeout[
        I: Io
    ](
        self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        timeout: Duration,
    ) raises IoError -> Tuple[Int, SockAddr]:
        return self._ptr[].recv_from_timeout(io, buf, length, timeout)

    @inline(.always)
    def recv_from_timeout[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], timeout: Duration
    ) raises IoError -> Tuple[Int, SockAddr]:
        return self._ptr[].recv_from_timeout(io, buf, timeout)

    @inline(.always)
    def recv_from_stoppable[
        I: Io
    ](
        self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Tuple[Int, SockAddr]:
        return self._ptr[].recv_from_stoppable(io, buf, length, stop_token)

    @inline(.always)
    def recv_from_stoppable[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], stop_token: StopToken
    ) raises IoError -> Tuple[Int, SockAddr]:
        return self._ptr[].recv_from_stoppable(io, buf, stop_token)

    @inline(.always)
    def send_to[
        I: Io
    ](
        self,
        mut io: I,
        buf: ImmPointer[UInt8, _],
        length: Int,
        addr: SockAddr,
    ) raises IoError -> Int:
        return self._ptr[].send_to(io, buf, length, addr)

    @inline(.always)
    def send_to[
        I: Io
    ](
        self, mut io: I, data: Span[UInt8, _], addr: SockAddr
    ) raises IoError -> Int:
        return self._ptr[].send_to(io, data, addr)

    @inline(.always)
    def send_to[
        I: Io
    ](self, mut io: I, data: StringSpan, addr: SockAddr) raises IoError -> Int:
        return self._ptr[].send_to(io, data, addr)

    @inline(.always)
    def recv_batch[
        I: Io, buf_origin: MutOrigin
    ](
        self,
        mut io: I,
        bufs: Span[Span[mut=True, UInt8, buf_origin], _],
        out_lens: Span[mut=True, Int, _],
        out_addrs: Span[mut=True, SockAddr, _],
    ) raises IoError -> Int:
        return self._ptr[].recv_batch(io, bufs, out_lens, out_addrs)

    @inline(.always)
    def send_batch[
        I: Io, buf_origin: Origin
    ](
        self,
        mut io: I,
        bufs: Span[Span[UInt8, buf_origin], _],
        addrs: Span[SockAddr, _],
    ) raises IoError -> Int:
        return self._ptr[].send_batch(io, bufs, addrs)

    @inline(.always)
    def send_batch[
        I: Io, buf_origin: Origin
    ](
        self,
        mut io: I,
        bufs: Span[Span[UInt8, buf_origin], _],
        addr: SockAddr,
    ) raises IoError -> Int:
        return self._ptr[].send_batch(io, bufs, addr)

    @inline(.always)
    def connect[I: Io](self, mut io: I, addr: SockAddr) raises IoError:
        self._ptr[].connect(io, addr)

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
    def recv_timeout[
        I: Io
    ](
        self,
        mut io: I,
        buf: MutPointer[UInt8, _],
        length: Int,
        timeout: Duration,
    ) raises IoError -> Int:
        return self._ptr[].recv_timeout(io, buf, length, timeout)

    @inline(.always)
    def recv_timeout[
        I: Io
    ](
        self, mut io: I, buf: Span[mut=True, UInt8, _], timeout: Duration
    ) raises IoError -> Int:
        return self._ptr[].recv_timeout(io, buf, timeout)

    @inline(.always)
    def set_broadcast(self, enabled: Bool) raises IoError:
        self._ptr[].set_broadcast(enabled)

    @inline(.always)
    def set_multicast_loop_v4(self, enabled: Bool) raises IoError:
        self._ptr[].set_multicast_loop_v4(enabled)

    @inline(.always)
    def set_multicast_ttl_v4(self, ttl: UInt8) raises IoError:
        self._ptr[].set_multicast_ttl_v4(ttl)

    @inline(.always)
    def join_multicast_v4(
        self, multiaddr_host_order: UInt32, interface_host_order: UInt32 = 0
    ) raises IoError:
        self._ptr[].join_multicast_v4(
            multiaddr_host_order, interface_host_order
        )

    @inline(.always)
    def join_multicast_v4(
        self, multiaddr: StringSpan, interface: StringSpan = "0.0.0.0"
    ) raises IoError:
        self._ptr[].join_multicast_v4(multiaddr, interface)

    @inline(.always)
    def leave_multicast_v4(
        self, multiaddr_host_order: UInt32, interface_host_order: UInt32 = 0
    ) raises IoError:
        self._ptr[].leave_multicast_v4(
            multiaddr_host_order, interface_host_order
        )

    @inline(.always)
    def leave_multicast_v4(
        self, multiaddr: StringSpan, interface: StringSpan = "0.0.0.0"
    ) raises IoError:
        self._ptr[].leave_multicast_v4(multiaddr, interface)

    @inline(.always)
    def recv_from_sender[
        P: Proactor
    ](
        self,
        proactor: MutPointer[P, MutUnsafeUntrackedOrigin],
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) -> RecvFromSender[P]:
        return self._ptr[].recv_from_sender[P](proactor, buf, length)

    @inline(.always)
    def recv_from_timeout_sender[
        P: Proactor
    ](
        self,
        proactor: MutPointer[P, MutUnsafeUntrackedOrigin],
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout: Duration,
    ) -> RecvFromTimeoutSender[P]:
        return self._ptr[].recv_from_timeout_sender[P](
            proactor, buf, length, timeout
        )

    @inline(.always)
    def send_to_sender[
        P: Proactor
    ](
        self,
        proactor: MutPointer[P, MutUnsafeUntrackedOrigin],
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        dst: SockAddr,
    ) -> SendToSender[P]:
        return self._ptr[].send_to_sender[P](proactor, buf, length, dst)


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

    var socket: UdpSocket
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var socket: UdpSocket,
        ref[Self.io_origin] io: Self.I,
    ):
        var u = UdpSocket(socket.fd, socket._bound_addr, socket._peer_addr)
        u._closed = socket._closed
        self.socket = u^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> UdpHandle[origin_of(self.socket)] __accesses(none Self.io_origin):
        return UdpHandle[origin_of(self.socket)](Pointer(to=self.socket))

    @inline(.always)
    def __exit__(deinit self):
        if not self.socket._closed:
            var fd = self.socket.fd
            try:
                self._io[].io_close(fd)
            except:
                pass

    @inline(.always)
    def close(deinit self) raises IoError:
        """Explicitly consumes and closes this linear UDP socket guard."""
        if not self.socket._closed:
            var fd = self.socket.fd
            self._io[].io_close(fd)
