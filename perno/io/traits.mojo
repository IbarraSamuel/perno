"""Layer 5 monomorphized Zig-style `Io` capability trait, `EagerIo`, `ProactorIo`, `IoGroup`, and `IoSelect`.

Locked Decision 5 (LD-5):
  Zero ambient TLS. Every I/O operation receives `mut io: I` (where `I: Io`)
  explicitly in registers, with zero vtable dispatch.
"""

from std.atomic import Atomic
from std.builtin.rebind import downcast, rebind_var
from std.collections import List
from std.ffi import c_int, c_size_t, c_uint, external_call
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
from std.sys import CompilationTarget, inlined_assembly, size_of

from perno.core.combinators import IoSelect as CoreIoSelect
from perno.core.combinators import SelectValue, WithStopToken
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    IntrusiveOpQueue,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.linear import BufLease
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import BufferRecycler, OperationState, Receiver, Sender
from perno.core.waker import WaitNode
from perno.proactor import DefaultProactor
from perno.proactor.linux_epoll import EpollProactor
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor
from perno.proactor.windows_iocp import WindowsIocpProactor
from perno.sched.worker import CoreShard
from perno.sys.linux_uring import IORING_CQE_F_MORE, IORING_CQE_F_NOTIF
from perno.sys.posix import errno_val
from perno.sys.socket import (
    AF_INET,
    MSG_NOSIGNAL,
    SO_ERROR,
    SOCK_STREAM,
    SOL_SOCKET,
    accept,
    bind as sys_bind,
    close,
    connect,
    f_fullfsync,
    fsync,
    getsockname,
    getsockopt,
    listen as sys_listen,
    make_sockaddr_in_ipv4,
    open_file,
    pread,
    pwrite,
    recv,
    send,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_reuseport,
    set_tcp_nodelay,
    sockaddr_in,
    sockaddr_in_port,
    sockaddr_storage,
    socket as sys_socket,
)


comptime IoSpawnEntryFn = def(
    MutOpaquePointer[MutUntrackedOrigin],
    MutOpaquePointer[MutUntrackedOrigin],
) thin -> None


@inline(.always)
def _traits_int32_to_fd[Fd: TrivialRegisterPassable](fd: Int32) -> Fd:
    comptime if Fd == Int32:
        return rebind[Fd](fd)
    elif Fd == UInt:
        return rebind[Fd](UInt(Int(fd)))
    else:
        return rebind[Fd](fd)


def _posix_tcp_bind[
    Fd: TrivialRegisterPassable
](
    addr_storage: sockaddr_storage,
    addr_len: UInt32,
    reuse_port: Bool,
    backlog: Int32,
) raises IoError -> Tuple[Fd, sockaddr_storage, UInt32]:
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

        var sa = addr_storage.copy()
        var rc_b = sys_bind(
            raw_fd,
            Pointer(to=sa).unsafe_bitcast[NoneType](),
            c_uint(addr_len),
        )
        _ = sa
        if rc_b != 0:
            var err = IoError.from_errno(errno_val())
            _ = close(raw_fd)
            raise err

        if sys_listen(raw_fd, c_int(backlog)) != 0:
            var err = IoError.from_errno(errno_val())
            _ = close(raw_fd)
            raise err

        var bound_sa = sockaddr_storage()
        var bound_len = c_uint(size_of[sockaddr_storage]())
        var g_rc = getsockname(
            raw_fd,
            Pointer(to=bound_sa).unsafe_bitcast[NoneType](),
            Pointer(to=bound_len),
        )
        if g_rc != 0:
            var err = IoError.from_errno(errno_val())
            _ = close(raw_fd)
            raise err
        return (
            _traits_int32_to_fd[Fd](Int32(raw_fd)),
            bound_sa^,
            UInt32(bound_len),
        )
    else:
        raise IoError.NOT_SUPPORTED


def _posix_tcp_connect[
    I: Io
](
    mut io: I,
    addr_storage: sockaddr_storage,
    addr_len: UInt32,
) raises IoError -> I.Fd:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var raw_fd = sys_socket(AF_INET, SOCK_STREAM, 0)
        if raw_fd < 0:
            raise IoError.from_errno(errno_val())
        _ = set_nonblocking(raw_fd)
        _ = set_nosigpipe(raw_fd, True)
        _ = set_tcp_nodelay(raw_fd, True)

        var typed_fd = _traits_int32_to_fd[I.Fd](Int32(raw_fd))
        var sa = addr_storage.copy()
        var addr_ptr = (
            Pointer(to=sa)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUntrackedOrigin]()
        )
        try:
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](addr_ptr)
            io.io_connect(typed_fd, addr_ptr, addr_len)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](addr_ptr)
        except err:
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](addr_ptr)
            _ = sa
            try:
                io.io_close(typed_fd)
            except:
                _ = close(raw_fd)
            raise err
        _ = sa
        return typed_fd
    else:
        raise IoError.NOT_SUPPORTED


def _posix_file_open[
    Fd: TrivialRegisterPassable
](path: String, flags: c_int, mode: c_int = 0o644) raises IoError -> Fd:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var raw_fd = open_file(path, flags, mode)
        if raw_fd < 0:
            raise IoError.from_errno(errno_val())
        return _traits_int32_to_fd[Fd](Int32(raw_fd))
    else:
        raise IoError.NOT_SUPPORTED


struct _IoTimeoutTimerBox(Defaultable, not Movable):
    """Offset-0 `IntrusiveOpHeader` overlay for `_IoRecvTimeoutOp`."""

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


struct _IoRecvTimeoutOp[P: Proactor, R: Receiver](not Movable, OperationState):
    """Zero-allocation cancel/stop-aware `recv` with `TimingWheel` deadline."""

    var io_header: IntrusiveOpHeader
    var timer_box: _IoTimeoutTimerBox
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
        self.timer_box = _IoTimeoutTimerBox()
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


struct _IoRecvTimeoutSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoRecvTimeoutOp[Self.P, R]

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


struct _IoAcceptOp[P: Proactor, R: Receiver](not Movable, OperationState):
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
                r^.set_value(worker, _traits_int32_to_fd[Self.P.Fd](res))

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct _IoAcceptSender[P: Proactor](Sender, StopAwareSender):
    comptime Value = Self.P.Fd
    comptime Error = IoError
    comptime OpState[R: Receiver] = _IoAcceptOp[Self.P, R]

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


# ===-----------------------------------------------------------------------===#
# Monomorphized `trait Io`
# ===-----------------------------------------------------------------------===#


trait Io(BufferRecycler):
    """Zero-vtable Zig-style monomorphized I/O capability passed explicitly in registers.

    Refines `BufferRecycler` so linear `BufLease` values can be released or
    scoped directly through any `io: I` (`lease^.release(io)` or
    `with lease^.scope(io) as data:`).
    """

    comptime Fd: TrivialRegisterPassable

    def worker[origin: MutOrigin](ref[origin] self) -> ref[origin] WorkerHandle:
        ...

    def supports_concurrency(self) -> Bool:
        ...

    def async_op[S: Sender](mut self, var sender: S) raises IoError -> S.Value:
        ...

    def async_run[F: def(mut Self) -> None](mut self, var f: F):
        ...

    def async_run[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        ...

    def concurrent[F: def(mut Self) -> None](mut self, var f: F) raises IoError:
        ...

    def concurrent[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        ...

    def io_spawn_raw(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUntrackedOrigin],
    ) raises IoError:
        ...

    def io_await_wait_node(
        mut self, node: MutPointer[WaitNode, MutUntrackedOrigin]
    ) raises IoError:
        ...

    def io_yield(mut self) raises IoError:
        ...

    def io_accept(mut self, listen_fd: Self.Fd) raises IoError -> Self.Fd:
        ...

    def io_connect(
        mut self,
        fd: Self.Fd,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
    ) raises IoError:
        ...

    def io_recv(
        mut self,
        fd: Self.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        ...

    def io_recv_buffered(
        mut self, fd: Self.Fd, bgid: UInt16
    ) raises IoError -> BufLease:
        ...

    def io_send(
        mut self,
        fd: Self.Fd,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        ...

    def io_recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        ...

    @inline(.always)
    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self.io_recycle_buf(bgid, bid, flags)

    def io_file_read(
        mut self,
        fd: Self.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        ...

    def io_file_write(
        mut self,
        fd: Self.Fd,
        buf: ImmPointer[UInt8, _],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        ...

    def io_fsync(mut self, fd: Self.Fd, full_sync: Bool) raises IoError:
        ...

    def io_close(mut self, fd: Self.Fd) raises IoError:
        ...

    def io_sleep_ns(mut self, delay_ns: UInt64) raises IoError:
        ...

    @inline(.always)
    def sleep(mut self, duration: Duration) raises IoError:
        """Sleeps for `duration` using the backend's monotonic or simulated clock.
        """
        self.io_sleep_ns(duration.as_ns())

    @inline(.always)
    def yield_now(mut self) raises IoError:
        """Cooperatively yields execution to other ready tasks on this shard."""
        self.io_yield()

    @inline(.always)
    def io_tcp_bind(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
    ) raises IoError -> Tuple[Self.Fd, sockaddr_storage, UInt32]:
        return _posix_tcp_bind[Self.Fd](
            addr_storage, addr_len, reuse_port, backlog
        )

    @inline(.always)
    def io_tcp_connect(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
    ) raises IoError -> Self.Fd:
        return _posix_tcp_connect(self, addr_storage, addr_len)

    @inline(.always)
    def io_file_open(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Self.Fd:
        return _posix_file_open[Self.Fd](path, flags, mode)

    def io_recv_timeout(
        mut self,
        fd: Self.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        raise IoError.NOT_SUPPORTED

    def io_accept_stoppable(
        mut self, listen_fd: Self.Fd, stop_token: StopToken
    ) raises IoError -> Self.Fd:
        raise IoError.NOT_SUPPORTED


# ===-----------------------------------------------------------------------===#
# Shared Sender -> WaitNode Receiver Bridge
# ===-----------------------------------------------------------------------===#


struct _WaitOpState[V: Movable, E: Movable & Deinitable](not Movable):
    var wait_node: WaitNode
    var value: MaybeUninit[Self.V]
    var err: MaybeUninit[Self.E]
    var has_value: Bool
    var has_err: Bool
    var stopped: Bool

    def __init__(out self):
        self.wait_node = WaitNode()
        self.value = MaybeUninit[Self.V]()
        self.err = MaybeUninit[Self.E]()
        self.has_value = False
        self.has_err = False
        self.stopped = False

    def take_or_raise(mut self) raises IoError -> Self.V:
        if self.has_err:
            self.has_err = False
            var err_val = self.err.unsafe_ptr().unsafe_take_pointee()
            comptime if Self.E == IoError:
                var io_err = (
                    Pointer(to=err_val)
                    .unsafe_bitcast[IoError]()
                    .unsafe_take_pointee()
                )
                forget_deinit(err_val^)
                raise io_err
            else:
                raise IoError.IO
        if self.stopped:
            raise IoError.STOPPED
        self.has_value = False
        return self.value.unsafe_ptr().unsafe_take_pointee()

    def __deinit__(deinit self):
        if self.has_value:
            comptime if conforms_to(Self.V, Deinitable):
                self.value.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.V, Deinitable]
                ]().unsafe_deinit_pointee()
        if self.has_err:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.value^)
        forget_deinit(self.err^)


struct _WaitOpReceiver[V: Movable, E: Movable & Deinitable](Receiver):
    var state: MutPointer[_WaitOpState[Self.V, Self.E], MutUntrackedOrigin]

    def __init__(
        out self,
        state: MutPointer[_WaitOpState[Self.V, Self.E], MutUntrackedOrigin],
    ):
        self.state = state

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime if Self.V == NoneType and T == type_of(None):
            forget_deinit(value^)
            self.state[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](NoneType())
            )
        else:
            comptime assert T == Self.V, "WaitOpReceiver value type mismatch"
            self.state[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](value^)
            )
        self.state[].has_value = True
        self.state[].wait_node.notify_done(worker, Int64(0), Int32(0))

    def set_error[
        ErrT: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: ErrT):
        comptime assert ErrT == Self.E, "WaitOpReceiver error type mismatch"
        self.state[].err.unsafe_ptr().unsafe_write(rebind_var[Self.E](err^))
        self.state[].has_err = True
        self.state[].wait_node.notify_done(worker, Int64(0), Int32(-1))

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.state[].stopped = True
        self.state[].wait_node.notify_done(
            worker, Int64(0), IoError.STOPPED.code
        )


struct _EagerWaitOpReceiver[V: Movable, E: Movable & Deinitable](
    Receiver, StopTokenProvider
):
    """Receiver for `EagerIo.async_op` supplying a pre-stopped `StopToken`.

    Pure synchronous senders (`Just`, `Then(Just, ...)`, `JustError`) ignore
    the token and complete inline, while any nested `StopAwareSender` observes
    `stop_requested() == True` before touching a proactor or timer wheel and
    completes cleanly with `set_stopped` (preventing stack UAF on unwind).
    """

    var state: MutPointer[_WaitOpState[Self.V, Self.E], MutUntrackedOrigin]
    var stop_token: StopToken

    def __init__(
        out self,
        state: MutPointer[_WaitOpState[Self.V, Self.E], MutUntrackedOrigin],
        stop_token: StopToken,
    ):
        self.state = state
        self.stop_token = stop_token.copy()

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime if Self.V == NoneType and T == type_of(None):
            forget_deinit(value^)
            self.state[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](NoneType())
            )
        else:
            comptime assert (
                T == Self.V
            ), "EagerWaitOpReceiver value type mismatch"
            self.state[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](value^)
            )
        self.state[].has_value = True
        self.state[].wait_node.notify_done(worker, Int64(0), Int32(0))

    def set_error[
        ErrT: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: ErrT):
        comptime assert (
            ErrT == Self.E
        ), "EagerWaitOpReceiver error type mismatch"
        self.state[].err.unsafe_ptr().unsafe_write(rebind_var[Self.E](err^))
        self.state[].has_err = True
        self.state[].wait_node.notify_done(worker, Int64(0), Int32(-1))

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.state[].stopped = True
        self.state[].wait_node.notify_done(
            worker, Int64(0), IoError.STOPPED.code
        )

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self.stop_token.copy()


# ===-----------------------------------------------------------------------===#
# EagerIo (Synchronous POSIX / No-Concurrency Capability)
# ===-----------------------------------------------------------------------===#


comptime _EAGER_SEND_FLAGS: c_int = (
    c_int(0) if CompilationTarget.is_macos() else MSG_NOSIGNAL
)
comptime _POLLIN: Int16 = 0x0001
comptime _POLLOUT: Int16 = 0x0004


@fieldwise_init
struct _PollFd(Defaultable, TrivialRegisterPassable):
    var fd: c_int
    var events: Int16
    var revents: Int16

    def __init__(out self):
        self.fd = 0
        self.events = 0
        self.revents = 0


def _wait_fd_poll(fd: c_int, events: Int16) raises IoError:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var pfd = _PollFd(fd, events, Int16(0))
        while True:
            var ptr = Pointer(to=pfd).unsafe_bitcast[NoneType]()
            var rc: c_int
            comptime if CompilationTarget.is_macos():
                rc = external_call["poll", c_int](ptr, c_uint(1), c_int(-1))
            else:
                rc = external_call["poll", c_int](ptr, c_size_t(1), c_int(-1))
            _ = pfd
            if rc > 0:
                return
            if rc == 0:
                continue
            var err = IoError.from_errno(errno_val())
            if err == IoError.INTR:
                continue
            raise err
    else:
        raise IoError.NOT_SUPPORTED


struct EagerIo(Io, not Movable):
    """Synchronous `Io` backend; raises `IoError.CONCURRENCY_UNAVAILABLE` on `concurrent`.
    """

    comptime Fd = Int32

    var _now_ns: UInt64
    var _wh: WorkerHandle
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

    def __init__(out self):
        self._now_ns = 0
        self._wh = WorkerHandle.standalone(
            MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=8),
            UInt16(0),
        )
        self._pin = None

    @inline(.always)
    def _ensure_pinned(mut self):
        if not Bool(self._pin):
            self._pin = (
                Pointer(to=self)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            self._wh = WorkerHandle.standalone(
                Pointer(to=self._now_ns).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                UInt16(0),
            )

    def worker[
        self_origin: MutOrigin
    ](ref[self_origin] self) -> ref[self_origin] WorkerHandle:
        return self._wh

    @inline(.always)
    def supports_concurrency(self) -> Bool:
        return False

    def async_op[S: Sender](mut self, var sender: S) raises IoError -> S.Value:
        comptime if conforms_to(S, StopAwareSender):
            raise IoError.CONCURRENCY_UNAVAILABLE
        self._ensure_pinned()
        var stop_src = StopSource()
        _ = stop_src.request_stop(self._wh)
        var state = _WaitOpState[S.Value, S.Error]()
        var state_ptr = Pointer(to=state).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var op = sender^.connect(
            _EagerWaitOpReceiver[S.Value, S.Error](state_ptr, stop_src.token())
        )
        op.start(self._wh)
        if not state.wait_node.is_done() or state.stopped:
            _ = op
            _ = state
            _ = stop_src
            raise IoError.CONCURRENCY_UNAVAILABLE
        var res = state.take_or_raise()
        _ = op
        _ = state
        _ = stop_src
        return res^

    def async_run[F: def(mut Self) -> None](mut self, var f: F):
        self._ensure_pinned()
        f(self)

    def async_run[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        self._ensure_pinned()
        f(self)

    def concurrent[F: def(mut Self) -> None](mut self, var f: F) raises IoError:
        raise IoError.CONCURRENCY_UNAVAILABLE

    def concurrent[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        raise IoError.CONCURRENCY_UNAVAILABLE

    def io_spawn_raw(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUntrackedOrigin],
    ) raises IoError:
        raise IoError.CONCURRENCY_UNAVAILABLE

    def io_await_wait_node(
        mut self, node: MutPointer[WaitNode, MutUntrackedOrigin]
    ) raises IoError:
        if not node[].is_done():
            raise IoError.CONCURRENCY_UNAVAILABLE

    def io_yield(mut self) raises IoError:
        pass

    def io_accept(mut self, listen_fd: Int32) raises IoError -> Int32:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var rc = accept(c_int(listen_fd), None, None)
                if rc >= 0:
                    return Int32(rc)
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    _wait_fd_poll(c_int(listen_fd), _POLLIN)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_connect(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
    ) raises IoError:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_addr = addr_ptr.unsafe_origin_cast[ImmUntrackedOrigin]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](raw_addr)
            while True:
                var rc = connect(c_int(fd), raw_addr, c_uint(addr_len))
                if rc == 0:
                    return
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block() or err == IoError.INPROGRESS:
                    _wait_fd_poll(c_int(fd), _POLLOUT)
                    var so_err = c_int(0)
                    var so_len = c_uint(size_of[c_int]())
                    var g_rc = getsockopt(
                        c_int(fd),
                        SOL_SOCKET,
                        SO_ERROR,
                        Pointer(to=so_err).unsafe_bitcast[NoneType](),
                        Pointer(to=so_len),
                    )
                    if g_rc < 0:
                        raise IoError.from_errno(errno_val())
                    if so_err != 0:
                        raise IoError.from_errno(so_err)
                    return
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](buf)
            while True:
                var n = recv(
                    c_int(fd), buf.unsafe_bitcast[NoneType](), length, 0
                )
                if n >= 0:
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](buf)
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    _wait_fd_poll(c_int(fd), _POLLIN)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_recv_buffered(
        mut self, fd: Int32, bgid: UInt16
    ) raises IoError -> BufLease:
        raise IoError.NOT_SUPPORTED

    def io_send(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_buf = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](raw_buf)
            while True:
                var n = send(
                    c_int(fd),
                    raw_buf.unsafe_bitcast[NoneType](),
                    length,
                    _EAGER_SEND_FLAGS,
                )
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    _wait_fd_poll(c_int(fd), _POLLOUT)
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def io_recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        pass

    @inline(.always)
    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        pass

    def io_file_read(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](buf)
            while True:
                var n = pread(
                    c_int(fd), buf.unsafe_bitcast[NoneType](), length, offset
                )
                if n >= 0:
                    inlined_assembly[
                        "",
                        NoneType,
                        constraints="r,~{memory}",
                        has_side_effect=True,
                    ](buf)
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_file_write(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var raw_buf = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](raw_buf)
            while True:
                var n = pwrite(
                    c_int(fd),
                    raw_buf.unsafe_bitcast[NoneType](),
                    length,
                    offset,
                )
                if n >= 0:
                    return n
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_fsync(mut self, fd: Int32, full_sync: Bool) raises IoError:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            while True:
                var rc = f_fullfsync(c_int(fd)) if full_sync else fsync(
                    c_int(fd)
                )
                if rc == 0:
                    return
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                raise err
        else:
            raise IoError.NOT_SUPPORTED

    def io_close(mut self, fd: Int32) raises IoError:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var rc = close(c_int(fd))
            if rc != 0:
                raise IoError.from_errno(errno_val())
        else:
            raise IoError.NOT_SUPPORTED

    def io_sleep_ns(mut self, delay_ns: UInt64) raises IoError:
        raise IoError.CONCURRENCY_UNAVAILABLE


# ===-----------------------------------------------------------------------===#
# ProactorIo[P: Proactor] (Layer-0 Reactor-Backed Capability)
# ===-----------------------------------------------------------------------===#


def take_proactor_lease_or_raise[
    P: Proactor
](
    proactor: MutPointer[P, MutUntrackedOrigin],
    bgid: UInt16,
    res: Int32,
    flags: UInt32,
) raises IoError -> BufLease:
    """Materializes a `BufLease` from any concrete `Proactor` CQE result & flags.
    """
    comptime match P:
        case == KqueueProactor:
            return proactor.unsafe_bitcast[
                KqueueProactor
            ]()[].take_lease_or_raise(bgid, res, flags)
        case == SimProactor:
            return proactor.unsafe_bitcast[SimProactor]()[].take_lease_or_raise(
                bgid, res, flags
            )
        case == IoUringProactor:
            return proactor.unsafe_bitcast[
                IoUringProactor
            ]()[].take_lease_or_raise(bgid, res, flags)
        case == EpollProactor:
            return proactor.unsafe_bitcast[
                EpollProactor
            ]()[].take_lease_or_raise(bgid, res, flags)
        case == WindowsIocpProactor:
            if res < 0:
                raise IoError(res)
            if res == 0:
                raise IoError.EOF
            var bid = UInt16((flags >> 16) & 0xFFFF)
            var ptr = proactor.unsafe_bitcast[
                WindowsIocpProactor
            ]()[]._lease_ptr(bid)
            return BufLease(bgid, bid, ptr, Int(res), flags)
        case _:
            raise IoError.NOT_SUPPORTED


def _proactor_io_complete_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """Completes a `ProactorIo` `WaitNode`, deferring `SEND_ZC` until `F_NOTIF`.
    """
    var node_ptr = hdr_ptr.unsafe_bitcast[WaitNode]()
    if (flags & IORING_CQE_F_NOTIF) != 0:
        if node_ptr[].header.state != OpStateCode.WAIT_NOTIF:
            node_ptr[].header.res = res
        node_ptr[].header.flags = flags
        node_ptr[].header.state = OpStateCode.DONE
    else:
        node_ptr[].header.res = res
        node_ptr[].header.flags = flags
        if (
            node_ptr[].header.op_kind == OpKind.SEND_ZC
            and (flags & IORING_CQE_F_MORE) != 0
        ):
            node_ptr[].header.state = OpStateCode.WAIT_NOTIF
            return
        node_ptr[].header.state = OpStateCode.DONE
    var final_res = node_ptr[].header.res
    node_ptr[].result = Int64(final_res)
    node_ptr[].err_code = final_res if final_res < 0 else Int32(0)
    node_ptr[].mark_done()


struct _ProactorTaskNode(not Movable):
    var header: IntrusiveOpHeader
    var entry: IoSpawnEntryFn
    var arg: MutOpaquePointer[MutUntrackedOrigin]
    var io_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var done_node: MutPointer[WaitNode, MutUntrackedOrigin]

    def __init__(
        out self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUntrackedOrigin],
        io_ptr: MutOpaquePointer[MutUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUntrackedOrigin],
    ):
        self.header = IntrusiveOpHeader(OpKind.TASK, _proactor_task_cb)
        self.entry = entry
        self.arg = arg
        self.io_ptr = io_ptr
        self.done_node = done_node


def _proactor_task_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var task_ptr = hdr_ptr.unsafe_bitcast[_ProactorTaskNode]()
    var entry = task_ptr[].entry
    var arg = task_ptr[].arg
    var io_ptr = task_ptr[].io_ptr
    var dn = task_ptr[].done_node
    dealloc(
        Allocation(
            unsafe_owned_ptr=task_ptr,
            layout=Layout[_ProactorTaskNode](length=1),
        )
    )
    entry(io_ptr, arg)
    dn[].notify_done(worker, Int64(0), Int32(0))


def _shard_tick_trampoline[
    P: Proactor
](shard_opaque: MutOpaquePointer[MutUntrackedOrigin]) -> Int:
    return shard_opaque.unsafe_bitcast[CoreShard[P]]()[].run_one_tick()


struct ProactorIo[origin: MutOrigin, //, P: Proactor = DefaultProactor](
    Io, not Movable
):
    """Monomorphized `Io` capability backed directly by a `Proactor` (and optional `CoreShard`).

    Origin-tracked via `origin: MutOrigin` bound to the borrowed `CoreShard[P]` or
    `P` so Mojo's ASAP lifetime analysis guarantees the underlying proactor/shard
    outlives `ProactorIo` at zero runtime cost.
    """

    comptime Fd = Self.P.Fd

    var _proactor: MutPointer[Self.P, Self.origin]
    var _shard_ptr: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var _shard_tick_fn: Optional[
        def(MutOpaquePointer[MutUntrackedOrigin]) thin -> Int
    ]
    var _now_ns: UInt64
    var _wh: WorkerHandle
    var _pending_tasks: IntrusiveOpQueue
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, Self.origin],
        worker: WorkerHandle,
    ):
        self._proactor = proactor
        self._shard_ptr = None
        self._shard_tick_fn = None
        self._now_ns = 0
        self._wh = worker
        self._pending_tasks = IntrusiveOpQueue()
        self._pin = None

    def __init__(out self, ref[Self.origin] proactor: Self.P):
        self._proactor = Pointer(to=proactor)
        self._shard_ptr = None
        self._shard_tick_fn = None
        self._now_ns = 0
        self._wh = WorkerHandle.standalone(
            MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=8),
            UInt16(0),
        )
        self._pending_tasks = IntrusiveOpQueue()
        self._pin = None

    def __init__(out self, ref[Self.origin] shard: CoreShard[Self.P]):
        self._proactor = shard.proactor_ptr().unsafe_origin_cast[Self.origin]()
        self._shard_ptr = (
            Pointer(to=shard)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self._shard_tick_fn = _shard_tick_trampoline[Self.P]
        self._now_ns = shard.now_ns
        self._wh = shard.worker_handle()
        self._pending_tasks = IntrusiveOpQueue()
        self._pin = None

    @inline(.always)
    def _ensure_pinned(mut self):
        if not Bool(self._pin):
            self._pin = (
                Pointer(to=self)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            if Int(self._wh.now_ns_ptr) == 8:
                self._wh.now_ns_ptr = Pointer(
                    to=self._now_ns
                ).unsafe_origin_cast[MutUntrackedOrigin]()

    @inline(.always)
    def proactor_ptr(
        mut self,
    ) -> MutPointer[Self.P, MutUntrackedOrigin] __accesses(none Self.origin):
        return self._proactor.unsafe_origin_cast[MutUntrackedOrigin]()

    def worker[
        self_origin: MutOrigin
    ](ref[self_origin] self) -> ref[self_origin] WorkerHandle:
        return self._wh

    @inline(.always)
    def supports_concurrency(self) -> Bool __accesses(none Self.origin):
        return True

    def _pump_step(mut self, allow_wait: Bool = True):
        while case .some(op) = self._pending_tasks.pop_front():
            self._wh.inline_depth = UInt8(0)
            op[].complete(self._wh, Int32(0), UInt32(0))

        if case .some(tick_fn) = self._shard_tick_fn:
            if case .some(sp) = self._shard_ptr:
                var ran = tick_fn(sp)
                if allow_wait and ran == 0 and self._pending_tasks.is_empty():
                    _ = self._proactor[].poll_and_wait(
                        Optional[UInt64](UInt64(1_000_000)), self._wh
                    )
                return

        var harvested = self._proactor[].harvest_completions(64, self._wh)
        if self._proactor[].should_flush_sq():
            _ = self._proactor[].flush_sq()
        if allow_wait and harvested == 0 and self._pending_tasks.is_empty():
            _ = self._proactor[].poll_and_wait(
                Optional[UInt64](UInt64(1_000_000)), self._wh
            )

    def _pump_until_done(
        mut self, node: MutPointer[WaitNode, MutUntrackedOrigin]
    ):
        while not node[].is_done():
            self._pump_step(allow_wait=True)

    def async_op[S: Sender](mut self, var sender: S) raises IoError -> S.Value:
        self._ensure_pinned()
        var state = _WaitOpState[S.Value, S.Error]()
        var state_ptr = Pointer(to=state).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var op = sender^.connect(_WaitOpReceiver[S.Value, S.Error](state_ptr))
        op.start(self._wh)
        var node_ptr = Pointer(to=state.wait_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self._pump_until_done(node_ptr)
        var res = state.take_or_raise()
        _ = op
        _ = state
        return res^

    def async_run[F: def(mut Self) -> None](mut self, var f: F):
        self._ensure_pinned()
        f(self)

    def async_run[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        self._ensure_pinned()
        f(self)

    def concurrent[F: def(mut Self) -> None](mut self, var f: F) raises IoError:
        self._ensure_pinned()
        f(self)

    def concurrent[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        self._ensure_pinned()
        f(self)

    def io_spawn_raw(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUntrackedOrigin],
    ) raises IoError:
        self._ensure_pinned()
        var ta = alloc(Layout[_ProactorTaskNode](length=1))
        var tp = ta.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var io_opaque = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

        def _mk() {
            imm entry, imm arg, imm io_opaque, imm done_node
        } -> _ProactorTaskNode:
            return _ProactorTaskNode(entry, arg, io_opaque, done_node)

        tp.unsafe_write(init_with=_mk)
        _ = ta^.unsafe_leak()
        var hdr_ptr = Pointer(to=tp[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self._pending_tasks.push_back(hdr_ptr)

    def io_await_wait_node(
        mut self, node: MutPointer[WaitNode, MutUntrackedOrigin]
    ) raises IoError:
        self._ensure_pinned()
        self._pump_until_done(node)

    def io_yield(mut self) raises IoError:
        self._ensure_pinned()
        self._pump_step(allow_wait=False)

    def io_accept(mut self, listen_fd: Self.Fd) raises IoError -> Self.Fd:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.ACCEPT, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_accept_multi(hdr_ptr, listen_fd, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        comptime if Self.Fd == Int32:
            return rebind[Self.Fd](res)
        elif Self.Fd == UInt:
            return rebind[Self.Fd](UInt(Int(res)))
        else:
            return rebind[Self.Fd](res)

    def io_connect(
        mut self,
        fd: Self.Fd,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
    ) raises IoError:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.CONNECT, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
        var raw_addr = addr_ptr.unsafe_origin_cast[ImmUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_addr)
        self._proactor[].submit_connect(
            hdr_ptr, fd, raw_addr, addr_len, self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)

    def io_recv(
        mut self,
        fd: Self.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.RECV, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        self._proactor[].submit_recv(hdr_ptr, fd, buf, length, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_recv_buffered(
        mut self, fd: Self.Fd, bgid: UInt16
    ) raises IoError -> BufLease:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.RECV_BUFFERED, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_recv_buffered(hdr_ptr, fd, bgid, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        var flags = wn.header.flags
        _ = wn
        if res < 0:
            raise IoError(res)
        if res == 0:
            raise IoError.EOF
        return take_proactor_lease_or_raise(
            self._proactor.unsafe_origin_cast[MutUntrackedOrigin](),
            bgid,
            res,
            flags,
        )

    def io_send(
        mut self,
        fd: Self.Fd,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.SEND, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
        var raw_buf = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_buf)
        self._proactor[].submit_send(hdr_ptr, fd, raw_buf, length, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    @inline(.always)
    def io_recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self._proactor[].recycle_buf(bgid, bid, flags)

    @inline(.always)
    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self._proactor[].recycle_buf(bgid, bid, flags)

    def io_file_read(
        mut self,
        fd: Self.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.READ_AT, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        self._proactor[].submit_file_read(
            hdr_ptr, fd, buf, length, offset, self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_file_write(
        mut self,
        fd: Self.Fd,
        buf: ImmPointer[UInt8, _],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.WRITE_AT, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
        var raw_buf = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_buf)
        self._proactor[].submit_file_write(
            hdr_ptr, fd, raw_buf, length, offset, self._wh
        )
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_fsync(mut self, fd: Self.Fd, full_sync: Bool) raises IoError:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.FSYNC, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_fsync(hdr_ptr, fd, full_sync, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)

    def io_close(mut self, fd: Self.Fd) raises IoError:
        self._ensure_pinned()
        var wn = WaitNode()
        wn.header.reset(OpKind.CLOSE, _proactor_io_complete_cb)
        wn.header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wn.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=wn).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        self._proactor[].submit_close(hdr_ptr, fd, self._wh)
        self._pump_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](wn_ptr)
        var res = wn.header.res
        _ = wn
        if res < 0:
            raise IoError(res)

    def io_sleep_ns(mut self, delay_ns: UInt64) raises IoError:
        self._ensure_pinned()
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var target = sim[].virtual_now_ns + delay_ns
            while sim[].virtual_now_ns < target:
                var rem = target - sim[].virtual_now_ns
                _ = self._proactor[].poll_and_wait(
                    Optional[UInt64](rem), self._wh
                )
        else:
            _ = self._proactor[].poll_and_wait(
                Optional[UInt64](delay_ns), self._wh
            )

    @inline(.always)
    def io_tcp_bind(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
    ) raises IoError -> Tuple[Self.Fd, sockaddr_storage, UInt32]:
        comptime if Self.P == SimProactor:
            var sa_ptr = Pointer(to=addr_storage).unsafe_bitcast[sockaddr_in]()
            var req_port = sockaddr_in_port(sa_ptr[])
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var vfd = sim[].virtual_tcp_bind(req_port)
            var bound_port = sim[].virtual_tcp_local_port(vfd)
            var out_storage = sockaddr_storage()
            var bound_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), bound_port)
            Pointer(to=out_storage).unsafe_bitcast[sockaddr_in]().unsafe_write(
                bound_sa^
            )
            return (
                rebind[Self.Fd](vfd),
                out_storage^,
                UInt32(size_of[sockaddr_in]()),
            )
        else:
            return _posix_tcp_bind[Self.Fd](
                addr_storage, addr_len, reuse_port, backlog
            )

    @inline(.always)
    def io_tcp_connect(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
    ) raises IoError -> Self.Fd:
        comptime if Self.P == SimProactor:
            var sa_ptr = Pointer(to=addr_storage).unsafe_bitcast[sockaddr_in]()
            var target_port = sockaddr_in_port(sa_ptr[])
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var vfd = sim[].virtual_tcp_connect(target_port)
            var addr_copy = addr_storage.copy()
            var raw_addr = (
                Pointer(to=addr_copy)
                .unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUntrackedOrigin]()
            )
            self.io_connect(rebind[Self.Fd](vfd), raw_addr, addr_len)
            _ = addr_copy
            return rebind[Self.Fd](vfd)
        else:
            return _posix_tcp_connect(self, addr_storage, addr_len)

    @inline(.always)
    def io_file_open(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Self.Fd:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return rebind[Self.Fd](sim[].virtual_file_open(path, flags))
        else:
            return _posix_file_open[Self.Fd](path, flags, mode)

    def io_recv_timeout(
        mut self,
        fd: Self.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        self._ensure_pinned()
        return self.async_op(
            _IoRecvTimeoutSender[Self.P](
                self._proactor.unsafe_origin_cast[MutUntrackedOrigin](),
                fd,
                buf,
                length,
                timeout_ns,
            )
        )

    def io_accept_stoppable(
        mut self, listen_fd: Self.Fd, stop_token: StopToken
    ) raises IoError -> Self.Fd:
        self._ensure_pinned()
        return self.async_op(
            WithStopToken(
                _IoAcceptSender[Self.P](
                    self._proactor.unsafe_origin_cast[MutUntrackedOrigin](),
                    listen_fd,
                ),
                stop_token,
            )
        )


# ===-----------------------------------------------------------------------===#
# IoGroup[I: Io] (Structured Concurrent Task Group)
# ===-----------------------------------------------------------------------===#


def _group_done_resume_cb(
    node_ptr: MutPointer[WaitNode, MutUntrackedOrigin],
    mut worker: WorkerHandle,
):
    var base_ptr = node_ptr.unsafe_bitcast[_GroupEntryBase]()
    if base_ptr[].ref_state.fetch_sub[ordering=.acquire_release](
        UInt8(1)
    ) == UInt8(1):
        var free_fn = base_ptr[].free_fn
        free_fn(base_ptr.unsafe_bitcast[NoneType]())


struct _GroupEntryBase(Deinitable, not Movable):
    var wait_node: WaitNode
    var ref_state: Atomic[UInt8]
    var err_code: Int32
    var has_err: Bool
    var generic_err: MaybeUninit[Error]
    var has_generic_err: Bool
    var free_fn: def(MutOpaquePointer[MutUntrackedOrigin]) thin -> None

    def __init__(
        out self,
        free_fn: def(MutOpaquePointer[MutUntrackedOrigin]) thin -> None,
    ):
        self.wait_node = WaitNode()
        self.wait_node.resume_fn = _group_done_resume_cb
        self.ref_state = Atomic[UInt8](UInt8(2))
        self.err_code = 0
        self.has_err = False
        self.generic_err = MaybeUninit[Error]()
        self.has_generic_err = False
        self.free_fn = free_fn

    def __deinit__(deinit self):
        if self.has_generic_err:
            self.generic_err.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.generic_err^)


struct _GroupTaskBox[I: Io, F: def(mut I) raises IoError -> None](
    Deinitable, not Movable
):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var has_func: Bool

    def __init__(out self, var f: Self.F):
        self.base = _GroupEntryBase(_free_group_box_r[Self.I, Self.F])
        self.func = MaybeUninit[Self.F](f^)
        self.has_func = True

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)


def _free_group_box_r[
    I: Io, F: def(mut I) raises IoError -> None
](raw: MutOpaquePointer[MutUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBox[I, F]]()
    box_ptr.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=box_ptr,
            layout=Layout[_GroupTaskBox[I, F]](length=1),
        )
    )


def _group_task_entry_r[
    I: Io, F: def(mut I) raises IoError -> None
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBox[I, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].has_func:
        box_ptr[].has_func = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        try:
            f(io_ptr[])
        except err:
            box_ptr[].base.has_err = True
            box_ptr[].base.err_code = err.code


struct _GroupTaskBoxInfallible[I: Io, F: def(mut I) -> None](
    Deinitable, not Movable
):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var has_func: Bool

    def __init__(out self, var f: Self.F):
        self.base = _GroupEntryBase(_free_group_box_i[Self.I, Self.F])
        self.func = MaybeUninit[Self.F](f^)
        self.has_func = True

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)


def _free_group_box_i[
    I: Io, F: def(mut I) -> None
](raw: MutOpaquePointer[MutUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBoxInfallible[I, F]]()
    box_ptr.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=box_ptr,
            layout=Layout[_GroupTaskBoxInfallible[I, F]](length=1),
        )
    )


def _group_task_entry_i[
    I: Io, F: def(mut I) -> None
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBoxInfallible[I, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].has_func:
        box_ptr[].has_func = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        f(io_ptr[])


struct _GroupTaskBoxErr[I: Io, F: def(mut I) raises -> None](
    Deinitable, not Movable
):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var has_func: Bool

    def __init__(out self, var f: Self.F):
        self.base = _GroupEntryBase(_free_group_box_e[Self.I, Self.F])
        self.func = MaybeUninit[Self.F](f^)
        self.has_func = True

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)


def _free_group_box_e[
    I: Io, F: def(mut I) raises -> None
](raw: MutOpaquePointer[MutUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBoxErr[I, F]]()
    box_ptr.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=box_ptr,
            layout=Layout[_GroupTaskBoxErr[I, F]](length=1),
        )
    )


def _group_task_entry_e[
    I: Io, F: def(mut I) raises -> None
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBoxErr[I, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].has_func:
        box_ptr[].has_func = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        try:
            f(io_ptr[])
        except err:
            box_ptr[].base.generic_err.unsafe_ptr().unsafe_write(err^)
            box_ptr[].base.has_generic_err = True


struct _GroupTaskBoxArg[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises IoError -> None,
](Deinitable, not Movable):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var arg: MaybeUninit[Self.Arg]
    var active: Bool

    def __init__(out self, var f: Self.F, var arg: Self.Arg):
        self.base = _GroupEntryBase(
            _free_group_box_arg_r[Self.I, Self.Arg, Self.F]
        )
        self.func = MaybeUninit[Self.F](f^)
        self.arg = MaybeUninit[Self.Arg](arg^)
        self.active = True

    def __deinit__(deinit self):
        if self.active:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
            self.arg.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)
        forget_deinit(self.arg^)


def _free_group_box_arg_r[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises IoError -> None,
](raw: MutOpaquePointer[MutUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBoxArg[I, Arg, F]]()
    box_ptr.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=box_ptr,
            layout=Layout[_GroupTaskBoxArg[I, Arg, F]](length=1),
        )
    )


def _group_task_entry_arg_r[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises IoError -> None,
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBoxArg[I, Arg, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].active:
        box_ptr[].active = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        var a = box_ptr[].arg.unsafe_ptr().unsafe_take_pointee()
        try:
            f(io_ptr[], a^)
        except err:
            box_ptr[].base.has_err = True
            box_ptr[].base.err_code = err.code


struct _GroupTaskBoxArgInfallible[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) -> None,
](Deinitable, not Movable):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var arg: MaybeUninit[Self.Arg]
    var active: Bool

    def __init__(out self, var f: Self.F, var arg: Self.Arg):
        self.base = _GroupEntryBase(
            _free_group_box_arg_i[Self.I, Self.Arg, Self.F]
        )
        self.func = MaybeUninit[Self.F](f^)
        self.arg = MaybeUninit[Self.Arg](arg^)
        self.active = True

    def __deinit__(deinit self):
        if self.active:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
            self.arg.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)
        forget_deinit(self.arg^)


def _free_group_box_arg_i[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) -> None,
](raw: MutOpaquePointer[MutUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBoxArgInfallible[I, Arg, F]]()
    box_ptr.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=box_ptr,
            layout=Layout[_GroupTaskBoxArgInfallible[I, Arg, F]](length=1),
        )
    )


def _group_task_entry_arg_i[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) -> None,
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBoxArgInfallible[I, Arg, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].active:
        box_ptr[].active = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        var a = box_ptr[].arg.unsafe_ptr().unsafe_take_pointee()
        f(io_ptr[], a^)


struct _GroupTaskBoxArgErr[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises -> None,
](Deinitable, not Movable):
    var base: _GroupEntryBase  # Offset 0 ABI overlay!
    var func: MaybeUninit[Self.F]
    var arg: MaybeUninit[Self.Arg]
    var active: Bool

    def __init__(out self, var f: Self.F, var arg: Self.Arg):
        self.base = _GroupEntryBase(
            _free_group_box_arg_e[Self.I, Self.Arg, Self.F]
        )
        self.func = MaybeUninit[Self.F](f^)
        self.arg = MaybeUninit[Self.Arg](arg^)
        self.active = True

    def __deinit__(deinit self):
        if self.active:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
            self.arg.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)
        forget_deinit(self.arg^)


def _free_group_box_arg_e[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises -> None,
](raw: MutOpaquePointer[MutUntrackedOrigin]):
    var box_ptr = raw.unsafe_bitcast[_GroupTaskBoxArgErr[I, Arg, F]]()
    box_ptr.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=box_ptr,
            layout=Layout[_GroupTaskBoxArgErr[I, Arg, F]](length=1),
        )
    )


def _group_task_entry_arg_e[
    I: Io,
    Arg: Movable & Deinitable,
    F: def(mut I, var Arg) raises -> None,
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var box_ptr = arg.unsafe_bitcast[_GroupTaskBoxArgErr[I, Arg, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    if box_ptr[].active:
        box_ptr[].active = False
        var f = box_ptr[].func.unsafe_ptr().unsafe_take_pointee()
        var a = box_ptr[].arg.unsafe_ptr().unsafe_take_pointee()
        try:
            f(io_ptr[], a^)
        except err:
            box_ptr[].base.generic_err.unsafe_ptr().unsafe_write(err^)
            box_ptr[].base.has_generic_err = True


struct IoGroup[I: Io = EagerIo](Deinitable, not Movable):
    """Structured concurrency task group monomorphized over `I: Io`.

    Use `IoGroup.for_io(io)` to infer `I` automatically, and pass move-only
    values (`TcpStream`, `OneshotSender`, `File`, loop indices, or
    `addr.copy()`) directly via `group.spawn(io, arg^, handler)` so they live
    inline inside the task box (0 extra heap allocations, 0 loop-capture aliasing).
    """

    var _tasks: List[MutPointer[_GroupEntryBase, MutUntrackedOrigin]]

    def __init__(out self):
        self._tasks = List[MutPointer[_GroupEntryBase, MutUntrackedOrigin]]()

    @staticmethod
    @inline(.always)
    def for_io[T: Io](mut io: T) -> IoGroup[T]:
        """Creates an `IoGroup[T]` inferring `T` directly from `io`."""
        return IoGroup[T]()

    def spawn[
        Arg: Movable & Deinitable,
        F: def(mut Self.I, var Arg) raises IoError -> None,
    ](mut self, mut io: Self.I, var arg: Arg, var f: F) raises IoError:
        """Spawns a `raises IoError` task taking ownership of `arg` inline in the task box.
        """
        var ba = alloc(Layout[_GroupTaskBoxArg[Self.I, Arg, F]](length=1))
        var bp = ba.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var f_holder = MaybeUninit[F](f^)
        var a_holder = MaybeUninit[Arg](arg^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var ap = a_holder.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk() {imm fp, imm ap} -> _GroupTaskBoxArg[Self.I, Arg, F]:
            return _GroupTaskBoxArg[Self.I, Arg, F](
                fp.unsafe_take_pointee(), ap.unsafe_take_pointee()
            )

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        forget_deinit(a_holder^)
        _ = ba^.unsafe_leak()

        var wn_ptr = Pointer(to=bp[].base.wait_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        try:
            io.io_spawn_raw(
                _group_task_entry_arg_r[Self.I, Arg, F],
                bp.unsafe_bitcast[NoneType](),
                wn_ptr,
            )
        except err:
            _free_group_box_arg_r[Self.I, Arg, F](bp.unsafe_bitcast[NoneType]())
            raise err

        self._tasks.append(bp.unsafe_bitcast[_GroupEntryBase]())

    def spawn[
        Arg: Movable & Deinitable,
        F: def(mut Self.I, var Arg) raises -> None,
    ](mut self, mut io: Self.I, var arg: Arg, var f: F) raises IoError:
        """Spawns a standard `raises` (`Error`) task taking ownership of `arg` inline in the task box.
        """
        var ba = alloc(Layout[_GroupTaskBoxArgErr[Self.I, Arg, F]](length=1))
        var bp = ba.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var f_holder = MaybeUninit[F](f^)
        var a_holder = MaybeUninit[Arg](arg^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var ap = a_holder.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk() {imm fp, imm ap} -> _GroupTaskBoxArgErr[Self.I, Arg, F]:
            return _GroupTaskBoxArgErr[Self.I, Arg, F](
                fp.unsafe_take_pointee(), ap.unsafe_take_pointee()
            )

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        forget_deinit(a_holder^)
        _ = ba^.unsafe_leak()

        var wn_ptr = Pointer(to=bp[].base.wait_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        try:
            io.io_spawn_raw(
                _group_task_entry_arg_e[Self.I, Arg, F],
                bp.unsafe_bitcast[NoneType](),
                wn_ptr,
            )
        except err:
            _free_group_box_arg_e[Self.I, Arg, F](bp.unsafe_bitcast[NoneType]())
            raise err

        self._tasks.append(bp.unsafe_bitcast[_GroupEntryBase]())

    def spawn[
        Arg: Movable & Deinitable,
        F: def(mut Self.I, var Arg) -> None,
    ](mut self, mut io: Self.I, var arg: Arg, var f: F) raises IoError:
        """Spawns an infallible task taking ownership of `arg` inline in the task box.
        """
        var ba = alloc(
            Layout[_GroupTaskBoxArgInfallible[Self.I, Arg, F]](length=1)
        )
        var bp = ba.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var f_holder = MaybeUninit[F](f^)
        var a_holder = MaybeUninit[Arg](arg^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var ap = a_holder.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk() {
            imm fp, imm ap
        } -> _GroupTaskBoxArgInfallible[Self.I, Arg, F]:
            return _GroupTaskBoxArgInfallible[Self.I, Arg, F](
                fp.unsafe_take_pointee(), ap.unsafe_take_pointee()
            )

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        forget_deinit(a_holder^)
        _ = ba^.unsafe_leak()

        var wn_ptr = Pointer(to=bp[].base.wait_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        try:
            io.io_spawn_raw(
                _group_task_entry_arg_i[Self.I, Arg, F],
                bp.unsafe_bitcast[NoneType](),
                wn_ptr,
            )
        except err:
            _free_group_box_arg_i[Self.I, Arg, F](bp.unsafe_bitcast[NoneType]())
            raise err

        self._tasks.append(bp.unsafe_bitcast[_GroupEntryBase]())

    def spawn[
        F: def(mut Self.I) raises IoError -> None
    ](mut self, mut io: Self.I, var f: F) raises IoError:
        """Spawns a `raises IoError` task on `io`. Use `{var x}` captures in loops.
        """
        var ba = alloc(Layout[_GroupTaskBox[Self.I, F]](length=1))
        var bp = ba.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var f_holder = MaybeUninit[F](f^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk() {imm fp} -> _GroupTaskBox[Self.I, F]:
            return _GroupTaskBox[Self.I, F](fp.unsafe_take_pointee())

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        _ = ba^.unsafe_leak()

        var wn_ptr = Pointer(to=bp[].base.wait_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        try:
            io.io_spawn_raw(
                _group_task_entry_r[Self.I, F],
                bp.unsafe_bitcast[NoneType](),
                wn_ptr,
            )
        except err:
            _free_group_box_r[Self.I, F](bp.unsafe_bitcast[NoneType]())
            raise err

        self._tasks.append(bp.unsafe_bitcast[_GroupEntryBase]())

    def spawn[
        F: def(mut Self.I) raises -> None
    ](mut self, mut io: Self.I, var f: F) raises IoError:
        """Spawns a standard `raises` (`Error`) task on `io`. Use `{var x}` captures in loops.

        Await with `wait_all_raising(io)` to propagate the original `Error`, or
        `wait_all(io)` to map generic `Error` failures to `IoError.IO`.
        """
        var ba = alloc(Layout[_GroupTaskBoxErr[Self.I, F]](length=1))
        var bp = ba.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var f_holder = MaybeUninit[F](f^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk() {imm fp} -> _GroupTaskBoxErr[Self.I, F]:
            return _GroupTaskBoxErr[Self.I, F](fp.unsafe_take_pointee())

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        _ = ba^.unsafe_leak()

        var wn_ptr = Pointer(to=bp[].base.wait_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        try:
            io.io_spawn_raw(
                _group_task_entry_e[Self.I, F],
                bp.unsafe_bitcast[NoneType](),
                wn_ptr,
            )
        except err:
            _free_group_box_e[Self.I, F](bp.unsafe_bitcast[NoneType]())
            raise err

        self._tasks.append(bp.unsafe_bitcast[_GroupEntryBase]())

    def spawn[
        F: def(mut Self.I) -> None
    ](mut self, mut io: Self.I, var f: F) raises IoError:
        """Spawns an infallible task on `io`. Use `{var x}` captures in loops.
        """
        var ba = alloc(Layout[_GroupTaskBoxInfallible[Self.I, F]](length=1))
        var bp = ba.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var f_holder = MaybeUninit[F](f^)
        var fp = f_holder.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk() {imm fp} -> _GroupTaskBoxInfallible[Self.I, F]:
            return _GroupTaskBoxInfallible[Self.I, F](fp.unsafe_take_pointee())

        bp.unsafe_write(init_with=_mk)
        forget_deinit(f_holder^)
        _ = ba^.unsafe_leak()

        var wn_ptr = Pointer(to=bp[].base.wait_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        try:
            io.io_spawn_raw(
                _group_task_entry_i[Self.I, F],
                bp.unsafe_bitcast[NoneType](),
                wn_ptr,
            )
        except err:
            _free_group_box_i[Self.I, F](bp.unsafe_bitcast[NoneType]())
            raise err

        self._tasks.append(bp.unsafe_bitcast[_GroupEntryBase]())

    def wait_all(deinit self, mut io: Self.I) raises IoError:
        var first_err = IoError.OK
        for i in range(len(self._tasks)):
            var base_ptr = self._tasks[i]
            var wn_ptr = Pointer(to=base_ptr[].wait_node).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            try:
                io.io_await_wait_node(wn_ptr)
            except err:
                if first_err == IoError.OK:
                    first_err = err
            if base_ptr[].has_err and first_err == IoError.OK:
                first_err = IoError(base_ptr[].err_code)
            elif base_ptr[].has_generic_err and first_err == IoError.OK:
                first_err = IoError.IO

        for i in range(len(self._tasks)):
            var base_ptr = self._tasks[i]
            base_ptr[].wait_node.fiber_ctx = None
            var free_fn = base_ptr[].free_fn
            free_fn(base_ptr.unsafe_bitcast[NoneType]())

        if first_err != IoError.OK:
            raise first_err

    def wait_all_raising(deinit self, mut io: Self.I) raises:
        """Awaits all spawned tasks and re-raises the first `Error` or `IoError`.
        """
        var first_io_err = IoError.OK
        var first_generic = Optional[Error]()
        for i in range(len(self._tasks)):
            var base_ptr = self._tasks[i]
            var wn_ptr = Pointer(to=base_ptr[].wait_node).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            try:
                io.io_await_wait_node(wn_ptr)
            except err:
                if first_io_err == IoError.OK and not Bool(first_generic):
                    first_io_err = err
            if base_ptr[].has_generic_err:
                if not Bool(first_generic) and first_io_err == IoError.OK:
                    base_ptr[].has_generic_err = False
                    first_generic = Optional(
                        base_ptr[]
                        .generic_err.unsafe_ptr()
                        .unsafe_take_pointee()
                    )
            elif (
                base_ptr[].has_err
                and first_io_err == IoError.OK
                and not Bool(first_generic)
            ):
                first_io_err = IoError(base_ptr[].err_code)

        for i in range(len(self._tasks)):
            var base_ptr = self._tasks[i]
            base_ptr[].wait_node.fiber_ctx = None
            var free_fn = base_ptr[].free_fn
            free_fn(base_ptr.unsafe_bitcast[NoneType]())

        if case .some(var err) = first_generic^:
            raise err^
        if first_io_err != IoError.OK:
            raise Error(String(first_io_err))

    def __deinit__(deinit self):
        for i in range(len(self._tasks)):
            var base_ptr = self._tasks[i]
            base_ptr[].wait_node.fiber_ctx = None
            if base_ptr[].ref_state.fetch_sub[ordering=.acquire_release](
                UInt8(1)
            ) == UInt8(1):
                var free_fn = base_ptr[].free_fn
                free_fn(base_ptr.unsafe_bitcast[NoneType]())


# ===-----------------------------------------------------------------------===#
# IoSelect Re-Export & `io_select` Helper
# ===-----------------------------------------------------------------------===#


comptime IoSelect = CoreIoSelect


def io_select[
    I: Io, S1: Sender, S2: Sender
](mut io: I, var s1: S1, var s2: S2) raises IoError -> SelectValue[
    downcast[S1.Value, Deinitable], downcast[S2.Value, Deinitable]
] where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    """Races two senders on `io: I`, suspending or pumping until winner completes & loser drains.
    """
    return io.async_op(CoreIoSelect[S1, S2](s1^, s2^))
