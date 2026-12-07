"""Phase 2 Pure Layer-0 HTTP/1.1 & RESP Pipelined Loopback Benchmark (zero fibers).

Exercises pure Layer-0 P2300 Senders/Receivers (`LetValue`, `Then`,
`IntrusiveOpHeader`, `BufLease`, `WorkerHandle`, `PinnedSlot`) directly over
`KqueueProactor` on macOS loopback (`127.0.0.1`).

Validates all Phase 2 gates:
  - `0` heap allocations/req in steady state (`perno_alloc_spy_count() == 0`)
  - `< 10 us` median hot loopback RTT on macOS `kqueue`
  - `0` `kevent64` round-trips on ready writes (`kqueue_write_arm_count == 0`)
"""

from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.ffi import OwnedDLHandle, c_int, c_uint, external_call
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
from std.os import getenv
from std.sys import CompilationTarget, size_of
from std.sys.arg import argv

from perno.core.combinators import LetValue, PinnedSlot, Then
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
from perno.core.traits import OperationState, Receiver, Sender
from perno.introspect.metrics import HdrLatencyHistogram, snapshot_proactor
from perno.mem.clock import CalibratedClock
from perno.proactor import DefaultProactor
from perno.proactor.linux_epoll import (
    EpollProactor,
    LinuxProactorKind,
    probe_linux_proactor_kind,
)
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor, ProactorConfig
from perno.sched.worker import CoreShard
from perno.sys.arch import cpu_relax
from perno.sys.posix import RUSAGE_SELF, getrusage, rusage_t
from perno.sys.socket import (
    AF_INET,
    AF_UNIX,
    SOCK_STREAM,
    bind,
    close,
    connect,
    getsockname,
    listen,
    make_sockaddr_in_ipv4,
    set_nonblocking,
    set_nosigpipe,
    set_reuseaddr,
    set_tcp_nodelay,
    sockaddr_in,
    sockaddr_in_port,
    socket,
)
from perno.sys.thread import (
    QOS_CLASS_USER_INTERACTIVE,
    Thread,
    set_current_thread_affinity,
    set_current_thread_qos,
)


comptime PROTO_HTTP: UInt8 = 0
comptime PROTO_RESP: UInt8 = 1
comptime MAX_PIPELINE_DEPTH: Int = 16
comptime WARMUP_ITERS: Int = 2_000
comptime RTT_SAMPLES: Int = 10_000
comptime PIPELINE_BATCHES: Int = 5_000
comptime OPEN_LOOP_CONNS: Int = 8
comptime OPEN_LOOP_TARGET_QPS: Int = 50_000
comptime OPEN_LOOP_WARMUP: Int = 500
comptime OPEN_LOOP_REQS: Int = 10_000

comptime HTTP_REQ_STR: StaticString = (
    "GET /plaintext HTTP/1.1\r\nHost: localhost\r\n\r\n"
)
comptime HTTP_RESP_STR: StaticString = (
    "HTTP/1.1 200 OK\r\nContent-Length: 13\r\n\r\nHello, World!"
)
comptime RESP_REQ_STR: StaticString = "*1\r\n$4\r\nPING\r\n"
comptime RESP_RESP_STR: StaticString = "+PONG\r\n"


# ===-----------------------------------------------------------------------===#
# Minimal Layer-0 Worker Loop Harness (Zero Fibers, Zero Scheduler Overhead)
# ===-----------------------------------------------------------------------===#


struct _L0LoopEnv(not Movable):
    var lifo_slot: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var fifo_queue: IntrusiveOpQueue
    var now_ns: UInt64

    def __init__(out self):
        self.lifo_slot = None
        self.fifo_queue = IntrusiveOpQueue()
        self.now_ns = 0


def _l0_push_lifo(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var env = shard.unsafe_bitcast[_L0LoopEnv]()
    if case .some(prev) = env[].lifo_slot:
        env[].fifo_queue.push_back(prev)
    env[].lifo_slot = op


def _l0_push_fifo(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var env = shard.unsafe_bitcast[_L0LoopEnv]()
    env[].fifo_queue.push_back(op)


def _l0_sched_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
    delay_ns: UInt64,
):
    pass


def _l0_cancel_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
):
    pass


def _make_l0_worker(mut env: _L0LoopEnv) -> WorkerHandle:
    return WorkerHandle(
        shard_ptr=Pointer(to=env)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        now_ns_ptr=Pointer(to=env.now_ns)
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        shard_id=UInt16(0),
        inline_depth=UInt8(0),
        in_block_on=False,
        push_lifo_fn=_l0_push_lifo,
        push_fifo_fn=_l0_push_fifo,
        schedule_timer_fn=_l0_sched_timer,
        cancel_timer_fn=_l0_cancel_timer,
    )


@inline(.always)
def _drain_l0_queues(mut env: _L0LoopEnv, mut worker: WorkerHandle):
    while True:
        var lifo_opt = env.lifo_slot
        if case .some(op) = lifo_opt:
            env.lifo_slot = None
            worker.inline_depth = UInt8(0)
            op[].complete(worker, op[].res, op[].flags)
            continue
        if case .some(op) = env.fifo_queue.pop_front():
            worker.inline_depth = UInt8(0)
            op[].complete(worker, op[].res, op[].flags)
            continue
        break


# ===-----------------------------------------------------------------------===#
# Pure Layer-0 P2300 Proactor Senders & OperationStates (Zero Vtables)
# ===-----------------------------------------------------------------------===#


struct SendAck(Copyable, Movable):
    var sent: Int
    var ctx: MutOpaquePointer[MutUntrackedOrigin]

    def __init__(
        out self, sent: Int, ctx: MutOpaquePointer[MutUntrackedOrigin]
    ):
        self.sent = sent
        self.ctx = ctx


struct SendBytesOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var ctx: MutOpaquePointer[MutUntrackedOrigin]
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        ctx: MutOpaquePointer[MutUntrackedOrigin],
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.SEND, Self._on_complete)
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.ctx = ctx
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True

    def start(mut self, mut worker: WorkerHandle):
        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.proactor[].submit_send(
            hdr_ptr, self.fd, self.buf, self.length, worker
        )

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
                r^.set_value(worker, SendAck(Int(res), self_ptr[].ctx))

    def __deinit__(deinit self):
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct SendBytesSender[P: Proactor](Sender):
    comptime Value = SendAck
    comptime Error = IoError
    comptime OpState[R: Receiver] = SendBytesOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Int32
    var buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var ctx: MutOpaquePointer[MutUntrackedOrigin]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        ctx: MutOpaquePointer[MutUntrackedOrigin],
    ):
        self.proactor = proactor
        self.fd = fd
        self.buf = buf
        self.length = length
        self.ctx = ctx

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor,
            self.fd,
            self.buf,
            self.length,
            self.ctx,
            receiver^,
        )


def _init_bench_proactor[P: Proactor](mut proactor: P) raises:
    comptime if P == IoUringProactor:
        Pointer(to=proactor).unsafe_bitcast[IoUringProactor]()[].init_for_shard(
            0
        )
    elif P == EpollProactor:
        Pointer(to=proactor).unsafe_bitcast[
            EpollProactor
        ]()[].ensure_initialized()
    elif P == KqueueProactor:
        Pointer(to=proactor).unsafe_bitcast[
            KqueueProactor
        ]()[].ensure_initialized()


def _register_bench_fd[
    P: Proactor
](mut proactor: P, fd: Int32, is_listener: Bool = False):
    comptime if P == KqueueProactor:
        var kp = Pointer(to=proactor).unsafe_bitcast[KqueueProactor]()
        _ = kp[].adapter.fd_table.ensure_slot(fd, is_listener=is_listener)
    elif P == EpollProactor:
        var ep = Pointer(to=proactor).unsafe_bitcast[EpollProactor]()
        _ = ep[].adapter.fd_table.ensure_slot(fd, is_listener=is_listener)


def _inline_write_completions[P: Proactor](ref proactor: P) -> Int:
    comptime if P == KqueueProactor:
        return (
            Pointer(to=proactor)
            .unsafe_bitcast[KqueueProactor]()[]
            .inline_write_completions
        )
    elif P == EpollProactor:
        return (
            Pointer(to=proactor)
            .unsafe_bitcast[EpollProactor]()[]
            .inline_write_completions
        )
    else:
        return Int(snapshot_proactor(proactor).inline_completions)


def _take_lease_or_raise[
    P: Proactor
](
    mut proactor: P, bgid: UInt16, res: Int32, flags: UInt32
) raises IoError -> BufLease:
    comptime if P == KqueueProactor:
        return (
            Pointer(to=proactor)
            .unsafe_bitcast[KqueueProactor]()[]
            .take_lease_or_raise(bgid, res, flags)
        )
    elif P == EpollProactor:
        return (
            Pointer(to=proactor)
            .unsafe_bitcast[EpollProactor]()[]
            .take_lease_or_raise(bgid, res, flags)
        )
    elif P == IoUringProactor:
        return (
            Pointer(to=proactor)
            .unsafe_bitcast[IoUringProactor]()[]
            .take_lease_or_raise(bgid, res, flags)
        )
    elif P == SimProactor:
        return (
            Pointer(to=proactor)
            .unsafe_bitcast[SimProactor]()[]
            .take_lease_or_raise(bgid, res, flags)
        )
    else:
        raise IoError.NOT_SUPPORTED


def _verify_zero_leaks[P: Proactor](ref proactor: P) -> Bool:
    comptime if P == KqueueProactor:
        return (
            Pointer(to=proactor)
            .unsafe_bitcast[KqueueProactor]()[]
            .verify_zero_leaks()
        )
    elif P == EpollProactor:
        return (
            Pointer(to=proactor)
            .unsafe_bitcast[EpollProactor]()[]
            .verify_zero_leaks()
        )
    elif P == IoUringProactor:
        return (
            Pointer(to=proactor)
            .unsafe_bitcast[IoUringProactor]()[]
            .verify_zero_leaks()
        )
    elif P == SimProactor:
        return (
            Pointer(to=proactor)
            .unsafe_bitcast[SimProactor]()[]
            .verify_zero_leaks()
        )
    else:
        return True


struct LeaseFrame(
    not Deinitable else "LeaseFrame holds linear BufLease",
    Movable,
):
    """Linear value carrying a `BufLease` + opaque context through `Then`/`LetValue`.
    """

    var lease: BufLease
    var ctx: MutOpaquePointer[MutUntrackedOrigin]

    def __init__(
        out self,
        var lease: BufLease,
        ctx: MutOpaquePointer[MutUntrackedOrigin],
    ):
        self.lease = lease^
        self.ctx = ctx

    def __init__(out self, *, deinit move: Self):
        self.lease = move.lease^
        self.ctx = move.ctx

    @inline(.always)
    def release_ctx[
        P: Proactor
    ](deinit self, mut proactor: P) -> MutOpaquePointer[MutUntrackedOrigin]:
        var c = self.ctx
        self.lease^.release(proactor)
        return c


struct RecvBufferedOp[P: Proactor, R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16
    var ctx: MutOpaquePointer[MutUntrackedOrigin]
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        ctx: MutOpaquePointer[MutUntrackedOrigin],
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(OpKind.RECV_BUFFERED, Self._on_complete)
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid
        self.ctx = ctx
        self.recv = MaybeUninit[Self.R](recv^)
        self.has_recv = True

    def start(mut self, mut worker: WorkerHandle):
        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.proactor[].submit_recv_buffered(
            hdr_ptr, self.fd, self.bgid, worker
        )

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
                return
            try:
                var lease = _take_lease_or_raise[Self.P](
                    self_ptr[].proactor[], self_ptr[].bgid, res, flags
                )
                r^.set_value(worker, LeaseFrame(lease^, self_ptr[].ctx))
            except err:
                r^.set_error(worker, err)

    def __deinit__(deinit self):
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct RecvBufferedSender[P: Proactor](Sender):
    comptime Value = LeaseFrame
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvBufferedOp[Self.P, R]

    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16
    var ctx: MutOpaquePointer[MutUntrackedOrigin]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        ctx: MutOpaquePointer[MutUntrackedOrigin],
    ):
        self.proactor = proactor
        self.fd = fd
        self.bgid = bgid
        self.ctx = ctx

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.proactor, self.fd, self.bgid, self.ctx, receiver^
        )


# ===-----------------------------------------------------------------------===#
# Zero-Alloc HTTP/1.1 & RESP Pipelined Parsers (over BufLease Span)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _count_http_requests(span: Span[UInt8, _], mut carry: Int) -> Int:
    """Counts complete HTTP/1.1 request headers (`\\r\\n\\r\\n`) across pipelined frames.
    """
    var n = len(span)
    var count = 0
    var state = carry
    for i in range(n):
        var b = span[i]
        if state == 0:
            if b == 13:  # '\r'
                state = 1
        elif state == 1:
            if b == 10:  # '\n'
                state = 2
            elif b == 13:
                state = 1
            else:
                state = 0
        elif state == 2:
            if b == 13:
                state = 3
            else:
                state = 0
        else:  # state == 3
            if b == 10:
                count += 1
                state = 0
            elif b == 13:
                state = 1
            else:
                state = 0
    carry = state
    return count


@inline(.always)
def _count_resp_pings(span: Span[UInt8, _], mut carry_bytes: Int) -> Int:
    """Counts complete `*1\\r\\n$4\\r\\nPING\\r\\n` commands (14 B each)."""
    var total = carry_bytes + len(span)
    var frame_len = RESP_REQ_STR.byte_length()
    var count = total // frame_len
    carry_bytes = total % frame_len
    return count


@inline(.always)
def _count_http_responses(span: Span[UInt8, _], mut carry_bytes: Int) -> Int:
    """Counts complete `HTTP/1.1 200 OK...Hello, World!` responses."""
    var total = carry_bytes + len(span)
    var frame_len = HTTP_RESP_STR.byte_length()
    var count = total // frame_len
    carry_bytes = total % frame_len
    return count


@inline(.always)
def _count_resp_pongs(span: Span[UInt8, _], mut carry_bytes: Int) -> Int:
    """Counts complete `+PONG\\r\\n` responses (7 B each)."""
    var total = carry_bytes + len(span)
    var frame_len = RESP_RESP_STR.byte_length()
    var count = total // frame_len
    carry_bytes = total % frame_len
    return count


# ===-----------------------------------------------------------------------===#
# Server P2300 Pipeline: RecvBuffered -> Then(parse+release) -> LetValue(Send)
# ===-----------------------------------------------------------------------===#


struct _ServerSendSpec(TrivialRegisterPassable):
    var ctx: MutOpaquePointer[MutUntrackedOrigin]
    var req_count: Int

    def __init__(
        out self, ctx: MutOpaquePointer[MutUntrackedOrigin], req_count: Int
    ):
        self.ctx = ctx
        self.req_count = req_count


struct _ServerConnPin[P: Proactor](not Movable):
    """Pinned server connection with `rearm_hdr` at offset 0 for zero-alloc LIFO re-arm.
    """

    var rearm_hdr: IntrusiveOpHeader
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Int32
    var proto: UInt8
    var resp_buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var single_resp_len: Int
    var rx_carry: Int
    var total_reqs_served: Int
    var stop: Bool
    var op_slot: PinnedSlot[_ServerPipePinOp[Self.P]]
    var has_op: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Int32,
        proto: UInt8,
        resp_buf: ImmPointer[UInt8, MutUntrackedOrigin],
        single_resp_len: Int,
    ):
        self.rearm_hdr = IntrusiveOpHeader(OpKind.TASK, Self._on_rearm)
        self.proactor = proactor
        self.fd = fd
        self.proto = proto
        self.resp_buf = resp_buf
        self.single_resp_len = single_resp_len
        self.rx_carry = 0
        self.total_reqs_served = 0
        self.stop = False
        self.op_slot = PinnedSlot[_ServerPipePinOp[Self.P]]()
        self.has_op = False

    def __deinit__(deinit self):
        if self.has_op:
            self.op_slot^.unsafe_deinit()
        else:
            self.op_slot^.unsafe_forget()

    @staticmethod
    def _on_rearm(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        if not self_ptr[].stop:
            self_ptr[].start_next(worker)

    def start_next(mut self, mut worker: WorkerHandle):
        if self.has_op:
            self.op_slot.unsafe_deinit_in_place()
            self.has_op = False
        var self_ctx = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var proactor_ptr = self.proactor
        var fd_val = self.fd

        def _mk_op() {
            imm proactor_ptr, imm fd_val, imm self_ctx
        } -> _ServerPipePinOp[Self.P]:
            var s = LetValue(
                Then(
                    RecvBufferedSender[Self.P](
                        proactor_ptr, fd_val, 0, self_ctx
                    ),
                    _srv_pin_parse_and_release[Self.P],
                ),
                _srv_pin_make_send[Self.P],
            )
            var s2 = (
                Pointer(to=s)
                .unsafe_bitcast[_ServerPipePinSender[Self.P]]()
                .unsafe_take_pointee()
            )
            forget_deinit(s^)
            return s2^.connect(_ServerPinReceiver[Self.P](self_ctx))

        self.op_slot.unsafe_write(init_with=_mk_op)
        self.has_op = True
        self.op_slot.unsafe_assume_init().start(worker)


def _srv_pin_parse_and_release[
    P: Proactor
](var frame: LeaseFrame) -> _ServerSendSpec:
    var srv_ptr = frame.ctx.unsafe_bitcast[_ServerConnPin[P]]()
    var span = frame.lease.as_span()
    var req_count: Int
    if srv_ptr[].proto == PROTO_HTTP:
        req_count = _count_http_requests(span, srv_ptr[].rx_carry)
    else:
        req_count = _count_resp_pings(span, srv_ptr[].rx_carry)
    var ctx_out = frame^.release_ctx(srv_ptr[].proactor[])
    return _ServerSendSpec(ctx_out, req_count)


def _srv_pin_make_send[
    P: Proactor
](var spec: _ServerSendSpec) -> SendBytesSender[P]:
    var srv_ptr = spec.ctx.unsafe_bitcast[_ServerConnPin[P]]()
    var send_len = spec.req_count * srv_ptr[].single_resp_len
    srv_ptr[].total_reqs_served += spec.req_count
    return SendBytesSender[P](
        srv_ptr[].proactor,
        srv_ptr[].fd,
        srv_ptr[].resp_buf,
        send_len,
        spec.ctx,
    )


struct _ServerPinReceiver[P: Proactor](Receiver):
    var ctx: MutOpaquePointer[MutUntrackedOrigin]

    def __init__(out self, ctx: MutOpaquePointer[MutUntrackedOrigin]):
        self.ctx = ctx

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var ack = (
            Pointer(to=value).unsafe_bitcast[SendAck]().unsafe_take_pointee()
        )
        forget_deinit(value^)
        _ = ack
        var srv_ptr = self.ctx.unsafe_bitcast[_ServerConnPin[Self.P]]()
        if not srv_ptr[].stop:
            var hdr_ptr = Pointer(to=srv_ptr[].rearm_hdr).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            worker.push_lifo(hdr_ptr)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var srv_ptr = self.ctx.unsafe_bitcast[_ServerConnPin[Self.P]]()
        srv_ptr[].stop = True

    def set_stopped(deinit self, mut worker: WorkerHandle):
        var srv_ptr = self.ctx.unsafe_bitcast[_ServerConnPin[Self.P]]()
        srv_ptr[].stop = True


comptime _ServerPipePinSender[P: Proactor] = type_of(
    LetValue(
        Then(
            RecvBufferedSender[P](
                MutPointer[P, MutUntrackedOrigin](unsafe_from_address=8),
                Int32(0),
                UInt16(0),
                MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8),
            ),
            _srv_pin_parse_and_release[P],
        ),
        _srv_pin_make_send[P],
    )
)
comptime _ServerPipePinOp[P: Proactor] = _ServerPipePinSender[P].OpState[
    _ServerPinReceiver[P]
]


# ===-----------------------------------------------------------------------===#
# Client P2300 Pipeline: SendBytes -> LetValue(RecvBuffered) -> Then(verify)
# ===-----------------------------------------------------------------------===#


struct _ClientAck(TrivialRegisterPassable):
    var ctx: MutOpaquePointer[MutUntrackedOrigin]
    var replies: Int

    def __init__(
        out self, ctx: MutOpaquePointer[MutUntrackedOrigin], replies: Int
    ):
        self.ctx = ctx
        self.replies = replies


def _client_make_recv[P: Proactor](var ack: SendAck) -> RecvBufferedSender[P]:
    var cli_ptr = ack.ctx.unsafe_bitcast[_ClientConnPin[P]]()
    return RecvBufferedSender[P](cli_ptr[].proactor, cli_ptr[].fd, 0, ack.ctx)


def _client_parse_and_release[P: Proactor](var frame: LeaseFrame) -> _ClientAck:
    var cli_ptr = frame.ctx.unsafe_bitcast[_ClientConnPin[P]]()
    var span = frame.lease.as_span()
    var replies: Int
    if cli_ptr[].proto == PROTO_HTTP:
        replies = _count_http_responses(span, cli_ptr[].rx_carry)
    else:
        replies = _count_resp_pongs(span, cli_ptr[].rx_carry)
    var ctx_out = frame^.release_ctx(cli_ptr[].proactor[])
    return _ClientAck(ctx_out, replies)


struct _ClientRoundReceiver[P: Proactor](Receiver):
    var ctx: MutOpaquePointer[MutUntrackedOrigin]

    def __init__(out self, ctx: MutOpaquePointer[MutUntrackedOrigin]):
        self.ctx = ctx

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var ack = (
            Pointer(to=value).unsafe_bitcast[_ClientAck]().unsafe_take_pointee()
        )
        forget_deinit(value^)
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin[Self.P]]()
        cli_ptr[].replies_in_batch += ack.replies
        if cli_ptr[].replies_in_batch >= cli_ptr[].target_batch:
            cli_ptr[].batch_done = True
        else:
            var hdr_ptr = Pointer(
                to=cli_ptr[].cont_recv_hdr
            ).unsafe_origin_cast[MutUntrackedOrigin]()
            worker.push_lifo(hdr_ptr)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin[Self.P]]()
        cli_ptr[].failed = True
        cli_ptr[].batch_done = True

    def set_stopped(deinit self, mut worker: WorkerHandle):
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin[Self.P]]()
        cli_ptr[].failed = True
        cli_ptr[].batch_done = True


struct _ClientContRecvReceiver[P: Proactor](Receiver):
    var ctx: MutOpaquePointer[MutUntrackedOrigin]

    def __init__(out self, ctx: MutOpaquePointer[MutUntrackedOrigin]):
        self.ctx = ctx

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var ack = (
            Pointer(to=value).unsafe_bitcast[_ClientAck]().unsafe_take_pointee()
        )
        forget_deinit(value^)
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin[Self.P]]()
        cli_ptr[].replies_in_batch += ack.replies
        if cli_ptr[].replies_in_batch >= cli_ptr[].target_batch:
            cli_ptr[].batch_done = True
        else:
            var hdr_ptr = Pointer(
                to=cli_ptr[].cont_recv_hdr
            ).unsafe_origin_cast[MutUntrackedOrigin]()
            worker.push_lifo(hdr_ptr)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin[Self.P]]()
        cli_ptr[].failed = True
        cli_ptr[].batch_done = True

    def set_stopped(deinit self, mut worker: WorkerHandle):
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin[Self.P]]()
        cli_ptr[].failed = True
        cli_ptr[].batch_done = True


comptime _ClientPipeSender[P: Proactor] = type_of(
    Then(
        LetValue(
            SendBytesSender[P](
                MutPointer[P, MutUntrackedOrigin](unsafe_from_address=8),
                Int32(0),
                ImmPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=8),
                0,
                MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8),
            ),
            _client_make_recv[P],
        ),
        _client_parse_and_release[P],
    )
)
comptime _ClientPipeOp[P: Proactor] = _ClientPipeSender[P].OpState[
    _ClientRoundReceiver[P]
]
comptime _ClientContRecvSender[P: Proactor] = type_of(
    Then(
        RecvBufferedSender[P](
            MutPointer[P, MutUntrackedOrigin](unsafe_from_address=8),
            Int32(0),
            UInt16(0),
            MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8),
        ),
        _client_parse_and_release[P],
    )
)
comptime _ClientContRecvOp[P: Proactor] = _ClientContRecvSender[P].OpState[
    _ClientContRecvReceiver[P]
]


struct _ClientConnPin[P: Proactor](not Movable):
    var cont_recv_hdr: IntrusiveOpHeader
    var proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var fd: Int32
    var proto: UInt8
    var req_buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var single_req_len: Int
    var rx_carry: Int
    var target_batch: Int
    var replies_in_batch: Int
    var batch_done: Bool
    var failed: Bool
    var op_slot: PinnedSlot[_ClientPipeOp[Self.P]]
    var has_op: Bool
    var cont_slot: PinnedSlot[_ClientContRecvOp[Self.P]]
    var has_cont: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Int32,
        proto: UInt8,
        req_buf: ImmPointer[UInt8, MutUntrackedOrigin],
        single_req_len: Int,
    ):
        self.cont_recv_hdr = IntrusiveOpHeader(OpKind.TASK, Self._on_cont_recv)
        self.proactor = proactor
        self.fd = fd
        self.proto = proto
        self.req_buf = req_buf
        self.single_req_len = single_req_len
        self.rx_carry = 0
        self.target_batch = 1
        self.replies_in_batch = 0
        self.batch_done = False
        self.failed = False
        self.op_slot = PinnedSlot[_ClientPipeOp[Self.P]]()
        self.has_op = False
        self.cont_slot = PinnedSlot[_ClientContRecvOp[Self.P]]()
        self.has_cont = False

    def __deinit__(deinit self):
        if self.has_cont:
            self.cont_slot^.unsafe_deinit()
        else:
            self.cont_slot^.unsafe_forget()
        if self.has_op:
            self.op_slot^.unsafe_deinit()
        else:
            self.op_slot^.unsafe_forget()

    @staticmethod
    def _on_cont_recv(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        self_ptr[].start_cont_recv(worker)

    def start_cont_recv(mut self, mut worker: WorkerHandle):
        if self.has_cont:
            self.cont_slot.unsafe_deinit_in_place()
            self.has_cont = False
        var self_ctx = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var proactor_ptr = self.proactor
        var fd_val = self.fd

        def _mk_cont() {
            imm proactor_ptr, imm fd_val, imm self_ctx
        } -> _ClientContRecvOp[Self.P]:
            var s = Then(
                RecvBufferedSender[Self.P](proactor_ptr, fd_val, 0, self_ctx),
                _client_parse_and_release[Self.P],
            )
            var s2 = (
                Pointer(to=s)
                .unsafe_bitcast[_ClientContRecvSender[Self.P]]()
                .unsafe_take_pointee()
            )
            forget_deinit(s^)
            return s2^.connect(_ClientContRecvReceiver[Self.P](self_ctx))

        self.cont_slot.unsafe_write(init_with=_mk_cont)
        self.has_cont = True
        self.cont_slot.unsafe_assume_init().start(worker)

    def start_batch(mut self, batch_size: Int, mut worker: WorkerHandle):
        if self.has_op:
            self.op_slot.unsafe_deinit_in_place()
            self.has_op = False
        self.target_batch = batch_size
        self.replies_in_batch = 0
        self.batch_done = False
        self.failed = False

        var self_ctx = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var proactor_ptr = self.proactor
        var fd_val = self.fd
        var req_ptr = self.req_buf
        var send_len = batch_size * self.single_req_len

        def _mk_op() {
            imm proactor_ptr,
            imm fd_val,
            imm req_ptr,
            imm send_len,
            imm self_ctx,
        } -> _ClientPipeOp[Self.P]:
            var s = Then(
                LetValue(
                    SendBytesSender[Self.P](
                        proactor_ptr, fd_val, req_ptr, send_len, self_ctx
                    ),
                    _client_make_recv[Self.P],
                ),
                _client_parse_and_release[Self.P],
            )
            var s2 = (
                Pointer(to=s)
                .unsafe_bitcast[_ClientPipeSender[Self.P]]()
                .unsafe_take_pointee()
            )
            forget_deinit(s^)
            return s2^.connect(_ClientRoundReceiver[Self.P](self_ctx))

        self.op_slot.unsafe_write(init_with=_mk_op)
        self.has_op = True
        self.op_slot.unsafe_assume_init().start(worker)


# ===-----------------------------------------------------------------------===#
# Loopback Socket Setup & Latency / Stats Helpers
# ===-----------------------------------------------------------------------===#


def _fill_repeated(
    dst: MutPointer[UInt8, MutUntrackedOrigin],
    src_str: StaticString,
    repeats: Int,
):
    var s = String(src_str)
    var slen = s.byte_length()
    var sp = s.unsafe_ptr()
    for r in range(repeats):
        for i in range(slen):
            dst[unsafe_offset=r * slen + i] = sp[unsafe_offset=i]


def _setup_loopback_pair[
    P: Proactor
](
    mut proactor: P, mut env: _L0LoopEnv, mut worker: WorkerHandle
) raises -> Tuple[Int32, Int32, Int32]:
    """Creates non-blocking TCP loopback `(listen_fd, server_fd, client_fd)` via `P`.
    """
    var lfd = Int32(socket(AF_INET, SOCK_STREAM, 0))
    if lfd < 0:
        raise Error("socket(listen) failed")
    _ = set_reuseaddr(lfd, True)
    _ = set_nonblocking(lfd)
    _ = set_nosigpipe(lfd, True)
    _register_bench_fd(proactor, lfd, is_listener=True)

    var bind_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    var rc_bind = bind(
        lfd,
        Pointer(to=bind_sa).unsafe_bitcast[NoneType](),
        c_uint(size_of[sockaddr_in]()),
    )
    _ = bind_sa
    if rc_bind != 0:
        _ = close(lfd)
        raise Error("bind(127.0.0.1:0) failed")
    if listen(lfd, c_int(128)) != 0:
        _ = close(lfd)
        raise Error("listen failed")

    var bound_sa = sockaddr_in()
    var bound_len = c_uint(size_of[sockaddr_in]())
    if (
        getsockname(
            lfd,
            Pointer(to=bound_sa).unsafe_bitcast[NoneType](),
            Pointer(to=bound_len),
        )
        != 0
    ):
        _ = close(lfd)
        raise Error("getsockname failed")
    var port = sockaddr_in_port(bound_sa)

    var cfd = Int32(socket(AF_INET, SOCK_STREAM, 0))
    if cfd < 0:
        _ = close(lfd)
        raise Error("socket(client) failed")
    _ = set_nonblocking(cfd)
    _ = set_nosigpipe(cfd, True)
    _ = set_tcp_nodelay(cfd, True)
    _register_bench_fd(proactor, cfd, is_listener=False)

    var conn_hdr = IntrusiveOpHeader()
    var peer_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), port)
    proactor.submit_connect(
        Pointer(to=conn_hdr).unsafe_origin_cast[MutUntrackedOrigin](),
        cfd,
        Pointer(to=peer_sa)
        .unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        UInt32(size_of[sockaddr_in]()),
        worker,
    )
    _ = peer_sa

    var acc_hdr = IntrusiveOpHeader()
    proactor.submit_accept_multi(
        Pointer(to=acc_hdr).unsafe_origin_cast[MutUntrackedOrigin](),
        lfd,
        worker,
    )
    _ = proactor.flush_sq()

    while not conn_hdr.is_done() or not acc_hdr.is_done():
        _drain_l0_queues(env, worker)
        if conn_hdr.is_done() and acc_hdr.is_done():
            break
        _ = proactor.poll_and_wait(Optional(UInt64(5_000_000)), worker)
        _drain_l0_queues(env, worker)

    if conn_hdr.res < 0 or acc_hdr.res < 0:
        _ = close(cfd)
        _ = close(lfd)
        raise Error("connect/accept handshake failed")

    var sfd = acc_hdr.res
    _ = set_nonblocking(sfd)
    _ = set_nosigpipe(sfd, True)
    _ = set_tcp_nodelay(sfd, True)
    _register_bench_fd(proactor, sfd, is_listener=False)
    return (lfd, sfd, cfd)


def _setup_unix_pair[
    P: Proactor
](mut proactor: P) raises -> Tuple[Int32, Int32, Int32]:
    """Creates non-blocking `AF_UNIX` stream socketpair `(-1, sfd, cfd)`."""
    var sv = Array[c_int, 2](fill=-1)
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var rc = external_call["socketpair", c_int](
            AF_UNIX, SOCK_STREAM, c_int(0), sv.unsafe_ptr()
        )
        if rc != 0:
            raise Error("socketpair(AF_UNIX) failed")
    else:
        raise Error("socketpair unsupported on this target")
    var sfd = Int32(sv[0])
    var cfd = Int32(sv[1])
    _ = set_nonblocking(sfd)
    _ = set_nosigpipe(sfd, True)
    _ = set_nonblocking(cfd)
    _ = set_nosigpipe(cfd, True)
    _register_bench_fd(proactor, sfd, is_listener=False)
    _register_bench_fd(proactor, cfd, is_listener=False)
    return (Int32(-1), sfd, cfd)


def _sort_u64(ptr: MutPointer[UInt64, MutUntrackedOrigin], n: Int):
    """In-place quicksort (iterative/recursive) over pre-allocated sample buffer.
    """
    if n <= 1:
        return
    # Insertion sort for small slices
    if n <= 24:
        for i in range(1, n):
            var key = ptr[unsafe_offset=i]
            var j = i - 1
            while j >= 0 and ptr[unsafe_offset=j] > key:
                ptr[unsafe_offset=j + 1] = ptr[unsafe_offset=j]
                j -= 1
            ptr[unsafe_offset=j + 1] = key
        return

    var pivot = ptr[unsafe_offset=n // 2]
    var lo = 0
    var hi = n - 1
    while lo <= hi:
        while ptr[unsafe_offset=lo] < pivot:
            lo += 1
        while ptr[unsafe_offset=hi] > pivot:
            hi -= 1
        if lo <= hi:
            var tmp = ptr[unsafe_offset=lo]
            ptr[unsafe_offset=lo] = ptr[unsafe_offset=hi]
            ptr[unsafe_offset=hi] = tmp
            lo += 1
            hi -= 1
    if hi > 0:
        _sort_u64(ptr, hi + 1)
    if lo < n - 1:
        _sort_u64(ptr.unsafe_offset(lo), n - lo)


@fieldwise_init
struct _BenchMetrics(Copyable, Movable):
    var suite: String
    var variant: String
    var median_ns: UInt64
    var p99_ns: UInt64
    var p999_ns: UInt64
    var p9999_ns: UInt64
    var qps: Float64
    var wall_ms: Float64
    var total_reqs: Int
    var write_arms: Int
    var inline_writes: Int
    var syscalls: Int
    var alloc_count: UInt64
    var extra: String


def _run_protocol_bench[
    P: Proactor
](
    suite: String,
    variant: String,
    proto: UInt8,
    batch_size: Int,
    warmup_iters: Int,
    measure_iters: Int,
    samples_ptr: MutPointer[UInt64, MutUntrackedOrigin],
    clock: CalibratedClock,
    spy_active: Bool,
    use_unix: Bool = False,
) raises -> _BenchMetrics:
    var shard = CoreShard[P](
        shard_id=UInt16(0), config=ProactorConfig(allow_epoll_fallback=True)
    )
    var proactor_ptr = shard.proactor_ptr()
    _init_bench_proactor(proactor_ptr[])
    var env = _L0LoopEnv()
    var worker = _make_l0_worker(env)

    var pair = _setup_unix_pair(
        proactor_ptr[]
    ) if use_unix else _setup_loopback_pair(proactor_ptr[], env, worker)
    var lfd = pair[0]
    var sfd = pair[1]
    var cfd = pair[2]

    var req_str = HTTP_REQ_STR if proto == PROTO_HTTP else RESP_REQ_STR
    var resp_str = HTTP_RESP_STR if proto == PROTO_HTTP else RESP_RESP_STR
    var single_req_len = String(req_str).byte_length()
    var single_resp_len = String(resp_str).byte_length()

    var req_alloc = alloc(
        Layout[UInt8](length=single_req_len * MAX_PIPELINE_DEPTH)
    )
    var resp_alloc = alloc(
        Layout[UInt8](length=single_resp_len * MAX_PIPELINE_DEPTH)
    )
    var req_ptr = (
        req_alloc.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var resp_ptr = (
        resp_alloc.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _fill_repeated(
        req_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        req_str,
        MAX_PIPELINE_DEPTH,
    )
    _fill_repeated(
        resp_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        resp_str,
        MAX_PIPELINE_DEPTH,
    )

    var allocs: UInt64 = 0
    var write_arms: Int
    var inline_writes: Int
    var syscalls: Int
    var t_start_all: UInt64
    var t_end_all: UInt64
    var hist = HdrLatencyHistogram()

    try:
        var srv = _ServerConnPin[P](
            proactor_ptr, sfd, proto, resp_ptr, single_resp_len
        )
        var cli = _ClientConnPin[P](
            proactor_ptr, cfd, proto, req_ptr, single_req_len
        )

        # Start server receive loop before client starts sending
        srv.start_next(worker)
        _drain_l0_queues(env, worker)

        # Warmup (populates readiness/ring state once before timed measurement)
        for _ in range(warmup_iters):
            cli.start_batch(batch_size, worker)
            while not cli.batch_done:
                _drain_l0_queues(env, worker)
                if cli.batch_done:
                    break
                _ = proactor_ptr[].poll_and_wait(None, worker)
                _drain_l0_queues(env, worker)
            if cli.failed:
                raise Error("client failed during warmup")

        # Reset steady-state counters & alloc_spy right before timed region
        var snap0 = snapshot_proactor(proactor_ptr[])
        var iw0 = _inline_write_completions(proactor_ptr[])

        if spy_active:
            var dl = OwnedDLHandle()
            var reset_fn = dl.get_function[NoneType]("perno_alloc_spy_reset")
            reset_fn()

        t_start_all = clock.now_raw()
        for iter_idx in range(measure_iters):
            var t0 = clock.now_raw()
            cli.start_batch(batch_size, worker)
            while not cli.batch_done:
                _drain_l0_queues(env, worker)
                if cli.batch_done:
                    break
                _ = proactor_ptr[].poll_and_wait(None, worker)
                _drain_l0_queues(env, worker)
            var t1 = clock.now_raw()
            if cli.failed:
                raise Error("client failed during measured run")
            var dt = clock.elapsed_ns(t0, t1)
            samples_ptr[unsafe_offset=iter_idx] = dt
            hist.record_ns(dt)
        t_end_all = clock.now_raw()

        if spy_active:
            var dl = OwnedDLHandle()
            var count_fn = dl.get_function[UInt64]("perno_alloc_spy_count")
            allocs = count_fn()

        var snap1 = snapshot_proactor(proactor_ptr[])
        write_arms = Int(snap1.write_arms - snap0.write_arms)
        inline_writes = _inline_write_completions(proactor_ptr[]) - iw0
        syscalls = Int(snap1.poll_syscalls - snap0.poll_syscalls)

        # Clean teardown outside timed region
        srv.stop = True
        var c_close = IntrusiveOpHeader()
        var s_close = IntrusiveOpHeader()
        var l_close = IntrusiveOpHeader()
        proactor_ptr[].submit_close(
            Pointer(to=c_close).unsafe_origin_cast[MutUntrackedOrigin](),
            cfd,
            worker,
        )
        proactor_ptr[].submit_close(
            Pointer(to=s_close).unsafe_origin_cast[MutUntrackedOrigin](),
            sfd,
            worker,
        )
        if lfd >= 0:
            proactor_ptr[].submit_close(
                Pointer(to=l_close).unsafe_origin_cast[MutUntrackedOrigin](),
                lfd,
                worker,
            )
        _ = proactor_ptr[].flush_sq()
        _ = proactor_ptr[].harvest_completions(64, worker)
        _drain_l0_queues(env, worker)
        _ = c_close
        _ = s_close
        _ = l_close
        _ = srv
        _ = cli

        if not _verify_zero_leaks(proactor_ptr[]):
            raise Error("BufLease leak detected in proactor")
    finally:
        _ = shard^
        dealloc(req_alloc^)
        dealloc(resp_alloc^)

    _sort_u64(samples_ptr, measure_iters)
    var med_ns = samples_ptr[unsafe_offset=measure_iters // 2]
    var p99_idx = (measure_iters * 99) // 100
    if p99_idx >= measure_iters:
        p99_idx = measure_iters - 1
    var p99_ns = samples_ptr[unsafe_offset=p99_idx]

    var total_ns = clock.elapsed_ns(t_start_all, t_end_all)
    var total_reqs = measure_iters * batch_size
    var qps = (
        Float64(total_reqs) * 1_000_000_000.0 / Float64(total_ns) if total_ns
        > 0 else 0.0
    )

    return _BenchMetrics(
        suite,
        variant,
        med_ns,
        p99_ns,
        hist.percentile_ns(99.9),
        hist.percentile_ns(99.99),
        qps,
        Float64(total_ns) / 1_000_000.0,
        total_reqs,
        write_arms,
        inline_writes,
        syscalls,
        allocs,
        String(t"batch={batch_size}"),
    )


def _setup_tcp_pair_2t() raises -> Tuple[Int32, Int32, Int32]:
    """Creates connected non-blocking TCP loopback `(lfd, sfd, cfd)` for 2-thread runs.
    """
    var lfd = Int32(socket(AF_INET, SOCK_STREAM, 0))
    if lfd < 0:
        raise Error("socket(listen) failed")
    _ = set_reuseaddr(lfd, True)
    _ = set_nosigpipe(lfd, True)

    var bind_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    var rc_bind = bind(
        lfd,
        Pointer(to=bind_sa).unsafe_bitcast[NoneType](),
        c_uint(size_of[sockaddr_in]()),
    )
    _ = bind_sa
    if rc_bind != 0:
        _ = close(lfd)
        raise Error("bind(127.0.0.1:0) failed")
    if listen(lfd, c_int(128)) != 0:
        _ = close(lfd)
        raise Error("listen failed")

    var bound_sa = sockaddr_in()
    var bound_len = c_uint(size_of[sockaddr_in]())
    if (
        getsockname(
            lfd,
            Pointer(to=bound_sa).unsafe_bitcast[NoneType](),
            Pointer(to=bound_len),
        )
        != 0
    ):
        _ = close(lfd)
        raise Error("getsockname failed")
    var port = sockaddr_in_port(bound_sa)

    var cfd = Int32(socket(AF_INET, SOCK_STREAM, 0))
    if cfd < 0:
        _ = close(lfd)
        raise Error("socket(client) failed")
    _ = set_nosigpipe(cfd, True)
    _ = set_tcp_nodelay(cfd, True)
    var peer_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), port)
    if (
        connect(
            cfd,
            Pointer(to=peer_sa).unsafe_bitcast[NoneType](),
            c_uint(size_of[sockaddr_in]()),
        )
        != 0
    ):
        _ = close(cfd)
        _ = close(lfd)
        raise Error("connect failed")
    _ = peer_sa

    var null_a = Optional[MutOpaquePointer[MutUntrackedOrigin]]()
    var null_l = Optional[MutPointer[c_uint, MutUntrackedOrigin]]()
    var sfd = Int32(external_call["accept", c_int](c_int(lfd), null_a, null_l))
    if sfd < 0:
        _ = close(cfd)
        _ = close(lfd)
        raise Error("accept failed")
    _ = set_nosigpipe(sfd, True)
    _ = set_tcp_nodelay(sfd, True)
    _ = set_nonblocking(sfd)
    _ = set_nonblocking(cfd)
    return (lfd, sfd, cfd)


def _setup_tcp_multi_2t(
    conns: Int,
    sfds: MutPointer[Int32, MutUntrackedOrigin],
    cfds: MutPointer[Int32, MutUntrackedOrigin],
) raises -> Int32:
    """Creates `conns` connected non-blocking TCP loopback pairs for 2T open-loop runs.
    """
    var lfd = Int32(socket(AF_INET, SOCK_STREAM, 0))
    if lfd < 0:
        raise Error("socket(listen) failed")
    _ = set_reuseaddr(lfd, True)
    _ = set_nosigpipe(lfd, True)

    var bind_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), UInt16(0))
    var rc_bind = bind(
        lfd,
        Pointer(to=bind_sa).unsafe_bitcast[NoneType](),
        c_uint(size_of[sockaddr_in]()),
    )
    _ = bind_sa
    if rc_bind != 0:
        _ = close(lfd)
        raise Error("bind(127.0.0.1:0) failed")
    if listen(lfd, c_int(conns + 16)) != 0:
        _ = close(lfd)
        raise Error("listen failed")

    var bound_sa = sockaddr_in()
    var bound_len = c_uint(size_of[sockaddr_in]())
    if (
        getsockname(
            lfd,
            Pointer(to=bound_sa).unsafe_bitcast[NoneType](),
            Pointer(to=bound_len),
        )
        != 0
    ):
        _ = close(lfd)
        raise Error("getsockname failed")
    var port = sockaddr_in_port(bound_sa)

    for i in range(conns):
        var cfd = Int32(socket(AF_INET, SOCK_STREAM, 0))
        if cfd < 0:
            _ = close(lfd)
            raise Error("socket(client) failed")
        _ = set_nosigpipe(cfd, True)
        _ = set_tcp_nodelay(cfd, True)
        var peer_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), port)
        if (
            connect(
                cfd,
                Pointer(to=peer_sa).unsafe_bitcast[NoneType](),
                c_uint(size_of[sockaddr_in]()),
            )
            != 0
        ):
            _ = close(cfd)
            _ = close(lfd)
            raise Error("connect failed")
        _ = peer_sa

        var null_a = Optional[MutOpaquePointer[MutUntrackedOrigin]]()
        var null_l = Optional[MutPointer[c_uint, MutUntrackedOrigin]]()
        var sfd = Int32(
            external_call["accept", c_int](c_int(lfd), null_a, null_l)
        )
        if sfd < 0:
            _ = close(cfd)
            _ = close(lfd)
            raise Error("accept failed")
        _ = set_nosigpipe(sfd, True)
        _ = set_tcp_nodelay(sfd, True)
        _ = set_nonblocking(sfd)
        _ = set_nonblocking(cfd)
        sfds[unsafe_offset=i] = sfd
        cfds[unsafe_offset=i] = cfd
    return lfd


@fieldwise_init
struct _L0SrvThreadArgs(Copyable, Movable):
    var sfd: Int32
    var proto: UInt8
    var resp_ptr: ImmPointer[UInt8, MutUntrackedOrigin]
    var single_resp_len: Int
    var warmup_reqs: Int
    var ready: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var stop: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var srv_write_arms: MutPointer[Int, MutUntrackedOrigin]
    var srv_inline_writes: MutPointer[Int, MutUntrackedOrigin]
    var srv_syscalls: MutPointer[Int, MutUntrackedOrigin]
    var leak_ok: MutPointer[Bool, MutUntrackedOrigin]


def _l0_srv_thread_entry[
    P: Proactor
](
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[
    MutUntrackedOrigin
]:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INTERACTIVE)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(1)
    var a = arg.unsafe_bitcast[_L0SrvThreadArgs]()
    var shard = CoreShard[P](
        shard_id=UInt16(1), config=ProactorConfig(allow_epoll_fallback=True)
    )
    var proactor_ptr = shard.proactor_ptr()
    try:
        _init_bench_proactor(proactor_ptr[])
    except:
        a[].ready[].store[ordering=Ordering.release](UInt8(2))
        _ = shard^
        return arg
    var env = _L0LoopEnv()
    var worker = _make_l0_worker(env)
    _register_bench_fd(proactor_ptr[], a[].sfd, is_listener=False)
    var srv = _ServerConnPin[P](
        proactor_ptr, a[].sfd, a[].proto, a[].resp_ptr, a[].single_resp_len
    )
    srv.start_next(worker)
    _drain_l0_queues(env, worker)
    _ = proactor_ptr[].flush_sq()
    a[].ready[].store[ordering=Ordering.release](UInt8(1))

    var snapped = False
    var wa0 = 0
    var iw0 = 0
    var sc0 = 0
    while a[].stop[].load[ordering=Ordering.acquire]() == 0 and not srv.stop:
        _drain_l0_queues(env, worker)
        if not snapped and srv.total_reqs_served >= a[].warmup_reqs:
            var s0 = snapshot_proactor(proactor_ptr[])
            wa0 = Int(s0.write_arms)
            iw0 = _inline_write_completions(proactor_ptr[])
            sc0 = Int(s0.poll_syscalls)
            snapped = True
        if a[].stop[].load[ordering=Ordering.acquire]() != 0 or srv.stop:
            break
        _ = proactor_ptr[].poll_and_wait(Optional(UInt64(1_000_000)), worker)
        _drain_l0_queues(env, worker)

    var s1 = snapshot_proactor(proactor_ptr[])
    a[].srv_write_arms[] = Int(s1.write_arms) - wa0
    a[].srv_inline_writes[] = _inline_write_completions(proactor_ptr[]) - iw0
    a[].srv_syscalls[] = Int(s1.poll_syscalls) - sc0

    srv.stop = True
    var s_close = IntrusiveOpHeader()
    proactor_ptr[].submit_close(
        Pointer(to=s_close).unsafe_origin_cast[MutUntrackedOrigin](),
        a[].sfd,
        worker,
    )
    _ = proactor_ptr[].flush_sq()
    _ = proactor_ptr[].harvest_completions(64, worker)
    _drain_l0_queues(env, worker)
    _ = s_close
    _ = srv
    a[].leak_ok[] = _verify_zero_leaks(proactor_ptr[])
    _ = shard^
    return arg


@fieldwise_init
struct _L0SrvMultiThreadArgs(Copyable, Movable):
    var sfds: MutPointer[Int32, MutUntrackedOrigin]
    var num_conns: Int
    var proto: UInt8
    var resp_ptr: ImmPointer[UInt8, MutUntrackedOrigin]
    var single_resp_len: Int
    var warmup_reqs: Int
    var ready: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var stop: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var srv_write_arms: MutPointer[Int, MutUntrackedOrigin]
    var srv_inline_writes: MutPointer[Int, MutUntrackedOrigin]
    var srv_syscalls: MutPointer[Int, MutUntrackedOrigin]
    var leak_ok: MutPointer[Bool, MutUntrackedOrigin]


def _l0_srv_multi_thread_entry[
    P: Proactor
](
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[
    MutUntrackedOrigin
]:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INTERACTIVE)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(1)
    var a = arg.unsafe_bitcast[_L0SrvMultiThreadArgs]()
    var n = a[].num_conns
    var shard = CoreShard[P](
        shard_id=UInt16(1), config=ProactorConfig(allow_epoll_fallback=True)
    )
    var proactor_ptr = shard.proactor_ptr()
    try:
        _init_bench_proactor(proactor_ptr[])
    except:
        a[].ready[].store[ordering=Ordering.release](UInt8(2))
        _ = shard^
        return arg
    var env = _L0LoopEnv()
    var worker = _make_l0_worker(env)

    var srvs_alloc = alloc(Layout[_ServerConnPin[P]](length=n))
    var srvs = srvs_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var proto = a[].proto
    var resp_ptr = a[].resp_ptr
    var single_resp_len = a[].single_resp_len

    for i in range(n):
        var sfd = a[].sfds[unsafe_offset=i]
        _register_bench_fd(proactor_ptr[], sfd, is_listener=False)

        def _mk_srv() {
            imm proactor_ptr,
            imm sfd,
            imm proto,
            imm resp_ptr,
            imm single_resp_len,
        } -> _ServerConnPin[P]:
            return _ServerConnPin[P](
                proactor_ptr, sfd, proto, resp_ptr, single_resp_len
            )

        srvs.unsafe_offset(i).unsafe_write(init_with=_mk_srv)
        srvs.unsafe_offset(i)[].start_next(worker)

    _drain_l0_queues(env, worker)
    _ = proactor_ptr[].flush_sq()
    a[].ready[].store[ordering=Ordering.release](UInt8(1))

    var snapped = False
    var wa0 = 0
    var iw0 = 0
    var sc0 = 0
    while a[].stop[].load[ordering=Ordering.acquire]() == 0:
        _drain_l0_queues(env, worker)
        if not snapped:
            var total_srv = 0
            for i in range(n):
                total_srv += srvs.unsafe_offset(i)[].total_reqs_served
            if total_srv >= a[].warmup_reqs:
                var s0 = snapshot_proactor(proactor_ptr[])
                wa0 = Int(s0.write_arms)
                iw0 = _inline_write_completions(proactor_ptr[])
                sc0 = Int(s0.poll_syscalls)
                snapped = True
        if a[].stop[].load[ordering=Ordering.acquire]() != 0:
            break
        _ = proactor_ptr[].poll_and_wait(Optional(UInt64(1_000_000)), worker)
        _drain_l0_queues(env, worker)

    var s1 = snapshot_proactor(proactor_ptr[])
    a[].srv_write_arms[] = Int(s1.write_arms) - wa0
    a[].srv_inline_writes[] = _inline_write_completions(proactor_ptr[]) - iw0
    a[].srv_syscalls[] = Int(s1.poll_syscalls) - sc0

    for i in range(n):
        srvs.unsafe_offset(i)[].stop = True
        var c_hdr = IntrusiveOpHeader()
        proactor_ptr[].submit_close(
            Pointer(to=c_hdr).unsafe_origin_cast[MutUntrackedOrigin](),
            a[].sfds[unsafe_offset=i],
            worker,
        )
        _ = proactor_ptr[].flush_sq()
        _ = proactor_ptr[].harvest_completions(64, worker)
        _drain_l0_queues(env, worker)
        _ = c_hdr
    for i in range(n):
        srvs.unsafe_offset(i).unsafe_deinit_pointee()
    dealloc(srvs_alloc^)
    a[].leak_ok[] = _verify_zero_leaks(proactor_ptr[])
    _ = shard^
    return arg


def _run_protocol_bench_2thread[
    P: Proactor
](
    suite: String,
    variant: String,
    proto: UInt8,
    batch_size: Int,
    warmup_iters: Int,
    measure_iters: Int,
    samples_ptr: MutPointer[UInt64, MutUntrackedOrigin],
    clock: CalibratedClock,
    spy_active: Bool,
) raises -> _BenchMetrics:
    """Honest 2-thread separate server+client Layer-0 benchmark over `P`."""
    var pair = _setup_tcp_pair_2t()
    var lfd = pair[0]
    var sfd = pair[1]
    var cfd = pair[2]

    var req_str = HTTP_REQ_STR if proto == PROTO_HTTP else RESP_REQ_STR
    var resp_str = HTTP_RESP_STR if proto == PROTO_HTTP else RESP_RESP_STR
    var single_req_len = String(req_str).byte_length()
    var single_resp_len = String(resp_str).byte_length()

    var req_alloc = alloc(
        Layout[UInt8](length=single_req_len * MAX_PIPELINE_DEPTH)
    )
    var resp_alloc = alloc(
        Layout[UInt8](length=single_resp_len * MAX_PIPELINE_DEPTH)
    )
    var req_ptr = (
        req_alloc.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var resp_ptr = (
        resp_alloc.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _fill_repeated(
        req_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        req_str,
        MAX_PIPELINE_DEPTH,
    )
    _fill_repeated(
        resp_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        resp_str,
        MAX_PIPELINE_DEPTH,
    )

    var ready = Atomic[UInt8](0)
    var stop = Atomic[UInt8](0)
    var srv_wa = 0
    var srv_iw = 0
    var srv_sc = 0
    var srv_leak_ok = False
    var sargs = _L0SrvThreadArgs(
        sfd,
        proto,
        resp_ptr,
        single_resp_len,
        warmup_iters * batch_size,
        Pointer(to=ready).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=stop).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=srv_wa).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=srv_iw).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=srv_sc).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=srv_leak_ok).unsafe_origin_cast[MutUntrackedOrigin](),
    )

    var allocs: UInt64 = 0
    var write_arms: Int
    var inline_writes: Int
    var syscalls: Int
    var t_start_all: UInt64
    var t_end_all: UInt64
    var srv_th = Thread()
    var spawned = False
    var hist = HdrLatencyHistogram()

    try:
        srv_th = Thread.spawn(
            _l0_srv_thread_entry[P],
            Pointer(to=sargs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        spawned = True
        while ready.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()
        if ready.load[ordering=Ordering.acquire]() != 1:
            raise Error("2T server proactor failed to initialize")

        var shard = CoreShard[P](
            shard_id=UInt16(0), config=ProactorConfig(allow_epoll_fallback=True)
        )
        var proactor_ptr = shard.proactor_ptr()
        _init_bench_proactor(proactor_ptr[])
        var env = _L0LoopEnv()
        var worker = _make_l0_worker(env)
        _register_bench_fd(proactor_ptr[], cfd, is_listener=False)

        var cli = _ClientConnPin[P](
            proactor_ptr, cfd, proto, req_ptr, single_req_len
        )

        for _ in range(warmup_iters):
            cli.start_batch(batch_size, worker)
            while not cli.batch_done:
                _drain_l0_queues(env, worker)
                if cli.batch_done:
                    break
                _ = proactor_ptr[].poll_and_wait(None, worker)
                _drain_l0_queues(env, worker)
            if cli.failed:
                raise Error("2T client failed during warmup")

        var cli_snap0 = snapshot_proactor(proactor_ptr[])
        var cli_iw0 = _inline_write_completions(proactor_ptr[])

        if spy_active:
            var dl = OwnedDLHandle()
            var reset_fn = dl.get_function[NoneType]("perno_alloc_spy_reset")
            reset_fn()

        t_start_all = clock.now_raw()
        for iter_idx in range(measure_iters):
            var t0 = clock.now_raw()
            cli.start_batch(batch_size, worker)
            while not cli.batch_done:
                _drain_l0_queues(env, worker)
                if cli.batch_done:
                    break
                _ = proactor_ptr[].poll_and_wait(None, worker)
                _drain_l0_queues(env, worker)
            var t1 = clock.now_raw()
            if cli.failed:
                raise Error("2T client failed during measured run")
            var dt = clock.elapsed_ns(t0, t1)
            samples_ptr[unsafe_offset=iter_idx] = dt
            hist.record_ns(dt)
        t_end_all = clock.now_raw()

        if spy_active:
            var dl = OwnedDLHandle()
            var count_fn = dl.get_function[UInt64]("perno_alloc_spy_count")
            allocs = count_fn()

        var cli_snap1 = snapshot_proactor(proactor_ptr[])
        var cli_wa = Int(cli_snap1.write_arms - cli_snap0.write_arms)
        var cli_iw = _inline_write_completions(proactor_ptr[]) - cli_iw0
        var cli_sc = Int(cli_snap1.poll_syscalls - cli_snap0.poll_syscalls)

        # Stop server thread cleanly outside timed + alloc_spy window
        stop.store[ordering=Ordering.release](UInt8(1))
        var c_close = IntrusiveOpHeader()
        proactor_ptr[].submit_close(
            Pointer(to=c_close).unsafe_origin_cast[MutUntrackedOrigin](),
            cfd,
            worker,
        )
        _ = proactor_ptr[].flush_sq()
        _ = proactor_ptr[].harvest_completions(64, worker)
        _drain_l0_queues(env, worker)
        _ = c_close
        _ = cli
        _ = srv_th.join()
        spawned = False
        _ = sargs
        _ = ready
        _ = stop
        _ = close(lfd)

        write_arms = cli_wa + srv_wa
        inline_writes = cli_iw + srv_iw
        syscalls = cli_sc + srv_sc

        if not _verify_zero_leaks(proactor_ptr[]) or not srv_leak_ok:
            raise Error("BufLease leak detected in 2T proactor")
        _ = shard^
    finally:
        if spawned:
            stop.store[ordering=Ordering.release](UInt8(1))
            _ = close(cfd)
            _ = srv_th.join()
            _ = close(lfd)
        _ = sargs
        _ = ready
        _ = stop
        dealloc(req_alloc^)
        dealloc(resp_alloc^)

    _sort_u64(samples_ptr, measure_iters)
    var med_ns = samples_ptr[unsafe_offset=measure_iters // 2]
    var p99_idx = (measure_iters * 99) // 100
    if p99_idx >= measure_iters:
        p99_idx = measure_iters - 1
    var p99_ns = samples_ptr[unsafe_offset=p99_idx]

    var total_ns = clock.elapsed_ns(t_start_all, t_end_all)
    var total_reqs = measure_iters * batch_size
    var qps = (
        Float64(total_reqs) * 1_000_000_000.0 / Float64(total_ns) if total_ns
        > 0 else 0.0
    )

    return _BenchMetrics(
        suite,
        variant,
        med_ns,
        p99_ns,
        hist.percentile_ns(99.9),
        hist.percentile_ns(99.99),
        qps,
        Float64(total_ns) / 1_000_000.0,
        total_reqs,
        write_arms,
        inline_writes,
        syscalls,
        allocs,
        String(t"2T;batch={batch_size}"),
    )


def _run_open_loop_bench_2thread[
    P: Proactor
](
    suite: String,
    variant: String,
    proto: UInt8,
    num_conns: Int,
    target_qps: Int,
    warmup_reqs: Int,
    total_reqs: Int,
    clock: CalibratedClock,
    spy_active: Bool,
) raises -> _BenchMetrics:
    """Open-loop rate-paced HDR benchmark (`t_done - t_scheduled`) eliminating coordinated omission.
    """
    var sfds_alloc = alloc(Layout[Int32](length=num_conns))
    var cfds_alloc = alloc(Layout[Int32](length=num_conns))
    var sfds = sfds_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var cfds = cfds_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var req_str = HTTP_REQ_STR if proto == PROTO_HTTP else RESP_REQ_STR
    var resp_str = HTTP_RESP_STR if proto == PROTO_HTTP else RESP_RESP_STR
    var single_req_len = String(req_str).byte_length()
    var single_resp_len = String(resp_str).byte_length()

    var req_alloc = alloc(Layout[UInt8](length=single_req_len))
    var resp_alloc = alloc(Layout[UInt8](length=single_resp_len))
    var req_ptr = (
        req_alloc.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var resp_ptr = (
        resp_alloc.unsafe_ptr()
        .unsafe_mut_cast[False]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _fill_repeated(
        req_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        req_str,
        1,
    )
    _fill_repeated(
        resp_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        resp_str,
        1,
    )

    var ready = Atomic[UInt8](0)
    var stop = Atomic[UInt8](0)
    var srv_wa = 0
    var srv_iw = 0
    var srv_sc = 0
    var srv_leak_ok = False
    var sargs = _L0SrvMultiThreadArgs(
        sfds,
        num_conns,
        proto,
        resp_ptr,
        single_resp_len,
        warmup_reqs,
        Pointer(to=ready).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=stop).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=srv_wa).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=srv_iw).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=srv_sc).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=srv_leak_ok).unsafe_origin_cast[MutUntrackedOrigin](),
    )

    var lfd: Int32 = -1
    var allocs: UInt64 = 0
    var write_arms: Int
    var inline_writes: Int
    var syscalls: Int
    var t_start_all: UInt64
    var t_end_all: UInt64
    var srv_th = Thread()
    var spawned = False
    var hist = HdrLatencyHistogram()

    var clis_alloc = alloc(Layout[_ClientConnPin[P]](length=num_conns))
    var clis = clis_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var busy_alloc = alloc(Layout[Bool](length=num_conns))
    var sched_alloc = alloc(Layout[UInt64](length=num_conns))
    var busy_ptr = busy_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var sched_ptr = sched_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    try:
        lfd = _setup_tcp_multi_2t(num_conns, sfds, cfds)
        srv_th = Thread.spawn(
            _l0_srv_multi_thread_entry[P],
            Pointer(to=sargs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        spawned = True
        while ready.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()
        if ready.load[ordering=Ordering.acquire]() != 1:
            raise Error("2T open-loop server proactor failed to initialize")

        var shard = CoreShard[P](
            shard_id=UInt16(0), config=ProactorConfig(allow_epoll_fallback=True)
        )
        var proactor_ptr = shard.proactor_ptr()
        _init_bench_proactor(proactor_ptr[])
        var env = _L0LoopEnv()
        var worker = _make_l0_worker(env)

        for i in range(num_conns):
            var cfd = cfds[unsafe_offset=i]
            _register_bench_fd(proactor_ptr[], cfd, is_listener=False)

            def _mk_cli() {
                imm proactor_ptr,
                imm cfd,
                imm proto,
                imm req_ptr,
                imm single_req_len,
            } -> _ClientConnPin[P]:
                return _ClientConnPin[P](
                    proactor_ptr, cfd, proto, req_ptr, single_req_len
                )

            clis.unsafe_offset(i).unsafe_write(init_with=_mk_cli)
            busy_ptr[unsafe_offset=i] = False
            sched_ptr[unsafe_offset=i] = UInt64(0)

        # Warmup across all connections
        for w in range(warmup_reqs):
            var idx = w % num_conns
            var cp = clis.unsafe_offset(idx)
            cp[].start_batch(1, worker)
            while not cp[].batch_done:
                _drain_l0_queues(env, worker)
                if cp[].batch_done:
                    break
                _ = proactor_ptr[].poll_and_wait(None, worker)
                _drain_l0_queues(env, worker)
            if cp[].failed:
                raise Error("2T open-loop client failed during warmup")

        var cli_snap0 = snapshot_proactor(proactor_ptr[])
        var cli_iw0 = _inline_write_completions(proactor_ptr[])
        if spy_active:
            var dl = OwnedDLHandle()
            var reset_fn = dl.get_function[NoneType]("perno_alloc_spy_reset")
            reset_fn()

        var interval_ns = UInt64(1_000_000_000 // target_qps)
        var next_issue = 0
        var completed = 0
        var in_flight = 0

        t_start_all = clock.now_raw()
        var base_ns = clock.now_ns()
        while completed < total_reqs:
            var now_ns = clock.now_ns()
            for k in range(num_conns):
                if not busy_ptr[unsafe_offset=k] and next_issue < total_reqs:
                    var sched_ns = base_ns + UInt64(next_issue) * interval_ns
                    if now_ns >= sched_ns:
                        sched_ptr[unsafe_offset=k] = sched_ns
                        busy_ptr[unsafe_offset=k] = True
                        in_flight += 1
                        next_issue += 1
                        clis.unsafe_offset(k)[].start_batch(1, worker)
                    else:
                        break
            if proactor_ptr[].should_flush_sq():
                _ = proactor_ptr[].flush_sq()
            _ = proactor_ptr[].harvest_completions(64, worker)
            _drain_l0_queues(env, worker)

            var done_ns = clock.now_ns()
            for k in range(num_conns):
                if busy_ptr[unsafe_offset=k]:
                    var cp = clis.unsafe_offset(k)
                    if cp[].batch_done:
                        if cp[].failed:
                            raise Error("2T open-loop client failed")
                        hist.record_open_loop(
                            sched_ptr[unsafe_offset=k], done_ns
                        )
                        busy_ptr[unsafe_offset=k] = False
                        in_flight -= 1
                        completed += 1

            if completed < total_reqs and in_flight == num_conns:
                _ = proactor_ptr[].poll_and_wait(
                    Optional(UInt64(50_000)), worker
                )
                _drain_l0_queues(env, worker)
            elif next_issue >= total_reqs and in_flight > 0:
                _ = proactor_ptr[].poll_and_wait(
                    Optional(UInt64(50_000)), worker
                )
                _drain_l0_queues(env, worker)
        t_end_all = clock.now_raw()

        if spy_active:
            var dl = OwnedDLHandle()
            var count_fn = dl.get_function[UInt64]("perno_alloc_spy_count")
            allocs = count_fn()

        var cli_snap1 = snapshot_proactor(proactor_ptr[])
        var cli_wa = Int(cli_snap1.write_arms - cli_snap0.write_arms)
        var cli_iw = _inline_write_completions(proactor_ptr[]) - cli_iw0
        var cli_sc = Int(cli_snap1.poll_syscalls - cli_snap0.poll_syscalls)

        stop.store[ordering=Ordering.release](UInt8(1))
        for k in range(num_conns):
            var c_close = IntrusiveOpHeader()
            proactor_ptr[].submit_close(
                Pointer(to=c_close).unsafe_origin_cast[MutUntrackedOrigin](),
                cfds[unsafe_offset=k],
                worker,
            )
            _ = proactor_ptr[].flush_sq()
            _ = proactor_ptr[].harvest_completions(64, worker)
            _drain_l0_queues(env, worker)
            _ = c_close
            clis.unsafe_offset(k).unsafe_deinit_pointee()

        _ = srv_th.join()
        spawned = False
        _ = close(lfd)

        write_arms = cli_wa + srv_wa
        inline_writes = cli_iw + srv_iw
        syscalls = cli_sc + srv_sc

        if not _verify_zero_leaks(proactor_ptr[]) or not srv_leak_ok:
            raise Error("BufLease leak detected in 2T open-loop proactor")
        _ = shard^
    finally:
        if spawned:
            stop.store[ordering=Ordering.release](UInt8(1))
            for k in range(num_conns):
                _ = close(cfds[unsafe_offset=k])
            _ = srv_th.join()
            if lfd >= 0:
                _ = close(lfd)
        _ = sargs
        _ = ready
        _ = stop
        dealloc(clis_alloc^)
        dealloc(busy_alloc^)
        dealloc(sched_alloc^)
        dealloc(sfds_alloc^)
        dealloc(cfds_alloc^)
        dealloc(req_alloc^)
        dealloc(resp_alloc^)

    var total_ns = clock.elapsed_ns(t_start_all, t_end_all)
    var qps = (
        Float64(total_reqs) * 1_000_000_000.0 / Float64(total_ns) if total_ns
        > 0 else 0.0
    )
    return _BenchMetrics(
        suite,
        variant,
        hist.percentile_ns(50.0),
        hist.percentile_ns(99.0),
        hist.percentile_ns(99.9),
        hist.percentile_ns(99.99),
        qps,
        Float64(total_ns) / 1_000_000.0,
        total_reqs,
        write_arms,
        inline_writes,
        syscalls,
        allocs,
        String(t"open_loop;conns={num_conns};target_qps={target_qps}"),
    )


def _current_rss_kb() -> Int64:
    var ru = rusage_t()
    if getrusage(RUSAGE_SELF, Pointer(to=ru)) != 0:
        return 0
    comptime if CompilationTarget.is_macos():
        return ru.ru_maxrss // 1024
    else:
        return ru.ru_maxrss


def _parse_proactor_override() raises -> String:
    var args = argv()
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a.startswith("--proactor="):
            return String(a.removeprefix("--proactor="))
        if a == "--proactor" and (i + 1) < len(args):
            return String(args[i + 1])
        i += 1
    return String("auto")


def _print_l0_json(ref rows: List[_BenchMetrics], rss_kb: Int64):
    print("\nJSON_BEGIN")
    print("[")
    for i in range(len(rows)):
        ref r = rows[i]
        var comma = "," if i + 1 < len(rows) else ""
        print(
            t'  {{"suite": "{r.suite}", "variant": "{r.variant}",'
            t' "qps": {Int(r.qps)}, "p50_us": {Float64(r.median_ns) / 1000.0},'
            t' "p99_us": {Float64(r.p99_ns) / 1000.0},'
            t' "p999_us": {Float64(r.p999_ns) / 1000.0},'
            t' "p9999_us": {Float64(r.p9999_ns) / 1000.0},'
            t' "wall_ms": {r.wall_ms}, "rss_kb": {rss_kb},'
            t' "syscalls": {r.syscalls}, "write_arms": {r.write_arms},'
            t' "inline_writes": {r.inline_writes}, "allocs": {r.alloc_count},'
            t' "extra": "{r.extra}"}}{comma}'
        )
    print("]")
    print("JSON_END")


def _run_l0_suite[
    P: Proactor
](
    backend_name: StaticString,
    clock: CalibratedClock,
    spy_active: Bool,
    samples_ptr: MutPointer[UInt64, MutUntrackedOrigin],
) raises:
    print(
        t"=== Perno Phase 2 Pure Layer-0 Loopback Benchmark ({backend_name}, 0"
        t" fibers, 2-Thread TCP + Open-Loop HDR) ==="
    )
    print("alloc_spy_active:", spy_active)

    var all_rows = List[_BenchMetrics]()

    # 1. TCP 127.0.0.1 HTTP/1.1 Pipelined (depth=16, 2-thread separate proactors)
    var http_pipe = _run_protocol_bench_2thread[P](
        "TCP 2T HTTP/1.1 P16",
        String(backend_name),
        PROTO_HTTP,
        MAX_PIPELINE_DEPTH,
        WARMUP_ITERS // 2,
        PIPELINE_BATCHES,
        samples_ptr,
        clock,
        spy_active,
    )
    var http_pipe_per_req_ns = http_pipe.median_ns // UInt64(MAX_PIPELINE_DEPTH)
    print(
        t"[TCP 2T HTTP/1.1 P16]"
        t" batch_p50={Float64(http_pipe.median_ns) / 1000.0} us"
        t" batch_p99={Float64(http_pipe.p99_ns) / 1000.0} us"
        t" (amort_per_req={Float64(http_pipe_per_req_ns) / 1000.0} us)"
        t" qps={Int(http_pipe.qps)} write_arms={http_pipe.write_arms}"
        t" inline_writes={http_pipe.inline_writes}"
        t" syscalls={http_pipe.syscalls}"
        t" allocs={http_pipe.alloc_count}"
    )

    # 2. TCP 127.0.0.1 RESP Pipelined (depth=16, 2-thread separate proactors)
    var resp_pipe = _run_protocol_bench_2thread[P](
        "TCP 2T RESP P16",
        String(backend_name),
        PROTO_RESP,
        MAX_PIPELINE_DEPTH,
        WARMUP_ITERS // 2,
        PIPELINE_BATCHES,
        samples_ptr,
        clock,
        spy_active,
    )
    var resp_pipe_per_req_ns = resp_pipe.median_ns // UInt64(MAX_PIPELINE_DEPTH)
    print(
        t"[TCP 2T RESP     P16]"
        t" batch_p50={Float64(resp_pipe.median_ns) / 1000.0} us"
        t" batch_p99={Float64(resp_pipe.p99_ns) / 1000.0} us"
        t" (amort_per_req={Float64(resp_pipe_per_req_ns) / 1000.0} us)"
        t" qps={Int(resp_pipe.qps)} write_arms={resp_pipe.write_arms}"
        t" inline_writes={resp_pipe.inline_writes}"
        t" syscalls={resp_pipe.syscalls}"
        t" allocs={resp_pipe.alloc_count}"
    )

    # 3. TCP 127.0.0.1 Unpipelined 1-in-flight RTT (2-thread loopback)
    var http_tcp_rtt = _run_protocol_bench_2thread[P](
        "TCP 2T HTTP/1.1 RTT",
        String(backend_name),
        PROTO_HTTP,
        1,
        WARMUP_ITERS,
        RTT_SAMPLES,
        samples_ptr,
        clock,
        spy_active,
    )
    print(
        t"[TCP 2T HTTP/1.1 RTT]"
        t" p50={Float64(http_tcp_rtt.median_ns) / 1000.0} us"
        t" p99={Float64(http_tcp_rtt.p99_ns) / 1000.0} us"
        t" qps={Int(http_tcp_rtt.qps)} write_arms={http_tcp_rtt.write_arms}"
        t" inline_writes={http_tcp_rtt.inline_writes}"
        t" syscalls={http_tcp_rtt.syscalls}"
        t" allocs={http_tcp_rtt.alloc_count}"
    )

    var resp_tcp_rtt = _run_protocol_bench_2thread[P](
        "TCP 2T RESP RTT",
        String(backend_name),
        PROTO_RESP,
        1,
        WARMUP_ITERS,
        RTT_SAMPLES,
        samples_ptr,
        clock,
        spy_active,
    )
    print(
        t"[TCP 2T RESP     RTT]"
        t" p50={Float64(resp_tcp_rtt.median_ns) / 1000.0} us"
        t" p99={Float64(resp_tcp_rtt.p99_ns) / 1000.0} us"
        t" qps={Int(resp_tcp_rtt.qps)} write_arms={resp_tcp_rtt.write_arms}"
        t" inline_writes={resp_tcp_rtt.inline_writes}"
        t" syscalls={resp_tcp_rtt.syscalls}"
        t" allocs={resp_tcp_rtt.alloc_count}"
    )

    # 4. AF_UNIX Loopback Hot 1-in-flight RTT (1T same-proactor)
    var http_unix_rtt = _run_protocol_bench[P](
        "UNIX 1T HTTP/1.1 RTT",
        String(backend_name),
        PROTO_HTTP,
        1,
        WARMUP_ITERS,
        RTT_SAMPLES,
        samples_ptr,
        clock,
        spy_active,
        True,
    )
    print(
        t"[UNIX 1T HTTP/1.1 RTT]"
        t" p50={Float64(http_unix_rtt.median_ns) / 1000.0} us"
        t" p99={Float64(http_unix_rtt.p99_ns) / 1000.0} us"
        t" qps={Int(http_unix_rtt.qps)} write_arms={http_unix_rtt.write_arms}"
        t" inline_writes={http_unix_rtt.inline_writes}"
        t" syscalls={http_unix_rtt.syscalls}"
        t" allocs={http_unix_rtt.alloc_count}"
    )

    var resp_unix_rtt = _run_protocol_bench[P](
        "UNIX 1T RESP RTT",
        String(backend_name),
        PROTO_RESP,
        1,
        WARMUP_ITERS,
        RTT_SAMPLES,
        samples_ptr,
        clock,
        spy_active,
        True,
    )
    print(
        t"[UNIX 1T RESP     RTT]"
        t" p50={Float64(resp_unix_rtt.median_ns) / 1000.0} us"
        t" p99={Float64(resp_unix_rtt.p99_ns) / 1000.0} us"
        t" qps={Int(resp_unix_rtt.qps)} write_arms={resp_unix_rtt.write_arms}"
        t" inline_writes={resp_unix_rtt.inline_writes}"
        t" syscalls={resp_unix_rtt.syscalls}"
        t" allocs={resp_unix_rtt.alloc_count}"
    )

    # 5. Open-Loop Rate-Paced HDR Benchmarks (`t_done - t_scheduled`, zero coordinated omission)
    var http_ol = _run_open_loop_bench_2thread[P](
        "TCP 2T HTTP/1.1 Open-Loop HDR",
        String(backend_name),
        PROTO_HTTP,
        OPEN_LOOP_CONNS,
        OPEN_LOOP_TARGET_QPS,
        OPEN_LOOP_WARMUP,
        OPEN_LOOP_REQS,
        clock,
        spy_active,
    )
    print(
        t"[TCP 2T HTTP/1.1 OL ]"
        t" p50={Float64(http_ol.median_ns) / 1000.0} us"
        t" p99={Float64(http_ol.p99_ns) / 1000.0} us"
        t" p999={Float64(http_ol.p999_ns) / 1000.0} us"
        t" qps={Int(http_ol.qps)} write_arms={http_ol.write_arms}"
        t" syscalls={http_ol.syscalls} allocs={http_ol.alloc_count}"
    )

    var resp_ol = _run_open_loop_bench_2thread[P](
        "TCP 2T RESP Open-Loop HDR",
        String(backend_name),
        PROTO_RESP,
        OPEN_LOOP_CONNS,
        OPEN_LOOP_TARGET_QPS,
        OPEN_LOOP_WARMUP,
        OPEN_LOOP_REQS,
        clock,
        spy_active,
    )
    print(
        t"[TCP 2T RESP     OL ]"
        t" p50={Float64(resp_ol.median_ns) / 1000.0} us"
        t" p99={Float64(resp_ol.p99_ns) / 1000.0} us"
        t" p999={Float64(resp_ol.p999_ns) / 1000.0} us"
        t" qps={Int(resp_ol.qps)} write_arms={resp_ol.write_arms}"
        t" syscalls={resp_ol.syscalls} allocs={resp_ol.alloc_count}"
    )

    all_rows.append(http_pipe.copy())
    all_rows.append(resp_pipe.copy())
    all_rows.append(http_tcp_rtt.copy())
    all_rows.append(resp_tcp_rtt.copy())
    all_rows.append(http_unix_rtt.copy())
    all_rows.append(resp_unix_rtt.copy())
    all_rows.append(http_ol.copy())
    all_rows.append(resp_ol.copy())
    _print_l0_json(all_rows, _current_rss_kb())

    # Phase 2 Gate Assertions
    if spy_active:
        if (
            http_pipe.alloc_count != 0
            or resp_pipe.alloc_count != 0
            or http_tcp_rtt.alloc_count != 0
            or resp_tcp_rtt.alloc_count != 0
            or http_unix_rtt.alloc_count != 0
            or resp_unix_rtt.alloc_count != 0
            or http_ol.alloc_count != 0
            or resp_ol.alloc_count != 0
        ):
            raise Error("Phase 2 gate FAILED: non-zero steady-state allocs")
    if (
        http_pipe.write_arms != 0
        or resp_pipe.write_arms != 0
        or http_tcp_rtt.write_arms != 0
        or resp_tcp_rtt.write_arms != 0
        or http_unix_rtt.write_arms != 0
        or resp_unix_rtt.write_arms != 0
        or http_ol.write_arms != 0
        or resp_ol.write_arms != 0
    ):
        raise Error("Phase 2 gate FAILED: write arm count != 0 on ready writes")
    if http_pipe_per_req_ns >= 10_000 or resp_pipe_per_req_ns >= 10_000:
        raise Error(
            t"Phase 2 gate FAILED: TCP pipelined per-req RTT >= 10 us"
            t" (http={http_pipe_per_req_ns} ns,"
            t" resp={resp_pipe_per_req_ns} ns)"
        )
    if http_unix_rtt.median_ns >= 10_000 or resp_unix_rtt.median_ns >= 10_000:
        raise Error(
            t"Phase 2 gate FAILED: AF_UNIX 1-in-flight RTT >= 10 us"
            t" (http={http_unix_rtt.median_ns} ns,"
            t" resp={resp_unix_rtt.median_ns} ns)"
        )

    print("ALL PHASE 2 GATES PASSED!")


def main() raises:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INTERACTIVE)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(0)

    var clock = CalibratedClock()
    var dl = OwnedDLHandle()
    var spy_active = dl.check_symbol(
        "perno_alloc_spy_count"
    ) and dl.check_symbol("perno_alloc_spy_reset")
    if getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1" and not spy_active:
        raise Error(
            "PERNO_REQUIRE_ALLOC_SPY=1 requires alloc_spy interposition, "
            "but alloc_spy symbols are not loaded"
        )

    var proactor_arg = _parse_proactor_override()
    var samples_alloc = alloc(Layout[UInt64](length=RTT_SAMPLES))
    var samples_ptr = samples_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    try:
        comptime if CompilationTarget.is_macos():
            _run_l0_suite[KqueueProactor](
                "kqueue", clock, spy_active, samples_ptr
            )
        elif CompilationTarget.is_linux():
            if proactor_arg == "epoll":
                _run_l0_suite[EpollProactor](
                    "epoll", clock, spy_active, samples_ptr
                )
            elif proactor_arg == "uring":
                _run_l0_suite[IoUringProactor](
                    "io_uring", clock, spy_active, samples_ptr
                )
            else:
                var kind = probe_linux_proactor_kind(ProactorConfig())
                if kind == LinuxProactorKind.IO_URING:
                    _run_l0_suite[IoUringProactor](
                        "io_uring", clock, spy_active, samples_ptr
                    )
                else:
                    _run_l0_suite[EpollProactor](
                        "epoll", clock, spy_active, samples_ptr
                    )
        else:
            _run_l0_suite[DefaultProactor](
                "default", clock, spy_active, samples_ptr
            )
    finally:
        dealloc(samples_alloc^)
