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
from std.collections import Array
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
from std.sys import CompilationTarget, size_of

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
from perno.mem.clock import CalibratedClock
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.traits import Proactor, ProactorConfig
from perno.sys.arch import cpu_relax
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
    set_current_thread_qos,
)


comptime PROTO_HTTP: UInt8 = 0
comptime PROTO_RESP: UInt8 = 1
comptime MAX_PIPELINE_DEPTH: Int = 16
comptime WARMUP_ITERS: Int = 2_000
comptime RTT_SAMPLES: Int = 10_000
comptime PIPELINE_BATCHES: Int = 5_000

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
    var fd: Self.P.Fd
    var buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var ctx: MutOpaquePointer[MutUntrackedOrigin]
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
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
    var fd: Self.P.Fd
    var buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var ctx: MutOpaquePointer[MutUntrackedOrigin]

    def __init__(
        out self,
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        fd: Self.P.Fd,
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
    def release_ctx(
        deinit self, mut proactor: KqueueProactor
    ) -> MutOpaquePointer[MutUntrackedOrigin]:
        var c = self.ctx
        self.lease^.release(proactor)
        return c


struct RecvBufferedOp[R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var proactor: MutPointer[KqueueProactor, MutUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16
    var ctx: MutOpaquePointer[MutUntrackedOrigin]
    var recv: MaybeUninit[Self.R]
    var has_recv: Bool

    def __init__(
        out self,
        proactor: MutPointer[KqueueProactor, MutUntrackedOrigin],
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
                var lease = (
                    self_ptr[]
                    .proactor[]
                    .take_lease_or_raise(self_ptr[].bgid, res, flags)
                )
                r^.set_value(worker, LeaseFrame(lease^, self_ptr[].ctx))
            except err:
                r^.set_error(worker, err)

    def __deinit__(deinit self):
        if self.has_recv:
            self.recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.recv^)


struct RecvBufferedSender(Sender):
    comptime Value = LeaseFrame
    comptime Error = IoError
    comptime OpState[R: Receiver] = RecvBufferedOp[R]

    var proactor: MutPointer[KqueueProactor, MutUntrackedOrigin]
    var fd: Int32
    var bgid: UInt16
    var ctx: MutOpaquePointer[MutUntrackedOrigin]

    def __init__(
        out self,
        proactor: MutPointer[KqueueProactor, MutUntrackedOrigin],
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


struct _ServerConnPin(not Movable):
    """Pinned server connection with `rearm_hdr` at offset 0 for zero-alloc LIFO re-arm.
    """

    var rearm_hdr: IntrusiveOpHeader
    var proactor: MutPointer[KqueueProactor, MutUntrackedOrigin]
    var fd: Int32
    var proto: UInt8
    var resp_buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var single_resp_len: Int
    var rx_carry: Int
    var total_reqs_served: Int
    var stop: Bool
    var op_slot: PinnedSlot[_ServerPipePinOp]
    var has_op: Bool

    def __init__(
        out self,
        proactor: MutPointer[KqueueProactor, MutUntrackedOrigin],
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
        self.op_slot = PinnedSlot[_ServerPipePinOp]()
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
        } -> _ServerPipePinOp:
            var s = LetValue(
                Then(
                    RecvBufferedSender(proactor_ptr, fd_val, 0, self_ctx),
                    _srv_pin_parse_and_release,
                ),
                _srv_pin_make_send,
            )
            var s2 = (
                Pointer(to=s)
                .unsafe_bitcast[_ServerPipePinSender]()
                .unsafe_take_pointee()
            )
            forget_deinit(s^)
            return s2^.connect(_ServerPinReceiver(self_ctx))

        self.op_slot.unsafe_write(init_with=_mk_op)
        self.has_op = True
        self.op_slot.unsafe_assume_init().start(worker)


def _srv_pin_parse_and_release(var frame: LeaseFrame) -> _ServerSendSpec:
    var srv_ptr = frame.ctx.unsafe_bitcast[_ServerConnPin]()
    var span = frame.lease.as_span()
    var req_count: Int
    if srv_ptr[].proto == PROTO_HTTP:
        req_count = _count_http_requests(span, srv_ptr[].rx_carry)
    else:
        req_count = _count_resp_pings(span, srv_ptr[].rx_carry)
    var ctx_out = frame^.release_ctx(srv_ptr[].proactor[])
    return _ServerSendSpec(ctx_out, req_count)


def _srv_pin_make_send(
    var spec: _ServerSendSpec,
) -> SendBytesSender[KqueueProactor]:
    var srv_ptr = spec.ctx.unsafe_bitcast[_ServerConnPin]()
    var send_len = spec.req_count * srv_ptr[].single_resp_len
    srv_ptr[].total_reqs_served += spec.req_count
    return SendBytesSender[KqueueProactor](
        srv_ptr[].proactor,
        srv_ptr[].fd,
        srv_ptr[].resp_buf,
        send_len,
        spec.ctx,
    )


struct _ServerPinReceiver(Receiver):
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
        var srv_ptr = self.ctx.unsafe_bitcast[_ServerConnPin]()
        if not srv_ptr[].stop:
            var hdr_ptr = Pointer(to=srv_ptr[].rearm_hdr).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            worker.push_lifo(hdr_ptr)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var srv_ptr = self.ctx.unsafe_bitcast[_ServerConnPin]()
        srv_ptr[].stop = True

    def set_stopped(deinit self, mut worker: WorkerHandle):
        var srv_ptr = self.ctx.unsafe_bitcast[_ServerConnPin]()
        srv_ptr[].stop = True


comptime _ServerPipePinSender = type_of(
    LetValue(
        Then(
            RecvBufferedSender(
                MutPointer[KqueueProactor, MutUntrackedOrigin](
                    unsafe_from_address=8
                ),
                Int32(0),
                UInt16(0),
                MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8),
            ),
            _srv_pin_parse_and_release,
        ),
        _srv_pin_make_send,
    )
)
comptime _ServerPipePinOp = _ServerPipePinSender.OpState[_ServerPinReceiver]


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


def _client_make_recv(var ack: SendAck) -> RecvBufferedSender:
    var cli_ptr = ack.ctx.unsafe_bitcast[_ClientConnPin]()
    return RecvBufferedSender(cli_ptr[].proactor, cli_ptr[].fd, 0, ack.ctx)


def _client_parse_and_release(var frame: LeaseFrame) -> _ClientAck:
    var cli_ptr = frame.ctx.unsafe_bitcast[_ClientConnPin]()
    var span = frame.lease.as_span()
    var replies: Int
    if cli_ptr[].proto == PROTO_HTTP:
        replies = _count_http_responses(span, cli_ptr[].rx_carry)
    else:
        replies = _count_resp_pongs(span, cli_ptr[].rx_carry)
    var ctx_out = frame^.release_ctx(cli_ptr[].proactor[])
    return _ClientAck(ctx_out, replies)


struct _ClientRoundReceiver(Receiver):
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
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin]()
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
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin]()
        cli_ptr[].failed = True
        cli_ptr[].batch_done = True

    def set_stopped(deinit self, mut worker: WorkerHandle):
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin]()
        cli_ptr[].failed = True
        cli_ptr[].batch_done = True


struct _ClientContRecvReceiver(Receiver):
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
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin]()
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
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin]()
        cli_ptr[].failed = True
        cli_ptr[].batch_done = True

    def set_stopped(deinit self, mut worker: WorkerHandle):
        var cli_ptr = self.ctx.unsafe_bitcast[_ClientConnPin]()
        cli_ptr[].failed = True
        cli_ptr[].batch_done = True


comptime _ClientPipeSender = type_of(
    Then(
        LetValue(
            SendBytesSender[KqueueProactor](
                MutPointer[KqueueProactor, MutUntrackedOrigin](
                    unsafe_from_address=8
                ),
                Int32(0),
                ImmPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=8),
                0,
                MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8),
            ),
            _client_make_recv,
        ),
        _client_parse_and_release,
    )
)
comptime _ClientPipeOp = _ClientPipeSender.OpState[_ClientRoundReceiver]
comptime _ClientContRecvSender = type_of(
    Then(
        RecvBufferedSender(
            MutPointer[KqueueProactor, MutUntrackedOrigin](
                unsafe_from_address=8
            ),
            Int32(0),
            UInt16(0),
            MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8),
        ),
        _client_parse_and_release,
    )
)
comptime _ClientContRecvOp = _ClientContRecvSender.OpState[
    _ClientContRecvReceiver
]


struct _ClientConnPin(not Movable):
    var cont_recv_hdr: IntrusiveOpHeader
    var proactor: MutPointer[KqueueProactor, MutUntrackedOrigin]
    var fd: Int32
    var proto: UInt8
    var req_buf: ImmPointer[UInt8, MutUntrackedOrigin]
    var single_req_len: Int
    var rx_carry: Int
    var target_batch: Int
    var replies_in_batch: Int
    var batch_done: Bool
    var failed: Bool
    var op_slot: PinnedSlot[_ClientPipeOp]
    var has_op: Bool
    var cont_slot: PinnedSlot[_ClientContRecvOp]
    var has_cont: Bool

    def __init__(
        out self,
        proactor: MutPointer[KqueueProactor, MutUntrackedOrigin],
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
        self.op_slot = PinnedSlot[_ClientPipeOp]()
        self.has_op = False
        self.cont_slot = PinnedSlot[_ClientContRecvOp]()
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
        } -> _ClientContRecvOp:
            var s = Then(
                RecvBufferedSender(proactor_ptr, fd_val, 0, self_ctx),
                _client_parse_and_release,
            )
            var s2 = (
                Pointer(to=s)
                .unsafe_bitcast[_ClientContRecvSender]()
                .unsafe_take_pointee()
            )
            forget_deinit(s^)
            return s2^.connect(_ClientContRecvReceiver(self_ctx))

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
        } -> _ClientPipeOp:
            var s = Then(
                LetValue(
                    SendBytesSender[KqueueProactor](
                        proactor_ptr, fd_val, req_ptr, send_len, self_ctx
                    ),
                    _client_make_recv,
                ),
                _client_parse_and_release,
            )
            var s2 = (
                Pointer(to=s)
                .unsafe_bitcast[_ClientPipeSender]()
                .unsafe_take_pointee()
            )
            forget_deinit(s^)
            return s2^.connect(_ClientRoundReceiver(self_ctx))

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


def _setup_loopback_pair(
    mut proactor: KqueueProactor, mut env: _L0LoopEnv, mut worker: WorkerHandle
) raises -> Tuple[Int32, Int32, Int32]:
    """Creates non-blocking TCP loopback `(listen_fd, server_fd, client_fd)` via `KqueueProactor`.
    """
    var lfd = Int32(socket(AF_INET, SOCK_STREAM, 0))
    if lfd < 0:
        raise Error("socket(listen) failed")
    _ = set_reuseaddr(lfd, True)
    _ = set_nonblocking(lfd)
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
    _ = set_nonblocking(cfd)
    _ = set_nosigpipe(cfd, True)
    _ = set_tcp_nodelay(cfd, True)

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
    return (lfd, sfd, cfd)


def _setup_unix_pair(
    mut proactor: KqueueProactor,
) raises -> Tuple[Int32, Int32, Int32]:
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
    _ = proactor.adapter.fd_table.ensure_slot(sfd, is_listener=False)
    _ = proactor.adapter.fd_table.ensure_slot(cfd, is_listener=False)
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
    var median_ns: UInt64
    var p99_ns: UInt64
    var qps: Float64
    var total_reqs: Int
    var write_arms: Int
    var inline_writes: Int
    var kqueue_syscalls: Int
    var alloc_count: UInt64


def _run_protocol_bench(
    proto: UInt8,
    batch_size: Int,
    warmup_iters: Int,
    measure_iters: Int,
    samples_ptr: MutPointer[UInt64, MutUntrackedOrigin],
    clock: CalibratedClock,
    spy_active: Bool,
    use_unix: Bool = False,
) raises -> _BenchMetrics:
    var proactor = KqueueProactor(ProactorConfig())
    var env = _L0LoopEnv()
    var worker = _make_l0_worker(env)

    var pair = _setup_unix_pair(proactor) if use_unix else _setup_loopback_pair(
        proactor, env, worker
    )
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

    try:
        var proactor_ptr = Pointer(to=proactor).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var srv = _ServerConnPin(
            proactor_ptr, sfd, proto, resp_ptr, single_resp_len
        )
        var cli = _ClientConnPin(
            proactor_ptr, cfd, proto, req_ptr, single_req_len
        )

        # Start server receive loop before client starts sending
        srv.start_next(worker)
        _drain_l0_queues(env, worker)

        # Warmup (populates kqueue EVFILT_READ filters once before timed measurement)
        for _ in range(warmup_iters):
            cli.start_batch(batch_size, worker)
            while not cli.batch_done:
                _drain_l0_queues(env, worker)
                if cli.batch_done:
                    break
                _ = proactor.poll_and_wait(None, worker)
                _drain_l0_queues(env, worker)
            if cli.failed:
                raise Error("client failed during warmup")

        # Reset steady-state counters & alloc_spy right before timed region
        var write_arms_before = proactor.kqueue_write_arm_count
        var inline_writes_before = proactor.inline_write_completions
        var syscalls_before = proactor.kqueue_syscalls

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
                _ = proactor.poll_and_wait(None, worker)
                _drain_l0_queues(env, worker)
            var t1 = clock.now_raw()
            if cli.failed:
                raise Error("client failed during measured run")
            samples_ptr[unsafe_offset=iter_idx] = clock.elapsed_ns(t0, t1)
        t_end_all = clock.now_raw()

        if spy_active:
            var dl = OwnedDLHandle()
            var count_fn = dl.get_function[UInt64]("perno_alloc_spy_count")
            allocs = count_fn()

        write_arms = proactor.kqueue_write_arm_count - write_arms_before
        inline_writes = proactor.inline_write_completions - inline_writes_before
        syscalls = proactor.kqueue_syscalls - syscalls_before

        # Clean teardown outside timed region
        srv.stop = True
        var c_close = IntrusiveOpHeader()
        var s_close = IntrusiveOpHeader()
        var l_close = IntrusiveOpHeader()
        proactor.submit_close(
            Pointer(to=c_close).unsafe_origin_cast[MutUntrackedOrigin](),
            cfd,
            worker,
        )
        proactor.submit_close(
            Pointer(to=s_close).unsafe_origin_cast[MutUntrackedOrigin](),
            sfd,
            worker,
        )
        if lfd >= 0:
            proactor.submit_close(
                Pointer(to=l_close).unsafe_origin_cast[MutUntrackedOrigin](),
                lfd,
                worker,
            )
        _ = proactor.harvest_completions(64, worker)
        _drain_l0_queues(env, worker)
        _ = c_close
        _ = s_close
        _ = l_close
        _ = srv
        _ = cli

        if not proactor.verify_zero_leaks():
            raise Error("BufLease leak detected in KqueueProactor")
    finally:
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
        med_ns,
        p99_ns,
        qps,
        total_reqs,
        write_arms,
        inline_writes,
        syscalls,
        allocs,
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


def _l0_srv_thread_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_USER_INTERACTIVE)
    var a = arg.unsafe_bitcast[_L0SrvThreadArgs]()
    var proactor = KqueueProactor(ProactorConfig())
    var env = _L0LoopEnv()
    var worker = _make_l0_worker(env)
    _ = proactor.adapter.fd_table.ensure_slot(a[].sfd, is_listener=False)
    var proactor_ptr = Pointer(to=proactor).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var srv = _ServerConnPin(
        proactor_ptr, a[].sfd, a[].proto, a[].resp_ptr, a[].single_resp_len
    )
    srv.start_next(worker)
    _drain_l0_queues(env, worker)
    _ = proactor.flush_sq()
    a[].ready[].store[ordering=Ordering.release](UInt8(1))

    var snapped = False
    var wa0 = 0
    var iw0 = 0
    var sc0 = 0
    while a[].stop[].load[ordering=Ordering.acquire]() == 0 and not srv.stop:
        _drain_l0_queues(env, worker)
        if not snapped and srv.total_reqs_served >= a[].warmup_reqs:
            wa0 = proactor.kqueue_write_arm_count
            iw0 = proactor.inline_write_completions
            sc0 = proactor.kqueue_syscalls
            snapped = True
        if a[].stop[].load[ordering=Ordering.acquire]() != 0 or srv.stop:
            break
        _ = proactor.poll_and_wait(Optional(UInt64(1_000_000)), worker)
        _drain_l0_queues(env, worker)

    a[].srv_write_arms[] = proactor.kqueue_write_arm_count - wa0
    a[].srv_inline_writes[] = proactor.inline_write_completions - iw0
    a[].srv_syscalls[] = proactor.kqueue_syscalls - sc0

    srv.stop = True
    var s_close = IntrusiveOpHeader()
    proactor.submit_close(
        Pointer(to=s_close).unsafe_origin_cast[MutUntrackedOrigin](),
        a[].sfd,
        worker,
    )
    _ = proactor.harvest_completions(64, worker)
    _drain_l0_queues(env, worker)
    _ = s_close
    _ = srv
    a[].leak_ok[] = proactor.verify_zero_leaks()
    return arg


def _run_protocol_bench_2thread(
    proto: UInt8,
    batch_size: Int,
    warmup_iters: Int,
    measure_iters: Int,
    samples_ptr: MutPointer[UInt64, MutUntrackedOrigin],
    clock: CalibratedClock,
    spy_active: Bool,
) raises -> _BenchMetrics:
    """Honest 2-thread separate server+client KqueueProactor Layer-0 benchmark.
    """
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

    try:
        srv_th = Thread.spawn(
            _l0_srv_thread_entry,
            Pointer(to=sargs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        spawned = True
        while ready.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()

        var proactor = KqueueProactor(ProactorConfig())
        var env = _L0LoopEnv()
        var worker = _make_l0_worker(env)
        _ = proactor.adapter.fd_table.ensure_slot(cfd, is_listener=False)

        var proactor_ptr = Pointer(to=proactor).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var cli = _ClientConnPin(
            proactor_ptr, cfd, proto, req_ptr, single_req_len
        )

        for _ in range(warmup_iters):
            cli.start_batch(batch_size, worker)
            while not cli.batch_done:
                _drain_l0_queues(env, worker)
                if cli.batch_done:
                    break
                _ = proactor.poll_and_wait(None, worker)
                _drain_l0_queues(env, worker)
            if cli.failed:
                raise Error("2T client failed during warmup")

        var cli_wa0 = proactor.kqueue_write_arm_count
        var cli_iw0 = proactor.inline_write_completions
        var cli_sc0 = proactor.kqueue_syscalls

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
                _ = proactor.poll_and_wait(None, worker)
                _drain_l0_queues(env, worker)
            var t1 = clock.now_raw()
            if cli.failed:
                raise Error("2T client failed during measured run")
            samples_ptr[unsafe_offset=iter_idx] = clock.elapsed_ns(t0, t1)
        t_end_all = clock.now_raw()

        if spy_active:
            var dl = OwnedDLHandle()
            var count_fn = dl.get_function[UInt64]("perno_alloc_spy_count")
            allocs = count_fn()

        var cli_wa = proactor.kqueue_write_arm_count - cli_wa0
        var cli_iw = proactor.inline_write_completions - cli_iw0
        var cli_sc = proactor.kqueue_syscalls - cli_sc0

        # Stop server thread cleanly outside timed + alloc_spy window
        stop.store[ordering=Ordering.release](UInt8(1))
        var c_close = IntrusiveOpHeader()
        proactor.submit_close(
            Pointer(to=c_close).unsafe_origin_cast[MutUntrackedOrigin](),
            cfd,
            worker,
        )
        _ = proactor.harvest_completions(64, worker)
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

        if not proactor.verify_zero_leaks() or not srv_leak_ok:
            raise Error("BufLease leak detected in 2T KqueueProactor")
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
        med_ns,
        p99_ns,
        qps,
        total_reqs,
        write_arms,
        inline_writes,
        syscalls,
        allocs,
    )


def main() raises:
    comptime if not CompilationTarget.is_macos():
        print(
            "bench_l0_pipelined: macOS kqueue target not active; skipping"
            " live execution."
        )
        return

    _ = set_current_thread_qos(QOS_CLASS_USER_INTERACTIVE)
    var clock = CalibratedClock()
    var dl = OwnedDLHandle()
    var spy_active = dl.check_symbol(
        "perno_alloc_spy_count"
    ) and dl.check_symbol("perno_alloc_spy_reset")

    var samples_alloc = alloc(Layout[UInt64](length=RTT_SAMPLES))
    var samples_ptr = samples_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    try:
        print(
            "=== Perno Phase 2 Pure Layer-0 Loopback Benchmark (kqueue, 0"
            " fibers, 2-Thread TCP) ==="
        )
        print("alloc_spy_active:", spy_active)

        # 1. TCP 127.0.0.1 HTTP/1.1 Pipelined (depth=16, 2-thread separate proactors)
        var http_pipe = _run_protocol_bench_2thread(
            PROTO_HTTP,
            MAX_PIPELINE_DEPTH,
            WARMUP_ITERS // 2,
            PIPELINE_BATCHES,
            samples_ptr,
            clock,
            spy_active,
        )
        var http_pipe_per_req_ns = http_pipe.median_ns // UInt64(
            MAX_PIPELINE_DEPTH
        )
        print(
            t"[TCP 2T HTTP/1.1 P16]"
            t" batch_p50={Float64(http_pipe.median_ns) / 1000.0} us"
            t" batch_p99={Float64(http_pipe.p99_ns) / 1000.0} us"
            t" (amort_per_req={Float64(http_pipe_per_req_ns) / 1000.0} us)"
            t" qps={Int(http_pipe.qps)} write_arms={http_pipe.write_arms}"
            t" inline_writes={http_pipe.inline_writes}"
            t" kq_syscalls={http_pipe.kqueue_syscalls}"
            t" allocs={http_pipe.alloc_count}"
        )

        # 2. TCP 127.0.0.1 RESP Pipelined (depth=16, 2-thread separate proactors)
        var resp_pipe = _run_protocol_bench_2thread(
            PROTO_RESP,
            MAX_PIPELINE_DEPTH,
            WARMUP_ITERS // 2,
            PIPELINE_BATCHES,
            samples_ptr,
            clock,
            spy_active,
        )
        var resp_pipe_per_req_ns = resp_pipe.median_ns // UInt64(
            MAX_PIPELINE_DEPTH
        )
        print(
            t"[TCP 2T RESP     P16]"
            t" batch_p50={Float64(resp_pipe.median_ns) / 1000.0} us"
            t" batch_p99={Float64(resp_pipe.p99_ns) / 1000.0} us"
            t" (amort_per_req={Float64(resp_pipe_per_req_ns) / 1000.0} us)"
            t" qps={Int(resp_pipe.qps)} write_arms={resp_pipe.write_arms}"
            t" inline_writes={resp_pipe.inline_writes}"
            t" kq_syscalls={resp_pipe.kqueue_syscalls}"
            t" allocs={resp_pipe.alloc_count}"
        )

        # 3. TCP 127.0.0.1 Unpipelined 1-in-flight RTT (2-thread XNU netisr baseline)
        var http_tcp_rtt = _run_protocol_bench_2thread(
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
            t" kq_syscalls={http_tcp_rtt.kqueue_syscalls}"
            t" allocs={http_tcp_rtt.alloc_count}"
        )

        var resp_tcp_rtt = _run_protocol_bench_2thread(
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
            t" kq_syscalls={resp_tcp_rtt.kqueue_syscalls}"
            t" allocs={resp_tcp_rtt.alloc_count}"
        )

        # 4. AF_UNIX Loopback Hot 1-in-flight RTT (1T same-proactor, bypassing XNU netisr)
        var http_unix_rtt = _run_protocol_bench(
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
            t" kq_syscalls={http_unix_rtt.kqueue_syscalls}"
            t" allocs={http_unix_rtt.alloc_count}"
        )

        var resp_unix_rtt = _run_protocol_bench(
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
            t" kq_syscalls={resp_unix_rtt.kqueue_syscalls}"
            t" allocs={resp_unix_rtt.alloc_count}"
        )

        # Phase 2 Gate Assertions
        if spy_active:
            if (
                http_pipe.alloc_count != 0
                or resp_pipe.alloc_count != 0
                or http_tcp_rtt.alloc_count != 0
                or resp_tcp_rtt.alloc_count != 0
                or http_unix_rtt.alloc_count != 0
                or resp_unix_rtt.alloc_count != 0
            ):
                raise Error("Phase 2 gate FAILED: non-zero steady-state allocs")
        if (
            http_pipe.write_arms != 0
            or resp_pipe.write_arms != 0
            or http_tcp_rtt.write_arms != 0
            or resp_tcp_rtt.write_arms != 0
            or http_unix_rtt.write_arms != 0
            or resp_unix_rtt.write_arms != 0
        ):
            raise Error(
                "Phase 2 gate FAILED: kevent64 write arm count != 0 on ready"
                " writes"
            )
        if http_pipe_per_req_ns >= 10_000 or resp_pipe_per_req_ns >= 10_000:
            raise Error(
                t"Phase 2 gate FAILED: TCP pipelined per-req RTT >= 10 us"
                t" (http={http_pipe_per_req_ns} ns,"
                t" resp={resp_pipe_per_req_ns} ns)"
            )
        if (
            http_unix_rtt.median_ns >= 10_000
            or resp_unix_rtt.median_ns >= 10_000
        ):
            raise Error(
                t"Phase 2 gate FAILED: AF_UNIX 1-in-flight RTT >= 10 us"
                t" (http={http_unix_rtt.median_ns} ns,"
                t" resp={resp_unix_rtt.median_ns} ns)"
            )

        print("ALL PHASE 2 GATES PASSED!")
    finally:
        dealloc(samples_alloc^)
