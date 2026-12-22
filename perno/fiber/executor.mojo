"""Layer 1 stackful `Fiber`, `FiberExecutor[P]`, `FiberIo[P]`, `spawn_fiber`, and `fiber_suspend`.

Bridges Layer 1 stackful fibers onto Layer 0 `IntrusiveOpHeader` (offset-0 ABI
overlay on `Fiber`) and `WaitNode` (`SuspensionHook`), with zero ambient TLS (`LD-5`).
"""

from std.atomic import fence
from std.builtin.rebind import rebind_var
from std.collections import Array, List
from std.ffi import c_int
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
from std.sys import CompilationTarget, align_of, inlined_assembly, size_of

from perno.core.combinators import PinnedSlot, SleepSender, WithTimeout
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
    StopAwareSender,
    StopCallbackNode,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver, Sender
from perno.core.trampoline import dispatch_deferred, run_or_defer
from perno.core.waker import PARK_PARKED, PARK_RUNNING, WaitNode
from perno.fiber.context import (
    FiberContext,
    FiberContextArm64,
    FiberContextX86_64,
    FiberEntryFn,
    USE_DIRECT_FIBER_ENTRY,
    enter_new_fiber,
    exit_fiber_context,
    init_context,
    restore_context,
    switch_context,
)
from perno.fiber.stack_pool import (
    DEFAULT_WARM_STACK_WATERMARK,
    FIBER_STACK_USABLE_BYTES,
    StackPool,
    VirtualStack,
)
from perno.io.traits import (
    Io,
    IoSpawnEntryFn,
    _IoAcceptSender,
    _IoConnectSender,
    _IoPollFdSender,
    _IoProcExitSender,
    _IoRecvBufferedSender,
    _IoRecvBufferedTimeoutSender,
    _IoRecvFromSender,
    _IoRecvFromTimeoutSender,
    _IoRecvSender,
    _IoRecvTimeoutSender,
    _IoSendSender,
    _IoSendTimeoutSender,
    _IoWritevSender,
    _TraitsCanonicalizeCtx,
    _TraitsReadDirCtx,
    _WaitOpReceiver,
    _WaitOpState,
    _posix_file_open,
    _posix_local_addr,
    _posix_peer_addr,
    _posix_shutdown,
    _posix_tcp_bind,
    _posix_tcp_connect,
    _posix_tcp_connect_with,
    _posix_udp_bind,
    _posix_udp_unbound,
    _traits_canonicalize_cb,
    _traits_read_dir_cb,
    take_proactor_lease_or_raise,
)
from perno.mem.clock import CalibratedClock
from perno.mem.slab import SlabAllocator
from perno.mem.wheel import TimingWheel
from perno.proactor import DefaultProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import (
    BlockingWorkFn,
    Proactor,
    ProactorFileStat,
    ProactorStatBuf,
)
from perno.sched.heartbeat import ComputeCtx
from perno.sched.ops import (
    AsyncComputePureSender,
    AsyncComputeSender,
    SpawnBlockingPureSender,
    SpawnBlockingSender,
    SpawnBlockingStoppableSender,
)
from perno.sched.worker import COOP_BUDGET, LIFO_STREAK_CAP, CoreShard
from perno.sys.arch import cpu_relax
from perno.sys.linux_uring import IORING_CQE_F_MORE, IORING_CQE_F_NOTIF
from perno.sys.socket import (
    POLLIN,
    POLLOUT,
    AF_INET,
    AF_INET6,
    iovec,
    make_sockaddr_in6,
    make_sockaddr_in_ipv4,
    msghdr,
    sockaddr_in,
    sockaddr_in6,
    sockaddr_in6_port,
    sockaddr_in_port,
    sockaddr_storage,
    sockaddr_storage_family,
)


comptime FIBER_READY: UInt8 = 0
comptime FIBER_RUNNING: UInt8 = 1
comptime FIBER_SUSPENDED: UInt8 = 2
comptime FIBER_DONE: UInt8 = 3


# ===-----------------------------------------------------------------------===#
# `Fiber` Control Block (Offset-0 `IntrusiveOpHeader` ABI Overlay)
# ===-----------------------------------------------------------------------===#


def _fiber_wait_resume_cb(
    node_ptr: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
):
    """`WaitNode.resume_fn` re-enqueuing a suspended `Fiber` via `worker.push_lifo`.
    """
    if case .some(f_raw) = node_ptr[].fiber_ctx:
        var f = f_raw.unsafe_bitcast[Fiber]()
        if f[].state == FIBER_SUSPENDED:
            f[].state = FIBER_READY
            worker.push_lifo(f[].header_ptr())


def _fiber_io_op_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """`IntrusiveOpHeader.complete_fn` for `WaitNode`-embedded fiber I/O ops.

    Handles two-phase `SEND_ZC` (`IORING_CQE_F_MORE` followed by
    `IORING_CQE_F_NOTIF`): saves primary `res` on CQE 1 (`WAIT_NOTIF`) and
    defers fiber wake until `F_NOTIF` arrives so `Fiber.io_wait` and the
    caller's send buffer remain live throughout kernel DMA.
    """
    var wn_ptr = hdr_ptr.unsafe_bitcast[WaitNode]()
    if (flags & IORING_CQE_F_NOTIF) != 0:
        if wn_ptr[].header.state != OpStateCode.WAIT_NOTIF:
            wn_ptr[].header.res = res
        wn_ptr[].header.flags = flags
        var final_res = wn_ptr[].header.res
        wn_ptr[].notify_done(
            worker,
            Int64(final_res),
            final_res if final_res < 0 else Int32(0),
        )
        return
    if (
        wn_ptr[].header.op_kind == OpKind.SEND_ZC
        and (flags & IORING_CQE_F_MORE) != 0
    ):
        wn_ptr[].header.res = res
        wn_ptr[].header.flags = flags
        wn_ptr[].header.state = OpStateCode.WAIT_NOTIF
        return
    wn_ptr[].header.flags = flags
    wn_ptr[].notify_done(worker, Int64(res), res if res < 0 else Int32(0))


def _fiber_timer_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var wn_ptr = hdr_ptr.unsafe_bitcast[WaitNode]()
    wn_ptr[].notify_done(worker, Int64(0), Int32(0))


def _fiber_forward_stop_cb(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
):
    """Forwards a caller `StopToken` request into a fiber's local `StopSource`.
    """
    _ = ctx.unsafe_bitcast[StopSource]()[].request_stop(worker)


comptime NO_WAIT_FD: UInt32 = UInt32(0xFFFF_FFFF)


def fiber_state_name(state: UInt8) -> StaticString:
    """Human-readable name for a `Fiber.state` discriminant."""
    if state == FIBER_READY:
        return "READY"
    if state == FIBER_RUNNING:
        return "RUNNING"
    if state == FIBER_SUSPENDED:
        return "SUSPENDED"
    if state == FIBER_DONE:
        return "DONE"
    return "UNKNOWN"


def op_kind_name(op_kind: OpKind) -> StaticString:
    """Human-readable name for an `OpKind` discriminant."""
    match op_kind:
        case .ACCEPT:
            return "ACCEPT"
        case .RECV:
            return "RECV"
        case .RECV_BUFFERED:
            return "RECV_BUFFERED"
        case .SEND:
            return "SEND"
        case .SEND_ZC:
            return "SEND_ZC"
        case .CONNECT:
            return "CONNECT"
        case .READ_AT:
            return "READ_AT"
        case .WRITE_AT:
            return "WRITE_AT"
        case .FSYNC:
            return "FSYNC"
        case .TIMEOUT:
            return "TIMEOUT"
        case .CANCEL:
            return "CANCEL"
        case .TASK:
            return "TASK"
        case .CLOSE:
            return "CLOSE"
        case .RECV_FROM:
            return "RECV_FROM"
        case .SEND_TO:
            return "SEND_TO"
        case .POLL:
            return "POLL"
        case .NOP:
            return "NOP"


def op_kind_name(op_kind: UInt8) -> StaticString:
    """Human-readable name for a raw `OpKind` discriminant byte."""
    if op_kind == OpKind.ACCEPT.raw_value():
        return "ACCEPT"
    if op_kind == OpKind.RECV.raw_value():
        return "RECV"
    if op_kind == OpKind.RECV_BUFFERED.raw_value():
        return "RECV_BUFFERED"
    if op_kind == OpKind.SEND.raw_value():
        return "SEND"
    if op_kind == OpKind.SEND_ZC.raw_value():
        return "SEND_ZC"
    if op_kind == OpKind.CONNECT.raw_value():
        return "CONNECT"
    if op_kind == OpKind.READ_AT.raw_value():
        return "READ_AT"
    if op_kind == OpKind.WRITE_AT.raw_value():
        return "WRITE_AT"
    if op_kind == OpKind.FSYNC.raw_value():
        return "FSYNC"
    if op_kind == OpKind.TIMEOUT.raw_value():
        return "TIMEOUT"
    if op_kind == OpKind.CANCEL.raw_value():
        return "CANCEL"
    if op_kind == OpKind.TASK.raw_value():
        return "TASK"
    if op_kind == OpKind.CLOSE.raw_value():
        return "CLOSE"
    if op_kind == OpKind.RECV_FROM.raw_value():
        return "RECV_FROM"
    if op_kind == OpKind.SEND_TO.raw_value():
        return "SEND_TO"
    if op_kind == OpKind.POLL.raw_value():
        return "POLL"
    return "NOP"


def _write_hex_u64[W: Writer](mut writer: W, val: UInt64):
    """Writes `0x<hex>` for `val` with zero heap allocations."""
    comptime HEX = "0123456789abcdef"
    var buf = Array[UInt8, 18](fill=UInt8(0))
    buf[0] = UInt8(ord("0"))
    buf[1] = UInt8(ord("x"))
    var hex_bytes = HEX.as_bytes()
    for i in range(16):
        var shift = UInt64((15 - i) * 4)
        var nib = Int((val >> shift) & UInt64(0xF))
        buf[2 + i] = hex_bytes[nib]
    writer.write(
        StringSpan(
            unsafe_from_utf8=Span[UInt8, _](
                unsafe_ptr=buf.unsafe_ptr(), length=18
            )
        )
    )


struct FiberSnapshot(Copyable, Movable, Writable):
    """Point-in-time diagnostic snapshot of a live `Fiber` (Gap 12.7)."""

    var fiber_id: UInt64
    var tag: StaticString
    var state: UInt8
    var wait_age_ms: UInt64
    var blocked_op_kind: OpKind
    var wait_fd: Int32
    var is_async_wait: Bool
    var stack_used: Int
    var stack_usable: Int
    var pc: UInt64
    var fp: UInt64

    def __init__(
        out self,
        fiber_id: UInt64,
        tag: StaticString,
        state: UInt8,
        wait_age_ms: UInt64,
        blocked_op_kind: OpKind,
        wait_fd: Int32,
        is_async_wait: Bool,
        stack_used: Int,
        stack_usable: Int,
        pc: UInt64,
        fp: UInt64,
    ):
        self.fiber_id = fiber_id
        self.tag = tag
        self.state = state
        self.wait_age_ms = wait_age_ms
        self.blocked_op_kind = blocked_op_kind
        self.wait_fd = wait_fd
        self.is_async_wait = is_async_wait
        self.stack_used = stack_used
        self.stack_usable = stack_usable
        self.pc = pc
        self.fp = fp

    def write_to[W: Writer](self, mut writer: W):
        writer.write(self.fiber_id, "\t")
        if self.tag.byte_length() > 0:
            writer.write(self.tag)
        else:
            writer.write("-")
        writer.write("\t", fiber_state_name(self.state), "\t", self.wait_age_ms)
        writer.write("\t")
        if self.state == FIBER_SUSPENDED:
            if self.blocked_op_kind == OpKind.TIMEOUT:
                writer.write("SLEEP/TIMEOUT")
            elif self.blocked_op_kind != OpKind.NOP and (
                self.blocked_op_kind != OpKind.TASK or self.wait_fd >= 0
            ):
                writer.write(op_kind_name(self.blocked_op_kind))
                if self.wait_fd >= 0:
                    writer.write("(fd=", self.wait_fd, ")")
            elif self.is_async_wait:
                writer.write("ASYNC_OP")
            else:
                writer.write("WAIT_NODE")
        elif self.state == FIBER_READY:
            writer.write("RUN_QUEUE")
        elif self.state == FIBER_RUNNING:
            writer.write("ON_CPU")
        else:
            writer.write("FINISHED")
        writer.write("\t", self.stack_used, "/", self.stack_usable, "B\t")
        _write_hex_u64(writer, self.pc)
        writer.write("\t")
        _write_hex_u64(writer, self.fp)


def _snapshot_fiber(
    f: MutPointer[Fiber, MutUnsafeUntrackedOrigin],
    now_ns: UInt64,
) -> FiberSnapshot:
    var age_ms: UInt64 = 0
    if now_ns >= f[].state_entered_ns:
        age_ms = (now_ns - f[].state_entered_ns) // UInt64(1_000_000)

    var op_kind: OpKind = OpKind.NOP
    var wait_fd: Int32 = -1
    var is_async = Bool(f[].active_async_wait)
    if f[].state == FIBER_SUSPENDED:
        var wn_opt = f[].active_wait_node
        if case .some(wn) = wn_opt:
            op_kind = wn[].header.op_kind
            if wn[].header.user_tag != NO_WAIT_FD and (
                op_kind == OpKind.ACCEPT
                or op_kind == OpKind.RECV
                or op_kind == OpKind.RECV_BUFFERED
                or op_kind == OpKind.SEND
                or op_kind == OpKind.SEND_ZC
                or op_kind == OpKind.CONNECT
                or op_kind == OpKind.READ_AT
                or op_kind == OpKind.WRITE_AT
                or op_kind == OpKind.FSYNC
                or op_kind == OpKind.CLOSE
                or op_kind == OpKind.RECV_FROM
                or op_kind == OpKind.SEND_TO
                or op_kind == OpKind.POLL
            ):
                wait_fd = Int32(wn[].header.user_tag)
        elif f[].io_wait_init:
            var io_wn = (
                f[]
                .io_wait.unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            if io_wn[].header.state != OpStateCode.DONE:
                op_kind = io_wn[].header.op_kind
                if io_wn[].header.user_tag != NO_WAIT_FD:
                    wait_fd = Int32(io_wn[].header.user_tag)

    var stack_top = f[].stack[].stack_top()
    var stack_bottom = f[].stack[].stack_bottom()
    var stack_usable = f[].stack[].usable_bytes()
    var saved_sp: UInt64 = 0
    var pc: UInt64 = 0
    var fp_reg: UInt64 = 0

    if f[].state != FIBER_RUNNING and f[].ctx_saved:
        var ctx_p = f[].ctx_ptr()
        comptime if CompilationTarget.is_x86():
            var c = ctx_p.unsafe_bitcast[FiberContextX86_64]()
            saved_sp = c[].rsp
            pc = c[].rip
            fp_reg = c[].rbp
        else:
            var c = ctx_p.unsafe_bitcast[FiberContextArm64]()
            saved_sp = c[].sp
            pc = c[].lr
            fp_reg = c[].fp
    elif f[].entry_sp != 0:
        saved_sp = f[].entry_sp
        pc = UInt64(Int(f[].user_entry))
        fp_reg = 0

    var stack_used = 0
    if (
        saved_sp != 0
        and UInt(saved_sp) <= stack_top
        and UInt(saved_sp) >= stack_bottom
    ):
        stack_used = Int(stack_top - UInt(saved_sp))

    return FiberSnapshot(
        f[].fiber_id,
        f[].tag,
        f[].state,
        age_ms,
        op_kind,
        wait_fd,
        is_async,
        stack_used,
        stack_usable,
        pc,
        fp_reg,
    )


struct _FiberForwardStopLink(not Movable):
    """Stack-pinned forwarding link bridging an external `StopToken` onto a
    fiber's executor-owned `active_stop_src` without shadowing teardown stop.
    """

    var tok: StopToken
    var cb: StopCallbackNode
    var target: MutPointer[StopSource, MutUnsafeUntrackedOrigin]
    var armed: Bool

    @inline(.always)
    def __init__(
        out self,
        tok: StopToken,
        target: MutPointer[StopSource, MutUnsafeUntrackedOrigin],
    ):
        self.tok = tok.copy()
        self.cb = StopCallbackNode()
        self.target = target
        self.armed = False


struct Fiber(Deinitable, not Movable):
    """Pinned Layer 1 stackful fiber embedded at the top of its `VirtualStack`
    with an offset-0 `IntrusiveOpHeader` ABI overlay (0 heap allocations).

    Cold/late-init fields (`ctx`, `caller_ctx`, `io_storage`, `io_wait`,
    `io_timer`) live in `PinnedSlot`s so spawn zeroes only hot control fields.
    """

    var resume_header: IntrusiveOpHeader  # Offset 0 ABI overlay!
    var stack: MutPointer[VirtualStack, MutUnsafeUntrackedOrigin]
    var pool: MutPointer[StackPool, MutUnsafeUntrackedOrigin]
    var proactor_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var exec_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var worker_ptr: Optional[MutPointer[WorkerHandle, MutUnsafeUntrackedOrigin]]
    var live_prev: Optional[MutPointer[Fiber, MutUnsafeUntrackedOrigin]]
    var live_next: Optional[MutPointer[Fiber, MutUnsafeUntrackedOrigin]]
    var state: UInt8
    var io_wait_init: Bool
    var io_timer_init: Bool
    var ctx_saved: Bool
    var user_entry: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var user_arg: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var done_node: Optional[MutPointer[WaitNode, MutUnsafeUntrackedOrigin]]
    var entry_sp: UInt64
    var active_stop_src: Optional[
        MutPointer[StopSource, MutUnsafeUntrackedOrigin]
    ]
    var active_async_wait: Optional[
        MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    ]
    var active_fwd_stop: Optional[
        MutPointer[_FiberForwardStopLink, MutUnsafeUntrackedOrigin]
    ]
    # Introspection metadata packed with control fields BEFORE untouched
    # PinnedSlots (`ctx`, `caller_ctx`, `io_*`) so spawn touches only 3 cachelines.
    var fiber_id: UInt64
    var state_entered_ns: UInt64
    var tag: StaticString
    var active_wait_node: Optional[
        MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    ]
    var caller_ctx: PinnedSlot[FiberContext]
    var ctx: PinnedSlot[FiberContext]
    var io_storage: PinnedSlot[Array[UInt64, 3]]
    var io_wait: PinnedSlot[WaitNode]
    var io_timer: PinnedSlot[TimerNode]

    @inline(.always)
    def __init__(
        out self,
        complete_fn: def(
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
            mut WorkerHandle,
            Int32,
            UInt32,
        ) thin -> None,
        stack: MutPointer[VirtualStack, MutUnsafeUntrackedOrigin],
        pool: MutPointer[StackPool, MutUnsafeUntrackedOrigin],
        proactor_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        exec_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        live_next: Optional[MutPointer[Fiber, MutUnsafeUntrackedOrigin]],
        user_entry: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        user_arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: Optional[MutPointer[WaitNode, MutUnsafeUntrackedOrigin]],
        entry_sp: UInt64,
        fiber_id: UInt64 = 0,
        tag: StaticString = "",
        state_entered_ns: UInt64 = 0,
    ):
        self.resume_header = IntrusiveOpHeader(OpKind.TASK, complete_fn)
        self.stack = stack
        self.pool = pool
        self.proactor_ptr = proactor_ptr
        self.exec_ptr = exec_ptr
        self.worker_ptr = None
        self.live_prev = None
        self.live_next = live_next
        self.state = FIBER_READY
        self.io_wait_init = False
        self.io_timer_init = False
        self.ctx_saved = not USE_DIRECT_FIBER_ENTRY
        self.user_entry = user_entry
        self.user_arg = user_arg
        self.done_node = done_node
        self.entry_sp = entry_sp
        self.active_stop_src = None
        self.active_async_wait = None
        self.active_fwd_stop = None
        self.fiber_id = fiber_id
        self.state_entered_ns = state_entered_ns
        self.tag = tag
        self.active_wait_node = None
        self.caller_ctx = PinnedSlot[FiberContext]()
        self.ctx = PinnedSlot[FiberContext]()
        self.io_storage = PinnedSlot[Array[UInt64, 3]]()
        self.io_wait = PinnedSlot[WaitNode]()
        self.io_timer = PinnedSlot[TimerNode]()

    @inline(.always)
    def __deinit__(deinit self):
        self.ctx^.unsafe_forget()
        self.caller_ctx^.unsafe_forget()
        self.io_storage^.unsafe_forget()
        self.io_wait^.unsafe_forget()
        self.io_timer^.unsafe_forget()

    @inline(.always)
    def header_ptr(
        mut self,
    ) -> MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]:
        return (
            Pointer(to=self)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            .unsafe_bitcast[IntrusiveOpHeader]()
        )

    @inline(.always)
    def ctx_ptr(mut self) -> MutPointer[FiberContext, MutUnsafeUntrackedOrigin]:
        return self.ctx.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

    @inline(.always)
    def caller_ctx_ptr(
        mut self,
    ) -> MutPointer[FiberContext, MutUnsafeUntrackedOrigin]:
        return self.caller_ctx.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()


def fiber_suspend(
    fiber: MutPointer[Fiber, MutUnsafeUntrackedOrigin],
    wait_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
):
    """Suspends `fiber` until `wait_node` completes (0 switches if already done!).
    """
    if wait_node[].is_done():
        return
    fiber[].state = FIBER_SUSPENDED
    fiber[].active_wait_node = Optional(wait_node)
    fiber[].ctx_saved = True
    if case .some(wp) = fiber[].worker_ptr:
        fiber[].state_entered_ns = wp[].now_ns()
    switch_context(
        fiber[].ctx_ptr(),
        fiber[].caller_ctx_ptr(),
    )
    fiber[].active_wait_node = None


# ===-----------------------------------------------------------------------===#
# `FiberExecutor[P: Proactor]` Standalone & CoreShard-Backed Driver
# ===-----------------------------------------------------------------------===#


comptime _ErasedFiberExecutor[P: Proactor] = FiberExecutor[
    origin=MutUnsafeUntrackedOrigin, P=P
]


def _exec_push_lifo[
    P: Proactor
](
    exec_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
):
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    if case .some(prev) = ex[]._lifo_slot:
        ex[]._fifo_queue.push_back(prev)
    ex[]._lifo_slot = Optional(op)


def _exec_push_fifo[
    P: Proactor
](
    exec_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
):
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    ex[]._fifo_queue.push_back(op)


def _exec_sched_timer[
    P: Proactor
](
    exec_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
    delay_ns: UInt64,
):
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    if case .some(hdr) = node[].header:
        ex[]._now_ns = ex[]._read_now_ns()
        var w = ex[]._ensure_wheel_init()
        w[].insert(node, hdr, delay_ns, ex[]._now_ns)


def _exec_cancel_timer[
    P: Proactor
](
    exec_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
):
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    if ex[]._wheel_init:
        ex[]._wheel.unsafe_assume_init().cancel(node)


def _exec_shard_tick[
    P: Proactor
](shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Int:
    return shard_opaque.unsafe_bitcast[CoreShard[P]]()[].run_one_tick()


def _exec_shard_drain_ready[
    P: Proactor
](
    shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    flush_sq_now: Bool,
) -> Int:
    """Drains `CoreShard[P]` ready queues, inboxes, and timers without issuing a
    redundant non-blocking `harvest_completions` syscall. When `flush_sq_now` is
    `False`, leaves queued SQEs/changelists to be fused into the immediately
    following `poll_and_wait` syscall.
    """
    var s = shard_opaque.unsafe_bitcast[CoreShard[P]]()
    s[]._refresh_wh()
    var wh_ptr = Pointer(to=s[]._wh).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var dispatched = 0
    var dispatched_b = 0
    while dispatched_b < COOP_BUDGET:
        var ran = False
        if s[].lifo_streak < LIFO_STREAK_CAP:
            var rn_opt = s[].runnext
            if case .some(op_ptr) = rn_opt:
                s[].runnext = None
                s[].lifo_streak += 1
                wh_ptr[].inline_depth = UInt8(0)
                dispatch_deferred(wh_ptr[], op_ptr)
                dispatched_b += 1
                dispatched += 1
                ran = True
        if not ran:
            if case .some(op) = s[].fifo_queue.pop_front():
                s[].lifo_streak = 0
                wh_ptr[].inline_depth = UInt8(0)
                dispatch_deferred(wh_ptr[], op)
                dispatched_b += 1
                dispatched += 1
                ran = True
            elif case .some(op) = s[]._pop_send_local():
                s[].lifo_streak = 0
                wh_ptr[].inline_depth = UInt8(0)
                dispatch_deferred(wh_ptr[], op)
                dispatched_b += 1
                dispatched += 1
                ran = True
            else:
                var rn_opt2 = s[].runnext
                if case .some(op_ptr) = rn_opt2:
                    s[].runnext = None
                    s[].lifo_streak = 1
                    wh_ptr[].inline_depth = UInt8(0)
                    dispatch_deferred(wh_ptr[], op_ptr)
                    dispatched_b += 1
                    dispatched += 1
                    ran = True
        if not ran:
            break

    dispatched += s[]._drain_spsc_mesh(wh_ptr[])
    dispatched += s[]._drain_mpsc_inbox(wh_ptr[])
    if s[].tick_poll_hook.is_active():
        dispatched += s[].tick_poll_hook.poll(wh_ptr[])

    if s[].wheel.active_count() > 0:
        comptime if P == SimProactor:
            s[].now_ns = (
                s[]
                .proactor_ptr()
                .unsafe_bitcast[SimProactor]()[]
                .virtual_now_ns
            )
        else:
            s[].now_ns = s[].cal_clock.now_ns()
        dispatched += s[].wheel.advance(s[].now_ns, wh_ptr[])
    if not s[].quarantine.is_empty():
        _ = s[].quarantine.reap()
    _ = s[].slab.reclaim_remote_frees()
    if flush_sq_now and s[].proactor_ref().should_flush_sq():
        _ = s[].proactor_ref().flush_sq()
    return dispatched


def _exec_shard_park_and_poll[
    P: Proactor
](
    shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    done_node: Optional[MutPointer[WaitNode, MutUnsafeUntrackedOrigin]],
    timeout_override_ns: Optional[UInt64],
) -> Int:
    """Dekker-synchronized park + `poll_and_wait` on `CoreShard[P]` (Gap 1.6).

    Publishes `PARK_PARKED` (.release) + SeqCst fence and re-checks all
    cross-shard and local wakeup sources (`_has_runnable_work`, `tick_poll_hook`,
    `done_node`) before entering `poll_and_wait`, then restores `PARK_RUNNING`.
    Zero overhead on unparked ticks (invoked only when local queues are empty).
    """
    var s = shard_opaque.unsafe_bitcast[CoreShard[P]]()
    if not s[].is_doorbell_bound():
        _ = s[].doorbell()
    s[]._refresh_wh()
    var wh_ptr = Pointer(to=s[]._wh).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var park_ptr = s[].park_state_ptr()

    park_ptr[].store[ordering=.release](PARK_PARKED)
    fence[ordering=.sequential]()

    var has_pending = s[]._has_runnable_work() or (
        s[].tick_poll_hook.is_active() and s[].tick_poll_hook.poll(wh_ptr[]) > 0
    )
    if not has_pending:
        if case .some(dn) = done_node:
            if dn[].is_done():
                has_pending = True

    if has_pending:
        park_ptr[].store[ordering=.relaxed](PARK_RUNNING)
        return 0

    var dl = timeout_override_ns
    if not Bool(dl) and s[].wheel.active_count() > 0:
        comptime if P == SimProactor:
            s[].now_ns = (
                s[]
                .proactor_ptr()
                .unsafe_bitcast[SimProactor]()[]
                .virtual_now_ns
            )
        else:
            s[].now_ns = s[].cal_clock.now_ns()
        dl = s[].wheel.next_deadline_ns(s[].now_ns)
    dl = s[].clamp_poll_deadline(dl)

    var waited = s[].proactor_ref().poll_and_wait(dl, wh_ptr[])
    park_ptr[].store[ordering=.relaxed](PARK_RUNNING)

    comptime if P == SimProactor:
        if waited == 0 and dl is None:
            cpu_relax()
    return waited


def _quarantine_free_abandoned_fiber_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    """Deferred `CancelQuarantine` cleanup for an abandoned `Fiber` whose
    in-flight proactor operation outlived `FiberExecutor.__deinit__`'s bounded
    drain window."""
    var f = ctx.unsafe_bitcast[Fiber]()
    var stack_ptr = f[].stack
    f.unsafe_deinit_pointee()
    stack_ptr.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=stack_ptr,
            layout=Layout[VirtualStack](length=1),
        )
    )


def _exec_shard_quarantine_fiber[
    P: Proactor
](
    shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    fiber_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var s = shard_opaque.unsafe_bitcast[CoreShard[P]]()
    s[].quarantine.push(hdr, _quarantine_free_abandoned_fiber_cb, fiber_opaque)


def _exec_shard_record_abandoned[
    P: Proactor
](
    shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    abandoned: UInt64,
    quarantined: UInt64,
):
    var s = shard_opaque.unsafe_bitcast[CoreShard[P]]()
    s[].record_abandoned_fibers(abandoned, quarantined)


def _exec_shard_has_work[
    P: Proactor
](shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Bool:
    return shard_opaque.unsafe_bitcast[CoreShard[P]]()[]._has_runnable_work()


def _exec_shard_next_deadline[
    P: Proactor
](shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Optional[UInt64]:
    var s = shard_opaque.unsafe_bitcast[CoreShard[P]]()
    var dl: Optional[UInt64] = None
    if s[].wheel.active_count() > 0:
        comptime if P == SimProactor:
            s[].now_ns = (
                s[]
                .proactor_ptr()
                .unsafe_bitcast[SimProactor]()[]
                .virtual_now_ns
            )
        else:
            s[].now_ns = s[].cal_clock.now_ns()
        dl = s[].wheel.next_deadline_ns(s[].now_ns)
    return s[].clamp_poll_deadline(dl)


def _exec_shard_purge_header[
    P: Proactor
](
    shard_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    target_hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
):
    """Unlinks an abandoned fiber's header from its `CoreShard`'s ready queues.
    """
    var s = shard_opaque.unsafe_bitcast[CoreShard[P]]()
    var target_addr = UInt(Int(target_hdr))
    if case .some(rn) = s[].runnext:
        if UInt(Int(rn)) == target_addr:
            s[].runnext = None
    var qlen = s[].fifo_queue.len()
    for _ in range(qlen):
        if case .some(op) = s[].fifo_queue.pop_front():
            if UInt(Int(op)) != target_addr:
                s[].fifo_queue.push_back(op)


def _fiber_trampoline_p[
    P: Proactor
](raw_fiber: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var f = raw_fiber.unsafe_bitcast[Fiber]()
    var ex = f[].exec_ptr.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    var proactor = f[].proactor_ptr.unsafe_bitcast[P]()
    comptime assert size_of[FiberIo[P]]() <= 24
    var io_ptr = (
        f[]
        .io_storage.unsafe_ptr()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .unsafe_bitcast[FiberIo[P]]()
    )

    def _mk_io() {imm f, imm proactor, imm ex} -> FiberIo[P]:
        return FiberIo[P](Optional(f), proactor, ex)

    io_ptr.unsafe_write(init_with=_mk_io)
    var io_opaque = io_ptr.unsafe_bitcast[NoneType]()
    var entry = Pointer(to=f[].user_entry).unsafe_bitcast[IoSpawnEntryFn]()[]
    entry(io_opaque, f[].user_arg)

    f[].state = FIBER_DONE
    if case .some(dn) = f[].done_node:
        if case .some(wp) = f[].worker_ptr:
            dn[].notify_done(wp[], Int64(0), Int32(0))
        else:
            dn[].notify_done(ex[]._wh, Int64(0), Int32(0))

    exit_fiber_context(f[].ctx_ptr(), f[].caller_ctx_ptr())


@inline(.always)
def _fiber_on_finish_inline[
    P: Proactor
](
    ex: MutPointer[_ErasedFiberExecutor[P], MutUnsafeUntrackedOrigin],
    f: MutPointer[Fiber, MutUnsafeUntrackedOrigin],
):
    if case .some(prev_f) = f[].live_prev:
        prev_f[].live_next = f[].live_next
    else:
        ex[]._live_head = f[].live_next
    if case .some(next_f) = f[].live_next:
        next_f[].live_prev = f[].live_prev
    if ex[].active_fibers > 0:
        ex[].active_fibers -= 1


def _fiber_resume_cb[
    P: Proactor
](
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """Single-indirection `complete_fn` starting or resuming a `Fiber`."""
    var f = op.unsafe_bitcast[Fiber]()
    if f[].state == FIBER_DONE:
        return
    f[].worker_ptr = Pointer(to=worker).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    f[].state = FIBER_RUNNING
    comptime if USE_DIRECT_FIBER_ENTRY:
        var sp = f[].entry_sp
        if sp != 0:
            f[].entry_sp = 0
            enter_new_fiber(
                f[].caller_ctx_ptr(),
                sp,
                _fiber_trampoline_p[P],
                f.unsafe_bitcast[NoneType](),
            )
        else:
            switch_context(f[].caller_ctx_ptr(), f[].ctx_ptr())
    else:
        switch_context(f[].caller_ctx_ptr(), f[].ctx_ptr())
    if f[].state == FIBER_DONE:
        var pool_ptr = f[].pool
        var stack_ptr = f[].stack
        var ex = f[].exec_ptr.unsafe_bitcast[_ErasedFiberExecutor[P]]()
        # `f` lives at the top of `stack_ptr`: unlink and deinit BEFORE releasing
        # `stack_ptr` back to `pool_ptr` (which may madvise or munmap it).
        _fiber_on_finish_inline[P](ex, f)
        f.unsafe_deinit_pointee()
        pool_ptr[].release(stack_ptr)


@inline(.never)
def _raise_fiber_cap_nomem() raises:
    raise IoError.NOMEM.to_error()


def spawn_fiber[
    origin: MutOrigin, //, P: Proactor
](
    mut exec: FiberExecutor[origin=origin, P=P],
    entry: IoSpawnEntryFn,
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    done_node: Optional[MutPointer[WaitNode, MutUnsafeUntrackedOrigin]] = None,
    usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    tag: StaticString = "",
) raises -> MutPointer[Fiber, MutUnsafeUntrackedOrigin]:
    """Allocates a guard-protected stack with an embedded `Fiber` CB and enqueues it.
    """
    return exec.spawn_fiber(entry, arg, done_node, usable_stack_bytes, tag)


struct _RunBoxRetIoErr[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises IoError -> R,
](Deinitable, not Movable):
    var func: MaybeUninit[Self.F]
    var has_func: Bool
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var has_err: Bool
    var err_code: Int32
    var done_node: WaitNode

    def __init__(out self, var fn_val: Self.F):
        self.func = MaybeUninit[Self.F](fn_val^)
        self.has_func = True
        self.result = MaybeUninit[Self.R]()
        self.has_result = False
        self.has_err = False
        self.err_code = 0
        self.done_node = WaitNode()

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        self.func^.unsafe_forget()
        self.result^.unsafe_forget()


def _run_box_ret_ioerr_entry[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises IoError -> R,
](
    io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var bp = arg.unsafe_bitcast[_RunBoxRetIoErr[P, R, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[P]]()
    if bp[].has_func:
        bp[].has_func = False
        var fn_val = bp[].func.unsafe_ptr().unsafe_take_pointee()
        try:
            var r = fn_val(io_ptr[])
            bp[].result.unsafe_ptr().unsafe_write(r^)
            bp[].has_result = True
        except err:
            bp[].has_err = True
            bp[].err_code = err.code


struct _RunBoxRetErr[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises -> R,
](Deinitable, not Movable):
    var func: MaybeUninit[Self.F]
    var has_func: Bool
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var err: MaybeUninit[Error]
    var has_err: Bool
    var done_node: WaitNode

    def __init__(out self, var fn_val: Self.F):
        self.func = MaybeUninit[Self.F](fn_val^)
        self.has_func = True
        self.result = MaybeUninit[Self.R]()
        self.has_result = False
        self.err = MaybeUninit[Error]()
        self.has_err = False
        self.done_node = WaitNode()

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_err:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        self.func^.unsafe_forget()
        self.result^.unsafe_forget()
        self.err^.unsafe_forget()


def _run_box_ret_err_entry[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises -> R,
](
    io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var bp = arg.unsafe_bitcast[_RunBoxRetErr[P, R, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[P]]()
    if bp[].has_func:
        bp[].has_func = False
        var fn_val = bp[].func.unsafe_ptr().unsafe_take_pointee()
        try:
            var r = fn_val(io_ptr[])
            bp[].result.unsafe_ptr().unsafe_write(r^)
            bp[].has_result = True
        except err:
            bp[].err.unsafe_ptr().unsafe_write(err^)
            bp[].has_err = True


struct _RunBoxRetPure[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) -> R,
](Deinitable, not Movable):
    var func: MaybeUninit[Self.F]
    var has_func: Bool
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var done_node: WaitNode

    def __init__(out self, var fn_val: Self.F):
        self.func = MaybeUninit[Self.F](fn_val^)
        self.has_func = True
        self.result = MaybeUninit[Self.R]()
        self.has_result = False
        self.done_node = WaitNode()

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        self.func^.unsafe_forget()
        self.result^.unsafe_forget()


def _run_box_ret_pure_entry[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) -> R,
](
    io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var bp = arg.unsafe_bitcast[_RunBoxRetPure[P, R, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[P]]()
    if bp[].has_func:
        bp[].has_func = False
        var fn_val = bp[].func.unsafe_ptr().unsafe_take_pointee()
        var r = fn_val(io_ptr[])
        bp[].result.unsafe_ptr().unsafe_write(r^)
        bp[].has_result = True


def _destroy_shard_stack_pool(
    raw_state: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    StackPool.destroy_raw_state(raw_state)


@inline(.always)
def _borrow_or_init_shard_stack_pool[
    P: Proactor
](
    mut shard: CoreShard[P],
    max_cached_stacks: Int = 64,
    warm_stack_watermark: Int = DEFAULT_WARM_STACK_WATERMARK,
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    if case .some(existing) = shard.fiber_stack_pool_ptr():
        return existing
    var created = StackPool.alloc_raw_state(
        max_cached_stacks, warm_stack_watermark
    )
    shard.set_fiber_stack_pool(created, _destroy_shard_stack_pool)
    return created


def _shard_fiber_exec_step[
    P: Proactor
](exec_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Int:
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    if Bool(ex[]._lifo_slot) or not ex[]._fifo_queue.is_empty():
        return ex[]._drain_standalone_ready()
    return 0


def _shard_fiber_exec_has_work[
    P: Proactor
](exec_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Bool:
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    return Bool(ex[]._lifo_slot) or not ex[]._fifo_queue.is_empty()


def _shard_fiber_exec_destroy[
    P: Proactor
](exec_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    ex.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=ex,
            layout=Layout[_ErasedFiberExecutor[P]](length=1),
        )
    )


def ensure_shard_fiber_executor[
    P: Proactor
](
    mut shard: CoreShard[P],
) -> MutPointer[
    _ErasedFiberExecutor[P], MutUnsafeUntrackedOrigin
]:
    """Lazily allocates and attaches a shard-persistent `FiberExecutor` to `shard` (Gaps 1.5 + 1.6).
    """
    if case .some(ep) = shard.fiber_exec_ptr():
        return ep.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    var ex_alloc = alloc(Layout[_ErasedFiberExecutor[P]](length=1))
    var ex_ptr = ex_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var sh_ptr = Pointer(to=shard).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var max_fibs = shard.limits.max_fibers_per_shard

    def _mk_exec() {imm sh_ptr, imm max_fibs} -> _ErasedFiberExecutor[P]:
        return _ErasedFiberExecutor[P](
            sh_ptr[],
            max_active_fibers=max_fibs,
        )

    ex_ptr.unsafe_write(init_with=_mk_exec)
    _ = ex_alloc^.unsafe_leak()
    ex_ptr[]._ensure_pinned()
    shard.set_fiber_exec(
        ex_ptr.unsafe_bitcast[NoneType](),
        _shard_fiber_exec_step[P],
        _shard_fiber_exec_has_work[P],
        _shard_fiber_exec_destroy[P],
    )
    return ex_ptr


struct FiberExecutor[origin: MutOrigin, //, P: Proactor = DefaultProactor](
    Deinitable, not Movable
):
    """Per-shard stackful fiber executor bridging `StackPool` onto `Proactor` / `CoreShard`.

    Origin-tracked via `origin: MutOrigin` bound to the borrowed `CoreShard[P]` or
    `P` so Mojo's ASAP lifetime analysis guarantees the underlying proactor/shard
    outlives the executor at zero runtime cost.
    """

    var proactor: MutPointer[Self.P, Self.origin]
    var pool: StackPool
    var _now_ns: UInt64
    var _wheel_init: Bool
    var _lifo_slot: Optional[
        MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ]
    var _fifo_queue: IntrusiveOpQueue
    var _live_head: Optional[MutPointer[Fiber, MutUnsafeUntrackedOrigin]]
    var active_fibers: Int
    var _max_active_fibers: Int
    var _next_fiber_id: UInt64
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _shard_ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _shard_slab_ptr: Optional[
        MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]
    ]
    var _wh: WorkerHandle
    var clock: CalibratedClock
    var _shard_tick_fn: Optional[
        def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> Int
    ]
    var _shard_drain_fn: Optional[
        def(MutOpaquePointer[MutUnsafeUntrackedOrigin], Bool) thin -> Int
    ]
    var _shard_park_fn: Optional[
        def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            Optional[MutPointer[WaitNode, MutUnsafeUntrackedOrigin]],
            Optional[UInt64],
        ) thin -> Int
    ]
    var _shard_has_work_fn: Optional[
        def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> Bool
    ]
    var _shard_deadline_fn: Optional[
        def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> Optional[UInt64]
    ]
    var _shard_purge_fn: Optional[
        def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        ) thin -> None
    ]
    var _shard_quarantine_fn: Optional[
        def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
        ) thin -> None
    ]
    var _shard_record_abandoned_fn: Optional[
        def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin], UInt64, UInt64
        ) thin -> None
    ]
    var _last_offload_err: Optional[String]
    var _wheel: PinnedSlot[TimingWheel]

    def __init__(
        out self,
        ref[Self.origin] proactor: Self.P,
        max_cached_stacks: Int = 64,
        warm_stack_watermark: Int = DEFAULT_WARM_STACK_WATERMARK,
        max_active_fibers: Int = 0,
    ):
        self.proactor = Pointer(to=proactor)
        self.pool = StackPool(max_cached_stacks, warm_stack_watermark)
        self.clock = CalibratedClock()
        comptime if Self.P == SimProactor:
            self._now_ns = self.proactor.unsafe_bitcast[
                SimProactor
            ]()[].virtual_now_ns
        else:
            self._now_ns = self.clock.now_ns()
        self._wheel = PinnedSlot[TimingWheel]()
        self._wheel_init = False
        self._wh = WorkerHandle.standalone(
            MutPointer[UInt64, MutUnsafeUntrackedOrigin](unsafe_from_address=8),
            UInt16(0),
        )
        self._lifo_slot = None
        self._fifo_queue = IntrusiveOpQueue()
        self._shard_ptr = None
        self._shard_slab_ptr = None
        self._shard_tick_fn = None
        self._shard_drain_fn = None
        self._shard_park_fn = None
        self._shard_has_work_fn = None
        self._shard_deadline_fn = None
        self._shard_purge_fn = None
        self._shard_quarantine_fn = None
        self._shard_record_abandoned_fn = None
        self._last_offload_err = None
        self._live_head = None
        self.active_fibers = 0
        self._max_active_fibers = (
            max_active_fibers if max_active_fibers > 0 else Int.max
        )
        self._next_fiber_id = UInt64(1)
        self._pin = None

    def __init__(
        out self,
        ref[Self.origin] shard: CoreShard[Self.P],
        max_cached_stacks: Int = 64,
        warm_stack_watermark: Int = DEFAULT_WARM_STACK_WATERMARK,
        max_active_fibers: Int = 0,
    ):
        if not shard.is_doorbell_bound():
            _ = shard.doorbell()
        self.proactor = shard.proactor_ptr().unsafe_origin_cast[Self.origin]()
        self.pool = StackPool(
            borrowed_state=_borrow_or_init_shard_stack_pool(
                shard, max_cached_stacks, warm_stack_watermark
            )
        )
        self.clock = shard.cal_clock
        comptime if Self.P == SimProactor:
            self._now_ns = self.proactor.unsafe_bitcast[
                SimProactor
            ]()[].virtual_now_ns
        else:
            self._now_ns = shard.now_ns
        self._wheel = PinnedSlot[TimingWheel]()
        self._wheel_init = False
        self._wh = shard.worker_handle()
        self._lifo_slot = None
        self._fifo_queue = IntrusiveOpQueue()
        self._shard_ptr = (
            Pointer(to=shard)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        self._shard_slab_ptr = Optional(
            Pointer(to=shard.slab).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        self._shard_tick_fn = _exec_shard_tick[Self.P]
        self._shard_drain_fn = _exec_shard_drain_ready[Self.P]
        self._shard_park_fn = _exec_shard_park_and_poll[Self.P]
        self._shard_has_work_fn = _exec_shard_has_work[Self.P]
        self._shard_deadline_fn = _exec_shard_next_deadline[Self.P]
        self._shard_purge_fn = _exec_shard_purge_header[Self.P]
        self._shard_quarantine_fn = _exec_shard_quarantine_fiber[Self.P]
        self._shard_record_abandoned_fn = _exec_shard_record_abandoned[Self.P]
        self._last_offload_err = None
        self._live_head = None
        self.active_fibers = 0
        self._max_active_fibers = (
            max_active_fibers if max_active_fibers > 0 else Int.max
        )
        self._next_fiber_id = UInt64(1)
        self._pin = None

    @inline(.never)
    def _ensure_wheel_init(
        mut self,
    ) -> MutPointer[TimingWheel, MutUnsafeUntrackedOrigin]:
        """Lazily initializes the standalone `TimingWheel` on first timer insert
        (saves >2.1 KiB zero-init on every shard-backed or timer-free executor).
        """
        if not self._wheel_init:
            var start_ns = self._now_ns

            def _mk_wheel() {imm start_ns} -> TimingWheel:
                return TimingWheel(start_ns)

            self._wheel.unsafe_write(init_with=_mk_wheel)
            self._wheel_init = True
        return self._wheel.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

    @inline(.always)
    def _has_active_standalone_timers(self) -> Bool:
        if not self._wheel_init:
            return False
        return self._wheel.unsafe_assume_init().active_count() > 0

    @inline(.never)
    def _init_pin_slow(mut self):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        if not Bool(self._shard_ptr):
            self._wh = WorkerHandle(
                shard_ptr=Pointer(to=self)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                now_ns_ptr=Pointer(to=self._now_ns).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ](),
                shard_id=UInt16(0),
                inline_depth=UInt8(0),
                in_block_on=False,
                push_lifo_fn=_exec_push_lifo[Self.P],
                push_fifo_fn=_exec_push_fifo[Self.P],
                schedule_timer_fn=_exec_sched_timer[Self.P],
                cancel_timer_fn=_exec_cancel_timer[Self.P],
            )

    @inline(.always)
    def _read_now_ns(self) -> UInt64:
        comptime if Self.P == SimProactor:
            return self.proactor.unsafe_bitcast[SimProactor]()[].virtual_now_ns
        else:
            return self.clock.now_ns()

    @inline(.always)
    def _ensure_pinned(mut self):
        comptime assert (
            size_of[Self]() == size_of[_ErasedFiberExecutor[Self.P]]()
        )
        if not Bool(self._pin):
            self._init_pin_slow()

    @inline(.always)
    def set_max_active_fibers(
        mut self, limit: Int
    ) __accesses(none Self.origin):
        """Sets the per-executor active fiber admission cap (`0` = unbounded, Gap 13.7).
        """
        self._max_active_fibers = limit if limit > 0 else Int.max

    @inline(.always)
    def max_active_fibers(self) -> Int __accesses(none Self.origin):
        """Returns the configured per-executor active fiber cap (`0` = unbounded).
        """
        return (
            0 if self._max_active_fibers == Int.max else self._max_active_fibers
        )

    def collect_fiber_snapshots(self) -> List[FiberSnapshot]:
        """Collects point-in-time diagnostic snapshots for every live fiber (Gap 12.7).
        """
        var now_ns = self._read_now_ns()
        var out = List[FiberSnapshot]()
        var cur = self._live_head
        while case .some(f) = cur:
            out.append(_snapshot_fiber(f, now_ns))
            cur = f[].live_next
        return out^

    def dump_fibers[W: Writer](self, mut writer: W):
        """Writes a Go-`SIGQUIT`/`tokio-console`-style live fiber diagnostic table (Gap 12.7).
        """
        var now_ns = self._read_now_ns()
        writer.write("=== Perno Live Fibers (active=", self.active_fibers)
        if self._max_active_fibers != Int.max:
            writer.write(", max=", self._max_active_fibers)
        else:
            writer.write(", max=unbounded")
        writer.write(", shard=", self._wh.shard_id, ") ===\n")
        writer.write("ID\tTAG\tSTATE\tWAIT_MS\tBLOCKED_ON\tSTACK\tPC\tFP\n")
        var cur = self._live_head
        while case .some(f) = cur:
            var snap = _snapshot_fiber(f, now_ns)
            snap.write_to(writer)
            writer.write("\n")
            cur = f[].live_next

    def dump_fibers_to_string(self) -> String:
        """Formats `dump_fibers()` into a `String`."""
        var s = String()
        self.dump_fibers(s)
        return s^

    def ensure_sigaltstack_installed(
        mut self,
    ) raises __accesses(none Self.origin):
        self.pool.ensure_sigaltstack_installed()

    def spawn_fiber(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: Optional[
            MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
        ] = None,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
        tag: StaticString = "",
    ) raises -> MutPointer[Fiber, MutUnsafeUntrackedOrigin]:
        if self.active_fibers >= self._max_active_fibers:
            _raise_fiber_cap_nomem()
        self._ensure_pinned()
        var stack_ptr = self.pool.acquire(usable_stack_bytes)
        var top_cb = stack_ptr[].top_aligned_ptr[Fiber]()
        var fp = top_cb[0]
        var cb_addr = top_cb[1]
        var pool_ptr = Pointer(to=self.pool).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var proactor_opaque = self.proactor.unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]().unsafe_bitcast[NoneType]()
        var exec_opaque = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var entry_val = entry
        var entry_opaque = Pointer(to=entry_val).unsafe_bitcast[
            MutOpaquePointer[MutUnsafeUntrackedOrigin]
        ]()[]
        var old_head = self._live_head
        var fiber_stack_top = UInt64(cb_addr & ~UInt(15))
        var fid = self._next_fiber_id
        self._next_fiber_id = fid + UInt64(1)
        var is_standalone = not Bool(self._shard_ptr)
        var entered_ns = self._now_ns if is_standalone else self._wh.now_ns()

        def _mk_fiber() {
            imm stack_ptr,
            imm pool_ptr,
            imm proactor_opaque,
            imm exec_opaque,
            imm old_head,
            imm entry_opaque,
            imm arg,
            imm done_node,
            imm fiber_stack_top,
            imm fid,
            imm tag,
            imm entered_ns,
        } -> Fiber:
            return Fiber(
                _fiber_resume_cb[Self.P],
                stack_ptr,
                pool_ptr,
                proactor_opaque,
                exec_opaque,
                old_head,
                entry_opaque,
                arg,
                done_node,
                fiber_stack_top,
                fid,
                tag,
                entered_ns,
            )

        fp.unsafe_write(init_with=_mk_fiber)
        if case .some(oh) = old_head:
            oh[].live_prev = Optional(fp)
        self._live_head = Optional(fp)

        comptime if not USE_DIRECT_FIBER_ENTRY:

            def _mk_ctx() -> FiberContext:
                return FiberContext()

            fp[].ctx.unsafe_write(init_with=_mk_ctx)
            fp[].caller_ctx.unsafe_write(init_with=_mk_ctx)
            init_context(
                fp[].ctx.unsafe_assume_init(),
                UInt(fiber_stack_top),
                _fiber_trampoline_p[Self.P],
                fp.unsafe_bitcast[NoneType](),
                stack_ptr[].stack_bottom(),
                UInt(stack_ptr[].usable_bytes()),
            )
        self.active_fibers += 1
        if is_standalone:
            self._fifo_queue.push_back(fp[].header_ptr())
        else:
            self._wh.push_fifo(fp[].header_ptr())
        return fp

    @inline(.always)
    def _drain_standalone_ready(mut self) -> Int:
        var ran = 0
        while ran < 256:
            var lifo_opt = self._lifo_slot
            if case .some(op) = lifo_opt:
                self._lifo_slot = None
                self._wh.inline_depth = UInt8(0)
                op[].complete(self._wh, op[].res, op[].flags)
                ran += 1
                continue
            if case .some(op) = self._fifo_queue.pop_front():
                self._wh.inline_depth = UInt8(0)
                op[].complete(self._wh, op[].res, op[].flags)
                ran += 1
                continue
            break
        return ran

    def run_one_tick(mut self) -> Int:
        self._ensure_pinned()
        if case .some(sp) = self._shard_ptr:
            if self._has_local_ready():
                if case .some(drain_fn) = self._shard_drain_fn:
                    return drain_fn(sp, True)
            if case .some(tick_fn) = self._shard_tick_fn:
                return tick_fn(sp)

        var work = 0
        if self._has_local_ready():
            work += self._drain_standalone_ready()
        else:
            work += self.proactor[].harvest_completions(256, self._wh)
            if self._has_local_ready():
                work += self._drain_standalone_ready()
        if self._has_active_standalone_timers():
            self._now_ns = self._read_now_ns()
            work += self._wheel.unsafe_assume_init().advance(
                self._now_ns, self._wh
            )
        if self.proactor[].should_flush_sq():
            _ = self.proactor[].flush_sq()
        return work

    def _has_local_ready(self) -> Bool __accesses(none Self.origin):
        if case .some(has_fn) = self._shard_has_work_fn:
            if case .some(sp) = self._shard_ptr:
                return has_fn(sp)
        return Bool(self._lifo_slot) or not self._fifo_queue.is_empty()

    def _next_timer_deadline(mut self) -> Optional[UInt64]:
        if case .some(dl_fn) = self._shard_deadline_fn:
            if case .some(sp) = self._shard_ptr:
                return dl_fn(sp)
        if not self._has_active_standalone_timers():
            return None
        self._now_ns = self._read_now_ns()
        return self._wheel.unsafe_assume_init().next_deadline_ns(self._now_ns)

    def run_until_idle(mut self):
        self._ensure_pinned()
        if case .some(var sp) = self._shard_ptr:
            while self.active_fibers > 0 or self._has_local_ready():
                if case .some(drain_fn) = self._shard_drain_fn:
                    _ = drain_fn(sp, False)
                if self.active_fibers == 0 and not self._has_local_ready():
                    break
                if not self._has_local_ready():
                    if case .some(park_fn) = self._shard_park_fn:
                        _ = park_fn(sp, None, None)
            if self.proactor[].should_flush_sq():
                _ = self.proactor[].flush_sq()
            return

        while True:
            if Bool(self._lifo_slot) or not self._fifo_queue.is_empty():
                _ = self._drain_standalone_ready()
                if (
                    self.active_fibers == 0
                    and not Bool(self._lifo_slot)
                    and self._fifo_queue.is_empty()
                ):
                    return
                continue
            if self._has_active_standalone_timers():
                self._now_ns = self._read_now_ns()
                _ = self._wheel.unsafe_assume_init().advance(
                    self._now_ns, self._wh
                )
                if Bool(self._lifo_slot) or not self._fifo_queue.is_empty():
                    continue
            if self.active_fibers == 0:
                if self.proactor[].should_flush_sq():
                    _ = self.proactor[].flush_sq()
                return
            var dl = self._next_timer_deadline()
            _ = self.proactor[].poll_and_wait(dl, self._wh)

    def run_until_done(
        mut self, node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    ):
        self._ensure_pinned()
        if case .some(var sp) = self._shard_ptr:
            while not node[].is_done():
                if case .some(drain_fn) = self._shard_drain_fn:
                    _ = drain_fn(sp, False)
                if node[].is_done():
                    break
                if not self._has_local_ready():
                    if case .some(park_fn) = self._shard_park_fn:
                        _ = park_fn(sp, Optional(node), None)
            if self.proactor[].should_flush_sq():
                _ = self.proactor[].flush_sq()
            return

        while not node[].is_done():
            if self._has_local_ready():
                _ = self._drain_standalone_ready()
                if node[].is_done():
                    break
            if self._has_active_standalone_timers():
                self._now_ns = self._read_now_ns()
                _ = self._wheel.unsafe_assume_init().advance(
                    self._now_ns, self._wh
                )
                if node[].is_done():
                    break
                if self._has_local_ready():
                    continue
            if not self._has_local_ready():
                var dl = self._next_timer_deadline()
                _ = self.proactor[].poll_and_wait(dl, self._wh)
        if self.proactor[].should_flush_sq():
            _ = self.proactor[].flush_sq()

    def run_fiber[
        R: Movable & Deinitable,
        F: def(mut FiberIo[Self.P]) raises IoError -> R,
    ](
        mut self,
        var f: F,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises IoError -> R:
        """Spawns `f` (`raises IoError -> R`, including `None`) on a stack-pinned box (0 heap allocs) and returns `R`.
        """
        self._ensure_pinned()
        var box = _RunBoxRetIoErr[Self.P, R, F](f^)
        var bp = Pointer(to=box).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var dn_ptr = Pointer(to=box.done_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](bp)
        try:
            _ = self.spawn_fiber(
                _run_box_ret_ioerr_entry[Self.P, R, F],
                bp.unsafe_bitcast[NoneType](),
                Optional(dn_ptr),
                usable_stack_bytes,
            )
        except:
            raise IoError.NOMEM

        self.run_until_done(dn_ptr)
        self.run_until_idle()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](bp)
        if box.has_err:
            var ec = box.err_code
            deinit(box^)
            raise IoError(ec)
        box.has_result = False
        var out = box.result.unsafe_ptr().unsafe_take_pointee()
        deinit(box^)
        return out^

    def run_fiber[
        R: Movable & Deinitable,
        F: def(mut FiberIo[Self.P]) raises -> R,
    ](
        mut self,
        var f: F,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises -> R:
        """Spawns `f` (`raises Error -> R`, including `None`) on a stack-pinned box (0 heap allocs) and returns `R`.
        """
        self._ensure_pinned()
        var box = _RunBoxRetErr[Self.P, R, F](f^)
        var bp = Pointer(to=box).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var dn_ptr = Pointer(to=box.done_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](bp)
        _ = self.spawn_fiber(
            _run_box_ret_err_entry[Self.P, R, F],
            bp.unsafe_bitcast[NoneType](),
            Optional(dn_ptr),
            usable_stack_bytes,
        )

        self.run_until_done(dn_ptr)
        self.run_until_idle()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](bp)
        if box.has_err:
            box.has_err = False
            var err = box.err.unsafe_ptr().unsafe_take_pointee()
            deinit(box^)
            raise err^
        box.has_result = False
        var out = box.result.unsafe_ptr().unsafe_take_pointee()
        deinit(box^)
        return out^

    def run_fiber[
        R: Movable & Deinitable,
        F: def(mut FiberIo[Self.P]) -> R,
    ](
        mut self,
        var f: F,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises IoError -> R:
        """Spawns non-raising `f` (`-> R`, including `None`) on a stack-pinned box (0 heap allocs) and returns `R`.
        """
        self._ensure_pinned()
        var box = _RunBoxRetPure[Self.P, R, F](f^)
        var bp = Pointer(to=box).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var dn_ptr = Pointer(to=box.done_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](bp)
        try:
            _ = self.spawn_fiber(
                _run_box_ret_pure_entry[Self.P, R, F],
                bp.unsafe_bitcast[NoneType](),
                Optional(dn_ptr),
                usable_stack_bytes,
            )
        except:
            raise IoError.NOMEM

        self.run_until_done(dn_ptr)
        self.run_until_idle()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](bp)
        box.has_result = False
        var out = box.result.unsafe_ptr().unsafe_take_pointee()
        deinit(box^)
        return out^

    @staticmethod
    @inline(.always)
    def _fiber_io_wait_inflight(
        f: MutPointer[Fiber, MutUnsafeUntrackedOrigin],
    ) -> Bool:
        if f[].io_wait_init:
            var wn_ptr = (
                f[]
                .io_wait.unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            var st = wn_ptr[].header.state
            if st != OpStateCode.INIT and st != OpStateCode.DONE:
                return True
        return False

    @staticmethod
    @inline(.always)
    def _fiber_has_inflight_io(
        f: MutPointer[Fiber, MutUnsafeUntrackedOrigin],
    ) -> Bool:
        if Self._fiber_io_wait_inflight(f):
            return True
        if case .some(awn) = f[].active_async_wait:
            if not awn[].is_done():
                return True
        return False

    def __deinit__(deinit self):
        """Tears down the executor, draining or quarantining any still-suspended fibers.

        Cooperative shutdown contract:
            Stackful coroutines cannot unwind suspended Mojo stack frames
            without resuming into `FiberIo`. Callers should trigger cooperative
            `StopToken` cancellation and allow fibers to exit cleanly (running
            linear `Closing*` / RAII destructors) before destroying
            `FiberExecutor` or forcing `Runtime.shutdown()`. Any still-suspended
            fibers remaining at `__deinit__` are canceled, drained for up to 128
            rounds, quarantined on `CoreShard.quarantine` if either `io_wait` or
            `active_async_wait` remains in flight, and counted in
            `CoreShard.abandoned_fibers()` / `Runtime.dump_diagnostics()`.
        """
        if Bool(self._live_head):
            # Phase 1: Mark DONE, unlink external stop-forwarding callbacks,
            # trigger cooperative stop, cancel timers & direct proactor ops,
            # and purge abandoned headers from CoreShard ready queues.
            var had_canceled_ops = False
            var cur = self._live_head
            while case .some(f) = cur:
                f[].state = FIBER_DONE
                var fwd_opt = f[].active_fwd_stop
                if case .some(fwd) = fwd_opt:
                    f[].active_fwd_stop = None
                    if fwd[].armed:
                        fwd[].armed = False
                        var cb_ptr = Pointer(to=fwd[].cb).unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                        fwd[].tok.unregister_callback(cb_ptr)
                var stop_opt = f[].active_stop_src
                if case .some(stop_src) = stop_opt:
                    f[].active_stop_src = None
                    _ = stop_src[].request_stop(self._wh)
                    had_canceled_ops = True
                var canceled_io_timer = False
                if f[].io_timer_init:
                    var tn_ptr = (
                        f[]
                        .io_timer.unsafe_ptr()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    if tn_ptr[].active:
                        self._wh.cancel_timer(tn_ptr)
                        canceled_io_timer = True
                if f[].io_wait_init:
                    var wn_ptr = (
                        f[]
                        .io_wait.unsafe_ptr()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    wn_ptr[].fiber_ctx = None
                    if (
                        canceled_io_timer
                        and wn_ptr[].header.op_kind == OpKind.TIMEOUT
                    ):
                        # `io_sleep_ns` arms `io_wait` solely on the local
                        # TimingWheel (never submitted to the proactor).
                        # Canceling `io_timer` unlinked it synchronously, so
                        # mark it DONE rather than calling `submit_cancel` and
                        # falsely quarantining the abandoned sleeping fiber.
                        wn_ptr[].header.state = OpStateCode.DONE
                    var st = wn_ptr[].header.state
                    if st == OpStateCode.SUBMITTED:
                        var io_hdr = Pointer(
                            to=wn_ptr[].header
                        ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                        self.proactor[].submit_cancel(io_hdr)
                        had_canceled_ops = True
                    elif (
                        st == OpStateCode.WAIT_NOTIF
                        or st == OpStateCode.CANCEL_PENDING
                        or st == OpStateCode.DRAINING
                    ):
                        had_canceled_ops = True
                if case .some(awn) = f[].active_async_wait:
                    awn[].fiber_ctx = None
                if case .some(sp) = self._shard_ptr:
                    if case .some(purge_fn) = self._shard_purge_fn:
                        purge_fn(sp, f[].header_ptr())
                cur = f[].live_next

            # Phase 2: Flush queued cancel SQEs and drain in-flight completions
            # BEFORE releasing/unmapping any abandoned fiber stack (Gap 9.3).
            if had_canceled_ops:
                _ = self.proactor[].flush_sq()
                _ = self.proactor[].harvest_completions(256, self._wh)

            var drain_round = 0
            while drain_round < 128:
                var any_inflight = False
                var scan = self._live_head
                while case .some(f) = scan:
                    if Self._fiber_has_inflight_io(f):
                        any_inflight = True
                        break
                    scan = f[].live_next
                if not any_inflight:
                    break
                if self.proactor[].should_flush_sq():
                    _ = self.proactor[].flush_sq()
                if case .some(sp) = self._shard_ptr:
                    if case .some(park_fn) = self._shard_park_fn:
                        _ = park_fn(sp, None, Optional(UInt64(1_000_000)))
                    else:
                        _ = self.proactor[].poll_and_wait(
                            Optional(UInt64(1_000_000)), self._wh
                        )
                else:
                    _ = self.proactor[].poll_and_wait(
                        Optional(UInt64(1_000_000)), self._wh
                    )
                _ = self.proactor[].harvest_completions(256, self._wh)
                drain_round += 1

            # Phase 3: Safely deinit & release drained stacks; quarantine (or
            # retain safely) any stack whose op (`io_wait` OR `active_async_wait`)
            # refused to finish in time, and record abandoned-fiber diagnostics.
            var abandoned_count: UInt64 = 0
            var quarantined_count: UInt64 = 0
            cur = self._live_head
            while case .some(f) = cur:
                var nxt = f[].live_next
                f[].live_prev = None
                f[].live_next = None
                abandoned_count += 1
                if not Self._fiber_has_inflight_io(f):
                    var stack_ptr = f[].stack
                    f.unsafe_deinit_pointee()
                    self.pool.release(stack_ptr, reclaim=False)
                else:
                    quarantined_count += 1
                    if case .some(sp) = self._shard_ptr:
                        if case .some(q_fn) = self._shard_quarantine_fn:
                            if Self._fiber_io_wait_inflight(f):
                                var wn_ptr = (
                                    f[]
                                    .io_wait.unsafe_ptr()
                                    .unsafe_origin_cast[
                                        MutUnsafeUntrackedOrigin
                                    ]()
                                )
                                var io_hdr = Pointer(
                                    to=wn_ptr[].header
                                ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                                q_fn(sp, io_hdr, f.unsafe_bitcast[NoneType]())
                            elif case .some(awn) = f[].active_async_wait:
                                var awn_hdr = Pointer(
                                    to=awn[].header
                                ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                                q_fn(sp, awn_hdr, f.unsafe_bitcast[NoneType]())
                cur = nxt
            if abandoned_count > 0:
                if case .some(sp) = self._shard_ptr:
                    if case .some(rec_fn) = self._shard_record_abandoned_fn:
                        rec_fn(sp, abandoned_count, quarantined_count)

        while Bool(self._fifo_queue.pop_front()):
            pass
        if self._wheel_init:
            self._wheel^.unsafe_deinit()
        else:
            self._wheel^.unsafe_forget()


# ===-----------------------------------------------------------------------===#
# Zero-Overhead `run_fiber(shard, ...)` Convenience Free Functions
# ===-----------------------------------------------------------------------===#


@inline(.always)
def run_fiber[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises IoError -> R,
](
    mut shard: CoreShard[P],
    var f: F,
    usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
) raises IoError -> R:
    """Runs `f` (`raises IoError -> R`) on `shard` via an origin-tracked `FiberExecutor`.
    """
    var exec = FiberExecutor(shard)
    return exec.run_fiber(f^, usable_stack_bytes)


@inline(.always)
def run_fiber[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises -> R,
](
    mut shard: CoreShard[P],
    var f: F,
    usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
) raises -> R:
    """Runs `f` (`raises Error -> R`) on `shard` via an origin-tracked `FiberExecutor`.
    """
    var exec = FiberExecutor(shard)
    return exec.run_fiber(f^, usable_stack_bytes)


@inline(.always)
def run_fiber[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) -> R,
](
    mut shard: CoreShard[P],
    var f: F,
    usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
) raises IoError -> R:
    """Runs non-raising `f` (`-> R`) on `shard` via an origin-tracked `FiberExecutor`.
    """
    var exec = FiberExecutor(shard)
    return exec.run_fiber(f^, usable_stack_bytes)


# ===-----------------------------------------------------------------------===#
# `FiberIo[P: Proactor]` Implementing Monomorphized `trait Io`
# ===-----------------------------------------------------------------------===#


struct _FiberAsyncOpReceiver[V: Movable, E: Movable & Deinitable](
    Receiver, StopTokenProvider
):
    """Receiver for `FiberIo.async_op` exposing a cooperative `StopToken` so
    `FiberExecutor.__deinit__` can cancel stack-resident `OperationState`s
    (timers, proactor I/O, combinators) before unmapping an abandoned fiber's stack.
    """

    var state: MutPointer[
        _WaitOpState[Self.V, Self.E], MutUnsafeUntrackedOrigin
    ]
    var stop_token: StopToken

    @inline(.always)
    def __init__(
        out self,
        state: MutPointer[
            _WaitOpState[Self.V, Self.E], MutUnsafeUntrackedOrigin
        ],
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
            ), "FiberAsyncOpReceiver value type mismatch"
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
        ), "FiberAsyncOpReceiver error type mismatch"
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


struct FiberIo[P: Proactor = DefaultProactor](Io, not Movable):
    """Monomorphized `Io` capability backed by a Layer 1 stackful `Fiber`."""

    comptime Fd = Self.P.Fd

    var _fiber: Optional[MutPointer[Fiber, MutUnsafeUntrackedOrigin]]
    var _proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin]
    var _exec: MutPointer[
        _ErasedFiberExecutor[Self.P], MutUnsafeUntrackedOrigin
    ]

    def __init__(
        out self,
        fiber: Optional[MutPointer[Fiber, MutUnsafeUntrackedOrigin]],
        proactor: MutPointer[Self.P, MutUnsafeUntrackedOrigin],
        exec: MutPointer[
            _ErasedFiberExecutor[Self.P], MutUnsafeUntrackedOrigin
        ],
    ):
        self._fiber = fiber
        self._proactor = proactor
        self._exec = exec

    def __init__[
        exec_origin: MutOrigin
    ](out self, mut exec: FiberExecutor[origin=exec_origin, P=Self.P]):
        self._fiber = None
        self._proactor = exec.proactor.unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._exec = (
            Pointer(to=exec)
            .unsafe_bitcast[_ErasedFiberExecutor[Self.P]]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def proactor_ptr(mut self) -> MutPointer[Self.P, MutUnsafeUntrackedOrigin]:
        return self._proactor

    def worker[origin: MutOrigin](ref[origin] self) -> ref[origin] WorkerHandle:
        return self._exec[]._wh

    @inline(.always)
    def io_shard_slab_ptr(
        mut self,
    ) -> Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]]:
        return self._exec[]._shard_slab_ptr

    @inline(.always)
    def supports_concurrency(self) -> Bool:
        return True

    @staticmethod
    @inline(.always)
    def _fd_wait_tag(fd: Int32) -> UInt32:
        return UInt32(fd) if fd >= 0 else NO_WAIT_FD

    @inline(.always)
    def set_current_fiber_tag(mut self, tag: StaticString):
        """Tags the currently executing fiber for `dump_fibers()` diagnostics (Gap 12.7).
        """
        if case .some(f) = self._fiber:
            f[].tag = tag

    @inline(.always)
    def current_fiber_id(self) -> UInt64:
        """Returns the monotonic ID of the currently executing fiber (`0` outside a fiber).
        """
        if case .some(f) = self._fiber:
            return f[].fiber_id
        return UInt64(0)

    def dump_fibers[W: Writer](self, mut writer: W):
        """Writes this executor's live fiber table to `writer` (Gap 12.7)."""
        self._exec[].dump_fibers(writer)

    def dump_fibers_to_string(self) -> String:
        """Returns this executor's live fiber table as a `String`."""
        return self._exec[].dump_fibers_to_string()

    @staticmethod
    @inline(.always)
    def _prep_fiber_wait_node(
        f: MutPointer[Fiber, MutUnsafeUntrackedOrigin],
        op_kind: OpKind,
        cb: def(
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
            mut WorkerHandle,
            Int32,
            UInt32,
        ) thin -> None,
        wait_tag: UInt32 = NO_WAIT_FD,
    ) -> MutPointer[WaitNode, MutUnsafeUntrackedOrigin]:
        """Prepares `f[].io_wait` in-place with zero stack `WaitNode` allocation
        and a single `IntrusiveOpHeader` reset (Gap 10.2 & 12.7)."""
        var wn_ptr = (
            f[]
            .io_wait.unsafe_ptr()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        if not f[].io_wait_init:

            def _mk_wn() -> WaitNode:
                return WaitNode()

            wn_ptr.unsafe_write(init_with=_mk_wn)
            f[].io_wait_init = True
        wn_ptr[].done.store[ordering=.relaxed](UInt8(0))
        wn_ptr[].err_code = 0
        wn_ptr[].result = 0
        wn_ptr[].resume_fn = _fiber_wait_resume_cb
        wn_ptr[].fiber_ctx = Optional(f.unsafe_bitcast[NoneType]())
        wn_ptr[].header.reset(op_kind, cb, wait_tag)
        wn_ptr[].header.state = OpStateCode.SUBMITTED
        return wn_ptr

    @inline(.always)
    def _await_or_pump(
        mut self, wn_ptr: MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    ):
        if wn_ptr[].is_done():
            return
        if case .some(f) = self._fiber:
            fiber_suspend(f, wn_ptr)
        else:
            self._exec[].run_until_done(wn_ptr)

    def async_op[S: Sender](mut self, var sender: S) raises IoError -> S.Value:
        self._exec[]._ensure_pinned()
        var state = _WaitOpState[S.Value, S.Error]()
        var stop_src = StopSource()
        var prev_stop: Optional[
            MutPointer[StopSource, MutUnsafeUntrackedOrigin]
        ] = None
        var prev_async_wait: Optional[
            MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
        ] = None
        var stop_tok = StopToken()
        var wn_ptr = Pointer(to=state.wait_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if case .some(f) = self._fiber:
            state.wait_node.resume_fn = _fiber_wait_resume_cb
            state.wait_node.fiber_ctx = Optional(f.unsafe_bitcast[NoneType]())
            prev_stop = f[].active_stop_src
            prev_async_wait = f[].active_async_wait
            f[].active_stop_src = Optional(
                Pointer(to=stop_src).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )
            comptime if conforms_to(S, StopAwareSender):
                f[].active_async_wait = Optional(wn_ptr)
            stop_tok = stop_src.token()
        var state_ptr = Pointer(to=state).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var op = sender^.connect(
            _FiberAsyncOpReceiver[S.Value, S.Error](state_ptr, stop_tok)
        )
        op.start(self._exec[]._wh)
        self._await_or_pump(wn_ptr)
        if case .some(f) = self._fiber:
            f[].active_async_wait = prev_async_wait
            f[].active_stop_src = prev_stop
        var res = state.take_or_raise()
        deinit(op^)
        deinit(stop_src^)
        deinit(state^)
        return res^

    def async_op_stoppable[
        S: Sender
    ](mut self, var sender: S, stop_token: StopToken) raises IoError -> S.Value:
        """Executes `sender` with combined cancellation from BOTH `stop_token`
        and the executor's teardown `active_stop_src` (Gap 9.3), preserving
        linear `Sender` consumption on every path."""
        self._exec[]._ensure_pinned()
        var state = _WaitOpState[S.Value, S.Error]()
        var stop_src = StopSource()
        var stop_src_ptr = Pointer(to=stop_src).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var fwd_link = _FiberForwardStopLink(stop_token, stop_src_ptr)
        var fwd_cb_ptr = Pointer(to=fwd_link.cb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var prev_stop: Optional[
            MutPointer[StopSource, MutUnsafeUntrackedOrigin]
        ] = None
        var prev_async_wait: Optional[
            MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
        ] = None
        var prev_fwd_stop: Optional[
            MutPointer[_FiberForwardStopLink, MutUnsafeUntrackedOrigin]
        ] = None
        var stop_tok = stop_src.token()
        var wn_ptr = Pointer(to=state.wait_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if case .some(f) = self._fiber:
            state.wait_node.resume_fn = _fiber_wait_resume_cb
            state.wait_node.fiber_ctx = Optional(f.unsafe_bitcast[NoneType]())
            prev_stop = f[].active_stop_src
            prev_async_wait = f[].active_async_wait
            prev_fwd_stop = f[].active_fwd_stop
            f[].active_stop_src = Optional(stop_src_ptr)
            comptime if conforms_to(S, StopAwareSender):
                f[].active_async_wait = Optional(wn_ptr)
        if stop_token.stop_possible():
            fwd_link.cb.reset(
                _fiber_forward_stop_cb,
                stop_src_ptr.unsafe_bitcast[NoneType](),
            )
            var registered = stop_token.register_callback(
                fwd_cb_ptr, self._exec[]._wh
            )
            if registered:
                fwd_link.armed = True
                if case .some(f) = self._fiber:
                    f[].active_fwd_stop = Optional(
                        Pointer(to=fwd_link).unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ]()
                    )
        var state_ptr = Pointer(to=state).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var op = sender^.connect(
            _FiberAsyncOpReceiver[S.Value, S.Error](state_ptr, stop_tok)
        )
        op.start(self._exec[]._wh)
        self._await_or_pump(wn_ptr)
        if fwd_link.armed:
            fwd_link.armed = False
            fwd_link.tok.unregister_callback(fwd_cb_ptr)
        if case .some(f) = self._fiber:
            f[].active_fwd_stop = prev_fwd_stop
            f[].active_async_wait = prev_async_wait
            f[].active_stop_src = prev_stop
        var res = state.take_or_raise()
        deinit(op^)
        deinit(fwd_link^)
        deinit(stop_src^)
        deinit(state^)
        return res^

    def async_run[F: def(mut Self) -> None](mut self, var f: F):
        f(self)

    def async_run[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        f(self)

    def concurrent[F: def(mut Self) -> None](mut self, var f: F) raises IoError:
        f(self)

    def concurrent[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        f(self)

    def io_spawn_raw(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    ) raises IoError:
        try:
            _ = self._exec[].spawn_fiber(entry, arg, Optional(done_node))
        except:
            raise IoError.NOMEM

    def io_spawn_raw_with_stack(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
        usable_stack_bytes: Int,
    ) raises IoError:
        try:
            _ = self._exec[].spawn_fiber(
                entry, arg, Optional(done_node), usable_stack_bytes
            )
        except:
            raise IoError.NOMEM

    def io_await_wait_node(
        mut self, node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    ) raises IoError:
        if not node[].is_done():
            if case .some(f) = self._fiber:
                node[].resume_fn = _fiber_wait_resume_cb
                node[].fiber_ctx = Optional(f.unsafe_bitcast[NoneType]())
            self._await_or_pump(node)
            if Bool(self._fiber):
                node[].fiber_ctx = None

    def io_yield(mut self) raises IoError:
        if case .some(f) = self._fiber:
            f[].state = FIBER_READY
            f[].ctx_saved = True
            if case .some(wp) = f[].worker_ptr:
                f[].state_entered_ns = wp[].now_ns()
            self._exec[]._wh.push_fifo(f[].header_ptr())
            switch_context(
                f[].ctx_ptr(),
                f[].caller_ctx_ptr(),
            )
        else:
            _ = self._exec[].run_one_tick()

    @inline(.never)
    def _io_accept_nonfiber(mut self, listen_fd: Int32) raises IoError -> Int32:
        var fb = WaitNode()
        fb.header.reset(OpKind.ACCEPT, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._proactor[].submit_accept_multi(
            hdr_ptr, listen_fd, self._exec[]._wh
        )
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        return res

    def io_accept(mut self, listen_fd: Int32) raises IoError -> Int32:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.ACCEPT, _fiber_io_op_cb, Self._fd_wait_tag(listen_fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_accept_multi(
                hdr_ptr, listen_fd, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return res
        return self._io_accept_nonfiber(listen_fd)

    @inline(.never)
    def _io_connect_nonfiber(
        mut self,
        fd: Int32,
        raw_addr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        addr_len: UInt32,
    ) raises IoError:
        var fb = WaitNode()
        fb.header.reset(OpKind.CONNECT, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_addr)
        self._proactor[].submit_connect(
            hdr_ptr, fd, raw_addr, addr_len, self._exec[]._wh
        )
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)

    def io_connect(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
    ) raises IoError:
        self._exec[]._ensure_pinned()
        var raw_addr = addr_ptr.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.CONNECT, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](raw_addr)
            self._proactor[].submit_connect(
                hdr_ptr, fd, raw_addr, addr_len, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return
        self._io_connect_nonfiber(fd, raw_addr, addr_len)

    @inline(.never)
    def _io_recv_nonfiber(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        var fb = WaitNode()
        fb.header.reset(OpKind.RECV, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        self._proactor[].submit_recv(hdr_ptr, fd, buf, length, self._exec[]._wh)
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.RECV, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](buf)
            self._proactor[].submit_recv(
                hdr_ptr, fd, buf, length, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](buf)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return Int(res)
        return self._io_recv_nonfiber(fd, buf, length)

    @inline(.never)
    def _io_recv_buffered_nonfiber(
        mut self, fd: Int32, bgid: UInt16
    ) raises IoError -> BufLease:
        var fb = WaitNode()
        fb.header.reset(OpKind.RECV_BUFFERED, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._proactor[].submit_recv_buffered(
            hdr_ptr, fd, bgid, self._exec[]._wh
        )
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        var cqe_flags = fb.header.flags
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        if res == 0:
            raise IoError.EOF
        return take_proactor_lease_or_raise(
            self._proactor, bgid, res, cqe_flags
        )

    def io_recv_buffered(
        mut self, fd: Int32, bgid: UInt16
    ) raises IoError -> BufLease:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.RECV_BUFFERED, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_recv_buffered(
                hdr_ptr, fd, bgid, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            var cqe_flags = wn_ptr[].header.flags
            if res < 0:
                raise IoError(res)
            if res == 0:
                raise IoError.EOF
            return take_proactor_lease_or_raise(
                self._proactor, bgid, res, cqe_flags
            )
        return self._io_recv_buffered_nonfiber(fd, bgid)

    @inline(.never)
    def _io_send_nonfiber(
        mut self,
        fd: Int32,
        raw_buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        var fb = WaitNode()
        fb.header.reset(OpKind.SEND, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_buf)
        self._proactor[].submit_send(
            hdr_ptr, fd, raw_buf, length, self._exec[]._wh
        )
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_send(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        var raw_buf = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.SEND, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](raw_buf)
            self._proactor[].submit_send(
                hdr_ptr, fd, raw_buf, length, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return Int(res)
        return self._io_send_nonfiber(fd, raw_buf, length)

    @inline(.never)
    def _io_writev_nonfiber(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        var fb = WaitNode()
        fb.header.reset(OpKind.SEND, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](iov)
        self._proactor[].submit_writev(
            hdr_ptr, fd, iov, iovcnt, self._exec[]._wh
        )
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_writev(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.SEND, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](iov)
            self._proactor[].submit_writev(
                hdr_ptr, fd, iov, iovcnt, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return Int(res)
        return self._io_writev_nonfiber(fd, iov, iovcnt)

    @inline(.never)
    def _io_readv_nonfiber(
        mut self,
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        var fb = WaitNode()
        fb.header.reset(OpKind.RECV, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](iov)
        self._proactor[].submit_readv(
            hdr_ptr, fd, iov, iovcnt, self._exec[]._wh
        )
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_readv(
        mut self,
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.RECV, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](iov)
            self._proactor[].submit_readv(
                hdr_ptr, fd, iov, iovcnt, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return Int(res)
        return self._io_readv_nonfiber(fd, iov, iovcnt)

    @inline(.never)
    def _io_wait_pid_nonfiber(mut self, pid: Int32) raises IoError:
        var fb = WaitNode()
        fb.header.reset(OpKind.POLL, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._proactor[].submit_proc_exit(hdr_ptr, pid, self._exec[]._wh)
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)

    def io_wait_pid(mut self, pid: Int32) raises IoError:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.POLL, _fiber_io_op_cb, UInt32(pid)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_proc_exit(hdr_ptr, pid, self._exec[]._wh)
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return
        self._io_wait_pid_nonfiber(pid)

    @inline(.always)
    def io_recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self._proactor[].recycle_buf(bgid, bid, flags)

    @inline(.always)
    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self._proactor[].recycle_buf(bgid, bid, flags)

    @inline(.always)
    def retain_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32) -> Bool:
        return self._proactor[].retain_buf(bgid, bid, flags)

    @inline(.never)
    def _io_file_read_nonfiber(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        var fb = WaitNode()
        fb.header.reset(OpKind.READ_AT, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        self._proactor[].submit_file_read(
            hdr_ptr, fd, buf, length, offset, self._exec[]._wh
        )
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_file_read(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.READ_AT, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](buf)
            self._proactor[].submit_file_read(
                hdr_ptr, fd, buf, length, offset, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](buf)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return Int(res)
        return self._io_file_read_nonfiber(fd, buf, length, offset)

    @inline(.never)
    def _io_file_write_nonfiber(
        mut self,
        fd: Int32,
        raw_buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        var fb = WaitNode()
        fb.header.reset(OpKind.WRITE_AT, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_buf)
        self._proactor[].submit_file_write(
            hdr_ptr, fd, raw_buf, length, offset, self._exec[]._wh
        )
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_file_write(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        var raw_buf = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.WRITE_AT, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](raw_buf)
            self._proactor[].submit_file_write(
                hdr_ptr, fd, raw_buf, length, offset, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return Int(res)
        return self._io_file_write_nonfiber(fd, raw_buf, length, offset)

    @inline(.never)
    def _io_fsync_nonfiber(mut self, fd: Int32, full_sync: Bool) raises IoError:
        var fb = WaitNode()
        fb.header.reset(OpKind.FSYNC, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._proactor[].submit_fsync(hdr_ptr, fd, full_sync, self._exec[]._wh)
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)

    def io_fsync(mut self, fd: Int32, full_sync: Bool) raises IoError:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.FSYNC, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_fsync(
                hdr_ptr, fd, full_sync, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return
        self._io_fsync_nonfiber(fd, full_sync)

    @inline(.never)
    def _io_close_nonfiber(mut self, fd: Int32) raises IoError:
        var fb = WaitNode()
        fb.header.reset(OpKind.CLOSE, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._proactor[].submit_close(hdr_ptr, fd, self._exec[]._wh)
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)

    def io_close(mut self, fd: Int32) raises IoError:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.CLOSE, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_close(hdr_ptr, fd, self._exec[]._wh)
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return
        self._io_close_nonfiber(fd)

    @inline(.never)
    def _io_sleep_ns_nonfiber(mut self, delay_ns: UInt64) raises IoError:
        var fb = WaitNode()
        fb.header.reset(OpKind.TIMEOUT, _fiber_timer_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var tn = TimerNode()
        tn.header = Optional(hdr_ptr)
        var tn_ptr = Pointer(to=tn).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._exec[]._wh.schedule_timer(tn_ptr, delay_ns)
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](tn_ptr)
        deinit(tn^)
        deinit(fb^)

    def io_sleep_ns(mut self, delay_ns: UInt64) raises IoError:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TIMEOUT, _fiber_timer_cb
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var tn_ptr = (
                f[]
                .io_timer.unsafe_ptr()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            if not f[].io_timer_init:

                def _mk_tn() -> TimerNode:
                    return TimerNode()

                tn_ptr.unsafe_write(init_with=_mk_tn)
                f[].io_timer_init = True
            else:
                tn_ptr[].reset()
            tn_ptr[].header = Optional(hdr_ptr)
            self._exec[]._wh.schedule_timer(tn_ptr, delay_ns)
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            return
        self._io_sleep_ns_nonfiber(delay_ns)

    @inline(.always)
    def io_tcp_bind(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
    ) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
        comptime if Self.P == SimProactor:
            var fam = sockaddr_storage_family(addr_storage)
            var req_port: UInt16
            if fam == AF_INET:
                var sa_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in
                ]()
                req_port = sockaddr_in_port(sa_ptr[])
            elif fam == AF_INET6:
                var sa6_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in6
                ]()
                req_port = sockaddr_in6_port(sa6_ptr[])
            else:
                raise IoError.NOT_SUPPORTED
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var vfd = sim[].virtual_tcp_bind(req_port, Int32(fam))
            var bound_port = sim[].virtual_tcp_local_port(vfd)
            var out_storage = sockaddr_storage()
            if fam == AF_INET6:
                var lo6 = Array[UInt8, 16](fill=UInt8(0))
                lo6[15] = UInt8(1)
                var bound_sa6 = make_sockaddr_in6(lo6, bound_port)
                Pointer(to=out_storage).unsafe_bitcast[
                    sockaddr_in6
                ]().unsafe_write(bound_sa6^)
                return (
                    vfd,
                    out_storage^,
                    UInt32(size_of[sockaddr_in6]()),
                )
            var bound_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), bound_port)
            Pointer(to=out_storage).unsafe_bitcast[sockaddr_in]().unsafe_write(
                bound_sa^
            )
            return (
                vfd,
                out_storage^,
                UInt32(size_of[sockaddr_in]()),
            )
        else:
            return _posix_tcp_bind(addr_storage, addr_len, reuse_port, backlog)

    @inline(.always)
    def io_tcp_connect(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
    ) raises IoError -> Int32:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var vfd = sim[].virtual_tcp_connect_addr(addr_storage)
            var addr_copy = addr_storage.copy()
            var raw_addr = (
                Pointer(to=addr_copy)
                .unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            self.io_connect(vfd, raw_addr, addr_len)
            deinit(addr_copy^)
            return vfd
        else:
            return _posix_tcp_connect(self, addr_storage, addr_len)

    @inline(.always)
    def io_tcp_connect_with(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int32:
        if stop_token.stop_requested():
            raise IoError.STOPPED
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var vfd = sim[].virtual_tcp_connect_addr(addr_storage)
            var addr_copy = addr_storage.copy()
            var raw_addr = (
                Pointer(to=addr_copy)
                .unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[False]()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            try:
                self.io_connect_with(
                    vfd, raw_addr, addr_len, timeout, stop_token
                )
            except err:
                deinit(addr_copy^)
                try:
                    self.io_close(vfd)
                except:
                    pass
                raise err
            deinit(addr_copy^)
            return vfd
        else:
            return _posix_tcp_connect_with(
                self, addr_storage, addr_len, timeout, stop_token
            )

    @inline(.always)
    def io_file_open(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Int32:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].virtual_file_open(path, flags)
        else:
            return _posix_file_open(path, flags, mode)

    def _io_blocking_nonfiber(
        mut self,
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int32:
        var fb = WaitNode()
        fb.header.reset(OpKind.TASK, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._proactor[].submit_blocking(
            hdr_ptr, work_fn, ctx, self._exec[]._wh
        )
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        return res

    def io_blocking(
        mut self,
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int32:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TASK, _fiber_io_op_cb, UInt32(0)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_blocking(
                hdr_ptr, work_fn, ctx, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return res
        return self._io_blocking_nonfiber(work_fn, ctx)

    def io_openat(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Int32:
        self._exec[]._ensure_pinned()
        var p = path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        var res: Int32
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TASK, _fiber_io_op_cb, UInt32(0)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_openat(
                hdr_ptr, cstr, Int32(flags), Int32(mode), self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            res = Int32(wn_ptr[].result)
        else:
            var fb = WaitNode()
            fb.header.reset(OpKind.TASK, _fiber_io_op_cb)
            fb.header.state = OpStateCode.SUBMITTED
            var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_openat(
                hdr_ptr, cstr, Int32(flags), Int32(mode), self._exec[]._wh
            )
            if not fb.is_done():
                self._exec[].run_until_done(wn_ptr)
            res = Int32(fb.result)
            deinit(fb^)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        deinit(p^)
        if res < 0:
            raise IoError(res)
        return res

    def io_statx(
        mut self, path: String, follow_symlinks: Bool = True
    ) raises IoError -> ProactorFileStat:
        self._exec[]._ensure_pinned()
        var p = path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var sbuf = ProactorStatBuf()
        var sbuf_ptr = Pointer(to=sbuf).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](sbuf_ptr)
        var res: Int32
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TASK, _fiber_io_op_cb, UInt32(0)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_statx(
                hdr_ptr, cstr, follow_symlinks, sbuf_ptr, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            res = Int32(wn_ptr[].result)
        else:
            var fb = WaitNode()
            fb.header.reset(OpKind.TASK, _fiber_io_op_cb)
            fb.header.state = OpStateCode.SUBMITTED
            var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_statx(
                hdr_ptr, cstr, follow_symlinks, sbuf_ptr, self._exec[]._wh
            )
            if not fb.is_done():
                self._exec[].run_until_done(wn_ptr)
            res = Int32(fb.result)
            deinit(fb^)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](sbuf_ptr)
        var out = sbuf.to_file_stat()
        deinit(sbuf^)
        deinit(p^)
        if res < 0:
            raise IoError(res)
        return out

    def io_mkdirat(mut self, path: String, mode: c_int = 0o755) raises IoError:
        self._exec[]._ensure_pinned()
        var p = path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        var res: Int32
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TASK, _fiber_io_op_cb, UInt32(0)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_mkdirat(
                hdr_ptr, cstr, Int32(mode), self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            res = Int32(wn_ptr[].result)
        else:
            var fb = WaitNode()
            fb.header.reset(OpKind.TASK, _fiber_io_op_cb)
            fb.header.state = OpStateCode.SUBMITTED
            var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_mkdirat(
                hdr_ptr, cstr, Int32(mode), self._exec[]._wh
            )
            if not fb.is_done():
                self._exec[].run_until_done(wn_ptr)
            res = Int32(fb.result)
            deinit(fb^)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        deinit(p^)
        if res < 0:
            raise IoError(res)

    def io_unlinkat(
        mut self, path: String, is_dir: Bool = False
    ) raises IoError:
        self._exec[]._ensure_pinned()
        var p = path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        var res: Int32
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TASK, _fiber_io_op_cb, UInt32(0)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_unlinkat(
                hdr_ptr, cstr, is_dir, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            res = Int32(wn_ptr[].result)
        else:
            var fb = WaitNode()
            fb.header.reset(OpKind.TASK, _fiber_io_op_cb)
            fb.header.state = OpStateCode.SUBMITTED
            var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_unlinkat(
                hdr_ptr, cstr, is_dir, self._exec[]._wh
            )
            if not fb.is_done():
                self._exec[].run_until_done(wn_ptr)
            res = Int32(fb.result)
            deinit(fb^)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        deinit(p^)
        if res < 0:
            raise IoError(res)

    def io_unlinkat(
        mut self, dirfd: Int32, rel_path: String, is_dir: Bool = False
    ) raises IoError:
        self._exec[]._ensure_pinned()
        var p = rel_path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        var res: Int32
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TASK, _fiber_io_op_cb, UInt32(0)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_unlinkat_dirfd(
                hdr_ptr, dirfd, cstr, is_dir, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            res = Int32(wn_ptr[].result)
        else:
            var fb = WaitNode()
            fb.header.reset(OpKind.TASK, _fiber_io_op_cb)
            fb.header.state = OpStateCode.SUBMITTED
            var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_unlinkat_dirfd(
                hdr_ptr, dirfd, cstr, is_dir, self._exec[]._wh
            )
            if not fb.is_done():
                self._exec[].run_until_done(wn_ptr)
            res = Int32(fb.result)
            deinit(fb^)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        deinit(p^)
        if res < 0:
            raise IoError(res)

    def io_renameat(mut self, src: String, dst: String) raises IoError:
        self._exec[]._ensure_pinned()
        var s = src + "\0"
        var d = dst + "\0"
        var scstr = (
            s.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var dcstr = (
            d.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](scstr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](dcstr)
        var res: Int32
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TASK, _fiber_io_op_cb, UInt32(0)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_renameat(
                hdr_ptr, scstr, dcstr, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            res = Int32(wn_ptr[].result)
        else:
            var fb = WaitNode()
            fb.header.reset(OpKind.TASK, _fiber_io_op_cb)
            fb.header.state = OpStateCode.SUBMITTED
            var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_renameat(
                hdr_ptr, scstr, dcstr, self._exec[]._wh
            )
            if not fb.is_done():
                self._exec[].run_until_done(wn_ptr)
            res = Int32(fb.result)
            deinit(fb^)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](scstr)
        deinit(s^)
        deinit(d^)
        if res < 0:
            raise IoError(res)

    def io_ftruncate(mut self, fd: Int32, size: Int64) raises IoError:
        self._exec[]._ensure_pinned()
        var res: Int32
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TASK, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_ftruncate(
                hdr_ptr, fd, size, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            res = Int32(wn_ptr[].result)
        else:
            var fb = WaitNode()
            fb.header.reset(OpKind.TASK, _fiber_io_op_cb)
            fb.header.state = OpStateCode.SUBMITTED
            var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_ftruncate(
                hdr_ptr, fd, size, self._exec[]._wh
            )
            if not fb.is_done():
                self._exec[].run_until_done(wn_ptr)
            res = Int32(fb.result)
            deinit(fb^)
        if res < 0:
            raise IoError(res)

    def io_read_dir(mut self, path: String) raises IoError -> List[String]:
        comptime if Self.P == SimProactor:
            return self._proactor.unsafe_bitcast[
                SimProactor
            ]()[].virtual_read_dir(path)
        else:
            var out = List[String]()
            var ctx = _TraitsReadDirCtx(
                path,
                Pointer(to=out).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            )
            var ctx_ptr = (
                Pointer(to=ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctx_ptr)
            _ = self.io_blocking(_traits_read_dir_cb, ctx_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctx_ptr)
            deinit(ctx^)
            return out^

    def io_recv_timeout(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        return self.async_op(
            _IoRecvTimeoutSender[Self.P](
                self._proactor, fd, buf, length, timeout_ns
            )
        )

    def io_accept_stoppable(
        mut self, listen_fd: Int32, stop_token: StopToken
    ) raises IoError -> Int32:
        self._exec[]._ensure_pinned()
        return self.async_op_stoppable(
            _IoAcceptSender[Self.P](self._proactor, listen_fd),
            stop_token,
        )

    def io_send_timeout(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        return self.async_op(
            _IoSendTimeoutSender[Self.P](
                self._proactor,
                fd,
                buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                length,
                timeout_ns,
            )
        )

    def io_send_stoppable(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        return self.async_op_stoppable(
            _IoSendSender[Self.P](
                self._proactor,
                fd,
                buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                length,
            ),
            stop_token,
        )

    def io_recv_stoppable(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        return self.async_op_stoppable(
            _IoRecvSender[Self.P](self._proactor, fd, buf, length),
            stop_token,
        )

    def io_wait_pid_stoppable(
        mut self, pid: Int32, stop_token: StopToken
    ) raises IoError:
        self._exec[]._ensure_pinned()
        _ = self.async_op_stoppable(
            _IoProcExitSender[Self.P](self._proactor, pid),
            stop_token,
        )

    def io_recv_buffered_timeout(
        mut self, fd: Int32, bgid: UInt16, timeout_ns: UInt64
    ) raises IoError -> BufLease:
        self._exec[]._ensure_pinned()
        return self.async_op(
            _IoRecvBufferedTimeoutSender[Self.P](
                self._proactor, fd, bgid, timeout_ns
            )
        )

    def io_recv_buffered_stoppable(
        mut self, fd: Int32, bgid: UInt16, stop_token: StopToken
    ) raises IoError -> BufLease:
        self._exec[]._ensure_pinned()
        return self.async_op_stoppable(
            _IoRecvBufferedSender[Self.P](self._proactor, fd, bgid),
            stop_token,
        )

    def io_recv_buffered_timeout_stoppable(
        mut self,
        fd: Int32,
        bgid: UInt16,
        timeout_ns: UInt64,
        stop_token: StopToken,
    ) raises IoError -> BufLease:
        self._exec[]._ensure_pinned()
        return self.async_op_stoppable(
            _IoRecvBufferedTimeoutSender[Self.P](
                self._proactor, fd, bgid, timeout_ns
            ),
            stop_token,
        )

    @inline(.always)
    def io_shutdown(mut self, fd: Int32, how: Int32) raises IoError:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            sim[].virtual_shutdown(fd, how)
        else:
            _posix_shutdown(fd, how)

    @inline(.always)
    def io_local_addr(
        mut self, fd: Int32
    ) raises IoError -> Tuple[sockaddr_storage, UInt32]:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].virtual_local_addr(fd)
        else:
            return _posix_local_addr(fd)

    @inline(.always)
    def io_peer_addr(
        mut self, fd: Int32
    ) raises IoError -> Tuple[sockaddr_storage, UInt32]:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].virtual_peer_addr(fd)
        else:
            return _posix_peer_addr(fd)

    @inline(.always)
    def io_udp_unbound(mut self) raises IoError -> Int32:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].virtual_udp_unbound()
        else:
            return _posix_udp_unbound()

    @inline(.always)
    def io_udp_bind(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        reuse_port: Bool = False,
    ) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
        comptime if Self.P == SimProactor:
            var fam = sockaddr_storage_family(addr_storage)
            var req_port: UInt16
            if fam == AF_INET:
                var sa_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in
                ]()
                req_port = sockaddr_in_port(sa_ptr[])
            elif fam == AF_INET6:
                var sa6_ptr = Pointer(to=addr_storage).unsafe_bitcast[
                    sockaddr_in6
                ]()
                req_port = sockaddr_in6_port(sa6_ptr[])
            else:
                raise IoError.NOT_SUPPORTED
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            var vfd = sim[].virtual_udp_bind(req_port, reuse_port, Int32(fam))
            var bound_port = sim[].virtual_udp_local_port(vfd)
            var out_storage = sockaddr_storage()
            if fam == AF_INET6:
                var lo6 = Array[UInt8, 16](fill=UInt8(0))
                lo6[15] = UInt8(1)
                var bound_sa6 = make_sockaddr_in6(lo6, bound_port)
                Pointer(to=out_storage).unsafe_bitcast[
                    sockaddr_in6
                ]().unsafe_write(bound_sa6^)
                return (
                    vfd,
                    out_storage^,
                    UInt32(size_of[sockaddr_in6]()),
                )
            var bound_sa = make_sockaddr_in_ipv4(UInt32(0x7F000001), bound_port)
            Pointer(to=out_storage).unsafe_bitcast[sockaddr_in]().unsafe_write(
                bound_sa^
            )
            return (
                vfd,
                out_storage^,
                UInt32(size_of[sockaddr_in]()),
            )
        else:
            return _posix_udp_bind(addr_storage, addr_len, reuse_port)

    @inline(.always)
    def io_is_simulated(self) -> Bool:
        return Self.P == SimProactor

    def io_sim_dns_lookup(
        mut self, host: String
    ) raises IoError -> Tuple[List[String], UInt16]:
        comptime if Self.P == SimProactor:
            var sim = self._proactor.unsafe_bitcast[SimProactor]()
            return sim[].lookup_dns_with_port(host)
        else:
            raise IoError.NOT_SUPPORTED

    def io_recv_from(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.RECV_FROM, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](msg)
            self._proactor[].submit_recv_from(
                hdr_ptr, fd, msg, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](msg)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return Int(res)
        var fb = WaitNode()
        fb.header.reset(OpKind.RECV_FROM, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._proactor[].submit_recv_from(hdr_ptr, fd, msg, self._exec[]._wh)
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_send_to(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.SEND_TO, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](msg)
            self._proactor[].submit_send_to(hdr_ptr, fd, msg, self._exec[]._wh)
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](msg)
            var res = Int32(wn_ptr[].result)
            if res < 0:
                raise IoError(res)
            return Int(res)
        var fb = WaitNode()
        fb.header.reset(OpKind.SEND_TO, _fiber_io_op_cb)
        fb.header.state = OpStateCode.SUBMITTED
        var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._proactor[].submit_send_to(hdr_ptr, fd, msg, self._exec[]._wh)
        if not fb.is_done():
            self._exec[].run_until_done(wn_ptr)
        var res = Int32(fb.result)
        deinit(fb^)
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_recv_from_timeout(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        return self.async_op(
            _IoRecvFromTimeoutSender[Self.P](
                self._proactor, fd, msg, timeout_ns
            )
        )

    def io_recv_from_stoppable(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        stop_token: StopToken,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        return self.async_op_stoppable(
            _IoRecvFromSender[Self.P](self._proactor, fd, msg),
            stop_token,
        )

    @inline(.always)
    def io_shard_id(self) -> Int:
        return Int(self._exec[]._wh.shard_id)

    @inline(.always)
    def io_now_ns(mut self) -> UInt64:
        comptime if Self.P == SimProactor:
            return self._proactor.unsafe_bitcast[SimProactor]()[].virtual_now_ns
        else:
            return self._exec[].clock.now_ns()

    @inline(.always)
    def io_wall_now_ns(mut self) -> UInt64:
        return self._proactor[].proactor_wall_now_ns()

    def io_fill_random(mut self, buf: Span[mut=True, UInt8, _]) raises IoError:
        self._proactor[].fill_random(buf)

    def io_try_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        var rc = self._proactor[].try_recv(fd, buf, length)
        if rc < 0:
            raise IoError(rc)
        return Int(rc)

    def io_poll_readable(
        mut self,
        fd: Int32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._exec[]._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            var s = WithTimeout(
                _IoPollFdSender[Self.P](self._proactor, fd, POLLIN), dur
            )
            if stop_token.stop_possible():
                _ = self.async_op_stoppable(s^, stop_token)
            else:
                _ = self.async_op(s^)
            return
        var s = _IoPollFdSender[Self.P](self._proactor, fd, POLLIN)
        if stop_token.stop_possible():
            _ = self.async_op_stoppable(s^, stop_token)
        else:
            _ = self.async_op(s^)

    def io_poll_writable(
        mut self,
        fd: Int32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._exec[]._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            var s = WithTimeout(
                _IoPollFdSender[Self.P](self._proactor, fd, POLLOUT), dur
            )
            if stop_token.stop_possible():
                _ = self.async_op_stoppable(s^, stop_token)
            else:
                _ = self.async_op(s^)
            return
        var s = _IoPollFdSender[Self.P](self._proactor, fd, POLLOUT)
        if stop_token.stop_possible():
            _ = self.async_op_stoppable(s^, stop_token)
        else:
            _ = self.async_op(s^)

    def io_recv_with(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            var s = WithTimeout(
                _IoRecvSender[Self.P](self._proactor, fd, buf, length), dur
            )
            if stop_token.stop_possible():
                return self.async_op_stoppable(s^, stop_token)
            return self.async_op(s^)
        if stop_token.stop_possible():
            return self.io_recv_stoppable(fd, buf, length, stop_token)
        return self.io_recv(fd, buf, length)

    def io_send_with(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            var raw_buf = buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            var s = WithTimeout(
                _IoSendSender[Self.P](self._proactor, fd, raw_buf, length), dur
            )
            if stop_token.stop_possible():
                return self.async_op_stoppable(s^, stop_token)
            return self.async_op(s^)
        if stop_token.stop_possible():
            return self.io_send_stoppable(fd, buf, length, stop_token)
        return self.io_send(fd, buf, length)

    def io_writev_with(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if case .some(dur) = timeout:
            var s = WithTimeout(
                _IoWritevSender[Self.P](self._proactor, fd, iov, iovcnt), dur
            )
            if stop_token.stop_possible():
                return self.async_op_stoppable(s^, stop_token)
            return self.async_op(s^)
        if stop_token.stop_possible():
            return self.async_op_stoppable(
                _IoWritevSender[Self.P](self._proactor, fd, iov, iovcnt),
                stop_token,
            )
        return self.io_writev(fd, iov, iovcnt)

    def io_connect_with(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._exec[]._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        var raw_addr = addr_ptr.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        if case .some(dur) = timeout:
            var s = WithTimeout(
                _IoConnectSender[Self.P](
                    self._proactor, fd, raw_addr, addr_len
                ),
                dur,
            )
            if stop_token.stop_possible():
                _ = self.async_op_stoppable(s^, stop_token)
            else:
                _ = self.async_op(s^)
            return
        if stop_token.stop_possible():
            _ = self.async_op_stoppable(
                _IoConnectSender[Self.P](
                    self._proactor, fd, raw_addr, addr_len
                ),
                stop_token,
            )
            return
        self.io_connect(fd, addr_ptr, addr_len)

    def io_sleep_with(
        mut self,
        duration: Duration,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._exec[]._ensure_pinned()
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if stop_token.stop_possible():
            _ = self.async_op_stoppable(
                SleepSender(duration.as_ns()), stop_token
            )
            return
        self.io_sleep_ns(duration.as_ns())

    def io_openat(
        mut self,
        dirfd: Int32,
        rel_path: String,
        flags: c_int,
        mode: c_int = 0o644,
    ) raises IoError -> Int32:
        self._exec[]._ensure_pinned()
        var p = rel_path + "\0"
        var cstr = (
            p.as_bytes()
            .unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        var res: Int32
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TASK, _fiber_io_op_cb, UInt32(0)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_openat_dirfd(
                hdr_ptr,
                dirfd,
                cstr,
                Int32(flags),
                Int32(mode),
                self._exec[]._wh,
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            res = Int32(wn_ptr[].result)
        else:
            var fb = WaitNode()
            fb.header.reset(OpKind.TASK, _fiber_io_op_cb)
            fb.header.state = OpStateCode.SUBMITTED
            var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_openat_dirfd(
                hdr_ptr,
                dirfd,
                cstr,
                Int32(flags),
                Int32(mode),
                self._exec[]._wh,
            )
            if not fb.is_done():
                self._exec[].run_until_done(wn_ptr)
            res = Int32(fb.result)
            deinit(fb^)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](cstr)
        deinit(p^)
        if res < 0:
            raise IoError(res)
        return res

    def io_fstat(mut self, fd: Int32) raises IoError -> ProactorFileStat:
        self._exec[]._ensure_pinned()
        var sbuf = ProactorStatBuf()
        var sbuf_ptr = Pointer(to=sbuf).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](sbuf_ptr)
        var res: Int32
        if case .some(f) = self._fiber:
            var wn_ptr = Self._prep_fiber_wait_node(
                f, OpKind.TASK, _fiber_io_op_cb, Self._fd_wait_tag(fd)
            )
            var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_fstat(
                hdr_ptr, fd, sbuf_ptr, self._exec[]._wh
            )
            if not wn_ptr[].is_done():
                fiber_suspend(f, wn_ptr)
            res = Int32(wn_ptr[].result)
        else:
            var fb = WaitNode()
            fb.header.reset(OpKind.TASK, _fiber_io_op_cb)
            fb.header.state = OpStateCode.SUBMITTED
            var wn_ptr = Pointer(to=fb).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var hdr_ptr = Pointer(to=fb.header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._proactor[].submit_fstat(
                hdr_ptr, fd, sbuf_ptr, self._exec[]._wh
            )
            if not fb.is_done():
                self._exec[].run_until_done(wn_ptr)
            res = Int32(fb.result)
            deinit(fb^)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](sbuf_ptr)
        var out = sbuf.to_file_stat()
        deinit(sbuf^)
        if res < 0:
            raise IoError(res)
        return out

    def io_canonicalize(mut self, path: String) raises IoError -> String:
        comptime if Self.P == SimProactor:
            return self._proactor.unsafe_bitcast[
                SimProactor
            ]()[].canonicalize_sim_path(path)
        else:
            var ctx = _TraitsCanonicalizeCtx(path)
            var ctx_ptr = (
                Pointer(to=ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctx_ptr)
            _ = self.io_blocking(_traits_canonicalize_cb, ctx_ptr)
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](ctx_ptr)
            var out = String(
                StringSpan(
                    unsafe_from_utf8=Span[UInt8, ImmUnsafeUntrackedOrigin](
                        unsafe_ptr=ctx.out_buf.unsafe_ptr()
                        .unsafe_mut_cast[False]()
                        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                        length=ctx.out_len,
                    )
                )
            )
            deinit(ctx^)
            return out^

    # ===-------------------------------------------------------------------===#
    # Gap 1.1: Zero-Alloc Fiber Offload (`spawn_blocking` & `async_compute`)
    # ===-------------------------------------------------------------------===#

    @inline(.never)
    def last_offload_error(self) -> Optional[String]:
        """Returns a copy of the last offload exception message on this shard/executor.
        """
        if case .some(sp) = self._exec[]._shard_ptr:
            return sp.unsafe_bitcast[CoreShard[Self.P]]()[].last_offload_error()
        if case .some(ref s) = self._exec[]._last_offload_err:
            return Optional(s.copy())
        return None

    @inline(.never)
    def take_last_offload_error(mut self) -> Optional[String]:
        """Takes and clears the last offload exception message on this shard/executor.
        """
        if case .some(sp) = self._exec[]._shard_ptr:
            return sp.unsafe_bitcast[
                CoreShard[Self.P]
            ]()[].take_last_offload_error()
        var out: Optional[String] = None
        if case .some(ref s) = self._exec[]._last_offload_err:
            out = Optional(s.copy())
        self._exec[]._last_offload_err = None
        return out^

    def spawn_blocking[
        R: Movable & Deinitable,
        F: def() raises -> R,
    ](mut self, var func: F) raises IoError -> R:
        """Offloads a raising blocking closure onto the parked blocking/E-core pool
        without stalling the reactor shard (zero-alloc fiber suspension, Gap 1.1).

        If `func` raises an `Error`, raises `IoError.IO` and preserves the
        exception message in `self.take_last_offload_error()`.
        """
        self._exec[]._ensure_pinned()
        if case .some(sp) = self._exec[]._shard_ptr:
            var shard_ptr = sp.unsafe_bitcast[CoreShard[Self.P]]()
            return self.async_op(
                SpawnBlockingSender[Self.P, R, F](func^, shard_ptr)
            )
        try:
            return func()
        except err:
            self._exec[]._last_offload_err = Optional(String(err))
            raise IoError.IO

    def spawn_blocking[
        R: Movable & Deinitable,
        F: def() -> R,
    ](mut self, var func: F) raises IoError -> R:
        """Offloads a non-raising blocking closure onto the parked blocking/E-core pool
        without stalling the reactor shard (zero-alloc fiber suspension, Gap 1.1).
        """
        self._exec[]._ensure_pinned()
        if case .some(sp) = self._exec[]._shard_ptr:
            var shard_ptr = sp.unsafe_bitcast[CoreShard[Self.P]]()
            return self.async_op(
                SpawnBlockingPureSender[Self.P, R, F](func^, shard_ptr)
            )
        return func()

    def spawn_blocking_stoppable[
        R: Movable & Deinitable,
        F: def(StopToken) raises -> R,
    ](mut self, var func: F, stop_token: StopToken) raises IoError -> R:
        """Offloads `func(stop_token)` onto the parked blocking/E-core pool with
        cooperative `StopToken` forwarding (never shadows teardown stop, Gap 1.1).
        """
        self._exec[]._ensure_pinned()
        if case .some(sp) = self._exec[]._shard_ptr:
            var shard_ptr = sp.unsafe_bitcast[CoreShard[Self.P]]()
            return self.async_op_stoppable(
                SpawnBlockingStoppableSender[Self.P, R, F](
                    func^, shard_ptr[], stop_token
                ),
                stop_token,
            )
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return func(stop_token)
        except err:
            if stop_token.stop_requested():
                raise IoError.STOPPED
            self._exec[]._last_offload_err = Optional(String(err))
            raise IoError.IO

    def spawn_blocking_stoppable[
        R: Movable & Deinitable,
        F: def() raises -> R,
    ](mut self, var func: F, stop_token: StopToken) raises IoError -> R:
        """Offloads a raising blocking closure with cooperative `StopToken` cancellation.
        """
        self._exec[]._ensure_pinned()
        if case .some(sp) = self._exec[]._shard_ptr:
            var shard_ptr = sp.unsafe_bitcast[CoreShard[Self.P]]()
            return self.async_op_stoppable(
                SpawnBlockingSender[Self.P, R, F](func^, shard_ptr),
                stop_token,
            )
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return func()
        except err:
            self._exec[]._last_offload_err = Optional(String(err))
            raise IoError.IO

    def async_compute[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) raises -> R,
    ](mut self, var func: F) raises IoError -> R:
        """Offloads a raising CPU-bound `ComputeCtx` closure onto the work-stealing
        P-core compute queue without stalling the reactor shard (Gap 1.1).
        """
        self._exec[]._ensure_pinned()
        if case .some(sp) = self._exec[]._shard_ptr:
            var shard_ptr = sp.unsafe_bitcast[CoreShard[Self.P]]()
            return self.async_op(
                AsyncComputeSender[Self.P, R, F](func^, shard_ptr)
            )
        raise IoError.NOT_SUPPORTED

    def async_compute[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) -> R,
    ](mut self, var func: F) raises IoError -> R:
        """Offloads a non-raising CPU-bound `ComputeCtx` closure onto the work-stealing
        P-core compute queue without stalling the reactor shard (Gap 1.1).
        """
        self._exec[]._ensure_pinned()
        if case .some(sp) = self._exec[]._shard_ptr:
            var shard_ptr = sp.unsafe_bitcast[CoreShard[Self.P]]()
            return self.async_op(
                AsyncComputePureSender[Self.P, R, F](func^, shard_ptr)
            )
        raise IoError.NOT_SUPPORTED

    def async_compute_stoppable[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) raises -> R,
    ](mut self, var func: F, stop_token: StopToken) raises IoError -> R:
        """Offloads a raising `ComputeCtx` closure with cooperative `StopToken` cancellation.
        """
        self._exec[]._ensure_pinned()
        if case .some(sp) = self._exec[]._shard_ptr:
            var shard_ptr = sp.unsafe_bitcast[CoreShard[Self.P]]()
            return self.async_op_stoppable(
                AsyncComputeSender[Self.P, R, F](func^, shard_ptr),
                stop_token,
            )
        raise IoError.NOT_SUPPORTED
