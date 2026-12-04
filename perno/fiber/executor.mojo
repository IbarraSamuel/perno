"""Layer 1 stackful `Fiber`, `FiberExecutor[P]`, `FiberIo[P]`, `spawn_fiber`, and `fiber_suspend`.

Bridges Layer 1 stackful fibers onto Layer 0 `IntrusiveOpHeader` (offset-0 ABI
overlay on `Fiber`) and `WaitNode` (`SuspensionHook`), with zero ambient TLS (`LD-5`).
"""

from std.collections import Array
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
)
from std.sys import align_of, inlined_assembly, size_of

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
from perno.core.trampoline import dispatch_deferred, run_or_defer
from perno.core.waker import WaitNode
from perno.fiber.context import (
    FiberContext,
    init_context,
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
    _WaitOpReceiver,
    _WaitOpState,
    take_proactor_lease_or_raise,
)
from perno.mem.clock import CalibratedClock
from perno.mem.wheel import TimingWheel
from perno.proactor.traits import Proactor
from perno.sched.worker import COOP_BUDGET, LIFO_STREAK_CAP, CoreShard
from perno.sys.linux_uring import IORING_CQE_F_MORE, IORING_CQE_F_NOTIF


comptime FIBER_READY: UInt8 = 0
comptime FIBER_RUNNING: UInt8 = 1
comptime FIBER_SUSPENDED: UInt8 = 2
comptime FIBER_DONE: UInt8 = 3


# ===-----------------------------------------------------------------------===#
# `Fiber` Control Block (Offset-0 `IntrusiveOpHeader` ABI Overlay)
# ===-----------------------------------------------------------------------===#


def _fiber_resume_header_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """`IntrusiveOpHeader.complete_fn` resuming a `Fiber` via offset-0 cast."""
    var fiber_ptr = hdr_ptr.unsafe_bitcast[Fiber]()
    var dispatch = fiber_ptr[].resume_dispatch_fn
    dispatch(fiber_ptr, worker)


def _fiber_wait_resume_cb(
    node_ptr: MutPointer[WaitNode, MutUntrackedOrigin],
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
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var wn_ptr = hdr_ptr.unsafe_bitcast[WaitNode]()
    wn_ptr[].notify_done(worker, Int64(0), Int32(0))


struct Fiber(not Movable):
    """Pinned Layer 1 stackful fiber embedded at the top of its `VirtualStack`
    with an offset-0 `IntrusiveOpHeader` ABI overlay (0 heap allocations).
    """

    var resume_header: IntrusiveOpHeader
    var ctx: FiberContext
    var caller_ctx: FiberContext
    var stack: MutPointer[VirtualStack, MutUntrackedOrigin]
    var pool: MutPointer[StackPool, MutUntrackedOrigin]
    var proactor_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var exec_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var worker_ptr: Optional[MutPointer[WorkerHandle, MutUntrackedOrigin]]
    var live_prev: Optional[MutPointer[Fiber, MutUntrackedOrigin]]
    var live_next: Optional[MutPointer[Fiber, MutUntrackedOrigin]]
    var state: UInt8
    var user_entry: MutOpaquePointer[MutUntrackedOrigin]
    var user_arg: MutOpaquePointer[MutUntrackedOrigin]
    var done_node: Optional[MutPointer[WaitNode, MutUntrackedOrigin]]
    var io_storage: Array[UInt64, 3]
    var io_wait: WaitNode
    var io_timer: TimerNode
    var resume_dispatch_fn: def(
        MutPointer[Fiber, MutUntrackedOrigin], mut WorkerHandle
    ) thin -> None
    var on_finish_fn: def(
        MutOpaquePointer[MutUntrackedOrigin],
        MutPointer[Fiber, MutUntrackedOrigin],
    ) thin -> None

    def __init__(
        out self,
        stack: MutPointer[VirtualStack, MutUntrackedOrigin],
        pool: MutPointer[StackPool, MutUntrackedOrigin],
        proactor_ptr: MutOpaquePointer[MutUntrackedOrigin],
        exec_ptr: MutOpaquePointer[MutUntrackedOrigin],
        user_entry: MutOpaquePointer[MutUntrackedOrigin],
        user_arg: MutOpaquePointer[MutUntrackedOrigin],
        done_node: Optional[MutPointer[WaitNode, MutUntrackedOrigin]],
        resume_dispatch_fn: def(
            MutPointer[Fiber, MutUntrackedOrigin], mut WorkerHandle
        ) thin -> None,
        on_finish_fn: def(
            MutOpaquePointer[MutUntrackedOrigin],
            MutPointer[Fiber, MutUntrackedOrigin],
        ) thin -> None,
    ):
        self.resume_header = IntrusiveOpHeader(
            OpKind.TASK, _fiber_resume_header_cb
        )
        self.ctx = FiberContext()
        self.caller_ctx = FiberContext()
        self.stack = stack
        self.pool = pool
        self.proactor_ptr = proactor_ptr
        self.exec_ptr = exec_ptr
        self.worker_ptr = None
        self.live_prev = None
        self.live_next = None
        self.state = FIBER_READY
        self.user_entry = user_entry
        self.user_arg = user_arg
        self.done_node = done_node
        self.io_storage = Array[UInt64, 3](fill=UInt64(0))
        self.io_wait = WaitNode()
        self.io_timer = TimerNode()
        self.resume_dispatch_fn = resume_dispatch_fn
        self.on_finish_fn = on_finish_fn

    @inline(.always)
    def header_ptr(
        mut self,
    ) -> MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]:
        return Pointer(to=self.resume_header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()


def fiber_suspend(
    fiber: MutPointer[Fiber, MutUntrackedOrigin],
    wait_node: MutPointer[WaitNode, MutUntrackedOrigin],
):
    """Suspends `fiber` until `wait_node` completes (0 switches if already done!).
    """
    if wait_node[].is_done():
        return
    fiber[].state = FIBER_SUSPENDED
    switch_context(
        Pointer(to=fiber[].ctx),
        Pointer(to=fiber[].caller_ctx),
    )


# ===-----------------------------------------------------------------------===#
# `FiberExecutor[P: Proactor]` Standalone & CoreShard-Backed Driver
# ===-----------------------------------------------------------------------===#


comptime _ErasedFiberExecutor[P: Proactor] = FiberExecutor[
    P, MutUntrackedOrigin
]


def _exec_push_lifo[
    P: Proactor
](
    exec_opaque: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    if case .some(prev) = ex[]._lifo_slot:
        ex[]._fifo_queue.push_back(prev)
    ex[]._lifo_slot = Optional(op)


def _exec_push_fifo[
    P: Proactor
](
    exec_opaque: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    ex[]._fifo_queue.push_back(op)


def _exec_sched_timer[
    P: Proactor
](
    exec_opaque: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
    delay_ns: UInt64,
):
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    if case .some(hdr) = node[].header:
        ex[]._now_ns = ex[].clock.now_ns()
        ex[].wheel.insert(node, hdr, delay_ns, ex[]._now_ns)


def _exec_cancel_timer[
    P: Proactor
](
    exec_opaque: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
):
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    ex[].wheel.cancel(node)


def _exec_shard_tick[
    P: Proactor
](shard_opaque: MutOpaquePointer[MutUntrackedOrigin]) -> Int:
    return shard_opaque.unsafe_bitcast[CoreShard[P]]()[].run_one_tick()


def _exec_shard_drain_ready[
    P: Proactor
](shard_opaque: MutOpaquePointer[MutUntrackedOrigin]) -> Int:
    """Drains `CoreShard[P]` ready queues, inboxes, timers, and SQ without
    issuing a redundant non-blocking `harvest_completions` syscall.
    """
    var s = shard_opaque.unsafe_bitcast[CoreShard[P]]()
    s[]._refresh_wh()
    var wh_ptr = Pointer(to=s[]._wh).unsafe_origin_cast[MutUntrackedOrigin]()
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
        s[].now_ns = s[].cal_clock.now_ns()
        dispatched += s[].wheel.advance(s[].now_ns, wh_ptr[])
    _ = s[].quarantine.reap()
    _ = s[].slab.reclaim_remote_frees()
    if s[].proactor_ref().should_flush_sq():
        _ = s[].proactor_ref().flush_sq()
    return dispatched


def _exec_shard_has_work[
    P: Proactor
](shard_opaque: MutOpaquePointer[MutUntrackedOrigin]) -> Bool:
    return shard_opaque.unsafe_bitcast[CoreShard[P]]()[]._has_runnable_work()


def _exec_shard_next_deadline[
    P: Proactor
](shard_opaque: MutOpaquePointer[MutUntrackedOrigin]) -> Optional[UInt64]:
    var s = shard_opaque.unsafe_bitcast[CoreShard[P]]()
    if s[].wheel.active_count() == 0:
        return None
    s[].now_ns = s[].cal_clock.now_ns()
    return s[].wheel.next_deadline_ns(s[].now_ns)


def _exec_shard_purge_header[
    P: Proactor
](
    shard_opaque: MutOpaquePointer[MutUntrackedOrigin],
    target_hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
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
](raw_fiber: MutOpaquePointer[MutUntrackedOrigin]):
    var f = raw_fiber.unsafe_bitcast[Fiber]()
    var ex = f[].exec_ptr.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    var proactor = f[].proactor_ptr.unsafe_bitcast[P]()
    comptime assert size_of[FiberIo[P]]() <= 24
    var io_ptr = Pointer(to=f[].io_storage).unsafe_bitcast[FiberIo[P]]()

    def _mk_io() {imm f, imm proactor, imm ex} -> FiberIo[P]:
        return FiberIo[P](f, proactor, ex)

    io_ptr.unsafe_write(init_with=_mk_io)
    var io_opaque = io_ptr.unsafe_bitcast[NoneType]().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var entry_ptr = Pointer(to=f[].user_entry).unsafe_bitcast[IoSpawnEntryFn]()
    var entry = entry_ptr[]
    entry(io_opaque, f[].user_arg)
    io_ptr.unsafe_deinit_pointee()

    f[].state = FIBER_DONE
    if case .some(dn) = f[].done_node:
        if case .some(wp) = f[].worker_ptr:
            dn[].notify_done(wp[], Int64(0), Int32(0))
        else:
            dn[].notify_done(ex[]._wh, Int64(0), Int32(0))

    switch_context(
        Pointer(to=f[].ctx),
        Pointer(to=f[].caller_ctx),
    )


def _fiber_resume_dispatch_p[
    P: Proactor
](f: MutPointer[Fiber, MutUntrackedOrigin], mut worker: WorkerHandle,):
    if f[].state == FIBER_DONE:
        return
    f[].worker_ptr = Pointer(to=worker).unsafe_origin_cast[MutUntrackedOrigin]()
    f[].state = FIBER_RUNNING
    switch_context(
        Pointer(to=f[].caller_ctx),
        Pointer(to=f[].ctx),
    )
    if f[].state == FIBER_DONE:
        var pool_ptr = f[].pool
        var stack_ptr = f[].stack
        var on_finish = f[].on_finish_fn
        var exec_ptr = f[].exec_ptr
        # `f` lives at the top of `stack_ptr`: unlink and deinit BEFORE releasing
        # `stack_ptr` back to `pool_ptr` (which may madvise or munmap it).
        on_finish(exec_ptr, f)
        f.unsafe_deinit_pointee()
        pool_ptr[].release(stack_ptr)


def _fiber_on_finish_p[
    P: Proactor
](
    exec_opaque: MutOpaquePointer[MutUntrackedOrigin],
    f: MutPointer[Fiber, MutUntrackedOrigin],
):
    var ex = exec_opaque.unsafe_bitcast[_ErasedFiberExecutor[P]]()
    if case .some(prev_f) = f[].live_prev:
        prev_f[].live_next = f[].live_next
    else:
        ex[]._live_head = f[].live_next
    if case .some(next_f) = f[].live_next:
        next_f[].live_prev = f[].live_prev
    f[].live_prev = None
    f[].live_next = None
    if ex[].active_fibers > 0:
        ex[].active_fibers -= 1


def spawn_fiber[
    P: Proactor, origin: MutOrigin
](
    mut exec: FiberExecutor[P, origin],
    entry: IoSpawnEntryFn,
    arg: MutOpaquePointer[MutUntrackedOrigin],
    done_node: Optional[MutPointer[WaitNode, MutUntrackedOrigin]] = None,
    usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
) raises -> MutPointer[Fiber, MutUntrackedOrigin]:
    """Allocates a guard-protected stack with an embedded `Fiber` CB and enqueues it.
    """
    return exec.spawn_fiber(entry, arg, done_node, usable_stack_bytes)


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
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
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
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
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
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var bp = arg.unsafe_bitcast[_RunBoxRetPure[P, R, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[P]]()
    if bp[].has_func:
        bp[].has_func = False
        var fn_val = bp[].func.unsafe_ptr().unsafe_take_pointee()
        var r = fn_val(io_ptr[])
        bp[].result.unsafe_ptr().unsafe_write(r^)
        bp[].has_result = True


struct FiberExecutor[P: Proactor, origin: MutOrigin](Deinitable, not Movable):
    """Per-shard stackful fiber executor bridging `StackPool` onto `Proactor` / `CoreShard`.

    Origin-tracked via `origin: MutOrigin` bound to the borrowed `CoreShard[P]` or
    `P` so Mojo's ASAP lifetime analysis guarantees the underlying proactor/shard
    outlives the executor at zero runtime cost.
    """

    var proactor: MutPointer[Self.P, Self.origin]
    var pool: StackPool
    var clock: CalibratedClock
    var _now_ns: UInt64
    var wheel: TimingWheel
    var _wh: WorkerHandle
    var _lifo_slot: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var _fifo_queue: IntrusiveOpQueue
    var _shard_ptr: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var _shard_tick_fn: Optional[
        def(MutOpaquePointer[MutUntrackedOrigin]) thin -> Int
    ]
    var _shard_drain_fn: Optional[
        def(MutOpaquePointer[MutUntrackedOrigin]) thin -> Int
    ]
    var _shard_has_work_fn: Optional[
        def(MutOpaquePointer[MutUntrackedOrigin]) thin -> Bool
    ]
    var _shard_deadline_fn: Optional[
        def(MutOpaquePointer[MutUntrackedOrigin]) thin -> Optional[UInt64]
    ]
    var _shard_purge_fn: Optional[
        def(
            MutOpaquePointer[MutUntrackedOrigin],
            MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        ) thin -> None
    ]
    var _live_head: Optional[MutPointer[Fiber, MutUntrackedOrigin]]
    var active_fibers: Int
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

    def __init__(
        out self,
        ref[Self.origin] proactor: Self.P,
        max_cached_stacks: Int = 64,
        warm_stack_watermark: Int = DEFAULT_WARM_STACK_WATERMARK,
    ):
        self.proactor = Pointer(to=proactor)
        self.pool = StackPool(max_cached_stacks, warm_stack_watermark)
        self.clock = CalibratedClock()
        self._now_ns = self.clock.now_ns()
        self.wheel = TimingWheel(self._now_ns)
        self._wh = WorkerHandle.standalone(
            MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=8),
            UInt16(0),
        )
        self._lifo_slot = None
        self._fifo_queue = IntrusiveOpQueue()
        self._shard_ptr = None
        self._shard_tick_fn = None
        self._shard_drain_fn = None
        self._shard_has_work_fn = None
        self._shard_deadline_fn = None
        self._shard_purge_fn = None
        self._live_head = None
        self.active_fibers = 0
        self._pin = None

    def __init__(
        out self,
        ref[Self.origin] shard: CoreShard[Self.P],
        max_cached_stacks: Int = 64,
        warm_stack_watermark: Int = DEFAULT_WARM_STACK_WATERMARK,
    ):
        self.proactor = shard.proactor_ptr().unsafe_origin_cast[Self.origin]()
        self.pool = StackPool(max_cached_stacks, warm_stack_watermark)
        self.clock = CalibratedClock()
        self._now_ns = shard.now_ns
        self.wheel = TimingWheel(self._now_ns)
        self._wh = shard.worker_handle()
        self._lifo_slot = None
        self._fifo_queue = IntrusiveOpQueue()
        self._shard_ptr = (
            Pointer(to=shard)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self._shard_tick_fn = _exec_shard_tick[Self.P]
        self._shard_drain_fn = _exec_shard_drain_ready[Self.P]
        self._shard_has_work_fn = _exec_shard_has_work[Self.P]
        self._shard_deadline_fn = _exec_shard_next_deadline[Self.P]
        self._shard_purge_fn = _exec_shard_purge_header[Self.P]
        self._live_head = None
        self.active_fibers = 0
        self._pin = None

    @inline(.always)
    def _ensure_pinned(mut self):
        comptime assert (
            size_of[Self]() == size_of[_ErasedFiberExecutor[Self.P]]()
        )
        if not Bool(self._pin):
            self._pin = (
                Pointer(to=self)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            if not Bool(self._shard_ptr):
                self._wh = WorkerHandle(
                    shard_ptr=Pointer(to=self)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin](),
                    now_ns_ptr=Pointer(to=self._now_ns).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                    shard_id=UInt16(0),
                    inline_depth=UInt8(0),
                    in_block_on=False,
                    push_lifo_fn=_exec_push_lifo[Self.P],
                    push_fifo_fn=_exec_push_fifo[Self.P],
                    schedule_timer_fn=_exec_sched_timer[Self.P],
                    cancel_timer_fn=_exec_cancel_timer[Self.P],
                )

    def ensure_sigaltstack_installed(
        mut self,
    ) raises __accesses(none Self.origin):
        self.pool.ensure_sigaltstack_installed()

    def spawn_fiber(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUntrackedOrigin],
        done_node: Optional[MutPointer[WaitNode, MutUntrackedOrigin]] = None,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises -> MutPointer[Fiber, MutUntrackedOrigin]:
        self._ensure_pinned()
        var stack_ptr = self.pool.acquire(usable_stack_bytes)
        var raw_top = stack_ptr[].stack_top()
        comptime cb_align = align_of[Fiber]() if align_of[Fiber]() >= 16 else 16
        comptime align_mask = ~UInt(cb_align - 1)
        var cb_addr = (raw_top - UInt(size_of[Fiber]())) & align_mask
        var fp = MutPointer[Fiber, MutUntrackedOrigin](
            unsafe_from_address=Int(cb_addr)
        )
        var pool_ptr = Pointer(to=self.pool).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var proactor_opaque = self.proactor.unsafe_origin_cast[
            MutUntrackedOrigin
        ]().unsafe_bitcast[NoneType]()
        var exec_opaque = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var entry_val = entry
        var entry_opaque = Pointer(to=entry_val).unsafe_bitcast[
            MutOpaquePointer[MutUntrackedOrigin]
        ]()[]
        _ = entry_val

        def _mk_fiber() {
            imm stack_ptr,
            imm pool_ptr,
            imm proactor_opaque,
            imm exec_opaque,
            imm entry_opaque,
            imm arg,
            imm done_node,
        } -> Fiber:
            return Fiber(
                stack_ptr,
                pool_ptr,
                proactor_opaque,
                exec_opaque,
                entry_opaque,
                arg,
                done_node,
                _fiber_resume_dispatch_p[Self.P],
                _fiber_on_finish_p[Self.P],
            )

        fp.unsafe_write(init_with=_mk_fiber)
        fp[].worker_ptr = Pointer(to=self._wh).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        fp[].live_prev = None
        fp[].live_next = self._live_head
        if case .some(old_head) = self._live_head:
            old_head[].live_prev = Optional(fp)
        self._live_head = Optional(fp)

        var fiber_stack_top = cb_addr & ~UInt(15)
        init_context(
            fp[].ctx,
            fiber_stack_top,
            _fiber_trampoline_p[Self.P],
            fp.unsafe_bitcast[NoneType](),
        )
        self.active_fibers += 1
        self._wh.push_fifo(fp[].header_ptr())
        return fp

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
                    return drain_fn(sp)
            if case .some(tick_fn) = self._shard_tick_fn:
                return tick_fn(sp)

        var work = 0
        if self._has_local_ready():
            work += self._drain_standalone_ready()
        else:
            work += self.proactor[].harvest_completions(256, self._wh)
            if self._has_local_ready():
                work += self._drain_standalone_ready()
        if self.wheel.active_count() > 0:
            self._now_ns = self.clock.now_ns()
            work += self.wheel.advance(self._now_ns, self._wh)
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
        if self.wheel.active_count() == 0:
            return None
        self._now_ns = self.clock.now_ns()
        return self.wheel.next_deadline_ns(self._now_ns)

    def run_until_idle(mut self):
        self._ensure_pinned()
        if case .some(var sp) = self._shard_ptr:
            while self.active_fibers > 0 or self._has_local_ready():
                if case .some(drain_fn) = self._shard_drain_fn:
                    _ = drain_fn(sp)
                if self.active_fibers == 0 and not self._has_local_ready():
                    break
                if not self._has_local_ready():
                    var dl = self._next_timer_deadline()
                    _ = self.proactor[].poll_and_wait(dl, self._wh)
            return

        while self.active_fibers > 0 or self._has_local_ready():
            if self._has_local_ready():
                _ = self._drain_standalone_ready()
                if self.active_fibers == 0 and not self._has_local_ready():
                    break
            if self.wheel.active_count() > 0:
                self._now_ns = self.clock.now_ns()
                _ = self.wheel.advance(self._now_ns, self._wh)
                if self._has_local_ready():
                    continue
            if self.proactor[].should_flush_sq():
                _ = self.proactor[].flush_sq()
            if self.active_fibers == 0 and not self._has_local_ready():
                break
            if not self._has_local_ready():
                var dl = self._next_timer_deadline()
                _ = self.proactor[].poll_and_wait(dl, self._wh)

    def run_until_done(
        mut self, node: MutPointer[WaitNode, MutUntrackedOrigin]
    ):
        self._ensure_pinned()
        if case .some(var sp) = self._shard_ptr:
            while not node[].is_done():
                if case .some(drain_fn) = self._shard_drain_fn:
                    _ = drain_fn(sp)
                if node[].is_done():
                    break
                if not self._has_local_ready():
                    var dl = self._next_timer_deadline()
                    _ = self.proactor[].poll_and_wait(dl, self._wh)
            return

        while not node[].is_done():
            if self._has_local_ready():
                _ = self._drain_standalone_ready()
                if node[].is_done():
                    break
            if self.wheel.active_count() > 0:
                self._now_ns = self.clock.now_ns()
                _ = self.wheel.advance(self._now_ns, self._wh)
                if node[].is_done():
                    break
                if self._has_local_ready():
                    continue
            if self.proactor[].should_flush_sq():
                _ = self.proactor[].flush_sq()
            if not self._has_local_ready():
                var dl = self._next_timer_deadline()
                _ = self.proactor[].poll_and_wait(dl, self._wh)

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
        var bp = Pointer(to=box).unsafe_origin_cast[MutUntrackedOrigin]()
        var dn_ptr = Pointer(to=box.done_node).unsafe_origin_cast[
            MutUntrackedOrigin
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
            _ = box
            raise IoError(ec)
        box.has_result = False
        var out = box.result.unsafe_ptr().unsafe_take_pointee()
        _ = box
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
        var bp = Pointer(to=box).unsafe_origin_cast[MutUntrackedOrigin]()
        var dn_ptr = Pointer(to=box.done_node).unsafe_origin_cast[
            MutUntrackedOrigin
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
            _ = box
            raise err^
        box.has_result = False
        var out = box.result.unsafe_ptr().unsafe_take_pointee()
        _ = box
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
        var bp = Pointer(to=box).unsafe_origin_cast[MutUntrackedOrigin]()
        var dn_ptr = Pointer(to=box.done_node).unsafe_origin_cast[
            MutUntrackedOrigin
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
        _ = box
        return out^

    def __deinit__(deinit self):
        var cur = self._live_head
        while case .some(f) = cur:
            var nxt = f[].live_next
            f[].live_prev = None
            f[].live_next = None
            if f[].io_timer.active:
                self._wh.cancel_timer(
                    Pointer(to=f[].io_timer).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
            f[].io_wait.fiber_ctx = None
            f[].state = FIBER_DONE
            if (
                f[].io_wait.header.state == OpStateCode.SUBMITTED
                or f[].io_wait.header.state == OpStateCode.WAIT_NOTIF
            ):
                var io_hdr = Pointer(to=f[].io_wait.header).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
                if f[].io_wait.header.state == OpStateCode.SUBMITTED:
                    self.proactor[].submit_cancel(io_hdr)
                _ = self.proactor[].harvest_completions(64, self._wh)
            if case .some(sp) = self._shard_ptr:
                if case .some(purge_fn) = self._shard_purge_fn:
                    purge_fn(sp, f[].header_ptr())
            var stack_ptr = f[].stack
            f.unsafe_deinit_pointee()
            self.pool.release(stack_ptr, reclaim=False)
            cur = nxt
        while Bool(self._fifo_queue.pop_front()):
            pass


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


struct FiberIo[P: Proactor](Io, not Movable):
    """Monomorphized `Io` capability backed by a Layer 1 stackful `Fiber`."""

    comptime Fd = Self.P.Fd

    var _fiber: Optional[MutPointer[Fiber, MutUntrackedOrigin]]
    var _proactor: MutPointer[Self.P, MutUntrackedOrigin]
    var _exec: MutPointer[_ErasedFiberExecutor[Self.P], MutUntrackedOrigin]

    def __init__(
        out self,
        fiber: Optional[MutPointer[Fiber, MutUntrackedOrigin]],
        proactor: MutPointer[Self.P, MutUntrackedOrigin],
        exec: MutPointer[_ErasedFiberExecutor[Self.P], MutUntrackedOrigin],
    ):
        self._fiber = fiber
        self._proactor = proactor
        self._exec = exec

    def __init__[
        exec_origin: MutOrigin
    ](out self, mut exec: FiberExecutor[Self.P, exec_origin]):
        self._fiber = None
        self._proactor = exec.proactor.unsafe_origin_cast[MutUntrackedOrigin]()
        self._exec = (
            Pointer(to=exec)
            .unsafe_bitcast[_ErasedFiberExecutor[Self.P]]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    @inline(.always)
    def proactor_ptr(mut self) -> MutPointer[Self.P, MutUntrackedOrigin]:
        return self._proactor

    def worker[origin: MutOrigin](ref[origin] self) -> ref[origin] WorkerHandle:
        return self._exec[]._wh

    @inline(.always)
    def supports_concurrency(self) -> Bool:
        return True

    @inline(.always)
    def _prep_wait_node(
        mut self,
        mut fallback_wn: WaitNode,
        op_kind: UInt8,
        cb: def(
            MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
            mut WorkerHandle,
            Int32,
            UInt32,
        ) thin -> None,
    ) -> MutPointer[WaitNode, MutUntrackedOrigin]:
        if case .some(f) = self._fiber:
            var wn_ptr = Pointer(to=f[].io_wait).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            wn_ptr[].reset(
                _fiber_wait_resume_cb,
                Optional(f.unsafe_bitcast[NoneType]()),
            )
            wn_ptr[].header.reset(op_kind, cb)
            wn_ptr[].header.state = OpStateCode.SUBMITTED
            return wn_ptr
        fallback_wn.reset()
        fallback_wn.header.reset(op_kind, cb)
        fallback_wn.header.state = OpStateCode.SUBMITTED
        return Pointer(to=fallback_wn).unsafe_origin_cast[MutUntrackedOrigin]()

    @inline(.always)
    def _await_or_pump(
        mut self, wn_ptr: MutPointer[WaitNode, MutUntrackedOrigin]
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
        if case .some(f) = self._fiber:
            state.wait_node.resume_fn = _fiber_wait_resume_cb
            state.wait_node.fiber_ctx = Optional(f.unsafe_bitcast[NoneType]())
        var state_ptr = Pointer(to=state).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var op = sender^.connect(_WaitOpReceiver[S.Value, S.Error](state_ptr))
        op.start(self._exec[]._wh)
        var wn_ptr = Pointer(to=state.wait_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self._await_or_pump(wn_ptr)
        var res = state.take_or_raise()
        _ = op
        _ = state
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
        arg: MutOpaquePointer[MutUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUntrackedOrigin],
    ) raises IoError:
        try:
            _ = self._exec[].spawn_fiber(entry, arg, Optional(done_node))
        except:
            raise IoError.NOMEM

    def io_await_wait_node(
        mut self, node: MutPointer[WaitNode, MutUntrackedOrigin]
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
            self._exec[]._wh.push_fifo(f[].header_ptr())
            switch_context(
                Pointer(to=f[].ctx),
                Pointer(to=f[].caller_ctx),
            )
        else:
            _ = self._exec[].run_one_tick()

    def io_accept(mut self, listen_fd: Self.Fd) raises IoError -> Self.Fd:
        self._exec[]._ensure_pinned()
        var fb = WaitNode()
        var wn_ptr = self._prep_wait_node(fb, OpKind.ACCEPT, _fiber_io_op_cb)
        var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self._proactor[].submit_accept_multi(
            hdr_ptr, listen_fd, self._exec[]._wh
        )
        self._await_or_pump(wn_ptr)
        var res = Int32(wn_ptr[].result)
        _ = fb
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
        self._exec[]._ensure_pinned()
        var fb = WaitNode()
        var wn_ptr = self._prep_wait_node(fb, OpKind.CONNECT, _fiber_io_op_cb)
        var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var raw_addr = addr_ptr.unsafe_origin_cast[ImmUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_addr)
        self._proactor[].submit_connect(
            hdr_ptr, fd, raw_addr, addr_len, self._exec[]._wh
        )
        self._await_or_pump(wn_ptr)
        var res = Int32(wn_ptr[].result)
        _ = fb
        if res < 0:
            raise IoError(res)

    def io_recv(
        mut self,
        fd: Self.Fd,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        var fb = WaitNode()
        var wn_ptr = self._prep_wait_node(fb, OpKind.RECV, _fiber_io_op_cb)
        var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        self._proactor[].submit_recv(hdr_ptr, fd, buf, length, self._exec[]._wh)
        self._await_or_pump(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        var res = Int32(wn_ptr[].result)
        _ = fb
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_recv_buffered(
        mut self, fd: Self.Fd, bgid: UInt16
    ) raises IoError -> BufLease:
        self._exec[]._ensure_pinned()
        var fb = WaitNode()
        var wn_ptr = self._prep_wait_node(
            fb, OpKind.RECV_BUFFERED, _fiber_io_op_cb
        )
        var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self._proactor[].submit_recv_buffered(
            hdr_ptr, fd, bgid, self._exec[]._wh
        )
        self._await_or_pump(wn_ptr)
        var res = Int32(wn_ptr[].result)
        var cqe_flags = wn_ptr[].header.flags
        _ = fb
        if res < 0:
            raise IoError(res)
        if res == 0:
            raise IoError.EOF
        return take_proactor_lease_or_raise(
            self._proactor, bgid, res, cqe_flags
        )

    def io_send(
        mut self,
        fd: Self.Fd,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        self._exec[]._ensure_pinned()
        var fb = WaitNode()
        var wn_ptr = self._prep_wait_node(fb, OpKind.SEND, _fiber_io_op_cb)
        var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var raw_buf = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_buf)
        self._proactor[].submit_send(
            hdr_ptr, fd, raw_buf, length, self._exec[]._wh
        )
        self._await_or_pump(wn_ptr)
        var res = Int32(wn_ptr[].result)
        _ = fb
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
        self._exec[]._ensure_pinned()
        var fb = WaitNode()
        var wn_ptr = self._prep_wait_node(fb, OpKind.READ_AT, _fiber_io_op_cb)
        var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        self._proactor[].submit_file_read(
            hdr_ptr, fd, buf, length, offset, self._exec[]._wh
        )
        self._await_or_pump(wn_ptr)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](buf)
        var res = Int32(wn_ptr[].result)
        _ = fb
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
        self._exec[]._ensure_pinned()
        var fb = WaitNode()
        var wn_ptr = self._prep_wait_node(fb, OpKind.WRITE_AT, _fiber_io_op_cb)
        var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var raw_buf = buf.unsafe_origin_cast[ImmUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](raw_buf)
        self._proactor[].submit_file_write(
            hdr_ptr, fd, raw_buf, length, offset, self._exec[]._wh
        )
        self._await_or_pump(wn_ptr)
        var res = Int32(wn_ptr[].result)
        _ = fb
        if res < 0:
            raise IoError(res)
        return Int(res)

    def io_fsync(mut self, fd: Self.Fd, full_sync: Bool) raises IoError:
        self._exec[]._ensure_pinned()
        var fb = WaitNode()
        var wn_ptr = self._prep_wait_node(fb, OpKind.FSYNC, _fiber_io_op_cb)
        var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self._proactor[].submit_fsync(hdr_ptr, fd, full_sync, self._exec[]._wh)
        self._await_or_pump(wn_ptr)
        var res = Int32(wn_ptr[].result)
        _ = fb
        if res < 0:
            raise IoError(res)

    def io_close(mut self, fd: Self.Fd) raises IoError:
        self._exec[]._ensure_pinned()
        var fb = WaitNode()
        var wn_ptr = self._prep_wait_node(fb, OpKind.CLOSE, _fiber_io_op_cb)
        var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self._proactor[].submit_close(hdr_ptr, fd, self._exec[]._wh)
        self._await_or_pump(wn_ptr)
        var res = Int32(wn_ptr[].result)
        _ = fb
        if res < 0:
            raise IoError(res)

    def io_sleep_ns(mut self, delay_ns: UInt64) raises IoError:
        self._exec[]._ensure_pinned()
        var fb = WaitNode()
        var wn_ptr = self._prep_wait_node(fb, OpKind.TIMEOUT, _fiber_timer_cb)
        var hdr_ptr = Pointer(to=wn_ptr[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        if case .some(f) = self._fiber:
            var tn_ptr = Pointer(to=f[].io_timer).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            tn_ptr[].reset()
            tn_ptr[].header = Optional(hdr_ptr)
            self._exec[]._wh.schedule_timer(tn_ptr, delay_ns)
            self._await_or_pump(wn_ptr)
        else:
            var tn = TimerNode()
            tn.header = Optional(hdr_ptr)
            var tn_ptr = Pointer(to=tn).unsafe_origin_cast[MutUntrackedOrigin]()
            self._exec[]._wh.schedule_timer(tn_ptr, delay_ns)
            self._await_or_pump(wn_ptr)
            _ = tn
        _ = fb
