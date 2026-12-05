"""Asymmetric Hybrid `Runtime[P: Proactor]` and `RuntimeConfig`.

Topology & QoS Policy (LD-4):
  - Default P-core worker count = `detect_p_core_count()`, pinned to
    `QOS_CLASS_USER_INITIATED` (`0x19`) on macOS (`QOS_CLASS_USER_INTERACTIVE`
    when `minimal_spin=True`) and `sched_setaffinity` on Linux.
  - Opt-in E-core offload worker pool (`enable_ecore_offload=True` or
    `num_e_workers > 0`) runs at `QOS_CLASS_UTILITY` (`0x11`).
  - Wires N x N `RigtorpSpsc` mesh, `DoorbellHandle`s, `non_empty_senders`,
    and `HeartbeatMonitor` with graceful shutdown drain.
"""

from std.atomic import Atomic
from std.builtin.rebind import downcast, rebind_var
from std.collections import List
from std.memory import (
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    OwnedPointer,
    Pointer,
    forget_deinit,
)
from std.sys import CompilationTarget, inlined_assembly
from std.time import sleep

from perno.core.combinators import PinnedSlot
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.stop import StopSource
from perno.core.traits import OperationState, Receiver, Send, Sender
from perno.core.trampoline import dispatch_deferred
from perno.core.waker import ShardWaker
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.fiber.stack_pool import FIBER_STACK_USABLE_BYTES
from perno.mem.clock import CalibratedClock
from perno.proactor import DefaultProactor
from perno.proactor.traits import Proactor, ProactorConfig, SimFaultConfig
from perno.sched.heartbeat import (
    ComputeCtx,
    HeartbeatMonitor,
    parallel_for_chunks as _hb_parallel_for_chunks,
    parallel_for_pure as _hb_parallel_for_pure,
    parallel_reduce as _hb_parallel_reduce,
)
from perno.sched.ops import ScheduleOn
from perno.sched.worker import (
    CoreShard,
    DEFAULT_STALL_WATCHDOG_NS,
    ShardSpscRing,
)
from perno.sync.channels import (
    CoreSpscChannel,
    OneshotReceiver,
    OneshotSender,
    oneshot_channel,
)
from perno.sync.mpsc import VyukovMpscQueue
from perno.sys.arch import cpu_relax
from perno.sys.thread import (
    QOS_CLASS_USER_INITIATED,
    QOS_CLASS_USER_INTERACTIVE,
    QOS_CLASS_UTILITY,
    Thread,
    detect_e_core_count,
    detect_p_core_count,
    set_current_thread_affinity,
    set_current_thread_qos,
)


comptime MAX_RUNTIME_SHARDS: Int = 64


struct RuntimeConfig(Copyable, Movable):
    """Configuration for `Runtime[P: Proactor]` topology, QoS, and tuning."""

    var num_p_shards: Int
    var num_e_workers: Int
    var enable_ecore_offload: Bool
    var minimal_spin: Bool
    var enable_heartbeat: Bool
    var heartbeat_interval_us: Int
    var proactor_config: ProactorConfig
    var stall_watchdog_ns: UInt64

    def __init__(
        out self,
        num_p_shards: Int = 0,
        num_e_workers: Int = 0,
        enable_ecore_offload: Bool = False,
        minimal_spin: Bool = False,
        enable_heartbeat: Bool = True,
        heartbeat_interval_us: Int = 150,
        proactor_config: ProactorConfig = ProactorConfig(),
        stall_watchdog_ns: UInt64 = DEFAULT_STALL_WATCHDOG_NS,
        sim_faults: Optional[SimFaultConfig] = None,
    ):
        self.num_p_shards = num_p_shards
        self.num_e_workers = num_e_workers
        self.enable_ecore_offload = enable_ecore_offload
        self.minimal_spin = minimal_spin
        self.enable_heartbeat = enable_heartbeat
        self.heartbeat_interval_us = heartbeat_interval_us
        self.proactor_config = proactor_config.copy()
        if case .some(ref faults) = sim_faults:
            self.proactor_config.sim_faults = faults.copy()
        self.stall_watchdog_ns = stall_watchdog_ns


# ===-----------------------------------------------------------------------===#
# Worker Thread Argument & Entry Routines
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _PWorkerArgs[P: Proactor](Copyable, Movable):
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var stop_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var cpu_id: Int
    var qos_class: UInt32


def _p_worker_entry[
    P: Proactor
](
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[
    MutUntrackedOrigin
]:
    var a = arg.unsafe_bitcast[_PWorkerArgs[P]]()
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(a[].qos_class)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(a[].cpu_id)
    a[].shard[].run_loop(a[].stop_flag[])
    return arg


@align(128)
struct _ECoreWorkerState(Defaultable, not Movable):
    var inbox: VyukovMpscQueue
    var clock: CalibratedClock
    var now_ns: UInt64
    var worker_id: UInt16

    def __init__(out self):
        self.inbox = VyukovMpscQueue()
        self.clock = CalibratedClock()
        self.now_ns = self.clock.now_ns()
        self.worker_id = 0


@fieldwise_init
struct _EWorkerArgs(Copyable, Movable):
    var state: MutPointer[_ECoreWorkerState, MutUntrackedOrigin]
    var stop_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var cpu_id: Int


def _e_worker_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_EWorkerArgs]()
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_UTILITY)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(a[].cpu_id)

    var st = a[].state
    var wh = WorkerHandle.standalone(
        Pointer(to=st[].now_ns).unsafe_origin_cast[MutUntrackedOrigin](),
        st[].worker_id,
    )

    while True:
        var did_work = False
        while True:
            var pop_res = st[].inbox.try_pop()
            if pop_res.is_item():
                st[].now_ns = st[].clock.now_ns()
                var op_ptr = IntrusiveOpHeader.from_mpsc_node_ptr(
                    pop_res.take_item()
                )
                wh.inline_depth = UInt8(0)
                dispatch_deferred(wh, op_ptr)
                did_work = True
            elif pop_res.is_retry_later():
                cpu_relax()
            else:
                break

        if a[].stop_flag[].load[ordering=.acquire]() != 0:
            if not st[].inbox.has_pending_nonblocking():
                break
        elif not did_work:
            cpu_relax()

    return arg


# ===-----------------------------------------------------------------------===#
# Zero-Alloc Stack-Pinned Task Bridges (`compute`, `block_on`, `run_fiber`)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _rt_pin_keep_alive(p: MutOpaquePointer[MutUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


comptime _RT_WAIT_SPIN_NS: UInt64 = 50_000
comptime _RT_WAIT_WAKE_SIBLINGS_NS: UInt64 = 4_000


@inline(.always)
def _rt_wait_done(
    clock: CalibratedClock,
    spin_budget_raw: UInt64,
    ref done: Atomic[UInt8],
    target: UInt8 = UInt8(1),
):
    """Adaptive time-bounded spin (~50 us) then backoff sleep waiting for `done == target`.

    Avoids the ~38 us macOS `nanosleep` penalty on fast cross-thread wakes while
    yielding the CPU cleanly for long-running tasks. Reading `now_raw()` inside
    the spin loop naturally paces polling on Apple Silicon (where `yield` is a
    1-cycle NOP), preventing MESI cache-line contention on `done`.
    """
    if done.load[ordering=.acquire]() == target:
        return
    if not clock._use_os_fallback and spin_budget_raw > 0:
        var t0 = CalibratedClock.now_raw()
        while done.load[ordering=.acquire]() != target:
            if CalibratedClock.now_raw() - t0 < spin_budget_raw:
                cpu_relax()
            else:
                sleep(0.00002)
    else:
        var t0_ns = clock.now_ns()
        while done.load[ordering=.acquire]() != target:
            if clock.now_ns() - t0_ns < _RT_WAIT_SPIN_NS:
                cpu_relax()
            else:
                sleep(0.00002)


struct _RuntimeComputeTask[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) -> R,
](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var fn_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var done: Atomic[UInt8]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        fn_ptr: MutOpaquePointer[MutUntrackedOrigin],
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_compute_cb[Self.P, Self.R, Self.F]
        )
        self.shard = shard
        self.fn_ptr = fn_ptr
        self.result = MaybeUninit[Self.R]()
        self.has_result = False
        self.done = Atomic[UInt8](0)

    def __deinit__(deinit self):
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        self.result^.unsafe_forget()


def _rt_compute_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) -> R,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var task = hdr.unsafe_bitcast[_RuntimeComputeTask[P, R, F]]()
    var ctx = task[].shard[].make_compute_ctx()
    var fp = task[].fn_ptr.unsafe_bitcast[F]()
    var out = fp[](ctx)
    task[].result.unsafe_ptr().unsafe_write(out^)
    task[].has_result = True
    hdr[].state = OpStateCode.DONE
    task[].done.store[ordering=.release](UInt8(1))


struct _RuntimeComputeRaisesTask[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) raises -> R,
](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var fn_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var err: MaybeUninit[Error]
    var has_err: Bool
    var done: Atomic[UInt8]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        fn_ptr: MutOpaquePointer[MutUntrackedOrigin],
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_compute_raises_cb[Self.P, Self.R, Self.F]
        )
        self.shard = shard
        self.fn_ptr = fn_ptr
        self.result = MaybeUninit[Self.R]()
        self.has_result = False
        self.err = MaybeUninit[Error]()
        self.has_err = False
        self.done = Atomic[UInt8](0)

    def __deinit__(deinit self):
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_err:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        self.result^.unsafe_forget()
        self.err^.unsafe_forget()


def _rt_compute_raises_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) raises -> R,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var task = hdr.unsafe_bitcast[_RuntimeComputeRaisesTask[P, R, F]]()
    var ctx = task[].shard[].make_compute_ctx()
    var fp = task[].fn_ptr.unsafe_bitcast[F]()
    try:
        var out = fp[](ctx)
        task[].result.unsafe_ptr().unsafe_write(out^)
        task[].has_result = True
    except e:
        task[].err.unsafe_ptr().unsafe_write(e^)
        task[].has_err = True
    hdr[].state = OpStateCode.DONE
    task[].done.store[ordering=.release](UInt8(1))


# === Runtime.block_on Stack-Pinned Bridge (2-Phase Atomic Handshake) ===


struct _RtBlockOnResult[V: Movable, E: Movable & Deinitable](not Movable):
    var value: MaybeUninit[Self.V]
    var err: MaybeUninit[Self.E]
    var has_value: Bool
    var has_err: Bool
    var stopped: Bool
    var phase: Atomic[UInt8]

    def __init__(out self):
        self.value = MaybeUninit[Self.V]()
        self.err = MaybeUninit[Self.E]()
        self.has_value = False
        self.has_err = False
        self.stopped = False
        self.phase = Atomic[UInt8](0)

    def __deinit__(deinit self):
        if self.has_value:
            comptime if conforms_to(Self.V, Deinitable):
                self.value.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.V, Deinitable]
                ]().unsafe_deinit_pointee()
        if self.has_err:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        self.value^.unsafe_forget()
        self.err^.unsafe_forget()


struct _RtBlockOnReceiver[V: Movable, E: Movable & Deinitable](Receiver):
    var result: MutPointer[_RtBlockOnResult[Self.V, Self.E], MutUntrackedOrigin]

    def __init__(
        out self,
        result: MutPointer[
            _RtBlockOnResult[Self.V, Self.E], MutUntrackedOrigin
        ],
    ):
        self.result = result

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime if Self.V == NoneType and T == type_of(None):
            forget_deinit(value^)
            self.result[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](NoneType())
            )
        else:
            comptime assert T == Self.V, "RtBlockOnReceiver value type mismatch"
            self.result[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](value^)
            )
        self.result[].has_value = True
        _ = self.result[].phase.fetch_add[ordering=.release](UInt8(1))

    def set_error[
        ErrT: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: ErrT):
        comptime assert ErrT == Self.E, "RtBlockOnReceiver error type mismatch"
        self.result[].err.unsafe_ptr().unsafe_write(rebind_var[Self.E](err^))
        self.result[].has_err = True
        _ = self.result[].phase.fetch_add[ordering=.release](UInt8(1))

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.result[].stopped = True
        _ = self.result[].phase.fetch_add[ordering=.release](UInt8(1))


struct _RtBlockOnTask[S: Sender](not Movable):
    var header: IntrusiveOpHeader
    var sender_slot: MaybeUninit[Self.S]
    var has_sender: Bool
    var op_slot: PinnedSlot[
        Self.S.OpState[_RtBlockOnReceiver[Self.S.Value, Self.S.Error]]
    ]
    var has_op: Bool
    var result: _RtBlockOnResult[Self.S.Value, Self.S.Error]

    def __init__(out self, var sender: Self.S):
        self.header = IntrusiveOpHeader(OpKind.TASK, _rt_block_on_cb[Self.S])
        self.sender_slot = MaybeUninit[Self.S](sender^)
        self.has_sender = True
        self.op_slot = PinnedSlot[
            Self.S.OpState[_RtBlockOnReceiver[Self.S.Value, Self.S.Error]]
        ]()
        self.has_op = False
        self.result = _RtBlockOnResult[Self.S.Value, Self.S.Error]()

    def __deinit__(deinit self):
        if self.has_op:
            comptime if conforms_to(
                Self.S.OpState[_RtBlockOnReceiver[Self.S.Value, Self.S.Error]],
                Deinitable,
            ):
                self.op_slot.unsafe_deinit_in_place()
        self.op_slot^.unsafe_forget()
        if self.has_sender:
            comptime if conforms_to(Self.S, Deinitable):
                self.sender_slot.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.S, Deinitable]
                ]().unsafe_deinit_pointee()
        self.sender_slot^.unsafe_forget()


def _rt_block_on_cb[
    S: Sender
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var t = hdr.unsafe_bitcast[_RtBlockOnTask[S]]()
    if t[].has_sender:
        t[].has_sender = False
        var sp = (
            t[]
            .sender_slot.unsafe_ptr()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var rp = Pointer(to=t[].result).unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk_op() {
            imm sp, imm rp
        } -> S.OpState[_RtBlockOnReceiver[S.Value, S.Error]]:
            var s = sp.unsafe_take_pointee()
            return s^.connect(_RtBlockOnReceiver[S.Value, S.Error](rp))

        t[].op_slot.unsafe_write(init_with=_mk_op)
        t[].has_op = True
        t[].op_slot.unsafe_assume_init().start(worker)
    hdr[].state = OpStateCode.DONE
    _ = t[].result.phase.fetch_add[ordering=.release](UInt8(1))


# === Runtime.run_fiber Stack-Pinned Bridges ===


struct _RtFiberRetIoErrTask[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises IoError -> R,
](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var func: MaybeUninit[Self.F]
    var has_func: Bool
    var usable_stack_bytes: Int
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var has_err: Bool
    var err_code: Int32
    var done: Atomic[UInt8]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        var func: Self.F,
        usable_stack_bytes: Int,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_fiber_ret_ioerr_cb[Self.P, Self.R, Self.F]
        )
        self.shard = shard
        self.func = MaybeUninit[Self.F](func^)
        self.has_func = True
        self.usable_stack_bytes = usable_stack_bytes
        self.result = MaybeUninit[Self.R]()
        self.has_result = False
        self.has_err = False
        self.err_code = 0
        self.done = Atomic[UInt8](0)

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        self.func^.unsafe_forget()
        self.result^.unsafe_forget()


def _rt_fiber_ret_ioerr_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises IoError -> R,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var t = hdr.unsafe_bitcast[_RtFiberRetIoErrTask[P, R, F]]()
    if t[].has_func:
        t[].has_func = False
        var fn_val = t[].func.unsafe_ptr().unsafe_take_pointee()
        var exec = FiberExecutor(t[].shard[])
        try:
            var out = exec.run_fiber(fn_val^, t[].usable_stack_bytes)
            t[].result.unsafe_ptr().unsafe_write(out^)
            t[].has_result = True
        except err:
            t[].has_err = True
            t[].err_code = err.code
    hdr[].state = OpStateCode.DONE
    t[].done.store[ordering=.release](UInt8(1))


struct _RtFiberRetErrTask[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises -> R,
](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var func: MaybeUninit[Self.F]
    var has_func: Bool
    var usable_stack_bytes: Int
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var err: MaybeUninit[Error]
    var has_err: Bool
    var done: Atomic[UInt8]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        var func: Self.F,
        usable_stack_bytes: Int,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_fiber_ret_err_cb[Self.P, Self.R, Self.F]
        )
        self.shard = shard
        self.func = MaybeUninit[Self.F](func^)
        self.has_func = True
        self.usable_stack_bytes = usable_stack_bytes
        self.result = MaybeUninit[Self.R]()
        self.has_result = False
        self.err = MaybeUninit[Error]()
        self.has_err = False
        self.done = Atomic[UInt8](0)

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


def _rt_fiber_ret_err_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises -> R,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var t = hdr.unsafe_bitcast[_RtFiberRetErrTask[P, R, F]]()
    if t[].has_func:
        t[].has_func = False
        var fn_val = t[].func.unsafe_ptr().unsafe_take_pointee()
        var exec = FiberExecutor(t[].shard[])
        try:
            var out = exec.run_fiber(fn_val^, t[].usable_stack_bytes)
            t[].result.unsafe_ptr().unsafe_write(out^)
            t[].has_result = True
        except err:
            t[].err.unsafe_ptr().unsafe_write(err^)
            t[].has_err = True
    hdr[].state = OpStateCode.DONE
    t[].done.store[ordering=.release](UInt8(1))


struct _RtFiberRetPureTask[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) -> R,
](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var func: MaybeUninit[Self.F]
    var has_func: Bool
    var usable_stack_bytes: Int
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var has_err: Bool
    var err_code: Int32
    var done: Atomic[UInt8]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        var func: Self.F,
        usable_stack_bytes: Int,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_fiber_ret_pure_cb[Self.P, Self.R, Self.F]
        )
        self.shard = shard
        self.func = MaybeUninit[Self.F](func^)
        self.has_func = True
        self.usable_stack_bytes = usable_stack_bytes
        self.result = MaybeUninit[Self.R]()
        self.has_result = False
        self.has_err = False
        self.err_code = 0
        self.done = Atomic[UInt8](0)

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        self.func^.unsafe_forget()
        self.result^.unsafe_forget()


def _rt_fiber_ret_pure_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) -> R,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var t = hdr.unsafe_bitcast[_RtFiberRetPureTask[P, R, F]]()
    if t[].has_func:
        t[].has_func = False
        var fn_val = t[].func.unsafe_ptr().unsafe_take_pointee()
        var exec = FiberExecutor(t[].shard[])
        try:
            var out = exec.run_fiber(fn_val^, t[].usable_stack_bytes)
            t[].result.unsafe_ptr().unsafe_write(out^)
            t[].has_result = True
        except err:
            t[].has_err = True
            t[].err_code = err.code
    hdr[].state = OpStateCode.DONE
    t[].done.store[ordering=.release](UInt8(1))


struct _RtShutdownStopTask(not Movable):
    """Stack-pinned MPSC task that quiesces registered `StopSource`s on Shard 0's thread.
    """

    var header: IntrusiveOpHeader
    var sources_ptr: MutPointer[
        MutPointer[StopSource, MutUntrackedOrigin], MutUntrackedOrigin
    ]
    var count: Int
    var done: Atomic[UInt8]

    def __init__(
        out self,
        sources_ptr: MutPointer[
            MutPointer[StopSource, MutUntrackedOrigin], MutUntrackedOrigin
        ],
        count: Int,
    ):
        self.header = IntrusiveOpHeader(OpKind.TASK, _rt_shutdown_stop_cb)
        self.sources_ptr = sources_ptr
        self.count = count
        self.done = Atomic[UInt8](0)


def _rt_shutdown_stop_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var t = hdr.unsafe_bitcast[_RtShutdownStopTask]()
    for i in range(t[].count):
        _ = t[].sources_ptr.unsafe_offset(i)[][].request_stop(worker)
    hdr[].state = OpStateCode.DONE
    t[].done.store[ordering=.release](UInt8(1))


# ===-----------------------------------------------------------------------===#
# Runtime[P: Proactor]
# ===-----------------------------------------------------------------------===#


struct Runtime[P: Proactor = DefaultProactor](Deinitable, not Movable):
    """Asymmetric hybrid TPC + Heartbeat + opt-in E-core offload runtime."""

    var config: RuntimeConfig
    var _num_p: Int
    var _num_e: Int
    var _clock: CalibratedClock
    var _wait_spin_raw: UInt64
    var _wait_wake_raw: UInt64
    var _global_idle: OwnedPointer[Atomic[Int]]
    var _stop_flag: OwnedPointer[Atomic[UInt8]]
    var _shards: List[OwnedPointer[CoreShard[Self.P]]]
    var _spsc_mesh: List[OwnedPointer[ShardSpscRing]]
    var _p_args: List[_PWorkerArgs[Self.P]]
    var _p_threads: List[Thread]

    var _e_states: List[OwnedPointer[_ECoreWorkerState]]
    var _e_args: List[_EWorkerArgs]
    var _e_threads: List[Thread]
    var _e_rr: Atomic[UInt64]

    var _hb_monitor: OwnedPointer[HeartbeatMonitor]
    var _stop_sources: List[MutPointer[StopSource, MutUntrackedOrigin]]
    var _started: Bool
    var _shutdown_done: Bool

    def __init__(out self, config: RuntimeConfig = RuntimeConfig()):
        self.config = config.copy()

        var p_count = config.num_p_shards
        if p_count <= 0:
            p_count = detect_p_core_count()
        if p_count < 1:
            p_count = 1
        if p_count > MAX_RUNTIME_SHARDS:
            p_count = MAX_RUNTIME_SHARDS
        self._num_p = p_count

        var e_count = config.num_e_workers
        if e_count <= 0 and config.enable_ecore_offload:
            e_count = detect_e_core_count()
        if e_count < 0:
            e_count = 0
        self._num_e = e_count

        self._global_idle = OwnedPointer[Atomic[Int]](
            init_with=lambda () -> Atomic[Int]: Atomic[Int](0)
        )
        self._stop_flag = OwnedPointer[Atomic[UInt8]](
            init_with=lambda () -> Atomic[UInt8]: Atomic[UInt8](0)
        )

        self._shards = List[OwnedPointer[CoreShard[Self.P]]](
            capacity=self._num_p
        )
        self._spsc_mesh = List[OwnedPointer[ShardSpscRing]](
            capacity=self._num_p * self._num_p
        )
        self._p_args = List[_PWorkerArgs[Self.P]](capacity=self._num_p)
        self._p_threads = List[Thread](capacity=self._num_p)

        self._e_states = List[OwnedPointer[_ECoreWorkerState]](
            capacity=self._num_e
        )
        self._e_args = List[_EWorkerArgs](capacity=self._num_e)
        self._e_threads = List[Thread](capacity=self._num_e)
        self._e_rr = Atomic[UInt64](0)

        self._stop_sources = List[MutPointer[StopSource, MutUntrackedOrigin]]()
        self._started = False
        self._shutdown_done = False

        # Allocate heap-pinned CoreShards via OwnedPointer (origin-tracked, leak-safe)
        var gi_ptr = Pointer(to=self._global_idle[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var pcfg_ptr = Pointer(
            to=self.config.proactor_config
        ).unsafe_origin_cast[MutUntrackedOrigin]()
        var min_spin = self.config.minimal_spin
        var watchdog_ns = self.config.stall_watchdog_ns
        for i in range(self._num_p):
            var sid = UInt16(i)
            var numa = UInt16(0)

            def _mk_shard() {
                imm sid,
                imm pcfg_ptr,
                imm gi_ptr,
                imm numa,
                imm min_spin,
                imm watchdog_ns,
            } -> CoreShard[Self.P]:
                return CoreShard[Self.P](
                    shard_id=sid,
                    config=pcfg_ptr[].copy(),
                    global_idle_workers=Optional(gi_ptr),
                    numa_node=numa,
                    is_e_core=False,
                    minimal_spin=min_spin,
                    stall_watchdog_ns=watchdog_ns,
                )

            var sh = OwnedPointer[CoreShard[Self.P]](init_with=_mk_shard)
            _ = sh[].doorbell()
            self._shards.append(sh^)

        self._clock = self._shards[0][].cal_clock
        self._wait_spin_raw = self._clock.ns_to_raw(_RT_WAIT_SPIN_NS)
        self._wait_wake_raw = self._clock.ns_to_raw(_RT_WAIT_WAKE_SIBLINGS_NS)

        # Allocate N x N SPSC mesh and wire peers
        for _ in range(self._num_p * self._num_p):
            self._spsc_mesh.append(
                OwnedPointer[ShardSpscRing](
                    init_with=lambda () -> ShardSpscRing: ShardSpscRing()
                )
            )

        for dst in range(self._num_p):
            for src in range(self._num_p):
                var ring = Pointer(
                    to=self._spsc_mesh[src * self._num_p + dst][]
                ).unsafe_origin_cast[MutUntrackedOrigin]()
                self._shards[dst][].register_spsc_in(ring)

        for src in range(self._num_p):
            for dst in range(self._num_p):
                if src == dst:
                    continue
                var ring = Pointer(
                    to=self._spsc_mesh[src * self._num_p + dst][]
                ).unsafe_origin_cast[MutUntrackedOrigin]()
                var dst_sh = Pointer(to=self._shards[dst][]).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
                self._shards[src][].register_peer(
                    dst_sh,
                    Optional(ring),
                    Optional(dst_sh[].non_empty_senders_ptr()),
                    dst_sh[].doorbell(),
                    dst_sh[].numa_node,
                    dst_sh[].steal_slot_ptr(),
                    Optional(dst_sh[].compute_slot_ptr()),
                )

        # Allocate heap-pinned E-core worker states
        for e in range(self._num_e):

            def _mk_estate() -> _ECoreWorkerState:
                return _ECoreWorkerState()

            var st = OwnedPointer[_ECoreWorkerState](init_with=_mk_estate)
            st[].worker_id = UInt16(self._num_p + e)
            self._e_states.append(st^)

        # Allocate heap-pinned HeartbeatMonitor
        var hb_interval = self.config.heartbeat_interval_us

        def _mk_hb() {imm gi_ptr, imm hb_interval} -> HeartbeatMonitor:
            return HeartbeatMonitor(gi_ptr, hb_interval)

        self._hb_monitor = OwnedPointer[HeartbeatMonitor](init_with=_mk_hb)
        for i in range(self._num_p):
            self._hb_monitor[].register_shard(self._shards[i][].heartbeat_ptr())

    @inline(.always)
    def num_p_shards(self) -> Int:
        return self._num_p

    @inline(.always)
    def num_e_workers(self) -> Int:
        return self._num_e

    @inline(.always)
    def global_idle_workers(self) -> Int:
        return self._global_idle[].load[ordering=.acquire]()

    comptime _ShardOrigin[origin: Origin] = OwnedPointer[
        CoreShard[Self.P]
    ]._InteriorOrigin[
        List[OwnedPointer[CoreShard[Self.P]]]._InteriorOrigin[origin]
    ]

    @inline(.always)
    def shard_ref(
        ref self, idx: Int
    ) -> ref[Self._ShardOrigin[origin_of(self._shards)]] CoreShard[Self.P]:
        """Returns an origin-tracked reference to shard `idx` (immune to ASAP UAF).
        """
        return self._shards[idx][]

    @inline(.always)
    def shard(
        mut self, idx: Int
    ) -> MutPointer[CoreShard[Self.P], MutUntrackedOrigin]:
        return Pointer(to=self._shards[idx][]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    @inline(.always)
    def waker(mut self, idx: Int) -> ShardWaker:
        return self._shards[idx][].waker()

    def oneshot[
        T: Send & Deinitable
    ](mut self, shard_idx: Int = 0) -> Tuple[
        OneshotSender[T], OneshotReceiver[T]
    ]:
        """Creates a cross-shard-safe oneshot channel pre-bound to shard `shard_idx`.
        """
        return self._shards[self._clamp_shard_idx(shard_idx)][].oneshot[T]()

    def bind_spsc[
        T: Send, CAP: Int
    ](
        mut self,
        mut ch: CoreSpscChannel[T, CAP],
        shard_idx: Int = 0,
        sender_id: UInt8 = 0,
    ):
        """Binds `ch` to shard `shard_idx`'s doorbell and `non_empty_senders` bitmask.
        """
        self._shards[self._clamp_shard_idx(shard_idx)][].bind_spsc(
            ch, sender_id
        )

    def schedule_on(mut self, target_idx: Int) -> ScheduleOn:
        var idx = target_idx if (
            target_idx >= 0 and target_idx < self._num_p
        ) else 0
        return ScheduleOn(self._shards[idx][].waker(), UInt16(idx))

    def register_stop_source(
        mut self, src: MutPointer[StopSource, MutUntrackedOrigin]
    ):
        self._stop_sources.append(src)

    @inline(.always)
    def register_stop_source(mut self, mut src: StopSource):
        """Safe overload registering `src` for automatic shutdown quiescing without raw pointers.
        """
        self._stop_sources.append(
            Pointer(to=src).unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def submit_send_task(
        mut self,
        shard_idx: Int,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ):
        var idx = shard_idx if (
            shard_idx >= 0 and shard_idx < self._num_p
        ) else 0
        self._shards[idx][].push_send(op)

    def submit_local_task(
        mut self,
        shard_idx: Int,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ):
        var idx = shard_idx if (
            shard_idx >= 0 and shard_idx < self._num_p
        ) else 0
        self._shards[idx][].waker().wake_header(op)

    def submit_ecore_offload(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ):
        if self._num_e <= 0:
            self.submit_send_task(0, op)
            return
        var ticket = self._e_rr.fetch_add[ordering=.relaxed](UInt64(1))
        var idx = Int(ticket % UInt64(self._num_e))
        self._e_states[idx][].inbox.push(op[].as_mpsc_node_ptr())

    # ===-------------------------------------------------------------------===#
    # Ergonomic Zero-Overhead Compute, Parallel, `block_on`, & Fiber Entry Points
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def _clamp_shard_idx(self, shard_idx: Int) -> Int:
        return shard_idx if (shard_idx >= 0 and shard_idx < self._num_p) else 0

    @inline(.always)
    def _default_chunk_size(self, start: Int, end: Int, min_chunk: Int) -> Int:
        if min_chunk > 0:
            return min_chunk
        var n = end - start
        if n <= 0:
            return 1
        var target = self._num_p * 8
        var chunk = n // target
        return chunk if chunk > 0 else 1

    @inline(.always)
    def _any_compute_stealable(mut self) -> Bool:
        for i in range(self._num_p):
            if self._shards[i][].steal_slot_ptr()[].load[
                ordering=.acquire
            ]() != UInt(0):
                return True
        return False

    @inline(.always)
    def _wake_siblings_for_compute(mut self, active_idx: Int):
        for i in range(self._num_p):
            if i != active_idx:
                self._shards[i][].doorbell().ring_if_parked()

    @inline(.always)
    def _wait_compute_done(mut self, active_idx: Int, ref done: Atomic[UInt8]):
        """Waits for a `compute()` task, waking parked siblings only once
        stealable `ForkFrame`s are actually published (avoiding both spurious
        wakes on sequential tasks and lost wakeups if siblings re-park before
        `active_idx` wakes and pushes forks).
        """
        if done.load[ordering=.acquire]() == UInt8(1):
            return
        var has_siblings = self._num_p > 1
        var woke_siblings = not has_siblings
        if not self._clock._use_os_fallback and self._wait_spin_raw > 0:
            var t0 = CalibratedClock.now_raw()
            while done.load[ordering=.acquire]() != UInt8(1):
                var dt = CalibratedClock.now_raw() - t0
                if (
                    not woke_siblings
                    and dt >= self._wait_wake_raw
                    and self._any_compute_stealable()
                ):
                    woke_siblings = True
                    self._wake_siblings_for_compute(active_idx)
                if dt < self._wait_spin_raw:
                    cpu_relax()
                else:
                    if has_siblings and self._any_compute_stealable():
                        self._wake_siblings_for_compute(active_idx)
                    sleep(0.00002)
        else:
            var t0_ns = self._clock.now_ns()
            while done.load[ordering=.acquire]() != UInt8(1):
                var dt_ns = self._clock.now_ns() - t0_ns
                if (
                    not woke_siblings
                    and dt_ns >= _RT_WAIT_WAKE_SIBLINGS_NS
                    and self._any_compute_stealable()
                ):
                    woke_siblings = True
                    self._wake_siblings_for_compute(active_idx)
                if dt_ns < _RT_WAIT_SPIN_NS:
                    cpu_relax()
                else:
                    if has_siblings and self._any_compute_stealable():
                        self._wake_siblings_for_compute(active_idx)
                    sleep(0.00002)

    def compute[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) -> R,
    ](mut self, func: F, shard_idx: Int = 0) -> R:
        """Runs non-raising `func(ctx) -> R` (including `None`) on the Heartbeat compute pool (0 heap allocs).
        """
        var idx = self._clamp_shard_idx(shard_idx)
        if not self._started:
            var ctx = self._shards[idx][].make_compute_ctx()
            return func(ctx)
        var sh = Pointer(to=self._shards[idx][]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var fp = (
            Pointer(to=func)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var task = _RuntimeComputeTask[Self.P, R, F](sh, fp)
        var tp = (
            Pointer(to=task)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(fp)
        _rt_pin_keep_alive(tp)
        self.submit_local_task(
            idx,
            Pointer(to=task.header).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        self._wait_compute_done(idx, task.done)
        _rt_pin_keep_alive(fp)
        _rt_pin_keep_alive(tp)
        task.has_result = False
        var out = task.result.unsafe_ptr().unsafe_take_pointee()
        _ = task
        return out^

    def compute[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) raises -> R,
    ](mut self, func: F, shard_idx: Int = 0) raises -> R:
        """Runs raising `func(ctx) raises -> R` (including `None`) on the Heartbeat compute pool (0 heap allocs).
        """
        var idx = self._clamp_shard_idx(shard_idx)
        if not self._started:
            var ctx = self._shards[idx][].make_compute_ctx()
            return func(ctx)
        var sh = Pointer(to=self._shards[idx][]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var fp = (
            Pointer(to=func)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var task = _RuntimeComputeRaisesTask[Self.P, R, F](sh, fp)
        var tp = (
            Pointer(to=task)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(fp)
        _rt_pin_keep_alive(tp)
        self.submit_local_task(
            idx,
            Pointer(to=task.header).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        self._wait_compute_done(idx, task.done)
        _rt_pin_keep_alive(fp)
        _rt_pin_keep_alive(tp)
        if task.has_err:
            task.has_err = False
            var err = task.err.unsafe_ptr().unsafe_take_pointee()
            _ = task
            raise err^
        task.has_result = False
        var out = task.result.unsafe_ptr().unsafe_take_pointee()
        _ = task
        return out^

    @inline(.always)
    def parallel_for_chunks[
        BodyFn: def(mut ComputeCtx, Int, Int) -> None
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ):
        """Non-raising parallel chunked range loop over `[start, end)` on the Heartbeat pool.
        """
        if end <= start:
            return
        var eff = self._default_chunk_size(start, end, min_chunk)
        var bp = (
            Pointer(to=body)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(bp)

        def _run(mut ctx: ComputeCtx) {imm start, imm end, imm eff, imm bp}:
            _hb_parallel_for_pure(
                ctx, start, end, eff, bp.unsafe_bitcast[BodyFn]()[]
            )

        self.compute(_run, shard_idx)
        _rt_pin_keep_alive(bp)

    @inline(.always)
    def parallel_for_chunks[
        BodyFn: def(mut ComputeCtx, Int, Int) raises -> None
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ) raises:
        """Raising parallel chunked range loop over `[start, end)` on the Heartbeat pool.
        """
        if end <= start:
            return
        var eff = self._default_chunk_size(start, end, min_chunk)
        var bp = (
            Pointer(to=body)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(bp)

        def _run(
            mut ctx: ComputeCtx,
        ) raises {imm start, imm end, imm eff, imm bp}:
            _hb_parallel_for_chunks(
                ctx, start, end, eff, bp.unsafe_bitcast[BodyFn]()[]
            )

        try:
            self.compute(_run, shard_idx)
        except e:
            _rt_pin_keep_alive(bp)
            raise e^
        _rt_pin_keep_alive(bp)

    @inline(.always)
    def parallel_for_chunks[
        BodyFn: def(Int, Int) -> None
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ):
        """Non-raising parallel chunked range loop accepting `def(lo: Int, hi: Int)` directly.
        """
        if end <= start:
            return
        var eff = self._default_chunk_size(start, end, min_chunk)
        var bp = (
            Pointer(to=body)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(bp)

        def _run(mut ctx: ComputeCtx) {imm start, imm end, imm eff, imm bp}:
            def _chunk(mut c: ComputeCtx, lo: Int, hi: Int) {imm bp}:
                bp.unsafe_bitcast[BodyFn]()[](lo, hi)

            _hb_parallel_for_pure(ctx, start, end, eff, _chunk)

        self.compute(_run, shard_idx)
        _rt_pin_keep_alive(bp)

    @inline(.always)
    def parallel_for_chunks[
        BodyFn: def(Int, Int) raises -> None
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ) raises:
        """Raising parallel chunked range loop accepting `def(lo: Int, hi: Int) raises` directly.
        """
        if end <= start:
            return
        var eff = self._default_chunk_size(start, end, min_chunk)
        var bp = (
            Pointer(to=body)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(bp)

        def _run(
            mut ctx: ComputeCtx,
        ) raises {imm start, imm end, imm eff, imm bp}:
            def _chunk(mut c: ComputeCtx, lo: Int, hi: Int) raises {imm bp}:
                bp.unsafe_bitcast[BodyFn]()[](lo, hi)

            _hb_parallel_for_chunks(ctx, start, end, eff, _chunk)

        try:
            self.compute(_run, shard_idx)
        except e:
            _rt_pin_keep_alive(bp)
            raise e^
        _rt_pin_keep_alive(bp)

    @inline(.always)
    def parallel_for[
        BodyFn: def(Int) -> None
    ](
        mut self,
        start: Int,
        end: Int,
        body: BodyFn,
        min_chunk: Int = 0,
        shard_idx: Int = 0,
    ):
        """Non-raising parallel per-index loop over `[start, end)` on the Heartbeat pool.
        """
        if end <= start:
            return
        var eff = self._default_chunk_size(start, end, min_chunk)
        var bp = (
            Pointer(to=body)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(bp)

        def _run(mut ctx: ComputeCtx) {imm start, imm end, imm eff, imm bp}:
            def _chunk(mut c: ComputeCtx, lo: Int, hi: Int) {imm bp}:
                var fn_p = bp.unsafe_bitcast[BodyFn]()
                for i in range(lo, hi):
                    fn_p[](i)

            _hb_parallel_for_pure(ctx, start, end, eff, _chunk)

        self.compute(_run, shard_idx)
        _rt_pin_keep_alive(bp)

    @inline(.always)
    def parallel_for[
        BodyFn: def(Int) raises -> None
    ](
        mut self,
        start: Int,
        end: Int,
        body: BodyFn,
        min_chunk: Int = 0,
        shard_idx: Int = 0,
    ) raises:
        """Raising parallel per-index loop over `[start, end)` on the Heartbeat pool.
        """
        if end <= start:
            return
        var eff = self._default_chunk_size(start, end, min_chunk)
        var bp = (
            Pointer(to=body)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(bp)

        def _run(
            mut ctx: ComputeCtx,
        ) raises {imm start, imm end, imm eff, imm bp}:
            def _chunk(mut c: ComputeCtx, lo: Int, hi: Int) raises {imm bp}:
                var fn_p = bp.unsafe_bitcast[BodyFn]()
                for i in range(lo, hi):
                    fn_p[](i)

            _hb_parallel_for_chunks(ctx, start, end, eff, _chunk)

        try:
            self.compute(_run, shard_idx)
        except e:
            _rt_pin_keep_alive(bp)
            raise e^
        _rt_pin_keep_alive(bp)

    @inline(.always)
    def parallel_for[
        BodyFn: def(Int, Int) -> None
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ):
        """Convenience alias for `parallel_for_chunks(start, end, min_chunk, body)`.
        """
        self.parallel_for_chunks(start, end, min_chunk, body, shard_idx)

    @inline(.always)
    def parallel_for[
        BodyFn: def(Int, Int) raises -> None
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ) raises:
        """Convenience alias for raising `parallel_for_chunks(start, end, min_chunk, body)`.
        """
        self.parallel_for_chunks(start, end, min_chunk, body, shard_idx)

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
        shard_idx: Int = 0,
    ) -> T:
        """Non-raising parallel map-reduce over `[start, end)` on the Heartbeat pool.
        """
        if end <= start:
            return identity.copy()
        var eff = self._default_chunk_size(start, end, min_chunk)
        var id_p = (
            Pointer(to=identity)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var mp = (
            Pointer(to=map_chunk)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var cp = (
            Pointer(to=combine)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(id_p)
        _rt_pin_keep_alive(mp)
        _rt_pin_keep_alive(cp)

        def _run(
            mut ctx: ComputeCtx,
        ) {imm start, imm end, imm eff, imm id_p, imm mp, imm cp} -> T:
            return _hb_parallel_reduce[T, MapFn, CombFn](
                ctx,
                start,
                end,
                eff,
                id_p.unsafe_bitcast[T]()[],
                mp.unsafe_bitcast[MapFn]()[],
                cp.unsafe_bitcast[CombFn]()[],
            )

        var out = self.compute(_run, shard_idx)
        _rt_pin_keep_alive(id_p)
        _rt_pin_keep_alive(mp)
        _rt_pin_keep_alive(cp)
        return out^

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        mut self,
        start: Int,
        end: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
        min_chunk: Int = 0,
        shard_idx: Int = 0,
    ) -> T:
        """Non-raising parallel map-reduce with defaulted `min_chunk` matching `parallel_for`.
        """
        return self.parallel_reduce(
            start, end, min_chunk, identity, map_chunk, combine, shard_idx
        )

    def block_on[
        S: Sender
    ](mut self, var sender: S, shard_idx: Int = 0) raises -> S.Value:
        """Runs `sender` to completion on shard `shard_idx` (works started or unstarted, 0 heap allocs).
        """
        var idx = self._clamp_shard_idx(shard_idx)
        if not self._started:
            return self._shards[idx][].block_on(sender^)
        var task = _RtBlockOnTask[S](sender^)
        var tp = (
            Pointer(to=task)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(tp)
        self.submit_local_task(
            idx,
            Pointer(to=task.header).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        _rt_wait_done(
            self._clock, self._wait_spin_raw, task.result.phase, UInt8(2)
        )
        _rt_pin_keep_alive(tp)
        if task.result.has_err:
            task.result.has_err = False
            var err_val = task.result.err.unsafe_ptr().unsafe_take_pointee()
            _ = task
            comptime if S.Error == IoError:
                var io_err = (
                    Pointer(to=err_val)
                    .unsafe_bitcast[IoError]()
                    .unsafe_take_pointee()
                )
                forget_deinit(err_val^)
                raise io_err.to_error()
            elif conforms_to(S.Error, Writable):
                var s = String(
                    Pointer(to=err_val).unsafe_bitcast[
                        downcast[S.Error, Writable]
                    ]()[]
                )
                raise Error(s^)
            else:
                raise Error("Runtime.block_on sender completed with error")
        if task.result.stopped:
            _ = task
            raise IoError.STOPPED.to_error()
        task.result.has_value = False
        var out = task.result.value.unsafe_ptr().unsafe_take_pointee()
        _ = task
        return out^

    def run_fiber[
        R: Movable & Deinitable,
        F: def(mut FiberIo[Self.P]) raises IoError -> R,
    ](
        mut self,
        var func: F,
        shard_idx: Int = 0,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises IoError -> R:
        """Runs `func` (`raises IoError -> R`, including `None`) on a stackful fiber and returns `R`.
        """
        var idx = self._clamp_shard_idx(shard_idx)
        if not self._started:
            var exec = FiberExecutor(self._shards[idx][])
            return exec.run_fiber(func^, usable_stack_bytes)
        var sh = Pointer(to=self._shards[idx][]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var task = _RtFiberRetIoErrTask[Self.P, R, F](
            sh, func^, usable_stack_bytes
        )
        var tp = (
            Pointer(to=task)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(tp)
        self.submit_local_task(
            idx,
            Pointer(to=task.header).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        _rt_wait_done(self._clock, self._wait_spin_raw, task.done)
        _rt_pin_keep_alive(tp)
        if task.has_err:
            var ec = task.err_code
            _ = task
            raise IoError(ec)
        task.has_result = False
        var out = task.result.unsafe_ptr().unsafe_take_pointee()
        _ = task
        return out^

    def run_fiber[
        R: Movable & Deinitable,
        F: def(mut FiberIo[Self.P]) raises -> R,
    ](
        mut self,
        var func: F,
        shard_idx: Int = 0,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises -> R:
        """Runs `func` (`raises Error -> R`, including `None`) on a stackful fiber and returns `R`.
        """
        var idx = self._clamp_shard_idx(shard_idx)
        if not self._started:
            var exec = FiberExecutor(self._shards[idx][])
            return exec.run_fiber(func^, usable_stack_bytes)
        var sh = Pointer(to=self._shards[idx][]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var task = _RtFiberRetErrTask[Self.P, R, F](
            sh, func^, usable_stack_bytes
        )
        var tp = (
            Pointer(to=task)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(tp)
        self.submit_local_task(
            idx,
            Pointer(to=task.header).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        _rt_wait_done(self._clock, self._wait_spin_raw, task.done)
        _rt_pin_keep_alive(tp)
        if task.has_err:
            task.has_err = False
            var err = task.err.unsafe_ptr().unsafe_take_pointee()
            _ = task
            raise err^
        task.has_result = False
        var out = task.result.unsafe_ptr().unsafe_take_pointee()
        _ = task
        return out^

    def run_fiber[
        R: Movable & Deinitable,
        F: def(mut FiberIo[Self.P]) -> R,
    ](
        mut self,
        var func: F,
        shard_idx: Int = 0,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises IoError -> R:
        """Runs non-raising `func` (`-> R`, including `None`) on a stackful fiber and returns `R`.
        """
        var idx = self._clamp_shard_idx(shard_idx)
        if not self._started:
            var exec = FiberExecutor(self._shards[idx][])
            return exec.run_fiber(func^, usable_stack_bytes)
        var sh = Pointer(to=self._shards[idx][]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var task = _RtFiberRetPureTask[Self.P, R, F](
            sh, func^, usable_stack_bytes
        )
        var tp = (
            Pointer(to=task)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _rt_pin_keep_alive(tp)
        self.submit_local_task(
            idx,
            Pointer(to=task.header).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        _rt_wait_done(self._clock, self._wait_spin_raw, task.done)
        _rt_pin_keep_alive(tp)
        if task.has_err:
            var ec = task.err_code
            _ = task
            raise IoError(ec)
        task.has_result = False
        var out = task.result.unsafe_ptr().unsafe_take_pointee()
        _ = task
        return out^

    def start(mut self) raises:
        if self._started:
            return
        self._shutdown_done = False
        self._stop_flag[].store[ordering=.release](UInt8(0))
        var stop_ptr = Pointer(to=self._stop_flag[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        self._p_args.clear()
        self._p_threads.clear()
        var p_qos = (
            QOS_CLASS_USER_INTERACTIVE if self.config.minimal_spin else QOS_CLASS_USER_INITIATED
        )
        for i in range(self._num_p):
            var sh_ptr = Pointer(to=self._shards[i][]).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            self._p_args.append(
                _PWorkerArgs[Self.P](
                    sh_ptr,
                    stop_ptr,
                    i,
                    p_qos,
                )
            )
        for i in range(self._num_p):
            self._p_threads.append(
                Thread.spawn(
                    _p_worker_entry[Self.P],
                    Pointer(to=self._p_args[i])
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin](),
                )
            )

        self._e_args.clear()
        self._e_threads.clear()
        for e in range(self._num_e):
            var st_ptr = Pointer(to=self._e_states[e][]).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            self._e_args.append(
                _EWorkerArgs(
                    st_ptr,
                    stop_ptr,
                    self._num_p + e,
                )
            )
        for e in range(self._num_e):
            self._e_threads.append(
                Thread.spawn(
                    _e_worker_entry,
                    Pointer(to=self._e_args[e])
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin](),
                )
            )

        if self.config.enable_heartbeat and self._num_p > 0:
            self._hb_monitor[].start()

        self._started = True

    def shutdown(mut self):
        if self._shutdown_done:
            return
        self._shutdown_done = True

        # 1. Quiesce registered StopSources (listeners, etc.) on Shard 0's thread
        #    while Shard 0 is live so StopCallbackNodes never race with Shard 0.
        if len(self._stop_sources) > 0 and len(self._shards) > 0:
            if self._started:
                var stop_task = _RtShutdownStopTask(
                    self._stop_sources.unsafe_ptr().unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                    len(self._stop_sources),
                )
                var tp = (
                    Pointer(to=stop_task)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _rt_pin_keep_alive(tp)
                self.submit_local_task(
                    0,
                    Pointer(to=stop_task)
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                    .unsafe_bitcast[IntrusiveOpHeader](),
                )
                _rt_wait_done(self._clock, self._wait_spin_raw, stop_task.done)
                _rt_pin_keep_alive(tp)
                _ = stop_task
            else:
                var wh = self._shards[0][].worker_handle()
                for i in range(len(self._stop_sources)):
                    _ = self._stop_sources[i][].request_stop(wh)

        # 2. Signal all shards and E-core workers to drain and exit
        self._stop_flag[].store[ordering=.release](UInt8(1))
        for i in range(self._num_p):
            self._shards[i][].doorbell().ring_if_parked()

        # 3. Join all worker threads (while keeping _p_args / _e_args alive!)
        if self._started:
            for i in range(len(self._p_threads)):
                _ = self._p_threads[i].join()
            for e in range(len(self._e_threads)):
                _ = self._e_threads[e].join()
            self._p_threads.clear()
            self._e_threads.clear()
            self._p_args.clear()
            self._e_args.clear()

        # 4. Stop HeartbeatMonitor
        self._hb_monitor[].stop()

        # 5. Final bounded drain of any remaining quarantine / remote frees
        for i in range(self._num_p):
            _ = self._shards[i][].run_one_tick()
            _ = self._shards[i][].quarantine.reap()
            _ = self._shards[i][].slab.reclaim_remote_frees()

        self._global_idle[].store[ordering=.release](0)
        self._started = False

    def __enter__(mut self) raises -> MutPointer[Self, origin_of(self)]:
        """Starts the runtime on `with Runtime(...) as rt:` entry."""
        self.start()
        return Pointer(to=self)

    def __exit__(mut self):
        """Cleanly shuts down the runtime on `with` exit or exception unwind."""
        self.shutdown()

    def __deinit__(deinit self):
        if not self._shutdown_done:
            self.shutdown()
