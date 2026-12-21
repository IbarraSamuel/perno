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

from std.atomic import Atomic, Ordering, fence
from std.builtin.rebind import downcast, rebind, rebind_var
from std.collections import List
from std.ffi import c_int, c_size_t, c_ssize_t, external_call
from std.memory import (
    Allocation,
    ArcPointer,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    OwnedPointer,
    Pointer,
    alloc,
    dealloc,
    forget_deinit,
)
from std.sys import CompilationTarget, inlined_assembly
from std.time import sleep

from perno.core.combinators import ComposableSender, PinnedSlot
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.stop import (
    StopAwareSender,
    StopCallbackNode,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver, Send, Sender, Sync
from perno.core.trampoline import dispatch_deferred
from perno.core.waker import (
    PARK_PARKED,
    PARK_RUNNING,
    ShardWaker,
)
from perno.fiber.executor import (
    FiberExecutor,
    FiberIo,
    ensure_shard_fiber_executor,
)
from perno.fiber.stack_pool import FIBER_STACK_USABLE_BYTES
from perno.io.tcp import SockAddr, TcpListener, TcpStream
from perno.io.traits import Io, IoGroup
from perno.mem.clock import CalibratedClock
from perno.proactor import DefaultProactor
from perno.proactor.linux_epoll import (
    EpollProactor,
    LinuxProactorKind,
    probe_linux_proactor_kind,
)
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.noop import NoopProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor, ProactorConfig, SimFaultConfig
from perno.sched.heartbeat import (
    ComputeCtx,
    HeartbeatMonitor,
    _PosixCondPark,
    parallel_for_chunks as _hb_parallel_for_chunks,
    parallel_for_pure as _hb_parallel_for_pure,
    parallel_reduce as _hb_parallel_reduce,
)
from perno.sched.ops import MultiShardStopSource, ScheduleOn
from perno.sched.worker import (
    BlockingPoolHandle,
    CoreShard,
    DEFAULT_STALL_WATCHDOG_NS,
    LazyBlockingPool,
    RuntimeLimits,
    ShardSpscRing,
    StallWatchdogHook,
    _ECoreWorkerState,
)
from perno.service import MakeService
from perno.sync.channels import (
    CoreSpscChannel,
    OneshotReceiver,
    OneshotSender,
    oneshot_channel,
)
from perno.sync.primitives import Notify, SpinLock
from perno.sync.spsc import RigtorpSpsc
from perno.sys.arch import CpuTopology, cpu_relax
from perno.sys.posix import (
    SIGSTKSZ_BYTES,
    SS_DISABLE,
    sigaltstack,
    stack_linux_t,
    stack_macos_t,
    stack_t,
)
from perno.sys.signal import SIGUSR1, SignalSet, SignalWatcher
from perno.sys.thread import (
    QOS_CLASS_USER_INITIATED,
    QOS_CLASS_USER_INTERACTIVE,
    QOS_CLASS_UTILITY,
    Thread,
    detect_e_core_count,
    detect_p_core_count,
    pthread_self,
    set_current_thread_affinity,
    set_current_thread_qos,
)


comptime MAX_RUNTIME_SHARDS: Int = 256


enum RuntimePhase(Equatable, TrivialRegisterPassable, Writable):
    """Lifecycle state machine for `Runtime` probes and graceful drain (`12.9`).
    """

    case STARTING
    case READY
    case DRAINING
    case STOPPED

    @inline(.always)
    def raw_value(self) -> UInt8:
        match self:
            case .STARTING:
                return UInt8(0)
            case .READY:
                return UInt8(1)
            case .DRAINING:
                return UInt8(2)
            case .STOPPED:
                return UInt8(3)

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .STARTING:
                writer.write("STARTING")
            case .READY:
                writer.write("READY")
            case .DRAINING:
                writer.write("DRAINING")
            case .STOPPED:
                writer.write("STOPPED")

    @staticmethod
    @inline(.always)
    def from_raw(raw: UInt8) -> Self:
        if raw == UInt8(1):
            return Self.READY
        if raw == UInt8(2):
            return Self.DRAINING
        if raw == UInt8(3):
            return Self.STOPPED
        return Self.STARTING


enum TaskPriority(Equatable, TrivialRegisterPassable, Writable):
    """Task scheduling priority for `LD-4` P-core vs E-core topology routing (`10.7`).

    - `LATENCY`: routes to P-core reactor shards (`QOS_CLASS_USER_INITIATED` /
      `QOS_CLASS_USER_INTERACTIVE` or pinned Linux CPU affinity).
    - `BACKGROUND`: routes to opt-in E-core offload workers (`QOS_CLASS_UTILITY`)
      when `num_e_workers > 0`, falling back cleanly to P-core shards otherwise.
    """

    case LATENCY
    case BACKGROUND

    @inline(.always)
    def raw_value(self) -> UInt8:
        match self:
            case .LATENCY:
                return UInt8(0)
            case .BACKGROUND:
                return UInt8(1)

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .LATENCY:
                writer.write("LATENCY")
            case .BACKGROUND:
                writer.write("BACKGROUND")

    @staticmethod
    @inline(.always)
    def from_raw(raw: UInt8) -> Self:
        if raw == UInt8(1):
            return Self.BACKGROUND
        return Self.LATENCY


@fieldwise_init
struct ShardLivenessReport(Copyable, Movable):
    """Lock-free snapshot from `Runtime.liveness_report` (`12.9`)."""

    var healthy: Bool
    var stalled_shard_id: Int
    var max_stall_observed_ns: UInt64
    var min_tick_seq: UInt64


@fieldwise_init
struct DrainOutcome(Copyable, Movable):
    """Result of two-phase `Runtime.drain(readiness_delay, drain_timeout)` (`12.9`).
    """

    var graceful: Bool
    var elapsed_ns: UInt64
    var remaining_pending_offloads: Int


struct RuntimeConfig(Copyable, Movable):
    """Configuration for `Runtime[P: Proactor]` topology, QoS, limits, and tuning.
    """

    var num_p_shards: Int
    var num_e_workers: Int
    var enable_ecore_offload: Bool
    var minimal_spin: Bool
    var enable_heartbeat: Bool
    var heartbeat_interval_us: Int
    var proactor_config: ProactorConfig
    var stall_watchdog_ns: UInt64
    var stall_watchdog_hook: Optional[StallWatchdogHook]
    var limits: RuntimeLimits
    var enable_signal_handler: Bool
    var shutdown_signals: SignalSet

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
        limits: RuntimeLimits = RuntimeLimits(),
        enable_signal_handler: Bool = False,
        shutdown_signals: SignalSet = SignalSet.shutdown_default(),
        stall_watchdog_hook: Optional[StallWatchdogHook] = None,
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
        self.stall_watchdog_hook = stall_watchdog_hook
        self.limits = limits.copy()
        self.enable_signal_handler = enable_signal_handler
        self.shutdown_signals = shutdown_signals


comptime Sigusr1DiagTrampolineFn = def(
    MutOpaquePointer[MutUntrackedOrigin],
    MutPointer[String, MutUntrackedOrigin],
) thin -> None

comptime DiagnosticsHandlerFn = def(
    MutOpaquePointer[MutUntrackedOrigin], String
) thin -> None
"""Callback invoked by `Runtime.enable_sigusr1_diagnostics()` upon receiving `SIGUSR1` (`12.7`)."""


def _rt_write_stderr(msg: String):
    """Writes `msg` directly to POSIX stderr (`fd = 2`)."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var bytes = msg.as_bytes()
        var total = len(bytes)
        if total == 0:
            return
        var ptr = bytes.unsafe_ptr()
        var written = 0
        while written < total:
            var rem = total - written
            var rc = external_call["write", c_ssize_t](
                c_int(2),
                ptr.unsafe_offset(written).unsafe_bitcast[NoneType](),
                c_size_t(rem),
            )
            if rc <= 0:
                break
            written += Int(rc)
        _ = msg


@inline(.always)
def _acquire_u8_spinlock(lock: MutPointer[Atomic[UInt8], MutUntrackedOrigin]):
    while True:
        var expected = UInt8(0)
        if lock[].compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
            weak=True,
        ](expected, UInt8(1)):
            return
        cpu_relax()


@inline(.always)
def _release_u8_spinlock(lock: MutPointer[Atomic[UInt8], MutUntrackedOrigin]):
    lock[].store[ordering=Ordering.release](UInt8(0))


@fieldwise_init
struct _SignalWatcherArgs(Copyable, Movable):
    var watcher: MutPointer[SignalWatcher, MutUntrackedOrigin]
    var multi_stop: MutPointer[MultiShardStopSource, MutUntrackedOrigin]
    var phase: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var last_signal: MutPointer[Atomic[Int32], MutUntrackedOrigin]
    var stop_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var shutdown_enabled: Bool
    var shutdown_signals: SignalSet
    var diag_enabled: Bool
    var diag_write_stderr: Bool
    var diag_dump_count: MutPointer[Atomic[UInt64], MutUntrackedOrigin]
    var diag_last_lock: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var diag_last_dump: MutPointer[String, MutUntrackedOrigin]
    var diag_rt_ptr: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var diag_rt_fn: Optional[Sigusr1DiagTrampolineFn]
    var diag_user_cb: Optional[DiagnosticsHandlerFn]
    var diag_user_ctx: Optional[MutOpaquePointer[MutUntrackedOrigin]]


def _signal_watcher_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_SignalWatcherArgs]()
    while a[].stop_flag[].load[ordering=Ordering.acquire]() == 0:
        var sig = a[].watcher[].wait(250)
        if sig > 0:
            if a[].diag_enabled and sig == SIGUSR1:
                var dump_box = OwnedPointer[String](
                    init_with=lambda () -> String: String()
                )
                var dump_ptr = Pointer(to=dump_box[]).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
                if case .some(rt_p) = a[].diag_rt_ptr:
                    if case .some(rt_fn) = a[].diag_rt_fn:
                        rt_fn(rt_p, dump_ptr)
                if a[].diag_write_stderr and dump_box[].byte_length() > 0:
                    _rt_write_stderr(dump_box[])
                if case .some(ucb) = a[].diag_user_cb:
                    var ctx_p = a[].diag_user_ctx.or_else(
                        MutOpaquePointer[MutUntrackedOrigin](
                            unsafe_from_address=8
                        )
                    )
                    ucb(ctx_p, dump_box[].copy())
                _acquire_u8_spinlock(a[].diag_last_lock)
                a[].diag_last_dump[] = dump_box[].copy()
                _release_u8_spinlock(a[].diag_last_lock)
                deinit(dump_box^)
                _ = (
                    a[]
                    .diag_dump_count[]
                    .fetch_add[ordering=Ordering.release](UInt64(1))
                )
                continue
            if a[].shutdown_enabled and a[].shutdown_signals.contains(sig):
                a[].last_signal[].store[ordering=Ordering.release](Int32(sig))
                var expected = RuntimePhase.READY.raw_value()
                _ = (
                    a[]
                    .phase[]
                    .compare_exchange[
                        success_ordering=Ordering.acquire_release,
                        failure_ordering=Ordering.acquire,
                    ](expected, RuntimePhase.DRAINING.raw_value())
                )
                _ = a[].multi_stop[].request_stop()
        elif sig < 0:
            if a[].stop_flag[].load[ordering=Ordering.acquire]() != 0:
                break
    return arg


# ===-----------------------------------------------------------------------===#
# Worker Thread Argument & Entry Routines
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _PWorkerArgs[P: Proactor](Copyable, Movable):
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var stop_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var ready_count: MutPointer[Atomic[Int64], MutUntrackedOrigin]
    var cpu_id: Int
    var qos_class: UInt32


struct _WorkerSigAltStack(not Movable):
    """RAII alternate signal stack automatically installed on P-core worker threads.

    Saves any prior `sigaltstack` on construction and restores it before freeing
    the backing buffer when the worker thread exits.
    """

    var _buf: Optional[MutPointer[UInt8, MutUntrackedOrigin]]
    var _old_ss: stack_t
    var _installed: Bool

    def __init__(out self):
        self._buf = None
        self._old_ss = stack_t()
        self._installed = False
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            var alt_alloc = alloc(Layout[UInt8](length=SIGSTKSZ_BYTES))
            var sp_ptr = (
                alt_alloc.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            var rc: c_int
            var old_ptr = Pointer(to=self._old_ss).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            comptime if CompilationTarget.is_macos():
                var st_m = stack_macos_t()
                st_m.ss_sp = sp_ptr
                st_m.ss_size = c_size_t(SIGSTKSZ_BYTES)
                st_m.ss_flags = c_int(0)
                rc = sigaltstack(
                    Optional(
                        Pointer(to=st_m)
                        .unsafe_bitcast[stack_t]()
                        .unsafe_origin_cast[MutUntrackedOrigin]()
                    ),
                    Optional(old_ptr),
                )
                deinit(st_m^)
            else:
                var st_l = stack_linux_t()
                st_l.ss_sp = sp_ptr
                st_l.ss_flags = c_int(0)
                st_l.ss_size = c_size_t(SIGSTKSZ_BYTES)
                rc = sigaltstack(
                    Optional(
                        Pointer(to=st_l)
                        .unsafe_bitcast[stack_t]()
                        .unsafe_origin_cast[MutUntrackedOrigin]()
                    ),
                    Optional(old_ptr),
                )
                deinit(st_l^)
            if rc == 0:
                self._buf = Optional(
                    alt_alloc
                    ^.unsafe_leak().unsafe_origin_cast[MutUntrackedOrigin]()
                )
                self._installed = True
            else:
                dealloc(alt_alloc^)

    def __deinit__(deinit self):
        if self._installed:
            comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
                var restore_ss = self._old_ss^
                comptime if CompilationTarget.is_macos():
                    var p = Pointer(to=restore_ss).unsafe_bitcast[
                        stack_macos_t
                    ]()
                    if (
                        not Bool(p[].ss_sp)
                        or Int(p[].ss_size) == 0
                        or (p[].ss_flags & SS_DISABLE) != 0
                    ):
                        p[].ss_sp = None
                        p[].ss_size = c_size_t(0)
                        p[].ss_flags = SS_DISABLE
                else:
                    var p = Pointer(to=restore_ss).unsafe_bitcast[
                        stack_linux_t
                    ]()
                    if (
                        not Bool(p[].ss_sp)
                        or Int(p[].ss_size) == 0
                        or (p[].ss_flags & SS_DISABLE) != 0
                    ):
                        p[].ss_sp = None
                        p[].ss_size = c_size_t(0)
                        p[].ss_flags = SS_DISABLE
                _ = sigaltstack(
                    Optional(
                        Pointer(to=restore_ss).unsafe_origin_cast[
                            MutUntrackedOrigin
                        ]()
                    ),
                    None,
                )
                deinit(restore_ss^)
        if case .some(alt_ptr) = self._buf:
            dealloc(
                Allocation(
                    unsafe_owned_ptr=alt_ptr,
                    layout=Layout[UInt8](length=SIGSTKSZ_BYTES),
                )
            )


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
    var alt_stack = _WorkerSigAltStack()
    a[].shard[].first_touch_init()
    _ = a[].ready_count[].fetch_add[ordering=Ordering.release](Int64(1))
    a[].shard[].run_loop(a[].stop_flag[])
    _rt_pin_keep_alive(
        Pointer(to=alt_stack)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    return arg


@fieldwise_init
struct _EWorkerArgs(Copyable, Movable):
    var state: MutPointer[_ECoreWorkerState, MutUntrackedOrigin]
    var stop_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var ready_count: MutPointer[Atomic[Int64], MutUntrackedOrigin]
    var cpu_id: Int


comptime _ECORE_SPIN_ITERS: Int = 32


def _e_worker_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_EWorkerArgs]()
    comptime if CompilationTarget.is_macos():
        _ = set_current_thread_qos(QOS_CLASS_UTILITY)
    elif CompilationTarget.is_linux():
        _ = set_current_thread_affinity(a[].cpu_id)
    _ = a[].ready_count[].fetch_add[ordering=Ordering.release](Int64(1))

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
                _ = st[].pending.fetch_sub[ordering=.relaxed](1)
                did_work = True
            elif pop_res.is_retry_later():
                cpu_relax()
            else:
                break

        if a[].stop_flag[].load[ordering=.acquire]() != 0:
            if not st[].inbox.has_pending_nonblocking():
                break
            continue

        if did_work:
            continue

        # Brief adaptive spin before OS condvar parking (burns ~0% CPU when idle).
        var woke_in_spin = False
        for _ in range(_ECORE_SPIN_ITERS):
            if (
                st[].inbox.has_pending_nonblocking()
                or a[].stop_flag[].load[ordering=.acquire]() != 0
            ):
                woke_in_spin = True
                break
            cpu_relax()
        if woke_in_spin:
            continue

        if st[]._park.is_initialized():
            st[]._park.lock()
            st[]._park_line.state.store[ordering=.release](PARK_PARKED)
            fence[ordering=.sequential]()
            while (
                st[]._park_line.state.load[ordering=.acquire]() == PARK_PARKED
                and not st[].inbox.has_pending_nonblocking()
                and a[].stop_flag[].load[ordering=.acquire]() == 0
            ):
                _ = st[]._park_line.park_count.fetch_add[ordering=.relaxed](
                    UInt64(1)
                )
                st[]._park.wait()
            st[]._park_line.state.store[ordering=.release](PARK_RUNNING)
            st[]._park.unlock()
        else:
            sleep(0.0005)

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
comptime _WAIT_INIT: UInt8 = 0
comptime _WAIT_DONE: UInt8 = 1
comptime _WAIT_PARKED: UInt8 = 2
comptime _WAIT_NOTIFYING: UInt8 = 3


@inline(.always)
def _signal_wait_park(
    mut done: Atomic[UInt8],
    park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]],
):
    var expected = _WAIT_INIT
    if done.compare_exchange[
        success_ordering=Ordering.acquire_release,
        failure_ordering=Ordering.acquire,
    ](expected, _WAIT_DONE):
        return
    if expected == _WAIT_PARKED:
        var exp_parked = _WAIT_PARKED
        if done.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.acquire,
        ](exp_parked, _WAIT_NOTIFYING):
            if case .some(p) = park:
                if p[].is_initialized():
                    p[].lock()
                    done.store[ordering=Ordering.release](_WAIT_DONE)
                    p[].broadcast()
                    p[].unlock()
                    return
            done.store[ordering=Ordering.release](_WAIT_DONE)


@inline(.always)
def _rt_is_done_or_teardown(
    mut done: Atomic[UInt8],
    force_teardown: Optional[MutPointer[Atomic[UInt8], MutUntrackedOrigin]],
) -> Bool:
    if done.load[ordering=Ordering.acquire]() == _WAIT_DONE:
        return True
    if case .some(ft) = force_teardown:
        return ft[].load[ordering=Ordering.acquire]() != UInt8(0)
    return False


@inline(.always)
def _rt_wait_done(
    clock: CalibratedClock,
    spin_budget_raw: UInt64,
    mut done: Atomic[UInt8],
    park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]] = None,
    park_count: Optional[MutPointer[Atomic[UInt64], MutUntrackedOrigin]] = None,
    force_teardown: Optional[
        MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    ] = None,
):
    """Adaptive time-bounded spin (~50 us) then OS `_PosixCondPark` wait for `done == _WAIT_DONE`.

    Avoids the ~38 us macOS `nanosleep` penalty on fast cross-thread wakes while
    parking cleanly on POSIX condvar (zero polling) for long-running tasks.
    """
    if _rt_is_done_or_teardown(done, force_teardown):
        return
    if not clock._use_os_fallback and spin_budget_raw > 0:
        var t0 = CalibratedClock.now_raw()
        while not _rt_is_done_or_teardown(done, force_teardown):
            if CalibratedClock.now_raw() - t0 < spin_budget_raw:
                cpu_relax()
            else:
                break
    else:
        var t0_ns = clock.now_ns()
        while not _rt_is_done_or_teardown(done, force_teardown):
            if clock.now_ns() - t0_ns < _RT_WAIT_SPIN_NS:
                cpu_relax()
            else:
                break
    if _rt_is_done_or_teardown(done, force_teardown):
        return
    if case .some(p) = park:
        if p[].is_initialized():
            p[].lock()
            var exp = _WAIT_INIT
            if done.compare_exchange[
                success_ordering=Ordering.acquire_release,
                failure_ordering=Ordering.acquire,
            ](exp, _WAIT_PARKED):
                while not _rt_is_done_or_teardown(done, force_teardown):
                    if case .some(pc) = park_count:
                        _ = pc[].fetch_add[ordering=Ordering.relaxed](UInt64(1))
                    p[].wait()
                p[].unlock()
                return
            p[].unlock()
            while not _rt_is_done_or_teardown(done, force_teardown):
                cpu_relax()
            return
    while not _rt_is_done_or_teardown(done, force_teardown):
        sleep(0.00002)


struct _RuntimeComputeTask[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) -> R,
](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var fn_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
    var poll_io_on_heartbeat: Bool
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var done: Atomic[UInt8]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        fn_ptr: MutOpaquePointer[MutUntrackedOrigin],
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
        poll_io_on_heartbeat: Bool = False,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_compute_cb[Self.P, Self.R, Self.F]
        )
        self.shard = shard
        self.fn_ptr = fn_ptr
        self.wait_park = wait_park
        self.poll_io_on_heartbeat = poll_io_on_heartbeat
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
    var ctx = task[].shard[].make_compute_ctx(task[].poll_io_on_heartbeat)
    var fp = task[].fn_ptr.unsafe_bitcast[F]()
    var out = fp[](ctx)
    task[].result.unsafe_ptr().unsafe_write(out^)
    task[].has_result = True
    hdr[].state = OpStateCode.DONE
    _signal_wait_park(task[].done, task[].wait_park)


struct _RuntimeComputeRaisesTask[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) raises -> R,
](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var fn_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
    var poll_io_on_heartbeat: Bool
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var err: MaybeUninit[Error]
    var has_err: Bool
    var done: Atomic[UInt8]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        fn_ptr: MutOpaquePointer[MutUntrackedOrigin],
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
        poll_io_on_heartbeat: Bool = False,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_compute_raises_cb[Self.P, Self.R, Self.F]
        )
        self.shard = shard
        self.fn_ptr = fn_ptr
        self.wait_park = wait_park
        self.poll_io_on_heartbeat = poll_io_on_heartbeat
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
    var ctx = task[].shard[].make_compute_ctx(task[].poll_io_on_heartbeat)
    var fp = task[].fn_ptr.unsafe_bitcast[F]()
    try:
        var out = fp[](ctx)
        task[].result.unsafe_ptr().unsafe_write(out^)
        task[].has_result = True
    except e:
        task[].err.unsafe_ptr().unsafe_write(e^)
        task[].has_err = True
    hdr[].state = OpStateCode.DONE
    _signal_wait_park(task[].done, task[].wait_park)


struct _RuntimeComputeBgTask[
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) -> R,
](not Movable):
    var header: IntrusiveOpHeader
    var fn_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var done: Atomic[UInt8]

    def __init__(
        out self,
        fn_ptr: MutOpaquePointer[MutUntrackedOrigin],
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_compute_bg_cb[Self.R, Self.F]
        )
        self.fn_ptr = fn_ptr
        self.wait_park = wait_park
        self.result = MaybeUninit[Self.R]()
        self.has_result = False
        self.done = Atomic[UInt8](0)

    def __deinit__(deinit self):
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        self.result^.unsafe_forget()


def _rt_compute_bg_cb[
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) -> R,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var task = hdr.unsafe_bitcast[_RuntimeComputeBgTask[R, F]]()
    var hb = Atomic[UInt8](0)
    var ss = Atomic[UInt](0)
    var ctx = ComputeCtx(
        Pointer(to=hb).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=ss).unsafe_origin_cast[MutUntrackedOrigin](),
        worker.shard_id,
    )
    var fp = task[].fn_ptr.unsafe_bitcast[F]()
    var out = fp[](ctx)
    task[].result.unsafe_ptr().unsafe_write(out^)
    task[].has_result = True
    deinit(hb^)
    deinit(ss^)
    hdr[].state = OpStateCode.DONE
    _signal_wait_park(task[].done, task[].wait_park)


struct _RuntimeComputeBgRaisesTask[
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) raises -> R,
](not Movable):
    var header: IntrusiveOpHeader
    var fn_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var err: MaybeUninit[Error]
    var has_err: Bool
    var done: Atomic[UInt8]

    def __init__(
        out self,
        fn_ptr: MutOpaquePointer[MutUntrackedOrigin],
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_compute_bg_raises_cb[Self.R, Self.F]
        )
        self.fn_ptr = fn_ptr
        self.wait_park = wait_park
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


def _rt_compute_bg_raises_cb[
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) raises -> R,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var task = hdr.unsafe_bitcast[_RuntimeComputeBgRaisesTask[R, F]]()
    var hb = Atomic[UInt8](0)
    var ss = Atomic[UInt](0)
    var ctx = ComputeCtx(
        Pointer(to=hb).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=ss).unsafe_origin_cast[MutUntrackedOrigin](),
        worker.shard_id,
    )
    var fp = task[].fn_ptr.unsafe_bitcast[F]()
    try:
        var out = fp[](ctx)
        task[].result.unsafe_ptr().unsafe_write(out^)
        task[].has_result = True
    except e:
        task[].err.unsafe_ptr().unsafe_write(e^)
        task[].has_err = True
    deinit(hb^)
    deinit(ss^)
    hdr[].state = OpStateCode.DONE
    _signal_wait_park(task[].done, task[].wait_park)


# === Runtime.block_on Stack-Pinned Bridge (2-Phase Atomic Handshake) ===


struct _RtBlockOnResult[V: Movable, E: Movable & Deinitable](not Movable):
    var value: MaybeUninit[Self.V]
    var err: MaybeUninit[Self.E]
    var has_value: Bool
    var has_err: Bool
    var stopped: Bool
    var phase: Atomic[UInt8]
    var done: Atomic[UInt8]
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]

    def __init__(
        out self,
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
    ):
        self.value = MaybeUninit[Self.V]()
        self.err = MaybeUninit[Self.E]()
        self.has_value = False
        self.has_err = False
        self.stopped = False
        self.phase = Atomic[UInt8](0)
        self.done = Atomic[UInt8](0)
        self.wait_park = wait_park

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
        if self.result[].phase.fetch_add[ordering=.acquire_release](
            UInt8(1)
        ) == UInt8(1):
            _signal_wait_park(self.result[].done, self.result[].wait_park)

    def set_error[
        ErrT: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: ErrT):
        comptime assert ErrT == Self.E, "RtBlockOnReceiver error type mismatch"
        self.result[].err.unsafe_ptr().unsafe_write(rebind_var[Self.E](err^))
        self.result[].has_err = True
        if self.result[].phase.fetch_add[ordering=.acquire_release](
            UInt8(1)
        ) == UInt8(1):
            _signal_wait_park(self.result[].done, self.result[].wait_park)

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.result[].stopped = True
        if self.result[].phase.fetch_add[ordering=.acquire_release](
            UInt8(1)
        ) == UInt8(1):
            _signal_wait_park(self.result[].done, self.result[].wait_park)


struct _RtBlockOnTask[S: Sender](not Movable):
    var header: IntrusiveOpHeader
    var sender_slot: MaybeUninit[Self.S]
    var has_sender: Bool
    var op_slot: PinnedSlot[
        Self.S.OpState[_RtBlockOnReceiver[Self.S.Value, Self.S.Error]]
    ]
    var has_op: Bool
    var result: _RtBlockOnResult[Self.S.Value, Self.S.Error]

    def __init__(
        out self,
        var sender: Self.S,
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(OpKind.TASK, _rt_block_on_cb[Self.S])
        self.sender_slot = MaybeUninit[Self.S](sender^)
        self.has_sender = True
        self.op_slot = PinnedSlot[
            Self.S.OpState[_RtBlockOnReceiver[Self.S.Value, Self.S.Error]]
        ]()
        self.has_op = False
        self.result = _RtBlockOnResult[Self.S.Value, Self.S.Error](wait_park)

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
    if t[].result.phase.fetch_add[ordering=.acquire_release](UInt8(1)) == UInt8(
        1
    ):
        _signal_wait_park(t[].result.done, t[].result.wait_park)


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
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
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
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_fiber_ret_ioerr_cb[Self.P, Self.R, Self.F]
        )
        self.shard = shard
        self.func = MaybeUninit[Self.F](func^)
        self.has_func = True
        self.usable_stack_bytes = usable_stack_bytes
        self.wait_park = wait_park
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


def _rt_fiber_ret_ioerr_entry[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises IoError -> R,
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var t = arg.unsafe_bitcast[_RtFiberRetIoErrTask[P, R, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[P]]()
    if t[].has_func:
        t[].has_func = False
        var fn_val = t[].func.unsafe_ptr().unsafe_take_pointee()
        try:
            var out = fn_val(io_ptr[])
            t[].result.unsafe_ptr().unsafe_write(out^)
            t[].has_result = True
        except err:
            t[].has_err = True
            t[].err_code = err.code
    t[].header.state = OpStateCode.DONE
    _signal_wait_park(t[].done, t[].wait_park)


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
    var exec = ensure_shard_fiber_executor[P](t[].shard[])
    try:
        _ = exec[].spawn_fiber(
            _rt_fiber_ret_ioerr_entry[P, R, F],
            hdr.unsafe_bitcast[NoneType](),
            None,
            t[].usable_stack_bytes,
        )
    except _:
        t[].has_err = True
        t[].err_code = IoError.NOMEM.code
        hdr[].state = OpStateCode.DONE
        _signal_wait_park(t[].done, t[].wait_park)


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
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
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
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_fiber_ret_err_cb[Self.P, Self.R, Self.F]
        )
        self.shard = shard
        self.func = MaybeUninit[Self.F](func^)
        self.has_func = True
        self.usable_stack_bytes = usable_stack_bytes
        self.wait_park = wait_park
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


def _rt_fiber_ret_err_entry[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) raises -> R,
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var t = arg.unsafe_bitcast[_RtFiberRetErrTask[P, R, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[P]]()
    if t[].has_func:
        t[].has_func = False
        var fn_val = t[].func.unsafe_ptr().unsafe_take_pointee()
        try:
            var out = fn_val(io_ptr[])
            t[].result.unsafe_ptr().unsafe_write(out^)
            t[].has_result = True
        except err:
            t[].err.unsafe_ptr().unsafe_write(err^)
            t[].has_err = True
    t[].header.state = OpStateCode.DONE
    _signal_wait_park(t[].done, t[].wait_park)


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
    var exec = ensure_shard_fiber_executor[P](t[].shard[])
    try:
        _ = exec[].spawn_fiber(
            _rt_fiber_ret_err_entry[P, R, F],
            hdr.unsafe_bitcast[NoneType](),
            None,
            t[].usable_stack_bytes,
        )
    except err:
        t[].err.unsafe_ptr().unsafe_write(err^)
        t[].has_err = True
        hdr[].state = OpStateCode.DONE
        _signal_wait_park(t[].done, t[].wait_park)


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
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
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
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_fiber_ret_pure_cb[Self.P, Self.R, Self.F]
        )
        self.shard = shard
        self.func = MaybeUninit[Self.F](func^)
        self.has_func = True
        self.usable_stack_bytes = usable_stack_bytes
        self.wait_park = wait_park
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


def _rt_fiber_ret_pure_entry[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut FiberIo[P]) -> R,
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var t = arg.unsafe_bitcast[_RtFiberRetPureTask[P, R, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[P]]()
    if t[].has_func:
        t[].has_func = False
        var fn_val = t[].func.unsafe_ptr().unsafe_take_pointee()
        var out = fn_val(io_ptr[])
        t[].result.unsafe_ptr().unsafe_write(out^)
        t[].has_result = True
    t[].header.state = OpStateCode.DONE
    _signal_wait_park(t[].done, t[].wait_park)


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
    var exec = ensure_shard_fiber_executor[P](t[].shard[])
    try:
        _ = exec[].spawn_fiber(
            _rt_fiber_ret_pure_entry[P, R, F],
            hdr.unsafe_bitcast[NoneType](),
            None,
            t[].usable_stack_bytes,
        )
    except _:
        t[].has_err = True
        t[].err_code = IoError.NOMEM.code
        hdr[].state = OpStateCode.DONE
        _signal_wait_park(t[].done, t[].wait_park)


struct _RtShutdownStopTask(not Movable):
    """Stack-pinned MPSC task that quiesces registered `StopSource`s on Shard 0's thread.
    """

    var header: IntrusiveOpHeader
    var sources_ptr: MutPointer[
        MutPointer[StopSource, MutUntrackedOrigin], MutUntrackedOrigin
    ]
    var count: Int
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
    var done: Atomic[UInt8]

    def __init__(
        out self,
        sources_ptr: MutPointer[
            MutPointer[StopSource, MutUntrackedOrigin], MutUntrackedOrigin
        ],
        count: Int,
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(OpKind.TASK, _rt_shutdown_stop_cb)
        self.sources_ptr = sources_ptr
        self.count = count
        self.wait_park = wait_park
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
    _signal_wait_park(t[].done, t[].wait_park)


struct StopSourceGuard[
    P: Proactor, rt_origin: MutOrigin, src_origin: MutOrigin
](Deinitable, not Movable):
    """RAII registration guard keeping `StopSource` alive and auto-unregistering on exit.

    Eliminates Mojo ASAP stack-UAF hazards on `register_stop_source`: origin
    tracking keeps `src` alive while the guard lives, and `__deinit__` /
    `__exit__` unregisters `src` from `Runtime` before `src` is destroyed.
    """

    var _rt: MutPointer[Runtime[Self.P], Self.rt_origin]
    var _src: MutPointer[StopSource, Self.src_origin]
    var _active: Bool

    def __init__(
        out self,
        ref[Self.rt_origin] rt: Runtime[Self.P],
        ref[Self.src_origin] src: StopSource,
    ):
        self._rt = Pointer(to=rt)
        self._src = Pointer(to=src)
        self._active = True
        self._rt[].register_stop_source(
            Pointer(to=self._src[]).unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def release(mut self):
        """Explicitly unregisters the `StopSource` early (idempotent)."""
        if self._active:
            self._active = False
            self._rt[].unregister_stop_source(
                Pointer(to=self._src[]).unsafe_origin_cast[MutUntrackedOrigin]()
            )

    def __enter__(mut self) -> MutPointer[StopSource, Self.src_origin]:
        return self._src

    def __exit__(mut self):
        self.release()

    def __deinit__(deinit self):
        if self._active:
            self._rt[].unregister_stop_source(
                Pointer(to=self._src[]).unsafe_origin_cast[MutUntrackedOrigin]()
            )


# ===-----------------------------------------------------------------------===#
# Multi-Shard FD Handoff (macOS `serve_all_shards`) & Shard Fiber Tasks (`1.3`)
# ===-----------------------------------------------------------------------===#


comptime _FdHandoffRing = RigtorpSpsc[Int32, 1024]


def _fd_handoff_wake_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var slot = hdr.unsafe_bitcast[_FdHandoffSlot]()
    var op_addr = slot[].wait_op_ptr.load[ordering=Ordering.acquire]()
    slot[].wait_op_ptr.store[ordering=Ordering.release](UInt(0))
    if op_addr != UInt(0):
        slot[].complete_wait_fn(
            MutOpaquePointer[MutUntrackedOrigin](
                unsafe_from_address=Int(op_addr)
            ),
            worker,
        )


def _noop_handoff_complete(
    op_opaque: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
):
    pass


@align(128)
struct _FdHandoffSlot(Defaultable, not Movable):
    """Zero-alloc SPSC FD handoff slot + Dekker wake for macOS `serve_all_shards`.
    """

    var wake_hdr: IntrusiveOpHeader
    var ring: _FdHandoffRing
    var waker: Optional[ShardWaker]
    var waiter_armed: Atomic[UInt8]
    var closed: Atomic[UInt8]
    var wait_op_ptr: Atomic[UInt]
    var complete_wait_fn: def(
        MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
    ) thin -> None

    def __init__(out self):
        self.wake_hdr = IntrusiveOpHeader(OpKind.TASK, _fd_handoff_wake_cb)
        self.ring = _FdHandoffRing()
        self.waker = None
        self.waiter_armed = Atomic[UInt8](0)
        self.closed = Atomic[UInt8](0)
        self.wait_op_ptr = Atomic[UInt](0)
        self.complete_wait_fn = _noop_handoff_complete

    def _notify_waiter(mut self):
        fence[ordering=Ordering.sequential]()
        var expected = UInt8(1)
        if self.waiter_armed.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.acquire,
        ](expected, UInt8(0)):
            if case .some(ref w) = self.waker:
                self.wake_hdr.next = None
                self.wake_hdr.state = OpStateCode.SUBMITTED
                w.wake_header(
                    Pointer(to=self.wake_hdr).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )

    def push_fd(mut self, fd: Int32) -> Bool:
        if not self.ring.try_push(fd):
            return False
        self._notify_waiter()
        return True

    def close(mut self):
        self.closed.store[ordering=Ordering.release](UInt8(1))
        self._notify_waiter()


def _fd_handoff_complete_typed[
    R: Receiver
](op_opaque: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle):
    op_opaque.unsafe_bitcast[_FdHandoffWaitOp[R]]()[]._on_woken(worker)


def _fd_handoff_stop_cb[
    R: Receiver
](ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle):
    ctx.unsafe_bitcast[_FdHandoffWaitOp[R]]()[]._on_stop(worker)


struct _FdHandoffWaitOp[R: Receiver](not Movable, OperationState):
    var _slot: MutPointer[_FdHandoffSlot, MutUntrackedOrigin]
    var _stop_tok: StopToken
    var _stop_cb: StopCallbackNode
    var _stop_armed: Bool
    var _cancel_pending: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

    def __init__(
        out self,
        slot: MutPointer[_FdHandoffSlot, MutUntrackedOrigin],
        var recv: Self.R,
    ):
        self._slot = slot
        self._stop_tok = StopToken()
        self._stop_cb = StopCallbackNode()
        self._stop_armed = False
        self._cancel_pending = False
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True
        self._pin = None

    def _disarm_stop(mut self):
        if self._stop_armed:
            self._stop_armed = False
            self._stop_tok.unregister_callback(
                Pointer(to=self._stop_cb).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
            )

    def _finish(mut self, mut worker: WorkerHandle, stopped: Bool):
        if not self._has_recv:
            return
        self._has_recv = False
        self._disarm_stop()
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        if stopped:
            r^.set_stopped(worker)
        else:
            r^.set_value(worker, None)

    def _on_woken(mut self, mut worker: WorkerHandle):
        self._finish(
            worker, self._cancel_pending or self._stop_tok.stop_requested()
        )

    def _on_stop(mut self, mut worker: WorkerHandle):
        self._stop_armed = False
        var expected = UInt8(1)
        if self._slot[].waiter_armed.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.acquire,
        ](expected, UInt8(0)):
            self._slot[].wait_op_ptr.store[ordering=Ordering.release](UInt(0))
            self._finish(worker, True)
        else:
            # Producer already claimed `waiter_armed` 1 -> 0 and is posting wake_hdr.
            self._cancel_pending = True

    def start(mut self, mut worker: WorkerHandle):
        var self_opaque = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self._pin = Optional(self_opaque)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self._has_recv:
                self._stop_tok = (
                    self._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
        if self._stop_tok.stop_requested():
            self._finish(worker, True)
            return
        if (
            not self._slot[].ring.is_empty()
            or self._slot[].closed.load[ordering=Ordering.acquire]() != 0
        ):
            self._finish(worker, False)
            return

        self._slot[].complete_wait_fn = _fd_handoff_complete_typed[Self.R]
        self._slot[].wait_op_ptr.store[ordering=Ordering.release](
            UInt(Int(self_opaque))
        )
        self._slot[].waiter_armed.store[ordering=Ordering.release](UInt8(1))
        if self._stop_tok.stop_possible():
            self._stop_cb.reset(_fd_handoff_stop_cb[Self.R], self_opaque)
            if self._stop_tok.register_callback(
                Pointer(to=self._stop_cb).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                worker,
            ):
                self._stop_armed = True
            else:
                # Stop triggered synchronously while registering; _on_stop ran.
                return

        fence[ordering=Ordering.sequential]()
        var ready = (
            not self._slot[].ring.is_empty()
            or self._slot[].closed.load[ordering=Ordering.acquire]() != 0
        )
        var stopped = self._stop_tok.stop_requested()
        if ready or stopped:
            var expected = UInt8(1)
            if self._slot[].waiter_armed.compare_exchange[
                success_ordering=Ordering.acquire_release,
                failure_ordering=Ordering.acquire,
            ](expected, UInt8(0)):
                self._slot[].wait_op_ptr.store[ordering=Ordering.release](
                    UInt(0)
                )
                self._finish(worker, stopped)
            elif stopped:
                self._cancel_pending = True

    def __deinit__(deinit self):
        self._disarm_stop()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._recv^)


struct _FdHandoffWaitSender(ComposableSender, StopAwareSender):
    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _FdHandoffWaitOp[R]

    var _slot: MutPointer[_FdHandoffSlot, MutUntrackedOrigin]

    def __init__(
        out self, slot: MutPointer[_FdHandoffSlot, MutUntrackedOrigin]
    ):
        self._slot = slot

    def __init__(out self, *, deinit move: Self):
        self._slot = move._slot

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = _FdHandoffWaitOp[R](self._slot, receiver^)


struct _RtDetachedFiberTask[
    P: Proactor,
    F: def(mut FiberIo[P]) raises -> None,
](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var func: MaybeUninit[Self.F]
    var has_func: Bool
    var usable_stack_bytes: Int
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
    var active_counter: Optional[MutPointer[Atomic[Int], MutUntrackedOrigin]]
    var counter_dec: Atomic[UInt8]
    var err: MaybeUninit[Error]
    var has_err: Bool
    var done: Atomic[UInt8]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        var func: Self.F,
        usable_stack_bytes: Int,
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
        active_counter: Optional[
            MutPointer[Atomic[Int], MutUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_detached_fiber_cb[Self.P, Self.F]
        )
        self.shard = shard
        self.func = MaybeUninit[Self.F](func^)
        self.has_func = True
        self.usable_stack_bytes = usable_stack_bytes
        self.wait_park = wait_park
        self.active_counter = active_counter
        self.counter_dec = Atomic[UInt8](UInt8(0))
        self.err = MaybeUninit[Error]()
        self.has_err = False
        self.done = Atomic[UInt8](0)

    def _dec_active(mut self):
        var expected = UInt8(0)
        if self.counter_dec.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](expected, UInt8(1)):
            if case .some(ac) = self.active_counter:
                _ = ac[].fetch_sub[ordering=Ordering.release](1)

    def __deinit__(deinit self):
        self._dec_active()
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_err:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.func^)
        forget_deinit(self.err^)


def _rt_detached_fiber_entry[
    P: Proactor,
    F: def(mut FiberIo[P]) raises -> None,
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var t = arg.unsafe_bitcast[_RtDetachedFiberTask[P, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[P]]()
    if t[].has_func:
        t[].has_func = False
        var fn_val = t[].func.unsafe_ptr().unsafe_take_pointee()
        try:
            fn_val(io_ptr[])
        except err:
            t[].err.unsafe_ptr().unsafe_write(err^)
            t[].has_err = True
    t[]._dec_active()
    t[].header.state = OpStateCode.DONE
    _signal_wait_park(t[].done, t[].wait_park)


def _rt_detached_fiber_cb[
    P: Proactor,
    F: def(mut FiberIo[P]) raises -> None,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var t = hdr.unsafe_bitcast[_RtDetachedFiberTask[P, F]]()
    var exec = ensure_shard_fiber_executor[P](t[].shard[])
    try:
        _ = exec[].spawn_fiber(
            _rt_detached_fiber_entry[P, F],
            hdr.unsafe_bitcast[NoneType](),
            None,
            t[].usable_stack_bytes,
        )
    except err:
        t[].err.unsafe_ptr().unsafe_write(err^)
        t[].has_err = True
        t[]._dec_active()
        hdr[].state = OpStateCode.DONE
        _signal_wait_park(t[].done, t[].wait_park)


struct ShardFiberHandle[
    P: Proactor,
    F: def(mut FiberIo[P]) raises -> None,
](Movable):
    """Non-blocking handle returned by `Runtime.spawn_fiber_on_shard` (`1.3`).

    Automatically joins on `__deinit__` if not explicitly `.join()`ed, so the
    owning heap task can never be freed while a worker shard is still executing.
    """

    var _task: Optional[OwnedPointer[_RtDetachedFiberTask[Self.P, Self.F]]]
    var _clock: CalibratedClock
    var _spin_raw: UInt64
    var _wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
    var _force_teardown: Optional[ArcPointer[Atomic[UInt8]]]

    def __init__(
        out self,
        var task: OwnedPointer[_RtDetachedFiberTask[Self.P, Self.F]],
        clock: CalibratedClock,
        spin_raw: UInt64,
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
        force_teardown: Optional[ArcPointer[Atomic[UInt8]]] = None,
    ):
        self._task = Optional(task^)
        self._clock = clock
        self._spin_raw = spin_raw
        self._wait_park = wait_park
        self._force_teardown = force_teardown.copy()

    def __init__(out self, *, deinit move: Self):
        self._task = move._task^
        self._clock = move._clock
        self._spin_raw = move._spin_raw
        self._wait_park = move._wait_park
        self._force_teardown = move._force_teardown^

    @inline(.always)
    def is_done(self) -> Bool:
        if case .some(ref t) = self._task:
            return t[].done.load[ordering=Ordering.acquire]() == _WAIT_DONE
        return True

    def _ft_ptr(
        self,
    ) -> Optional[MutPointer[Atomic[UInt8], MutUntrackedOrigin]]:
        if case .some(ref ft) = self._force_teardown:
            return Optional(
                Pointer(to=ft[]).unsafe_origin_cast[MutUntrackedOrigin]()
            )
        return None

    def join(deinit self) raises:
        var ft_ptr = self._ft_ptr()
        if case .some(var t) = self._task^:
            _rt_wait_done(
                self._clock,
                self._spin_raw,
                t[].done,
                self._wait_park,
                force_teardown=ft_ptr,
            )
            if t[].has_err:
                t[].has_err = False
                var err = t[].err.unsafe_ptr().unsafe_take_pointee()
                deinit(t^)
                raise err^
            deinit(t^)

    def __deinit__(deinit self):
        var ft_ptr = self._ft_ptr()
        if case .some(var t) = self._task^:
            _rt_wait_done(
                self._clock,
                self._spin_raw,
                t[].done,
                self._wait_park,
                force_teardown=ft_ptr,
            )
            deinit(t^)


struct _RtShardFiberTask[
    P: Proactor,
    F: def(mut FiberIo[P], Int, StopToken) raises -> None,
](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var fn_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var shard_idx: Int
    var stop_tok: StopToken
    var usable_stack_bytes: Int
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
    var err: MaybeUninit[Error]
    var has_err: Bool
    var done: Atomic[UInt8]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        fn_ptr: MutOpaquePointer[MutUntrackedOrigin],
        shard_idx: Int,
        stop_tok: StopToken,
        usable_stack_bytes: Int,
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_shard_fiber_cb[Self.P, Self.F]
        )
        self.shard = shard
        self.fn_ptr = fn_ptr
        self.shard_idx = shard_idx
        self.stop_tok = stop_tok.copy()
        self.usable_stack_bytes = usable_stack_bytes
        self.wait_park = wait_park
        self.err = MaybeUninit[Error]()
        self.has_err = False
        self.done = Atomic[UInt8](0)

    def __deinit__(deinit self):
        if self.has_err:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.err^)


def _rt_shard_fiber_entry[
    P: Proactor,
    F: def(mut FiberIo[P], Int, StopToken) raises -> None,
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var t = arg.unsafe_bitcast[_RtShardFiberTask[P, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[P]]()
    var fp = t[].fn_ptr
    var sid = t[].shard_idx
    var tok = t[].stop_tok.copy()
    try:
        fp.unsafe_bitcast[F]()[](io_ptr[], sid, tok)
    except err:
        t[].err.unsafe_ptr().unsafe_write(err^)
        t[].has_err = True
    t[].header.state = OpStateCode.DONE
    _signal_wait_park(t[].done, t[].wait_park)


def _rt_shard_fiber_cb[
    P: Proactor,
    F: def(mut FiberIo[P], Int, StopToken) raises -> None,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var t = hdr.unsafe_bitcast[_RtShardFiberTask[P, F]]()
    var exec = ensure_shard_fiber_executor[P](t[].shard[])
    try:
        _ = exec[].spawn_fiber(
            _rt_shard_fiber_entry[P, F],
            hdr.unsafe_bitcast[NoneType](),
            None,
            t[].usable_stack_bytes,
        )
    except err:
        t[].err.unsafe_ptr().unsafe_write(err^)
        t[].has_err = True
        hdr[].state = OpStateCode.DONE
        _signal_wait_park(t[].done, t[].wait_park)


struct _RtServeShared(Defaultable, not Movable):
    """Cross-shard coordination block for `Runtime.serve_all_shards`."""

    var bound_addr: SockAddr
    var bound_ready: Atomic[UInt8]
    var bound_failed: Atomic[UInt8]
    var shards_bound: Atomic[Int]
    var active_shards: Atomic[Int]
    var total_accepted: Atomic[UInt64]
    var total_shed: Atomic[UInt64]

    def __init__(out self):
        self.bound_addr = SockAddr()
        self.bound_ready = Atomic[UInt8](0)
        self.bound_failed = Atomic[UInt8](0)
        self.shards_bound = Atomic[Int](0)
        self.active_shards = Atomic[Int](0)
        self.total_accepted = Atomic[UInt64](0)
        self.total_shed = Atomic[UInt64](0)


struct _RtServeShardTask[
    P: Proactor,
    H: def(mut FiberIo[P], var TcpStream, Int, StopToken) raises -> None,
](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var handler_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var shared: MutPointer[_RtServeShared, MutUntrackedOrigin]
    var handoff_ptrs: Optional[
        MutPointer[
            MutPointer[_FdHandoffSlot, MutUntrackedOrigin],
            MutUntrackedOrigin,
        ]
    ]
    var num_shards: Int
    var shard_idx: Int
    var addr: SockAddr
    var backlog: Int32
    var stop_tok: StopToken
    var usable_stack_bytes: Int
    var use_mac_handoff: Bool
    var wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
    var err: MaybeUninit[Error]
    var has_err: Bool
    var done: Atomic[UInt8]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        handler_ptr: MutOpaquePointer[MutUntrackedOrigin],
        shared: MutPointer[_RtServeShared, MutUntrackedOrigin],
        handoff_ptrs: Optional[
            MutPointer[
                MutPointer[_FdHandoffSlot, MutUntrackedOrigin],
                MutUntrackedOrigin,
            ]
        ],
        num_shards: Int,
        shard_idx: Int,
        addr: SockAddr,
        backlog: Int32,
        stop_tok: StopToken,
        usable_stack_bytes: Int,
        use_mac_handoff: Bool,
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _rt_serve_shard_cb[Self.P, Self.H]
        )
        self.shard = shard
        self.handler_ptr = handler_ptr
        self.shared = shared
        self.handoff_ptrs = handoff_ptrs
        self.num_shards = num_shards
        self.shard_idx = shard_idx
        self.addr = addr.copy()
        self.backlog = backlog
        self.stop_tok = stop_tok.copy()
        self.usable_stack_bytes = usable_stack_bytes
        self.use_mac_handoff = use_mac_handoff
        self.wait_park = wait_park
        self.err = MaybeUninit[Error]()
        self.has_err = False
        self.done = Atomic[UInt8](0)

    def __deinit__(deinit self):
        if self.has_err:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.err^)


def _rt_serve_shard_run[
    P: Proactor,
    H: def(mut FiberIo[P], var TcpStream, Int, StopToken) raises -> None,
](
    mut sio: FiberIo[P],
    t: MutPointer[_RtServeShardTask[P, H], MutUntrackedOrigin],
) raises:
    var shard_ptr = t[].shard
    var hp = t[].handler_ptr
    var sh = t[].shared
    var hptrs = t[].handoff_ptrs
    var n_shards = t[].num_shards
    var sid = t[].shard_idx
    var bind_addr_ptr = Pointer(to=t[].addr).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var backlog = t[].backlog
    var tok_ptr = Pointer(to=t[].stop_tok).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var stack_bytes = t[].usable_stack_bytes
    var use_mac = t[].use_mac_handoff

    var tok = tok_ptr[].copy()
    var cap = shard_ptr[].limits.connection_cap()
    var conn_grp = IoGroup.for_io(sio)
    if cap > 0:
        conn_grp.set_max_concurrency(cap)

    if use_mac and sid > 0:
        # macOS worker shard: receive accepted FDs handed off from Shard 0.
        var my_slot = hptrs.value().unsafe_offset(sid)[]
        _ = sh[].shards_bound.fetch_add[ordering=Ordering.release](1)
        comptime if CompilationTarget.is_macos() and P != SimProactor:
            while True:
                var drained_any = False
                while case .some(fd) = my_slot[].ring.try_pop():
                    drained_any = True
                    if tok.stop_requested():
                        try:
                            sio.io_close(fd)
                        except _:
                            pass
                        continue
                    if not shard_ptr[].within_slab_limit():
                        _ = sh[].total_shed.fetch_add[
                            ordering=Ordering.relaxed
                        ](UInt64(1))
                        try:
                            sio.io_close(fd)
                        except _:
                            pass
                        continue
                    var conn = TcpStream.from_fd(fd)

                    def _conn_entry(
                        mut cio: FiberIo[P], var c: TcpStream
                    ) raises {imm hp, imm sid, imm tok_ptr}:
                        try:
                            hp.unsafe_bitcast[H]()[](
                                cio, c^, sid, tok_ptr[].copy()
                            )
                        except _:
                            pass

                    conn_grp.spawn(sio, conn^, _conn_entry, stack_bytes)
                    _ = conn_grp.reap_completed(sio.worker())
                if (
                    tok.stop_requested()
                    or my_slot[].closed.load[ordering=Ordering.acquire]() != 0
                ):
                    while case .some(rem_fd) = my_slot[].ring.try_pop():
                        try:
                            sio.io_close(rem_fd)
                        except _:
                            pass
                    break
                if not drained_any:
                    try:
                        sio.async_op_stoppable(
                            _FdHandoffWaitSender(my_slot), tok
                        )
                    except err:
                        if err == IoError.STOPPED or err == IoError.CANCELED:
                            break
                        break
        _ = conn_grp^.wait_all(sio)
        return

    # Listener shard:
    # - Linux SO_REUSEPORT: Shard 0 binds first (resolving port 0), then
    #   shards 1..N-1 bind the resolved port with SO_REUSEPORT.
    # - macOS / single-shard / SimProactor: Shard 0 binds and either handles
    #   all connections or hands off round-robin to shards 1..N-1.
    var target_addr = bind_addr_ptr[].copy()
    if not use_mac and sid > 0:
        while (
            sh[].bound_ready.load[ordering=Ordering.acquire]() == 0
            and sh[].bound_failed.load[ordering=Ordering.acquire]() == 0
            and not tok.stop_requested()
        ):
            sio.io_sleep_ns(UInt64(200_000))
        if (
            sh[].bound_failed.load[ordering=Ordering.acquire]() != 0
            or tok.stop_requested()
        ):
            _ = conn_grp^.wait_all(sio)
            return
        target_addr = sh[].bound_addr.copy()

    var listener: TcpListener
    try:
        listener = TcpListener.bind(
            sio, target_addr, reuse_port=True, backlog=backlog
        )
    except err:
        if sid == 0:
            sh[].bound_failed.store[ordering=Ordering.release](UInt8(1))
            if use_mac:
                if case .some(ptrs) = hptrs:
                    for k in range(1, n_shards):
                        ptrs.unsafe_offset(k)[][].close()
        _ = conn_grp^.wait_all(sio)
        raise err.to_error()

    if sid == 0:
        try:
            sh[].bound_addr = listener.local_addr()
        except _:
            sh[].bound_addr = listener.addr.copy()
        sh[].bound_ready.store[ordering=Ordering.release](UInt8(1))
    _ = sh[].shards_bound.fetch_add[ordering=Ordering.release](1)

    var rr = 0
    with listener^.closing(sio) as l:
        while not tok.stop_requested():
            var stream: TcpStream
            try:
                stream = l[].accept_resilient(sio, tok)
            except err:
                if err == IoError.STOPPED or err == IoError.CANCELED:
                    break
                raise err.to_error()

            _ = sh[].total_accepted.fetch_add[ordering=Ordering.relaxed](
                UInt64(1)
            )

            var handed_off = False
            comptime if CompilationTarget.is_macos() and P != SimProactor:
                if use_mac and n_shards > 1:
                    var dst = rr % n_shards
                    rr += 1
                    if dst > 0:
                        if case .some(ptrs) = hptrs:
                            var raw_fd = stream.fd
                            if ptrs.unsafe_offset(dst)[][].push_fd(raw_fd):
                                handed_off = True

            if not handed_off:
                if not shard_ptr[].within_slab_limit():
                    _ = sh[].total_shed.fetch_add[ordering=Ordering.relaxed](
                        UInt64(1)
                    )
                    try:
                        stream^.close(sio)
                    except _:
                        pass
                    continue

                def _local_conn_entry(
                    mut cio: FiberIo[P], var c: TcpStream
                ) raises {imm hp, imm sid, imm tok_ptr}:
                    try:
                        hp.unsafe_bitcast[H]()[](cio, c^, sid, tok_ptr[].copy())
                    except _:
                        pass

                conn_grp.spawn(sio, stream^, _local_conn_entry, stack_bytes)
                _ = conn_grp.reap_completed(sio.worker())

    if sid == 0 and use_mac:
        if case .some(ptrs) = hptrs:
            for k in range(1, n_shards):
                ptrs.unsafe_offset(k)[][].close()
    _ = conn_grp^.wait_all(sio)


def _rt_serve_shard_entry[
    P: Proactor,
    H: def(mut FiberIo[P], var TcpStream, Int, StopToken) raises -> None,
](
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
):
    var t = arg.unsafe_bitcast[_RtServeShardTask[P, H]]()
    var io_ptr = io_opaque.unsafe_bitcast[FiberIo[P]]()
    var sh = t[].shared
    try:
        _rt_serve_shard_run[P, H](io_ptr[], t)
    except err:
        t[].err.unsafe_ptr().unsafe_write(err^)
        t[].has_err = True
    _ = sh[].active_shards.fetch_sub[ordering=Ordering.release](1)
    t[].header.state = OpStateCode.DONE
    _signal_wait_park(t[].done, t[].wait_park)


def _rt_serve_shard_cb[
    P: Proactor,
    H: def(mut FiberIo[P], var TcpStream, Int, StopToken) raises -> None,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var t = hdr.unsafe_bitcast[_RtServeShardTask[P, H]]()
    var sh = t[].shared
    var stack_bytes = t[].usable_stack_bytes

    _ = sh[].active_shards.fetch_add[ordering=Ordering.relaxed](1)
    var exec = ensure_shard_fiber_executor[P](t[].shard[])
    try:
        _ = exec[].spawn_fiber(
            _rt_serve_shard_entry[P, H],
            hdr.unsafe_bitcast[NoneType](),
            None,
            stack_bytes,
        )
    except err:
        t[].err.unsafe_ptr().unsafe_write(err^)
        t[].has_err = True
        _ = sh[].active_shards.fetch_sub[ordering=Ordering.release](1)
        hdr[].state = OpStateCode.DONE
        _signal_wait_park(t[].done, t[].wait_park)


struct _RtServeState[
    P: Proactor,
    H: def(mut FiberIo[P], var TcpStream, Int, StopToken) raises -> None,
](not Movable):
    var handler: MaybeUninit[Self.H]
    var has_handler: Bool
    var shared: _RtServeShared
    var handoff_slots: List[OwnedPointer[_FdHandoffSlot]]
    var handoff_ptrs: List[MutPointer[_FdHandoffSlot, MutUntrackedOrigin]]
    var tasks: List[OwnedPointer[_RtServeShardTask[Self.P, Self.H]]]
    var active_counter: MutPointer[Atomic[Int], MutUntrackedOrigin]
    var stop_src: MutPointer[MultiShardStopSource, MutUntrackedOrigin]
    var n_active: Int
    var decremented: Bool

    def __init__(
        out self,
        var handler: Self.H,
        active_counter: MutPointer[Atomic[Int], MutUntrackedOrigin],
        stop_src: MutPointer[MultiShardStopSource, MutUntrackedOrigin],
        n_active: Int,
    ):
        self.handler = MaybeUninit[Self.H](handler^)
        self.has_handler = True
        self.shared = _RtServeShared()
        self.handoff_slots = List[OwnedPointer[_FdHandoffSlot]](
            capacity=n_active
        )
        self.handoff_ptrs = List[
            MutPointer[_FdHandoffSlot, MutUntrackedOrigin]
        ](capacity=n_active)
        self.tasks = List[OwnedPointer[_RtServeShardTask[Self.P, Self.H]]](
            capacity=n_active
        )
        self.active_counter = active_counter
        self.stop_src = stop_src
        self.n_active = n_active
        self.decremented = False

    def _mark_decremented(mut self):
        if not self.decremented:
            self.decremented = True
            _ = self.active_counter[].fetch_sub[ordering=Ordering.release](
                self.n_active
            )

    def __deinit__(deinit self):
        if self.has_handler:
            self.handler.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.handler^)


struct MultiShardServer[
    P: Proactor,
    H: def(mut FiberIo[P], var TcpStream, Int, StopToken) raises -> None,
](Movable):
    """Non-blocking handle for a running multi-shard TCP server (`1.3`).

    Listeners are already bound across all active shards when returned by
    `Runtime.start_serving_all_shards`. Call `rt.request_stop()` / `rt.drain()`
    and `srv^.wait()` for graceful shutdown; dropping `MultiShardServer`
    automatically triggers multi-shard stop and joins all shard accept loops
    so exceptions never deadlock or leave dangling tasks.
    """

    var _state: Optional[OwnedPointer[_RtServeState[Self.P, Self.H]]]
    var _clock: CalibratedClock
    var _spin_raw: UInt64
    var _wait_park: Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]
    var _force_teardown: Optional[ArcPointer[Atomic[UInt8]]]

    def __init__(
        out self,
        var state: OwnedPointer[_RtServeState[Self.P, Self.H]],
        clock: CalibratedClock,
        spin_raw: UInt64,
        wait_park: Optional[
            MutPointer[_PosixCondPark, MutUntrackedOrigin]
        ] = None,
        force_teardown: Optional[ArcPointer[Atomic[UInt8]]] = None,
    ):
        self._state = Optional(state^)
        self._clock = clock
        self._spin_raw = spin_raw
        self._wait_park = wait_park
        self._force_teardown = force_teardown.copy()

    def __init__(out self, *, deinit move: Self):
        self._state = move._state^
        self._clock = move._clock
        self._spin_raw = move._spin_raw
        self._wait_park = move._wait_park
        self._force_teardown = move._force_teardown^

    def _ft_ptr(
        self,
    ) -> Optional[MutPointer[Atomic[UInt8], MutUntrackedOrigin]]:
        if case .some(ref ft) = self._force_teardown:
            return Optional(
                Pointer(to=ft[]).unsafe_origin_cast[MutUntrackedOrigin]()
            )
        return None

    def local_addr(self) -> SockAddr:
        if case .some(ref st) = self._state:
            return st[].shared.bound_addr.copy()
        return SockAddr()

    @inline(.always)
    def total_accepted(self) -> UInt64:
        if case .some(ref st) = self._state:
            return st[].shared.total_accepted.load[ordering=Ordering.acquire]()
        return UInt64(0)

    @inline(.always)
    def total_shed(self) -> UInt64:
        if case .some(ref st) = self._state:
            return st[].shared.total_shed.load[ordering=Ordering.acquire]()
        return UInt64(0)

    @inline(.always)
    def active_shards(self) -> Int:
        if case .some(ref st) = self._state:
            return st[].shared.active_shards.load[ordering=Ordering.acquire]()
        return 0

    def wait(deinit self) raises:
        """Waits for all shard server loops to drain and exit."""
        var ft_ptr = self._ft_ptr()
        if case .some(var st) = self._state^:
            for i in range(len(st[].tasks)):
                _rt_wait_done(
                    self._clock,
                    self._spin_raw,
                    st[].tasks[i][].done,
                    self._wait_park,
                    force_teardown=ft_ptr,
                )
            st[]._mark_decremented()
            for i in range(len(st[].tasks)):
                if st[].tasks[i][].has_err:
                    st[].tasks[i][].has_err = False
                    var err = (
                        st[].tasks[i][].err.unsafe_ptr().unsafe_take_pointee()
                    )
                    deinit(st^)
                    raise err^
            deinit(st^)

    def __deinit__(deinit self):
        var ft_ptr = self._ft_ptr()
        if case .some(var st) = self._state^:
            _ = st[].stop_src[].request_stop()
            for i in range(len(st[].tasks)):
                _rt_wait_done(
                    self._clock,
                    self._spin_raw,
                    st[].tasks[i][].done,
                    self._wait_park,
                    force_teardown=ft_ptr,
                )
            st[]._mark_decremented()
            deinit(st^)


# ===-----------------------------------------------------------------------===#
# Generalized Multi-Shard TCP Acceptor (`ShardedTcpListener` / `ShardTcpAcceptor`)
# ===-----------------------------------------------------------------------===#


struct _ShardedTcpShared(not Movable):
    """Cross-shard listener bind barrier & macOS Shard-0 `RigtorpSpsc` FD handoff state.
    """

    var addr: SockAddr
    var reuse_port: Bool
    var backlog: Int32
    var n_shards: Int
    var use_mac_handoff: Bool
    var bound_addr: SockAddr
    var bound_ready: Atomic[UInt8]
    var bound_failed: Atomic[UInt8]
    var shards_ready: Atomic[Int]
    var total_accepted: Atomic[UInt64]
    var handoff_slots: List[OwnedPointer[_FdHandoffSlot]]
    var bound_notifies: List[OwnedPointer[Notify]]
    var shard_wakers: List[ShardWaker]
    var on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]]
    var ready_flag: Optional[MutPointer[Atomic[UInt8], MutUntrackedOrigin]]

    def __init__(
        out self,
        addr: SockAddr,
        reuse_port: Bool,
        backlog: Int32,
        n_shards: Int,
        use_mac_handoff: Bool,
        var shard_wakers: List[ShardWaker],
        on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]],
        ready_flag: Optional[MutPointer[Atomic[UInt8], MutUntrackedOrigin]],
    ):
        self.addr = addr.copy()
        self.reuse_port = reuse_port
        self.backlog = backlog
        self.n_shards = n_shards
        self.use_mac_handoff = use_mac_handoff
        self.bound_addr = addr.copy()
        self.bound_ready = Atomic[UInt8](UInt8(0))
        self.bound_failed = Atomic[UInt8](UInt8(0))
        self.shards_ready = Atomic[Int](0)
        self.total_accepted = Atomic[UInt64](UInt64(0))
        self.handoff_slots = List[OwnedPointer[_FdHandoffSlot]](
            capacity=n_shards
        )
        self.bound_notifies = List[OwnedPointer[Notify]](capacity=n_shards)
        self.shard_wakers = shard_wakers^
        self.on_bound = on_bound
        self.ready_flag = ready_flag

        for i in range(n_shards):

            def _mk_slot() -> _FdHandoffSlot:
                return _FdHandoffSlot()

            var hs = OwnedPointer[_FdHandoffSlot](init_with=_mk_slot)
            if i < len(self.shard_wakers):
                hs[].waker = Optional(self.shard_wakers[i].copy())
            self.handoff_slots.append(hs^)

            def _mk_notify() -> Notify:
                return Notify()

            self.bound_notifies.append(
                OwnedPointer[Notify](init_with=_mk_notify)
            )

    def _mark_shard_ready(mut self):
        var prev = self.shards_ready.fetch_add[ordering=Ordering.sequential](1)
        if prev + 1 == self.n_shards:
            if case .some(bp) = self.on_bound:
                bp[] = self.bound_addr.copy()
            if case .some(rf) = self.ready_flag:
                fence[ordering=Ordering.sequential]()
                rf[].store[ordering=Ordering.release](UInt8(1))

    def _notify_bind_done(mut self):
        for k in range(1, self.n_shards):
            self.bound_notifies[k][].notify_one()

    def _signal_bind_failed(mut self):
        self.bound_failed.store[ordering=Ordering.release](UInt8(1))
        for k in range(1, self.n_shards):
            self.bound_notifies[k][].notify_one()
            self.handoff_slots[k][].close()


struct ShardTcpAcceptor(Movable):
    """Per-shard TCP acceptor yielding `(TcpStream, SockAddr)` on every P-core shard.

    - On Linux (`SO_REUSEPORT`): accepts directly from this shard's listener.
    - On macOS (`kqueue`, `n_shards > 1`): Shard 0 accepts and distributes FDs
      round-robin via zero-alloc `RigtorpSpsc` + Dekker wakeups; Shards `1..N-1`
      receive handed-off connections seamlessly from `.accept(io, stop_token)`.
    """

    var _shared: MutPointer[_ShardedTcpShared, MutUntrackedOrigin]
    var _shard_idx: Int
    var _is_handoff_worker: Bool
    var _listener: Optional[TcpListener]
    var _rr: Int
    var _closed: Bool

    def __init__(
        out self,
        shared: MutPointer[_ShardedTcpShared, MutUntrackedOrigin],
        shard_idx: Int,
        is_handoff_worker: Bool,
        var listener: Optional[TcpListener],
    ):
        self._shared = shared
        self._shard_idx = shard_idx
        self._is_handoff_worker = is_handoff_worker
        self._listener = listener^
        self._rr = 0
        self._closed = False

    def __init__(out self, *, deinit move: Self):
        self._shared = move._shared
        self._shard_idx = move._shard_idx
        self._is_handoff_worker = move._is_handoff_worker
        self._listener = move._listener^
        self._rr = move._rr
        self._closed = move._closed

    @inline(.always)
    def shard_idx(self) -> Int:
        return self._shard_idx

    @inline(.always)
    def local_addr(self) -> SockAddr:
        return self._shared[].bound_addr.copy()

    def accept[
        I: Io
    ](
        mut self,
        mut io: I,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Tuple[TcpStream, SockAddr]:
        """Accepts the next `(TcpStream, peer_addr)` destined for this shard."""
        if self._closed:
            raise IoError.BADF
        if stop_token.stop_requested():
            raise IoError.STOPPED

        if self._is_handoff_worker:
            var slot_ptr = Pointer(
                to=self._shared[].handoff_slots[self._shard_idx][]
            ).unsafe_origin_cast[MutUntrackedOrigin]()
            while True:
                if case .some(fd) = slot_ptr[].ring.try_pop():
                    if stop_token.stop_requested():
                        try:
                            io.io_close(fd)
                        except _:
                            pass
                        continue
                    var stream = TcpStream.from_fd(fd)
                    var peer = SockAddr()
                    try:
                        peer = stream.peer_addr(io)
                    except _:
                        pass
                    return (stream^, peer^)

                if (
                    stop_token.stop_requested()
                    or slot_ptr[].closed.load[ordering=Ordering.acquire]() != 0
                ):
                    while case .some(rem_fd) = slot_ptr[].ring.try_pop():
                        try:
                            io.io_close(rem_fd)
                        except _:
                            pass
                    raise IoError.STOPPED

                io.async_op_stoppable(
                    _FdHandoffWaitSender(slot_ptr), stop_token
                )

        if not self._listener:
            raise IoError.BADF
        var use_mac = self._shared[].use_mac_handoff
        var n_shards = self._shared[].n_shards
        while True:
            if stop_token.stop_requested():
                raise IoError.STOPPED
            var stream = self._listener.value().accept_resilient(io, stop_token)
            _ = self._shared[].total_accepted.fetch_add[
                ordering=Ordering.relaxed
            ](UInt64(1))
            if use_mac and n_shards > 1 and self._shard_idx == 0:
                var dst = self._rr % n_shards
                self._rr += 1
                if dst > 0:
                    var raw_fd = stream.fd
                    if self._shared[].handoff_slots[dst][].push_fd(raw_fd):
                        continue
            var peer = SockAddr()
            try:
                peer = stream.peer_addr(io)
            except _:
                pass
            return (stream^, peer^)

    @inline(.always)
    def closing[
        io_origin: MutOrigin, //, I: Io
    ](var self, ref[io_origin] io: I) -> ClosingShardTcpAcceptor[
        io_origin=io_origin, I=I
    ]:
        """Moves this acceptor into a linear `with` guard closing listeners & rings on exit.
        """
        return ClosingShardTcpAcceptor[io_origin=io_origin, I=I](self^, io)

    def close[I: Io](deinit self, mut io: I) raises IoError:
        if self._closed:
            return
        if self._shard_idx == 0 and self._shared[].use_mac_handoff:
            for k in range(1, self._shared[].n_shards):
                self._shared[].handoff_slots[k][].close()
        if self._is_handoff_worker:
            var slot_ptr = Pointer(
                to=self._shared[].handoff_slots[self._shard_idx][]
            ).unsafe_origin_cast[MutUntrackedOrigin]()
            while case .some(rem_fd) = slot_ptr[].ring.try_pop():
                try:
                    io.io_close(rem_fd)
                except _:
                    pass
        if case .some(var l) = self._listener^:
            l^.close(io)


struct ShardTcpAcceptorHandle[origin: MutOrigin](TrivialRegisterPassable):
    """Zero-cost 8-byte `[]`-free forwarding view over a guarded `ShardTcpAcceptor`.
    """

    var _ptr: MutPointer[ShardTcpAcceptor, Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[ShardTcpAcceptor, Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] ShardTcpAcceptor:
        return self._ptr[]

    @inline(.always)
    def shard_idx(self) -> Int:
        return self._ptr[].shard_idx()

    @inline(.always)
    def local_addr(self) -> SockAddr:
        return self._ptr[].local_addr()

    @inline(.always)
    def accept[
        I: Io
    ](
        self, mut io: I, stop_token: StopToken = StopToken()
    ) raises IoError -> Tuple[TcpStream, SockAddr]:
        return self._ptr[].accept(io, stop_token)


struct ClosingShardTcpAcceptor[io_origin: MutOrigin, //, I: Io](
    not Deinitable else (
        "ClosingShardTcpAcceptor must be consumed via a `with` statement or"
        " `.close()`"
    ),
    Movable,
):
    """Linear (`not Deinitable`), origin-tracked `with` guard for `ShardTcpAcceptor`.
    """

    var acceptor: ShardTcpAcceptor
    var _io: MutPointer[Self.I, Self.io_origin]

    @inline(.always)
    def __init__(
        out self,
        var acceptor: ShardTcpAcceptor,
        ref[Self.io_origin] io: Self.I,
    ):
        self.acceptor = acceptor^
        self._io = Pointer(to=io)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> ShardTcpAcceptorHandle[origin_of(self.acceptor)] __accesses(
        none Self.io_origin
    ):
        return ShardTcpAcceptorHandle[origin_of(self.acceptor)](
            Pointer(to=self.acceptor)
        )

    @inline(.always)
    def __exit__(deinit self):
        try:
            self.acceptor^.close(self._io[])
        except _:
            pass

    @inline(.always)
    def close(deinit self) raises IoError:
        self.acceptor^.close(self._io[])


struct ShardedTcpListener(Movable):
    """Reusable multi-shard TCP bind barrier & accept coordinator (`perno.spi`).

    Absorbs Linux `SO_REUSEPORT` port-0 bind coordination and macOS Shard-0
    `RigtorpSpsc` FD handoff so higher-level servers (`perno-http`, `perno-tls`,
    custom TCP protocols) can run their own shard-local state & off-loop TLS
    handshakes over `(TcpStream, SockAddr)` without duplicating platform
    distribution logic.
    """

    var _shared: OwnedPointer[_ShardedTcpShared]

    def __init__(out self, var shared: OwnedPointer[_ShardedTcpShared]):
        self._shared = shared^

    def __init__(out self, *, deinit move: Self):
        self._shared = move._shared^

    @staticmethod
    def create[
        P: Proactor
    ](
        mut rt: Runtime[P],
        addr: SockAddr,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
        on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]] = None,
        ready_flag: Optional[
            MutPointer[Atomic[UInt8], MutUntrackedOrigin]
        ] = None,
    ) -> ShardedTcpListener:
        """Creates a `ShardedTcpListener` configured for `rt`'s active P-core shards.
        """
        var n_shards = rt.num_p_shards() if rt._started else 1
        if n_shards < 1:
            n_shards = 1
        var use_mac = False
        comptime if CompilationTarget.is_macos() and P != SimProactor:
            use_mac = n_shards > 1
        var wakers = List[ShardWaker](capacity=n_shards)
        for i in range(n_shards):
            wakers.append(rt.waker(i))
        var wakers_box = MaybeUninit[List[ShardWaker]](wakers^)
        var wakers_ptr = wakers_box.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var a_copy = addr.copy()
        var a_ptr = Pointer(to=a_copy).unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk_shared() {
            imm a_ptr,
            imm reuse_port,
            imm backlog,
            imm n_shards,
            imm use_mac,
            imm wakers_ptr,
            imm on_bound,
            imm ready_flag,
        } -> _ShardedTcpShared:
            return _ShardedTcpShared(
                a_ptr[].copy(),
                reuse_port,
                backlog,
                n_shards,
                use_mac,
                wakers_ptr.unsafe_take_pointee(),
                on_bound,
                ready_flag,
            )

        var shared = OwnedPointer[_ShardedTcpShared](init_with=_mk_shared)
        forget_deinit(wakers_box^)
        deinit(a_copy^)
        return ShardedTcpListener(shared^)

    @inline(.always)
    def local_addr(self) -> SockAddr:
        return self._shared[].bound_addr.copy()

    @inline(.always)
    def num_shards(self) -> Int:
        return self._shared[].n_shards

    @inline(.always)
    def total_accepted(self) -> UInt64:
        return self._shared[].total_accepted.load[ordering=Ordering.acquire]()

    @inline(.always)
    def is_bound(self) -> Bool:
        return self._shared[].bound_ready.load[ordering=Ordering.acquire]() != 0

    @inline(.always)
    def use_macos_handoff(self) -> Bool:
        return self._shared[].use_mac_handoff

    def open_shard[
        I: Io
    ](
        self,
        mut io: I,
        shard_idx: Int,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> ShardTcpAcceptor:
        """Opens this shard's acceptor, coordinating port-0 bind barrier across shards.
        """
        var sh = (
            Pointer(to=self._shared[])
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var my_waker: Optional[ShardWaker] = None
        if shard_idx < len(sh[].shard_wakers):
            my_waker = Optional(sh[].shard_wakers[shard_idx].copy())

        if sh[].use_mac_handoff and shard_idx > 0:
            while (
                sh[].bound_ready.load[ordering=Ordering.acquire]() == 0
                and sh[].bound_failed.load[ordering=Ordering.acquire]() == 0
                and not stop_token.stop_requested()
            ):
                io.async_op_stoppable(
                    sh[].bound_notifies[shard_idx][].notified(my_waker.copy()),
                    stop_token,
                )
            if sh[].bound_failed.load[ordering=Ordering.acquire]() != 0:
                raise IoError.ADDRINUSE
            if stop_token.stop_requested():
                raise IoError.STOPPED
            sh[]._mark_shard_ready()
            return ShardTcpAcceptor(
                sh, shard_idx, True, Optional[TcpListener](None)
            )

        if shard_idx > 0:
            while (
                sh[].bound_ready.load[ordering=Ordering.acquire]() == 0
                and sh[].bound_failed.load[ordering=Ordering.acquire]() == 0
                and not stop_token.stop_requested()
            ):
                io.async_op_stoppable(
                    sh[].bound_notifies[shard_idx][].notified(my_waker.copy()),
                    stop_token,
                )
            if sh[].bound_failed.load[ordering=Ordering.acquire]() != 0:
                raise IoError.ADDRINUSE
            if stop_token.stop_requested():
                raise IoError.STOPPED

        var target_addr = (
            sh[].addr.copy() if shard_idx == 0 else sh[].bound_addr.copy()
        )
        var listener: TcpListener
        try:
            listener = TcpListener.bind(
                io,
                target_addr,
                reuse_port=sh[].reuse_port,
                backlog=sh[].backlog,
            )
        except bind_err:
            if shard_idx == 0:
                sh[]._signal_bind_failed()
            raise bind_err

        if shard_idx == 0:
            try:
                sh[].bound_addr = listener.local_addr()
            except _:
                sh[].bound_addr = listener.addr.copy()
            sh[].bound_ready.store[ordering=Ordering.release](UInt8(1))
            sh[]._notify_bind_done()

        sh[]._mark_shard_ready()
        return ShardTcpAcceptor(sh, shard_idx, False, Optional(listener^))


struct _ServiceConnArg[S: Copyable & Deinitable](Deinitable, Movable):
    var stream: TcpStream
    var peer_addr: SockAddr
    var svc: Self.S

    def __init__(
        out self,
        var stream: TcpStream,
        peer_addr: SockAddr,
        var svc: Self.S,
    ):
        self.stream = stream^
        self.peer_addr = peer_addr.copy()
        self.svc = svc^

    def into_parts(deinit self) -> Tuple[TcpStream, SockAddr, Self.S]:
        return (self.stream^, self.peer_addr^, self.svc^)


struct _PeerConnArg(Deinitable, Movable):
    var stream: TcpStream
    var peer_addr: SockAddr

    def __init__(out self, var stream: TcpStream, peer_addr: SockAddr):
        self.stream = stream^
        self.peer_addr = peer_addr.copy()

    def into_parts(deinit self) -> Tuple[TcpStream, SockAddr]:
        return (self.stream^, self.peer_addr^)


# ===-----------------------------------------------------------------------===#
# Gap 12.7: Shard Fiber Diagnostics Hook & Safe Cross-Thread Probe
# ===-----------------------------------------------------------------------===#


def _rt_shard_fiber_dump[
    P: Proactor
](
    exec_opaque: MutOpaquePointer[MutUntrackedOrigin],
    out_str: MutPointer[String, MutUntrackedOrigin],
):
    exec_opaque.unsafe_bitcast[
        FiberExecutor[origin=MutUntrackedOrigin, P=P]
    ]()[].dump_fibers(out_str[])


def _rt_write_shard_diag[
    P: Proactor, W: Writer
](ref shard: CoreShard[P], now_ns: UInt64, mut writer: W,):
    var lp = shard.last_progress_ns()
    var age_ms = (now_ns - lp) // UInt64(1_000_000) if now_ns > lp else UInt64(
        0
    )
    writer.write(
        "[Shard ",
        shard.shard_id,
        "] numa=",
        shard.numa_node,
        " parked=",
        shard.is_parked(),
        " tick_seq=",
        shard.last_tick_seq(),
        " last_progress_ns=",
        lp,
        " progress_age_ms=",
        age_ms,
        " send_q=",
        shard.send_queue_depth(),
        " timers=",
        shard.active_timers(),
        " quarantine=",
        shard.quarantine_depth(),
        " abandoned_fibers=",
        shard.abandoned_fibers(),
        " abandoned_quarantined=",
        shard.abandoned_fibers_quarantined(),
        " slab_bytes=",
        shard.slab_bytes(),
        " active_conns=",
        shard.active_connections(),
        " tick_budget_yields=",
        shard.tick_budget_yields,
        " stall_warnings=",
        shard.stall_warnings,
        " mpsc_pending=",
        shard.mpsc_inbox.has_pending_nonblocking(),
        " fiber_exec=",
        shard.has_fiber_executor(),
        "\n",
    )
    if not shard.dump_active_fibers(writer):
        writer.write("  (no active shard fiber executor)\n")


struct _RtDiagProbe[P: Proactor](not Movable):
    var header: IntrusiveOpHeader
    var shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
    var now_ns: UInt64
    var out_buf: String
    var done: Atomic[UInt8]
    var refs: Atomic[Int]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        now_ns: UInt64,
    ):
        self.header = IntrusiveOpHeader(OpKind.TASK, _rt_diag_probe_cb[Self.P])
        self.shard = shard
        self.now_ns = now_ns
        self.out_buf = String()
        self.done = Atomic[UInt8](UInt8(0))
        self.refs = Atomic[Int](2)


def _rt_diag_probe_cb[
    P: Proactor
](
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var p = hdr.unsafe_bitcast[_RtDiagProbe[P]]()
    _rt_write_shard_diag(p[].shard[], p[].now_ns, p[].out_buf)
    p[].done.store[ordering=Ordering.release](UInt8(1))
    if p[].refs.fetch_sub[ordering=Ordering.acquire_release](1) == 1:
        p.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=p,
                layout=Layout[_RtDiagProbe[P]](length=1),
            )
        )


def _rt_sigusr1_diag_trampoline[
    P: Proactor
](
    rt_opaque: MutOpaquePointer[MutUntrackedOrigin],
    out_buf: MutPointer[String, MutUntrackedOrigin],
):
    rt_opaque.unsafe_bitcast[Runtime[P]]()[]._dump_diagnostics_impl(
        out_buf[], True
    )


# ===-----------------------------------------------------------------------===#
# Runtime[P: Proactor]
# ===-----------------------------------------------------------------------===#


struct Runtime[P: Proactor = DefaultProactor](Deinitable, not Movable):
    """Asymmetric hybrid TPC + Heartbeat + opt-in E-core offload runtime."""

    var config: RuntimeConfig
    var _topology: CpuTopology
    var _num_p: Int
    var _num_e: Int
    var _clock: CalibratedClock
    var _wait_spin_raw: UInt64
    var _wait_wake_raw: UInt64
    var _global_idle: OwnedPointer[Atomic[Int]]
    var _stop_flag: OwnedPointer[Atomic[UInt8]]
    var _workers_ready: OwnedPointer[Atomic[Int64]]
    var _wait_park: OwnedPointer[_PosixCondPark]
    var _wait_park_count: Atomic[UInt64]
    var _shards: List[OwnedPointer[CoreShard[Self.P]]]
    var _spsc_mesh: List[OwnedPointer[ShardSpscRing]]
    var _p_args: List[_PWorkerArgs[Self.P]]
    var _p_threads: List[Thread]

    var _e_states: List[OwnedPointer[_ECoreWorkerState]]
    var _e_state_ptrs: List[MutPointer[_ECoreWorkerState, MutUntrackedOrigin]]
    var _e_args: List[_EWorkerArgs]
    var _e_threads: List[Thread]
    var _e_rr: Atomic[UInt64]
    var _lazy_blocking_pool: OwnedPointer[LazyBlockingPool]

    var _hb_monitor: OwnedPointer[HeartbeatMonitor]
    var _multi_stop: MultiShardStopSource
    var _owned_stop_active: Atomic[UInt8]
    var _stop_sources: List[MutPointer[StopSource, MutUntrackedOrigin]]
    var _ext_multi_stops: List[
        MutPointer[MultiShardStopSource, MutUntrackedOrigin]
    ]
    var _phase: Atomic[UInt8]
    var _last_signal: Atomic[Int32]
    var _active_served_shards: Atomic[Int]
    var _active_spawned_fibers: Atomic[Int]
    var _force_teardown: ArcPointer[Atomic[UInt8]]
    var _created_ns: UInt64
    var _started_ns: UInt64
    var _sig_stop_flag: OwnedPointer[Atomic[UInt8]]
    var _sig_watcher: Optional[OwnedPointer[SignalWatcher]]
    var _sig_args: Optional[OwnedPointer[_SignalWatcherArgs]]
    var _sig_thread: Optional[Thread]
    var _shutdown_sig_enabled: Bool
    var _shutdown_sig_set: SignalSet
    var _diag_sigusr1_enabled: Bool
    var _diag_write_stderr: Bool
    var _diag_user_cb: Optional[DiagnosticsHandlerFn]
    var _diag_user_ctx: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var _diag_dump_count: OwnedPointer[Atomic[UInt64]]
    var _diag_last_lock: OwnedPointer[Atomic[UInt8]]
    var _diag_last_dump: OwnedPointer[String]
    var _started: Bool
    var _started_atomic: Atomic[UInt8]
    var _started_ns_atomic: Atomic[UInt64]
    var _shutdown_done: Bool
    var _shutdown_done_atomic: Atomic[UInt8]
    var _p_threads_active: Atomic[UInt8]
    var _diag_sigusr1_atomic: Atomic[UInt8]

    def __init__(out self, config: RuntimeConfig = RuntimeConfig()):
        self.config = config.copy()
        self._topology = CpuTopology.detect()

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

        self._clock = CalibratedClock()
        self._wait_spin_raw = UInt64(0)
        self._wait_wake_raw = UInt64(0)
        self._global_idle = OwnedPointer[Atomic[Int]](
            init_with=lambda () -> Atomic[Int]: Atomic[Int](0)
        )
        var gi_ptr = Pointer(to=self._global_idle[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self._stop_flag = OwnedPointer[Atomic[UInt8]](
            init_with=lambda () -> Atomic[UInt8]: Atomic[UInt8](0)
        )
        self._workers_ready = OwnedPointer[Atomic[Int64]](
            init_with=lambda () -> Atomic[Int64]: Atomic[Int64](0)
        )
        self._wait_park = OwnedPointer[_PosixCondPark](
            init_with=lambda () -> _PosixCondPark: _PosixCondPark()
        )
        _ = self._wait_park[].init()
        self._wait_park_count = Atomic[UInt64](UInt64(0))

        self._shards = List[OwnedPointer[CoreShard[Self.P]]](
            capacity=self._num_p
        )
        var off_diag_rings = (
            self._num_p * (self._num_p - 1) if self._num_p > 1 else 0
        )
        self._spsc_mesh = List[OwnedPointer[ShardSpscRing]](
            capacity=off_diag_rings
        )
        self._p_args = List[_PWorkerArgs[Self.P]](capacity=self._num_p)
        self._p_threads = List[Thread](capacity=self._num_p)

        self._e_states = List[OwnedPointer[_ECoreWorkerState]](
            capacity=self._num_e
        )
        self._e_state_ptrs = List[
            MutPointer[_ECoreWorkerState, MutUntrackedOrigin]
        ](capacity=self._num_e)
        self._e_args = List[_EWorkerArgs](capacity=self._num_e)
        self._e_threads = List[Thread](capacity=self._num_e)
        self._e_rr = Atomic[UInt64](0)
        self._lazy_blocking_pool = OwnedPointer[LazyBlockingPool](
            init_with=lambda () -> LazyBlockingPool: LazyBlockingPool()
        )

        # Initialize `self._hb_monitor` before any loops so every non-trivial
        # `OwnedPointer` field of `self` is definitely initialized up front.
        var hb_interval = self.config.heartbeat_interval_us
        var num_p_total = self._num_p

        def _mk_hb() {
            imm gi_ptr, imm hb_interval, imm num_p_total
        } -> HeartbeatMonitor:
            return HeartbeatMonitor(
                gi_ptr,
                hb_interval,
                total_workers=num_p_total,
                park_when_idle=True,
            )

        self._hb_monitor = OwnedPointer[HeartbeatMonitor](init_with=_mk_hb)

        self._multi_stop = MultiShardStopSource()
        self._owned_stop_active = Atomic[UInt8](UInt8(0))
        self._stop_sources = List[MutPointer[StopSource, MutUntrackedOrigin]]()
        self._ext_multi_stops = List[
            MutPointer[MultiShardStopSource, MutUntrackedOrigin]
        ]()
        self._phase = Atomic[UInt8](RuntimePhase.STARTING.raw_value())
        self._last_signal = Atomic[Int32](0)
        self._active_served_shards = Atomic[Int](0)
        self._active_spawned_fibers = Atomic[Int](0)
        self._force_teardown = ArcPointer[Atomic[UInt8]](
            Atomic[UInt8](UInt8(0))
        )
        self._created_ns = UInt64(0)
        self._started_ns = UInt64(0)
        self._sig_stop_flag = OwnedPointer[Atomic[UInt8]](
            init_with=lambda () -> Atomic[UInt8]: Atomic[UInt8](0)
        )
        self._sig_watcher = None
        self._sig_args = None
        self._sig_thread = None
        self._shutdown_sig_enabled = False
        self._shutdown_sig_set = SignalSet()
        self._diag_sigusr1_enabled = False
        self._diag_sigusr1_atomic = Atomic[UInt8](UInt8(0))
        self._diag_write_stderr = True
        self._diag_user_cb = None
        self._diag_user_ctx = None
        self._diag_dump_count = OwnedPointer[Atomic[UInt64]](
            init_with=lambda () -> Atomic[UInt64]: Atomic[UInt64](0)
        )
        self._diag_last_lock = OwnedPointer[Atomic[UInt8]](
            init_with=lambda () -> Atomic[UInt8]: Atomic[UInt8](0)
        )
        self._diag_last_dump = OwnedPointer[String](
            init_with=lambda () -> String: String()
        )
        self._started = False
        self._started_atomic = Atomic[UInt8](UInt8(0))
        self._started_ns_atomic = Atomic[UInt64](UInt64(0))
        self._shutdown_done = False
        self._shutdown_done_atomic = Atomic[UInt8](UInt8(0))
        self._p_threads_active = Atomic[UInt8](UInt8(0))

        # Allocate heap-pinned CoreShards via OwnedPointer (origin-tracked, leak-safe)
        var pcfg_ptr = Pointer(
            to=self.config.proactor_config
        ).unsafe_origin_cast[MutUntrackedOrigin]()
        var limits_ptr = Pointer(to=self.config.limits).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var min_spin = self.config.minimal_spin
        var watchdog_ns = self.config.stall_watchdog_ns
        var watchdog_hook = self.config.stall_watchdog_hook
        for i in range(self._num_p):
            var sid = UInt16(i)
            var numa = self._topology.shard_numa_node(i)

            def _mk_shard() {
                imm sid,
                imm pcfg_ptr,
                imm gi_ptr,
                imm numa,
                imm min_spin,
                imm watchdog_ns,
                imm watchdog_hook,
                imm limits_ptr,
            } -> CoreShard[Self.P]:
                return CoreShard[Self.P](
                    shard_id=sid,
                    config=pcfg_ptr[].copy(),
                    global_idle_workers=Optional(gi_ptr),
                    numa_node=numa,
                    is_e_core=False,
                    minimal_spin=min_spin,
                    stall_watchdog_ns=watchdog_ns,
                    limits=limits_ptr[].copy(),
                    stall_watchdog_hook=watchdog_hook,
                )

            var sh = OwnedPointer[CoreShard[Self.P]](init_with=_mk_shard)
            _ = sh[].doorbell()
            sh[].set_fiber_dump_hook(_rt_shard_fiber_dump[Self.P])
            _ = self._multi_stop.attach_shard(sh[])
            self._shards.append(sh^)

        self._clock = self._shards[0][].cal_clock
        self._created_ns = self._clock.now_ns()
        self._wait_spin_raw = self._clock.ns_to_raw(_RT_WAIT_SPIN_NS)
        self._wait_wake_raw = self._clock.ns_to_raw(_RT_WAIT_WAKE_SIBLINGS_NS)

        # Allocate N * (N - 1) off-diagonal SPSC rings (0 diagonal waste, `10.6`)
        for _ in range(off_diag_rings):
            self._spsc_mesh.append(
                OwnedPointer[ShardSpscRing](
                    init_with=lambda () -> ShardSpscRing: ShardSpscRing()
                )
            )

        for dst in range(self._num_p):
            for src in range(self._num_p):
                if src == dst:
                    self._shards[dst][].register_spsc_in_opt(None)
                else:
                    var m_idx = src * (self._num_p - 1) + (
                        dst if dst < src else dst - 1
                    )
                    var ring = Pointer(
                        to=self._spsc_mesh[m_idx][]
                    ).unsafe_origin_cast[MutUntrackedOrigin]()
                    self._shards[dst][].register_spsc_in_opt(Optional(ring))

        for src in range(self._num_p):
            for dst in range(self._num_p):
                if src == dst:
                    continue
                var m_idx = src * (self._num_p - 1) + (
                    dst if dst < src else dst - 1
                )
                var ring = Pointer(
                    to=self._spsc_mesh[m_idx][]
                ).unsafe_origin_cast[MutUntrackedOrigin]()
                var dst_sh = Pointer(to=self._shards[dst][]).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
                self._shards[src][].register_peer(
                    dst_sh,
                    Optional(ring),
                    Optional(dst_sh[].non_empty_senders_word_ptr(src >> 6)),
                    dst_sh[].doorbell(),
                    dst_sh[].numa_node,
                    dst_sh[].steal_slot_ptr(),
                    Optional(dst_sh[].compute_slot_ptr()),
                )

        # Allocate heap-pinned E-core worker states (initialize POSIX condvar in place)
        for e in range(self._num_e):

            def _mk_estate() -> _ECoreWorkerState:
                return _ECoreWorkerState()

            var st = OwnedPointer[_ECoreWorkerState](init_with=_mk_estate)
            st[].worker_id = UInt16(self._num_p + e)
            _ = st[].init_park()
            var st_ptr = Pointer(to=st[]).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            self._e_state_ptrs.append(st_ptr)
            self._e_states.append(st^)

        # Allocate heap-pinned HeartbeatMonitor (strictly 0 < idle < num_p gated + OS park)
        if self._num_e == 0:
            var lbp_ptr = Pointer(
                to=self._lazy_blocking_pool[]
            ).unsafe_origin_cast[MutUntrackedOrigin]()
            for i in range(self._num_p):
                self._shards[i][].set_lazy_blocking_pool(lbp_ptr)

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

    @inline(.always)
    def blocking_pool_handle(mut self) -> BlockingPoolHandle:
        """Returns a cross-thread `BlockingPoolHandle` to the parked E-core pool
        (or lazily initializes a bounded 4-thread pool when `num_e_workers == 0`).
        """
        if self._num_e <= 0:
            comptime if Self.P == SimProactor:
                return BlockingPoolHandle()
            else:
                return self._lazy_blocking_pool[].get_handle(
                    self.config.limits.max_file_pool_depth
                )
        return BlockingPoolHandle(
            self._e_state_ptrs.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            self._num_e,
            Pointer(to=self._e_rr).unsafe_origin_cast[MutUntrackedOrigin](),
            self.config.limits.max_file_pool_depth,
        )

    @inline(.always)
    def phase(self) -> RuntimePhase:
        """Lock-free current lifecycle phase (`STARTING -> READY -> DRAINING -> STOPPED`).
        """
        return RuntimePhase.from_raw(
            self._phase.load[ordering=Ordering.acquire]()
        )

    @inline(.always)
    def is_ready(self) -> Bool:
        """Returns `True` when started, in `READY` phase, and not stop-requested.
        """
        return (
            self._phase.load[ordering=Ordering.acquire]()
            == RuntimePhase.READY.raw_value()
            and not self._multi_stop.stop_requested()
        )

    @inline(.always)
    def is_draining(self) -> Bool:
        return (
            self._phase.load[ordering=Ordering.acquire]()
            == RuntimePhase.DRAINING.raw_value()
        )

    @inline(.always)
    def mark_draining(mut self):
        """Flips readiness to `False` (`DRAINING`) for load-balancer deregistration.
        """
        var expected = RuntimePhase.READY.raw_value()
        _ = self._phase.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.acquire,
        ](expected, RuntimePhase.DRAINING.raw_value())

    @inline(.always)
    def last_signal(self) -> Int32:
        """Last OS/injected signal code received by this runtime (`0` if none).
        """
        return self._last_signal.load[ordering=Ordering.acquire]()

    def inject_signal(mut self, sig: Int32):
        """Deterministically injects a shutdown signal (for DST & tests) and broadcasts stop.
        """
        self._last_signal.store[ordering=Ordering.release](sig)
        self.mark_draining()
        self.request_stop()

    def _stop_signal_watcher_thread(mut self):
        self._sig_stop_flag[].store[ordering=Ordering.release](UInt8(1))
        if case .some(ref w) = self._sig_watcher:
            w[].wake()
        if Bool(self._sig_thread):
            _ = self._sig_thread.value().join()
        # Pin BOTH `_sig_args` and `_sig_watcher` explicitly AFTER `t.join()`
        # returns so Mojo ASAP cannot hoist either destructor above `pthread_join`
        # while `_signal_watcher_entry` is still executing on the watcher thread.
        if case .some(ref args) = self._sig_args:
            _rt_pin_keep_alive(
                Pointer(to=args[])
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
        if case .some(ref w) = self._sig_watcher:
            _rt_pin_keep_alive(
                Pointer(to=w[])
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
        self._sig_thread = None
        self._sig_args = None
        self._sig_watcher = None

    def _sync_signal_watcher(mut self) raises IoError:
        """Arms or updates the single OS `SignalWatcher` for shutdown and/or `SIGUSR1` diagnostics.
        """
        self._stop_signal_watcher_thread()
        var combined = SignalSet()
        if self._shutdown_sig_enabled:
            combined = combined.union(self._shutdown_sig_set)
        if self._diag_sigusr1_enabled:
            combined.add(SIGUSR1)
        if combined.is_empty():
            return

        self._sig_stop_flag[].store[ordering=Ordering.release](UInt8(0))

        def _mk_watcher() -> SignalWatcher:
            return SignalWatcher()

        var boxed_w = OwnedPointer[SignalWatcher](init_with=_mk_watcher)
        boxed_w[].open(combined)
        self._sig_watcher = Optional(boxed_w^)
        var w_raw = Pointer(to=self._sig_watcher.value()[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var ms_raw = Pointer(to=self._multi_stop).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var ph_raw = Pointer(to=self._phase).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var ls_raw = Pointer(to=self._last_signal).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var sf_raw = Pointer(to=self._sig_stop_flag[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var sh_en = self._shutdown_sig_enabled
        var sh_set = self._shutdown_sig_set
        var dg_en = self._diag_sigusr1_enabled
        var dg_stderr = self._diag_write_stderr
        var dg_cnt = Pointer(to=self._diag_dump_count[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var dg_lock = Pointer(to=self._diag_last_lock[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var dg_last = Pointer(to=self._diag_last_dump[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var rt_p = Optional(
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var rt_fn: Optional[Sigusr1DiagTrampolineFn] = Optional[
            Sigusr1DiagTrampolineFn
        ](_rt_sigusr1_diag_trampoline[Self.P])
        var ucb = self._diag_user_cb
        var uctx = self._diag_user_ctx

        def _mk_sig_args() {
            imm w_raw,
            imm ms_raw,
            imm ph_raw,
            imm ls_raw,
            imm sf_raw,
            imm sh_en,
            imm sh_set,
            imm dg_en,
            imm dg_stderr,
            imm dg_cnt,
            imm dg_lock,
            imm dg_last,
            imm rt_p,
            imm rt_fn,
            imm ucb,
            imm uctx,
        } -> _SignalWatcherArgs:
            return _SignalWatcherArgs(
                w_raw,
                ms_raw,
                ph_raw,
                ls_raw,
                sf_raw,
                sh_en,
                sh_set,
                dg_en,
                dg_stderr,
                dg_cnt,
                dg_lock,
                dg_last,
                rt_p,
                rt_fn,
                ucb,
                uctx,
            )

        self._sig_args = Optional(
            OwnedPointer[_SignalWatcherArgs](init_with=_mk_sig_args)
        )
        var arg_opaque = (
            Pointer(to=self._sig_args.value()[])
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        try:
            self._sig_thread = Optional(
                Thread.spawn(_signal_watcher_entry, arg_opaque)
            )
        except _:
            self._sig_args = None
            self._sig_watcher = None
            raise IoError.AGAIN

    def enable_shutdown_signals(
        mut self, signals: SignalSet = SignalSet.shutdown_default()
    ) raises IoError:
        """Installs an OS-parked async `SignalWatcher` (`EVFILT_SIGNAL` / `signalfd`, Gap `1.4`)
        that marks the runtime `DRAINING` and broadcasts `MultiShardStopSource.request_stop()`
        across all shards upon receiving any signal in `signals`.
        """
        self._stop_signal_watcher_thread()
        self._shutdown_sig_enabled = True
        self._shutdown_sig_set = signals
        self._sync_signal_watcher()

    def disable_shutdown_signals(mut self):
        """Stops and joins the async signal watcher thread and restores prior OS sigactions.
        """
        self._stop_signal_watcher_thread()
        self._shutdown_sig_enabled = False
        self._diag_sigusr1_enabled = False
        self._diag_sigusr1_atomic.store[ordering=Ordering.release](UInt8(0))

    def enable_sigusr1_diagnostics(
        mut self,
        write_to_stderr: Bool = True,
        callback: Optional[DiagnosticsHandlerFn] = None,
        callback_ctx: Optional[MutOpaquePointer[MutUntrackedOrigin]] = None,
    ) raises IoError:
        """Enables opt-in `SIGUSR1` on-demand diagnostics without interfering with shutdown signals (`12.7`).

        Zero overhead (`0 ns`) when untriggered. Upon `SIGUSR1`, emits
        `dump_diagnostics()` to stderr (if `write_to_stderr=True`) and/or the
        optional `callback`, without transitioning `RuntimePhase` or stopping
        the runtime.
        """
        self._stop_signal_watcher_thread()
        self._diag_sigusr1_enabled = True
        self._diag_sigusr1_atomic.store[ordering=Ordering.release](UInt8(1))
        self._diag_write_stderr = write_to_stderr
        self._diag_user_cb = callback
        self._diag_user_ctx = callback_ctx
        self._sync_signal_watcher()

    def disable_sigusr1_diagnostics(mut self):
        """Disables `SIGUSR1` on-demand diagnostic dumps (retaining shutdown signals if enabled).
        """
        self._stop_signal_watcher_thread()
        self._diag_sigusr1_enabled = False
        self._diag_sigusr1_atomic.store[ordering=Ordering.release](UInt8(0))
        self._diag_user_cb = None
        self._diag_user_ctx = None
        try:
            self._sync_signal_watcher()
        except _:
            self._stop_signal_watcher_thread()

    @inline(.always)
    def diag_dump_count(self) -> UInt64:
        """Number of on-demand `SIGUSR1` diagnostic dumps completed."""
        return self._diag_dump_count[].load[ordering=Ordering.acquire]()

    def last_sigusr1_diagnostics(mut self) -> String:
        """Returns the text of the most recent `SIGUSR1` diagnostic dump."""
        var lp = Pointer(to=self._diag_last_lock[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        _acquire_u8_spinlock(lp)
        var out = self._diag_last_dump[].copy()
        _release_u8_spinlock(lp)
        return out^

    def abandoned_fibers(self) -> UInt64:
        """Total suspended fibers torn down without frame unwinding across all shards.
        """
        var total: UInt64 = 0
        for i in range(self._num_p):
            total += self._shards[i][].abandoned_fibers()
        return total

    def abandoned_fibers_quarantined(self) -> UInt64:
        """Total abandoned fibers quarantined awaiting late in-flight ops across all shards.
        """
        var total: UInt64 = 0
        for i in range(self._num_p):
            total += self._shards[i][].abandoned_fibers_quarantined()
        return total

    def dump_diagnostics[W: Writer](mut self, mut writer: W):
        """Emits structured runtime, per-shard liveness, and live fiber diagnostics (`12.7`).

        Safe whether the runtime is started, unstarted, draining, or stopped.
        When worker threads are running, dispatches bounded MPSC probes so
        live fiber tables are captured race-free on each shard's own thread,
        falling back to atomic liveness counters if a shard is wedged.
        """
        self._dump_diagnostics_impl(writer, False)

    def _dump_diagnostics_impl[
        W: Writer
    ](mut self, mut writer: W, from_sig_thread: Bool):
        var now_ns = self._clock.now_ns()
        var is_started = self._started_atomic.load[
            ordering=Ordering.acquire
        ]() != UInt8(0)
        var started_ns = self._started_ns_atomic.load[
            ordering=Ordering.acquire
        ]()
        var is_shutdown = self._shutdown_done_atomic.load[
            ordering=Ordering.acquire
        ]() != UInt8(0)
        var p_active = self._p_threads_active.load[
            ordering=Ordering.acquire
        ]() != UInt8(0)
        var sigusr1_diag = self._diag_sigusr1_atomic.load[
            ordering=Ordering.acquire
        ]() != UInt8(0)
        var base_ns = started_ns if (
            is_started and started_ns > 0
        ) else self._created_ns
        var uptime_ms = (now_ns - base_ns) // UInt64(
            1_000_000
        ) if now_ns >= base_ns else UInt64(0)
        var pool_pending = (
            self.blocking_pool_handle().pending() if self._num_e
            > 0 else self._lazy_blocking_pool[].pending_if_started()
        )
        writer.write("=== Perno Runtime Diagnostics ===\n")
        writer.write(
            "phase=",
            self.phase(),
            " uptime_ms=",
            uptime_ms,
            " p_shards=",
            self._num_p,
            " e_workers=",
            self._num_e,
            " global_idle=",
            self.global_idle_workers(),
            " wait_parks=",
            self.wait_park_count(),
            " blocking_pending=",
            pool_pending,
            " active_fibers=",
            self._active_spawned_fibers.load[ordering=Ordering.acquire](),
            " abandoned_fibers=",
            self.abandoned_fibers(),
            " abandoned_quarantined=",
            self.abandoned_fibers_quarantined(),
            " served_shards=",
            self._active_served_shards.load[ordering=Ordering.acquire](),
            " stop_requested=",
            self.stop_requested(),
            " last_signal=",
            self.last_signal(),
            " sigusr1_diag=",
            sigusr1_diag,
            " diag_dumps=",
            self.diag_dump_count(),
            "\n",
        )

        var my_tid = UInt64(pthread_self())
        var use_probe = (
            is_started
            and Self.P != SimProactor
            and not is_shutdown
            and p_active
        )
        for i in range(self._num_p):
            var sh_ptr = Pointer(to=self._shards[i][]).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            if not use_probe:
                if from_sig_thread:
                    # Signal watcher thread must never walk non-atomic shard or
                    # FiberExecutor fields concurrently with unstarted/SimProactor
                    # caller work; report atomic liveness counters only.
                    var lp = sh_ptr[].last_progress_ns()
                    var age_ms = (now_ns - lp) // UInt64(
                        1_000_000
                    ) if now_ns > lp else UInt64(0)
                    writer.write(
                        "[Shard ",
                        sh_ptr[].shard_id,
                        "] numa=",
                        sh_ptr[].numa_node,
                        " parked=",
                        sh_ptr[].is_parked(),
                        " tick_seq=",
                        sh_ptr[].last_tick_seq(),
                        " last_progress_ns=",
                        lp,
                        " progress_age_ms=",
                        age_ms,
                        " send_q=",
                        sh_ptr[].send_queue_depth(),
                        " abandoned_fibers=",
                        sh_ptr[].abandoned_fibers(),
                        " abandoned_quarantined=",
                        sh_ptr[].abandoned_fibers_quarantined(),
                        " mpsc_pending=",
                        sh_ptr[].mpsc_inbox.has_pending_nonblocking(),
                        (
                            "\n  (signal-thread snapshot without active shard"
                            " threads; fiber walk skipped)\n"
                        ),
                    )
                else:
                    _rt_write_shard_diag(sh_ptr[], now_ns, writer)
                continue

            if (
                not from_sig_thread
                and my_tid == sh_ptr[].first_touch_thread_id()
            ):
                _rt_write_shard_diag(sh_ptr[], now_ns, writer)
                continue

            var probe_alloc = alloc(Layout[_RtDiagProbe[Self.P]](length=1))
            var probe = probe_alloc.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()

            def _mk_probe() {imm sh_ptr, imm now_ns} -> _RtDiagProbe[Self.P]:
                return _RtDiagProbe[Self.P](sh_ptr, now_ns)

            probe.unsafe_write(init_with=_mk_probe)
            _ = probe_alloc^.unsafe_leak()
            sh_ptr[].waker().wake_header(
                Pointer(to=probe[].header).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
            )

            var t0 = self._clock.now_ns()
            var got_reply = False
            while True:
                if probe[].done.load[ordering=Ordering.acquire]() != UInt8(0):
                    got_reply = True
                    break
                var elapsed = self._clock.now_ns() - t0
                if elapsed >= UInt64(25_000_000):
                    break
                if elapsed < UInt64(50_000):
                    cpu_relax()
                else:
                    sleep(0.0001)

            if got_reply:
                writer.write(probe[].out_buf)
            else:
                var lp = sh_ptr[].last_progress_ns()
                var age_ms = (now_ns - lp) // UInt64(
                    1_000_000
                ) if now_ns > lp else UInt64(0)
                writer.write(
                    "[Shard ",
                    sh_ptr[].shard_id,
                    "] (probe timed out after 25ms) parked=",
                    sh_ptr[].is_parked(),
                    " tick_seq=",
                    sh_ptr[].last_tick_seq(),
                    " last_progress_ns=",
                    lp,
                    " progress_age_ms=",
                    age_ms,
                    " send_q=",
                    sh_ptr[].send_queue_depth(),
                    " abandoned_fibers=",
                    sh_ptr[].abandoned_fibers(),
                    " abandoned_quarantined=",
                    sh_ptr[].abandoned_fibers_quarantined(),
                    " mpsc_pending=",
                    sh_ptr[].mpsc_inbox.has_pending_nonblocking(),
                    "\n",
                )

            if (
                probe[].refs.fetch_sub[ordering=Ordering.acquire_release](1)
                == 1
            ):
                probe.unsafe_deinit_pointee()
                dealloc(
                    Allocation(
                        unsafe_owned_ptr=probe,
                        layout=Layout[_RtDiagProbe[Self.P]](length=1),
                    )
                )

        writer.write("=== End Perno Runtime Diagnostics ===\n")

    def dump_diagnostics_to_string(mut self) -> String:
        """Formats `dump_diagnostics()` into a `String` (`12.7`)."""
        var s = String()
        self.dump_diagnostics(s)
        return s^

    def dump_diagnostics_to_stderr(mut self):
        """Writes `dump_diagnostics()` directly to stderr (`12.7`)."""
        var s = self.dump_diagnostics_to_string()
        _rt_write_stderr(s)

    def liveness_report(self, max_stall: Duration) -> ShardLivenessReport:
        """Lock-free liveness snapshot across all P-core shards (`12.9`).

        Legitimately OS-parked idle shards (`is_parked() == True`) are reported
        healthy; only an unparked shard that fails to advance `last_progress_ns`
        within `max_stall` triggers `healthy = False`.
        """
        var p = self.phase()
        if p == RuntimePhase.STOPPED:
            return ShardLivenessReport(False, 0, UInt64(0), UInt64(0))
        if not self._started or len(self._shards) == 0:
            return ShardLivenessReport(True, -1, UInt64(0), UInt64(0))

        var max_ns = max_stall.as_ns()
        var now_ns = self._clock.now_ns()
        var healthy = True
        var stalled_id = -1
        var worst_stall = UInt64(0)
        var min_seq = UInt64.max

        for i in range(self._num_p):
            var seq = self._shards[i][].last_tick_seq()
            if seq < min_seq:
                min_seq = seq
            if self._shards[i][].is_parked():
                continue
            var last_ns = self._shards[i][].last_progress_ns()
            var age = (now_ns - last_ns) if now_ns > last_ns else UInt64(0)
            if age > worst_stall:
                worst_stall = age
            if age > max_ns and healthy:
                healthy = False
                stalled_id = i

        if min_seq == UInt64.max:
            min_seq = UInt64(0)
        return ShardLivenessReport(healthy, stalled_id, worst_stall, min_seq)

    @inline(.always)
    def liveness_check(self, max_stall: Duration) -> Bool:
        """Lock-free liveness check returning `True` iff no P-shard stalled past `max_stall`.
        """
        return self.liveness_report(max_stall).healthy

    @inline(.always)
    def stop_token(mut self, shard_idx: Int = 0) -> StopToken:
        """Returns the shard-`shard_idx`-confined `StopToken` backed by `Runtime`'s
        `MultiShardStopSource` (immune to ASAP stack-UAF and cross-shard callback races).
        """
        self._owned_stop_active.store[ordering=Ordering.relaxed](UInt8(1))
        return self._multi_stop.token_for_shard(
            self._clamp_shard_idx(shard_idx)
        )

    @inline(.always)
    def stop_requested(self) -> Bool:
        """Returns `True` if the `Runtime`-owned `MultiShardStopSource` has been triggered.
        """
        return self._multi_stop.stop_requested()

    def request_stop(mut self):
        """Broadcasts cancellation safely to ALL P-core shards (or inline if unstarted).
        """
        self._owned_stop_active.store[ordering=Ordering.relaxed](UInt8(1))
        if len(self._shards) == 0:
            return
        if self._started:
            _ = self._multi_stop.request_stop()
            for i in range(len(self._ext_multi_stops)):
                _ = self._ext_multi_stops[i][].request_stop()
        else:
            for i in range(self._num_p):
                self._multi_stop.request_stop_inline(i, self._shards[i][])
            for j in range(len(self._ext_multi_stops)):
                var ms = self._ext_multi_stops[j]
                var lim = ms[].num_shards()
                var n = lim if lim < self._num_p else self._num_p
                for i in range(n):
                    ms[].request_stop_inline(i, self._shards[i][])

    def register_multi_stop_source(mut self, mut src: MultiShardStopSource):
        """Registers an external `MultiShardStopSource` triggered on `request_stop()`/`shutdown()`.
        """
        self._ext_multi_stops.append(
            Pointer(to=src).unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def unregister_multi_stop_source(mut self, mut src: MultiShardStopSource):
        var target = UInt(
            Int(Pointer(to=src).unsafe_origin_cast[MutUntrackedOrigin]())
        )
        var i = len(self._ext_multi_stops) - 1
        while i >= 0:
            if UInt(Int(self._ext_multi_stops[i])) == target:
                var last = len(self._ext_multi_stops) - 1
                if i != last:
                    self._ext_multi_stops[i] = self._ext_multi_stops[last]
                _ = self._ext_multi_stops.pop()
                return
            i -= 1

    def register_stop_source(
        mut self, src: MutPointer[StopSource, MutUntrackedOrigin]
    ):
        """Registers an external `StopSource` pointer for shutdown quiescing.

        Prefer `rt.stop_token()` or `rt.register_stop_guard(src)` to avoid
        ASAP stack-UAF; if using this raw overload, keep `src` alive past
        `shutdown()` or call `unregister_stop_source(src)` before destruction.
        """
        self._stop_sources.append(src)

    @inline(.always)
    def register_stop_source(mut self, mut src: StopSource):
        """Registers `src` for shutdown quiescing; caller must keep `src` alive past `shutdown()`.

        Prefer `rt.stop_token()` (Runtime-owned) or `rt.register_stop_guard(src)`
        (RAII origin-tracked guard) when `src` is declared inside a `with Runtime()` block.
        """
        self._stop_sources.append(
            Pointer(to=src).unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def unregister_stop_source(
        mut self, src: MutPointer[StopSource, MutUntrackedOrigin]
    ):
        """Removes a previously registered `StopSource` pointer (idempotent)."""
        var target = UInt(Int(src))
        var i = len(self._stop_sources) - 1
        while i >= 0:
            if UInt(Int(self._stop_sources[i])) == target:
                var last = len(self._stop_sources) - 1
                if i != last:
                    self._stop_sources[i] = self._stop_sources[last]
                _ = self._stop_sources.pop()
                return
            i -= 1

    @inline(.always)
    def unregister_stop_source(mut self, mut src: StopSource):
        """Removes `src` from shutdown quiescing (idempotent)."""
        self.unregister_stop_source(
            Pointer(to=src).unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def register_stop_guard[
        rt_origin: MutOrigin, src_origin: MutOrigin
    ](
        ref[rt_origin] self,
        ref[src_origin] src: StopSource,
        out reg: StopSourceGuard[Self.P, rt_origin, src_origin],
    ):
        """Returns an origin-tracked RAII guard registering `src` and auto-unregistering on drop.
        """
        reg = StopSourceGuard[Self.P, rt_origin, src_origin](self, src)

    def submit_send_task(
        mut self,
        shard_idx: Int,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ):
        var idx = shard_idx if (
            shard_idx >= 0 and shard_idx < self._num_p
        ) else 0
        self._shards[idx][].push_send(op)
        self._hb_monitor[].notify_activity()

    def submit_local_task(
        mut self,
        shard_idx: Int,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ):
        var idx = shard_idx if (
            shard_idx >= 0 and shard_idx < self._num_p
        ) else 0
        self._shards[idx][].waker().wake_header(op)
        self._hb_monitor[].notify_activity()

    @inline(.always)
    def _wait_park_ptr(
        mut self,
    ) -> Optional[MutPointer[_PosixCondPark, MutUntrackedOrigin]]:
        if self._wait_park[].is_initialized():
            return Optional(
                Pointer(to=self._wait_park[]).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
            )
        return None

    @inline(.always)
    def _wait_park_count_ptr(
        mut self,
    ) -> Optional[MutPointer[Atomic[UInt64], MutUntrackedOrigin]]:
        return Optional(
            Pointer(to=self._wait_park_count).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
        )

    @inline(.always)
    def wait_park_count(self) -> UInt64:
        """Returns number of OS condvar parks recorded while waiting on `Runtime` tasks (`10.7`).
        """
        return self._wait_park_count.load[ordering=Ordering.relaxed]()

    def submit_with_priority(
        mut self,
        priority: TaskPriority,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        shard_idx: Int = 0,
    ):
        """Routes `op` according to `LD-4` `TaskPriority` (`10.7`).

        - `TaskPriority.LATENCY`: routes to P-core reactor shard `shard_idx`.
        - `TaskPriority.BACKGROUND`: routes to E-core offload worker when
          `num_e_workers > 0`, falling back to P-core shard `shard_idx`.
        """
        if priority == TaskPriority.BACKGROUND and self._num_e > 0:
            self.submit_ecore_offload(op)
            return
        self.submit_local_task(shard_idx, op)

    def spawn_with_priority(
        mut self,
        priority: TaskPriority,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        shard_idx: Int = 0,
    ):
        """Spawns an intrusive `op` onto P-core or E-core pool per `TaskPriority` (`10.7`).
        """
        self.submit_with_priority(priority, op, shard_idx)

    def submit_ecore_offload(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ):
        if self._num_e <= 0:
            self.submit_send_task(0, op)
            return
        var ticket = self._e_rr.fetch_add[ordering=.relaxed](UInt64(1))
        var idx = Int(ticket % UInt64(self._num_e))
        _ = self._e_states[idx][].pending.fetch_add[ordering=.relaxed](1)
        self._e_states[idx][].inbox.push(op[].as_mpsc_node_ptr())
        self._e_states[idx][].wake_if_parked()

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
            if self._shards[i][].compute_slot_ptr()[].has_work():
                return True
        return False

    @inline(.always)
    def _wake_siblings_for_compute(mut self, active_idx: Int):
        for i in range(self._num_p):
            if i != active_idx:
                self._shards[i][].doorbell().ring_if_parked()

    @inline(.always)
    def _wait_compute_done(mut self, active_idx: Int, mut done: Atomic[UInt8]):
        """Waits for a `compute()` task, using adaptive clock-paced spin (~50 us)
        followed by `_PosixCondPark` notification (`10.7`), waking parked siblings
        once stealable `ForkFrame`s are published.
        """
        if done.load[ordering=Ordering.acquire]() == _WAIT_DONE:
            return
        var has_siblings = self._num_p > 1 and active_idx >= 0
        var woke_siblings = not has_siblings
        if not self._clock._use_os_fallback and self._wait_spin_raw > 0:
            var t0 = CalibratedClock.now_raw()
            while done.load[ordering=Ordering.acquire]() != _WAIT_DONE:
                var dt = CalibratedClock.now_raw() - t0
                if (
                    not woke_siblings
                    and dt >= self._wait_wake_raw
                    and self._any_compute_stealable()
                ):
                    woke_siblings = True
                    self._hb_monitor[].notify_activity()
                    self._wake_siblings_for_compute(active_idx)
                if dt < self._wait_spin_raw:
                    cpu_relax()
                else:
                    break
        else:
            var t0_ns = self._clock.now_ns()
            while done.load[ordering=Ordering.acquire]() != _WAIT_DONE:
                var dt_ns = self._clock.now_ns() - t0_ns
                if (
                    not woke_siblings
                    and dt_ns >= _RT_WAIT_WAKE_SIBLINGS_NS
                    and self._any_compute_stealable()
                ):
                    woke_siblings = True
                    self._hb_monitor[].notify_activity()
                    self._wake_siblings_for_compute(active_idx)
                if dt_ns < _RT_WAIT_SPIN_NS:
                    cpu_relax()
                else:
                    break
        if done.load[ordering=Ordering.acquire]() == _WAIT_DONE:
            return
        if has_siblings and self._any_compute_stealable():
            self._hb_monitor[].notify_activity()
            self._wake_siblings_for_compute(active_idx)
        if self._wait_park[].is_initialized():
            self._wait_park[].lock()
            var exp = _WAIT_INIT
            if done.compare_exchange[
                success_ordering=Ordering.acquire_release,
                failure_ordering=Ordering.acquire,
            ](exp, _WAIT_PARKED):
                while done.load[ordering=Ordering.acquire]() != _WAIT_DONE:
                    _ = self._wait_park_count.fetch_add[
                        ordering=Ordering.relaxed
                    ](UInt64(1))
                    self._wait_park[].wait()
                self._wait_park[].unlock()
                return
            self._wait_park[].unlock()
            while done.load[ordering=Ordering.acquire]() != _WAIT_DONE:
                cpu_relax()
            return
        while done.load[ordering=Ordering.acquire]() != _WAIT_DONE:
            if has_siblings and self._any_compute_stealable():
                self._hb_monitor[].notify_activity()
                self._wake_siblings_for_compute(active_idx)
            sleep(0.00002)

    def compute_with_priority[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) -> R,
    ](
        mut self,
        priority: TaskPriority,
        func: F,
        shard_idx: Int = 0,
        poll_io_on_heartbeat: Bool = False,
    ) -> R:
        """Runs non-raising `func(ctx) -> R` routed via `LD-4` `TaskPriority` (`10.7`).
        """
        if priority == TaskPriority.BACKGROUND and self._num_e > 0:
            if not self._started:
                var idx = self._clamp_shard_idx(shard_idx)
                var ctx = self._shards[idx][].make_compute_ctx(
                    poll_io_on_heartbeat
                )
                return func(ctx)
            var fp = (
                Pointer(to=func)
                .unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            var task = _RuntimeComputeBgTask[R, F](fp, self._wait_park_ptr())
            var tp = (
                Pointer(to=task)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _rt_pin_keep_alive(fp)
            _rt_pin_keep_alive(tp)
            self.submit_ecore_offload(
                Pointer(to=task.header).unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _rt_wait_done(
                self._clock,
                self._wait_spin_raw,
                task.done,
                self._wait_park_ptr(),
                self._wait_park_count_ptr(),
            )
            _rt_pin_keep_alive(fp)
            _rt_pin_keep_alive(tp)
            task.has_result = False
            var out = task.result.unsafe_ptr().unsafe_take_pointee()
            deinit(task^)
            return out^
        return self.compute(
            func,
            shard_idx=shard_idx,
            poll_io_on_heartbeat=poll_io_on_heartbeat,
        )

    def compute_with_priority[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) raises -> R,
    ](
        mut self,
        priority: TaskPriority,
        func: F,
        shard_idx: Int = 0,
        poll_io_on_heartbeat: Bool = False,
    ) raises -> R:
        """Runs raising `func(ctx) raises -> R` routed via `LD-4` `TaskPriority` (`10.7`).
        """
        if priority == TaskPriority.BACKGROUND and self._num_e > 0:
            if not self._started:
                var idx = self._clamp_shard_idx(shard_idx)
                var ctx = self._shards[idx][].make_compute_ctx(
                    poll_io_on_heartbeat
                )
                return func(ctx)
            var fp = (
                Pointer(to=func)
                .unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            var task = _RuntimeComputeBgRaisesTask[R, F](
                fp, self._wait_park_ptr()
            )
            var tp = (
                Pointer(to=task)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _rt_pin_keep_alive(fp)
            _rt_pin_keep_alive(tp)
            self.submit_ecore_offload(
                Pointer(to=task.header).unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _rt_wait_done(
                self._clock,
                self._wait_spin_raw,
                task.done,
                self._wait_park_ptr(),
                self._wait_park_count_ptr(),
            )
            _rt_pin_keep_alive(fp)
            _rt_pin_keep_alive(tp)
            if task.has_err:
                task.has_err = False
                var err = task.err.unsafe_ptr().unsafe_take_pointee()
                deinit(task^)
                raise err^
            task.has_result = False
            var out = task.result.unsafe_ptr().unsafe_take_pointee()
            deinit(task^)
            return out^
        return self.compute(
            func,
            shard_idx=shard_idx,
            poll_io_on_heartbeat=poll_io_on_heartbeat,
        )

    def compute[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) -> R,
    ](
        mut self,
        func: F,
        shard_idx: Int = 0,
        priority: TaskPriority = TaskPriority.LATENCY,
        poll_io_on_heartbeat: Bool = False,
    ) -> R:
        """Runs non-raising `func(ctx) -> R` (including `None`) on the Heartbeat compute pool (0 heap allocs).
        """
        if priority == TaskPriority.BACKGROUND and self._num_e > 0:
            return self.compute_with_priority(
                priority,
                func,
                shard_idx=shard_idx,
                poll_io_on_heartbeat=poll_io_on_heartbeat,
            )
        var idx = self._clamp_shard_idx(shard_idx)
        if not self._started:
            var ctx = self._shards[idx][].make_compute_ctx(poll_io_on_heartbeat)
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
        var task = _RuntimeComputeTask[Self.P, R, F](
            sh, fp, self._wait_park_ptr(), poll_io_on_heartbeat
        )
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
        deinit(task^)
        return out^

    def compute[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) raises -> R,
    ](
        mut self,
        func: F,
        shard_idx: Int = 0,
        priority: TaskPriority = TaskPriority.LATENCY,
        poll_io_on_heartbeat: Bool = False,
    ) raises -> R:
        """Runs raising `func(ctx) raises -> R` (including `None`) on the Heartbeat compute pool (0 heap allocs).
        """
        if priority == TaskPriority.BACKGROUND and self._num_e > 0:
            return self.compute_with_priority(
                priority,
                func,
                shard_idx=shard_idx,
                poll_io_on_heartbeat=poll_io_on_heartbeat,
            )
        var idx = self._clamp_shard_idx(shard_idx)
        if not self._started:
            var ctx = self._shards[idx][].make_compute_ctx(poll_io_on_heartbeat)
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
        var task = _RuntimeComputeRaisesTask[Self.P, R, F](
            sh, fp, self._wait_park_ptr(), poll_io_on_heartbeat
        )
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
            deinit(task^)
            raise err^
        task.has_result = False
        var out = task.result.unsafe_ptr().unsafe_take_pointee()
        deinit(task^)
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
        var wp = self._wait_park_ptr()
        var wpc = self._wait_park_count_ptr()
        var task = _RtBlockOnTask[S](sender^, wp)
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
            self._clock, self._wait_spin_raw, task.result.done, wp, wpc
        )
        _rt_pin_keep_alive(tp)
        if task.result.has_err:
            task.result.has_err = False
            var err_val = task.result.err.unsafe_ptr().unsafe_take_pointee()
            deinit(task^)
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
            deinit(task^)
            raise IoError.STOPPED.to_error()
        task.result.has_value = False
        var out = task.result.value.unsafe_ptr().unsafe_take_pointee()
        deinit(task^)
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
        var wp = self._wait_park_ptr()
        var wpc = self._wait_park_count_ptr()
        var task = _RtFiberRetIoErrTask[Self.P, R, F](
            sh, func^, usable_stack_bytes, wp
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
        _rt_wait_done(self._clock, self._wait_spin_raw, task.done, wp, wpc)
        _rt_pin_keep_alive(tp)
        if task.has_err:
            var ec = task.err_code
            deinit(task^)
            raise IoError(ec)
        task.has_result = False
        var out = task.result.unsafe_ptr().unsafe_take_pointee()
        deinit(task^)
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
        var wp = self._wait_park_ptr()
        var wpc = self._wait_park_count_ptr()
        var task = _RtFiberRetErrTask[Self.P, R, F](
            sh, func^, usable_stack_bytes, wp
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
        _rt_wait_done(self._clock, self._wait_spin_raw, task.done, wp, wpc)
        _rt_pin_keep_alive(tp)
        if task.has_err:
            task.has_err = False
            var err = task.err.unsafe_ptr().unsafe_take_pointee()
            deinit(task^)
            raise err^
        task.has_result = False
        var out = task.result.unsafe_ptr().unsafe_take_pointee()
        deinit(task^)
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
        var wp = self._wait_park_ptr()
        var wpc = self._wait_park_count_ptr()
        var task = _RtFiberRetPureTask[Self.P, R, F](
            sh, func^, usable_stack_bytes, wp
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
        _rt_wait_done(self._clock, self._wait_spin_raw, task.done, wp, wpc)
        _rt_pin_keep_alive(tp)
        if task.has_err:
            var ec = task.err_code
            deinit(task^)
            raise IoError(ec)
        task.has_result = False
        var out = task.result.unsafe_ptr().unsafe_take_pointee()
        deinit(task^)
        return out^

    def spawn_fiber_on_shard[
        F: def(mut FiberIo[Self.P]) raises -> None,
    ](
        mut self,
        shard_idx: Int,
        var func: F,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises -> ShardFiberHandle[Self.P, F]:
        """Non-blocking fiber spawn onto `shard_idx` returning a joinable `ShardFiberHandle` (`1.3`).
        """
        var idx = self._clamp_shard_idx(shard_idx)
        var sh = Pointer(to=self._shards[idx][]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var func_box = MaybeUninit[F](func^)
        var fp = func_box.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        var wp = self._wait_park_ptr()
        var ac = Optional(
            Pointer(to=self._active_spawned_fibers).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
        )
        var ft_copy = self._force_teardown.copy()

        def _mk_task() {
            imm sh, imm fp, imm usable_stack_bytes, imm wp, imm ac
        } -> _RtDetachedFiberTask[Self.P, F]:
            return _RtDetachedFiberTask[Self.P, F](
                sh, fp.unsafe_take_pointee(), usable_stack_bytes, wp, ac
            )

        var boxed = OwnedPointer[_RtDetachedFiberTask[Self.P, F]](
            init_with=_mk_task
        )
        forget_deinit(func_box^)
        if not self._started:
            boxed[].active_counter = None
            var exec = FiberExecutor(self._shards[idx][])
            if boxed[].has_func:
                boxed[].has_func = False
                var fn_val = boxed[].func.unsafe_ptr().unsafe_take_pointee()
                try:
                    exec.run_fiber(fn_val^, boxed[].usable_stack_bytes)
                except err:
                    boxed[].err.unsafe_ptr().unsafe_write(err^)
                    boxed[].has_err = True
            boxed[].header.state = OpStateCode.DONE
            boxed[].done.store[ordering=Ordering.release](_WAIT_DONE)
            return ShardFiberHandle[Self.P, F](
                boxed^, self._clock, self._wait_spin_raw, wp, ft_copy^
            )

        _ = self._active_spawned_fibers.fetch_add[ordering=Ordering.relaxed](1)
        var hdr_ptr = Pointer(to=boxed[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.submit_local_task(idx, hdr_ptr)
        return ShardFiberHandle[Self.P, F](
            boxed^, self._clock, self._wait_spin_raw, wp, ft_copy^
        )

    def run_on_all_shards[
        F: def(mut FiberIo[Self.P], Int, StopToken) raises -> None,
    ](
        mut self,
        func: F,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises:
        """Runs `func(io, shard_idx, stop_token)` concurrently on EVERY P-core shard (`1.3`).

        Each shard receives its own shard-confined `StopToken` from the
        `Runtime`'s `MultiShardStopSource`. Returns once all shards complete,
        propagating the first raised error (if any) without UAF.
        """
        var fp = (
            Pointer(to=func)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        if not self._started:
            var tok0 = self.stop_token(0)
            var tok0_ptr = Pointer(to=tok0).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var exec = FiberExecutor(self._shards[0][])

            def _entry0(mut io: FiberIo[Self.P]) raises {imm fp, imm tok0_ptr}:
                fp.unsafe_bitcast[F]()[](io, 0, tok0_ptr[].copy())

            exec.run_fiber(_entry0, usable_stack_bytes)
            deinit(tok0^)
            return

        _rt_pin_keep_alive(fp)
        var wp = self._wait_park_ptr()
        var wpc = self._wait_park_count_ptr()
        var tasks = List[OwnedPointer[_RtShardFiberTask[Self.P, F]]](
            capacity=self._num_p
        )
        for i in range(self._num_p):
            var sh = Pointer(to=self._shards[i][]).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var tok = self.stop_token(i)
            var tok_ptr = Pointer(to=tok).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()

            def _mk_shard_task() {
                imm sh,
                imm fp,
                imm i,
                imm tok_ptr,
                imm usable_stack_bytes,
                imm wp,
            } -> _RtShardFiberTask[Self.P, F]:
                return _RtShardFiberTask[Self.P, F](
                    sh, fp, i, tok_ptr[].copy(), usable_stack_bytes, wp
                )

            tasks.append(
                OwnedPointer[_RtShardFiberTask[Self.P, F]](
                    init_with=_mk_shard_task
                )
            )
            deinit(tok^)

        for i in range(self._num_p):
            self.submit_local_task(
                i,
                Pointer(to=tasks[i][].header).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
            )

        for i in range(self._num_p):
            _rt_wait_done(
                self._clock, self._wait_spin_raw, tasks[i][].done, wp, wpc
            )
        _rt_pin_keep_alive(fp)

        for i in range(self._num_p):
            if tasks[i][].has_err:
                tasks[i][].has_err = False
                var err = tasks[i][].err.unsafe_ptr().unsafe_take_pointee()
                deinit(tasks^)
                raise err^
        deinit(tasks^)

    def start_serving_all_shards[
        H: def(
            mut FiberIo[Self.P], var TcpStream, Int, StopToken
        ) raises -> None,
    ](
        mut self,
        addr: SockAddr,
        var handler: H,
        backlog: Int32 = 128,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises -> MultiShardServer[Self.P, H]:
        """Starts multi-shard TCP serving across all P-core shards and returns
        a `MultiShardServer` handle once all listeners/workers are bound (`1.3`).

        - On Linux (`io_uring` / `epoll`): every P-shard binds `SO_REUSEPORT`
          (Shard 0 resolves ephemeral port `0` first) for kernel-balanced accepts.
        - On macOS (`kqueue`): Shard 0 accepts with `accept_resilient` (`13.6`)
          and hands off accepted FDs round-robin across shards via zero-alloc
          `RigtorpSpsc` + Dekker wakeups.
        - Enforces `RuntimeLimits` (`13.7`), zero-leak `IoGroup` reaping (`3.2`),
          and coordinates shutdown across all shards via `MultiShardStopSource`.
        """
        var use_mac_handoff = False
        comptime if CompilationTarget.is_macos() and Self.P != SimProactor:
            use_mac_handoff = self._num_p > 1

        var n_active = 1 if (
            not self._started or Self.P == SimProactor
        ) else self._num_p
        var active_ptr = Pointer(
            to=self._active_served_shards
        ).unsafe_origin_cast[MutUntrackedOrigin]()
        var stop_ptr = Pointer(to=self._multi_stop).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var h_box = MaybeUninit[H](handler^)
        var h_box_ptr = h_box.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _mk_state() {
            imm h_box_ptr, imm active_ptr, imm stop_ptr, imm n_active
        } -> _RtServeState[Self.P, H]:
            return _RtServeState[Self.P, H](
                h_box_ptr.unsafe_take_pointee(),
                active_ptr,
                stop_ptr,
                n_active,
            )

        var state = OwnedPointer[_RtServeState[Self.P, H]](init_with=_mk_state)
        forget_deinit(h_box^)

        var hp = (
            state[]
            .handler.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var shared_ptr = Pointer(to=state[].shared).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        if use_mac_handoff and n_active > 1:
            for i in range(n_active):
                var w = self._shards[i][].waker()

                def _mk_hslot() -> _FdHandoffSlot:
                    return _FdHandoffSlot()

                var hs = OwnedPointer[_FdHandoffSlot](init_with=_mk_hslot)
                hs[].waker = Optional(w^)
                state[].handoff_ptrs.append(
                    Pointer(to=hs[]).unsafe_origin_cast[MutUntrackedOrigin]()
                )
                state[].handoff_slots.append(hs^)

        var hptrs_opt: Optional[
            MutPointer[
                MutPointer[_FdHandoffSlot, MutUntrackedOrigin],
                MutUntrackedOrigin,
            ]
        ] = (
            Optional(
                state[]
                .handoff_ptrs.unsafe_ptr()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            ) if len(state[].handoff_ptrs)
            > 0 else None
        )

        var wp = self._wait_park_ptr()
        for i in range(n_active):
            var sh = Pointer(to=self._shards[i][]).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var tok = self.stop_token(i)
            var tok_ptr = Pointer(to=tok).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var a_copy = addr.copy()
            var a_ptr = Pointer(to=a_copy).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()

            def _mk_serve_task() {
                imm sh,
                imm hp,
                imm shared_ptr,
                imm hptrs_opt,
                imm n_active,
                imm i,
                imm a_ptr,
                imm backlog,
                imm tok_ptr,
                imm usable_stack_bytes,
                imm use_mac_handoff,
                imm wp,
            } -> _RtServeShardTask[Self.P, H]:
                return _RtServeShardTask[Self.P, H](
                    sh,
                    hp,
                    shared_ptr,
                    hptrs_opt,
                    n_active,
                    i,
                    a_ptr[].copy(),
                    backlog,
                    tok_ptr[].copy(),
                    usable_stack_bytes,
                    use_mac_handoff,
                    wp,
                )

            state[].tasks.append(
                OwnedPointer[_RtServeShardTask[Self.P, H]](
                    init_with=_mk_serve_task
                )
            )
            deinit(tok^)
            deinit(a_copy^)

        _ = self._active_served_shards.fetch_add[ordering=Ordering.relaxed](
            n_active
        )

        if not self._started:
            var exec = FiberExecutor(self._shards[0][])
            var task_ptr = Pointer(to=state[].tasks[0][]).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            _ = state[].shared.active_shards.fetch_add[
                ordering=Ordering.relaxed
            ](1)

            def _run_unstarted_serve(
                mut sio: FiberIo[Self.P],
            ) raises {imm task_ptr}:
                _rt_serve_shard_run[Self.P, H](sio, task_ptr)

            try:
                exec.run_fiber(_run_unstarted_serve, usable_stack_bytes)
            except err:
                task_ptr[].err.unsafe_ptr().unsafe_write(err^)
                task_ptr[].has_err = True
            _ = state[].shared.active_shards.fetch_sub[
                ordering=Ordering.release
            ](1)
            task_ptr[].header.state = OpStateCode.DONE
            task_ptr[].done.store[ordering=Ordering.release](_WAIT_DONE)
            return MultiShardServer[Self.P, H](
                state^, self._clock, self._wait_spin_raw, wp
            )

        for i in range(n_active):
            self.submit_local_task(
                i,
                Pointer(to=state[].tasks[i][].header).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
            )

        # Wait until all listener/worker shards are bound (or failed/exited).
        while (
            state[].shared.shards_bound.load[ordering=Ordering.acquire]()
            < n_active
            and state[].shared.bound_failed.load[ordering=Ordering.acquire]()
            == 0
            and not self.stop_requested()
        ):
            var all_done = True
            for i in range(n_active):
                if (
                    state[].tasks[i][].done.load[ordering=Ordering.acquire]()
                    == 0
                ):
                    all_done = False
                    break
            if all_done:
                break
            sleep(0.0001)

        if state[].shared.bound_failed.load[ordering=Ordering.acquire]() != 0:
            var srv = MultiShardServer[Self.P, H](
                state^,
                self._clock,
                self._wait_spin_raw,
                wp,
                self._force_teardown.copy(),
            )
            srv^.wait()
            raise IoError.ADDRINUSE.to_error()

        return MultiShardServer[Self.P, H](
            state^,
            self._clock,
            self._wait_spin_raw,
            wp,
            self._force_teardown.copy(),
        )

    def serve_all_shards[
        H: def(
            mut FiberIo[Self.P], var TcpStream, Int, StopToken
        ) raises -> None,
    ](
        mut self,
        addr: SockAddr,
        var handler: H,
        backlog: Int32 = 128,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
        on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]] = None,
        ready_flag: Optional[
            MutPointer[Atomic[UInt8], MutUntrackedOrigin]
        ] = None,
    ) raises:
        """Blocking multi-shard TCP server orchestration across all P-core shards (`1.3`).
        """
        var srv = self.start_serving_all_shards(
            addr,
            handler^,
            backlog=backlog,
            usable_stack_bytes=usable_stack_bytes,
        )
        if case .some(bp) = on_bound:
            bp[] = srv.local_addr()
        if case .some(rf) = ready_flag:
            rf[].store[ordering=Ordering.release](UInt8(1))
        srv^.wait()

    def serve_all_shards[
        H: def(mut FiberIo[Self.P], var TcpStream) raises -> None,
    ](
        mut self,
        addr: SockAddr,
        handler: H,
        backlog: Int32 = 128,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
        on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]] = None,
        ready_flag: Optional[
            MutPointer[Atomic[UInt8], MutUntrackedOrigin]
        ] = None,
    ) raises:
        """Concise 2-argument handler overload of `serve_all_shards` (`1.3`)."""
        var hp = (
            Pointer(to=handler)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

        def _wrapped(
            mut cio: FiberIo[Self.P],
            var conn: TcpStream,
            shard_idx: Int,
            tok: StopToken,
        ) raises {imm hp}:
            hp.unsafe_bitcast[H]()[](cio, conn^)

        self.serve_all_shards(
            addr,
            _wrapped,
            backlog=backlog,
            usable_stack_bytes=usable_stack_bytes,
            on_bound=on_bound,
            ready_flag=ready_flag,
        )

    def serve_all_shards[
        H: def(
            mut FiberIo[Self.P], var TcpStream, SockAddr, Int, StopToken
        ) raises -> None,
    ](
        mut self,
        addr: SockAddr,
        handler: H,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
        max_connections_per_shard: Int = 0,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
        on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]] = None,
        ready_flag: Optional[
            MutPointer[Atomic[UInt8], MutUntrackedOrigin]
        ] = None,
    ) raises:
        """Multi-shard TCP server yielding `(TcpStream, peer_addr, shard_idx, stop_token)`.
        """
        var sharded = ShardedTcpListener.create(
            self,
            addr,
            reuse_port=reuse_port,
            backlog=backlog,
            on_bound=on_bound,
            ready_flag=ready_flag,
        )
        var sharded_ptr = Pointer(to=sharded).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var hp = (
            Pointer(to=handler)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var shards_ptr = self._shards.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var n_shards_total = self._num_p

        def _shard_fn(
            mut sio: FiberIo[Self.P], sid: Int, tok: StopToken
        ) raises {
            var sharded_ptr,
            var hp,
            var shards_ptr,
            var n_shards_total,
            var max_connections_per_shard,
            var usable_stack_bytes,
        }:
            var grp = IoGroup.for_io(sio)
            var cap = max_connections_per_shard
            if cap <= 0 and sid < n_shards_total:
                cap = shards_ptr[unsafe_offset=sid][].limits.connection_cap()
            if cap > 0:
                grp.set_max_concurrency(cap)
            var tok_copy = tok.copy()
            var tok_ptr = Pointer(to=tok_copy).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var loop_err: Optional[Error] = None
            try:
                var acc = sharded_ptr[].open_shard(sio, sid, tok)
                with acc^.closing(sio) as a:
                    while not tok.stop_requested():
                        var accepted: Tuple[TcpStream, SockAddr]
                        try:
                            accepted = a.accept(sio, tok)
                        except acc_err:
                            if (
                                acc_err == IoError.STOPPED
                                or acc_err == IoError.CANCELED
                            ):
                                break
                            raise acc_err.to_error()
                        var s_val, peer_val = accepted^
                        if (
                            sid < n_shards_total
                            and not shards_ptr[
                                unsafe_offset=sid
                            ][].within_slab_limit()
                        ):
                            try:
                                s_val^.close(sio)
                            except _:
                                pass
                            continue
                        var arg = _PeerConnArg(s_val^, peer_val)

                        def _conn_entry(
                            mut cio: FiberIo[Self.P], var a_arg: _PeerConnArg
                        ) raises {var hp, var sid, var tok_ptr}:
                            var c, p = a_arg^.into_parts()
                            try:
                                hp.unsafe_bitcast[H]()[](
                                    cio, c^, p, sid, tok_ptr[].copy()
                                )
                            except _:
                                pass

                        grp.spawn(sio, arg^, _conn_entry, usable_stack_bytes)
                        _ = grp.reap_completed(sio.worker())
            except e:
                loop_err = Optional(e^)
            _ = grp^.wait_all(sio)
            deinit(tok_copy^)
            if case .some(ref err) = loop_err:
                raise err.copy()

        self.run_on_all_shards(_shard_fn, usable_stack_bytes=usable_stack_bytes)
        _ = sharded^

    def serve_service_all_shards[
        M: MakeService & Sync,
        H: def(
            mut FiberIo[Self.P],
            var TcpStream,
            SockAddr,
            var M.Svc,
            Int,
            StopToken,
        ) raises -> None,
    ](
        mut self,
        addr: SockAddr,
        mut make_service: M,
        conn_handler: H,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
        max_connections_per_shard: Int = 0,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
        on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]] = None,
        ready_flag: Optional[
            MutPointer[Atomic[UInt8], MutUntrackedOrigin]
        ] = None,
    ) raises:
        """Multi-shard TCP server integrating `MakeService` init + `on_shard_shutdown` hooks.

        On every P-core shard:
        1. Calls `make_service.make_service(shard_idx)` under a lock.
        2. Coordinates Linux `SO_REUSEPORT` port-0 bind or macOS Shard-0 FD
           handoff via `ShardedTcpListener`, yielding `(TcpStream, SockAddr)`.
        3. Runs `conn_handler(cio, stream^, peer_addr, svc.copy(), shard_idx, tok)`
           in a bounded `IoGroup`.
        4. Drains all active connection fibers via `grp^.wait_all(sio)` and
           invokes `make_service.on_shard_shutdown(sio, svc)` before dropping
           `svc` on its owning shard thread.
        """
        var sharded = ShardedTcpListener.create(
            self,
            addr,
            reuse_port=reuse_port,
            backlog=backlog,
            on_bound=on_bound,
            ready_flag=ready_flag,
        )
        var make_lock = SpinLock()
        var sharded_ptr = Pointer(to=sharded).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var make_ptr = Pointer(to=make_service).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var lock_ptr = Pointer(to=make_lock).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var hp = (
            Pointer(to=conn_handler)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var shards_ptr = self._shards.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var n_shards_total = self._num_p

        def _shard_fn(
            mut sio: FiberIo[Self.P], sid: Int, tok: StopToken
        ) raises {
            var sharded_ptr,
            var make_ptr,
            var lock_ptr,
            var hp,
            var shards_ptr,
            var n_shards_total,
            var max_connections_per_shard,
            var usable_stack_bytes,
        }:
            lock_ptr[].lock()
            var svc: M.Svc
            try:
                svc = make_ptr[].make_service(sid)
            except mk_err:
                lock_ptr[].unlock()
                raise mk_err^
            lock_ptr[].unlock()

            var grp = IoGroup.for_io(sio)
            var cap = max_connections_per_shard
            if cap <= 0 and sid < n_shards_total:
                cap = shards_ptr[unsafe_offset=sid][].limits.connection_cap()
            if cap > 0:
                grp.set_max_concurrency(cap)
            var tok_copy = tok.copy()
            var tok_ptr = Pointer(to=tok_copy).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var loop_err: Optional[Error] = None
            try:
                var acc = sharded_ptr[].open_shard(sio, sid, tok)
                with acc^.closing(sio) as a:
                    while not tok.stop_requested():
                        var accepted: Tuple[TcpStream, SockAddr]
                        try:
                            accepted = a.accept(sio, tok)
                        except acc_err:
                            if (
                                acc_err == IoError.STOPPED
                                or acc_err == IoError.CANCELED
                            ):
                                break
                            raise acc_err.to_error()
                        var s_val, peer_val = accepted^
                        if (
                            sid < n_shards_total
                            and not shards_ptr[
                                unsafe_offset=sid
                            ][].within_slab_limit()
                        ):
                            try:
                                s_val^.close(sio)
                            except _:
                                pass
                            continue
                        var arg = _ServiceConnArg[M.Svc](
                            s_val^, peer_val, svc.copy()
                        )

                        def _conn_entry(
                            mut cio: FiberIo[Self.P],
                            var a_arg: _ServiceConnArg[M.Svc],
                        ) raises {var hp, var sid, var tok_ptr}:
                            var c, p, conn_svc = a_arg^.into_parts()
                            try:
                                hp.unsafe_bitcast[H]()[](
                                    cio,
                                    c^,
                                    p,
                                    conn_svc^,
                                    sid,
                                    tok_ptr[].copy(),
                                )
                            except _:
                                pass

                        grp.spawn(sio, arg^, _conn_entry, usable_stack_bytes)
                        _ = grp.reap_completed(sio.worker())
            except e:
                loop_err = Optional(e^)

            # Wait for ALL active connection fibers, then invoke on_shard_shutdown
            # BEFORE dropping the shard-local `!Send` service instance!
            _ = grp^.wait_all(sio)
            make_ptr[].on_shard_shutdown(sio, svc)
            deinit(tok_copy^)
            _ = svc^
            if case .some(ref err) = loop_err:
                raise err.copy()

        self.run_on_all_shards(_shard_fn, usable_stack_bytes=usable_stack_bytes)
        _ = sharded^
        _ = make_lock^

    def _drain_quiesce(
        mut self,
        readiness_delay: Duration,
        drain_timeout: Duration,
    ) -> Tuple[Bool, Int]:
        # Phase 1: mark DRAINING (readiness probe immediately returns False)
        self._phase.store[ordering=Ordering.release](
            RuntimePhase.DRAINING.raw_value()
        )
        var r_delay_ns = readiness_delay.as_ns()
        if r_delay_ns > 0:
            var target_r = self._clock.now_ns() + r_delay_ns
            while self._clock.now_ns() < target_r:
                var rem = target_r - self._clock.now_ns()
                var step_s = (
                    0.001 if rem > UInt64(1_000_000) else Float64(rem) / 1e9
                )
                sleep(step_s)

        # Phase 2: broadcast multi-shard stop and wait up to drain_timeout
        self.request_stop()

        var timeout_ns = drain_timeout.as_ns()
        var phase2_start = self._clock.now_ns()
        var pool = self.blocking_pool_handle()
        var graceful = True

        if self._started:
            while True:
                var stops_done = self._multi_stop.all_shards_quiesced()
                var served_active = self._active_served_shards.load[
                    ordering=Ordering.acquire
                ]()
                var spawned_active = self._active_spawned_fibers.load[
                    ordering=Ordering.acquire
                ]()
                var pending_offloads = pool.pending()
                if (
                    stops_done
                    and served_active <= 0
                    and spawned_active <= 0
                    and pending_offloads <= 0
                ):
                    graceful = True
                    break
                var now = self._clock.now_ns()
                if now >= phase2_start and (now - phase2_start) >= timeout_ns:
                    graceful = False
                    break
                sleep(0.0002)

        return (graceful, pool.pending())

    def drain(
        mut self,
        readiness_delay: Duration = Duration.zero(),
        drain_timeout: Duration = Duration.secs(5),
    ) -> DrainOutcome:
        """Bounded two-phase graceful drain (`STARTING -> READY -> DRAINING -> STOPPED`, `12.9`).

        - Phase 1: Flip `is_ready()` to `False` (`DRAINING`) and wait
          `readiness_delay` so load balancers stop routing new requests.
        - Phase 2: Broadcast `MultiShardStopSource.request_stop()` to all shards
          and wait up to `drain_timeout` for in-flight shard tasks, spawned
          fibers, and blocking offloads to quiesce.
        - On `drain_timeout` expiry (`graceful == False`), dumps remaining
          wedged fibers and pending offloads via `dump_diagnostics()` (`12.7`)
          to stderr before force-teardown (`shutdown()`).

        Cooperative shutdown note:
            Stackful fibers cannot unwind suspended frames during forced
            `shutdown()`; fibers must observe `StopToken` and exit cleanly
            during `drain_timeout` so stack-local linear/RAII guards run their
            destructors. Any fibers still suspended at forced teardown are
            counted in `abandoned_fibers()` / `abandoned_fibers_quarantined()`
            and reported by `dump_diagnostics()`.
        """
        var start_ns = self._clock.now_ns()
        var res = self._drain_quiesce(readiness_delay, drain_timeout)
        var graceful = res[0]
        var rem_offloads = res[1]
        if not graceful:
            self.dump_diagnostics_to_stderr()
        self.shutdown()
        var end_ns = self._clock.now_ns()
        var elapsed = (end_ns - start_ns) if end_ns >= start_ns else UInt64(0)
        return DrainOutcome(graceful, elapsed, rem_offloads)

    def drain[
        W: Writer
    ](
        mut self,
        readiness_delay: Duration,
        drain_timeout: Duration,
        mut diag_writer: W,
        emit_to_stderr: Bool = False,
    ) -> DrainOutcome:
        """Two-phase `drain` emitting wedged-fiber diagnostics to `diag_writer` on timeout (`12.9`).
        """
        var start_ns = self._clock.now_ns()
        var res = self._drain_quiesce(readiness_delay, drain_timeout)
        var graceful = res[0]
        var rem_offloads = res[1]
        if not graceful:
            var dump = self.dump_diagnostics_to_string()
            diag_writer.write(dump)
            if emit_to_stderr:
                _rt_write_stderr(dump)
        self.shutdown()
        var end_ns = self._clock.now_ns()
        var elapsed = (end_ns - start_ns) if end_ns >= start_ns else UInt64(0)
        return DrainOutcome(graceful, elapsed, rem_offloads)

    def _start_impl(mut self, fail_after_p: Int = -1) raises:
        if self._started:
            return
        self._stop_signal_watcher_thread()
        self._shutdown_done = False
        self._shutdown_done_atomic.store[ordering=Ordering.release](UInt8(0))
        self._p_threads_active.store[ordering=Ordering.release](UInt8(0))
        self._force_teardown[].store[ordering=Ordering.release](UInt8(0))
        self._phase.store[ordering=Ordering.release](
            RuntimePhase.STARTING.raw_value()
        )
        self._stop_flag[].store[ordering=.release](UInt8(0))
        self._workers_ready[].store[ordering=Ordering.release](Int64(0))
        var stop_ptr = Pointer(to=self._stop_flag[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var ready_ptr = Pointer(to=self._workers_ready[]).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        self._p_args.clear()
        self._p_threads.clear()
        self._e_args.clear()
        self._e_threads.clear()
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
                    ready_ptr,
                    self._topology.shard_cpu_id(i),
                    p_qos,
                )
            )
        for e in range(self._num_e):
            var st_ptr = Pointer(to=self._e_states[e][]).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            self._e_args.append(
                _EWorkerArgs(
                    st_ptr,
                    stop_ptr,
                    ready_ptr,
                    self._topology.shard_cpu_id(self._num_p + e),
                )
            )

        try:
            for e in range(self._num_e):
                self._e_threads.append(
                    Thread.spawn(
                        _e_worker_entry,
                        Pointer(to=self._e_args[e])
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUntrackedOrigin](),
                    )
                )

            if self._num_e > 0:
                var bpool = self.blocking_pool_handle()
                for i in range(self._num_p):
                    self._shards[i][].set_blocking_pool(bpool)

            for i in range(self._num_p):
                if fail_after_p >= 0 and i >= fail_after_p:
                    raise Error("injected partial-start failure")
                self._p_threads.append(
                    Thread.spawn(
                        _p_worker_entry[Self.P],
                        Pointer(to=self._p_args[i])
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUntrackedOrigin](),
                    )
                )

            if self.config.enable_heartbeat and self._num_p > 0:
                self._hb_monitor[].start()

            # Cold-path startup fence: wait for all spawned P-shard threads
            # (including one-time `_WorkerSigAltStack` setup) and E-core workers
            # to complete thread entry before publishing READY (zero hot-path cost).
            var expected_workers = Int64(self._num_e + self._num_p)
            var ready_spins = 0
            while (
                self._workers_ready[].load[ordering=Ordering.acquire]()
                < expected_workers
                and ready_spins < 40_000
            ):
                if ready_spins < 256:
                    cpu_relax()
                else:
                    sleep(0.00005)
                ready_spins += 1

            self._started_ns = self._clock.now_ns()
            self._started_ns_atomic.store[ordering=Ordering.release](
                self._started_ns
            )
            self._p_threads_active.store[ordering=Ordering.release](
                UInt8(1) if len(self._p_threads) > 0 else UInt8(0)
            )
            self._started = True
            self._started_atomic.store[ordering=Ordering.release](UInt8(1))
            self._phase.store[ordering=Ordering.release](
                RuntimePhase.READY.raw_value()
            )
            if self.config.enable_signal_handler:
                self._shutdown_sig_enabled = True
                self._shutdown_sig_set = self.config.shutdown_signals
                try:
                    self._sync_signal_watcher()
                except err:
                    raise err.to_error()
            elif self._diag_sigusr1_enabled:
                try:
                    self._sync_signal_watcher()
                except err:
                    raise err.to_error()
        except err:
            # Cleanly signal and join any already-spawned P/E threads and stop
            # HeartbeatMonitor before unwinding so no thread outlives `Runtime`.
            self.shutdown()
            raise err^

    def start(mut self) raises:
        self._start_impl(-1)

    def shutdown(mut self):
        if self._shutdown_done:
            return
        # Stop & join the signal watcher thread FIRST so `_sig_thread` cannot
        # run `dump_diagnostics()` or observe partial teardown of `_p_threads`,
        # `_lazy_blocking_pool`, or shard `FiberExecutor` instances.
        self._stop_signal_watcher_thread()
        self._shutdown_sig_enabled = False
        self._diag_sigusr1_enabled = False
        self._diag_sigusr1_atomic.store[ordering=Ordering.release](UInt8(0))
        self._shutdown_done = True
        self._shutdown_done_atomic.store[ordering=Ordering.release](UInt8(1))
        self._phase.store[ordering=Ordering.release](
            RuntimePhase.DRAINING.raw_value()
        )

        # 1a. Broadcast Runtime-owned & external MultiShardStopSources across ALL
        #     shards while shards are live so StopCallbackNodes run on their own
        #     owning shards (Gap 3.5).
        var has_owned_stop = (
            self._owned_stop_active.load[ordering=Ordering.relaxed]()
            != UInt8(0)
            and not self._multi_stop.stop_requested()
        )
        if (has_owned_stop or len(self._ext_multi_stops) > 0) and len(
            self._shards
        ) > 0:
            if self._started:
                if has_owned_stop:
                    _ = self._multi_stop.request_stop()
                for j in range(len(self._ext_multi_stops)):
                    _ = self._ext_multi_stops[j][].request_stop()
                if has_owned_stop:
                    _ = self._multi_stop.wait_quiesced(UInt64(2_000_000_000))
                for j in range(len(self._ext_multi_stops)):
                    _ = self._ext_multi_stops[j][].wait_quiesced(
                        UInt64(2_000_000_000)
                    )
            elif len(self._p_threads) == 0:
                if has_owned_stop:
                    for i in range(self._num_p):
                        self._multi_stop.request_stop_inline(
                            i, self._shards[i][]
                        )
                for j in range(len(self._ext_multi_stops)):
                    var ms = self._ext_multi_stops[j]
                    var lim = ms[].num_shards()
                    var n = lim if lim < self._num_p else self._num_p
                    for i in range(n):
                        ms[].request_stop_inline(i, self._shards[i][])

        # 1b. Quiesce legacy single-shard external StopSources on Shard 0.
        if len(self._stop_sources) > 0 and len(self._shards) > 0:
            if self._started:
                var wp = self._wait_park_ptr()
                var wpc = self._wait_park_count_ptr()
                var stop_task = _RtShutdownStopTask(
                    self._stop_sources.unsafe_ptr().unsafe_origin_cast[
                        MutUntrackedOrigin
                    ](),
                    len(self._stop_sources),
                    wp,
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
                _rt_wait_done(
                    self._clock, self._wait_spin_raw, stop_task.done, wp, wpc
                )
                _rt_pin_keep_alive(tp)
                deinit(stop_task^)
            elif len(self._p_threads) == 0:
                var wh = self._shards[0][].worker_handle()
                for i in range(len(self._stop_sources)):
                    _ = self._stop_sources[i][].request_stop(wh)

        # 2. Detach blocking pool handles & signal all P-shards and OS-parked
        #    E-workers to drain and exit.
        for i in range(self._num_p):
            self._shards[i][].clear_blocking_pool()
        self._stop_flag[].store[ordering=.release](UInt8(1))
        for i in range(self._num_p):
            self._shards[i][].doorbell().ring_if_parked()
        for e in range(self._num_e):
            self._e_states[e][].wake_if_parked()

        # 3. Join ALL spawned worker threads (including partial-start threads,
        #    while keeping _p_args / _e_args alive!) regardless of `_started`.
        if len(self._p_threads) > 0 or len(self._e_threads) > 0:
            for i in range(len(self._p_threads)):
                _ = self._p_threads[i].join()
            for e in range(len(self._e_threads)):
                _ = self._e_threads[e].join()
            self._p_threads.clear()
            self._e_threads.clear()
        self._p_threads_active.store[ordering=Ordering.release](UInt8(0))
        self._p_args.clear()
        self._e_args.clear()
        self._lazy_blocking_pool[].shutdown()

        # 4. Stop HeartbeatMonitor (signal watcher already joined in step 0)
        self._hb_monitor[].stop()

        # 5. Final bounded drain of any remaining quarantine / remote frees
        #    and destroy abandoned shard fiber executors (safe now that every
        #    worker thread has been joined).
        for i in range(self._num_p):
            _ = self._shards[i][].run_one_tick()
            self._shards[i][].destroy_fiber_exec()
            _ = self._shards[i][].quarantine.reap()
            _ = self._shards[i][].slab.reclaim_remote_frees()

        self._active_spawned_fibers.store[ordering=Ordering.release](0)
        self._force_teardown[].store[ordering=Ordering.release](UInt8(1))
        if self._wait_park[].is_initialized():
            self._wait_park[].lock()
            self._wait_park[].broadcast()
            self._wait_park[].unlock()
        self._global_idle[].store[ordering=.release](0)
        self._started = False
        self._started_atomic.store[ordering=Ordering.release](UInt8(0))
        self._started_ns_atomic.store[ordering=Ordering.release](UInt64(0))
        self._phase.store[ordering=Ordering.release](
            RuntimePhase.STOPPED.raw_value()
        )

    def __enter__(
        mut self,
    ) raises -> RuntimeHandle[origin_of(self), Self.P]:
        """Starts the runtime on `with Runtime(...) as rt:` entry returning a `[]`-free `RuntimeHandle` (`11.4`).
        """
        self.start()
        return RuntimeHandle[origin_of(self), Self.P](Pointer(to=self))

    def __exit__(mut self):
        """Cleanly shuts down the runtime on `with` exit or exception unwind."""
        self.shutdown()

    def __deinit__(deinit self):
        if not self._shutdown_done:
            self.shutdown()
        else:
            self._stop_signal_watcher_thread()


struct RuntimeHandle[origin: MutOrigin, P: Proactor = DefaultProactor](
    TrivialRegisterPassable
):
    """Zero-cost 8-byte `[]`-free forwarding view over a scoped `Runtime` (`11.4`).

    Supports both `rt.compute(...)` (zero `[]` derefs!) and legacy
    `rt[].compute(...)` via `__getitem__` with identical register ABI.
    """

    var _ptr: MutPointer[Runtime[Self.P], Self.origin]

    @inline(.always)
    def __init__(out self, ptr: MutPointer[Runtime[Self.P], Self.origin]):
        self._ptr = ptr

    @inline(.always)
    def __getitem__(self) -> ref[Self.origin] Runtime[Self.P]:
        return self._ptr[]

    @inline(.always)
    def num_p_shards(self) -> Int:
        return self._ptr[].num_p_shards()

    @inline(.always)
    def num_e_workers(self) -> Int:
        return self._ptr[].num_e_workers()

    @inline(.always)
    def global_idle_workers(self) -> Int:
        return self._ptr[].global_idle_workers()

    @inline(.always)
    def shard_ref(self, idx: Int) -> ref[Self.origin] CoreShard[Self.P]:
        return Pointer(to=self._ptr[].shard_ref(idx)).unsafe_origin_cast[
            Self.origin
        ]()[]

    @inline(.always)
    def shard(
        self, idx: Int
    ) -> MutPointer[CoreShard[Self.P], MutUntrackedOrigin]:
        return self._ptr[].shard(idx)

    @inline(.always)
    def waker(self, idx: Int) -> ShardWaker:
        return self._ptr[].waker(idx)

    @inline(.always)
    def oneshot[
        T: Send & Deinitable
    ](self, shard_idx: Int = 0) -> Tuple[OneshotSender[T], OneshotReceiver[T]]:
        return self._ptr[].oneshot[T](shard_idx)

    @inline(.always)
    def bind_spsc[
        T: Send, CAP: Int
    ](
        self,
        mut ch: CoreSpscChannel[T, CAP],
        shard_idx: Int = 0,
        sender_id: UInt8 = 0,
    ):
        self._ptr[].bind_spsc(ch, shard_idx, sender_id)

    @inline(.always)
    def schedule_on(self, target_idx: Int) -> ScheduleOn:
        return self._ptr[].schedule_on(target_idx)

    @inline(.always)
    def blocking_pool_handle(self) -> BlockingPoolHandle:
        return self._ptr[].blocking_pool_handle()

    @inline(.always)
    def phase(self) -> RuntimePhase:
        return self._ptr[].phase()

    @inline(.always)
    def is_ready(self) -> Bool:
        return self._ptr[].is_ready()

    @inline(.always)
    def is_draining(self) -> Bool:
        return self._ptr[].is_draining()

    @inline(.always)
    def mark_draining(self):
        self._ptr[].mark_draining()

    @inline(.always)
    def last_signal(self) -> Int32:
        return self._ptr[].last_signal()

    @inline(.always)
    def inject_signal(self, sig: Int32):
        self._ptr[].inject_signal(sig)

    @inline(.always)
    def enable_shutdown_signals(
        self, signals: SignalSet = SignalSet.shutdown_default()
    ) raises IoError:
        self._ptr[].enable_shutdown_signals(signals)

    @inline(.always)
    def disable_shutdown_signals(self):
        self._ptr[].disable_shutdown_signals()

    @inline(.always)
    def enable_sigusr1_diagnostics(
        self,
        write_to_stderr: Bool = True,
        callback: Optional[DiagnosticsHandlerFn] = None,
        callback_ctx: Optional[MutOpaquePointer[MutUntrackedOrigin]] = None,
    ) raises IoError:
        self._ptr[].enable_sigusr1_diagnostics(
            write_to_stderr, callback, callback_ctx
        )

    @inline(.always)
    def disable_sigusr1_diagnostics(self):
        self._ptr[].disable_sigusr1_diagnostics()

    @inline(.always)
    def diag_dump_count(self) -> UInt64:
        return self._ptr[].diag_dump_count()

    @inline(.always)
    def last_sigusr1_diagnostics(self) -> String:
        return self._ptr[].last_sigusr1_diagnostics()

    @inline(.always)
    def dump_diagnostics[W: Writer](self, mut writer: W):
        self._ptr[].dump_diagnostics(writer)

    @inline(.always)
    def dump_diagnostics_to_string(self) -> String:
        return self._ptr[].dump_diagnostics_to_string()

    @inline(.always)
    def dump_diagnostics_to_stderr(self):
        self._ptr[].dump_diagnostics_to_stderr()

    @inline(.always)
    def liveness_report(self, max_stall: Duration) -> ShardLivenessReport:
        return self._ptr[].liveness_report(max_stall)

    @inline(.always)
    def liveness_check(self, max_stall: Duration) -> Bool:
        return self._ptr[].liveness_check(max_stall)

    @inline(.always)
    def stop_token(self, shard_idx: Int = 0) -> StopToken:
        return self._ptr[].stop_token(shard_idx)

    @inline(.always)
    def stop_requested(self) -> Bool:
        return self._ptr[].stop_requested()

    @inline(.always)
    def request_stop(self):
        self._ptr[].request_stop()

    @inline(.always)
    def register_multi_stop_source(self, mut src: MultiShardStopSource):
        self._ptr[].register_multi_stop_source(src)

    @inline(.always)
    def unregister_multi_stop_source(self, mut src: MultiShardStopSource):
        self._ptr[].unregister_multi_stop_source(src)

    @inline(.always)
    def register_stop_source(
        self, src: MutPointer[StopSource, MutUntrackedOrigin]
    ):
        self._ptr[].register_stop_source(src)

    @inline(.always)
    def register_stop_source(self, mut src: StopSource):
        self._ptr[].register_stop_source(src)

    @inline(.always)
    def unregister_stop_source(
        self, src: MutPointer[StopSource, MutUntrackedOrigin]
    ):
        self._ptr[].unregister_stop_source(src)

    @inline(.always)
    def unregister_stop_source(self, mut src: StopSource):
        self._ptr[].unregister_stop_source(src)

    @inline(.always)
    def register_stop_guard[
        src_origin: MutOrigin
    ](
        self,
        ref[src_origin] src: StopSource,
        out reg: StopSourceGuard[Self.P, Self.origin, src_origin],
    ):
        reg = self._ptr[].register_stop_guard(src)

    @inline(.always)
    def submit_send_task(
        self,
        shard_idx: Int,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ):
        self._ptr[].submit_send_task(shard_idx, op)

    @inline(.always)
    def submit_local_task(
        self,
        shard_idx: Int,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ):
        self._ptr[].submit_local_task(shard_idx, op)

    @inline(.always)
    def wait_park_count(self) -> UInt64:
        return self._ptr[].wait_park_count()

    @inline(.always)
    def submit_with_priority(
        self,
        priority: TaskPriority,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        shard_idx: Int = 0,
    ):
        self._ptr[].submit_with_priority(priority, op, shard_idx)

    @inline(.always)
    def spawn_with_priority(
        self,
        priority: TaskPriority,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        shard_idx: Int = 0,
    ):
        self._ptr[].spawn_with_priority(priority, op, shard_idx)

    @inline(.always)
    def submit_ecore_offload(
        self, op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        self._ptr[].submit_ecore_offload(op)

    @inline(.always)
    def compute_with_priority[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) -> R,
    ](
        self,
        priority: TaskPriority,
        func: F,
        shard_idx: Int = 0,
        poll_io_on_heartbeat: Bool = False,
    ) -> R:
        return self._ptr[].compute_with_priority(
            priority,
            func,
            shard_idx=shard_idx,
            poll_io_on_heartbeat=poll_io_on_heartbeat,
        )

    @inline(.always)
    def compute_with_priority[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) raises -> R,
    ](
        self,
        priority: TaskPriority,
        func: F,
        shard_idx: Int = 0,
        poll_io_on_heartbeat: Bool = False,
    ) raises -> R:
        return self._ptr[].compute_with_priority(
            priority,
            func,
            shard_idx=shard_idx,
            poll_io_on_heartbeat=poll_io_on_heartbeat,
        )

    @inline(.always)
    def compute[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) -> R,
    ](
        self,
        func: F,
        shard_idx: Int = 0,
        priority: TaskPriority = TaskPriority.LATENCY,
        poll_io_on_heartbeat: Bool = False,
    ) -> R:
        return self._ptr[].compute(
            func,
            shard_idx=shard_idx,
            priority=priority,
            poll_io_on_heartbeat=poll_io_on_heartbeat,
        )

    @inline(.always)
    def compute[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) raises -> R,
    ](
        self,
        func: F,
        shard_idx: Int = 0,
        priority: TaskPriority = TaskPriority.LATENCY,
        poll_io_on_heartbeat: Bool = False,
    ) raises -> R:
        return self._ptr[].compute(
            func,
            shard_idx=shard_idx,
            priority=priority,
            poll_io_on_heartbeat=poll_io_on_heartbeat,
        )

    @inline(.always)
    def parallel_for_chunks[
        BodyFn: def(mut ComputeCtx, Int, Int) -> None
    ](
        self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ):
        self._ptr[].parallel_for_chunks(start, end, min_chunk, body, shard_idx)

    @inline(.always)
    def parallel_for_chunks[
        BodyFn: def(mut ComputeCtx, Int, Int) raises -> None
    ](
        self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ) raises:
        self._ptr[].parallel_for_chunks(start, end, min_chunk, body, shard_idx)

    @inline(.always)
    def parallel_for_chunks[
        BodyFn: def(Int, Int) -> None
    ](
        self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ):
        self._ptr[].parallel_for_chunks(start, end, min_chunk, body, shard_idx)

    @inline(.always)
    def parallel_for_chunks[
        BodyFn: def(Int, Int) raises -> None
    ](
        self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ) raises:
        self._ptr[].parallel_for_chunks(start, end, min_chunk, body, shard_idx)

    @inline(.always)
    def parallel_for[
        BodyFn: def(Int) -> None
    ](
        self,
        start: Int,
        end: Int,
        body: BodyFn,
        min_chunk: Int = 0,
        shard_idx: Int = 0,
    ):
        self._ptr[].parallel_for(start, end, body, min_chunk, shard_idx)

    @inline(.always)
    def parallel_for[
        BodyFn: def(Int) raises -> None
    ](
        self,
        start: Int,
        end: Int,
        body: BodyFn,
        min_chunk: Int = 0,
        shard_idx: Int = 0,
    ) raises:
        self._ptr[].parallel_for(start, end, body, min_chunk, shard_idx)

    @inline(.always)
    def parallel_for[
        BodyFn: def(Int, Int) -> None
    ](
        self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ):
        self._ptr[].parallel_for(start, end, min_chunk, body, shard_idx)

    @inline(.always)
    def parallel_for[
        BodyFn: def(Int, Int) raises -> None
    ](
        self,
        start: Int,
        end: Int,
        min_chunk: Int,
        body: BodyFn,
        shard_idx: Int = 0,
    ) raises:
        self._ptr[].parallel_for(start, end, min_chunk, body, shard_idx)

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        self,
        start: Int,
        end: Int,
        min_chunk: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
        shard_idx: Int = 0,
    ) -> T:
        return self._ptr[].parallel_reduce(
            start, end, min_chunk, identity, map_chunk, combine, shard_idx
        )

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        self,
        start: Int,
        end: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
        min_chunk: Int = 0,
        shard_idx: Int = 0,
    ) -> T:
        return self._ptr[].parallel_reduce(
            start, end, identity, map_chunk, combine, min_chunk, shard_idx
        )

    @inline(.always)
    def block_on[
        S: Sender
    ](self, var sender: S, shard_idx: Int = 0) raises -> S.Value:
        return self._ptr[].block_on(sender^, shard_idx)

    @inline(.always)
    def run_fiber[
        R: Movable & Deinitable,
        F: def(mut FiberIo[Self.P]) raises IoError -> R,
    ](
        self,
        var func: F,
        shard_idx: Int = 0,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises IoError -> R:
        return self._ptr[].run_fiber(func^, shard_idx, usable_stack_bytes)

    @inline(.always)
    def run_fiber[
        R: Movable & Deinitable,
        F: def(mut FiberIo[Self.P]) raises -> R,
    ](
        self,
        var func: F,
        shard_idx: Int = 0,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises -> R:
        return self._ptr[].run_fiber(func^, shard_idx, usable_stack_bytes)

    @inline(.always)
    def run_fiber[
        R: Movable & Deinitable,
        F: def(mut FiberIo[Self.P]) -> R,
    ](
        self,
        var func: F,
        shard_idx: Int = 0,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises IoError -> R:
        return self._ptr[].run_fiber(func^, shard_idx, usable_stack_bytes)

    @inline(.always)
    def spawn_fiber_on_shard[
        F: def(mut FiberIo[Self.P]) raises -> None,
    ](
        self,
        shard_idx: Int,
        var func: F,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises -> ShardFiberHandle[Self.P, F]:
        return self._ptr[].spawn_fiber_on_shard(
            shard_idx, func^, usable_stack_bytes
        )

    @inline(.always)
    def run_on_all_shards[
        F: def(mut FiberIo[Self.P], Int, StopToken) raises -> None,
    ](
        self,
        func: F,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises:
        self._ptr[].run_on_all_shards(func, usable_stack_bytes)

    @inline(.always)
    def start_serving_all_shards[
        H: def(
            mut FiberIo[Self.P], var TcpStream, Int, StopToken
        ) raises -> None,
    ](
        self,
        addr: SockAddr,
        var handler: H,
        backlog: Int32 = 128,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
    ) raises -> MultiShardServer[Self.P, H]:
        return self._ptr[].start_serving_all_shards(
            addr, handler^, backlog, usable_stack_bytes
        )

    @inline(.always)
    def serve_all_shards[
        H: def(
            mut FiberIo[Self.P], var TcpStream, Int, StopToken
        ) raises -> None,
    ](
        self,
        addr: SockAddr,
        var handler: H,
        backlog: Int32 = 128,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
        on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]] = None,
        ready_flag: Optional[
            MutPointer[Atomic[UInt8], MutUntrackedOrigin]
        ] = None,
    ) raises:
        self._ptr[].serve_all_shards(
            addr, handler^, backlog, usable_stack_bytes, on_bound, ready_flag
        )

    @inline(.always)
    def serve_all_shards[
        H: def(mut FiberIo[Self.P], var TcpStream) raises -> None,
    ](
        self,
        addr: SockAddr,
        handler: H,
        backlog: Int32 = 128,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
        on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]] = None,
        ready_flag: Optional[
            MutPointer[Atomic[UInt8], MutUntrackedOrigin]
        ] = None,
    ) raises:
        self._ptr[].serve_all_shards(
            addr, handler, backlog, usable_stack_bytes, on_bound, ready_flag
        )

    @inline(.always)
    def serve_all_shards[
        H: def(
            mut FiberIo[Self.P], var TcpStream, SockAddr, Int, StopToken
        ) raises -> None,
    ](
        self,
        addr: SockAddr,
        handler: H,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
        max_connections_per_shard: Int = 0,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
        on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]] = None,
        ready_flag: Optional[
            MutPointer[Atomic[UInt8], MutUntrackedOrigin]
        ] = None,
    ) raises:
        self._ptr[].serve_all_shards(
            addr,
            handler,
            reuse_port=reuse_port,
            backlog=backlog,
            max_connections_per_shard=max_connections_per_shard,
            usable_stack_bytes=usable_stack_bytes,
            on_bound=on_bound,
            ready_flag=ready_flag,
        )

    @inline(.always)
    def serve_service_all_shards[
        M: MakeService & Sync,
        H: def(
            mut FiberIo[Self.P],
            var TcpStream,
            SockAddr,
            var M.Svc,
            Int,
            StopToken,
        ) raises -> None,
    ](
        self,
        addr: SockAddr,
        mut make_service: M,
        conn_handler: H,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
        max_connections_per_shard: Int = 0,
        usable_stack_bytes: Int = FIBER_STACK_USABLE_BYTES,
        on_bound: Optional[MutPointer[SockAddr, MutUntrackedOrigin]] = None,
        ready_flag: Optional[
            MutPointer[Atomic[UInt8], MutUntrackedOrigin]
        ] = None,
    ) raises:
        self._ptr[].serve_service_all_shards(
            addr,
            make_service,
            conn_handler,
            reuse_port=reuse_port,
            backlog=backlog,
            max_connections_per_shard=max_connections_per_shard,
            usable_stack_bytes=usable_stack_bytes,
            on_bound=on_bound,
            ready_flag=ready_flag,
        )

    @inline(.always)
    def drain(
        self,
        readiness_delay: Duration = Duration.zero(),
        drain_timeout: Duration = Duration.secs(5),
    ) -> DrainOutcome:
        return self._ptr[].drain(readiness_delay, drain_timeout)

    @inline(.always)
    def drain[
        W: Writer
    ](
        self,
        readiness_delay: Duration,
        drain_timeout: Duration,
        mut diag_writer: W,
        emit_to_stderr: Bool = False,
    ) -> DrainOutcome:
        return self._ptr[].drain(
            readiness_delay, drain_timeout, diag_writer, emit_to_stderr
        )

    @inline(.always)
    def start(self) raises:
        self._ptr[].start()

    @inline(.always)
    def shutdown(self):
        self._ptr[].shutdown()


# ===-----------------------------------------------------------------------===#
# Gap 6.2: Single-Binary Startup Monomorphizing Proactor Dispatcher
# ===-----------------------------------------------------------------------===#


trait RuntimeApp:
    """Stateful application hook for `with_default_runtime` / `run_with_linux_proactor` (`6.2`).
    """

    comptime Result: Movable & Deinitable

    def run[P: Proactor](mut self, mut rt: Runtime[P]) raises -> Self.Result:
        ...


def run_with_linux_proactor[
    R: Movable & Deinitable,
    func: def[P: Proactor](mut Runtime[P]) raises thin -> R,
](config: RuntimeConfig = RuntimeConfig()) raises -> R:
    """Single-binary startup monomorphizing dispatcher (`6.2`).

    On Linux, runs zero-alloc `probe_linux_proactor_kind(config.proactor_config)`
    (honoring strict `LD-3` loud fail unless `allow_epoll_fallback` or
    `PERNO_ALLOW_EPOLL_FALLBACK=1`) and branches ONCE at startup into either
    `Runtime[IoUringProactor]` or `Runtime[EpollProactor]` with zero hot-path
    vtable overhead. On macOS, dispatches directly to `Runtime[KqueueProactor]`.
    """
    comptime if CompilationTarget.is_linux():
        var kind: LinuxProactorKind
        try:
            kind = probe_linux_proactor_kind(config.proactor_config)
        except err:
            raise err.to_error()
        if kind == LinuxProactorKind.IO_URING:
            with Runtime[IoUringProactor](config) as rt:
                return func[IoUringProactor](rt[])
        with Runtime[EpollProactor](config) as rt:
            return func[EpollProactor](rt[])
    elif CompilationTarget.is_macos():
        with Runtime[KqueueProactor](config) as rt:
            return func[KqueueProactor](rt[])
    else:
        with Runtime[DefaultProactor](config) as rt:
            return func[DefaultProactor](rt[])


def run_with_linux_proactor[
    A: RuntimeApp
](mut app: A, config: RuntimeConfig = RuntimeConfig()) raises -> A.Result:
    """Stateful `RuntimeApp` overload of `run_with_linux_proactor` (`6.2`)."""
    comptime if CompilationTarget.is_linux():
        var kind: LinuxProactorKind
        try:
            kind = probe_linux_proactor_kind(config.proactor_config)
        except err:
            raise err.to_error()
        if kind == LinuxProactorKind.IO_URING:
            with Runtime[IoUringProactor](config) as rt:
                return app.run(rt[])
        with Runtime[EpollProactor](config) as rt:
            return app.run(rt[])
    elif CompilationTarget.is_macos():
        with Runtime[KqueueProactor](config) as rt:
            return app.run(rt[])
    else:
        with Runtime[DefaultProactor](config) as rt:
            return app.run(rt[])


def with_default_runtime[
    R: Movable & Deinitable,
    func: def[P: Proactor](mut Runtime[P]) raises thin -> R,
](config: RuntimeConfig = RuntimeConfig()) raises -> R:
    """Canonical single-binary startup dispatcher (`io_uring`/`epoll` on Linux, `kqueue` on macOS).
    """
    return run_with_linux_proactor[R, func](config)


def with_default_runtime[
    A: RuntimeApp
](mut app: A, config: RuntimeConfig = RuntimeConfig()) raises -> A.Result:
    """Stateful `RuntimeApp` overload of `with_default_runtime` (`6.2`)."""
    return run_with_linux_proactor(app, config)


# ===-----------------------------------------------------------------------===#
# Gap 1.2: Lightweight Compute-Only Runtime (`ComputePool` / `NoopProactor`)
# ===-----------------------------------------------------------------------===#


comptime ComputePool = Runtime[NoopProactor]
"""Compute-only lightweight `Runtime` backed by zero-buffer, zero-FD `NoopProactor` (`1.2`)."""


def compute_pool_config(
    num_threads: Int = 0,
    enable_heartbeat: Bool = True,
    minimal_spin: Bool = False,
) -> RuntimeConfig:
    """Builds a `RuntimeConfig` tuned for a pure-compute `ComputePool` (`1.2`).
    """
    return RuntimeConfig(
        num_p_shards=num_threads,
        num_e_workers=0,
        enable_ecore_offload=False,
        minimal_spin=minimal_spin,
        enable_heartbeat=enable_heartbeat,
    )
