"""Perno — Thread-per-core, zero-allocation async I/O and compute runtime.

### Three-Tier API Stability (`Gap 13.8`, see `COMPATIBILITY.md`)
- **Tier 1 (`perno`)**: Application prelude — `run`, `sim_run`, `Runtime`,
  `RuntimeConfig`, `ComputePool`, `FiberIo`, `IoGroup`, `ScopedIoGroup`,
  `TcpListener`/`TcpStream`/`UdpSocket`/`File`, `Duration`, `Interval`,
  `IoError`, `StopSource`/`StopToken`, `Bytes`/`BytesMut`, `Service`/`Layer`,
  and high-level async sync primitives (`AsyncMutex`, `AsyncSemaphore`,
  `Notify`, `Watch`, `BoundedChannel`, `OneshotChannel`).
- **Tier 2 (`perno.spi`)**: Systems Programming Interface for custom proactors,
  executors, slab allocators, and Layer-0 `Sender`/`Receiver` plumbing.
- **Tier 3 (`perno.experimental`)**: Evolving kernel/diagnostic previews
  (`FiberSnapshot`, `UringTier`, `probe_linux_proactor_kind`, sanitizer hooks).
- **Internal (`perno._compat`)**: Isolated Mojo nightly compatibility shims.

Note: Legacy Tier-2/SPI symbols previously exported at top-level remain
re-exported here during `0.1.x` for strict backwards compatibility and are
canonically homed in `perno.spi`.
"""

# ---------------------------------------------------------------------------- #
# Tier 1 — Application Prelude
# ---------------------------------------------------------------------------- #

from perno.bytes import BufChain, Bytes, BytesMut
from perno.core.combinators import (
    ComposableSender,
    GroupSender,
    IoSelect,
    Just,
    JustError,
    LetValue,
    LetValueStage,
    PinnedSlot,
    PipeSender,
    SelectValue,
    SenderAdaptor,
    SleepSender,
    Then,
    ThenStage,
    WhenAll,
    WhenAllFlat,
    WhenAllFlatOp,
    WithStopToken,
    WithStopTokenStage,
    WithTimeout,
    WithTimeoutStage,
    group,
    let_value,
    pipe,
    then,
    when_all,
    with_stop_token,
    with_timeout,
)
from perno.core.duration import Duration
from perno.core.error import IoError, IoErrorContext
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopCallbackNode,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.timer import Interval, MissedTickBehavior
from perno.fiber import (
    Fiber,
    FiberExecutor,
    FiberIo,
    StackPool,
    run_fiber,
    spawn_fiber,
)
from perno.io import (
    AcceptSender,
    CloseSender,
    ClosingFile,
    ClosingListener,
    ClosingStream,
    ClosingUdpSocket,
    ConnectSender,
    Deadline,
    EagerIo,
    File,
    FileReadAtSender,
    FileSyncSender,
    FileWriteAtSender,
    IdleTracker,
    Io,
    IoGroup,
    OpenOptions,
    ProactorIo,
    RecvBufferedSender,
    RecvBufferedTimeoutSender,
    RecvSender,
    RecvStream,
    RecvTimeoutSender,
    ScopedIoGroup,
    ScopedIoLease,
    SendLeaseSender,
    SendSender,
    SockAddr,
    TaskTracker,
    TcpListener,
    TcpStream,
    UdpSocket,
    io_select,
)
from perno.proactor import (
    CompletionEvent,
    DefaultProactor,
    EpollProactor,
    IoUringProactor,
    KernelCaps,
    KqueueProactor,
    NoopProactor,
    Proactor,
    ProactorConfig,
    RingProfile,
    SimFaultConfig,
    SimProactor,
)
from perno.sched import (
    ComputeCtx,
    ComputePool,
    CoreShard,
    DisjointSpan,
    HeartbeatMonitor,
    MultiShardServer,
    MultiShardStopSource,
    ParkState,
    Runtime,
    RuntimeConfig,
    RuntimeLimits,
    ScheduleOn,
    block_on,
    compute_pool_config,
    join,
    join_pure,
    join_recurse,
    join_recurse_raises,
    parallel_for_chunks,
    parallel_for_pure,
    parallel_reduce,
    split_disjoint_mut,
    with_default_runtime,
)
from perno.service import (
    Layer,
    Service,
    ServiceBuilder,
    service_fn,
    try_service_fn,
)
from perno.sync import (
    AsyncMutex,
    AsyncSemaphore,
    BoundedChannel,
    CoreMpscChannel,
    CoreSpscChannel,
    Notify,
    OneshotChannel,
    OneshotReceiver,
    OneshotSender,
    RigtorpSpsc,
    VyukovMpscQueue,
    Watch,
    oneshot_channel,
)

# ---------------------------------------------------------------------------- #
# Backwards-Compatible Tier-2 / SPI Re-Exports (canonical home: `perno.spi`)
# ---------------------------------------------------------------------------- #

from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.linear import (
    BufLease,
    BufLeaseScope,
    InFlightOp,
    InFlightScope,
    OwnedInFlightOp,
    ScopedInFlightOp,
)
from perno.core.traits import (
    AsyncCancelSink,
    BufferRecycler,
    IoBuffer,
    OperationState,
    Receiver,
    Send,
    SendBytes,
    Sender,
    SendInt,
    SendScalar,
    SendString,
    Sync,
)
from perno.core.waker import DoorbellHandle, ShardWaker, TickPollHook, WaitNode
from perno.mem import (
    CalibratedClock,
    CancelQuarantine,
    DEFAULT_SLAB_STATS,
    ENABLE_SLAB_STATS,
    HugeArena,
    SlabAllocator,
    StatsSlabAllocator,
    TimingWheel,
)


# ---------------------------------------------------------------------------- #
# Gap 11.8: One-Line `perno.run` & `perno.sim_run` Entry Helpers
# ---------------------------------------------------------------------------- #


struct SimRunResult[R: Movable & Deinitable](Deinitable, Movable):
    """Result returned by `perno.sim_run` alongside verified DST invariants (`11.8`).

    All `SimProactor` invariants (`verify_zero_leaks()`, zero pending ops, and
    when `strict_fds=True`, zero leaked virtual FDs) are asserted before this
    value is returned.
    """

    var value: Self.R
    var seed: UInt64
    var virtual_now_ns: UInt64
    var open_fds: Int
    var zero_leaks: Bool

    def __init__(
        out self,
        var value: Self.R,
        seed: UInt64,
        virtual_now_ns: UInt64,
        open_fds: Int,
        zero_leaks: Bool,
    ):
        self.value = value^
        self.seed = seed
        self.virtual_now_ns = virtual_now_ns
        self.open_fds = open_fds
        self.zero_leaks = zero_leaks

    def into_value(deinit self) -> Self.R:
        """Consumes the wrapper and returns the inner fiber return value."""
        return self.value^


def run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[DefaultProactor]) raises -> R,
](
    var entry: F,
    config: RuntimeConfig = RuntimeConfig(),
    shard_idx: Int = 0,
) raises -> R:
    """One-line entry point: starts `Runtime[DefaultProactor]`, executes `entry`
    on a stackful fiber, and shuts down cleanly in `finally` (`Gap 11.8`).
    """
    with Runtime[DefaultProactor](config) as rt:
        return rt[].run_fiber(entry^, shard_idx)


def run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[DefaultProactor]) raises IoError -> R,
](
    var entry: F,
    config: RuntimeConfig = RuntimeConfig(),
    shard_idx: Int = 0,
) raises -> R:
    """One-line entry point (`raises IoError` fiber closure, `Gap 11.8`)."""
    with Runtime[DefaultProactor](config) as rt:
        return rt[].run_fiber(entry^, shard_idx)


def run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[DefaultProactor]) -> R,
](
    var entry: F,
    config: RuntimeConfig = RuntimeConfig(),
    shard_idx: Int = 0,
) raises -> R:
    """One-line entry point (non-raising fiber closure, `Gap 11.8`)."""
    with Runtime[DefaultProactor](config) as rt:
        return rt[].run_fiber(entry^, shard_idx)


def sim_run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[SimProactor]) raises -> R,
](
    var entry: F,
    *,
    seed: UInt64 = 0x9E3779B97F4A7C15,
    faults: SimFaultConfig = SimFaultConfig(),
    strict_fds: Bool = True,
) raises -> SimRunResult[R]:
    """One-line Deterministic Simulation Testing runner (`Gap 11.8`).

    Creates a seeded `CoreShard[SimProactor]`, runs `entry` inside a
    `FiberExecutor`, tears down the executor, asserts `SimProactor` end-of-run
    invariants (zero buffer leaks, zero pending ops, zero open virtual FDs when
    `strict_fds=True`), and returns `SimRunResult[R]`.
    """
    var cfg = ProactorConfig(seed=seed, sim_faults=faults.copy())
    var shard = CoreShard[SimProactor](config=cfg)
    var exec = FiberExecutor(shard)
    var out = exec.run_fiber(entry^)
    _ = exec^
    shard.proactor_ref().assert_invariants(strict_fds=strict_fds)
    return SimRunResult[R](
        value=out^,
        seed=seed,
        virtual_now_ns=shard.proactor_ref().virtual_now_ns,
        open_fds=shard.proactor_ref().open_fd_count(),
        zero_leaks=shard.proactor_ref().verify_zero_leaks(),
    )


def sim_run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[SimProactor]) raises IoError -> R,
](
    var entry: F,
    *,
    seed: UInt64 = 0x9E3779B97F4A7C15,
    faults: SimFaultConfig = SimFaultConfig(),
    strict_fds: Bool = True,
) raises -> SimRunResult[R]:
    """One-line DST runner (`raises IoError` fiber closure, `Gap 11.8`)."""
    var cfg = ProactorConfig(seed=seed, sim_faults=faults.copy())
    var shard = CoreShard[SimProactor](config=cfg)
    var exec = FiberExecutor(shard)
    var out = exec.run_fiber(entry^)
    _ = exec^
    shard.proactor_ref().assert_invariants(strict_fds=strict_fds)
    return SimRunResult[R](
        value=out^,
        seed=seed,
        virtual_now_ns=shard.proactor_ref().virtual_now_ns,
        open_fds=shard.proactor_ref().open_fd_count(),
        zero_leaks=shard.proactor_ref().verify_zero_leaks(),
    )


def sim_run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[SimProactor]) -> R,
](
    var entry: F,
    *,
    seed: UInt64 = 0x9E3779B97F4A7C15,
    faults: SimFaultConfig = SimFaultConfig(),
    strict_fds: Bool = True,
) raises -> SimRunResult[R]:
    """One-line DST runner (non-raising fiber closure, `Gap 11.8`)."""
    var cfg = ProactorConfig(seed=seed, sim_faults=faults.copy())
    var shard = CoreShard[SimProactor](config=cfg)
    var exec = FiberExecutor(shard)
    var out = exec.run_fiber(entry^)
    _ = exec^
    shard.proactor_ref().assert_invariants(strict_fds=strict_fds)
    return SimRunResult[R](
        value=out^,
        seed=seed,
        virtual_now_ns=shard.proactor_ref().virtual_now_ns,
        open_fds=shard.proactor_ref().open_fd_count(),
        zero_leaks=shard.proactor_ref().verify_zero_leaks(),
    )


def sim_run[
    R: Movable & Deinitable,
    F: def(mut FiberIo[SimProactor]) raises -> R,
](
    seed: UInt64,
    faults: SimFaultConfig,
    var entry: F,
    strict_fds: Bool = True,
) raises -> SimRunResult[R]:
    """Positional `(seed, faults, entry)` overload of `perno.sim_run` (`Gap 11.8`).
    """
    return sim_run(
        entry^,
        seed=seed,
        faults=faults.copy(),
        strict_fds=strict_fds,
    )
