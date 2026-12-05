"""Tier 2 SPI (`perno.spi`) — Systems Programming Interface for Custom Proactors,
Executors, Allocators, and Layer-0 Senders (`Gap 13.8`).

Tier 2 APIs expose Perno's ABI-locked internals (`IntrusiveOpHeader`, `WorkerHandle`,
`CoreShard`, `Proactor`, `SlabAllocator`, `TimingWheel`, `IoBuffer`, L0 `Sender`)
for custom proactors, protocol libraries, and zero-allocation frameworks.
Application code should prefer Tier 1 exports from `perno`.
"""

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
)
from perno.core.header import (
    IntrusiveOpHeader,
    IntrusiveOpQueue,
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
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopCallbackNode,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import (
    AsyncCancelSink,
    BufferRecycler,
    IoBuffer,
    IoBufferDomain,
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
from perno.core.waker import (
    PARK_PARKED,
    PARK_RUNNING,
    PARK_WAKING,
    DoorbellHandle,
    ShardWaker,
    TickPendingFn,
    TickPollFn,
    TickPollHook,
    WaitNode,
)
from perno.fiber import (
    FIBER_DONE,
    FIBER_READY,
    FIBER_RUNNING,
    FIBER_SUSPENDED,
    Fiber,
    FiberContext,
    FiberExecutor,
    FiberIo,
    StackPool,
    VirtualStack,
    fiber_suspend,
    init_context,
    install_fiber_signal_handler,
    setup_thread_sigaltstack,
    switch_context,
)
from perno.io.traits import EagerIo, Io, IoSpawnEntryFn, ProactorIo
from perno.mem import (
    CalibratedClock,
    CancelQuarantine,
    HugeArena,
    SlabAllocator,
    StatsSlabAllocator,
    TimingWheel,
    WallClock,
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
    AsyncComputePureSender,
    AsyncComputeSender,
    BlockingPoolHandle,
    ComputeCtx,
    ComputePool,
    CoreShard,
    DisjointSpan,
    HeartbeatMonitor,
    ParkState,
    RuntimeLimits,
    ScheduleOn,
    SpawnBlockingPureSender,
    SpawnBlockingSender,
    SpawnBlockingStoppableSender,
    block_on,
    compute_pool_config,
)
from perno.sync import (
    CoreMpscChannel,
    CoreSpscChannel,
    RigtorpSpsc,
    VyukovMpscQueue,
)
