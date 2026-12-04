"""Perno — Thread-per-core, zero-allocation async I/O and compute runtime."""

from perno.core.combinators import (
    IoSelect,
    Just,
    JustError,
    LetValue,
    PinnedSlot,
    SelectValue,
    SleepSender,
    Then,
    WhenAll,
    WithTimeout,
)
from perno.core.error import IoError
from perno.core.header import IntrusiveOpHeader, TimerNode, WorkerHandle
from perno.core.linear import (
    BufLease,
    BufLeaseScope,
    InFlightOp,
    InFlightScope,
    OwnedInFlightOp,
    ScopedInFlightOp,
)
from perno.core.stop import StopAwareSender, StopSource, StopToken
from perno.core.traits import (
    AsyncCancelSink,
    BufferRecycler,
    IoBuffer,
    OperationState,
    Receiver,
    Send,
    Sender,
    Sync,
)
from perno.core.waker import DoorbellHandle, ShardWaker, TickPollHook, WaitNode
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
    ClosingListener,
    ClosingStream,
    ConnectSender,
    EagerIo,
    File,
    Io,
    IoGroup,
    OpenOptions,
    ProactorIo,
    RecvBufferedSender,
    RecvBufferedTimeoutSender,
    RecvSender,
    RecvStream,
    RecvTimeoutSender,
    ScopedIoLease,
    SendLeaseSender,
    SendSender,
    SockAddr,
    TcpListener,
    TcpStream,
    UdpSocket,
    io_select,
)
from perno.mem import (
    CalibratedClock,
    CancelQuarantine,
    HugeArena,
    SlabAllocator,
    TimingWheel,
)
from perno.proactor import (
    CompletionEvent,
    DefaultProactor,
    EpollProactor,
    IoUringProactor,
    KernelCaps,
    KqueueProactor,
    Proactor,
    ProactorConfig,
    RingProfile,
    SimFaultConfig,
    SimProactor,
    WindowsIocpProactor,
)
from perno.sched import (
    ComputeCtx,
    CoreShard,
    HeartbeatMonitor,
    ParkState,
    Runtime,
    RuntimeConfig,
    ScheduleOn,
    block_on,
    join,
    join_pure,
    join_recurse,
    parallel_for_chunks,
    parallel_for_pure,
    parallel_reduce,
    split_disjoint_mut,
)
from perno.sync import (
    CoreMpscChannel,
    CoreSpscChannel,
    OneshotChannel,
    OneshotReceiver,
    OneshotSender,
    RigtorpSpsc,
    VyukovMpscQueue,
    oneshot_channel,
)
