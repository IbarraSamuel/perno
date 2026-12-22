"""Cross-thread shard doorbells, `ShardWaker`, `SuspensionHook`, and `TickPollHook`."""

from std.atomic import Atomic, Ordering, fence
from std.memory import MutOpaquePointer, MutPointer, Pointer

from perno.core.header import IntrusiveOpHeader, OpStateCode, WorkerHandle
from perno.core.traits import Send, Sync
from perno.sync.mpsc import VyukovMpscNode, VyukovMpscQueue


comptime PARK_RUNNING: UInt8 = 0
comptime PARK_PARKED: UInt8 = 1
comptime PARK_WAKING: UInt8 = 2


enum ParkState(Equatable, TrivialRegisterPassable, Writable):
    """Exhaustive Dekker park state enum matching `PARK_*` atomic values."""

    case RUNNING
    case PARKED
    case WAKING

    @inline(.always)
    def raw_value(self) -> UInt8:
        return UInt8(self._get_enum_discriminant())

    @staticmethod
    @inline(.always)
    def from_raw(raw: UInt8) -> Self:
        if raw == PARK_PARKED:
            return .PARKED
        if raw == PARK_WAKING:
            return .WAKING
        return .RUNNING


comptime WakeFn = def(MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> None
comptime ResumeWaitFn = def(
    MutPointer[WaitNode, MutUnsafeUntrackedOrigin], mut WorkerHandle
) thin -> None
comptime TickPollFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], mut WorkerHandle
) thin -> Int
comptime TickPendingFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> Bool


def _noop_wake_fn(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    pass


def _noop_resume_fn(
    node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
):
    pass


def _noop_tick_poll_fn(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
) -> Int:
    return 0


@fieldwise_init
struct DoorbellHandle(Copyable, Movable, Send, Sync):
    """Dekker-synchronized shard wakeup doorbell (`Send, Sync`).

    `ring_if_parked()` issues a sequential fence before loading `park_state`,
    pairing with `CoreShard` Step I (`store(PARK_PARKED, release)` + `fence(seq)`
    + queue re-check) so wakeups are never lost while uncontended running shards
    avoid OS syscalls.
    """

    var park_state: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]
    var wake_fn: WakeFn
    var wake_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]

    @inline(.always)
    def ring_if_parked(self):
        fence[ordering=Ordering.sequential]()
        if self.park_state[].load[ordering=Ordering.acquire]() == PARK_PARKED:
            var expected = PARK_PARKED
            if self.park_state[].compare_exchange[
                success_ordering=Ordering.acquire_release,
                failure_ordering=Ordering.relaxed,
            ](expected, PARK_WAKING):
                self.wake_fn(self.wake_ctx)


@fieldwise_init
struct ShardWaker(Copyable, Movable, Send, Sync):
    """External cross-thread handle to enqueue an intrusive node and wake a shard.
    """

    var mpsc_queue: MutPointer[VyukovMpscQueue, MutUnsafeUntrackedOrigin]
    var doorbell: DoorbellHandle

    @inline(.always)
    def wake_with_node(
        self, node: MutPointer[VyukovMpscNode, MutUnsafeUntrackedOrigin]
    ):
        """Enqueues `node` onto the shard's MPSC inbox and rings doorbell if parked.
        """
        self.mpsc_queue[].push(node)
        self.doorbell.ring_if_parked()

    @inline(.always)
    def wake_header(
        self, op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ):
        """Zero-wrapper intrusive wake using offset-0 `VyukovMpscNode` ABI overlay.
        """
        self.wake_with_node(op[].as_mpsc_node_ptr())


struct WaitNode(Defaultable, not Movable):
    """Pinned intrusive suspension hook shared by `block_on` and Phase 5 fibers.
    """

    var header: IntrusiveOpHeader
    var done: Atomic[UInt8]
    var err_code: Int32
    var result: Int64
    var resume_fn: ResumeWaitFn
    var fiber_ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(out self):
        self.header = IntrusiveOpHeader()
        self.done = Atomic[UInt8](0)
        self.err_code = 0
        self.result = 0
        self.resume_fn = _noop_resume_fn
        self.fiber_ctx = None

    @inline(.always)
    def reset(
        mut self,
        resume_fn: ResumeWaitFn = _noop_resume_fn,
        fiber_ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]] = None,
    ):
        self.header.reset()
        self.done.store[ordering=Ordering.relaxed](UInt8(0))
        self.err_code = 0
        self.result = 0
        self.resume_fn = resume_fn
        self.fiber_ctx = fiber_ctx

    @inline(.always)
    def is_done(self) -> Bool:
        return self.done.load[ordering=Ordering.acquire]() != 0

    @inline(.always)
    def mark_done(mut self):
        self.done.store[ordering=Ordering.release](UInt8(1))

    @inline(.always)
    def notify_done(
        mut self,
        mut worker: WorkerHandle,
        result: Int64 = 0,
        err_code: Int32 = 0,
    ):
        self.result = result
        self.err_code = err_code
        self.header.res = err_code
        self.header.state = OpStateCode.DONE
        self.done.store[ordering=Ordering.release](UInt8(1))
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.resume_fn(self_ptr, worker)


comptime SuspensionHook = WaitNode


struct TickPollHook(Copyable, Defaultable, Movable):
    """Optional non-blocking poll hook invoked during `CoreShard` Step C / I.3.

    Supports an optional `pending_poll_interval_ns` (+ `has_pending_fn` guard)
    so parked reactors clamp `poll_and_wait` deadlines while poll-only GPU ops
    are in flight (`Gap 13.1`), while remaining zero-overhead when idle.
    """

    var poll_fn: TickPollFn
    var ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var pending_poll_interval_ns: UInt64
    var has_pending_fn: Optional[TickPendingFn]

    def __init__(out self):
        self.poll_fn = _noop_tick_poll_fn
        self.ctx = None
        self.pending_poll_interval_ns = UInt64(0)
        self.has_pending_fn = None

    def __init__(
        out self,
        poll_fn: TickPollFn,
        ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
        pending_poll_interval_ns: UInt64 = UInt64(0),
        has_pending_fn: Optional[TickPendingFn] = None,
    ):
        self.poll_fn = poll_fn
        self.ctx = ctx
        self.pending_poll_interval_ns = pending_poll_interval_ns
        self.has_pending_fn = has_pending_fn

    @inline(.always)
    def is_active(self) -> Bool:
        return Bool(self.ctx)

    @inline(.always)
    def has_pending_work(self) -> Bool:
        """Returns `True` iff this hook is active and currently has in-flight poll work.
        """
        if case .some(ctx_ptr) = self.ctx:
            if case .some(pfn) = self.has_pending_fn:
                return pfn(ctx_ptr)
            return True
        return False

    @inline(.always)
    def pending_poll_deadline_ns(self) -> Optional[UInt64]:
        """Returns the max sleep interval while poll-only work is pending, or `None`.
        """
        if self.pending_poll_interval_ns == UInt64(0):
            return None
        if self.has_pending_work():
            return Optional(self.pending_poll_interval_ns)
        return None

    @inline(.always)
    def poll(self, mut worker: WorkerHandle) -> Int:
        if case .some(ctx_ptr) = self.ctx:
            return self.poll_fn(ctx_ptr, worker)
        return 0
