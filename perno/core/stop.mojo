"""Zero-allocation intrusive cooperative cancellation (`StopSource`, `StopToken`, `StopCallbackNode`)."""

from std.atomic import Atomic, Ordering
from std.memory import MutOpaquePointer, MutPointer, Pointer

from perno.core.header import WorkerHandle
from perno.sys.arch import cpu_relax


comptime StopCallbackFn = def(
    MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
) thin -> None


def _noop_stop_callback(
    ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
):
    pass


struct StopCallbackNode(Defaultable, not Movable):
    """Pinned intrusive doubly-linked callback node registered with a `StopToken`.
    """

    var next: Optional[MutPointer[StopCallbackNode, MutUntrackedOrigin]]
    var prev: Optional[MutPointer[StopCallbackNode, MutUntrackedOrigin]]
    var callback: StopCallbackFn
    var ctx: MutOpaquePointer[MutUntrackedOrigin]
    var registered: Bool

    @inline(.always)
    def __init__(out self):
        self.next = None
        self.prev = None
        self.callback = _noop_stop_callback
        self.ctx = MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8)
        self.registered = False

    @inline(.always)
    def __init__(
        out self,
        callback: StopCallbackFn,
        ctx: MutOpaquePointer[MutUntrackedOrigin],
    ):
        self.next = None
        self.prev = None
        self.callback = callback
        self.ctx = ctx
        self.registered = False

    @inline(.always)
    def reset(
        mut self,
        callback: StopCallbackFn = _noop_stop_callback,
        ctx: MutOpaquePointer[MutUntrackedOrigin] = MutOpaquePointer[
            MutUntrackedOrigin
        ](unsafe_from_address=8),
    ):
        self.next = None
        self.prev = None
        self.callback = callback
        self.ctx = ctx
        self.registered = False


struct StopState(Defaultable, not Movable):
    """Shared intrusive stop state owned inline by `StopSource` (zero heap allocs).
    """

    var _stopped: Atomic[UInt8]
    var _lock: Atomic[UInt8]
    var _head: Optional[MutPointer[StopCallbackNode, MutUntrackedOrigin]]

    @inline(.always)
    def __init__(out self):
        self._stopped = Atomic[UInt8](0)
        self._lock = Atomic[UInt8](0)
        self._head = None

    @inline(.always)
    def _acquire_lock(mut self):
        while True:
            var expected: UInt8 = 0
            if self._lock.compare_exchange[
                success_ordering=Ordering.acquire,
                failure_ordering=Ordering.relaxed,
            ](expected, UInt8(1)):
                return
            cpu_relax()

    @inline(.always)
    def _release_lock(mut self):
        self._lock.store[ordering=Ordering.release](UInt8(0))

    @inline(.always)
    def stop_requested(self) -> Bool:
        return self._stopped.load[ordering=Ordering.acquire]() != 0

    def register_callback(
        mut self,
        node: MutPointer[StopCallbackNode, MutUntrackedOrigin],
        mut worker: WorkerHandle,
    ) -> Bool:
        """Registers `node`; if already stopped, invokes callback inline and returns `False`.
        """
        if self.stop_requested():
            node[].callback(node[].ctx, worker)
            return False

        self._acquire_lock()
        if self._stopped.load[ordering=Ordering.acquire]() != 0:
            self._release_lock()
            node[].callback(node[].ctx, worker)
            return False

        node[].prev = None
        node[].next = self._head
        if case .some(old_head) = self._head:
            old_head[].prev = node
        self._head = node
        node[].registered = True
        self._release_lock()
        return True

    def unregister_callback(
        mut self, node: MutPointer[StopCallbackNode, MutUntrackedOrigin]
    ):
        """Unlinks `node` if still registered."""
        self._acquire_lock()
        if node[].registered:
            var prev_opt = node[].prev
            var next_opt = node[].next
            if case .some(prev_ptr) = prev_opt:
                prev_ptr[].next = next_opt
            else:
                self._head = next_opt
            if case .some(next_ptr) = next_opt:
                next_ptr[].prev = prev_opt
            node[].prev = None
            node[].next = None
            node[].registered = False
        self._release_lock()

    def request_stop(mut self, mut worker: WorkerHandle) -> Bool:
        """Transitions to stopped once and invokes all registered callbacks."""
        self._acquire_lock()
        if self._stopped.load[ordering=Ordering.acquire]() != 0:
            self._release_lock()
            return False
        self._stopped.store[ordering=Ordering.release](UInt8(1))

        # Drain callback list under lock transfer, releasing lock around each call
        # to allow callbacks to safely unregister if needed without deadlocking.
        while True:
            var head_opt = self._head
            if case .some(node) = head_opt:
                var next_opt = node[].next
                if case .some(next_ptr) = next_opt:
                    next_ptr[].prev = None
                self._head = next_opt
                node[].prev = None
                node[].next = None
                node[].registered = False
                var cb = node[].callback
                var ctx = node[].ctx
                self._release_lock()
                cb(ctx, worker)
                self._acquire_lock()
            else:
                break
        self._release_lock()
        return True


@fieldwise_init
struct StopToken(Copyable, Defaultable, Movable):
    """Lightweight copyable handle observing a `StopSource`'s `StopState`."""

    var _state: Optional[MutPointer[StopState, MutUntrackedOrigin]]

    @inline(.always)
    def __init__(out self):
        self._state = None

    @inline(.always)
    def stop_possible(self) -> Bool:
        return Bool(self._state)

    @inline(.always)
    def stop_requested(self) -> Bool:
        if case .some(st) = self._state:
            return st[].stop_requested()
        return False

    @inline(.always)
    def register_callback(
        self,
        node: MutPointer[StopCallbackNode, MutUntrackedOrigin],
        mut worker: WorkerHandle,
    ) -> Bool:
        if case .some(st) = self._state:
            return st[].register_callback(node, worker)
        return True

    @inline(.always)
    def unregister_callback(
        self, node: MutPointer[StopCallbackNode, MutUntrackedOrigin]
    ):
        if case .some(st) = self._state:
            st[].unregister_callback(node)


struct StopSource(Defaultable, not Movable):
    """Pinned zero-allocation cancellation source owning inline `StopState`."""

    var _state: StopState

    @inline(.always)
    def __init__(out self):
        self._state = StopState()

    @inline(.always)
    def token(mut self) -> StopToken:
        return StopToken(
            Pointer(to=self._state).unsafe_origin_cast[MutUntrackedOrigin]()
        )

    @inline(.always)
    def stop_requested(self) -> Bool:
        return self._state.stop_requested()

    @inline(.always)
    def request_stop(mut self, mut worker: WorkerHandle) -> Bool:
        return self._state.request_stop(worker)


trait StopTokenProvider:
    """Optional P2300 receiver capability exposing a cooperative `StopToken`."""

    def get_stop_token(self) -> StopToken:
        ...


trait StopAwareSender:
    """Marker trait for senders that honor `StopTokenProvider` cancellation.

    Senders conforming to `StopAwareSender` guarantee that once the receiver's
    `StopToken` is requested, they cancel in-flight work and dispose/recycle any
    late-arriving linear value (such as `BufLease`) instead of delivering it to
    a timed-out combinator.
    """

    pass


struct _EmptyStopStorage(Defaultable, not Movable):
    """Zero-byte placeholder when a receiver does not conform to `StopTokenProvider`.
    """

    @inline(.always)
    def __init__(out self):
        pass


struct OptionalStopSlot[enabled: Bool](Defaultable, not Movable):
    """Comptime-guarded `StopCallbackNode` + `StopToken` storage (0 B & 0 stores when `enabled == False`).
    """

    comptime _CbType: Defaultable = (
        StopCallbackNode if Self.enabled else _EmptyStopStorage
    )
    comptime _TokType: Defaultable = (
        StopToken if Self.enabled else _EmptyStopStorage
    )

    var _cb: Self._CbType
    var _tok: Self._TokType

    @inline(.always)
    def __init__(out self):
        self._cb = Self._CbType()
        self._tok = Self._TokType()

    @inline(.always)
    def is_registered(self) -> Bool:
        comptime if Self.enabled:
            return (
                Pointer(to=self._cb)
                .unsafe_bitcast[StopCallbackNode]()[]
                .registered
            )
        return False

    @inline(.always)
    def stop_possible(self) -> Bool:
        comptime if Self.enabled:
            return (
                Pointer(to=self._tok)
                .unsafe_bitcast[StopToken]()[]
                .stop_possible()
            )
        return False

    @inline(.always)
    def arm(
        mut self,
        var tok: StopToken,
        callback: StopCallbackFn,
        ctx: MutOpaquePointer[MutUntrackedOrigin],
    ):
        comptime if Self.enabled:
            Pointer(to=self._tok).unsafe_bitcast[StopToken]()[] = tok^
            Pointer(to=self._cb).unsafe_bitcast[StopCallbackNode]()[].reset(
                callback, ctx
            )

    @inline(.always)
    def register(mut self, mut worker: WorkerHandle) -> Bool:
        comptime if Self.enabled:
            var tok_ptr = Pointer(to=self._tok).unsafe_bitcast[StopToken]()
            if tok_ptr[].stop_possible():
                var cb_ptr = (
                    Pointer(to=self._cb)
                    .unsafe_bitcast[StopCallbackNode]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                return tok_ptr[].register_callback(cb_ptr, worker)
        return True

    @inline(.always)
    def unregister_if_registered(mut self):
        comptime if Self.enabled:
            var cb_ptr = (
                Pointer(to=self._cb)
                .unsafe_bitcast[StopCallbackNode]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            if cb_ptr[].registered:
                Pointer(to=self._tok).unsafe_bitcast[
                    StopToken
                ]()[].unregister_callback(cb_ptr)
