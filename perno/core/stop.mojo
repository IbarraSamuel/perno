"""Zero-allocation intrusive cooperative cancellation (`StopSource`, `StopToken`, `StopCallbackNode`)."""

from std.atomic import Atomic, Ordering
from std.memory import MutOpaquePointer, MutPointer, Pointer

from perno.core.header import WorkerHandle
from perno.sys.arch import cpu_relax
from perno.sys.thread import pthread_self


comptime _CB_UNREGISTERED: UInt8 = 0
comptime _CB_REGISTERED: UInt8 = 1
comptime _CB_EXECUTING: UInt8 = 2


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
    var _state: Atomic[UInt8]

    @inline(.always)
    def __init__(out self):
        self.next = None
        self.prev = None
        self.callback = _noop_stop_callback
        self.ctx = MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8)
        self._state = Atomic[UInt8](_CB_UNREGISTERED)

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
        self._state = Atomic[UInt8](_CB_UNREGISTERED)

    @inline(.always)
    def is_registered(self) -> Bool:
        return self._state.load[ordering=Ordering.acquire]() == _CB_REGISTERED

    @inline(.always)
    def _is_active(self) -> Bool:
        return self._state.load[ordering=Ordering.acquire]() != _CB_UNREGISTERED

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
        self._state.store[ordering=Ordering.relaxed](_CB_UNREGISTERED)


struct StopState(Defaultable, not Movable):
    """Shared intrusive stop state owned inline by `StopSource` (zero heap allocs).

    Implements the C++20 `std::stop_state` synchronization protocol:
    - `stop_requested()` is a single lock-free `Acquire` load.
    - `unregister_callback()` synchronizes with any concurrently executing
      callback on another thread (spin-waiting until the callback returns so
      the caller can safely destroy `ctx`/`node` without UAF), while allowing
      re-entrant same-thread self-unregister/destruction without deadlocking.
    """

    var _stopped: Atomic[UInt8]
    var _lock: Atomic[UInt8]
    var _head: Optional[MutPointer[StopCallbackNode, MutUntrackedOrigin]]
    var _executing_node: Optional[
        MutPointer[StopCallbackNode, MutUntrackedOrigin]
    ]
    var _executing_tid: UInt
    var _exec_seq: Atomic[UInt64]

    @inline(.always)
    def __init__(out self):
        self._stopped = Atomic[UInt8](0)
        self._lock = Atomic[UInt8](0)
        self._head = None
        self._executing_node = None
        self._executing_tid = 0
        self._exec_seq = Atomic[UInt64](0)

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
        node[]._state.store[ordering=Ordering.release](_CB_REGISTERED)
        self._release_lock()
        return True

    def unregister_callback(
        mut self, node: MutPointer[StopCallbackNode, MutUntrackedOrigin]
    ):
        """Unlinks `node` if registered, or waits if its callback is executing on another thread.
        """
        if node[]._state.load[ordering=Ordering.acquire]() == _CB_UNREGISTERED:
            return

        self._acquire_lock()
        var st = node[]._state.load[ordering=Ordering.relaxed]()
        if st == _CB_REGISTERED:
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
            node[]._state.store[ordering=Ordering.release](_CB_UNREGISTERED)
            self._release_lock()
            return

        if st == _CB_EXECUTING:
            if case .some(exec_ptr) = self._executing_node:
                if exec_ptr == node:
                    if self._executing_tid == pthread_self():
                        # Re-entrant unregister from inside the callback on the same thread.
                        node[]._state.store[ordering=Ordering.release](
                            _CB_UNREGISTERED
                        )
                        self._release_lock()
                        return
                    # Callback is concurrently executing on another thread; unlock
                    # and spin until `request_stop()` finishes invoking it.
                    var wait_seq = self._exec_seq.load[
                        ordering=Ordering.acquire
                    ]()
                    self._release_lock()
                    while (
                        self._exec_seq.load[ordering=Ordering.acquire]()
                        == wait_seq
                    ):
                        cpu_relax()
                    node[]._state.store[ordering=Ordering.release](
                        _CB_UNREGISTERED
                    )
                    return
            # Callback already finished before we acquired `_lock` (happens-before established).
            node[]._state.store[ordering=Ordering.release](_CB_UNREGISTERED)
            self._release_lock()
            return

        self._release_lock()

    def request_stop(mut self, mut worker: WorkerHandle) -> Bool:
        """Transitions to stopped once and invokes all registered callbacks."""
        self._acquire_lock()
        if self._stopped.load[ordering=Ordering.acquire]() != 0:
            self._release_lock()
            return False
        self._stopped.store[ordering=Ordering.release](UInt8(1))

        # Drain callback list under lock transfer, releasing lock around each call
        # so callbacks may self-unregister/destroy themselves without deadlocking
        # while remote threads calling `unregister_callback` wait for completion.
        var my_tid = pthread_self()
        while True:
            var head_opt = self._head
            if case .some(node) = head_opt:
                var next_opt = node[].next
                if case .some(next_ptr) = next_opt:
                    next_ptr[].prev = None
                self._head = next_opt
                node[].prev = None
                node[].next = None
                node[]._state.store[ordering=Ordering.release](_CB_EXECUTING)
                self._executing_node = node
                self._executing_tid = my_tid
                var cb = node[].callback
                var ctx = node[].ctx
                var cur_seq = self._exec_seq.load[ordering=Ordering.relaxed]()
                self._release_lock()
                # NEVER dereference `node` after `cb(ctx, worker)`: the callback
                # is permitted to unregister and destroy its own `StopCallbackNode`.
                cb(ctx, worker)
                self._acquire_lock()
                self._executing_node = None
                self._executing_tid = 0
                self._exec_seq.store[ordering=Ordering.release](cur_seq + 1)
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
                .is_registered()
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
            if cb_ptr[]._is_active():
                Pointer(to=self._tok).unsafe_bitcast[
                    StopToken
                ]()[].unregister_callback(cb_ptr)
