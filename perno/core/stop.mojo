"""Zero-allocation intrusive cooperative cancellation (`StopSource`, `StopToken`, `StopCallbackNode`)."""

from std.atomic import Atomic, Ordering
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.sys import inlined_assembly

from perno.core.duration import Duration
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.markers import Send, Sync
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
struct StopToken(Copyable, Defaultable, Movable, Send, Sync):
    """Lightweight copyable, thread-safe (`Send` + `Sync`) handle observing a
    `StopSource`'s `StopState`.

    Lifetime contract:
        `StopToken` holds a non-owning pointer to its parent `StopSource`'s
        inline `StopState` (zero heap allocation). Callers must ensure the
        parent `StopSource` outlives every derived `StopToken` and that all
        registered `StopCallbackNode`s unregister before the `StopSource` is
        destroyed (enforced structurally by `ScopedIoGroup`, `Runtime`,
        `TimeoutStopGuard`, and `WithStopToken`).
    """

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


# ===-----------------------------------------------------------------------===#
# Stack-Pinned `TimeoutStopGuard` (TimingWheel + Outer StopToken Chaining)
# ===-----------------------------------------------------------------------===#


struct TimeoutStopGuard(Defaultable, not Movable):
    """Zero-allocation stack-pinned guard chaining a `TimingWheel` deadline and
    an optional outer `StopToken` into a child `StopSource`.

    Intended for scoped request/operation deadlines across `perno.resilience`,
    `perno-tls`, `perno-http`, and `perno-web` (retiring ad-hoc intrusive
    `TimerNode`/`StopCallbackNode` boilerplate).

    Usage:
    ```mojo
    var tmo_guard = TimeoutStopGuard()
    if not tmo_guard.arm(io.worker(), duration, outer_tok):
        ... # already cancelled by outer_tok
    try:
        var res = op(io, tmo_guard.token())
        tmo_guard.disarm(io.worker())
        ...
    except err:
        tmo_guard.disarm(io.worker())
        ...
    ```
    """

    var _timer_hdr: IntrusiveOpHeader  # Offset 0 ABI overlay!
    var _timer_node: TimerNode
    var _child_stop: StopSource
    var _outer_stop_node: StopCallbackNode
    var _outer_tok: StopToken
    var _timed_out: Bool
    var _outer_stopped: Bool
    var _done: Bool
    var _timer_scheduled: Bool

    @inline(.always)
    def __init__(out self):
        self._timer_hdr = IntrusiveOpHeader(OpKind.TIMEOUT, Self._on_timer)
        self._timer_node = TimerNode()
        self._child_stop = StopSource()
        self._outer_stop_node = StopCallbackNode()
        self._outer_tok = StopToken()
        self._timed_out = False
        self._outer_stopped = False
        self._done = True
        self._timer_scheduled = False

    @staticmethod
    def _on_timer(
        hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        _ = res
        _ = flags
        var gp = hdr_ptr.unsafe_bitcast[Self]()
        gp[]._timer_hdr.state = OpStateCode.DONE
        gp[]._timer_scheduled = False
        if gp[]._done or gp[]._outer_stopped:
            return
        gp[]._timed_out = True
        _ = gp[]._child_stop.request_stop(worker)

    @staticmethod
    def _on_outer_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var gp = ctx.unsafe_bitcast[Self]()
        if gp[]._done:
            return
        gp[]._outer_stopped = True
        if gp[]._timer_scheduled:
            gp[]._timer_scheduled = False
            worker.cancel_timer(
                Pointer(to=gp[]._timer_node).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
            )
        _ = gp[]._child_stop.request_stop(worker)

    @inline(.always)
    def arm(
        mut self,
        mut worker: WorkerHandle,
        duration: Duration,
        outer_stop_token: StopToken = StopToken(),
    ) -> Bool:
        """Arms the deadline timer and chains `outer_stop_token`.

        Returns `False` if `outer_stop_token` is already stopped (caller should
        abort without invoking the guarded operation). Must be paired with
        `disarm(worker)` before `self` is destroyed.
        """
        self._outer_tok = outer_stop_token.copy()
        self._timed_out = False
        self._outer_stopped = False
        self._done = False
        self._timer_scheduled = False

        var gp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](gp)

        if outer_stop_token.stop_requested():
            self._outer_stopped = True
            self._done = True
            return False

        if outer_stop_token.stop_possible():
            var node_ptr = Pointer(to=gp[]._outer_stop_node).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            node_ptr[].reset(
                Self._on_outer_stop,
                gp.unsafe_bitcast[NoneType](),
            )
            if not outer_stop_token.register_callback(node_ptr, worker):
                self._outer_stopped = True
                self._done = True
                return False

        if not worker.is_standalone():
            gp[]._timer_hdr.reset(OpKind.TIMEOUT, Self._on_timer)
            gp[]._timer_hdr.state = OpStateCode.SUBMITTED
            var tn_ptr = Pointer(to=gp[]._timer_node).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            tn_ptr[].header = Optional(gp.unsafe_bitcast[IntrusiveOpHeader]())
            gp[]._timer_scheduled = True
            worker.schedule_timer(tn_ptr, duration.as_ns())

        return True

    @inline(.always)
    def arm_optional(
        mut self,
        mut worker: WorkerHandle,
        timeout: Optional[Duration],
        outer_stop_token: StopToken = StopToken(),
    ) -> Bool:
        """Arms an optional deadline timer plus `outer_stop_token` chaining."""
        if case .some(dur) = timeout:
            return self.arm(worker, dur, outer_stop_token)
        self._outer_tok = outer_stop_token.copy()
        self._timed_out = False
        self._outer_stopped = False
        self._done = False
        self._timer_scheduled = False
        var gp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](gp)
        if outer_stop_token.stop_requested():
            self._outer_stopped = True
            self._done = True
            return False
        if outer_stop_token.stop_possible():
            var node_ptr = Pointer(to=gp[]._outer_stop_node).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            node_ptr[].reset(
                Self._on_outer_stop,
                gp.unsafe_bitcast[NoneType](),
            )
            if not outer_stop_token.register_callback(node_ptr, worker):
                self._outer_stopped = True
                self._done = True
                return False
        return True

    @inline(.always)
    def disarm(mut self, mut worker: WorkerHandle):
        """Cancels any pending timer and unregisters any outer stop callback.

        Idempotent and ASAP-pinned; must be called before `self` leaves scope.
        """
        var gp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        if not gp[]._done:
            gp[]._done = True
            if gp[]._timer_scheduled:
                gp[]._timer_scheduled = False
                worker.cancel_timer(
                    Pointer(to=gp[]._timer_node).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
            if gp[]._outer_tok.stop_possible():
                gp[]._outer_tok.unregister_callback(
                    Pointer(to=gp[]._outer_stop_node).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](gp)

    @inline(.always)
    def token(mut self) -> StopToken:
        """Returns the child `StopToken` triggered on deadline or outer stop."""
        return self._child_stop.token()

    @inline(.always)
    def was_timed_out(self) -> Bool:
        """Returns `True` if the deadline timer fired before disarm."""
        return self._timed_out

    @inline(.always)
    def was_outer_stopped(self) -> Bool:
        """Returns `True` if the outer `StopToken` fired before disarm."""
        return self._outer_stopped or self._outer_tok.stop_requested()

    @inline(.always)
    def is_armed(self) -> Bool:
        return not self._done
