"""Zero-TLS, zero-allocation fiber-awaitable sync primitives & backpressured channels.

Locked Decision 5 (LD-5):
  Zero ambient TLS. Every async operation exposes a zero-vtable Layer-0 P2300
  `Sender` (`ComposableSender` + `StopAwareSender`) with an intrusive
  stack-pinned waiter node (`alloc_spy == 0` on all hot paths).

Cross-shard primitives (atomic / spinlock-guarded, `ShardWaker` wakeups):
  - `AsyncSemaphore` / `SemaphorePermit`
  - `AsyncMutex` / `AsyncMutexGuard`
  - `AsyncRwLock` / `AsyncRwReadGuard` / `AsyncRwWriteGuard`
  - `Notify`
  - `Watch[T]` / `WatchReceiver[T]`
  - `BoundedChannel[T]`
  - `Broadcast[T, CAP]` / `BroadcastReceiver[T, CAP]` / `BroadcastRecvResult[T]`

Shard-local zero-atomic fast-path variants (`!Send`, `!Sync`, zero atomics):
  - `LocalSemaphore` / `LocalSemaphorePermit`
  - `LocalMutex` / `LocalMutexGuard`
  - `LocalRwLock` / `LocalRwReadGuard` / `LocalRwWriteGuard`
  - `LocalNotify`
  - `LocalWatch[T]` / `LocalWatchReceiver[T]`
  - `LocalBoundedChannel[T]`
  - `LocalBroadcast[T, CAP]` / `LocalBroadcastReceiver[T, CAP]`
"""

from std.atomic import Atomic, Ordering
from std.builtin.rebind import downcast
from std.collections import Array
from std.memory import (
    Allocation,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
    forget_deinit,
)
from std.os import abort

from perno.core.combinators import ComposableSender
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopMarshalSlot,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver, Send, Sender, Sync
from perno.core.trampoline import run_or_defer
from perno.core.waker import ShardWaker
from perno.sys.arch import cpu_relax
from perno.sys.thread import pthread_self


# ===-----------------------------------------------------------------------===#
# Internal Spinlock, Intrusive Waiter Node & FIFO Queue
# ===-----------------------------------------------------------------------===#

comptime _WAITER_INIT: UInt8 = 0
comptime _WAITER_QUEUED: UInt8 = 1
comptime _WAITER_WOKEN: UInt8 = 2
comptime _WAITER_CLOSED: UInt8 = 3
comptime _WAITER_STOPPED: UInt8 = 4
comptime _WAITER_DROPPED: UInt8 = 5


struct SpinLock(Defaultable, not Movable, Sync):
    """Lightweight zero-TLS TTAS spinlock (`perno.spi.SpinLock`).

    Suitable for ultra-short, non-blocking critical sections (such as session
    cache updates or config pointer swaps). Never hold across async suspension
    points.
    """

    var _locked: Atomic[UInt8]

    @inline(.always)
    def __init__(out self):
        self._locked = Atomic[UInt8](UInt8(0))

    @inline(.always)
    def try_lock(mut self) -> Bool:
        """Attempts to acquire the lock without spinning; returns `True` on success.
        """
        var expected: UInt8 = 0
        return self._locked.compare_exchange[
            success_ordering=.acquire,
            failure_ordering=.relaxed,
        ](expected, UInt8(1))

    @inline(.always)
    def lock(mut self):
        while True:
            var expected: UInt8 = 0
            if self._locked.compare_exchange[
                success_ordering=.acquire,
                failure_ordering=.relaxed,
            ](expected, UInt8(1)):
                return
            while self._locked.load[ordering=.relaxed]() != 0:
                cpu_relax()

    @inline(.always)
    def unlock(mut self):
        self._locked.store[ordering=.release](UInt8(0))


comptime _SpinLock = SpinLock


struct _SyncWaiterNode(Defaultable, not Movable):
    """Stack-pinned intrusive waiter node embedded at offset 0 of every wait op.

    `wake_hdr` sits at offset 0 so the owning op-state can be pushed directly
    onto a target shard's `mpsc_inbox` via `ShardWaker.wake_header` or onto the
    same shard's `fifo_queue` via `WorkerHandle.push_fifo` with zero wrappers.
    """

    var wake_hdr: IntrusiveOpHeader
    var q_prev: Optional[MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin]]
    var q_next: Optional[MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin]]
    var owner_tid: UInt
    var local_worker: WorkerHandle
    var waker: Optional[ShardWaker]
    var state: UInt8
    var permits_needed: Int
    var payload_ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var version_out: UInt64

    @inline(.always)
    def __init__(out self):
        var dummy_now: UInt64 = 0
        self.wake_hdr = IntrusiveOpHeader()
        self.q_prev = None
        self.q_next = None
        self.owner_tid = 0
        self.local_worker = WorkerHandle.standalone(Pointer(to=dummy_now))
        self.waker = None
        self.state = _WAITER_INIT
        self.permits_needed = 0
        self.payload_ptr = None
        self.version_out = 0

    @inline(.always)
    def arm(
        mut self,
        complete_fn: def(
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
            mut WorkerHandle,
            Int32,
            UInt32,
        ) thin -> None,
        worker: WorkerHandle,
        waker: Optional[ShardWaker],
        permits_needed: Int = 0,
        payload_ptr: Optional[
            MutOpaquePointer[MutUnsafeUntrackedOrigin]
        ] = None,
        record_tid: Bool = True,
    ):
        self.wake_hdr.reset(OpKind.TASK, complete_fn, UInt32(0))
        self.q_prev = None
        self.q_next = None
        self.owner_tid = pthread_self() if record_tid else UInt(0)
        self.local_worker = worker
        self.waker = waker.copy()
        self.state = _WAITER_QUEUED
        self.permits_needed = permits_needed
        self.payload_ptr = payload_ptr
        self.version_out = 0


struct _SyncWaiterList(Defaultable, not Movable):
    """O(1) doubly-linked intrusive FIFO waiter queue supporting O(1) cancel unlink.
    """

    var head: Optional[MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin]]
    var tail: Optional[MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin]]
    var count: Int

    @inline(.always)
    def __init__(out self):
        self.head = None
        self.tail = None
        self.count = 0

    @inline(.always)
    def is_empty(self) -> Bool:
        return self.count == 0

    @inline(.always)
    def peek_front(
        self,
    ) -> Optional[MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin]]:
        return self.head

    @inline(.always)
    def push_back(
        mut self, node: MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin]
    ):
        node[].q_prev = self.tail
        node[].q_next = None
        if case .some(tail_ptr) = self.tail:
            tail_ptr[].q_next = Optional(node)
        else:
            self.head = Optional(node)
        self.tail = Optional(node)
        self.count += 1

    @inline(.always)
    def pop_front(
        mut self,
    ) -> Optional[MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin]]:
        var head_opt = self.head
        if case .some(head_ptr) = head_opt:
            var next_opt = head_ptr[].q_next
            if case .some(next_ptr) = next_opt:
                next_ptr[].q_prev = None
            else:
                self.tail = None
            self.head = next_opt
            head_ptr[].q_prev = None
            head_ptr[].q_next = None
            self.count -= 1
            return Optional(head_ptr)
        return None

    @inline(.always)
    def remove(
        mut self, node: MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin]
    ):
        var prev_opt = node[].q_prev
        var next_opt = node[].q_next
        if case .some(prev_ptr) = prev_opt:
            prev_ptr[].q_next = next_opt
        else:
            self.head = next_opt
        if case .some(next_ptr) = next_opt:
            next_ptr[].q_prev = prev_opt
        else:
            self.tail = prev_opt
        node[].q_prev = None
        node[].q_next = None
        self.count -= 1


@inline(.always)
def _dispatch_waiter_wake(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    owner_tid: UInt,
    var local_worker: WorkerHandle,
    waker_opt: Optional[ShardWaker],
    res: Int32,
):
    """Dispatches a popped waiter's completion safely for same-shard or cross-shard wakes.

    Never mutates another shard's thread-confined `fifo_queue` from a foreign
    thread (`owner_tid == pthread_self()` guard, matching `OneshotSlot`).
    """
    hdr_ptr[].res = res
    hdr_ptr[].state = OpStateCode.SUBMITTED
    var on_owner = owner_tid == pthread_self()
    if on_owner and not local_worker.is_standalone():
        local_worker.push_fifo(hdr_ptr)
    elif case .some(wk) = waker_opt:
        wk.wake_header(hdr_ptr)
    elif not on_owner and local_worker.can_wake_remote():
        _ = local_worker.wake_remote(hdr_ptr)
    elif on_owner:
        run_or_defer(local_worker, hdr_ptr, res)


@inline(.always)
def _dispatch_waiter_stop(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    owner_tid: UInt,
    local_worker: WorkerHandle,
    waker_opt: Optional[ShardWaker],
) -> Bool:
    """Routes waiter stop cancellation onto the owning thread/shard.

    Returns `True` iff already running on `owner_tid` (caller completes inline
    on `worker`). From a foreign thread, marshals `IoError.STOPPED` via
    `waker_opt` or `local_worker.wake_remote` and returns `False`; aborts if
    neither cross-shard channel is available (never completes on a foreign
    `WorkerHandle`).
    """
    if owner_tid == pthread_self():
        return True
    hdr_ptr[].res = IoError.STOPPED.code
    hdr_ptr[].state = OpStateCode.SUBMITTED
    if case .some(wk) = waker_opt:
        wk.wake_header(hdr_ptr)
        return False
    if local_worker.can_wake_remote():
        _ = local_worker.wake_remote(hdr_ptr)
        return False
    abort(
        "cross-thread StopSource.request_stop on sync waiter requires a"
        " ShardWaker (.with_waker(...)) or CoreShard WorkerHandle"
    )


struct _StoppedWaiterDispatch(Movable):
    """Snapshot of a cancelled waiter taken under lock for post-unlock stop routing.
    """

    var hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var owner_tid: UInt
    var local_worker: WorkerHandle
    var waker_opt: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        w_ptr: MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin],
    ):
        self.hdr_ptr = Pointer(to=w_ptr[].wake_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.owner_tid = w_ptr[].owner_tid
        self.local_worker = w_ptr[].local_worker
        self.waker_opt = w_ptr[].waker.copy()

    @inline(.always)
    def dispatch(self) -> Bool:
        return _dispatch_waiter_stop(
            self.hdr_ptr, self.owner_tid, self.local_worker, self.waker_opt
        )


@inline(.always)
def _unlink_stopped_waiter_locked(
    mut waiters: _SyncWaiterList,
    w_ptr: MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin],
) -> Optional[_StoppedWaiterDispatch]:
    """Unlinks and snapshots `w_ptr` under an already-held `_SpinLock`."""
    if w_ptr[].state != _WAITER_QUEUED:
        return None
    waiters.remove(w_ptr)
    w_ptr[].state = _WAITER_STOPPED
    return Optional(_StoppedWaiterDispatch(w_ptr))


@inline(.always)
def _cancel_locked_waiter(
    mut lock: _SpinLock,
    mut waiters: _SyncWaiterList,
    w_ptr: MutPointer[_SyncWaiterNode, MutUnsafeUntrackedOrigin],
) -> Bool:
    """Locks, unlinks a queued waiter as stopped, unlocks, and routes stop completion.
    """
    lock.lock()
    var disp_opt = _unlink_stopped_waiter_locked(waiters, w_ptr)
    lock.unlock()
    if case .some(disp) = disp_opt:
        return disp.dispatch()
    return False


@inline(.always)
def _local_stop_route[
    R: Receiver
](mut marshal: StopMarshalSlot[conforms_to(R, StopTokenProvider)]) -> Bool:
    """Routes a `Local*` stop callback; returns `True` iff caller should apply inline.
    """
    comptime if conforms_to(R, StopTokenProvider):
        if not marshal.is_on_owner_thread():
            _ = marshal.try_marshal_from_foreign()
            return False
        _ = marshal.claim_complete_on_owner()
    return True


@inline(.always)
def _local_stop_take_deferred[
    R: Receiver
](
    mut slot: OptionalStopSlot[conforms_to(R, StopTokenProvider)],
    mut marshal: StopMarshalSlot[conforms_to(R, StopTokenProvider)],
) -> Optional[Int32]:
    """Unregisters a `Local*` stop slot and returns any deferred wake result."""
    comptime if conforms_to(R, StopTokenProvider):
        slot.unregister_if_registered()
        if marshal.has_deferred():
            return Optional(marshal.take_deferred_res())
    return None


@inline(.always)
def _dispatch_local_wake(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    var local_worker: WorkerHandle,
    res: Int32,
):
    """Zero-atomic same-shard waiter wake for `Local*` primitives."""
    hdr_ptr[].res = res
    hdr_ptr[].state = OpStateCode.SUBMITTED
    if local_worker.is_standalone():
        run_or_defer(local_worker, hdr_ptr, res)
    else:
        local_worker.push_fifo(hdr_ptr)


@inline(.always)
def _wake_all_detached(mut to_wake: _SyncWaiterList):
    """Dispatches every waiter previously detached under a spinlock."""
    while case .some(w) = to_wake.pop_front():
        var hdr_ptr = Pointer(to=w[].wake_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var owner_tid = w[].owner_tid
        var lw = w[].local_worker
        var wk_opt = w[].waker.copy()
        var res = w[].wake_hdr.res
        _dispatch_waiter_wake(hdr_ptr, owner_tid, lw, wk_opt, res)


@inline(.always)
def _wake_all_local_detached(mut to_wake: _SyncWaiterList):
    """Dispatches every waiter previously detached from a `Local*` primitive."""
    while case .some(w) = to_wake.pop_front():
        var hdr_ptr = Pointer(to=w[].wake_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var lw = w[].local_worker
        var res = w[].wake_hdr.res
        _dispatch_local_wake(hdr_ptr, lw, res)


@inline(.always)
def _extract_stop_token[R: Receiver](ref recv: R) -> StopToken:
    comptime if conforms_to(R, StopTokenProvider):
        return (
            Pointer(to=recv)
            .unsafe_bitcast[downcast[R, StopTokenProvider]]()[]
            .get_stop_token()
        )
    return StopToken()


# ===-----------------------------------------------------------------------===#
# AsyncSemaphore & SemaphorePermit (Cross-Shard, FIFO Fair, StopToken-Aware)
# ===-----------------------------------------------------------------------===#


struct SemaphorePermit(Deinitable, Movable, Send):
    """RAII permit guard automatically releasing `permits` back to `AsyncSemaphore`.
    """

    var _sem: MutPointer[AsyncSemaphore, MutUnsafeUntrackedOrigin]
    var _permits: Int
    var _active: Bool

    @inline(.always)
    def __init__(
        out self,
        sem: MutPointer[AsyncSemaphore, MutUnsafeUntrackedOrigin],
        permits: Int,
    ):
        self._sem = sem
        self._permits = permits
        self._active = permits > 0

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self._sem = move._sem
        self._permits = move._permits
        self._active = move._active

    @inline(.always)
    def num_permits(self) -> Int:
        return self._permits if self._active else 0

    @inline(.always)
    def release(deinit self):
        """Explicitly releases the held permits back to the semaphore."""
        if self._active:
            self._sem[].release(self._permits)

    @inline(.always)
    def forget(deinit self) -> Int:
        """Consumes the guard without releasing permits; returns permit count.
        """
        return self._permits if self._active else 0

    @inline(.always)
    def __deinit__(deinit self):
        if self._active:
            self._sem[].release(self._permits)


struct _AsyncSemaphoreAcquireOp[R: Receiver, RETURN_PERMIT: Bool](
    not Movable, OperationState
):
    """Pinned zero-alloc `OperationState` for `AsyncSemaphore.acquire`/`acquire_permit`.
    """

    var _waiter: _SyncWaiterNode
    var _sem: MutPointer[AsyncSemaphore, MutUnsafeUntrackedOrigin]
    var _n: Int
    var _waker: Optional[ShardWaker]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        sem: MutPointer[AsyncSemaphore, MutUnsafeUntrackedOrigin],
        n: Int,
        var waker: Optional[ShardWaker],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._sem = sem
        self._n = n
        self._waker = waker^
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_value(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        comptime if Self.RETURN_PERMIT:
            r^.set_value(worker, SemaphorePermit(self._sem, self._n))
        else:
            r^.set_value(worker, NoneType())

    @inline(.always)
    def _complete_error(mut self, mut worker: WorkerHandle, err: IoError):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_error(worker, err)

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if res == Int32(0):
            sp[]._complete_value(worker)
        elif res == IoError.STOPPED.code:
            sp[]._complete_stopped(worker)
        else:
            sp[]._complete_error(worker, IoError(res))

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        var sem = sp[]._sem
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var to_wake = _SyncWaiterList()

        sem[]._lock.lock()
        var disp_opt = _unlink_stopped_waiter_locked(sem[]._waiters, w_ptr)
        if disp_opt:
            # Removing a blocked head waiter may unblock a smaller waiter behind it.
            sem[]._drain_ready_waiters_locked(to_wake)
        sem[]._lock.unlock()

        if case .some(disp) = disp_opt:
            _wake_all_detached(to_wake)
            if disp.dispatch():
                sp[]._complete_stopped(worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return
        if self_ptr[]._n < 0:
            self_ptr[]._complete_error(worker, IoError.INVAL)
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var sem = self_ptr[]._sem
        var n = self_ptr[]._n
        sem[]._lock.lock()
        if sem[]._closed_val:
            sem[]._lock.unlock()
            self_ptr[]._complete_error(worker, IoError.CANCELED)
            return
        if n == 0:
            sem[]._lock.unlock()
            self_ptr[]._complete_value(worker)
            return
        if sem[]._waiters.is_empty() and sem[]._permits_val >= n:
            sem[]._permits_val -= n
            sem[]._permits_atomic.store[ordering=.release](sem[]._permits_val)
            sem[]._lock.unlock()
            self_ptr[]._complete_value(worker)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(
            Self._on_wake,
            worker,
            self_ptr[]._waker,
            permits_needed=n,
            record_tid=True,
        )
        sem[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True
        sem[]._lock.unlock()

        comptime if conforms_to(Self.R, StopTokenProvider):
            _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var sem = self._sem
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var to_wake = _SyncWaiterList()
            sem[]._lock.lock()
            if w_ptr[].state == _WAITER_QUEUED:
                sem[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
                sem[]._drain_ready_waiters_locked(to_wake)
            sem[]._lock.unlock()
            _wake_all_detached(to_wake)
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


comptime SemaphoreAcquireOp[R: Receiver] = _AsyncSemaphoreAcquireOp[R, False]
comptime SemaphorePermitOp[R: Receiver] = _AsyncSemaphoreAcquireOp[R, True]


struct SemaphoreAcquireSender(
    ComposableSender, Deinitable, Send, StopAwareSender
):
    """P2300 `Sender` acquiring `n` permits from an `AsyncSemaphore` (`Value = NoneType`).
    """

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _AsyncSemaphoreAcquireOp[R, False]

    var _sem: MutPointer[AsyncSemaphore, MutUnsafeUntrackedOrigin]
    var _n: Int
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        sem: MutPointer[AsyncSemaphore, MutUnsafeUntrackedOrigin],
        n: Int = 1,
        var waker: Optional[ShardWaker] = None,
    ):
        self._sem = sem
        self._n = n
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._sem, self._n, self._waker^, receiver^)


struct SemaphorePermitSender(
    ComposableSender, Deinitable, Send, StopAwareSender
):
    """P2300 `Sender` acquiring an RAII `SemaphorePermit` from an `AsyncSemaphore`.
    """

    comptime Value = SemaphorePermit
    comptime Error = IoError
    comptime OpState[R: Receiver] = _AsyncSemaphoreAcquireOp[R, True]

    var _sem: MutPointer[AsyncSemaphore, MutUnsafeUntrackedOrigin]
    var _n: Int
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        sem: MutPointer[AsyncSemaphore, MutUnsafeUntrackedOrigin],
        n: Int = 1,
        var waker: Optional[ShardWaker] = None,
    ):
        self._sem = sem
        self._n = n
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._sem, self._n, self._waker^, receiver^)


struct AsyncSemaphore(Deinitable, not Movable, Sync):
    """Cross-shard FIFO-fair async counting semaphore with intrusive waiter queue.
    """

    var _lock: _SpinLock
    var _permits_val: Int
    var _permits_atomic: Atomic[Int]
    var _closed_val: Bool
    var _closed_atomic: Atomic[UInt8]
    var _waiters: _SyncWaiterList

    def __init__(out self, permits: Int):
        var p = permits if permits > 0 else 0
        self._lock = _SpinLock()
        self._permits_val = p
        self._permits_atomic = Atomic[Int](p)
        self._closed_val = False
        self._closed_atomic = Atomic[UInt8](UInt8(0))
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def permits(self) -> Int:
        """Returns currently available permits (lock-free atomic load)."""
        return self._permits_atomic.load[ordering=.acquire]()

    @inline(.always)
    def available_permits(self) -> Int:
        """Alias for `permits()`."""
        return self.permits()

    @inline(.always)
    def is_closed(self) -> Bool:
        """Returns `True` if `close()` has been called."""
        return self._closed_atomic.load[ordering=.acquire]() != 0

    def waiter_count(mut self) -> Int:
        self._lock.lock()
        var c = self._waiters.count
        self._lock.unlock()
        return c

    def _drain_ready_waiters_locked(mut self, mut to_wake: _SyncWaiterList):
        while case .some(head) = self._waiters.peek_front():
            var needed = head[].permits_needed
            if self._permits_val < needed:
                break
            _ = self._waiters.pop_front()
            self._permits_val -= needed
            head[].state = _WAITER_WOKEN
            head[].wake_hdr.res = Int32(0)
            to_wake.push_back(head)
        self._permits_atomic.store[ordering=.release](self._permits_val)

    @inline(.always)
    def try_acquire(mut self, n: Int = 1) -> Bool:
        """Non-blocking FIFO-fair permit acquisition (`n >= 0`)."""
        if n < 0:
            return False
        self._lock.lock()
        if self._closed_val:
            self._lock.unlock()
            return False
        if n == 0:
            self._lock.unlock()
            return True
        if self._waiters.is_empty() and self._permits_val >= n:
            self._permits_val -= n
            self._permits_atomic.store[ordering=.release](self._permits_val)
            self._lock.unlock()
            return True
        self._lock.unlock()
        return False

    @inline(.always)
    def try_acquire_permit(mut self, n: Int = 1) -> Optional[SemaphorePermit]:
        """Non-blocking acquisition returning an RAII `SemaphorePermit` on success.
        """
        if self.try_acquire(n):
            return Optional(
                SemaphorePermit(
                    Pointer(to=self).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    n,
                )
            )
        return None

    @inline(.always)
    def acquire(
        mut self, n: Int = 1, var waker: Optional[ShardWaker] = None
    ) -> SemaphoreAcquireSender:
        """Returns a P2300 `Sender` (`Value = NoneType`) acquiring `n` permits.
        """
        return SemaphoreAcquireSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            n,
            waker^,
        )

    @inline(.always)
    def acquire_permit(
        mut self, n: Int = 1, var waker: Optional[ShardWaker] = None
    ) -> SemaphorePermitSender:
        """Returns a P2300 `Sender` (`Value = SemaphorePermit`) acquiring `n` permits.
        """
        return SemaphorePermitSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            n,
            waker^,
        )

    def release(mut self, n: Int = 1):
        """Releases `n` permits and wakes eligible queued waiters in FIFO order.
        """
        if n <= 0:
            return
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        self._permits_val += n
        if not self._closed_val:
            self._drain_ready_waiters_locked(to_wake)
        else:
            self._permits_atomic.store[ordering=.release](self._permits_val)
        self._lock.unlock()
        _wake_all_detached(to_wake)

    @inline(.always)
    def add_permits(mut self, n: Int):
        """Alias for `release(n)`."""
        self.release(n)

    def close(mut self):
        """Closes the semaphore, failing all pending and future acquires with `IoError.CANCELED`.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if not self._closed_val:
            self._closed_val = True
            self._closed_atomic.store[ordering=.release](UInt8(1))
            while case .some(w) = self._waiters.pop_front():
                w[].state = _WAITER_CLOSED
                w[].wake_hdr.res = IoError.CANCELED.code
                to_wake.push_back(w)
        self._lock.unlock()
        _wake_all_detached(to_wake)


# ===-----------------------------------------------------------------------===#
# LocalSemaphore & LocalSemaphorePermit (Shard-Local, Zero Atomics, !Send)
# ===-----------------------------------------------------------------------===#


struct LocalSemaphorePermit(Deinitable, Movable):
    """RAII permit guard for shard-local `LocalSemaphore` (explicitly `!Send`).
    """

    var _sem: MutPointer[LocalSemaphore, MutUnsafeUntrackedOrigin]
    var _permits: Int
    var _active: Bool

    @inline(.always)
    def __init__(
        out self,
        sem: MutPointer[LocalSemaphore, MutUnsafeUntrackedOrigin],
        permits: Int,
    ):
        self._sem = sem
        self._permits = permits
        self._active = permits > 0

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self._sem = move._sem
        self._permits = move._permits
        self._active = move._active

    @inline(.always)
    def num_permits(self) -> Int:
        return self._permits if self._active else 0

    @inline(.always)
    def release(deinit self):
        if self._active:
            self._sem[].release(self._permits)

    @inline(.always)
    def forget(deinit self) -> Int:
        return self._permits if self._active else 0

    @inline(.always)
    def __deinit__(deinit self):
        if self._active:
            self._sem[].release(self._permits)


struct _LocalSemaphoreAcquireOp[R: Receiver, RETURN_PERMIT: Bool](
    not Movable, OperationState
):
    """Zero-atomic pinned `OperationState` for `LocalSemaphore`."""

    var _waiter: _SyncWaiterNode
    var _sem: MutPointer[LocalSemaphore, MutUnsafeUntrackedOrigin]
    var _n: Int
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _stop_marshal: StopMarshalSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        sem: MutPointer[LocalSemaphore, MutUnsafeUntrackedOrigin],
        n: Int,
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._sem = sem
        self._n = n
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._stop_marshal = StopMarshalSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_value(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        comptime if Self.RETURN_PERMIT:
            r^.set_value(worker, LocalSemaphorePermit(self._sem, self._n))
        else:
            r^.set_value(worker, NoneType())

    @inline(.always)
    def _complete_error(mut self, mut worker: WorkerHandle, err: IoError):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_error(worker, err)

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _finish_wake(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
    ):
        if res == Int32(0):
            sp[]._complete_value(worker)
        elif res == IoError.STOPPED.code:
            sp[]._complete_stopped(worker)
        else:
            sp[]._complete_error(worker, IoError(res))

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._stop_marshal.defer_wake_if_marshaling(res):
                return
            sp[]._stop_slot.unregister_if_registered()
        Self._finish_wake(sp, worker, res)

    @staticmethod
    def _apply_stop_on_owner(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if w_ptr[].state != _WAITER_QUEUED:
            return
        var sem = sp[]._sem
        sem[]._waiters.remove(w_ptr)
        w_ptr[].state = _WAITER_STOPPED
        var to_wake = _SyncWaiterList()
        sem[]._drain_ready_waiters(to_wake)
        _wake_all_local_detached(to_wake)
        sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop_marshaled(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        if case .some(res) = _local_stop_take_deferred[Self.R](
            sp[]._stop_slot, sp[]._stop_marshal
        ):
            Self._finish_wake(sp, worker, res)
            return
        Self._apply_stop_on_owner(sp, worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if _local_stop_route[Self.R](sp[]._stop_marshal):
            Self._apply_stop_on_owner(sp, worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return
        if self_ptr[]._n < 0:
            self_ptr[]._complete_error(worker, IoError.INVAL)
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var sem = self_ptr[]._sem
        var n = self_ptr[]._n
        if sem[]._closed:
            self_ptr[]._complete_error(worker, IoError.CANCELED)
            return
        if n == 0:
            self_ptr[]._complete_value(worker)
            return
        if sem[]._waiters.is_empty() and sem[]._permits >= n:
            sem[]._permits -= n
            self_ptr[]._complete_value(worker)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(
            Self._on_wake,
            worker,
            None,
            permits_needed=n,
            record_tid=False,
        )
        sem[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True

        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._stop_slot.stop_possible():
                self_ptr[]._stop_marshal.arm(
                    worker,
                    self_ptr.unsafe_bitcast[NoneType](),
                    Self._on_stop_marshaled,
                )
                _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            if w_ptr[].state == _WAITER_QUEUED:
                var sem = self._sem
                sem[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
                var to_wake = _SyncWaiterList()
                sem[]._drain_ready_waiters(to_wake)
                _wake_all_local_detached(to_wake)
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


comptime LocalSemaphoreAcquireOp[R: Receiver] = _LocalSemaphoreAcquireOp[
    R, False
]
comptime LocalSemaphorePermitOp[R: Receiver] = _LocalSemaphoreAcquireOp[R, True]


struct LocalSemaphoreAcquireSender(
    ComposableSender, Deinitable, StopAwareSender
):
    """Zero-atomic shard-local semaphore acquire `Sender` (`Value = NoneType`).
    """

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _LocalSemaphoreAcquireOp[R, False]

    var _sem: MutPointer[LocalSemaphore, MutUnsafeUntrackedOrigin]
    var _n: Int

    @inline(.always)
    def __init__(
        out self,
        sem: MutPointer[LocalSemaphore, MutUnsafeUntrackedOrigin],
        n: Int = 1,
    ):
        self._sem = sem
        self._n = n

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._sem, self._n, receiver^)


struct LocalSemaphorePermitSender(
    ComposableSender, Deinitable, StopAwareSender
):
    """Zero-atomic shard-local semaphore permit `Sender` (`Value = LocalSemaphorePermit`).
    """

    comptime Value = LocalSemaphorePermit
    comptime Error = IoError
    comptime OpState[R: Receiver] = _LocalSemaphoreAcquireOp[R, True]

    var _sem: MutPointer[LocalSemaphore, MutUnsafeUntrackedOrigin]
    var _n: Int

    @inline(.always)
    def __init__(
        out self,
        sem: MutPointer[LocalSemaphore, MutUnsafeUntrackedOrigin],
        n: Int = 1,
    ):
        self._sem = sem
        self._n = n

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._sem, self._n, receiver^)


struct LocalSemaphore(Deinitable, not Movable):
    """Shard-local zero-atomic FIFO-fair async counting semaphore (`!Send`, `!Sync`).
    """

    var _permits: Int
    var _closed: Bool
    var _waiters: _SyncWaiterList

    @inline(.always)
    def __init__(out self, permits: Int):
        self._permits = permits if permits > 0 else 0
        self._closed = False
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def permits(self) -> Int:
        return self._permits

    @inline(.always)
    def available_permits(self) -> Int:
        return self._permits

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._closed

    @inline(.always)
    def waiter_count(self) -> Int:
        return self._waiters.count

    @inline(.always)
    def _drain_ready_waiters(mut self, mut to_wake: _SyncWaiterList):
        while case .some(head) = self._waiters.peek_front():
            var needed = head[].permits_needed
            if self._permits < needed:
                break
            _ = self._waiters.pop_front()
            self._permits -= needed
            head[].state = _WAITER_WOKEN
            head[].wake_hdr.res = Int32(0)
            to_wake.push_back(head)

    @inline(.always)
    def try_acquire(mut self, n: Int = 1) -> Bool:
        if n < 0 or self._closed:
            return False
        if n == 0:
            return True
        if self._waiters.is_empty() and self._permits >= n:
            self._permits -= n
            return True
        return False

    @inline(.always)
    def try_acquire_permit(
        mut self, n: Int = 1
    ) -> Optional[LocalSemaphorePermit]:
        if self.try_acquire(n):
            return Optional(
                LocalSemaphorePermit(
                    Pointer(to=self).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                    n,
                )
            )
        return None

    @inline(.always)
    def acquire(mut self, n: Int = 1) -> LocalSemaphoreAcquireSender:
        return LocalSemaphoreAcquireSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](), n
        )

    @inline(.always)
    def acquire_permit(mut self, n: Int = 1) -> LocalSemaphorePermitSender:
        return LocalSemaphorePermitSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](), n
        )

    @inline(.always)
    def release(mut self, n: Int = 1):
        if n <= 0:
            return
        self._permits += n
        if self._closed or self._waiters.is_empty():
            return
        var to_wake = _SyncWaiterList()
        self._drain_ready_waiters(to_wake)
        _wake_all_local_detached(to_wake)

    @inline(.always)
    def add_permits(mut self, n: Int):
        self.release(n)

    def close(mut self):
        if self._closed:
            return
        self._closed = True
        var to_wake = _SyncWaiterList()
        while case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_CLOSED
            w[].wake_hdr.res = IoError.CANCELED.code
            to_wake.push_back(w)
        _wake_all_local_detached(to_wake)


# ===-----------------------------------------------------------------------===#
# AsyncMutex & AsyncMutexGuard (Cross-Shard, FIFO Fair, StopToken-Aware)
# ===-----------------------------------------------------------------------===#


struct AsyncMutexGuard(Deinitable, Movable, Send):
    """RAII lock guard automatically unlocking `AsyncMutex` on drop or `unlock()`.
    """

    var _mtx: MutPointer[AsyncMutex, MutUnsafeUntrackedOrigin]
    var _active: Bool

    @inline(.always)
    def __init__(
        out self, mtx: MutPointer[AsyncMutex, MutUnsafeUntrackedOrigin]
    ):
        self._mtx = mtx
        self._active = True

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self._mtx = move._mtx
        self._active = move._active

    @inline(.always)
    def unlock(deinit self):
        """Explicitly releases the mutex."""
        if self._active:
            self._mtx[].unlock()

    @inline(.always)
    def forget(deinit self):
        """Disarms the guard without unlocking (caller owns `unlock()`)."""
        pass

    @inline(.always)
    def __deinit__(deinit self):
        if self._active:
            self._mtx[].unlock()


struct _AsyncMutexLockOp[R: Receiver, RETURN_GUARD: Bool](
    not Movable, OperationState
):
    """Pinned zero-alloc `OperationState` for `AsyncMutex.lock`/`lock_raw`."""

    var _waiter: _SyncWaiterNode
    var _mtx: MutPointer[AsyncMutex, MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        mtx: MutPointer[AsyncMutex, MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._mtx = mtx
        self._waker = waker^
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_acquired(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        comptime if Self.RETURN_GUARD:
            r^.set_value(worker, AsyncMutexGuard(self._mtx))
        else:
            r^.set_value(worker, NoneType())

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if res == Int32(0):
            sp[]._complete_acquired(worker)
        else:
            sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        var mtx = sp[]._mtx
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if _cancel_locked_waiter(mtx[]._lock, mtx[]._waiters, w_ptr):
            sp[]._complete_stopped(worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var mtx = self_ptr[]._mtx
        mtx[]._lock.lock()
        if not mtx[]._locked_val and mtx[]._waiters.is_empty():
            mtx[]._locked_val = True
            mtx[]._locked_atomic.store[ordering=.release](UInt8(1))
            mtx[]._lock.unlock()
            self_ptr[]._complete_acquired(worker)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(
            Self._on_wake,
            worker,
            self_ptr[]._waker,
            record_tid=True,
        )
        mtx[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True
        mtx[]._lock.unlock()

        comptime if conforms_to(Self.R, StopTokenProvider):
            _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var mtx = self._mtx
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            mtx[]._lock.lock()
            if w_ptr[].state == _WAITER_QUEUED:
                mtx[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
            mtx[]._lock.unlock()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


comptime MutexLockOp[R: Receiver] = _AsyncMutexLockOp[R, True]
comptime MutexLockRawOp[R: Receiver] = _AsyncMutexLockOp[R, False]


struct MutexLockSender(ComposableSender, Deinitable, Send, StopAwareSender):
    """P2300 `Sender` locking `AsyncMutex` and producing an RAII `AsyncMutexGuard`.
    """

    comptime Value = AsyncMutexGuard
    comptime Error = IoError
    comptime OpState[R: Receiver] = _AsyncMutexLockOp[R, True]

    var _mtx: MutPointer[AsyncMutex, MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        mtx: MutPointer[AsyncMutex, MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker] = None,
    ):
        self._mtx = mtx
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._mtx, self._waker^, receiver^)


struct MutexLockRawSender(ComposableSender, Deinitable, Send, StopAwareSender):
    """P2300 `Sender` locking `AsyncMutex` (`Value = NoneType`, manual `unlock()`).
    """

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _AsyncMutexLockOp[R, False]

    var _mtx: MutPointer[AsyncMutex, MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        mtx: MutPointer[AsyncMutex, MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker] = None,
    ):
        self._mtx = mtx
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._mtx, self._waker^, receiver^)


struct AsyncMutex(Defaultable, Deinitable, not Movable, Sync):
    """Cross-shard FIFO-fair async mutex with RAII guard and intrusive waiter queue.
    """

    var _lock: _SpinLock
    var _locked_val: Bool
    var _locked_atomic: Atomic[UInt8]
    var _waiters: _SyncWaiterList

    def __init__(out self):
        self._lock = _SpinLock()
        self._locked_val = False
        self._locked_atomic = Atomic[UInt8](UInt8(0))
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def is_locked(self) -> Bool:
        return self._locked_atomic.load[ordering=.acquire]() != 0

    @inline(.always)
    def try_lock(mut self) -> Bool:
        """Non-blocking FIFO-fair lock attempt."""
        self._lock.lock()
        if not self._locked_val and self._waiters.is_empty():
            self._locked_val = True
            self._locked_atomic.store[ordering=.release](UInt8(1))
            self._lock.unlock()
            return True
        self._lock.unlock()
        return False

    @inline(.always)
    def try_lock_guard(mut self) -> Optional[AsyncMutexGuard]:
        """Non-blocking lock attempt returning an RAII `AsyncMutexGuard`."""
        if self.try_lock():
            return Optional(
                AsyncMutexGuard(
                    Pointer(to=self).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )
            )
        return None

    @inline(.always)
    def lock(
        mut self, var waker: Optional[ShardWaker] = None
    ) -> MutexLockSender:
        """Returns a P2300 `Sender` completing with an RAII `AsyncMutexGuard`.
        """
        return MutexLockSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            waker^,
        )

    @inline(.always)
    def lock_raw(
        mut self, var waker: Optional[ShardWaker] = None
    ) -> MutexLockRawSender:
        """Returns a P2300 `Sender` (`Value = NoneType`) paired with `unlock()`.
        """
        return MutexLockRawSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            waker^,
        )

    def unlock(mut self):
        """Releases the mutex, directly handing ownership to the oldest waiter if any.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_WOKEN
            w[].wake_hdr.res = Int32(0)
            to_wake.push_back(w)
        else:
            self._locked_val = False
            self._locked_atomic.store[ordering=.release](UInt8(0))
        self._lock.unlock()
        _wake_all_detached(to_wake)


# ===-----------------------------------------------------------------------===#
# LocalMutex & LocalMutexGuard (Shard-Local, Zero Atomics, !Send)
# ===-----------------------------------------------------------------------===#


struct LocalMutexGuard(Deinitable, Movable):
    """RAII lock guard for shard-local `LocalMutex` (explicitly `!Send`)."""

    var _mtx: MutPointer[LocalMutex, MutUnsafeUntrackedOrigin]
    var _active: Bool

    @inline(.always)
    def __init__(
        out self, mtx: MutPointer[LocalMutex, MutUnsafeUntrackedOrigin]
    ):
        self._mtx = mtx
        self._active = True

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self._mtx = move._mtx
        self._active = move._active

    @inline(.always)
    def unlock(deinit self):
        if self._active:
            self._mtx[].unlock()

    @inline(.always)
    def forget(deinit self):
        pass

    @inline(.always)
    def __deinit__(deinit self):
        if self._active:
            self._mtx[].unlock()


struct _LocalMutexLockOp[R: Receiver, RETURN_GUARD: Bool](
    not Movable, OperationState
):
    """Zero-atomic pinned `OperationState` for `LocalMutex`."""

    var _waiter: _SyncWaiterNode
    var _mtx: MutPointer[LocalMutex, MutUnsafeUntrackedOrigin]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _stop_marshal: StopMarshalSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        mtx: MutPointer[LocalMutex, MutUnsafeUntrackedOrigin],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._mtx = mtx
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._stop_marshal = StopMarshalSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_acquired(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        comptime if Self.RETURN_GUARD:
            r^.set_value(worker, LocalMutexGuard(self._mtx))
        else:
            r^.set_value(worker, NoneType())

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _finish_wake(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
    ):
        if res == Int32(0):
            sp[]._complete_acquired(worker)
        else:
            sp[]._complete_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._stop_marshal.defer_wake_if_marshaling(res):
                return
            sp[]._stop_slot.unregister_if_registered()
        Self._finish_wake(sp, worker, res)

    @staticmethod
    def _apply_stop_on_owner(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if w_ptr[].state != _WAITER_QUEUED:
            return
        sp[]._mtx[]._waiters.remove(w_ptr)
        w_ptr[].state = _WAITER_STOPPED
        sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop_marshaled(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        if case .some(res) = _local_stop_take_deferred[Self.R](
            sp[]._stop_slot, sp[]._stop_marshal
        ):
            Self._finish_wake(sp, worker, res)
            return
        Self._apply_stop_on_owner(sp, worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if _local_stop_route[Self.R](sp[]._stop_marshal):
            Self._apply_stop_on_owner(sp, worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var mtx = self_ptr[]._mtx
        if not mtx[]._locked and mtx[]._waiters.is_empty():
            mtx[]._locked = True
            self_ptr[]._complete_acquired(worker)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(Self._on_wake, worker, None, record_tid=False)
        mtx[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True

        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._stop_slot.stop_possible():
                self_ptr[]._stop_marshal.arm(
                    worker,
                    self_ptr.unsafe_bitcast[NoneType](),
                    Self._on_stop_marshaled,
                )
                _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            if w_ptr[].state == _WAITER_QUEUED:
                self._mtx[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


comptime LocalMutexLockOp[R: Receiver] = _LocalMutexLockOp[R, True]
comptime LocalMutexLockRawOp[R: Receiver] = _LocalMutexLockOp[R, False]


struct LocalMutexLockSender(ComposableSender, Deinitable, StopAwareSender):
    """Zero-atomic shard-local mutex lock `Sender` (`Value = LocalMutexGuard`).
    """

    comptime Value = LocalMutexGuard
    comptime Error = IoError
    comptime OpState[R: Receiver] = _LocalMutexLockOp[R, True]

    var _mtx: MutPointer[LocalMutex, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self, mtx: MutPointer[LocalMutex, MutUnsafeUntrackedOrigin]
    ):
        self._mtx = mtx

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._mtx, receiver^)


struct LocalMutexLockRawSender(ComposableSender, Deinitable, StopAwareSender):
    """Zero-atomic shard-local mutex lock `Sender` (`Value = NoneType`)."""

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _LocalMutexLockOp[R, False]

    var _mtx: MutPointer[LocalMutex, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self, mtx: MutPointer[LocalMutex, MutUnsafeUntrackedOrigin]
    ):
        self._mtx = mtx

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._mtx, receiver^)


struct LocalMutex(Defaultable, Deinitable, not Movable):
    """Shard-local zero-atomic FIFO-fair async mutex (`!Send`, `!Sync`)."""

    var _locked: Bool
    var _waiters: _SyncWaiterList

    @inline(.always)
    def __init__(out self):
        self._locked = False
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def is_locked(self) -> Bool:
        return self._locked

    @inline(.always)
    def try_lock(mut self) -> Bool:
        if not self._locked and self._waiters.is_empty():
            self._locked = True
            return True
        return False

    @inline(.always)
    def try_lock_guard(mut self) -> Optional[LocalMutexGuard]:
        if self.try_lock():
            return Optional(
                LocalMutexGuard(
                    Pointer(to=self).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )
            )
        return None

    @inline(.always)
    def lock(mut self) -> LocalMutexLockSender:
        return LocalMutexLockSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def lock_raw(mut self) -> LocalMutexLockRawSender:
        return LocalMutexLockRawSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def unlock(mut self):
        if case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_WOKEN
            var hdr_ptr = Pointer(to=w[].wake_hdr).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var lw = w[].local_worker
            _dispatch_local_wake(hdr_ptr, lw, Int32(0))
        else:
            self._locked = False


# ===-----------------------------------------------------------------------===#
# Notify & LocalNotify (Permit-Storing Event Notification)
# ===-----------------------------------------------------------------------===#


struct NotifiedOp[R: Receiver](not Movable, OperationState):
    """Pinned zero-alloc `OperationState` for `Notify.notified()`."""

    var _waiter: _SyncWaiterNode
    var _notify: MutPointer[Notify, MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        notify: MutPointer[Notify, MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._notify = notify
        self._waker = waker^
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_ok(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, NoneType())

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if res == Int32(0):
            sp[]._complete_ok(worker)
        else:
            sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        var ntf = sp[]._notify
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if _cancel_locked_waiter(ntf[]._lock, ntf[]._waiters, w_ptr):
            sp[]._complete_stopped(worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var ntf = self_ptr[]._notify
        ntf[]._lock.lock()
        if ntf[]._notified:
            ntf[]._notified = False
            ntf[]._lock.unlock()
            self_ptr[]._complete_ok(worker)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(
            Self._on_wake,
            worker,
            self_ptr[]._waker,
            record_tid=True,
        )
        ntf[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True
        ntf[]._lock.unlock()

        comptime if conforms_to(Self.R, StopTokenProvider):
            _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var ntf = self._notify
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            ntf[]._lock.lock()
            if w_ptr[].state == _WAITER_QUEUED:
                ntf[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
            ntf[]._lock.unlock()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct NotifiedSender(ComposableSender, Deinitable, Send, StopAwareSender):
    """P2300 `Sender` waiting on `Notify` (`Value = NoneType`, `Error = IoError`).
    """

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = NotifiedOp[R]

    var _notify: MutPointer[Notify, MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        notify: MutPointer[Notify, MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker] = None,
    ):
        self._notify = notify
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._notify, self._waker^, receiver^)


struct Notify(Defaultable, Deinitable, not Movable, Sync):
    """Cross-shard single-permit async event notifier (`notify_one` / `notify_all` / `notified`).
    """

    var _lock: _SpinLock
    var _notified: Bool
    var _waiters: _SyncWaiterList

    def __init__(out self):
        self._lock = _SpinLock()
        self._notified = False
        self._waiters = _SyncWaiterList()

    def waiter_count(mut self) -> Int:
        self._lock.lock()
        var c = self._waiters.count
        self._lock.unlock()
        return c

    def try_consume(mut self) -> Bool:
        """Consumes a stored `notify_one()` permit if present without blocking.
        """
        self._lock.lock()
        var had = self._notified
        if had:
            self._notified = False
        self._lock.unlock()
        return had

    @inline(.always)
    def notified(
        mut self, var waker: Optional[ShardWaker] = None
    ) -> NotifiedSender:
        """Returns a P2300 `Sender` completing when notified."""
        return NotifiedSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            waker^,
        )

    def notify_one(mut self):
        """Wakes the oldest waiter in FIFO order, or stores a single permit if none wait.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_WOKEN
            w[].wake_hdr.res = Int32(0)
            to_wake.push_back(w)
        else:
            self._notified = True
        self._lock.unlock()
        _wake_all_detached(to_wake)

    def notify_all(mut self):
        """Wakes all currently queued waiters without storing a permit for future waiters.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        while case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_WOKEN
            w[].wake_hdr.res = Int32(0)
            to_wake.push_back(w)
        self._lock.unlock()
        _wake_all_detached(to_wake)

    @inline(.always)
    def notify_waiters(mut self):
        """Alias for `notify_all()`."""
        self.notify_all()


struct LocalNotifiedOp[R: Receiver](not Movable, OperationState):
    """Zero-atomic pinned `OperationState` for `LocalNotify.notified()`."""

    var _waiter: _SyncWaiterNode
    var _notify: MutPointer[LocalNotify, MutUnsafeUntrackedOrigin]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _stop_marshal: StopMarshalSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        notify: MutPointer[LocalNotify, MutUnsafeUntrackedOrigin],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._notify = notify
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._stop_marshal = StopMarshalSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_ok(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, NoneType())

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _finish_wake(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
    ):
        if res == Int32(0):
            sp[]._complete_ok(worker)
        else:
            sp[]._complete_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._stop_marshal.defer_wake_if_marshaling(res):
                return
            sp[]._stop_slot.unregister_if_registered()
        Self._finish_wake(sp, worker, res)

    @staticmethod
    def _apply_stop_on_owner(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if w_ptr[].state != _WAITER_QUEUED:
            return
        sp[]._notify[]._waiters.remove(w_ptr)
        w_ptr[].state = _WAITER_STOPPED
        sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop_marshaled(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        if case .some(res) = _local_stop_take_deferred[Self.R](
            sp[]._stop_slot, sp[]._stop_marshal
        ):
            Self._finish_wake(sp, worker, res)
            return
        Self._apply_stop_on_owner(sp, worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if _local_stop_route[Self.R](sp[]._stop_marshal):
            Self._apply_stop_on_owner(sp, worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var ntf = self_ptr[]._notify
        if ntf[]._notified:
            ntf[]._notified = False
            self_ptr[]._complete_ok(worker)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(Self._on_wake, worker, None, record_tid=False)
        ntf[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True

        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._stop_slot.stop_possible():
                self_ptr[]._stop_marshal.arm(
                    worker,
                    self_ptr.unsafe_bitcast[NoneType](),
                    Self._on_stop_marshaled,
                )
                _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            if w_ptr[].state == _WAITER_QUEUED:
                self._notify[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct LocalNotifiedSender(ComposableSender, Deinitable, StopAwareSender):
    """Zero-atomic shard-local `LocalNotify` wait `Sender` (`Value = NoneType`).
    """

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = LocalNotifiedOp[R]

    var _notify: MutPointer[LocalNotify, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self, notify: MutPointer[LocalNotify, MutUnsafeUntrackedOrigin]
    ):
        self._notify = notify

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._notify, receiver^)


struct LocalNotify(Defaultable, Deinitable, not Movable):
    """Shard-local zero-atomic event notifier (`!Send`, `!Sync`)."""

    var _notified: Bool
    var _waiters: _SyncWaiterList

    @inline(.always)
    def __init__(out self):
        self._notified = False
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def waiter_count(self) -> Int:
        return self._waiters.count

    @inline(.always)
    def try_consume(mut self) -> Bool:
        if self._notified:
            self._notified = False
            return True
        return False

    @inline(.always)
    def notified(mut self) -> LocalNotifiedSender:
        return LocalNotifiedSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def notify_one(mut self):
        if case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_WOKEN
            var hdr_ptr = Pointer(to=w[].wake_hdr).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var lw = w[].local_worker
            _dispatch_local_wake(hdr_ptr, lw, Int32(0))
        else:
            self._notified = True

    def notify_all(mut self):
        var to_wake = _SyncWaiterList()
        while case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_WOKEN
            w[].wake_hdr.res = Int32(0)
            to_wake.push_back(w)
        _wake_all_local_detached(to_wake)

    @inline(.always)
    def notify_waiters(mut self):
        self.notify_all()


# ===-----------------------------------------------------------------------===#
# Watch[T] & LocalWatch[T] (Latest-Value Channel with Monotonic Version Counter)
# ===-----------------------------------------------------------------------===#


struct WatchChangedOp[T: Copyable & Deinitable, R: Receiver](
    not Movable, OperationState
):
    """Pinned zero-alloc `OperationState` waiting for `Watch[T]` version change.
    """

    var _waiter: _SyncWaiterNode
    var _watch: MutPointer[Watch[Self.T], MutUnsafeUntrackedOrigin]
    var _seen_version: UInt64
    var _waker: Optional[ShardWaker]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        watch: MutPointer[Watch[Self.T], MutUnsafeUntrackedOrigin],
        seen_version: UInt64,
        var waker: Optional[ShardWaker],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._watch = watch
        self._seen_version = seen_version
        self._waker = waker^
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_ver(mut self, mut worker: WorkerHandle, ver: UInt64):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, ver)

    @inline(.always)
    def _complete_error(mut self, mut worker: WorkerHandle, err: IoError):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_error(worker, err)

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if res == Int32(0):
            sp[]._complete_ver(worker, sp[]._waiter.version_out)
        elif res == IoError.STOPPED.code:
            sp[]._complete_stopped(worker)
        else:
            sp[]._complete_error(worker, IoError(res))

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        var wch = sp[]._watch
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if _cancel_locked_waiter(wch[]._lock, wch[]._waiters, w_ptr):
            sp[]._complete_stopped(worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var wch = self_ptr[]._watch
        wch[]._lock.lock()
        var cur_ver = wch[]._version_val
        if cur_ver != self_ptr[]._seen_version:
            wch[]._lock.unlock()
            self_ptr[]._complete_ver(worker, cur_ver)
            return
        if wch[]._closed_val:
            wch[]._lock.unlock()
            self_ptr[]._complete_error(worker, IoError.EOF)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(
            Self._on_wake,
            worker,
            self_ptr[]._waker,
            record_tid=True,
        )
        wch[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True
        wch[]._lock.unlock()

        comptime if conforms_to(Self.R, StopTokenProvider):
            _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var wch = self._watch
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            wch[]._lock.lock()
            if w_ptr[].state == _WAITER_QUEUED:
                wch[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
            wch[]._lock.unlock()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct WatchChangedSender[T: Copyable & Deinitable](
    ComposableSender,
    Deinitable,
    Send where conforms_to(T, Send),
    StopAwareSender,
):
    """P2300 `Sender` completing with the new `UInt64` version when `Watch[T]` changes.
    """

    comptime Value = UInt64
    comptime Error = IoError
    comptime OpState[R: Receiver] = WatchChangedOp[Self.T, R]

    var _watch: MutPointer[Watch[Self.T], MutUnsafeUntrackedOrigin]
    var _seen_version: UInt64
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        watch: MutPointer[Watch[Self.T], MutUnsafeUntrackedOrigin],
        seen_version: UInt64,
        var waker: Optional[ShardWaker] = None,
    ):
        self._watch = watch
        self._seen_version = seen_version
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self._watch, self._seen_version, self._waker^, receiver^
        )


struct WatchReceiver[T: Copyable & Deinitable](
    Copyable,
    Deinitable,
    Movable,
    Send where conforms_to(T, Send),
):
    """Lightweight observer handle tracking `seen_version` for a `Watch[T]`."""

    var _watch: MutPointer[Watch[Self.T], MutUnsafeUntrackedOrigin]
    var _seen_version: UInt64

    @inline(.always)
    def __init__(
        out self,
        watch: MutPointer[Watch[Self.T], MutUnsafeUntrackedOrigin],
        seen_version: UInt64,
    ):
        self._watch = watch
        self._seen_version = seen_version

    @inline(.always)
    def seen_version(self) -> UInt64:
        return self._seen_version

    @inline(.always)
    def has_changed(self) -> Bool:
        return self._watch[].version() != self._seen_version

    @inline(.always)
    def borrow(self) -> Self.T:
        """Returns a snapshot copy of the current value without updating `seen_version`.
        """
        return self._watch[].borrow()

    @inline(.always)
    def borrow_and_update(mut self) -> Self.T:
        """Atomically snapshots the current value and updates `seen_version`."""
        var pair = self._watch[].borrow_with_version()
        self._seen_version = pair[1]
        return pair[0].copy()

    @inline(.always)
    def mark_seen(mut self, version: UInt64):
        self._seen_version = version

    @inline(.always)
    def mark_unchanged(mut self):
        self._seen_version = self._watch[].version()

    @inline(.always)
    def changed(
        self, var waker: Optional[ShardWaker] = None
    ) -> WatchChangedSender[Self.T]:
        """Returns a P2300 `Sender` completing with the new version when updated.
        """
        return WatchChangedSender[Self.T](
            self._watch, self._seen_version, waker^
        )


struct Watch[T: Copyable & Deinitable](
    Deinitable,
    not Movable,
    Sync where conforms_to(T, Send),
):
    """Cross-shard latest-value watch channel with monotonic `UInt64` version counter.
    """

    var _lock: _SpinLock
    var _value: Self.T
    var _version_val: UInt64
    var _version_atomic: Atomic[UInt64]
    var _closed_val: Bool
    var _closed_atomic: Atomic[UInt8]
    var _waiters: _SyncWaiterList

    def __init__(out self, var initial: Self.T):
        self._lock = _SpinLock()
        self._value = initial^
        self._version_val = 0
        self._version_atomic = Atomic[UInt64](UInt64(0))
        self._closed_val = False
        self._closed_atomic = Atomic[UInt8](UInt8(0))
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def version(self) -> UInt64:
        """Returns the current monotonic update version (lock-free load)."""
        return self._version_atomic.load[ordering=.acquire]()

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._closed_atomic.load[ordering=.acquire]() != 0

    @inline(.always)
    def has_changed(self, seen_version: UInt64) -> Bool:
        return self.version() != seen_version

    def borrow(self) -> Self.T:
        """Returns a synchronized snapshot copy of the current value."""
        var self_mut = Pointer(to=self).unsafe_mut_cast[True]()
        self_mut[]._lock.lock()
        var out = self_mut[]._value.copy()
        self_mut[]._lock.unlock()
        return out^

    def borrow_with_version(self) -> Tuple[Self.T, UInt64]:
        """Atomically snapshots `(value, version)` under the watch lock."""
        var self_mut = Pointer(to=self).unsafe_mut_cast[True]()
        self_mut[]._lock.lock()
        var out = self_mut[]._value.copy()
        var ver = self_mut[]._version_val
        self_mut[]._lock.unlock()
        return (out^, ver)

    def with_borrow[R: Movable, F: def(Self.T) -> R](self, f: F) -> R:
        """Zero-copy synchronized read invoking `f(current_value)` under lock.
        """
        var self_mut = Pointer(to=self).unsafe_mut_cast[True]()
        self_mut[]._lock.lock()
        var res = f(self_mut[]._value)
        self_mut[]._lock.unlock()
        return res^

    def send(mut self, var value: Self.T) -> Bool:
        """Publishes a new value, increments `version`, and wakes all `changed()` waiters.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if self._closed_val:
            self._lock.unlock()
            return False
        self._value = value^
        self._version_val += UInt64(1)
        var new_ver = self._version_val
        self._version_atomic.store[ordering=.release](new_ver)
        while case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_WOKEN
            w[].version_out = new_ver
            w[].wake_hdr.res = Int32(0)
            to_wake.push_back(w)
        self._lock.unlock()
        _wake_all_detached(to_wake)
        return True

    def send_replace(mut self, var value: Self.T) -> Self.T:
        """Publishes `value`, increments `version`, wakes all waiters, and returns previous value.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        var prev = self._value.copy()
        if not self._closed_val:
            self._value = value^
            self._version_val += UInt64(1)
            var new_ver = self._version_val
            self._version_atomic.store[ordering=.release](new_ver)
            while case .some(w) = self._waiters.pop_front():
                w[].state = _WAITER_WOKEN
                w[].version_out = new_ver
                w[].wake_hdr.res = Int32(0)
                to_wake.push_back(w)
        self._lock.unlock()
        _wake_all_detached(to_wake)
        return prev^

    @inline(.always)
    def subscribe(mut self) -> WatchReceiver[Self.T]:
        """Creates a `WatchReceiver` initialized to the current version."""
        return WatchReceiver[Self.T](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            self.version(),
        )

    @inline(.always)
    def changed(
        mut self, seen_version: UInt64, var waker: Optional[ShardWaker] = None
    ) -> WatchChangedSender[Self.T]:
        """Returns a P2300 `Sender` completing with the new version once `version() != seen_version`.
        """
        return WatchChangedSender[Self.T](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            seen_version,
            waker^,
        )

    def close(mut self):
        """Closes the watch channel, waking any pending `changed()` waiters with `IoError.EOF`.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if not self._closed_val:
            self._closed_val = True
            self._closed_atomic.store[ordering=.release](UInt8(1))
            while case .some(w) = self._waiters.pop_front():
                w[].state = _WAITER_CLOSED
                w[].wake_hdr.res = IoError.EOF.code
                to_wake.push_back(w)
        self._lock.unlock()
        _wake_all_detached(to_wake)


struct LocalWatchChangedOp[T: Movable & Deinitable, R: Receiver](
    not Movable, OperationState
):
    """Zero-atomic pinned `OperationState` for `LocalWatch[T].changed()`."""

    var _waiter: _SyncWaiterNode
    var _watch: MutPointer[LocalWatch[Self.T], MutUnsafeUntrackedOrigin]
    var _seen_version: UInt64
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _stop_marshal: StopMarshalSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        watch: MutPointer[LocalWatch[Self.T], MutUnsafeUntrackedOrigin],
        seen_version: UInt64,
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._watch = watch
        self._seen_version = seen_version
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._stop_marshal = StopMarshalSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_ver(mut self, mut worker: WorkerHandle, ver: UInt64):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, ver)

    @inline(.always)
    def _complete_error(mut self, mut worker: WorkerHandle, err: IoError):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_error(worker, err)

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _finish_wake(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
    ):
        if res == Int32(0):
            sp[]._complete_ver(worker, sp[]._waiter.version_out)
        elif res == IoError.STOPPED.code:
            sp[]._complete_stopped(worker)
        else:
            sp[]._complete_error(worker, IoError(res))

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._stop_marshal.defer_wake_if_marshaling(res):
                return
            sp[]._stop_slot.unregister_if_registered()
        Self._finish_wake(sp, worker, res)

    @staticmethod
    def _apply_stop_on_owner(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if w_ptr[].state != _WAITER_QUEUED:
            return
        sp[]._watch[]._waiters.remove(w_ptr)
        w_ptr[].state = _WAITER_STOPPED
        sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop_marshaled(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        if case .some(res) = _local_stop_take_deferred[Self.R](
            sp[]._stop_slot, sp[]._stop_marshal
        ):
            Self._finish_wake(sp, worker, res)
            return
        Self._apply_stop_on_owner(sp, worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if _local_stop_route[Self.R](sp[]._stop_marshal):
            Self._apply_stop_on_owner(sp, worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var wch = self_ptr[]._watch
        if wch[]._version != self_ptr[]._seen_version:
            self_ptr[]._complete_ver(worker, wch[]._version)
            return
        if wch[]._closed:
            self_ptr[]._complete_error(worker, IoError.EOF)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(Self._on_wake, worker, None, record_tid=False)
        wch[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True

        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._stop_slot.stop_possible():
                self_ptr[]._stop_marshal.arm(
                    worker,
                    self_ptr.unsafe_bitcast[NoneType](),
                    Self._on_stop_marshaled,
                )
                _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            if w_ptr[].state == _WAITER_QUEUED:
                self._watch[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct LocalWatchChangedSender[T: Movable & Deinitable](
    ComposableSender, Deinitable, StopAwareSender
):
    """Zero-atomic shard-local `LocalWatch[T].changed()` `Sender` (`Value = UInt64`).
    """

    comptime Value = UInt64
    comptime Error = IoError
    comptime OpState[R: Receiver] = LocalWatchChangedOp[Self.T, R]

    var _watch: MutPointer[LocalWatch[Self.T], MutUnsafeUntrackedOrigin]
    var _seen_version: UInt64

    @inline(.always)
    def __init__(
        out self,
        watch: MutPointer[LocalWatch[Self.T], MutUnsafeUntrackedOrigin],
        seen_version: UInt64,
    ):
        self._watch = watch
        self._seen_version = seen_version

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._watch, self._seen_version, receiver^)


struct LocalWatchReceiver[T: Movable & Deinitable](
    Copyable, Deinitable, Movable
):
    """Shard-local zero-atomic observer handle for `LocalWatch[T]` (`!Send`)."""

    var _watch: MutPointer[LocalWatch[Self.T], MutUnsafeUntrackedOrigin]
    var _seen_version: UInt64

    @inline(.always)
    def __init__(
        out self,
        watch: MutPointer[LocalWatch[Self.T], MutUnsafeUntrackedOrigin],
        seen_version: UInt64,
    ):
        self._watch = watch
        self._seen_version = seen_version

    @inline(.always)
    def seen_version(self) -> UInt64:
        return self._seen_version

    @inline(.always)
    def has_changed(self) -> Bool:
        return self._watch[].version() != self._seen_version

    @inline(.always)
    def borrow(self) -> ref[MutUnsafeUntrackedOrigin] Self.T:
        return self._watch[].borrow()

    @inline(.always)
    def borrow_and_update(mut self) -> ref[MutUnsafeUntrackedOrigin] Self.T:
        self._seen_version = self._watch[]._version
        return self._watch[].borrow()

    @inline(.always)
    def mark_seen(mut self, version: UInt64):
        self._seen_version = version

    @inline(.always)
    def changed(self) -> LocalWatchChangedSender[Self.T]:
        return LocalWatchChangedSender[Self.T](self._watch, self._seen_version)


struct LocalWatch[T: Movable & Deinitable](Deinitable, not Movable):
    """Shard-local zero-atomic latest-value watch channel with zero-copy `borrow()`.
    """

    var _value: Self.T
    var _version: UInt64
    var _closed: Bool
    var _waiters: _SyncWaiterList

    @inline(.always)
    def __init__(out self, var initial: Self.T):
        self._value = initial^
        self._version = 0
        self._closed = False
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def version(self) -> UInt64:
        return self._version

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._closed

    @inline(.always)
    def has_changed(self, seen_version: UInt64) -> Bool:
        return self._version != seen_version

    @inline(.always)
    def borrow(ref self) -> ref[self] Self.T:
        """Zero-copy immutable borrow of the latest value."""
        return self._value

    def send(mut self, var value: Self.T) -> Bool:
        if self._closed:
            return False
        self._value = value^
        self._version += UInt64(1)
        var new_ver = self._version
        var to_wake = _SyncWaiterList()
        while case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_WOKEN
            w[].version_out = new_ver
            w[].wake_hdr.res = Int32(0)
            to_wake.push_back(w)
        _wake_all_local_detached(to_wake)
        return True

    @inline(.always)
    def subscribe(mut self) -> LocalWatchReceiver[Self.T]:
        return LocalWatchReceiver[Self.T](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            self._version,
        )

    @inline(.always)
    def changed(
        mut self, seen_version: UInt64
    ) -> LocalWatchChangedSender[Self.T]:
        return LocalWatchChangedSender[Self.T](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            seen_version,
        )

    def close(mut self):
        if self._closed:
            return
        self._closed = True
        var to_wake = _SyncWaiterList()
        while case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_CLOSED
            w[].wake_hdr.res = IoError.EOF.code
            to_wake.push_back(w)
        _wake_all_local_detached(to_wake)


# ===-----------------------------------------------------------------------===#
# BoundedChannel[T] (Cross-Shard, Backpressured MPMC, Close Semantics)
# ===-----------------------------------------------------------------------===#


struct ChannelSendOp[T: Movable & Deinitable, R: Receiver](
    not Movable, OperationState
):
    """Pinned zero-alloc `OperationState` for `BoundedChannel[T].send()`."""

    var _waiter: _SyncWaiterNode
    var _ch: MutPointer[BoundedChannel[Self.T], MutUnsafeUntrackedOrigin]
    var _item: MaybeUninit[Self.T]
    var _waker: Optional[ShardWaker]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_item: Bool
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        ch: MutPointer[BoundedChannel[Self.T], MutUnsafeUntrackedOrigin],
        var item: Self.T,
        var waker: Optional[ShardWaker],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._ch = ch
        self._item = MaybeUninit[Self.T](item^)
        self._waker = waker^
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_item = True
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _drop_unsent_item(mut self):
        if self._has_item:
            self._has_item = False
            self._item.unsafe_ptr().unsafe_deinit_pointee()

    @inline(.always)
    def _complete_ok(mut self, mut worker: WorkerHandle):
        self._has_item = False
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, NoneType())

    @inline(.always)
    def _complete_error(mut self, mut worker: WorkerHandle, err: IoError):
        self._drop_unsent_item()
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_error(worker, err)

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        self._drop_unsent_item()
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if res == Int32(0):
            sp[]._complete_ok(worker)
        elif res == IoError.STOPPED.code:
            sp[]._complete_stopped(worker)
        else:
            sp[]._complete_error(worker, IoError(res))

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        var ch = sp[]._ch
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if _cancel_locked_waiter(ch[]._lock, ch[]._send_waiters, w_ptr):
            sp[]._complete_stopped(worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var ch = self_ptr[]._ch
        var to_wake = _SyncWaiterList()

        ch[]._lock.lock()
        if ch[]._closed_val:
            ch[]._lock.unlock()
            self_ptr[]._complete_error(worker, IoError.PIPE)
            return

        # Direct handoff if a receiver is already parked (ring is empty).
        if case .some(rw) = ch[]._recv_waiters.pop_front():
            var item = self_ptr[]._item.unsafe_ptr().unsafe_take_pointee()
            self_ptr[]._has_item = False
            if case .some(dst_raw) = rw[].payload_ptr:
                dst_raw.unsafe_bitcast[
                    MaybeUninit[Self.T]
                ]()[].unsafe_ptr().unsafe_write(item^)
            rw[].state = _WAITER_WOKEN
            rw[].wake_hdr.res = Int32(0)
            to_wake.push_back(rw)
            ch[]._lock.unlock()
            _wake_all_detached(to_wake)
            self_ptr[]._complete_ok(worker)
            return

        # Buffered fast path if ring has capacity.
        if ch[]._len_val < ch[]._cap:
            var item = self_ptr[]._item.unsafe_ptr().unsafe_take_pointee()
            self_ptr[]._has_item = False
            ch[]._push_ring_locked(item^)
            ch[]._lock.unlock()
            self_ptr[]._complete_ok(worker)
            return

        # Backpressured slow path: park sender waiter with pointer to `_item`.
        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var item_slot = (
            Pointer(to=self_ptr[]._item)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        w_ptr[].arm(
            Self._on_wake,
            worker,
            self_ptr[]._waker,
            payload_ptr=Optional(item_slot),
            record_tid=True,
        )
        ch[]._send_waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True
        ch[]._lock.unlock()

        comptime if conforms_to(Self.R, StopTokenProvider):
            _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var ch = self._ch
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            ch[]._lock.lock()
            if w_ptr[].state == _WAITER_QUEUED:
                ch[]._send_waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
            elif w_ptr[].state == _WAITER_WOKEN:
                # Consumer already moved item out of `_item` under `_lock`.
                self._has_item = False
            ch[]._lock.unlock()
        if self._has_item:
            self._item.unsafe_ptr().unsafe_deinit_pointee()
        self._item^.unsafe_forget()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct ChannelSendSender[T: Movable & Deinitable](
    ComposableSender,
    Deinitable,
    Send where conforms_to(T, Send),
    StopAwareSender,
):
    """P2300 `Sender` sending an item into a `BoundedChannel[T]` (`Value = NoneType`).
    """

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = ChannelSendOp[Self.T, R]

    var _ch: MutPointer[BoundedChannel[Self.T], MutUnsafeUntrackedOrigin]
    var _item: Self.T
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        ch: MutPointer[BoundedChannel[Self.T], MutUnsafeUntrackedOrigin],
        var item: Self.T,
        var waker: Optional[ShardWaker] = None,
    ):
        self._ch = ch
        self._item = item^
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._ch, self._item^, self._waker^, receiver^)


struct ChannelRecvOp[T: Movable & Deinitable, R: Receiver](
    not Movable, OperationState
):
    """Pinned zero-alloc `OperationState` for `BoundedChannel[T].recv()`."""

    var _waiter: _SyncWaiterNode
    var _ch: MutPointer[BoundedChannel[Self.T], MutUnsafeUntrackedOrigin]
    var _slot: MaybeUninit[Self.T]
    var _waker: Optional[ShardWaker]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        ch: MutPointer[BoundedChannel[Self.T], MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._ch = ch
        self._slot = MaybeUninit[Self.T]()
        self._waker = waker^
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_val(mut self, mut worker: WorkerHandle, var val: Self.T):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, val^)

    @inline(.always)
    def _complete_error(mut self, mut worker: WorkerHandle, err: IoError):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_error(worker, err)

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if res == Int32(0):
            var val = sp[]._slot.unsafe_ptr().unsafe_take_pointee()
            sp[]._complete_val(worker, val^)
        elif res == IoError.STOPPED.code:
            sp[]._complete_stopped(worker)
        else:
            sp[]._complete_error(worker, IoError(res))

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        var ch = sp[]._ch
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if _cancel_locked_waiter(ch[]._lock, ch[]._recv_waiters, w_ptr):
            sp[]._complete_stopped(worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var ch = self_ptr[]._ch
        var to_wake = _SyncWaiterList()

        ch[]._lock.lock()
        if ch[]._len_val > 0:
            var val = ch[]._pop_ring_locked()
            # Pull oldest backpressured sender directly into the freed tail slot.
            if case .some(sw) = ch[]._send_waiters.pop_front():
                if case .some(src_raw) = sw[].payload_ptr:
                    var pushed = (
                        src_raw.unsafe_bitcast[MaybeUninit[Self.T]]()[]
                        .unsafe_ptr()
                        .unsafe_take_pointee()
                    )
                    ch[]._push_ring_locked(pushed^)
                sw[].state = _WAITER_WOKEN
                sw[].wake_hdr.res = Int32(0)
                to_wake.push_back(sw)
            ch[]._lock.unlock()
            _wake_all_detached(to_wake)
            self_ptr[]._complete_val(worker, val^)
            return

        if ch[]._closed_val:
            ch[]._lock.unlock()
            self_ptr[]._complete_error(worker, IoError.EOF)
            return

        # Empty and open: park receiver waiter with pointer to `_slot`.
        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var dst_slot = (
            Pointer(to=self_ptr[]._slot)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        w_ptr[].arm(
            Self._on_wake,
            worker,
            self_ptr[]._waker,
            payload_ptr=Optional(dst_slot),
            record_tid=True,
        )
        ch[]._recv_waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True
        ch[]._lock.unlock()

        comptime if conforms_to(Self.R, StopTokenProvider):
            _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var ch = self._ch
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var delivered = False
            ch[]._lock.lock()
            if w_ptr[].state == _WAITER_QUEUED:
                ch[]._recv_waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
            elif w_ptr[].state == _WAITER_WOKEN:
                delivered = True
            ch[]._lock.unlock()
            if delivered:
                self._slot.unsafe_ptr().unsafe_deinit_pointee()
        self._slot^.unsafe_forget()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct ChannelRecvSender[T: Movable & Deinitable](
    ComposableSender,
    Deinitable,
    Send where conforms_to(T, Send),
    StopAwareSender,
):
    """P2300 `Sender` receiving an item from a `BoundedChannel[T]` (`Value = T`).
    """

    comptime Value = Self.T
    comptime Error = IoError
    comptime OpState[R: Receiver] = ChannelRecvOp[Self.T, R]

    var _ch: MutPointer[BoundedChannel[Self.T], MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        ch: MutPointer[BoundedChannel[Self.T], MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker] = None,
    ):
        self._ch = ch
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._ch, self._waker^, receiver^)


struct BoundedChannel[T: Movable & Deinitable](
    Deinitable,
    not Movable,
    Sync where conforms_to(T, Send),
):
    """Cross-shard backpressured MPMC bounded channel (`alloc_spy == 0` after init).

    - `send()` waits when full, completes with `IoError.PIPE` when closed.
    - `recv()` waits when empty, drains buffered items after `close()`, then
      completes with `IoError.EOF`.
    """

    var _lock: _SpinLock
    var _buf: Allocation[MaybeUninit[Self.T]]
    var _cap: Int
    var _head: Int
    var _tail: Int
    var _len_val: Int
    var _len_atomic: Atomic[Int]
    var _closed_val: Bool
    var _closed_atomic: Atomic[UInt8]
    var _send_waiters: _SyncWaiterList
    var _recv_waiters: _SyncWaiterList

    def __init__(out self, capacity: Int):
        var cap = capacity if capacity > 0 else 1
        self._lock = _SpinLock()
        self._buf = alloc(Layout[MaybeUninit[Self.T]](length=cap))
        self._cap = cap
        self._head = 0
        self._tail = 0
        self._len_val = 0
        self._len_atomic = Atomic[Int](0)
        self._closed_val = False
        self._closed_atomic = Atomic[UInt8](UInt8(0))
        self._send_waiters = _SyncWaiterList()
        self._recv_waiters = _SyncWaiterList()

    @inline(.always)
    def capacity(self) -> Int:
        return self._cap

    @inline(.always)
    def len(self) -> Int:
        return self._len_atomic.load[ordering=.acquire]()

    @inline(.always)
    def is_empty(self) -> Bool:
        return self.len() == 0

    @inline(.always)
    def is_full(self) -> Bool:
        return self.len() >= self._cap

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._closed_atomic.load[ordering=.acquire]() != 0

    @inline(.always)
    def _push_ring_locked(mut self, var item: Self.T):
        var slot = self._buf.unsafe_ptr().unsafe_offset(self._tail)
        slot[].unsafe_ptr().unsafe_write(item^)
        var nxt = self._tail + 1
        self._tail = 0 if nxt == self._cap else nxt
        self._len_val += 1
        self._len_atomic.store[ordering=.release](self._len_val)

    @inline(.always)
    def _pop_ring_locked(mut self) -> Self.T:
        var slot = self._buf.unsafe_ptr().unsafe_offset(self._head)
        var val = slot[].unsafe_ptr().unsafe_take_pointee()
        var nxt = self._head + 1
        self._head = 0 if nxt == self._cap else nxt
        self._len_val -= 1
        self._len_atomic.store[ordering=.release](self._len_val)
        return val^

    def try_send_or_return(mut self, var item: Self.T) -> Optional[Self.T]:
        """Non-blocking send; returns `None` on success or `Optional(item^)` if full/closed.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if self._closed_val:
            self._lock.unlock()
            return Optional(item^)

        if case .some(rw) = self._recv_waiters.pop_front():
            if case .some(dst_raw) = rw[].payload_ptr:
                dst_raw.unsafe_bitcast[
                    MaybeUninit[Self.T]
                ]()[].unsafe_ptr().unsafe_write(item^)
            rw[].state = _WAITER_WOKEN
            rw[].wake_hdr.res = Int32(0)
            to_wake.push_back(rw)
            self._lock.unlock()
            _wake_all_detached(to_wake)
            return None

        if self._len_val < self._cap:
            self._push_ring_locked(item^)
            self._lock.unlock()
            return None

        self._lock.unlock()
        return Optional(item^)

    @inline(.always)
    def try_send(mut self, var item: Self.T) -> Bool:
        """Non-blocking send; returns `True` on success, `False` if full or closed.
        """
        return not Bool(self.try_send_or_return(item^))

    def try_recv(mut self) -> Optional[Self.T]:
        """Non-blocking receive; wakes the oldest waiting sender if a slot freed.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if self._len_val == 0:
            self._lock.unlock()
            return None

        var val = self._pop_ring_locked()
        if case .some(sw) = self._send_waiters.pop_front():
            if case .some(src_raw) = sw[].payload_ptr:
                var pushed = (
                    src_raw.unsafe_bitcast[MaybeUninit[Self.T]]()[]
                    .unsafe_ptr()
                    .unsafe_take_pointee()
                )
                self._push_ring_locked(pushed^)
            sw[].state = _WAITER_WOKEN
            sw[].wake_hdr.res = Int32(0)
            to_wake.push_back(sw)
        self._lock.unlock()
        _wake_all_detached(to_wake)
        return Optional(val^)

    @inline(.always)
    def send(
        mut self, var item: Self.T, var waker: Optional[ShardWaker] = None
    ) -> ChannelSendSender[Self.T]:
        """Returns a backpressured P2300 `Sender` enqueueing `item`."""
        return ChannelSendSender[Self.T](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            item^,
            waker^,
        )

    @inline(.always)
    def recv(
        mut self, var waker: Optional[ShardWaker] = None
    ) -> ChannelRecvSender[Self.T]:
        """Returns a P2300 `Sender` dequeuing the next item (or `IoError.EOF` when closed & empty).
        """
        return ChannelRecvSender[Self.T](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            waker^,
        )

    def close(mut self):
        """Closes the channel: wakes waiting senders (`IoError.PIPE`) and waiting receivers (`IoError.EOF`).
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if not self._closed_val:
            self._closed_val = True
            self._closed_atomic.store[ordering=.release](UInt8(1))
            while case .some(sw) = self._send_waiters.pop_front():
                sw[].state = _WAITER_CLOSED
                sw[].wake_hdr.res = IoError.PIPE.code
                to_wake.push_back(sw)
            while case .some(rw) = self._recv_waiters.pop_front():
                rw[].state = _WAITER_CLOSED
                rw[].wake_hdr.res = IoError.EOF.code
                to_wake.push_back(rw)
        self._lock.unlock()
        _wake_all_detached(to_wake)

    def __deinit__(deinit self):
        var ptr = self._buf.unsafe_ptr()
        var idx = self._head
        for _ in range(self._len_val):
            ptr.unsafe_offset(idx)[].unsafe_ptr().unsafe_deinit_pointee()
            idx += 1
            if idx == self._cap:
                idx = 0
        dealloc(self._buf^)


# ===-----------------------------------------------------------------------===#
# LocalBoundedChannel[T] (Shard-Local, Zero Atomics, Backpressured, !Send)
# ===-----------------------------------------------------------------------===#


struct LocalChannelSendOp[T: Movable & Deinitable, R: Receiver](
    not Movable, OperationState
):
    """Zero-atomic pinned `OperationState` for `LocalBoundedChannel[T].send()`.
    """

    var _waiter: _SyncWaiterNode
    var _ch: MutPointer[LocalBoundedChannel[Self.T], MutUnsafeUntrackedOrigin]
    var _item: MaybeUninit[Self.T]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _stop_marshal: StopMarshalSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_item: Bool
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        ch: MutPointer[LocalBoundedChannel[Self.T], MutUnsafeUntrackedOrigin],
        var item: Self.T,
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._ch = ch
        self._item = MaybeUninit[Self.T](item^)
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._stop_marshal = StopMarshalSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_item = True
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _drop_unsent_item(mut self):
        if self._has_item:
            self._has_item = False
            self._item.unsafe_ptr().unsafe_deinit_pointee()

    @inline(.always)
    def _complete_ok(mut self, mut worker: WorkerHandle):
        self._has_item = False
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, NoneType())

    @inline(.always)
    def _complete_error(mut self, mut worker: WorkerHandle, err: IoError):
        self._drop_unsent_item()
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_error(worker, err)

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        self._drop_unsent_item()
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _finish_wake(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
    ):
        if res == Int32(0):
            sp[]._complete_ok(worker)
        elif res == IoError.STOPPED.code:
            sp[]._complete_stopped(worker)
        else:
            sp[]._complete_error(worker, IoError(res))

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._stop_marshal.defer_wake_if_marshaling(res):
                return
            sp[]._stop_slot.unregister_if_registered()
        Self._finish_wake(sp, worker, res)

    @staticmethod
    def _apply_stop_on_owner(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if w_ptr[].state != _WAITER_QUEUED:
            return
        sp[]._ch[]._send_waiters.remove(w_ptr)
        w_ptr[].state = _WAITER_STOPPED
        sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop_marshaled(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        if case .some(res) = _local_stop_take_deferred[Self.R](
            sp[]._stop_slot, sp[]._stop_marshal
        ):
            Self._finish_wake(sp, worker, res)
            return
        Self._apply_stop_on_owner(sp, worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if _local_stop_route[Self.R](sp[]._stop_marshal):
            Self._apply_stop_on_owner(sp, worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var ch = self_ptr[]._ch
        if ch[]._closed:
            self_ptr[]._complete_error(worker, IoError.PIPE)
            return

        if case .some(rw) = ch[]._recv_waiters.pop_front():
            var item = self_ptr[]._item.unsafe_ptr().unsafe_take_pointee()
            self_ptr[]._has_item = False
            if case .some(dst_raw) = rw[].payload_ptr:
                dst_raw.unsafe_bitcast[
                    MaybeUninit[Self.T]
                ]()[].unsafe_ptr().unsafe_write(item^)
            rw[].state = _WAITER_WOKEN
            var hdr_ptr = Pointer(to=rw[].wake_hdr).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var lw = rw[].local_worker
            _dispatch_local_wake(hdr_ptr, lw, Int32(0))
            self_ptr[]._complete_ok(worker)
            return

        if ch[]._len < ch[]._cap:
            var item = self_ptr[]._item.unsafe_ptr().unsafe_take_pointee()
            self_ptr[]._has_item = False
            ch[]._push_ring(item^)
            self_ptr[]._complete_ok(worker)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var item_slot = (
            Pointer(to=self_ptr[]._item)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        w_ptr[].arm(
            Self._on_wake,
            worker,
            None,
            payload_ptr=Optional(item_slot),
            record_tid=False,
        )
        ch[]._send_waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True

        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._stop_slot.stop_possible():
                self_ptr[]._stop_marshal.arm(
                    worker,
                    self_ptr.unsafe_bitcast[NoneType](),
                    Self._on_stop_marshaled,
                )
                _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            if w_ptr[].state == _WAITER_QUEUED:
                self._ch[]._send_waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
            elif w_ptr[].state == _WAITER_WOKEN:
                self._has_item = False
        if self._has_item:
            self._item.unsafe_ptr().unsafe_deinit_pointee()
        self._item^.unsafe_forget()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct LocalChannelSendSender[T: Movable & Deinitable](
    ComposableSender, Deinitable, StopAwareSender
):
    """Zero-atomic shard-local `LocalBoundedChannel[T].send()` `Sender`."""

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = LocalChannelSendOp[Self.T, R]

    var _ch: MutPointer[LocalBoundedChannel[Self.T], MutUnsafeUntrackedOrigin]
    var _item: Self.T

    @inline(.always)
    def __init__(
        out self,
        ch: MutPointer[LocalBoundedChannel[Self.T], MutUnsafeUntrackedOrigin],
        var item: Self.T,
    ):
        self._ch = ch
        self._item = item^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._ch, self._item^, receiver^)


struct LocalChannelRecvOp[T: Movable & Deinitable, R: Receiver](
    not Movable, OperationState
):
    """Zero-atomic pinned `OperationState` for `LocalBoundedChannel[T].recv()`.
    """

    var _waiter: _SyncWaiterNode
    var _ch: MutPointer[LocalBoundedChannel[Self.T], MutUnsafeUntrackedOrigin]
    var _slot: MaybeUninit[Self.T]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _stop_marshal: StopMarshalSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        ch: MutPointer[LocalBoundedChannel[Self.T], MutUnsafeUntrackedOrigin],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._ch = ch
        self._slot = MaybeUninit[Self.T]()
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._stop_marshal = StopMarshalSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_val(mut self, mut worker: WorkerHandle, var val: Self.T):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, val^)

    @inline(.always)
    def _complete_error(mut self, mut worker: WorkerHandle, err: IoError):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_error(worker, err)

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _finish_wake(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
    ):
        if res == Int32(0):
            var val = sp[]._slot.unsafe_ptr().unsafe_take_pointee()
            sp[]._complete_val(worker, val^)
        elif res == IoError.STOPPED.code:
            sp[]._complete_stopped(worker)
        else:
            sp[]._complete_error(worker, IoError(res))

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._stop_marshal.defer_wake_if_marshaling(res):
                return
            sp[]._stop_slot.unregister_if_registered()
        Self._finish_wake(sp, worker, res)

    @staticmethod
    def _apply_stop_on_owner(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if w_ptr[].state != _WAITER_QUEUED:
            return
        sp[]._ch[]._recv_waiters.remove(w_ptr)
        w_ptr[].state = _WAITER_STOPPED
        sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop_marshaled(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        if case .some(res) = _local_stop_take_deferred[Self.R](
            sp[]._stop_slot, sp[]._stop_marshal
        ):
            Self._finish_wake(sp, worker, res)
            return
        Self._apply_stop_on_owner(sp, worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if _local_stop_route[Self.R](sp[]._stop_marshal):
            Self._apply_stop_on_owner(sp, worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var ch = self_ptr[]._ch
        if ch[]._len > 0:
            var val = ch[]._pop_ring()
            if case .some(sw) = ch[]._send_waiters.pop_front():
                if case .some(src_raw) = sw[].payload_ptr:
                    var pushed = (
                        src_raw.unsafe_bitcast[MaybeUninit[Self.T]]()[]
                        .unsafe_ptr()
                        .unsafe_take_pointee()
                    )
                    ch[]._push_ring(pushed^)
                sw[].state = _WAITER_WOKEN
                var hdr_ptr = Pointer(to=sw[].wake_hdr).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var lw = sw[].local_worker
                _dispatch_local_wake(hdr_ptr, lw, Int32(0))
            self_ptr[]._complete_val(worker, val^)
            return

        if ch[]._closed:
            self_ptr[]._complete_error(worker, IoError.EOF)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var dst_slot = (
            Pointer(to=self_ptr[]._slot)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        w_ptr[].arm(
            Self._on_wake,
            worker,
            None,
            payload_ptr=Optional(dst_slot),
            record_tid=False,
        )
        ch[]._recv_waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True

        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._stop_slot.stop_possible():
                self_ptr[]._stop_marshal.arm(
                    worker,
                    self_ptr.unsafe_bitcast[NoneType](),
                    Self._on_stop_marshaled,
                )
                _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            if w_ptr[].state == _WAITER_QUEUED:
                self._ch[]._recv_waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
            elif w_ptr[].state == _WAITER_WOKEN:
                self._slot.unsafe_ptr().unsafe_deinit_pointee()
        self._slot^.unsafe_forget()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct LocalChannelRecvSender[T: Movable & Deinitable](
    ComposableSender, Deinitable, StopAwareSender
):
    """Zero-atomic shard-local `LocalBoundedChannel[T].recv()` `Sender`."""

    comptime Value = Self.T
    comptime Error = IoError
    comptime OpState[R: Receiver] = LocalChannelRecvOp[Self.T, R]

    var _ch: MutPointer[LocalBoundedChannel[Self.T], MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        ch: MutPointer[LocalBoundedChannel[Self.T], MutUnsafeUntrackedOrigin],
    ):
        self._ch = ch

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._ch, receiver^)


struct LocalBoundedChannel[T: Movable & Deinitable](Deinitable, not Movable):
    """Shard-local zero-atomic backpressured bounded channel (`!Send`, `!Sync`).
    """

    var _buf: Allocation[MaybeUninit[Self.T]]
    var _cap: Int
    var _head: Int
    var _tail: Int
    var _len: Int
    var _closed: Bool
    var _send_waiters: _SyncWaiterList
    var _recv_waiters: _SyncWaiterList

    def __init__(out self, capacity: Int):
        var cap = capacity if capacity > 0 else 1
        self._buf = alloc(Layout[MaybeUninit[Self.T]](length=cap))
        self._cap = cap
        self._head = 0
        self._tail = 0
        self._len = 0
        self._closed = False
        self._send_waiters = _SyncWaiterList()
        self._recv_waiters = _SyncWaiterList()

    @inline(.always)
    def capacity(self) -> Int:
        return self._cap

    @inline(.always)
    def len(self) -> Int:
        return self._len

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._len == 0

    @inline(.always)
    def is_full(self) -> Bool:
        return self._len >= self._cap

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._closed

    @inline(.always)
    def _push_ring(mut self, var item: Self.T):
        var slot = self._buf.unsafe_ptr().unsafe_offset(self._tail)
        slot[].unsafe_ptr().unsafe_write(item^)
        var nxt = self._tail + 1
        self._tail = 0 if nxt == self._cap else nxt
        self._len += 1

    @inline(.always)
    def _pop_ring(mut self) -> Self.T:
        var slot = self._buf.unsafe_ptr().unsafe_offset(self._head)
        var val = slot[].unsafe_ptr().unsafe_take_pointee()
        var nxt = self._head + 1
        self._head = 0 if nxt == self._cap else nxt
        self._len -= 1
        return val^

    def try_send_or_return(mut self, var item: Self.T) -> Optional[Self.T]:
        if self._closed:
            return Optional(item^)
        if case .some(rw) = self._recv_waiters.pop_front():
            if case .some(dst_raw) = rw[].payload_ptr:
                dst_raw.unsafe_bitcast[
                    MaybeUninit[Self.T]
                ]()[].unsafe_ptr().unsafe_write(item^)
            rw[].state = _WAITER_WOKEN
            var hdr_ptr = Pointer(to=rw[].wake_hdr).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var lw = rw[].local_worker
            _dispatch_local_wake(hdr_ptr, lw, Int32(0))
            return None
        if self._len < self._cap:
            self._push_ring(item^)
            return None
        return Optional(item^)

    @inline(.always)
    def try_send(mut self, var item: Self.T) -> Bool:
        return not Bool(self.try_send_or_return(item^))

    def try_recv(mut self) -> Optional[Self.T]:
        if self._len == 0:
            return None
        var val = self._pop_ring()
        if case .some(sw) = self._send_waiters.pop_front():
            if case .some(src_raw) = sw[].payload_ptr:
                var pushed = (
                    src_raw.unsafe_bitcast[MaybeUninit[Self.T]]()[]
                    .unsafe_ptr()
                    .unsafe_take_pointee()
                )
                self._push_ring(pushed^)
            sw[].state = _WAITER_WOKEN
            var hdr_ptr = Pointer(to=sw[].wake_hdr).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var lw = sw[].local_worker
            _dispatch_local_wake(hdr_ptr, lw, Int32(0))
        return Optional(val^)

    @inline(.always)
    def send(mut self, var item: Self.T) -> LocalChannelSendSender[Self.T]:
        return LocalChannelSendSender[Self.T](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            item^,
        )

    @inline(.always)
    def recv(mut self) -> LocalChannelRecvSender[Self.T]:
        return LocalChannelRecvSender[Self.T](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    def close(mut self):
        if self._closed:
            return
        self._closed = True
        var to_wake = _SyncWaiterList()
        while case .some(sw) = self._send_waiters.pop_front():
            sw[].state = _WAITER_CLOSED
            sw[].wake_hdr.res = IoError.PIPE.code
            to_wake.push_back(sw)
        while case .some(rw) = self._recv_waiters.pop_front():
            rw[].state = _WAITER_CLOSED
            rw[].wake_hdr.res = IoError.EOF.code
            to_wake.push_back(rw)
        _wake_all_local_detached(to_wake)

    def __deinit__(deinit self):
        var ptr = self._buf.unsafe_ptr()
        var idx = self._head
        for _ in range(self._len):
            ptr.unsafe_offset(idx)[].unsafe_ptr().unsafe_deinit_pointee()
            idx += 1
            if idx == self._cap:
                idx = 0
        dealloc(self._buf^)


# ===-----------------------------------------------------------------------===#
# AsyncRwLock & LocalRwLock (Writer-Fair Reader/Writer Lock, StopToken-Aware)
# ===-----------------------------------------------------------------------===#

comptime _RW_READER: Int = 1
comptime _RW_WRITER: Int = -1


struct AsyncRwReadGuard(Deinitable, Movable, Send):
    """RAII shared-read guard automatically releasing `AsyncRwLock` on drop."""

    var _rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin]
    var _active: Bool

    @inline(.always)
    def __init__(
        out self, rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin]
    ):
        self._rw = rw
        self._active = True

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self._rw = move._rw
        self._active = move._active

    @inline(.always)
    def unlock(deinit self):
        """Explicitly releases the shared read lock."""
        if self._active:
            self._rw[].read_unlock()

    @inline(.always)
    def forget(deinit self):
        """Disarms the guard without unlocking (caller owns `read_unlock()`)."""
        pass

    @inline(.always)
    def __deinit__(deinit self):
        if self._active:
            self._rw[].read_unlock()


struct AsyncRwWriteGuard(Deinitable, Movable, Send):
    """RAII exclusive-write guard automatically releasing `AsyncRwLock` on drop.
    """

    var _rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin]
    var _active: Bool

    @inline(.always)
    def __init__(
        out self, rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin]
    ):
        self._rw = rw
        self._active = True

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self._rw = move._rw
        self._active = move._active

    @inline(.always)
    def unlock(deinit self):
        """Explicitly releases the exclusive write lock."""
        if self._active:
            self._rw[].write_unlock()

    @inline(.always)
    def downgrade(deinit self) -> AsyncRwReadGuard:
        """Atomically downgrades this write lock into a shared read lock.

        Any readers waiting immediately behind this writer (ahead of the next
        queued writer) are woken concurrently.
        """
        self._rw[].downgrade_writer_to_reader()
        return AsyncRwReadGuard(self._rw)

    @inline(.always)
    def forget(deinit self):
        """Disarms the guard without unlocking (caller owns `write_unlock()`).
        """
        pass

    @inline(.always)
    def __deinit__(deinit self):
        if self._active:
            self._rw[].write_unlock()


struct _AsyncRwLockOp[R: Receiver, IS_WRITE: Bool, RETURN_GUARD: Bool](
    not Movable, OperationState
):
    """Pinned zero-alloc `OperationState` for `AsyncRwLock.read`/`write`."""

    var _waiter: _SyncWaiterNode
    var _rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._rw = rw
        self._waker = waker^
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_acquired(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        comptime if Self.RETURN_GUARD:
            comptime if Self.IS_WRITE:
                r^.set_value(worker, AsyncRwWriteGuard(self._rw))
            else:
                r^.set_value(worker, AsyncRwReadGuard(self._rw))
        else:
            r^.set_value(worker, NoneType())

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if res == Int32(0):
            sp[]._complete_acquired(worker)
        else:
            sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        var rw = sp[]._rw
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var to_wake = _SyncWaiterList()

        rw[]._lock.lock()
        var disp_opt = _unlink_stopped_waiter_locked(rw[]._waiters, w_ptr)
        if disp_opt:
            # Removing a blocked writer may unblock readers queued behind it.
            rw[]._drain_waiters_locked(to_wake)
        rw[]._lock.unlock()

        if case .some(disp) = disp_opt:
            _wake_all_detached(to_wake)
            if disp.dispatch():
                sp[]._complete_stopped(worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var rw = self_ptr[]._rw
        rw[]._lock.lock()
        comptime if Self.IS_WRITE:
            if rw[]._state_val == 0 and rw[]._waiters.is_empty():
                rw[]._state_val = -1
                rw[]._state_atomic.store[ordering=.release](-1)
                rw[]._lock.unlock()
                self_ptr[]._complete_acquired(worker)
                return
        else:
            if rw[]._state_val >= 0 and rw[]._waiters.is_empty():
                rw[]._state_val += 1
                rw[]._state_atomic.store[ordering=.release](rw[]._state_val)
                rw[]._lock.unlock()
                self_ptr[]._complete_acquired(worker)
                return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(
            Self._on_wake,
            worker,
            self_ptr[]._waker,
            permits_needed=_RW_WRITER if Self.IS_WRITE else _RW_READER,
            record_tid=True,
        )
        rw[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True
        rw[]._lock.unlock()

        comptime if conforms_to(Self.R, StopTokenProvider):
            _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var rw = self._rw
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var to_wake = _SyncWaiterList()
            rw[]._lock.lock()
            if w_ptr[].state == _WAITER_QUEUED:
                rw[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
                rw[]._drain_waiters_locked(to_wake)
            rw[]._lock.unlock()
            _wake_all_detached(to_wake)
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


comptime RwReadOp[R: Receiver] = _AsyncRwLockOp[R, False, True]
comptime RwReadRawOp[R: Receiver] = _AsyncRwLockOp[R, False, False]
comptime RwWriteOp[R: Receiver] = _AsyncRwLockOp[R, True, True]
comptime RwWriteRawOp[R: Receiver] = _AsyncRwLockOp[R, True, False]


struct RwReadSender(ComposableSender, Deinitable, Send, StopAwareSender):
    """P2300 `Sender` acquiring shared read access (`Value = AsyncRwReadGuard`).
    """

    comptime Value = AsyncRwReadGuard
    comptime Error = IoError
    comptime OpState[R: Receiver] = _AsyncRwLockOp[R, False, True]

    var _rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker] = None,
    ):
        self._rw = rw
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._rw, self._waker^, receiver^)


struct RwReadRawSender(ComposableSender, Deinitable, Send, StopAwareSender):
    """P2300 `Sender` acquiring shared read access (`Value = NoneType`)."""

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _AsyncRwLockOp[R, False, False]

    var _rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker] = None,
    ):
        self._rw = rw
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._rw, self._waker^, receiver^)


struct RwWriteSender(ComposableSender, Deinitable, Send, StopAwareSender):
    """P2300 `Sender` acquiring exclusive write access (`Value = AsyncRwWriteGuard`).
    """

    comptime Value = AsyncRwWriteGuard
    comptime Error = IoError
    comptime OpState[R: Receiver] = _AsyncRwLockOp[R, True, True]

    var _rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker] = None,
    ):
        self._rw = rw
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._rw, self._waker^, receiver^)


struct RwWriteRawSender(ComposableSender, Deinitable, Send, StopAwareSender):
    """P2300 `Sender` acquiring exclusive write access (`Value = NoneType`)."""

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _AsyncRwLockOp[R, True, False]

    var _rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin]
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        rw: MutPointer[AsyncRwLock, MutUnsafeUntrackedOrigin],
        var waker: Optional[ShardWaker] = None,
    ):
        self._rw = rw
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._rw, self._waker^, receiver^)


struct AsyncRwLock(Defaultable, Deinitable, not Movable, Sync):
    """Cross-shard writer-fair async reader/writer lock with intrusive waiter queue.

    Multiple readers run concurrently when no writer is active or queued; queued
    writers block subsequent incoming readers to prevent writer starvation.
    """

    var _lock: _SpinLock
    var _state_val: Int
    var _state_atomic: Atomic[Int]
    var _waiters: _SyncWaiterList

    def __init__(out self):
        self._lock = _SpinLock()
        self._state_val = 0
        self._state_atomic = Atomic[Int](0)
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def is_locked(self) -> Bool:
        return self._state_atomic.load[ordering=.acquire]() != 0

    @inline(.always)
    def is_write_locked(self) -> Bool:
        return self._state_atomic.load[ordering=.acquire]() == -1

    @inline(.always)
    def reader_count(self) -> Int:
        var s = self._state_atomic.load[ordering=.acquire]()
        return s if s > 0 else 0

    def waiter_count(mut self) -> Int:
        self._lock.lock()
        var c = self._waiters.count
        self._lock.unlock()
        return c

    def _drain_waiters_locked(mut self, mut to_wake: _SyncWaiterList):
        while case .some(head) = self._waiters.peek_front():
            if head[].permits_needed == _RW_WRITER:
                if self._state_val != 0:
                    break
                _ = self._waiters.pop_front()
                self._state_val = -1
                head[].state = _WAITER_WOKEN
                head[].wake_hdr.res = Int32(0)
                to_wake.push_back(head)
                break
            else:
                if self._state_val < 0:
                    break
                _ = self._waiters.pop_front()
                self._state_val += 1
                head[].state = _WAITER_WOKEN
                head[].wake_hdr.res = Int32(0)
                to_wake.push_back(head)
        self._state_atomic.store[ordering=.release](self._state_val)

    @inline(.always)
    def try_read_raw(mut self) -> Bool:
        """Non-blocking writer-fair shared read acquisition (pair with `read_unlock()`).
        """
        self._lock.lock()
        if self._state_val >= 0 and self._waiters.is_empty():
            self._state_val += 1
            self._state_atomic.store[ordering=.release](self._state_val)
            self._lock.unlock()
            return True
        self._lock.unlock()
        return False

    @inline(.always)
    def try_read(mut self) -> Optional[AsyncRwReadGuard]:
        """Non-blocking writer-fair read lock returning an RAII `AsyncRwReadGuard`.
        """
        if self.try_read_raw():
            return Optional(
                AsyncRwReadGuard(
                    Pointer(to=self).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )
            )
        return None

    @inline(.always)
    def try_write_raw(mut self) -> Bool:
        """Non-blocking exclusive write acquisition (pair with `write_unlock()`).
        """
        self._lock.lock()
        if self._state_val == 0 and self._waiters.is_empty():
            self._state_val = -1
            self._state_atomic.store[ordering=.release](-1)
            self._lock.unlock()
            return True
        self._lock.unlock()
        return False

    @inline(.always)
    def try_write(mut self) -> Optional[AsyncRwWriteGuard]:
        """Non-blocking exclusive write lock returning an RAII `AsyncRwWriteGuard`.
        """
        if self.try_write_raw():
            return Optional(
                AsyncRwWriteGuard(
                    Pointer(to=self).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )
            )
        return None

    @inline(.always)
    def read(mut self, var waker: Optional[ShardWaker] = None) -> RwReadSender:
        """Returns a P2300 `Sender` completing with an RAII `AsyncRwReadGuard`.
        """
        return RwReadSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            waker^,
        )

    @inline(.always)
    def write(
        mut self, var waker: Optional[ShardWaker] = None
    ) -> RwWriteSender:
        """Returns a P2300 `Sender` completing with an RAII `AsyncRwWriteGuard`.
        """
        return RwWriteSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            waker^,
        )

    @inline(.always)
    def read_raw(
        mut self, var waker: Optional[ShardWaker] = None
    ) -> RwReadRawSender:
        """Returns a P2300 `Sender` (`Value = NoneType`) paired with `read_unlock()`.
        """
        return RwReadRawSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            waker^,
        )

    @inline(.always)
    def write_raw(
        mut self, var waker: Optional[ShardWaker] = None
    ) -> RwWriteRawSender:
        """Returns a P2300 `Sender` (`Value = NoneType`) paired with `write_unlock()`.
        """
        return RwWriteRawSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            waker^,
        )

    def read_unlock(mut self):
        """Releases one shared reader; wakes the oldest waiting writer if count hits 0.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if self._state_val > 0:
            self._state_val -= 1
            if self._state_val == 0:
                self._drain_waiters_locked(to_wake)
            else:
                self._state_atomic.store[ordering=.release](self._state_val)
        self._lock.unlock()
        _wake_all_detached(to_wake)

    def write_unlock(mut self):
        """Releases the exclusive writer and wakes eligible queued waiters in FIFO order.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if self._state_val == -1:
            self._state_val = 0
            self._drain_waiters_locked(to_wake)
        self._lock.unlock()
        _wake_all_detached(to_wake)

    def downgrade_writer_to_reader(mut self):
        """Converts the active write lock into a single shared read lock."""
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if self._state_val == -1:
            self._state_val = 1
            self._drain_waiters_locked(to_wake)
        self._lock.unlock()
        _wake_all_detached(to_wake)


# ===-----------------------------------------------------------------------===#
# LocalRwLock (Shard-Local, Zero Atomics, Writer-Fair, !Send)
# ===-----------------------------------------------------------------------===#


struct LocalRwReadGuard(Deinitable, Movable):
    """RAII shared-read guard for shard-local `LocalRwLock` (explicitly `!Send`).
    """

    var _rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]
    var _active: Bool

    @inline(.always)
    def __init__(
        out self, rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]
    ):
        self._rw = rw
        self._active = True

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self._rw = move._rw
        self._active = move._active

    @inline(.always)
    def unlock(deinit self):
        if self._active:
            self._rw[].read_unlock()

    @inline(.always)
    def forget(deinit self):
        pass

    @inline(.always)
    def __deinit__(deinit self):
        if self._active:
            self._rw[].read_unlock()


struct LocalRwWriteGuard(Deinitable, Movable):
    """RAII exclusive-write guard for shard-local `LocalRwLock` (explicitly `!Send`).
    """

    var _rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]
    var _active: Bool

    @inline(.always)
    def __init__(
        out self, rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]
    ):
        self._rw = rw
        self._active = True

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self._rw = move._rw
        self._active = move._active

    @inline(.always)
    def unlock(deinit self):
        if self._active:
            self._rw[].write_unlock()

    @inline(.always)
    def downgrade(deinit self) -> LocalRwReadGuard:
        self._rw[].downgrade_writer_to_reader()
        return LocalRwReadGuard(self._rw)

    @inline(.always)
    def forget(deinit self):
        pass

    @inline(.always)
    def __deinit__(deinit self):
        if self._active:
            self._rw[].write_unlock()


struct _LocalRwLockOp[R: Receiver, IS_WRITE: Bool, RETURN_GUARD: Bool](
    not Movable, OperationState
):
    """Zero-atomic pinned `OperationState` for `LocalRwLock`."""

    var _waiter: _SyncWaiterNode
    var _rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _stop_marshal: StopMarshalSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._rw = rw
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._stop_marshal = StopMarshalSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_acquired(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        comptime if Self.RETURN_GUARD:
            comptime if Self.IS_WRITE:
                r^.set_value(worker, LocalRwWriteGuard(self._rw))
            else:
                r^.set_value(worker, LocalRwReadGuard(self._rw))
        else:
            r^.set_value(worker, NoneType())

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _finish_wake(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
    ):
        if res == Int32(0):
            sp[]._complete_acquired(worker)
        else:
            sp[]._complete_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._stop_marshal.defer_wake_if_marshaling(res):
                return
            sp[]._stop_slot.unregister_if_registered()
        Self._finish_wake(sp, worker, res)

    @staticmethod
    def _apply_stop_on_owner(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if w_ptr[].state != _WAITER_QUEUED:
            return
        var rw = sp[]._rw
        rw[]._waiters.remove(w_ptr)
        w_ptr[].state = _WAITER_STOPPED
        var to_wake = _SyncWaiterList()
        rw[]._drain_waiters(to_wake)
        _wake_all_local_detached(to_wake)
        sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop_marshaled(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        if case .some(res) = _local_stop_take_deferred[Self.R](
            sp[]._stop_slot, sp[]._stop_marshal
        ):
            Self._finish_wake(sp, worker, res)
            return
        Self._apply_stop_on_owner(sp, worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if _local_stop_route[Self.R](sp[]._stop_marshal):
            Self._apply_stop_on_owner(sp, worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var rw = self_ptr[]._rw
        comptime if Self.IS_WRITE:
            if rw[]._state == 0 and rw[]._waiters.is_empty():
                rw[]._state = -1
                self_ptr[]._complete_acquired(worker)
                return
        else:
            if rw[]._state >= 0 and rw[]._waiters.is_empty():
                rw[]._state += 1
                self_ptr[]._complete_acquired(worker)
                return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(
            Self._on_wake,
            worker,
            None,
            permits_needed=_RW_WRITER if Self.IS_WRITE else _RW_READER,
            record_tid=False,
        )
        rw[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True

        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._stop_slot.stop_possible():
                self_ptr[]._stop_marshal.arm(
                    worker,
                    self_ptr.unsafe_bitcast[NoneType](),
                    Self._on_stop_marshaled,
                )
                _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            if w_ptr[].state == _WAITER_QUEUED:
                var rw = self._rw
                rw[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
                var to_wake = _SyncWaiterList()
                rw[]._drain_waiters(to_wake)
                _wake_all_local_detached(to_wake)
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


comptime LocalRwReadOp[R: Receiver] = _LocalRwLockOp[R, False, True]
comptime LocalRwReadRawOp[R: Receiver] = _LocalRwLockOp[R, False, False]
comptime LocalRwWriteOp[R: Receiver] = _LocalRwLockOp[R, True, True]
comptime LocalRwWriteRawOp[R: Receiver] = _LocalRwLockOp[R, True, False]


struct LocalRwReadSender(ComposableSender, Deinitable, StopAwareSender):
    """Zero-atomic shard-local `LocalRwLock.read()` `Sender`."""

    comptime Value = LocalRwReadGuard
    comptime Error = IoError
    comptime OpState[R: Receiver] = _LocalRwLockOp[R, False, True]

    var _rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self, rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]
    ):
        self._rw = rw

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._rw, receiver^)


struct LocalRwReadRawSender(ComposableSender, Deinitable, StopAwareSender):
    """Zero-atomic shard-local `LocalRwLock.read_raw()` `Sender`."""

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _LocalRwLockOp[R, False, False]

    var _rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self, rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]
    ):
        self._rw = rw

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._rw, receiver^)


struct LocalRwWriteSender(ComposableSender, Deinitable, StopAwareSender):
    """Zero-atomic shard-local `LocalRwLock.write()` `Sender`."""

    comptime Value = LocalRwWriteGuard
    comptime Error = IoError
    comptime OpState[R: Receiver] = _LocalRwLockOp[R, True, True]

    var _rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self, rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]
    ):
        self._rw = rw

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._rw, receiver^)


struct LocalRwWriteRawSender(ComposableSender, Deinitable, StopAwareSender):
    """Zero-atomic shard-local `LocalRwLock.write_raw()` `Sender`."""

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = _LocalRwLockOp[R, True, False]

    var _rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self, rw: MutPointer[LocalRwLock, MutUnsafeUntrackedOrigin]
    ):
        self._rw = rw

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._rw, receiver^)


struct LocalRwLock(Defaultable, Deinitable, not Movable):
    """Shard-local zero-atomic writer-fair reader/writer lock (`!Send`, `!Sync`).
    """

    var _state: Int
    var _waiters: _SyncWaiterList

    @inline(.always)
    def __init__(out self):
        self._state = 0
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def is_locked(self) -> Bool:
        return self._state != 0

    @inline(.always)
    def is_write_locked(self) -> Bool:
        return self._state == -1

    @inline(.always)
    def reader_count(self) -> Int:
        return self._state if self._state > 0 else 0

    @inline(.always)
    def waiter_count(self) -> Int:
        return self._waiters.count

    @inline(.always)
    def _drain_waiters(mut self, mut to_wake: _SyncWaiterList):
        while case .some(head) = self._waiters.peek_front():
            if head[].permits_needed == _RW_WRITER:
                if self._state != 0:
                    break
                _ = self._waiters.pop_front()
                self._state = -1
                head[].state = _WAITER_WOKEN
                head[].wake_hdr.res = Int32(0)
                to_wake.push_back(head)
                break
            else:
                if self._state < 0:
                    break
                _ = self._waiters.pop_front()
                self._state += 1
                head[].state = _WAITER_WOKEN
                head[].wake_hdr.res = Int32(0)
                to_wake.push_back(head)

    @inline(.always)
    def try_read_raw(mut self) -> Bool:
        if self._state >= 0 and self._waiters.is_empty():
            self._state += 1
            return True
        return False

    @inline(.always)
    def try_read(mut self) -> Optional[LocalRwReadGuard]:
        if self.try_read_raw():
            return Optional(
                LocalRwReadGuard(
                    Pointer(to=self).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )
            )
        return None

    @inline(.always)
    def try_write_raw(mut self) -> Bool:
        if self._state == 0 and self._waiters.is_empty():
            self._state = -1
            return True
        return False

    @inline(.always)
    def try_write(mut self) -> Optional[LocalRwWriteGuard]:
        if self.try_write_raw():
            return Optional(
                LocalRwWriteGuard(
                    Pointer(to=self).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )
            )
        return None

    @inline(.always)
    def read(mut self) -> LocalRwReadSender:
        return LocalRwReadSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def write(mut self) -> LocalRwWriteSender:
        return LocalRwWriteSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def read_raw(mut self) -> LocalRwReadRawSender:
        return LocalRwReadRawSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def write_raw(mut self) -> LocalRwWriteRawSender:
        return LocalRwWriteRawSender(
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def read_unlock(mut self):
        if self._state > 0:
            self._state -= 1
            if self._state == 0 and not self._waiters.is_empty():
                var to_wake = _SyncWaiterList()
                self._drain_waiters(to_wake)
                _wake_all_local_detached(to_wake)

    @inline(.always)
    def write_unlock(mut self):
        if self._state == -1:
            self._state = 0
            if not self._waiters.is_empty():
                var to_wake = _SyncWaiterList()
                self._drain_waiters(to_wake)
                _wake_all_local_detached(to_wake)

    @inline(.always)
    def downgrade_writer_to_reader(mut self):
        if self._state == -1:
            self._state = 1
            if not self._waiters.is_empty():
                var to_wake = _SyncWaiterList()
                self._drain_waiters(to_wake)
                _wake_all_local_detached(to_wake)


# ===-----------------------------------------------------------------------===#
# Broadcast[T, CAP] & LocalBroadcast[T, CAP] (Bounded 1->N Pub-Sub Fan-Out)
# ===-----------------------------------------------------------------------===#


union BroadcastRecvResult[T: Copyable & Deinitable](
    Copyable,
    Deinitable,
    Equatable where conforms_to(T, Equatable),
    Movable,
    Send where conforms_to(T, Send),
    Writable where conforms_to(T, Writable),
):
    """Outcome of receiving from a `Broadcast` or `LocalBroadcast` subscriber.
    """

    case value(Self.T)
    case lagged(Int)
    case closed()

    @inline(.always)
    def is_value(self) -> Bool:
        match self:
            case .value(_):
                return True
            case _:
                return False

    @inline(.always)
    def is_lagged(self) -> Bool:
        match self:
            case .lagged(_):
                return True
            case _:
                return False

    @inline(.always)
    def is_closed(self) -> Bool:
        match self:
            case .closed():
                return True
            case _:
                return False

    @inline(.always)
    def lagged_count(self) -> Int:
        match self:
            case .lagged(n):
                return n
            case _:
                return 0

    @inline(.always)
    def take_value(deinit self) -> Self.T:
        match self:
            case .value(ref v):
                var out = (
                    Pointer(to=v).unsafe_mut_cast[True]().unsafe_take_pointee()
                )
                forget_deinit(self^)
                return out^
            case .lagged(_):
                abort(t"BroadcastRecvResult.take_value() called on .lagged")
            case .closed():
                abort(t"BroadcastRecvResult.take_value() called on .closed")

    @inline(.always)
    def into_optional(deinit self) -> Optional[Self.T]:
        match self:
            case .value(ref v):
                var out = (
                    Pointer(to=v).unsafe_mut_cast[True]().unsafe_take_pointee()
                )
                forget_deinit(self^)
                return Optional(out^)
            case .lagged(_):
                return None
            case .closed():
                return None


struct BroadcastRecvOp[
    T: Copyable & Deinitable,
    CAP: Int,
    rx_origin: MutOrigin,
    R: Receiver,
](not Movable, OperationState):
    """Pinned zero-alloc `OperationState` for `BroadcastReceiver.recv()`."""

    var _waiter: _SyncWaiterNode
    var _bcast: MutPointer[
        Broadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
    ]
    var _rx: MutPointer[BroadcastReceiver[Self.T, Self.CAP], Self.rx_origin]
    var _waker: Optional[ShardWaker]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        bcast: MutPointer[
            Broadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
        ],
        rx: MutPointer[BroadcastReceiver[Self.T, Self.CAP], Self.rx_origin],
        var waker: Optional[ShardWaker],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._bcast = bcast
        self._rx = rx
        self._waker = waker^
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_res(
        mut self, mut worker: WorkerHandle, var res: BroadcastRecvResult[Self.T]
    ):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, res^)

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if res == IoError.STOPPED.code:
            sp[]._complete_stopped(worker)
            return

        var bcast = sp[]._bcast
        var rx = sp[]._rx
        bcast[]._lock.lock()
        var tail = bcast[]._tail_seq
        var oldest = tail - UInt64(Self.CAP) if tail > UInt64(
            Self.CAP
        ) else UInt64(0)
        var cur = rx[]._next_seq
        if cur < oldest:
            var skipped = Int(oldest - cur)
            rx[]._next_seq = oldest
            bcast[]._lock.unlock()
            sp[]._complete_res(
                worker, BroadcastRecvResult[Self.T].lagged(skipped)
            )
            return
        if cur < tail:
            var idx = Int(cur % UInt64(Self.CAP))
            var val = (
                bcast[]
                ._slots.unsafe_ptr()
                .unsafe_offset(idx)[]
                .unsafe_ptr()[]
                .copy()
            )
            rx[]._next_seq = cur + UInt64(1)
            bcast[]._lock.unlock()
            sp[]._complete_res(worker, BroadcastRecvResult[Self.T].value(val^))
            return
        if bcast[]._closed_val:
            bcast[]._lock.unlock()
            sp[]._complete_res(worker, BroadcastRecvResult[Self.T].closed())
            return

        # Caught up (e.g., concurrent try_recv) and still open: re-park.
        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(sp[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    bcast[]._lock.unlock()
                    sp[]._complete_stopped(worker)
                    return
                sp[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    sp.unsafe_bitcast[NoneType](),
                )
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(
            Self._on_wake,
            worker,
            sp[]._waker,
            record_tid=True,
        )
        bcast[]._waiters.push_back(w_ptr)
        sp[]._enqueued = True
        bcast[]._lock.unlock()

        comptime if conforms_to(Self.R, StopTokenProvider):
            _ = sp[]._stop_slot.register(worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        var bcast = sp[]._bcast
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if _cancel_locked_waiter(bcast[]._lock, bcast[]._waiters, w_ptr):
            sp[]._complete_stopped(worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var bcast = self_ptr[]._bcast
        var rx = self_ptr[]._rx
        bcast[]._lock.lock()
        var tail = bcast[]._tail_seq
        var oldest = tail - UInt64(Self.CAP) if tail > UInt64(
            Self.CAP
        ) else UInt64(0)
        var cur = rx[]._next_seq
        if cur < oldest:
            var skipped = Int(oldest - cur)
            rx[]._next_seq = oldest
            bcast[]._lock.unlock()
            self_ptr[]._complete_res(
                worker, BroadcastRecvResult[Self.T].lagged(skipped)
            )
            return
        if cur < tail:
            var idx = Int(cur % UInt64(Self.CAP))
            var val = (
                bcast[]
                ._slots.unsafe_ptr()
                .unsafe_offset(idx)[]
                .unsafe_ptr()[]
                .copy()
            )
            rx[]._next_seq = cur + UInt64(1)
            bcast[]._lock.unlock()
            self_ptr[]._complete_res(
                worker, BroadcastRecvResult[Self.T].value(val^)
            )
            return
        if bcast[]._closed_val:
            bcast[]._lock.unlock()
            self_ptr[]._complete_res(
                worker, BroadcastRecvResult[Self.T].closed()
            )
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(
            Self._on_wake,
            worker,
            self_ptr[]._waker,
            record_tid=True,
        )
        bcast[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True
        bcast[]._lock.unlock()

        comptime if conforms_to(Self.R, StopTokenProvider):
            _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var bcast = self._bcast
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            bcast[]._lock.lock()
            if w_ptr[].state == _WAITER_QUEUED:
                bcast[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
            bcast[]._lock.unlock()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct BroadcastRecvSender[
    T: Copyable & Deinitable,
    CAP: Int = 64,
    rx_origin: MutOrigin = MutUnsafeUntrackedOrigin,
](
    ComposableSender,
    Deinitable,
    Send where conforms_to(T, Send),
    StopAwareSender,
):
    """P2300 `Sender` receiving the next `BroadcastRecvResult[T]` for a subscriber.
    """

    comptime Value = BroadcastRecvResult[Self.T]
    comptime Error = IoError
    comptime OpState[R: Receiver] = BroadcastRecvOp[
        Self.T, Self.CAP, Self.rx_origin, R
    ]

    var _bcast: MutPointer[
        Broadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
    ]
    var _rx: MutPointer[BroadcastReceiver[Self.T, Self.CAP], Self.rx_origin]
    var _waker: Optional[ShardWaker]

    @inline(.always)
    def __init__(
        out self,
        bcast: MutPointer[
            Broadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
        ],
        rx: MutPointer[BroadcastReceiver[Self.T, Self.CAP], Self.rx_origin],
        var waker: Optional[ShardWaker] = None,
    ):
        self._bcast = bcast
        self._rx = rx
        self._waker = waker^

    @inline(.always)
    def with_waker(var self, waker: ShardWaker) -> Self:
        self._waker = Optional(waker.copy())
        return self^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._bcast, self._rx, self._waker^, receiver^)


struct BroadcastReceiver[T: Copyable & Deinitable, CAP: Int = 64](
    Copyable,
    Deinitable,
    Movable,
    Send where conforms_to(T, Send),
):
    """Subscriber handle with independent monotonic read cursor for `Broadcast[T, CAP]`.
    """

    var _bcast: MutPointer[
        Broadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
    ]
    var _next_seq: UInt64

    @inline(.always)
    def __init__(
        out self,
        bcast: MutPointer[
            Broadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
        ],
        next_seq: UInt64,
    ):
        self._bcast = bcast
        self._next_seq = next_seq

    @inline(.always)
    def next_seq(self) -> UInt64:
        return self._next_seq

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._bcast[].is_closed()

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._next_seq >= self._bcast[].tail_seq()

    @inline(.always)
    def len(self) -> Int:
        var tail = self._bcast[].tail_seq()
        if self._next_seq >= tail:
            return 0
        var oldest = tail - UInt64(Self.CAP) if tail > UInt64(
            Self.CAP
        ) else UInt64(0)
        var start = oldest if self._next_seq < oldest else self._next_seq
        return Int(tail - start)

    @inline(.always)
    def resubscribe(self) -> Self:
        """Returns a new subscriber initialized to the current tail sequence."""
        return self._bcast[].subscribe()

    @inline(.always)
    def try_recv(mut self) -> Optional[BroadcastRecvResult[Self.T]]:
        """Non-blocking receive: returns `None` if caught up & open, else `.value`, `.lagged`, or `.closed`.
        """
        return self._bcast[]._try_recv_cursor(self._next_seq)

    @inline(.always)
    def recv(
        mut self, var waker: Optional[ShardWaker] = None
    ) -> BroadcastRecvSender[Self.T, Self.CAP, origin_of(self)]:
        """Returns a P2300 `Sender` completing with `BroadcastRecvResult[T]`."""
        return BroadcastRecvSender[Self.T, Self.CAP, origin_of(self)](
            self._bcast,
            Pointer(to=self),
            waker^,
        )


struct Broadcast[T: Copyable & Deinitable, CAP: Int = 64](
    Defaultable,
    Deinitable,
    not Movable,
    Sync where conforms_to(T, Send),
):
    """Cross-shard bounded 1->N pub-sub fan-out ring channel (`alloc_spy == 0`).

    Each `BroadcastReceiver` tracks an independent monotonic sequence cursor.
    Slow subscribers whose cursor falls behind the ring window receive
    `BroadcastRecvResult.lagged(skipped)` and automatically recover to `oldest_seq`.
    """

    var _lock: _SpinLock
    var _slots: Array[MaybeUninit[Self.T], Self.CAP]
    var _tail_seq: UInt64
    var _tail_seq_atomic: Atomic[UInt64]
    var _closed_val: Bool
    var _closed_atomic: Atomic[UInt8]
    var _waiters: _SyncWaiterList

    def __init__(out self):
        comptime assert Self.CAP >= 1, "Broadcast CAP must be >= 1"
        self._lock = _SpinLock()
        self._slots = Array[MaybeUninit[Self.T], Self.CAP](uninitialized=True)
        self._tail_seq = 0
        self._tail_seq_atomic = Atomic[UInt64](UInt64(0))
        self._closed_val = False
        self._closed_atomic = Atomic[UInt8](UInt8(0))
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def capacity(self) -> Int:
        return Self.CAP

    @inline(.always)
    def tail_seq(self) -> UInt64:
        return self._tail_seq_atomic.load[ordering=.acquire]()

    @inline(.always)
    def oldest_seq(self) -> UInt64:
        var tail = self.tail_seq()
        return tail - UInt64(Self.CAP) if tail > UInt64(Self.CAP) else UInt64(0)

    @inline(.always)
    def len(self) -> Int:
        var tail = self.tail_seq()
        return Int(tail) if tail < UInt64(Self.CAP) else Self.CAP

    @inline(.always)
    def is_empty(self) -> Bool:
        return self.tail_seq() == 0

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._closed_atomic.load[ordering=.acquire]() != 0

    def waiter_count(mut self) -> Int:
        self._lock.lock()
        var c = self._waiters.count
        self._lock.unlock()
        return c

    @inline(.always)
    def subscribe(mut self) -> BroadcastReceiver[Self.T, Self.CAP]:
        """Creates a subscriber starting at the current tail sequence."""
        self._lock.lock()
        var tail = self._tail_seq
        self._lock.unlock()
        return BroadcastReceiver[Self.T, Self.CAP](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            tail,
        )

    @inline(.always)
    def subscribe_from_earliest(
        mut self,
    ) -> BroadcastReceiver[Self.T, Self.CAP]:
        """Creates a subscriber starting at the earliest retained item in the ring.
        """
        self._lock.lock()
        var tail = self._tail_seq
        var oldest = tail - UInt64(Self.CAP) if tail > UInt64(
            Self.CAP
        ) else UInt64(0)
        self._lock.unlock()
        return BroadcastReceiver[Self.T, Self.CAP](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            oldest,
        )

    def _try_recv_cursor(
        mut self, mut cursor: UInt64
    ) -> Optional[BroadcastRecvResult[Self.T]]:
        self._lock.lock()
        var tail = self._tail_seq
        var oldest = tail - UInt64(Self.CAP) if tail > UInt64(
            Self.CAP
        ) else UInt64(0)
        if cursor < oldest:
            var skipped = Int(oldest - cursor)
            cursor = oldest
            self._lock.unlock()
            return Optional(BroadcastRecvResult[Self.T].lagged(skipped))
        if cursor < tail:
            var idx = Int(cursor % UInt64(Self.CAP))
            var val = (
                self._slots.unsafe_ptr()
                .unsafe_offset(idx)[]
                .unsafe_ptr()[]
                .copy()
            )
            cursor += UInt64(1)
            self._lock.unlock()
            return Optional(BroadcastRecvResult[Self.T].value(val^))
        if self._closed_val:
            self._lock.unlock()
            return Optional(BroadcastRecvResult[Self.T].closed())
        self._lock.unlock()
        return None

    def send(mut self, var value: Self.T) -> Bool:
        """Publishes `value` to the ring, overwriting the oldest slot if full, and wakes all waiters.
        """
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if self._closed_val:
            self._lock.unlock()
            return False
        var seq = self._tail_seq
        var idx = Int(seq % UInt64(Self.CAP))
        var slot = self._slots.unsafe_ptr().unsafe_offset(idx)
        if seq >= UInt64(Self.CAP):
            slot[].unsafe_ptr().unsafe_deinit_pointee()
        slot[].unsafe_ptr().unsafe_write(value^)
        self._tail_seq = seq + UInt64(1)
        self._tail_seq_atomic.store[ordering=.release](self._tail_seq)
        while case .some(w) = self._waiters.pop_front():
            w[].state = _WAITER_WOKEN
            w[].wake_hdr.res = Int32(0)
            to_wake.push_back(w)
        self._lock.unlock()
        _wake_all_detached(to_wake)
        return True

    def close(mut self):
        """Closes the broadcast channel and wakes parked subscribers."""
        var to_wake = _SyncWaiterList()
        self._lock.lock()
        if not self._closed_val:
            self._closed_val = True
            self._closed_atomic.store[ordering=.release](UInt8(1))
            while case .some(w) = self._waiters.pop_front():
                w[].state = _WAITER_CLOSED
                w[].wake_hdr.res = IoError.EOF.code
                to_wake.push_back(w)
        self._lock.unlock()
        _wake_all_detached(to_wake)

    def __deinit__(deinit self):
        var count = (
            Int(self._tail_seq) if self._tail_seq
            < UInt64(Self.CAP) else Self.CAP
        )
        var ptr = self._slots.unsafe_ptr()
        for i in range(count):
            ptr.unsafe_offset(i)[].unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._slots^)


# ===-----------------------------------------------------------------------===#
# LocalBroadcast[T, CAP] (Shard-Local, Zero Atomics, 1->N Fan-Out, !Send)
# ===-----------------------------------------------------------------------===#


struct LocalBroadcastRecvOp[
    T: Copyable & Deinitable,
    CAP: Int,
    rx_origin: MutOrigin,
    R: Receiver,
](not Movable, OperationState):
    """Zero-atomic pinned `OperationState` for `LocalBroadcastReceiver.recv()`.
    """

    var _waiter: _SyncWaiterNode
    var _bcast: MutPointer[
        LocalBroadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
    ]
    var _rx: MutPointer[
        LocalBroadcastReceiver[Self.T, Self.CAP], Self.rx_origin
    ]
    var _recv: MaybeUninit[Self.R]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _stop_marshal: StopMarshalSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _enqueued: Bool

    @inline(.always)
    def __init__(
        out self,
        bcast: MutPointer[
            LocalBroadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
        ],
        rx: MutPointer[
            LocalBroadcastReceiver[Self.T, Self.CAP], Self.rx_origin
        ],
        var recv: Self.R,
    ):
        self._waiter = _SyncWaiterNode()
        self._bcast = bcast
        self._rx = rx
        self._recv = MaybeUninit[Self.R](recv^)
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._stop_marshal = StopMarshalSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._enqueued = False

    @inline(.always)
    def _complete_res(
        mut self, mut worker: WorkerHandle, var res: BroadcastRecvResult[Self.T]
    ):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, res^)

    @inline(.always)
    def _complete_stopped(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    def _on_wake(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._stop_marshal.defer_wake_if_marshaling(res):
                return
            sp[]._stop_slot.unregister_if_registered()
        if res == IoError.STOPPED.code:
            sp[]._complete_stopped(worker)
            return

        var bcast = sp[]._bcast
        var rx = sp[]._rx
        var res_opt = bcast[]._try_recv_cursor(rx[]._next_seq)
        if res_opt:
            var res_val = res_opt.unsafe_take()
            sp[]._complete_res(worker, res_val^)
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(sp[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    sp[]._complete_stopped(worker)
                    return
                sp[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    sp.unsafe_bitcast[NoneType](),
                )
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(Self._on_wake, worker, None, record_tid=False)
        bcast[]._waiters.push_back(w_ptr)
        sp[]._enqueued = True

        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._stop_slot.stop_possible():
                sp[]._stop_marshal.arm(
                    worker,
                    sp.unsafe_bitcast[NoneType](),
                    Self._on_stop_marshaled,
                )
                _ = sp[]._stop_slot.register(worker)

    @staticmethod
    def _apply_stop_on_owner(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        var w_ptr = Pointer(to=sp[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if w_ptr[].state != _WAITER_QUEUED:
            return
        sp[]._bcast[]._waiters.remove(w_ptr)
        w_ptr[].state = _WAITER_STOPPED
        sp[]._complete_stopped(worker)

    @staticmethod
    def _on_stop_marshaled(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        if case .some(res) = _local_stop_take_deferred[Self.R](
            sp[]._stop_slot, sp[]._stop_marshal
        ):
            if res != IoError.STOPPED.code:
                var res_opt = (
                    sp[]._bcast[]._try_recv_cursor(sp[]._rx[]._next_seq)
                )
                if res_opt:
                    var res_val = res_opt.unsafe_take()
                    sp[]._complete_res(worker, res_val^)
                    return
            sp[]._complete_stopped(worker)
            return
        Self._apply_stop_on_owner(sp, worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if _local_stop_route[Self.R](sp[]._stop_marshal):
            Self._apply_stop_on_owner(sp, worker)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if not self_ptr[]._has_recv:
            return

        comptime if conforms_to(Self.R, StopTokenProvider):
            var tok = _extract_stop_token(self_ptr[]._recv.unsafe_ptr()[])
            if tok.stop_possible():
                if tok.stop_requested():
                    self_ptr[]._complete_stopped(worker)
                    return
                self_ptr[]._stop_slot.arm(
                    tok^,
                    Self._on_stop,
                    self_ptr.unsafe_bitcast[NoneType](),
                )

        var bcast = self_ptr[]._bcast
        var rx = self_ptr[]._rx
        var res_opt = bcast[]._try_recv_cursor(rx[]._next_seq)
        if res_opt:
            var res_val = res_opt.unsafe_take()
            self_ptr[]._complete_res(worker, res_val^)
            return

        var w_ptr = Pointer(to=self_ptr[]._waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        w_ptr[].arm(Self._on_wake, worker, None, record_tid=False)
        bcast[]._waiters.push_back(w_ptr)
        self_ptr[]._enqueued = True

        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._stop_slot.stop_possible():
                self_ptr[]._stop_marshal.arm(
                    worker,
                    self_ptr.unsafe_bitcast[NoneType](),
                    Self._on_stop_marshaled,
                )
                _ = self_ptr[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._enqueued and self._has_recv:
            var w_ptr = Pointer(to=self._waiter).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            if w_ptr[].state == _WAITER_QUEUED:
                self._bcast[]._waiters.remove(w_ptr)
                w_ptr[].state = _WAITER_DROPPED
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct LocalBroadcastRecvSender[
    T: Copyable & Deinitable,
    CAP: Int = 64,
    rx_origin: MutOrigin = MutUnsafeUntrackedOrigin,
](ComposableSender, Deinitable, StopAwareSender):
    """Zero-atomic shard-local `LocalBroadcastReceiver.recv()` `Sender`."""

    comptime Value = BroadcastRecvResult[Self.T]
    comptime Error = IoError
    comptime OpState[R: Receiver] = LocalBroadcastRecvOp[
        Self.T, Self.CAP, Self.rx_origin, R
    ]

    var _bcast: MutPointer[
        LocalBroadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
    ]
    var _rx: MutPointer[
        LocalBroadcastReceiver[Self.T, Self.CAP], Self.rx_origin
    ]

    @inline(.always)
    def __init__(
        out self,
        bcast: MutPointer[
            LocalBroadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
        ],
        rx: MutPointer[
            LocalBroadcastReceiver[Self.T, Self.CAP], Self.rx_origin
        ],
    ):
        self._bcast = bcast
        self._rx = rx

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._bcast, self._rx, receiver^)


struct LocalBroadcastReceiver[T: Copyable & Deinitable, CAP: Int = 64](
    Copyable, Deinitable, Movable
):
    """Shard-local zero-atomic subscriber handle for `LocalBroadcast[T, CAP]` (`!Send`).
    """

    var _bcast: MutPointer[
        LocalBroadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
    ]
    var _next_seq: UInt64

    @inline(.always)
    def __init__(
        out self,
        bcast: MutPointer[
            LocalBroadcast[Self.T, Self.CAP], MutUnsafeUntrackedOrigin
        ],
        next_seq: UInt64,
    ):
        self._bcast = bcast
        self._next_seq = next_seq

    @inline(.always)
    def next_seq(self) -> UInt64:
        return self._next_seq

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._bcast[].is_closed()

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._next_seq >= self._bcast[].tail_seq()

    @inline(.always)
    def len(self) -> Int:
        var tail = self._bcast[].tail_seq()
        if self._next_seq >= tail:
            return 0
        var oldest = tail - UInt64(Self.CAP) if tail > UInt64(
            Self.CAP
        ) else UInt64(0)
        var start = oldest if self._next_seq < oldest else self._next_seq
        return Int(tail - start)

    @inline(.always)
    def resubscribe(self) -> Self:
        return self._bcast[].subscribe()

    @inline(.always)
    def try_recv(mut self) -> Optional[BroadcastRecvResult[Self.T]]:
        return self._bcast[]._try_recv_cursor(self._next_seq)

    @inline(.always)
    def recv(
        mut self,
    ) -> LocalBroadcastRecvSender[Self.T, Self.CAP, origin_of(self)]:
        return LocalBroadcastRecvSender[Self.T, Self.CAP, origin_of(self)](
            self._bcast,
            Pointer(to=self),
        )


struct LocalBroadcast[T: Copyable & Deinitable, CAP: Int = 64](
    Defaultable, Deinitable, not Movable
):
    """Shard-local zero-atomic bounded 1->N pub-sub fan-out channel (`!Send`, `!Sync`).
    """

    var _slots: Array[MaybeUninit[Self.T], Self.CAP]
    var _tail_seq: UInt64
    var _closed: Bool
    var _waiters: _SyncWaiterList

    def __init__(out self):
        comptime assert Self.CAP >= 1, "LocalBroadcast CAP must be >= 1"
        self._slots = Array[MaybeUninit[Self.T], Self.CAP](uninitialized=True)
        self._tail_seq = 0
        self._closed = False
        self._waiters = _SyncWaiterList()

    @inline(.always)
    def capacity(self) -> Int:
        return Self.CAP

    @inline(.always)
    def tail_seq(self) -> UInt64:
        return self._tail_seq

    @inline(.always)
    def oldest_seq(self) -> UInt64:
        return self._tail_seq - UInt64(Self.CAP) if self._tail_seq > UInt64(
            Self.CAP
        ) else UInt64(0)

    @inline(.always)
    def len(self) -> Int:
        return (
            Int(self._tail_seq) if self._tail_seq
            < UInt64(Self.CAP) else Self.CAP
        )

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._tail_seq == 0

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._closed

    @inline(.always)
    def waiter_count(self) -> Int:
        return self._waiters.count

    @inline(.always)
    def subscribe(mut self) -> LocalBroadcastReceiver[Self.T, Self.CAP]:
        return LocalBroadcastReceiver[Self.T, Self.CAP](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            self._tail_seq,
        )

    @inline(.always)
    def subscribe_from_earliest(
        mut self,
    ) -> LocalBroadcastReceiver[Self.T, Self.CAP]:
        return LocalBroadcastReceiver[Self.T, Self.CAP](
            Pointer(to=self).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            self.oldest_seq(),
        )

    def _try_recv_cursor(
        mut self, mut cursor: UInt64
    ) -> Optional[BroadcastRecvResult[Self.T]]:
        var tail = self._tail_seq
        var oldest = self.oldest_seq()
        if cursor < oldest:
            var skipped = Int(oldest - cursor)
            cursor = oldest
            return Optional(BroadcastRecvResult[Self.T].lagged(skipped))
        if cursor < tail:
            var idx = Int(cursor % UInt64(Self.CAP))
            var val = (
                self._slots.unsafe_ptr()
                .unsafe_offset(idx)[]
                .unsafe_ptr()[]
                .copy()
            )
            cursor += UInt64(1)
            return Optional(BroadcastRecvResult[Self.T].value(val^))
        if self._closed:
            return Optional(BroadcastRecvResult[Self.T].closed())
        return None

    def send(mut self, var value: Self.T) -> Bool:
        if self._closed:
            return False
        var seq = self._tail_seq
        var idx = Int(seq % UInt64(Self.CAP))
        var slot = self._slots.unsafe_ptr().unsafe_offset(idx)
        if seq >= UInt64(Self.CAP):
            slot[].unsafe_ptr().unsafe_deinit_pointee()
        slot[].unsafe_ptr().unsafe_write(value^)
        self._tail_seq = seq + UInt64(1)
        if not self._waiters.is_empty():
            var to_wake = _SyncWaiterList()
            while case .some(w) = self._waiters.pop_front():
                w[].state = _WAITER_WOKEN
                w[].wake_hdr.res = Int32(0)
                to_wake.push_back(w)
            _wake_all_local_detached(to_wake)
        return True

    def close(mut self):
        if self._closed:
            return
        self._closed = True
        if not self._waiters.is_empty():
            var to_wake = _SyncWaiterList()
            while case .some(w) = self._waiters.pop_front():
                w[].state = _WAITER_CLOSED
                w[].wake_hdr.res = IoError.EOF.code
                to_wake.push_back(w)
            _wake_all_local_detached(to_wake)

    def __deinit__(deinit self):
        var count = (
            Int(self._tail_seq) if self._tail_seq
            < UInt64(Self.CAP) else Self.CAP
        )
        var ptr = self._slots.unsafe_ptr()
        for i in range(count):
            ptr.unsafe_offset(i)[].unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._slots^)
