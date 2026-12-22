"""Zero-TLS, fiber-awaitable `DynamicBatcher[Req, Resp]` for AI/ML serving (`Gap 13.2`).

Coalesces up to `max_batch` concurrent fiber requests (or `token_budget`
cumulative tokens) within a bounded `max_wait_ns` flush window, evicts
canceled fibers pre-dispatch via `StopToken`, and fans out individual `Resp`
values or `IoError`s back to each waiting fiber with zero ambient TLS (`LD-5`).

Concurrency & cross-thread cancellation:
  - All mutations and reads on `_BatcherState` and waiter lifecycle flags are
    synchronized by `_BatcherState._lock` (`SpinLock`).
  - When a `StopToken` callback fires on the owning shard thread
    (`pthread_self() == owner_tid`), it completes the waiter's `WaitNode`
    directly on that thread.
  - When a `StopToken` callback fires on a foreign thread, it never touches
    the owning shard's `WaitNode`, `Fiber`, `TimingWheel`, or `WorkerHandle`:
    if a `ShardWaker` is bound (`waker` argument or `set_waker()`), it marshals
    the completion back onto the owning shard via `ShardWaker.wake_header`;
    otherwise it queues the wake for safe drain on the owning shard.
"""

from std.collections import List
from std.memory import (
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    OwnedPointer,
    Pointer,
    forget_deinit,
)
from std.sys import inlined_assembly

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.stop import StopCallbackNode, StopToken
from perno.core.waker import ShardWaker, WaitNode
from perno.io.traits import Io
from perno.sync.primitives import SpinLock
from perno.sys.thread import pthread_self


@inline(.always)
def _fiber_compiler_barrier():
    """Prevents LLVM from hoisting or DSE-ing shared batcher state across fiber switches.
    """
    inlined_assembly[
        "", NoneType, constraints="~{memory}", has_side_effect=True
    ]()


# ===-----------------------------------------------------------------------===#
# Stack-Pinned Intrusive Waiter & Driver/Flush Wait Nodes
# ===-----------------------------------------------------------------------===#


struct _BatchWaiter[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](Deinitable, not Movable):
    """Stack-pinned intrusive request waiter inside a fiber's `submit()` frame.

    Offset 0 is ABI-locked to `marshal_hdr: IntrusiveOpHeader` so cross-thread
    `StopToken` callbacks can marshal wakes directly onto the owning shard via
    `ShardWaker.wake_header` with zero heap allocations.
    """

    var marshal_hdr: IntrusiveOpHeader  # Offset 0 ABI overlay for ShardWaker!
    var wait_node: WaitNode
    var stop_cb: StopCallbackNode
    var state: MutPointer[
        _BatcherState[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
    ]
    var prev: Optional[MutPointer[Self, MutUnsafeUntrackedOrigin]]
    var next: Optional[MutPointer[Self, MutUnsafeUntrackedOrigin]]
    var evict_next: Optional[MutPointer[Self, MutUnsafeUntrackedOrigin]]
    var owner_tid: UInt
    var tokens: Int
    var queued: Bool
    var dispatched: Bool
    var canceled: Bool
    var has_req: Bool
    var has_resp: Bool
    var err: IoError
    var req: MaybeUninit[Self.Req]
    var resp: MaybeUninit[Self.Resp]

    def __init__(
        out self,
        state: MutPointer[
            _BatcherState[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
        ],
        var req: Self.Req,
        tokens: Int,
    ):
        self.marshal_hdr = IntrusiveOpHeader(
            OpKind.TASK, _batch_waiter_marshal_cb[Self.Req, Self.Resp]
        )
        self.wait_node = WaitNode()
        self.stop_cb = StopCallbackNode()
        self.state = state
        self.prev = None
        self.next = None
        self.evict_next = None
        self.owner_tid = pthread_self()
        self.tokens = tokens if tokens > 0 else 1
        self.queued = False
        self.dispatched = False
        self.canceled = False
        self.has_req = True
        self.has_resp = False
        self.err = IoError.OK
        self.req = MaybeUninit[Self.Req](req^)
        self.resp = MaybeUninit[Self.Resp]()

    def __deinit__(deinit self):
        if self.has_req:
            self.req.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_resp:
            self.resp.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.req^)
        forget_deinit(self.resp^)


def _batch_waiter_marshal_cb[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """Owning-shard completion for a cross-thread canceled `_BatchWaiter`."""
    _ = res
    _ = flags
    var w = hdr_ptr.unsafe_bitcast[_BatchWaiter[Req, Resp]]()
    w[].marshal_hdr.state = OpStateCode.DONE
    if w[].has_req:
        w[].has_req = False
        w[].req.unsafe_ptr().unsafe_deinit_pointee()
    w[].wait_node.notify_done(worker, Int64(0), IoError.STOPPED.code)


def _batch_waiter_stop_cb[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
):
    """Synchronized `StopToken` callback for a queued `_BatchWaiter`."""
    var w = raw_ctx.unsafe_bitcast[_BatchWaiter[Req, Resp]]()
    var st = w[].state

    st[]._lock.lock()
    if w[].dispatched or w[].canceled:
        st[]._lock.unlock()
        return
    w[].canceled = True
    w[].err = IoError.STOPPED
    if w[].queued:
        st[]._unlink_waiter_locked(w)
        st[].evicted_count += 1
    var on_owner = w[].owner_tid == pthread_self()
    var wk_opt = st[]._waker.copy()
    if on_owner:
        st[]._lock.unlock()
        if w[].has_req:
            w[].has_req = False
            w[].req.unsafe_ptr().unsafe_deinit_pointee()
        w[].wait_node.notify_done(worker, Int64(0), IoError.STOPPED.code)
        return
    if case .some(wk) = wk_opt:
        w[].marshal_hdr.reset(OpKind.TASK, _batch_waiter_marshal_cb[Req, Resp])
        w[].marshal_hdr.state = OpStateCode.SUBMITTED
        st[]._lock.unlock()
        wk.wake_header(w.unsafe_bitcast[IntrusiveOpHeader]())
        return
    # Foreign thread with no `ShardWaker`: defer WaitNode wake & Req drop to
    # the owning shard so we never touch a foreign WaitNode/Fiber/!Send Req.
    w[].evict_next = st[]._deferred_evictions
    st[]._deferred_evictions = Optional(w)
    st[]._lock.unlock()


struct _DriverWait[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](not Movable):
    """Stack-pinned idle-driver wait node in `next_batch` (stop-token aware)."""

    var marshal_hdr: IntrusiveOpHeader  # Offset 0 ABI overlay for ShardWaker!
    var wait_node: WaitNode
    var stop_cb: StopCallbackNode
    var state: MutPointer[
        _BatcherState[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
    ]
    var owner_tid: UInt
    var woke: Bool
    var stopped: Bool

    def __init__(
        out self,
        state: MutPointer[
            _BatcherState[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
        ],
    ):
        self.marshal_hdr = IntrusiveOpHeader(
            OpKind.TASK, _driver_wait_marshal_cb[Self.Req, Self.Resp]
        )
        self.wait_node = WaitNode()
        self.stop_cb = StopCallbackNode()
        self.state = state
        self.owner_tid = pthread_self()
        self.woke = False
        self.stopped = False


def _driver_wait_marshal_cb[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """Owning-shard completion for a cross-thread stopped idle `_DriverWait`."""
    _ = res
    _ = flags
    var dw = hdr_ptr.unsafe_bitcast[_DriverWait[Req, Resp]]()
    dw[].marshal_hdr.state = OpStateCode.DONE
    dw[].wait_node.notify_done(worker, Int64(0), IoError.STOPPED.code)


def _driver_wait_stop_cb[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
):
    """Synchronized `StopToken` callback waking an idle `next_batch` driver."""
    var dw = raw_ctx.unsafe_bitcast[_DriverWait[Req, Resp]]()
    var st = dw[].state

    st[]._lock.lock()
    if dw[].woke:
        st[]._lock.unlock()
        return
    dw[].stopped = True
    var on_owner = dw[].owner_tid == pthread_self()
    var wk_opt = st[]._waker.copy()
    if on_owner:
        dw[].woke = True
        if case .some(cur) = st[]._driver_wait:
            if cur == dw:
                st[]._driver_wait = None
        st[]._lock.unlock()
        dw[].wait_node.notify_done(worker, Int64(0), IoError.STOPPED.code)
        return
    if case .some(wk) = wk_opt:
        dw[].woke = True
        if case .some(cur) = st[]._driver_wait:
            if cur == dw:
                st[]._driver_wait = None
        dw[].marshal_hdr.reset(OpKind.TASK, _driver_wait_marshal_cb[Req, Resp])
        dw[].marshal_hdr.state = OpStateCode.SUBMITTED
        st[]._lock.unlock()
        wk.wake_header(dw.unsafe_bitcast[IntrusiveOpHeader]())
        return
    # Foreign thread with no `ShardWaker`: leave `dw.woke == False` and
    # `st[]._driver_wait` installed so any owning-shard wake still delivers
    # without racing on `WaitNode`.
    st[]._lock.unlock()


struct _FlushTimerHook[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](not Movable):
    """Offset-0 `IntrusiveOpHeader` hook bridging `TimerNode` to `_FlushWait`.
    """

    var hdr: IntrusiveOpHeader  # Offset 0 ABI overlay for TimerNode!
    var owner: Optional[
        MutPointer[_FlushWait[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin]
    ]

    def __init__(out self):
        self.hdr = IntrusiveOpHeader(
            OpKind.TIMEOUT, _flush_wait_timer_cb[Self.Req, Self.Resp]
        )
        self.owner = None


struct _FlushWait[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](not Movable):
    """Stack-pinned coalescing window race (`TimerNode` + `WaitNode` + `StopCallbackNode`).
    """

    var marshal_hdr: IntrusiveOpHeader  # Offset 0 ABI overlay for ShardWaker!
    var timer_hook: _FlushTimerHook[Self.Req, Self.Resp]
    var timer_node: TimerNode
    var wait_node: WaitNode
    var stop_cb: StopCallbackNode
    var state: MutPointer[
        _BatcherState[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
    ]
    var owner_tid: UInt
    var woke: Bool
    var stopped: Bool
    var timer_armed: Bool

    def __init__(
        out self,
        state: MutPointer[
            _BatcherState[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
        ],
    ):
        self.marshal_hdr = IntrusiveOpHeader(
            OpKind.TASK, _flush_wait_marshal_cb[Self.Req, Self.Resp]
        )
        self.timer_hook = _FlushTimerHook[Self.Req, Self.Resp]()
        self.timer_node = TimerNode()
        self.wait_node = WaitNode()
        self.stop_cb = StopCallbackNode()
        self.state = state
        self.owner_tid = pthread_self()
        self.woke = False
        self.stopped = False
        self.timer_armed = False


def _flush_wait_marshal_cb[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """Owning-shard completion for a cross-thread stopped `_FlushWait`."""
    _ = res
    _ = flags
    var fw = hdr_ptr.unsafe_bitcast[_FlushWait[Req, Resp]]()
    fw[].marshal_hdr.state = OpStateCode.DONE
    fw[].wait_node.notify_done(worker, Int64(0), IoError.STOPPED.code)


def _flush_wait_timer_cb[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """Owning-shard `TimingWheel` callback expiring the `max_wait_ns` window."""
    _ = res
    _ = flags
    var hook = hdr_ptr.unsafe_bitcast[_FlushTimerHook[Req, Resp]]()
    hook[].hdr.state = OpStateCode.DONE
    if case .some(fw) = hook[].owner:
        var st = fw[].state
        st[]._lock.lock()
        fw[].timer_armed = False
        if fw[].woke:
            st[]._lock.unlock()
            return
        fw[].woke = True
        if case .some(cur) = st[]._flush_wait:
            if cur == fw:
                st[]._flush_wait = None
        var was_stopped = fw[].stopped
        st[]._lock.unlock()
        fw[].wait_node.notify_done(
            worker,
            Int64(0),
            IoError.STOPPED.code if was_stopped else Int32(0),
        )


def _flush_wait_stop_cb[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
):
    """Synchronized `StopToken` callback canceling the coalescing flush wait."""
    var fw = raw_ctx.unsafe_bitcast[_FlushWait[Req, Resp]]()
    var st = fw[].state

    st[]._lock.lock()
    if fw[].woke:
        st[]._lock.unlock()
        return
    fw[].stopped = True
    var on_owner = fw[].owner_tid == pthread_self()
    var wk_opt = st[]._waker.copy()
    if on_owner:
        fw[].woke = True
        if case .some(cur) = st[]._flush_wait:
            if cur == fw:
                st[]._flush_wait = None
        st[]._lock.unlock()
        fw[].wait_node.notify_done(worker, Int64(0), IoError.STOPPED.code)
        return
    if case .some(wk) = wk_opt:
        fw[].woke = True
        if case .some(cur) = st[]._flush_wait:
            if cur == fw:
                st[]._flush_wait = None
        fw[].marshal_hdr.reset(OpKind.TASK, _flush_wait_marshal_cb[Req, Resp])
        fw[].marshal_hdr.state = OpStateCode.SUBMITTED
        st[]._lock.unlock()
        wk.wake_header(fw.unsafe_bitcast[IntrusiveOpHeader]())
        return
    # Foreign thread with no `ShardWaker`: leave `fw.woke == False` so either
    # the owning shard's `TimingWheel` timer or a full-batch `submit()` wakes
    # `fw` cleanly on the owning thread (which then observes `fw.stopped`).
    st[]._lock.unlock()


# ===-----------------------------------------------------------------------===#
# `BatchTicket`
# ===-----------------------------------------------------------------------===#


struct BatchTicket[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](Deinitable, Movable, Sized):
    """Coalesced batch drained from a `DynamicBatcher` ready for GPU/SIMD dispatch.

    Owns the drained `requests` and resolves each waiting fiber via
    `complete(index, resp^)` or `fail(index, err)`. Any uncompleted slots when
    `BatchTicket` drops are automatically failed with `IoError.CANCELED` so
    waiting fibers never hang.
    """

    var requests: List[Self.Req]
    var _waiters: List[
        MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin]
    ]
    var _completed: List[Bool]
    var _total_tokens: Int
    var _worker: Optional[MutPointer[WorkerHandle, MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        var requests: List[Self.Req],
        var waiters: List[
            MutPointer[
                _BatchWaiter[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
            ]
        ],
        total_tokens: Int,
        worker: MutPointer[WorkerHandle, MutUnsafeUntrackedOrigin],
    ):
        var n = len(waiters)
        self.requests = requests^
        self._waiters = waiters^
        self._completed = List[Bool](capacity=n)
        for _ in range(n):
            self._completed.append(False)
        self._total_tokens = total_tokens
        self._worker = Optional(worker)

    @inline(.always)
    def __len__(self) -> Int:
        return len(self.requests)

    @inline(.always)
    def total_tokens(self) -> Int:
        return self._total_tokens

    def complete(
        mut self, index: Int, var resp: Self.Resp, mut worker: WorkerHandle
    ):
        """Delivers `resp` to the `index`-th fiber in this batch."""
        if index < 0 or index >= len(self._waiters) or self._completed[index]:
            return
        self._completed[index] = True
        var w = self._waiters[index]
        w[].resp.unsafe_ptr().unsafe_write(resp^)
        w[].has_resp = True
        w[].err = IoError.OK
        w[].wait_node.notify_done(worker, Int64(0), Int32(0))

    def fail(mut self, index: Int, err: IoError, mut worker: WorkerHandle):
        """Fails the `index`-th fiber in this batch with `err`."""
        if index < 0 or index >= len(self._waiters) or self._completed[index]:
            return
        self._completed[index] = True
        var w = self._waiters[index]
        w[].err = err
        w[].wait_node.notify_done(worker, Int64(0), err.code)

    def fail_all(mut self, err: IoError, mut worker: WorkerHandle):
        """Fails all remaining uncompleted fibers in this batch with `err`."""
        for i in range(len(self._waiters)):
            if not self._completed[i]:
                self.fail(i, err, worker)

    def __deinit__(deinit self):
        if case .some(wp) = self._worker:
            for i in range(len(self._waiters)):
                if not self._completed[i]:
                    var w = self._waiters[i]
                    w[].err = IoError.CANCELED
                    w[].wait_node.notify_done(
                        wp[], Int64(0), IoError.CANCELED.code
                    )


# ===-----------------------------------------------------------------------===#
# Synchronized Heap-Pinned `_BatcherState`
# ===-----------------------------------------------------------------------===#


struct _BatcherState[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](Deinitable, not Movable):
    """Heap-pinned shared state for `DynamicBatcher` (safe across fiber switches).

    Holding mutable intrusive queue state behind `OwnedPointer` prevents LLVM's
    `mut self` `noalias` optimization from DSE-ing or hoisting reads/writes
    across cooperative `io_await_wait_node` / `io_yield` switches, while `_lock`
    synchronizes concurrent `StopToken` callbacks with `submit()` / `next_batch()`
    / `take_ready_batch()` / `close()`.
    """

    var _lock: SpinLock
    var max_batch: Int
    var token_budget: Int
    var max_wait_ns: UInt64
    var _waker: Optional[ShardWaker]
    var _head: Optional[
        MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin]
    ]
    var _tail: Optional[
        MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin]
    ]
    var _deferred_evictions: Optional[
        MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin]
    ]
    var _pending_count: Int
    var _pending_tokens: Int
    var _closed: Bool
    var _driver_wait: Optional[
        MutPointer[_DriverWait[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin]
    ]
    var _flush_wait: Optional[
        MutPointer[_FlushWait[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin]
    ]
    var evicted_count: Int
    var total_batches: Int
    var total_dispatched: Int

    def __init__(
        out self,
        max_batch: Int,
        token_budget: Int,
        max_wait_ns: UInt64,
        waker: Optional[ShardWaker] = None,
    ):
        self._lock = SpinLock()
        self.max_batch = max_batch if max_batch > 0 else 1
        self.token_budget = token_budget if token_budget > 0 else 0
        self.max_wait_ns = max_wait_ns
        self._waker = waker.copy()
        self._head = None
        self._tail = None
        self._deferred_evictions = None
        self._pending_count = 0
        self._pending_tokens = 0
        self._closed = False
        self._driver_wait = None
        self._flush_wait = None
        self.evicted_count = 0
        self.total_batches = 0
        self.total_dispatched = 0

    @inline(.always)
    def _is_full_locked(self) -> Bool:
        if self._pending_count >= self.max_batch:
            return True
        if self.token_budget > 0 and self._pending_tokens >= self.token_budget:
            return True
        return False

    @inline(.always)
    def _push_waiter_locked(
        mut self,
        w: MutPointer[
            _BatchWaiter[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
        ],
    ):
        w[].prev = self._tail
        w[].next = None
        w[].queued = True
        if case .some(t) = self._tail:
            t[].next = Optional(w)
        else:
            self._head = Optional(w)
        self._tail = Optional(w)
        self._pending_count += 1
        self._pending_tokens += w[].tokens

    @inline(.always)
    def _unlink_waiter_locked(
        mut self,
        w: MutPointer[
            _BatchWaiter[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
        ],
    ):
        if not w[].queued:
            return
        var p_opt = w[].prev
        var n_opt = w[].next
        if case .some(p) = p_opt:
            p[].next = n_opt
        else:
            self._head = n_opt
        if case .some(n) = n_opt:
            n[].prev = p_opt
        else:
            self._tail = p_opt
        w[].prev = None
        w[].next = None
        w[].queued = False
        if self._pending_count > 0:
            self._pending_count -= 1
        if self._pending_tokens >= w[].tokens:
            self._pending_tokens -= w[].tokens
        else:
            self._pending_tokens = 0

    @inline(.always)
    def _take_driver_wait_locked(
        mut self,
    ) -> Optional[
        MutPointer[_DriverWait[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin]
    ]:
        var dw_opt = self._driver_wait
        if case .some(dw) = dw_opt:
            self._driver_wait = None
            if not dw[].woke:
                dw[].woke = True
                return Optional(dw)
        return None

    @inline(.always)
    def _take_flush_wait_locked(
        mut self,
    ) -> Optional[
        MutPointer[_FlushWait[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin]
    ]:
        var fw_opt = self._flush_wait
        if case .some(fw) = fw_opt:
            self._flush_wait = None
            if not fw[].woke:
                fw[].woke = True
                return Optional(fw)
        return None

    @inline(.always)
    def _drain_deferred_evictions(mut self, mut worker: WorkerHandle):
        """Completes any foreign-canceled waiters deferred without a `ShardWaker`.
        """
        self._lock.lock()
        var head = self._deferred_evictions
        self._deferred_evictions = None
        self._lock.unlock()
        while case .some(var w) = head:
            head = w[].evict_next
            w[].evict_next = None
            if w[].has_req:
                w[].has_req = False
                w[].req.unsafe_ptr().unsafe_deinit_pointee()
            w[].wait_node.notify_done(worker, Int64(0), IoError.STOPPED.code)


# ===-----------------------------------------------------------------------===#
# `DynamicBatcher[Req, Resp]`
# ===-----------------------------------------------------------------------===#


struct DynamicBatcher[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](Deinitable, not Movable):
    """Zero-TLS cross-fiber dynamic batcher for AI/ML serving (`Gap 13.2`).

    Features:
      - Coalesces concurrent fiber `submit()` calls up to `max_batch` items
        or `token_budget` total tokens (`0` = unbounded).
      - Bounded `max_wait_ns` coalescing window backed by a `TimerNode` +
        `WaitNode` race (flushes immediately when `max_batch` or `token_budget`
        is reached, and cancels cleanly on `StopToken`).
      - Synchronized pre-dispatch `StopToken` cancellation immediately evicts
        canceled fibers from the queue before GPU/compute execution, and
        marshals cross-thread cancellations safely via optional `ShardWaker`.
      - Zero ambient TLS (`LD-5`); works identically on live reactors and
        deterministic `SimProactor` virtual time.
    """

    var _state: OwnedPointer[_BatcherState[Self.Req, Self.Resp]]

    def __init__(
        out self,
        max_batch: Int = 8,
        token_budget: Int = 0,
        max_wait_ns: UInt64 = UInt64(2_000_000),
        waker: Optional[ShardWaker] = None,
    ):
        def _mk_state() {
            imm max_batch, imm token_budget, imm max_wait_ns, imm waker
        } -> _BatcherState[Self.Req, Self.Resp]:
            return _BatcherState[Self.Req, Self.Resp](
                max_batch, token_budget, max_wait_ns, waker
            )

        self._state = OwnedPointer[_BatcherState[Self.Req, Self.Resp]](
            init_with=_mk_state
        )

    @inline(.always)
    def _st(
        self,
    ) -> MutPointer[
        _BatcherState[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
    ]:
        return (
            self._state.ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def set_waker(mut self, waker: ShardWaker):
        """Binds the owning shard's `ShardWaker` for cross-thread `StopToken` marshaling.
        """
        var st = self._st()
        st[]._lock.lock()
        st[]._waker = Optional(waker.copy())
        st[]._lock.unlock()

    @inline(.always)
    def pending_count(self) -> Int:
        var st = self._st()
        st[]._lock.lock()
        var v = st[]._pending_count
        st[]._lock.unlock()
        return v

    @inline(.always)
    def pending_tokens(self) -> Int:
        var st = self._st()
        st[]._lock.lock()
        var v = st[]._pending_tokens
        st[]._lock.unlock()
        return v

    @inline(.always)
    def is_closed(self) -> Bool:
        var st = self._st()
        st[]._lock.lock()
        var v = st[]._closed
        st[]._lock.unlock()
        return v

    @inline(.always)
    def evicted_count(self) -> Int:
        var st = self._st()
        st[]._lock.lock()
        var v = st[].evicted_count
        st[]._lock.unlock()
        return v

    @inline(.always)
    def total_batches(self) -> Int:
        var st = self._st()
        st[]._lock.lock()
        var v = st[].total_batches
        st[]._lock.unlock()
        return v

    @inline(.always)
    def total_dispatched(self) -> Int:
        var st = self._st()
        st[]._lock.lock()
        var v = st[].total_dispatched
        st[]._lock.unlock()
        return v

    def close(mut self, mut worker: WorkerHandle):
        """Closes the batcher, failing all queued fibers with `IoError.CANCELED`.
        """
        var st = self._st()
        st[]._lock.lock()
        if st[]._closed:
            var ev = st[]._deferred_evictions
            st[]._deferred_evictions = None
            st[]._lock.unlock()
            while case .some(var w) = ev:
                ev = w[].evict_next
                w[].evict_next = None
                if w[].has_req:
                    w[].has_req = False
                    w[].req.unsafe_ptr().unsafe_deinit_pointee()
                w[].wait_node.notify_done(
                    worker, Int64(0), IoError.STOPPED.code
                )
            return

        st[]._closed = True
        var detached_head = st[]._head
        var cur = detached_head
        while case .some(var w) = cur:
            w[].queued = False
            w[].prev = None
            w[].canceled = True
            w[].err = IoError.CANCELED
            cur = w[].next
        st[]._head = None
        st[]._tail = None
        st[]._pending_count = 0
        st[]._pending_tokens = 0
        var deferred_ev = st[]._deferred_evictions
        st[]._deferred_evictions = None
        var dw_opt = st[]._take_driver_wait_locked()
        var fw_opt = st[]._take_flush_wait_locked()
        st[]._lock.unlock()

        while case .some(var w) = detached_head:
            detached_head = w[].next
            w[].next = None
            if w[].has_req:
                w[].has_req = False
                w[].req.unsafe_ptr().unsafe_deinit_pointee()
            w[].wait_node.notify_done(worker, Int64(0), IoError.CANCELED.code)

        while case .some(var w) = deferred_ev:
            deferred_ev = w[].evict_next
            w[].evict_next = None
            if w[].has_req:
                w[].has_req = False
                w[].req.unsafe_ptr().unsafe_deinit_pointee()
            w[].wait_node.notify_done(worker, Int64(0), IoError.STOPPED.code)

        if case .some(dw) = dw_opt:
            dw[].wait_node.notify_done(worker, Int64(0), IoError.CANCELED.code)
        if case .some(fw) = fw_opt:
            fw[].wait_node.notify_done(worker, Int64(0), IoError.CANCELED.code)

    def submit[
        I: Io
    ](
        mut self,
        mut io: I,
        var req: Self.Req,
        tokens: Int = 1,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Self.Resp:
        """Submits `req` (consuming `tokens`) and suspends the fiber until its batch resolves.
        """
        var st = self._st()
        st[]._drain_deferred_evictions(io.worker())

        var waiter = _BatchWaiter[Self.Req, Self.Resp](st, req^, tokens)
        var w_ptr = Pointer(to=waiter).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=waiter.wait_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        st[]._lock.lock()
        if st[]._closed:
            st[]._lock.unlock()
            _ = waiter
            raise IoError.CANCELED
        if stop_token.stop_requested():
            st[].evicted_count += 1
            st[]._lock.unlock()
            _ = waiter
            raise IoError.STOPPED

        st[]._push_waiter_locked(w_ptr)
        var dw_opt = st[]._take_driver_wait_locked()
        var fw_opt: Optional[
            MutPointer[
                _FlushWait[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
            ]
        ] = None
        if st[]._is_full_locked():
            fw_opt = st[]._take_flush_wait_locked()
        st[]._lock.unlock()

        if case .some(dw) = dw_opt:
            dw[].wait_node.notify_done(io.worker(), Int64(0), Int32(0))
        if case .some(fw) = fw_opt:
            fw[].wait_node.notify_done(io.worker(), Int64(0), Int32(0))

        var stop_armed = False
        var cb_ptr = Pointer(to=waiter.stop_cb).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        if stop_token.stop_possible():
            waiter.stop_cb.callback = _batch_waiter_stop_cb[Self.Req, Self.Resp]
            waiter.stop_cb.ctx = w_ptr.unsafe_bitcast[NoneType]()
            stop_armed = stop_token.register_callback(cb_ptr, io.worker())

        st[]._drain_deferred_evictions(io.worker())

        var await_err = IoError.OK
        _fiber_compiler_barrier()
        if not waiter.wait_node.is_done():
            try:
                io.io_await_wait_node(wn_ptr)
            except err:
                await_err = err
        _fiber_compiler_barrier()

        if await_err != IoError.OK:
            st[]._lock.lock()
            if w_ptr[].queued:
                st[]._unlink_waiter_locked(w_ptr)
            w_ptr[].canceled = True
            st[]._lock.unlock()
            if stop_armed:
                stop_token.unregister_callback(cb_ptr)
            _ = waiter
            raise await_err

        if stop_armed:
            stop_token.unregister_callback(cb_ptr)

        if waiter.err != IoError.OK:
            var e = waiter.err
            _ = waiter
            raise e
        waiter.has_resp = False
        var out = waiter.resp.unsafe_ptr().unsafe_take_pointee()
        _ = waiter
        return out^

    def take_ready_batch(
        mut self, mut worker: WorkerHandle
    ) -> BatchTicket[Self.Req, Self.Resp]:
        """Drains up to `max_batch` / `token_budget` currently queued non-canceled requests.
        """
        var st = self._st()
        st[]._drain_deferred_evictions(worker)

        var reqs = List[Self.Req](capacity=st[].max_batch)
        var waiters = List[
            MutPointer[
                _BatchWaiter[Self.Req, Self.Resp], MutUnsafeUntrackedOrigin
            ]
        ](capacity=st[].max_batch)
        var tok_sum = 0
        var wp = Pointer(to=worker).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        st[]._lock.lock()
        while case .some(var w) = st[]._head:
            if len(waiters) >= st[].max_batch:
                break
            if (
                st[].token_budget > 0
                and len(waiters) > 0
                and tok_sum + w[].tokens > st[].token_budget
            ):
                break
            st[]._unlink_waiter_locked(w)
            if w[].canceled or not w[].has_req:
                continue
            w[].dispatched = True
            w[].has_req = False
            reqs.append(w[].req.unsafe_ptr().unsafe_take_pointee())
            waiters.append(w)
            tok_sum += w[].tokens

        if len(waiters) > 0:
            st[].total_batches += 1
            st[].total_dispatched += len(waiters)
        st[]._lock.unlock()
        return BatchTicket[Self.Req, Self.Resp](reqs^, waiters^, tok_sum, wp)

    def next_batch[
        I: Io
    ](
        mut self,
        mut io: I,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> BatchTicket[Self.Req, Self.Resp]:
        """Cooperatively waits for at least one request, coalesces up to `max_batch`/
        `token_budget`/`max_wait_ns`, and returns a `BatchTicket` for dispatch.

        Immediately unblocks with `IoError.STOPPED` if `stop_token` fires while
        idle or during the coalescing window, and immediately flushes without
        waiting for `max_wait_ns` as soon as `max_batch` or `token_budget` fills.
        """
        var st = self._st()
        while True:
            st[]._drain_deferred_evictions(io.worker())
            var dw = _DriverWait[Self.Req, Self.Resp](st)
            var dw_ptr = Pointer(to=dw).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var wn_ptr = Pointer(to=dw.wait_node).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var cb_ptr = Pointer(to=dw.stop_cb).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()

            st[]._lock.lock()
            if st[]._pending_count > 0:
                st[]._lock.unlock()
                _ = dw
                break
            if st[]._closed:
                st[]._lock.unlock()
                _ = dw
                raise IoError.CANCELED
            if stop_token.stop_requested():
                st[]._lock.unlock()
                _ = dw
                raise IoError.STOPPED
            st[]._driver_wait = Optional(dw_ptr)
            st[]._lock.unlock()

            var stop_armed = False
            if stop_token.stop_possible():
                dw.stop_cb.callback = _driver_wait_stop_cb[Self.Req, Self.Resp]
                dw.stop_cb.ctx = dw_ptr.unsafe_bitcast[NoneType]()
                stop_armed = stop_token.register_callback(cb_ptr, io.worker())

            var stopped_before_await = False
            st[]._lock.lock()
            if dw_ptr[].stopped and not dw_ptr[].woke:
                dw_ptr[].woke = True
                if case .some(cur_dw) = st[]._driver_wait:
                    if cur_dw == dw_ptr:
                        st[]._driver_wait = None
                stopped_before_await = True
            st[]._lock.unlock()

            var await_err = IoError.OK
            _fiber_compiler_barrier()
            if not stopped_before_await and not dw_ptr[].wait_node.is_done():
                try:
                    io.io_await_wait_node(wn_ptr)
                except err:
                    await_err = err
            _fiber_compiler_barrier()

            st[]._lock.lock()
            dw_ptr[].woke = True
            if case .some(cur_dw) = st[]._driver_wait:
                if cur_dw == dw_ptr:
                    st[]._driver_wait = None
            st[]._lock.unlock()

            if stop_armed:
                stop_token.unregister_callback(cb_ptr)

            var was_stopped = dw_ptr[].stopped or stopped_before_await
            _ = dw
            if await_err != IoError.OK:
                raise await_err
            if was_stopped or stop_token.stop_requested():
                raise IoError.STOPPED

        # Allow concurrent fibers to enqueue within the coalescing window.
        st[]._drain_deferred_evictions(io.worker())
        st[]._lock.lock()
        var need_coalesce = (
            not st[]._is_full_locked()
            and not st[]._closed
            and st[].max_wait_ns > UInt64(0)
            and not stop_token.stop_requested()
        )
        st[]._lock.unlock()

        if need_coalesce:
            io.io_yield()
            st[]._drain_deferred_evictions(io.worker())
            if not io.worker().is_standalone():
                var fw = _FlushWait[Self.Req, Self.Resp](st)
                var fw_ptr = Pointer(to=fw).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var wn_ptr = Pointer(to=fw.wait_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var cb_ptr = Pointer(to=fw.stop_cb).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var tn_ptr = Pointer(to=fw.timer_node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                fw.timer_hook.owner = Optional(fw_ptr)

                st[]._lock.lock()
                var should_wait = (
                    not st[]._is_full_locked()
                    and not st[]._closed
                    and st[].max_wait_ns > UInt64(0)
                    and not stop_token.stop_requested()
                )
                var wait_ns = st[].max_wait_ns
                if should_wait:
                    st[]._flush_wait = Optional(fw_ptr)
                st[]._lock.unlock()

                if should_wait:
                    var stop_armed = False
                    if stop_token.stop_possible():
                        fw.stop_cb.callback = _flush_wait_stop_cb[
                            Self.Req, Self.Resp
                        ]
                        fw.stop_cb.ctx = fw_ptr.unsafe_bitcast[NoneType]()
                        stop_armed = stop_token.register_callback(
                            cb_ptr, io.worker()
                        )

                    var should_schedule = False
                    var stopped_before_await = False
                    st[]._lock.lock()
                    if fw_ptr[].stopped and not fw_ptr[].woke:
                        fw_ptr[].woke = True
                        if case .some(cur_fw) = st[]._flush_wait:
                            if cur_fw == fw_ptr:
                                st[]._flush_wait = None
                        stopped_before_await = True
                    elif not fw_ptr[].woke:
                        fw_ptr[].timer_armed = True
                        should_schedule = True
                    st[]._lock.unlock()

                    if should_schedule:
                        fw_ptr[].timer_hook.hdr.reset(
                            OpKind.TIMEOUT,
                            _flush_wait_timer_cb[Self.Req, Self.Resp],
                        )
                        fw_ptr[].timer_hook.hdr.state = OpStateCode.SUBMITTED
                        fw_ptr[].timer_node.reset()
                        fw_ptr[].timer_node.header = Optional(
                            Pointer(
                                to=fw_ptr[].timer_hook.hdr
                            ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                        )
                        io.worker().schedule_timer(tn_ptr, wait_ns)

                    var await_err = IoError.OK
                    _fiber_compiler_barrier()
                    if (
                        not stopped_before_await
                        and not fw_ptr[].wait_node.is_done()
                    ):
                        try:
                            io.io_await_wait_node(wn_ptr)
                        except err:
                            await_err = err
                    _fiber_compiler_barrier()

                    st[]._lock.lock()
                    var need_cancel = fw_ptr[].timer_armed
                    fw_ptr[].timer_armed = False
                    fw_ptr[].woke = True
                    if case .some(cur_fw) = st[]._flush_wait:
                        if cur_fw == fw_ptr:
                            st[]._flush_wait = None
                    st[]._lock.unlock()

                    if need_cancel:
                        io.worker().cancel_timer(tn_ptr)

                    if stop_armed:
                        stop_token.unregister_callback(cb_ptr)

                    var was_stopped = fw_ptr[].stopped or stopped_before_await
                    _ = fw
                    if await_err != IoError.OK:
                        raise await_err
                    if was_stopped or stop_token.stop_requested():
                        raise IoError.STOPPED
                else:
                    _ = fw

        st[]._lock.lock()
        var empty_closed = st[]._pending_count == 0 and st[]._closed
        st[]._lock.unlock()
        if empty_closed:
            raise IoError.CANCELED
        if stop_token.stop_requested():
            raise IoError.STOPPED
        return self.take_ready_batch(io.worker())
