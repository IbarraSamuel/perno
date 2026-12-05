"""Zero-TLS, fiber-awaitable `DynamicBatcher[Req, Resp]` for AI/ML serving (`Gap 13.2`).

Coalesces up to `max_batch` concurrent fiber requests (or `token_budget`
cumulative tokens) within a bounded `max_wait_ns` flush window, evicts
canceled fibers pre-dispatch via `StopToken`, and fans out individual `Resp`
values or `IoError`s back to each waiting fiber with zero ambient TLS (`LD-5`).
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
from perno.core.header import WorkerHandle
from perno.core.stop import StopCallbackNode, StopToken
from perno.core.waker import WaitNode
from perno.io.traits import Io


@inline(.always)
def _fiber_compiler_barrier():
    """Prevents LLVM from hoisting or DSE-ing shared batcher state across fiber switches.
    """
    inlined_assembly[
        "", NoneType, constraints="~{memory}", has_side_effect=True
    ]()


struct _BatchWaiter[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](Deinitable, not Movable):
    """Stack-pinned intrusive request waiter inside a fiber's `submit()` frame.
    """

    var wait_node: WaitNode
    var stop_cb: StopCallbackNode
    var state: MutPointer[
        _BatcherState[Self.Req, Self.Resp], MutUntrackedOrigin
    ]
    var prev: Optional[MutPointer[Self, MutUntrackedOrigin]]
    var next: Optional[MutPointer[Self, MutUntrackedOrigin]]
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
            _BatcherState[Self.Req, Self.Resp], MutUntrackedOrigin
        ],
        var req: Self.Req,
        tokens: Int,
    ):
        self.wait_node = WaitNode()
        self.stop_cb = StopCallbackNode()
        self.state = state
        self.prev = None
        self.next = None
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


def _batch_waiter_stop_cb[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](raw_ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle,):
    var w = raw_ctx.unsafe_bitcast[_BatchWaiter[Req, Resp]]()
    if w[].dispatched or w[].canceled:
        return
    w[].canceled = True
    w[].err = IoError.STOPPED
    if w[].queued:
        w[].state[]._unlink_waiter(w)
        w[].state[].evicted_count += 1
    if w[].has_req:
        w[].has_req = False
        w[].req.unsafe_ptr().unsafe_deinit_pointee()
    w[].wait_node.notify_done(worker, Int64(0), IoError.STOPPED.code)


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
        MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUntrackedOrigin]
    ]
    var _completed: List[Bool]
    var _total_tokens: Int
    var _worker: Optional[MutPointer[WorkerHandle, MutUntrackedOrigin]]

    def __init__(
        out self,
        var requests: List[Self.Req],
        var waiters: List[
            MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUntrackedOrigin]
        ],
        total_tokens: Int,
        worker: MutPointer[WorkerHandle, MutUntrackedOrigin],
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


struct _BatcherState[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](Deinitable, not Movable):
    """Heap-pinned shared state for `DynamicBatcher` (safe across fiber switches).

    Holding mutable intrusive queue state behind `OwnedPointer` prevents LLVM's
    `mut self` `noalias` optimization from DSE-ing or hoisting reads/writes
    across cooperative `io_await_wait_node` / `io_yield` / `io_sleep_ns` switches.
    """

    var max_batch: Int
    var token_budget: Int
    var max_wait_ns: UInt64
    var _head: Optional[
        MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUntrackedOrigin]
    ]
    var _tail: Optional[
        MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUntrackedOrigin]
    ]
    var _pending_count: Int
    var _pending_tokens: Int
    var _closed: Bool
    var _driver_wait: Optional[MutPointer[WaitNode, MutUntrackedOrigin]]
    var _flush_wait: Optional[MutPointer[WaitNode, MutUntrackedOrigin]]
    var evicted_count: Int
    var total_batches: Int
    var total_dispatched: Int

    def __init__(
        out self,
        max_batch: Int,
        token_budget: Int,
        max_wait_ns: UInt64,
    ):
        self.max_batch = max_batch if max_batch > 0 else 1
        self.token_budget = token_budget if token_budget > 0 else 0
        self.max_wait_ns = max_wait_ns
        self._head = None
        self._tail = None
        self._pending_count = 0
        self._pending_tokens = 0
        self._closed = False
        self._driver_wait = None
        self._flush_wait = None
        self.evicted_count = 0
        self.total_batches = 0
        self.total_dispatched = 0

    @inline(.always)
    def _is_full(self) -> Bool:
        if self._pending_count >= self.max_batch:
            return True
        if self.token_budget > 0 and self._pending_tokens >= self.token_budget:
            return True
        return False

    @inline(.always)
    def _push_waiter(
        mut self,
        w: MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUntrackedOrigin],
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
    def _unlink_waiter(
        mut self,
        w: MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUntrackedOrigin],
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
    def _wake_driver(mut self, mut worker: WorkerHandle):
        var dw_opt = self._driver_wait
        if case .some(dw) = dw_opt:
            self._driver_wait = None
            dw[].notify_done(worker, Int64(0), Int32(0))

    @inline(.always)
    def _wake_flush(mut self, mut worker: WorkerHandle):
        var fw_opt = self._flush_wait
        if case .some(fw) = fw_opt:
            self._flush_wait = None
            fw[].notify_done(worker, Int64(0), Int32(0))


struct DynamicBatcher[
    Req: Movable & Deinitable,
    Resp: Movable & Deinitable,
](Deinitable, not Movable):
    """Zero-TLS cross-fiber dynamic batcher for AI/ML serving (`Gap 13.2`).

    Features:
      - Coalesces concurrent fiber `submit()` calls up to `max_batch` items
        or `token_budget` total tokens (`0` = unbounded).
      - Bounded `max_wait_ns` coalescing window (flushes early as soon as
        `max_batch` or `token_budget` is reached).
      - Pre-dispatch `StopToken` cancellation immediately evicts canceled
        fibers from the queue before GPU/compute execution.
      - Zero ambient TLS (`LD-5`); works identically on live reactors and
        deterministic `SimProactor` virtual time.
    """

    var _state: OwnedPointer[_BatcherState[Self.Req, Self.Resp]]

    def __init__(
        out self,
        max_batch: Int = 8,
        token_budget: Int = 0,
        max_wait_ns: UInt64 = UInt64(2_000_000),
    ):
        def _mk_state() {
            imm max_batch, imm token_budget, imm max_wait_ns
        } -> _BatcherState[Self.Req, Self.Resp]:
            return _BatcherState[Self.Req, Self.Resp](
                max_batch, token_budget, max_wait_ns
            )

        self._state = OwnedPointer[_BatcherState[Self.Req, Self.Resp]](
            init_with=_mk_state
        )

    @inline(.always)
    def _st(
        self,
    ) -> MutPointer[_BatcherState[Self.Req, Self.Resp], MutUntrackedOrigin]:
        return (
            self._state.ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    @inline(.always)
    def pending_count(self) -> Int:
        return self._st()[]._pending_count

    @inline(.always)
    def pending_tokens(self) -> Int:
        return self._st()[]._pending_tokens

    @inline(.always)
    def is_closed(self) -> Bool:
        return self._st()[]._closed

    @inline(.always)
    def evicted_count(self) -> Int:
        return self._st()[].evicted_count

    @inline(.always)
    def total_batches(self) -> Int:
        return self._st()[].total_batches

    @inline(.always)
    def total_dispatched(self) -> Int:
        return self._st()[].total_dispatched

    def close(mut self, mut worker: WorkerHandle):
        """Closes the batcher, failing all queued fibers with `IoError.CANCELED`.
        """
        var st = self._st()
        if st[]._closed:
            return
        st[]._closed = True
        while case .some(var w) = st[]._head:
            st[]._unlink_waiter(w)
            w[].canceled = True
            w[].err = IoError.CANCELED
            if w[].has_req:
                w[].has_req = False
                w[].req.unsafe_ptr().unsafe_deinit_pointee()
            w[].wait_node.notify_done(worker, Int64(0), IoError.CANCELED.code)
        st[]._wake_driver(worker)
        st[]._wake_flush(worker)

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
        if st[]._closed:
            raise IoError.CANCELED
        if stop_token.stop_requested():
            st[].evicted_count += 1
            raise IoError.STOPPED

        var waiter = _BatchWaiter[Self.Req, Self.Resp](st, req^, tokens)
        var w_ptr = Pointer(to=waiter).unsafe_origin_cast[MutUntrackedOrigin]()
        var wn_ptr = Pointer(to=waiter.wait_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        st[]._push_waiter(w_ptr)
        st[]._wake_driver(io.worker())
        if st[]._is_full():
            st[]._wake_flush(io.worker())

        var stop_armed = False
        var cb_ptr = Pointer(to=waiter.stop_cb).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        if stop_token.stop_possible():
            waiter.stop_cb.callback = _batch_waiter_stop_cb[Self.Req, Self.Resp]
            waiter.stop_cb.ctx = w_ptr.unsafe_bitcast[NoneType]()
            stop_armed = stop_token.register_callback(cb_ptr, io.worker())
            if not stop_armed and stop_token.stop_requested():
                _batch_waiter_stop_cb[Self.Req, Self.Resp](
                    w_ptr.unsafe_bitcast[NoneType](), io.worker()
                )

        _fiber_compiler_barrier()
        if not waiter.wait_node.is_done():
            io.io_await_wait_node(wn_ptr)
        _fiber_compiler_barrier()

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
        var reqs = List[Self.Req](capacity=st[].max_batch)
        var waiters = List[
            MutPointer[_BatchWaiter[Self.Req, Self.Resp], MutUntrackedOrigin]
        ](capacity=st[].max_batch)
        var tok_sum = 0
        var wp = Pointer(to=worker).unsafe_origin_cast[MutUntrackedOrigin]()

        while case .some(var w) = st[]._head:
            if len(waiters) >= st[].max_batch:
                break
            if (
                st[].token_budget > 0
                and len(waiters) > 0
                and tok_sum + w[].tokens > st[].token_budget
            ):
                break
            st[]._unlink_waiter(w)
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
        """
        var st = self._st()
        while True:
            _fiber_compiler_barrier()
            if st[]._pending_count > 0:
                break
            if st[]._closed:
                raise IoError.CANCELED
            if stop_token.stop_requested():
                raise IoError.STOPPED
            var dw = WaitNode()
            var dw_ptr = Pointer(to=dw).unsafe_origin_cast[MutUntrackedOrigin]()
            st[]._driver_wait = Optional(dw_ptr)
            _fiber_compiler_barrier()
            io.io_await_wait_node(dw_ptr)
            _fiber_compiler_barrier()
            st[]._driver_wait = None
            _ = dw

        # Allow concurrent fibers to enqueue within the coalescing window
        _fiber_compiler_barrier()
        if not st[]._is_full() and st[].max_wait_ns > UInt64(0):
            io.io_yield()
            _fiber_compiler_barrier()
            if not st[]._is_full() and st[].max_wait_ns > UInt64(0):
                io.io_sleep_ns(st[].max_wait_ns)
                _fiber_compiler_barrier()

        if st[]._pending_count == 0 and st[]._closed:
            raise IoError.CANCELED
        return self.take_ready_batch(io.worker())
