"""Standalone GPU memory-domain and non-blocking completion bridge for Perno (`LD-6`).

Provides:
  - `PinnedMemProvider(Movable)`: host-pinned DMA memory descriptor trait.
  - `EventQueryProvider(Movable)`: strictly non-blocking GPU completion query trait.
  - `PinnedIoBuffer[Prov: PinnedMemProvider]`: implements `perno.core.traits.IoBuffer`
    with `io_domain_kind() == IoBufferDomain.GPU_PINNED` (`3`).
  - `GpuCompletionBridge`: pairs `ShardWaker` (external callback / driver thread
    completion injection) and `TickPollHook` (non-blocking poll of pending
    `EventQueryProvider` slots during `CoreShard` Step C / I.3).
"""

from std.atomic import Atomic, Ordering
from std.builtin.rebind import downcast
from std.collections import Array, List
from std.memory import (
    Allocation,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    OwnedPointer,
    Pointer,
    alloc,
    dealloc,
    forget_deinit,
)
from std.sys import align_of, inlined_assembly, size_of

from perno.core.header import IntrusiveOpHeader, OpStateCode, WorkerHandle
from perno.core.traits import IoBuffer, IoBufferDomain
from perno.core.trampoline import run_or_defer
from perno.core.waker import (
    DoorbellHandle,
    ShardWaker,
    TickPendingFn,
    TickPollHook,
    WaitNode,
)
from perno.sync.mpsc import VyukovMpscNode
from perno.sys.arch import cpu_relax


# ===-----------------------------------------------------------------------===#
# Pinned Memory & Non-Blocking Event Query Traits
# ===-----------------------------------------------------------------------===#


trait PinnedMemProvider(Movable):
    """Provider of host-pinned DMA memory visible to both CPU I/O and GPU."""

    def ptr(mut self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        ...

    def byte_len(self) -> Int:
        ...


trait EventQueryProvider(Movable):
    """Strictly non-blocking GPU completion query interface.

    Implementations MUST NEVER call blocking synchronization primitives such as
    `DeviceEvent.synchronize()` or `cudaEventSynchronize()`.
    """

    def is_ready(self) -> Bool:
        ...


# ===-----------------------------------------------------------------------===#
# PinnedIoBuffer[Prov: PinnedMemProvider] (IoBuffer Domain 3)
# ===-----------------------------------------------------------------------===#


struct PinnedIoBuffer[Prov: PinnedMemProvider](IoBuffer):
    """Wraps a `PinnedMemProvider` and implements `perno.core.traits.IoBuffer`.

    Reports `io_domain_kind() == IoBufferDomain.GPU_PINNED` (`3`) so proactors
    can route host-pinned GPU staging buffers through zero-copy DMA / I/O paths.
    """

    var _provider: MaybeUninit[Self.Prov]
    var _has_provider: Bool
    var reg_index: Int32

    def __init__(out self, var provider: Self.Prov, reg_index: Int32 = -1):
        self._provider = MaybeUninit[Self.Prov](provider^)
        self._has_provider = True
        self.reg_index = reg_index

    def __init__(out self, *, deinit move: Self):
        self._provider = MaybeUninit[Self.Prov]()
        self._has_provider = move._has_provider
        self.reg_index = move.reg_index
        if move._has_provider:
            self._provider.unsafe_write(
                move._provider.unsafe_ptr().unsafe_take_pointee()
            )
        move._provider^.unsafe_forget()

    def __deinit__(deinit self):
        if self._has_provider:
            comptime if conforms_to(Self.Prov, Deinitable):
                self._provider.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.Prov, Deinitable]
                ]().unsafe_deinit_pointee()
        self._provider^.unsafe_forget()

    @inline(.always)
    def provider_ref(ref self) -> ref[self] Self.Prov:
        return self._provider.unsafe_ptr()[]

    @inline(.always)
    def io_ptr(mut self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        return self._provider.unsafe_ptr()[].ptr()

    @inline(.always)
    def io_len(self) -> Int:
        return self._provider.unsafe_ptr()[].byte_len()

    @inline(.always)
    def io_domain_kind(self) -> IoBufferDomain:
        return IoBufferDomain.GPU_PINNED

    @inline(.always)
    def io_reg_index(self) -> Int32:
        return self.reg_index


# ===-----------------------------------------------------------------------===#
# GpuCompletionBridge (ShardWaker + Non-Blocking TickPollHook)
# ===-----------------------------------------------------------------------===#


comptime GpuPollReadyFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> Bool
comptime GpuPollDropFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> None


def _noop_gpu_ready(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Bool:
    return False


def _noop_gpu_drop(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    pass


def _q_is_ready[
    Q: EventQueryProvider
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Bool:
    return raw.unsafe_bitcast[Q]()[].is_ready()


def _q_drop[
    Q: EventQueryProvider
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var q_ptr = raw.unsafe_bitcast[Q]()
    comptime if conforms_to(Q, Deinitable):
        q_ptr.unsafe_bitcast[downcast[Q, Deinitable]]().unsafe_deinit_pointee()
    dealloc(Allocation(unsafe_owned_ptr=q_ptr, layout=Layout[Q](length=1)))


def _q_drop_inline[
    Q: EventQueryProvider
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var q_ptr = raw.unsafe_bitcast[Q]()
    comptime if conforms_to(Q, Deinitable):
        q_ptr.unsafe_bitcast[downcast[Q, Deinitable]]().unsafe_deinit_pointee()


comptime DEFAULT_GPU_POLL_INTERVAL_NS: UInt64 = UInt64(50_000)
comptime _INLINE_POLL_WORDS: Int = 8
comptime _INLINE_POLL_BYTES: Int = _INLINE_POLL_WORDS * 8


@inline(.always)
def _try_claim_gpu_completion(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
) -> Bool:
    """Atomically claims single completion by transitioning `op[].state` -> `DONE`.

    Prevents double-completion races between `TickPollHook` (`poll_pending_ptr`),
    external driver callbacks (`notify_external`), and `cancel_event(op)`.
    """
    var state_ptr = (
        Pointer(to=op[].state)
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .unsafe_bitcast[UInt8]()
    )
    var prev = Atomic[UInt8]._xchg[ordering=.acquire_release](
        state_ptr, OpStateCode.DONE.raw_value()
    )
    return prev != OpStateCode.DONE.raw_value()


@inline(.always)
def _try_arm_gpu_op_for_poll(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
) -> Bool:
    """Atomically transitions `op[].state` from `INIT` -> `SUBMITTED`.

    Returns `False` iff `op[].state` is already `DONE` (meaning a concurrent
    `notify_external(op)` or `cancel_event(op)` already claimed completion).
    """
    var state_ptr = (
        Pointer(to=op[].state)
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .unsafe_bitcast[UInt8]()
    )
    var expected = OpStateCode.INIT.raw_value()
    if Atomic[UInt8].compare_exchange[
        DType.uint8,
        success_ordering=.acquire_release,
        failure_ordering=.acquire,
    ](state_ptr, expected, OpStateCode.SUBMITTED.raw_value()):
        return True
    return expected != OpStateCode.DONE.raw_value()


def _wait_node_complete_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var wn_ptr = hdr_ptr.unsafe_bitcast[WaitNode]()
    wn_ptr[].notify_done(worker, Int64(res), res if res < 0 else Int32(0))


struct PendingGpuSlot(Copyable, Movable):
    """Single non-blocking poll slot tracked by `GpuCompletionBridge`.

    Carries 64 B inline small-buffer storage (`inline_buf`) so standard
    `EventQueryProvider`s (`MaxGpuEventPoller`, `MaxHalEventPoller`) register
    with 0 heap allocations (`alloc_spy == 0`, Gap 13.1).
    """

    var query_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var is_ready_fn: GpuPollReadyFn
    var drop_fn: GpuPollDropFn
    var op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var active: Bool
    var is_inline: Bool
    var inline_buf: Array[UInt64, _INLINE_POLL_WORDS]

    def __init__(out self):
        var dummy = MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=8
        )
        self.query_ctx = dummy
        self.is_ready_fn = _noop_gpu_ready
        self.drop_fn = _noop_gpu_drop
        self.op = MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin](
            unsafe_from_address=8
        )
        self.active = False
        self.is_inline = False
        self.inline_buf = Array[UInt64, _INLINE_POLL_WORDS](fill=UInt64(0))

    def __init__(
        out self,
        query_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        is_ready_fn: GpuPollReadyFn,
        drop_fn: GpuPollDropFn,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        active: Bool,
        is_inline: Bool = False,
    ):
        self.query_ctx = query_ctx
        self.is_ready_fn = is_ready_fn
        self.drop_fn = drop_fn
        self.op = op
        self.active = active
        self.is_inline = is_inline
        self.inline_buf = Array[UInt64, _INLINE_POLL_WORDS](fill=UInt64(0))

    @inline(.always)
    def inline_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self.inline_buf.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )


struct _DefaultEventQuery(EventQueryProvider):
    """Default sentinel `EventQueryProvider` for type-erased `GpuCompletionBridge`.
    """

    def __init__(out self):
        pass

    def is_ready(self) -> Bool:
        return False


def _bridge_tick_poll_cb[
    Q: EventQueryProvider
](
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
) -> Int:
    var bridge = ctx.unsafe_bitcast[GpuCompletionBridge[Q]]()
    return GpuCompletionBridge[Q].poll_pending_ptr(bridge, worker)


def _bridge_has_pending_cb[
    Q: EventQueryProvider
](ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Bool:
    var bridge = ctx.unsafe_bitcast[GpuCompletionBridge[Q]]()
    return bridge[].pending_count() > 0


struct _GpuBridgeState(Defaultable, Deinitable, not Movable):
    """Thread-safe shared slot table & counters owned by `GpuCompletionBridge`.

    Protected by a lightweight spinlock so external driver threads calling
    `notify_external(op)` synchronously deactivate any matching `PendingGpuSlot`
    before waking the shard, and `register_poll_raw` atomically CAS-arms
    `INIT -> SUBMITTED` and inserts under the same lock.
    """

    var _lock: Atomic[UInt8]
    var _slots: List[PendingGpuSlot]
    var _active_count: Atomic[Int]
    var _total_polled_ready: Int
    var _total_external_wakes: Atomic[Int]

    def __init__(out self):
        self._lock = Atomic[UInt8](0)
        self._slots = List[PendingGpuSlot](capacity=16)
        self._active_count = Atomic[Int](0)
        self._total_polled_ready = 0
        self._total_external_wakes = Atomic[Int](0)

    def __init__(out self, initial_capacity: Int):
        self._lock = Atomic[UInt8](0)
        self._slots = List[PendingGpuSlot](capacity=initial_capacity)
        self._active_count = Atomic[Int](0)
        self._total_polled_ready = 0
        self._total_external_wakes = Atomic[Int](0)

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

    def _insert_slot_locked(mut self, var slot: PendingGpuSlot) -> Int:
        for i in range(len(self._slots)):
            if not self._slots[i].active:
                self._slots[i] = slot^
                _ = self._active_count.fetch_add[ordering=Ordering.release](1)
                return i
        var idx = len(self._slots)
        self._slots.append(slot^)
        _ = self._active_count.fetch_add[ordering=Ordering.release](1)
        return idx

    def __deinit__(deinit self):
        var base = self._slots.unsafe_ptr()
        for i in range(len(self._slots)):
            var sp = base.unsafe_offset(i)
            if sp[].active:
                var drop_fn = sp[].drop_fn
                var q_ctx = sp[].query_ctx
                if sp[].is_inline:
                    q_ctx = sp[].inline_ptr()
                sp[].active = False
                sp[].is_inline = False
                drop_fn(q_ctx)


struct GpuCompletionBridge[Q: EventQueryProvider = _DefaultEventQuery](
    Deinitable, not Movable
):
    """Pairs `ShardWaker` (external wake) and `TickPollHook` (Step C non-blocking poll).

    Two completion pathways for GPU work on a `CoreShard`:
      1. External callback / driver thread pushes an intrusive `IntrusiveOpHeader`
         or `VyukovMpscNode` via `notify_external(...)` / `waker`.
      2. Non-blocking `TickPollHook` polls pending `EventQueryProvider` slots
         during `CoreShard` Step C and Step I.3 and dispatches ready operations
         via `run_or_defer(worker, op, 0, 0)`.
    """

    var waker: ShardWaker
    var _state: OwnedPointer[_GpuBridgeState]
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(out self, waker: ShardWaker, initial_capacity: Int = 16):
        self.waker = waker.copy()

        def _mk_state() {imm initial_capacity} -> _GpuBridgeState:
            return _GpuBridgeState(initial_capacity)

        self._state = OwnedPointer[_GpuBridgeState](init_with=_mk_state)
        self._pin = None

    @inline(.always)
    def _ensure_pinned(mut self):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def pending_count(self) -> Int:
        return self._state[]._active_count.load[ordering=Ordering.acquire]()

    @inline(.always)
    def total_polled_ready(self) -> Int:
        return self._state[]._total_polled_ready

    @inline(.always)
    def total_external_wakes(self) -> Int:
        return self._state[]._total_external_wakes.load[
            ordering=Ordering.acquire
        ]()

    @inline(.always)
    def notify_external(
        self, op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ):
        """Injects an intrusive operation from a GPU host callback thread (single-completion guarded).

        Atomically claims `op` (`-> DONE`) and synchronously deactivates any
        matching `PendingGpuSlot` BEFORE waking the shard, preventing stale-slot
        UAF on freed ops and completion theft on reused ops.
        """
        if not _try_claim_gpu_completion(op):
            return
        var st = self._state.ptr().unsafe_mut_cast[True]()
        var target_addr = Int(op)
        while True:
            var found = False
            var drop_fn: GpuPollDropFn = _noop_gpu_drop
            var q_ctx = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=8
            )
            st[]._acquire_lock()
            if st[]._active_count.load[ordering=Ordering.relaxed]() > 0:
                var base = st[]._slots.unsafe_ptr()
                for i in range(len(st[]._slots)):
                    var sp = base.unsafe_offset(i)
                    if sp[].active and Int(sp[].op) == target_addr:
                        drop_fn = sp[].drop_fn
                        if sp[].is_inline:
                            drop_fn(sp[].inline_ptr())
                            drop_fn = _noop_gpu_drop
                            sp[].is_inline = False
                        else:
                            q_ctx = sp[].query_ctx
                        sp[].active = False
                        _ = st[]._active_count.fetch_sub[
                            ordering=Ordering.release
                        ](1)
                        found = True
                        break
            st[]._release_lock()
            if not found:
                break
            drop_fn(q_ctx)
        _ = st[]._total_external_wakes.fetch_add[ordering=Ordering.release](1)
        self.waker.wake_header(op)

    @inline(.always)
    def notify_external_node(
        self, node: MutPointer[VyukovMpscNode, MutUnsafeUntrackedOrigin]
    ):
        """Injects a raw `VyukovMpscNode` from an external callback thread."""
        var st = self._state.ptr().unsafe_mut_cast[True]()
        _ = st[]._total_external_wakes.fetch_add[ordering=Ordering.release](1)
        self.waker.wake_with_node(node)

    @inline(.always)
    def doorbell(self) -> DoorbellHandle:
        """Returns the shard's `DoorbellHandle` for cross-thread GPU wakeups."""
        return self.waker.doorbell.copy()

    def as_tick_poll_hook(
        mut self,
        pending_poll_interval_ns: UInt64 = DEFAULT_GPU_POLL_INTERVAL_NS,
    ) -> TickPollHook:
        """Builds a `TickPollHook` bound to this pinned `GpuCompletionBridge`.

        Advertises `pending_poll_interval_ns` while `pending_count() > 0` so
        parked shards never hang indefinitely on poll-only GPU ops (Gap 13.1).
        """
        self._ensure_pinned()
        var ctx_ptr = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        return TickPollHook(
            _bridge_tick_poll_cb[Self.Q],
            Optional(ctx_ptr),
            pending_poll_interval_ns,
            Optional[TickPendingFn](_bridge_has_pending_cb[Self.Q]),
        )

    @inline(.always)
    def tick_poll_hook(
        mut self,
        pending_poll_interval_ns: UInt64 = DEFAULT_GPU_POLL_INTERVAL_NS,
    ) -> TickPollHook:
        """Alias for `as_tick_poll_hook(pending_poll_interval_ns)`."""
        return self.as_tick_poll_hook(pending_poll_interval_ns)

    def register_poll_raw(
        mut self,
        is_ready_fn: GpuPollReadyFn,
        query_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        drop_fn: GpuPollDropFn = _noop_gpu_drop,
    ) -> Int:
        """Registers a non-owning or custom-managed non-blocking poll slot (0 allocs if slot free).

        Atomically CAS-transitions `op[].state` (`INIT -> SUBMITTED`) under the
        bridge lock so a concurrent `notify_external(op)` (`-> DONE`) can never
        be clobbered or race slot insertion. If `op` is already `DONE`, drops
        `query_ctx` immediately and returns `-1`.
        """
        self._ensure_pinned()
        var st = self._state.ptr().unsafe_mut_cast[True]()
        st[]._acquire_lock()
        if not _try_arm_gpu_op_for_poll(op):
            st[]._release_lock()
            drop_fn(query_ctx)
            return -1
        var slot = PendingGpuSlot(
            query_ctx=query_ctx,
            is_ready_fn=is_ready_fn,
            drop_fn=drop_fn,
            op=op,
            active=True,
        )
        var idx = st[]._insert_slot_locked(slot^)
        st[]._release_lock()
        return idx

    def cancel_event(
        mut self, op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ) -> Bool:
        """Cancels and removes any active poll slot registered for `op`.

        Atomically marks `op[].state = DONE` so a racing `notify_external(op)`
        cannot fire after cancellation, drops the slot's `EventQueryProvider`,
        and returns `True` if at least one active slot was removed.
        """
        self._ensure_pinned()
        var st = self._state.ptr().unsafe_mut_cast[True]()
        var target_addr = Int(op)
        var removed = False
        while True:
            var found = False
            var drop_fn: GpuPollDropFn = _noop_gpu_drop
            var q_ctx = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=8
            )
            st[]._acquire_lock()
            var base = st[]._slots.unsafe_ptr()
            for i in range(len(st[]._slots)):
                var sp = base.unsafe_offset(i)
                if sp[].active and Int(sp[].op) == target_addr:
                    if not removed:
                        _ = _try_claim_gpu_completion(op)
                    drop_fn = sp[].drop_fn
                    if sp[].is_inline:
                        drop_fn(sp[].inline_ptr())
                        drop_fn = _noop_gpu_drop
                        sp[].is_inline = False
                    else:
                        q_ctx = sp[].query_ctx
                    sp[].active = False
                    _ = st[]._active_count.fetch_sub[ordering=Ordering.release](
                        1
                    )
                    found = True
                    removed = True
                    break
            st[]._release_lock()
            if not found:
                break
            drop_fn(q_ctx)
        return removed

    def register_event(
        mut self,
        var query: Self.Q,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ):
        """Registers an owned `Self.Q: EventQueryProvider` for Step C polling.
        """
        _ = self.register_poll[Self.Q](query^, op)

    def register_poll[
        P: EventQueryProvider
    ](
        mut self,
        var query: P,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ) -> Int:
        """Registers an owned `P: EventQueryProvider` for Step C polling.

        Uses inline 64 B slot storage when `size_of[P]() <= 64 and
        align_of[P]() <= 8` (`alloc_spy == 0`, Gap 13.1), falling back to heap
        allocation only for oversized pollers.
        """
        self._ensure_pinned()
        comptime if size_of[P]() <= _INLINE_POLL_BYTES and align_of[P]() <= 8:
            var st = self._state.ptr().unsafe_mut_cast[True]()
            st[]._acquire_lock()
            if not _try_arm_gpu_op_for_poll(op):
                st[]._release_lock()
                _q_drop_inline[P](
                    Pointer(to=query)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                forget_deinit(query^)
                return -1
            var dummy = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=8
            )
            var slot = PendingGpuSlot(
                query_ctx=dummy,
                is_ready_fn=_q_is_ready[P],
                drop_fn=_q_drop_inline[P],
                op=op,
                active=True,
                is_inline=True,
            )
            var idx = st[]._insert_slot_locked(slot^)
            var sp = st[]._slots.unsafe_ptr().unsafe_offset(idx)
            var dst_ptr = sp[].inline_ptr().unsafe_bitcast[P]()
            dst_ptr.unsafe_write(query^)
            st[]._release_lock()
            return idx
        else:
            var qa = alloc(Layout[P](length=1))
            var qp = qa.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            qp.unsafe_write(query^)
            _ = qa^.unsafe_leak()
            return self.register_poll_raw(
                _q_is_ready[P],
                qp.unsafe_bitcast[NoneType](),
                op,
                _q_drop[P],
            )

    def register_poll_wait[
        P: EventQueryProvider
    ](
        mut self,
        var query: P,
        wait_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    ) -> Int:
        """Registers an `EventQueryProvider` that signals `wait_node` when ready.
        """
        wait_node[].header.reset(
            wait_node[].header.op_kind, _wait_node_complete_cb
        )
        wait_node[].header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wait_node[].header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return self.register_poll[P](query^, hdr_ptr)

    @staticmethod
    def poll_pending_ptr(
        bridge: MutPointer[Self, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ) -> Int:
        """Pointer-dispatched non-blocking poll preventing `-O3` `mut self` copy-back.
        """
        var st = bridge[]._state.ptr().unsafe_mut_cast[True]()
        if st[]._active_count.load[ordering=Ordering.acquire]() == 0:
            return 0
        var completed = 0
        var i = 0
        while True:
            var has_ready = False
            var claimed = False
            var op_ptr = MutPointer[
                IntrusiveOpHeader, MutUnsafeUntrackedOrigin
            ](unsafe_from_address=8)
            var drop_fn: GpuPollDropFn = _noop_gpu_drop
            var q_ctx = MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=8
            )

            st[]._acquire_lock()
            var n = len(st[]._slots)
            var base = st[]._slots.unsafe_ptr()
            while i < n:
                var sp = base.unsafe_offset(i)
                if sp[].active:
                    var ready_fn = sp[].is_ready_fn
                    var cur_ctx = sp[].query_ctx
                    if sp[].is_inline:
                        cur_ctx = sp[].inline_ptr()
                    if ready_fn(cur_ctx):
                        op_ptr = sp[].op
                        drop_fn = sp[].drop_fn
                        if sp[].is_inline:
                            drop_fn(cur_ctx)
                            drop_fn = _noop_gpu_drop
                            sp[].is_inline = False
                        else:
                            q_ctx = cur_ctx
                        sp[].active = False
                        _ = st[]._active_count.fetch_sub[
                            ordering=Ordering.release
                        ](1)
                        claimed = _try_claim_gpu_completion(op_ptr)
                        if claimed:
                            st[]._total_polled_ready += 1
                        has_ready = True
                        i += 1
                        break
                i += 1
            st[]._release_lock()

            if not has_ready:
                break

            drop_fn(q_ctx)
            if claimed:
                completed += 1
                run_or_defer(worker, op_ptr, Int32(0), UInt32(0))
        return completed

    def poll_pending(mut self, mut worker: WorkerHandle) -> Int:
        """Non-blocking poll of all active `EventQueryProvider` slots.

        Called by `CoreShard` Step C and Step I.3 via `TickPollHook`.
        """
        self._ensure_pinned()
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](self_ptr.unsafe_bitcast[NoneType]())
        return Self.poll_pending_ptr(self_ptr, worker)

    def __deinit__(deinit self):
        pass
