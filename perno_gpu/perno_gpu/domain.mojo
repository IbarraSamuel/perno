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

from std.atomic import Atomic
from std.builtin.rebind import downcast
from std.collections import List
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
)
from std.sys import inlined_assembly

from perno.core.header import IntrusiveOpHeader, OpStateCode, WorkerHandle
from perno.core.traits import IoBuffer, IoBufferDomain
from perno.core.trampoline import run_or_defer
from perno.core.waker import ShardWaker, TickPollHook, WaitNode
from perno.sync.mpsc import VyukovMpscNode


# ===-----------------------------------------------------------------------===#
# Pinned Memory & Non-Blocking Event Query Traits
# ===-----------------------------------------------------------------------===#


trait PinnedMemProvider(Movable):
    """Provider of host-pinned DMA memory visible to both CPU I/O and GPU."""

    def ptr(mut self) -> MutPointer[UInt8, MutUntrackedOrigin]:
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
    def io_ptr(mut self) -> MutPointer[UInt8, MutUntrackedOrigin]:
        return self._provider.unsafe_ptr()[].ptr()

    @inline(.always)
    def io_len(self) -> Int:
        return self._provider.unsafe_ptr()[].byte_len()

    @inline(.always)
    def io_domain_kind(self) -> UInt8:
        return IoBufferDomain.GPU_PINNED

    @inline(.always)
    def io_reg_index(self) -> Int32:
        return self.reg_index


# ===-----------------------------------------------------------------------===#
# GpuCompletionBridge (ShardWaker + Non-Blocking TickPollHook)
# ===-----------------------------------------------------------------------===#


comptime GpuPollReadyFn = def(MutOpaquePointer[MutUntrackedOrigin]) thin -> Bool
comptime GpuPollDropFn = def(MutOpaquePointer[MutUntrackedOrigin]) thin -> None


def _noop_gpu_ready(ctx: MutOpaquePointer[MutUntrackedOrigin]) -> Bool:
    return False


def _noop_gpu_drop(ctx: MutOpaquePointer[MutUntrackedOrigin]):
    pass


def _q_is_ready[
    Q: EventQueryProvider
](raw: MutOpaquePointer[MutUntrackedOrigin]) -> Bool:
    return raw.unsafe_bitcast[Q]()[].is_ready()


def _q_drop[Q: EventQueryProvider](raw: MutOpaquePointer[MutUntrackedOrigin]):
    var q_ptr = raw.unsafe_bitcast[Q]()
    comptime if conforms_to(Q, Deinitable):
        q_ptr.unsafe_bitcast[downcast[Q, Deinitable]]().unsafe_deinit_pointee()
    dealloc(Allocation(unsafe_owned_ptr=q_ptr, layout=Layout[Q](length=1)))


@inline(.always)
def _try_claim_gpu_completion(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
) -> Bool:
    """Atomically claims single completion by transitioning `op[].state` -> `DONE`.

    Prevents double-completion races between `TickPollHook` (`poll_pending_ptr`),
    external driver callbacks (`notify_external`), and `cancel_event(op)`.
    """
    var state_ptr = Pointer(to=op[].state).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var prev = Atomic[UInt8]._xchg[ordering=.acquire_release](
        state_ptr, OpStateCode.DONE
    )
    return prev != OpStateCode.DONE


def _wait_node_complete_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var wn_ptr = hdr_ptr.unsafe_bitcast[WaitNode]()
    wn_ptr[].notify_done(worker, Int64(res), res if res < 0 else Int32(0))


@fieldwise_init
struct PendingGpuSlot(Copyable, Movable):
    """Single non-blocking poll slot tracked by `GpuCompletionBridge`."""

    var query_ctx: MutOpaquePointer[MutUntrackedOrigin]
    var is_ready_fn: GpuPollReadyFn
    var drop_fn: GpuPollDropFn
    var op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    var active: Bool

    def __init__(out self):
        var dummy = MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8)
        self.query_ctx = dummy
        self.is_ready_fn = _noop_gpu_ready
        self.drop_fn = _noop_gpu_drop
        self.op = MutPointer[IntrusiveOpHeader, MutUntrackedOrigin](
            unsafe_from_address=8
        )
        self.active = False


struct _DefaultEventQuery(EventQueryProvider):
    """Default sentinel `EventQueryProvider` for type-erased `GpuCompletionBridge`.
    """

    def __init__(out self):
        pass

    def is_ready(self) -> Bool:
        return False


def _bridge_tick_poll_cb[
    Q: EventQueryProvider
](ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle,) -> Int:
    var bridge = ctx.unsafe_bitcast[GpuCompletionBridge[Q]]()
    return GpuCompletionBridge[Q].poll_pending_ptr(bridge, worker)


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
    var _slots: List[PendingGpuSlot]
    var _active_count: Int
    var _total_polled_ready: Int
    var _total_external_wakes: OwnedPointer[Atomic[Int]]
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

    def __init__(out self, waker: ShardWaker, initial_capacity: Int = 16):
        self.waker = waker.copy()
        self._slots = List[PendingGpuSlot](capacity=initial_capacity)
        self._active_count = 0
        self._total_polled_ready = 0

        def _mk_zero() -> Atomic[Int]:
            return Atomic[Int](0)

        self._total_external_wakes = OwnedPointer[Atomic[Int]](
            init_with=_mk_zero
        )
        self._pin = None

    @inline(.always)
    def _ensure_pinned(mut self):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    @inline(.always)
    def pending_count(self) -> Int:
        return self._active_count

    @inline(.always)
    def total_polled_ready(self) -> Int:
        return self._total_polled_ready

    @inline(.always)
    def total_external_wakes(self) -> Int:
        return self._total_external_wakes[].load[ordering=.acquire]()

    @inline(.always)
    def notify_external(
        self, op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        """Injects an intrusive operation from a GPU host callback thread (single-completion guarded).
        """
        if not _try_claim_gpu_completion(op):
            return
        _ = (
            self._total_external_wakes.ptr()
            .unsafe_mut_cast[True]()[]
            .fetch_add[ordering=.release](1)
        )
        self.waker.wake_header(op)

    @inline(.always)
    def notify_external_node(
        self, node: MutPointer[VyukovMpscNode, MutUntrackedOrigin]
    ):
        """Injects a raw `VyukovMpscNode` from an external callback thread."""
        _ = (
            self._total_external_wakes.ptr()
            .unsafe_mut_cast[True]()[]
            .fetch_add[ordering=.release](1)
        )
        self.waker.wake_with_node(node)

    def as_tick_poll_hook(mut self) -> TickPollHook:
        """Builds a `TickPollHook` bound to this pinned `GpuCompletionBridge`.
        """
        self._ensure_pinned()
        var ctx_ptr = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        return TickPollHook(_bridge_tick_poll_cb[Self.Q], Optional(ctx_ptr))

    @inline(.always)
    def tick_poll_hook(mut self) -> TickPollHook:
        """Alias for `as_tick_poll_hook()`."""
        return self.as_tick_poll_hook()

    def _insert_slot(mut self, var slot: PendingGpuSlot) -> Int:
        for i in range(len(self._slots)):
            if not self._slots[i].active:
                self._slots[i] = slot^
                self._active_count += 1
                return i
        var idx = len(self._slots)
        self._slots.append(slot^)
        self._active_count += 1
        return idx

    def register_poll_raw(
        mut self,
        is_ready_fn: GpuPollReadyFn,
        query_ctx: MutOpaquePointer[MutUntrackedOrigin],
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        drop_fn: GpuPollDropFn = _noop_gpu_drop,
    ) -> Int:
        """Registers a non-owning or custom-managed non-blocking poll slot (0 allocs if slot free).
        """
        self._ensure_pinned()
        if op[].state == OpStateCode.INIT:
            op[].state = OpStateCode.SUBMITTED
        var slot = PendingGpuSlot(
            query_ctx=query_ctx,
            is_ready_fn=is_ready_fn,
            drop_fn=drop_fn,
            op=op,
            active=True,
        )
        return self._insert_slot(slot^)

    def cancel_event(
        mut self, op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ) -> Bool:
        """Cancels and removes any active poll slot registered for `op`.

        Atomically marks `op[].state = DONE` so a racing `notify_external(op)`
        cannot fire after cancellation, drops the slot's `EventQueryProvider`,
        and returns `True` if at least one active slot was removed.
        """
        self._ensure_pinned()
        var target_addr = Int(op)
        var removed = False
        for i in range(len(self._slots)):
            if self._slots[i].active and Int(self._slots[i].op) == target_addr:
                if not removed:
                    _ = _try_claim_gpu_completion(op)
                var drop_fn = self._slots[i].drop_fn
                var q_ctx = self._slots[i].query_ctx
                self._slots[i].active = False
                self._active_count -= 1
                drop_fn(q_ctx)
                removed = True
        return removed

    def register_event(
        mut self,
        var query: Self.Q,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ):
        """Registers an owned `Self.Q: EventQueryProvider` for Step C polling.
        """
        _ = self.register_poll[Self.Q](query^, op)

    def register_poll[
        P: EventQueryProvider
    ](
        mut self,
        var query: P,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ) -> Int:
        """Registers an owned `P: EventQueryProvider` to be polled during `CoreShard` Step C.
        """
        self._ensure_pinned()
        var qa = alloc(Layout[P](length=1))
        var qp = qa.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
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
        wait_node: MutPointer[WaitNode, MutUntrackedOrigin],
    ) -> Int:
        """Registers an `EventQueryProvider` that signals `wait_node` when ready.
        """
        wait_node[].header.reset(
            wait_node[].header.op_kind, _wait_node_complete_cb
        )
        wait_node[].header.state = OpStateCode.SUBMITTED
        var hdr_ptr = Pointer(to=wait_node[].header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        return self.register_poll[P](query^, hdr_ptr)

    @staticmethod
    def poll_pending_ptr(
        bridge: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ) -> Int:
        """Pointer-dispatched non-blocking poll preventing `-O3` `mut self` copy-back.
        """
        if bridge[]._active_count == 0:
            return 0
        var completed = 0
        var n = len(bridge[]._slots)
        for i in range(n):
            if not bridge[]._slots[i].active:
                continue
            var ready_fn = bridge[]._slots[i].is_ready_fn
            var q_ctx = bridge[]._slots[i].query_ctx
            if ready_fn(q_ctx):
                var op_ptr = bridge[]._slots[i].op
                var drop_fn = bridge[]._slots[i].drop_fn
                bridge[]._slots[i].active = False
                bridge[]._active_count -= 1
                drop_fn(q_ctx)
                if _try_claim_gpu_completion(op_ptr):
                    bridge[]._total_polled_ready += 1
                    completed += 1
                    run_or_defer(worker, op_ptr, Int32(0), UInt32(0))
        return completed

    def poll_pending(mut self, mut worker: WorkerHandle) -> Int:
        """Non-blocking poll of all active `EventQueryProvider` slots.

        Called by `CoreShard` Step C and Step I.3 via `TickPollHook`.
        """
        self._ensure_pinned()
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](self_ptr.unsafe_bitcast[NoneType]())
        return Self.poll_pending_ptr(self_ptr, worker)

    def __deinit__(deinit self):
        for i in range(len(self._slots)):
            if self._slots[i].active:
                var drop_fn = self._slots[i].drop_fn
                var q_ctx = self._slots[i].query_ctx
                self._slots[i].active = False
                drop_fn(q_ctx)
