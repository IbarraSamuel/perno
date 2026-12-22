"""MAX GPU host-pinned buffer and non-blocking `CompletionFlag` bridge (`LD-6`).

Interface-aligned 1:1 with `max.gpu.host.{HostBuffer, CompletionFlag}` from
`max/mojo/max/_driver/max_license/device_context_dispatch/{host_buffer,host_types}.mojo`:
  - `MaxHostBuffer[dtype]` mirrors `max.gpu.host.HostBuffer[dtype]`
    (`unsafe_ptr()`, `__len__()`, `as_span()`, `__getitem__()`, `__setitem__()`).
  - `MaxCompletionFlag` mirrors `max.gpu.host.CompletionFlag`
    (`load() -> UInt64`, `signal(value: UInt64)`, `reset()`).
  - `MaxPinnedIoBuffer` implements `PinnedMemProvider` and `perno.core.traits.IoBuffer`
    (`io_domain_kind() == IoBufferDomain.GPU_PINNED == 3`).
  - `MaxGpuEventPoller` implements `EventQueryProvider` by polling a
    `CompletionFlag` (`load() >= target_value`) in strictly non-blocking fashion
    — NEVER calling `DeviceEvent.synchronize()`, which would stall the `CoreShard`
    reactor thread.

Compiles and executes cleanly on Mojo-only hosts (where `max.mojoc` is absent)
while allowing zero-overhead wrapping of live `max.gpu.host.HostBuffer` /
`max.gpu.host.CompletionFlag` handles via raw pointer + refcount retain/release
hooks or `max_bridge` adapters on GPU-enabled hosts (`perno_gpu/pixi.toml`).
"""

from std.atomic import Atomic, Ordering
from std.collections import List
from std.memory import (
    Allocation,
    ArcPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.memory.alloc import Alignment
from std.sys import size_of

from perno.core.error import IoError
from perno.core.header import IntrusiveOpHeader
from perno.core.traits import IoBuffer, IoBufferDomain
from perno_gpu.domain import (
    EventQueryProvider,
    GpuCompletionBridge,
    PinnedMemProvider,
)


# ===-----------------------------------------------------------------------===#
# Interface-Aligned `HostBuffer` & `CompletionFlag` Handles
# ===-----------------------------------------------------------------------===#


comptime HOST_DMA_ALIGN = Alignment.of_bytes[4096]()


struct _PinnedSlabBox(Movable):
    var alloc_handle: Allocation[UInt8, alignment=HOST_DMA_ALIGN]
    var byte_len: Int

    def __init__(out self, byte_len: Int):
        var alloc_bytes = byte_len if byte_len > 0 else 1
        self.alloc_handle = alloc(
            Layout[UInt8, alignment=HOST_DMA_ALIGN](length=alloc_bytes)
        )
        self.byte_len = byte_len
        var p = self.alloc_handle.unsafe_ptr()
        for i in range(alloc_bytes):
            p[unsafe_offset=i] = 0

    def __deinit__(deinit self):
        dealloc(self.alloc_handle^)


struct MaxHostBuffer[dtype: DType = DType.uint8](Copyable, Movable, Sized):
    """Host-pinned buffer handle interface-aligned with `max.gpu.host.HostBuffer[dtype]`.
    """

    comptime _HostPtr = MutPointer[Scalar[Self.dtype], MutUnsafeUntrackedOrigin]

    var _inner: ArcPointer[_PinnedSlabBox]
    var _ptr: Self._HostPtr
    var _num_elems: Int

    def __init__(out self, size: Int):
        var n = size if size > 0 else 0
        var nbytes = n * size_of[Self.dtype]()
        var box = ArcPointer(_PinnedSlabBox(nbytes))
        var raw = (
            box[]
            .alloc_handle.unsafe_ptr()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        self._inner = box^
        self._ptr = raw.unsafe_bitcast[Scalar[Self.dtype]]()
        self._num_elems = n

    @inline(.always)
    def unsafe_ptr(self) -> Self._HostPtr:
        """Returns the host-pinned pointer (mirrors `HostBuffer.unsafe_ptr`)."""
        return self._ptr

    @inline(.always)
    def __len__(self) -> Int:
        """Returns element count (mirrors `HostBuffer.__len__`)."""
        return self._num_elems

    @inline(.always)
    def byte_len(self) -> Int:
        return self._num_elems * size_of[Self.dtype]()

    @inline(.always)
    def __getitem__(self, idx: Int) -> Scalar[Self.dtype]:
        return self._ptr[unsafe_offset=idx]

    @inline(.always)
    def __setitem__(self, idx: Int, val: Scalar[Self.dtype]):
        self._ptr[unsafe_offset=idx] = val

    @inline(.always)
    def as_span(ref self) -> Span[Scalar[Self.dtype], origin_of(self)]:
        return Span[Scalar[Self.dtype], origin_of(self)](
            unsafe_ptr=self._ptr.unsafe_mut_cast[
                origin_of(self).mut
            ]().unsafe_origin_cast[origin_of(self)](),
            length=self._num_elems,
        )


struct _CompletionFlagState(Defaultable, Movable):
    var value: Atomic[UInt64]

    def __init__(out self):
        self.value = Atomic[UInt64](0)

    def __init__(out self, *, deinit move: Self):
        self.value = Atomic[UInt64](move.value.load[ordering=.relaxed]())


struct MaxCompletionFlag(Copyable, Defaultable, Movable):
    """Non-blocking completion flag interface-aligned with `max.gpu.host.CompletionFlag`.

    Uses `.acquire` on `load()` and `.release` on `signal()`
    matching `max/mojo/max/_driver/max_license/device_context_dispatch/host_types.mojo`.
    """

    var _inner: ArcPointer[_CompletionFlagState]

    def __init__(out self):
        self._inner = ArcPointer(_CompletionFlagState())

    @inline(.always)
    def load(self) -> UInt64:
        """Non-blocking acquire load (mirrors `CompletionFlag.load()`)."""
        return self._inner[].value.load[ordering=.acquire]()

    @inline(.always)
    def signal(self, value: UInt64):
        """Release store of `value` (mirrors `CompletionFlag.signal(value)`)."""
        self._inner[].value.store[ordering=.release](value)

    @inline(.always)
    def reset(self):
        """Resets flag back to 0 (mirrors `CompletionFlag.reset()`)."""
        self._inner[].value.store[ordering=.release](UInt64(0))


# ===-----------------------------------------------------------------------===#
# MaxPinnedIoBuffer & MaxGpuEventPoller
# ===-----------------------------------------------------------------------===#


comptime MaxReleaseHookFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> None
comptime MaxFlagLoadFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> UInt64


def _noop_release_hook(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    pass


def _arc_slab_release(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var arc_ptr = ctx.unsafe_bitcast[ArcPointer[_PinnedSlabBox]]()
    _ = arc_ptr.unsafe_take_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=arc_ptr,
            layout=Layout[ArcPointer[_PinnedSlabBox]](length=1),
        )
    )


struct MaxPinnedIoBuffer(Deinitable, IoBuffer, PinnedMemProvider):
    """Wraps a `MaxHostBuffer[dtype]` (or live `max.gpu.host.HostBuffer`) as a Perno `IoBuffer`.

    Implements both `PinnedMemProvider` and `perno.core.traits.IoBuffer` with
    `io_domain_kind() == IoBufferDomain.GPU_PINNED` (`3`). Retains buffer ownership
    until `MaxPinnedIoBuffer` is dropped so async network/disk DMA remains valid.
    """

    var _ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var _byte_len: Int
    var _reg_index: Int32
    var _owner_ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _release_fn: MaxReleaseHookFn

    def __init__(
        out self,
        ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        byte_len: Int,
        reg_index: Int32 = -1,
        owner_ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]] = None,
        release_fn: MaxReleaseHookFn = _noop_release_hook,
    ):
        self._ptr = ptr
        self._byte_len = byte_len
        self._reg_index = reg_index
        self._owner_ctx = owner_ctx
        self._release_fn = release_fn

    @staticmethod
    def from_host_buffer[
        dtype: DType
    ](buf: MaxHostBuffer[dtype], reg_index: Int32 = -1) -> MaxPinnedIoBuffer:
        """Wraps a `MaxHostBuffer[dtype]`, retaining a refcounted handle."""
        var arc_alloc = alloc(Layout[ArcPointer[_PinnedSlabBox]](length=1))
        var arc_ptr = arc_alloc.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        arc_ptr.unsafe_write(buf._inner.copy())
        _ = arc_alloc^.unsafe_leak()
        return MaxPinnedIoBuffer(
            ptr=buf.unsafe_ptr().unsafe_bitcast[UInt8](),
            byte_len=buf.byte_len(),
            reg_index=reg_index,
            owner_ctx=Optional(arc_ptr.unsafe_bitcast[NoneType]()),
            release_fn=_arc_slab_release,
        )

    def __init__(out self, *, deinit move: Self):
        self._ptr = move._ptr
        self._byte_len = move._byte_len
        self._reg_index = move._reg_index
        self._owner_ctx = move._owner_ctx
        self._release_fn = move._release_fn

    def __deinit__(deinit self):
        if case .some(ctx) = self._owner_ctx:
            self._release_fn(ctx)

    @inline(.always)
    def ptr(mut self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        return self._ptr

    @inline(.always)
    def byte_len(self) -> Int:
        return self._byte_len

    @inline(.always)
    def io_ptr(mut self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        return self._ptr

    @inline(.always)
    def io_len(self) -> Int:
        return self._byte_len

    @inline(.always)
    def io_domain_kind(self) -> IoBufferDomain:
        return IoBufferDomain.GPU_PINNED

    @inline(.always)
    def io_reg_index(self) -> Int32:
        return self._reg_index


struct MaxGpuEventPoller(Deinitable, EventQueryProvider):
    """Non-blocking `EventQueryProvider` polling a `CompletionFlag` via `load()`.

    Strictly non-blocking (`is_ready()` checks `flag.load() >= target_value`).
    NEVER calls `DeviceEvent.synchronize()`, preventing reactor stalls.
    """

    var _flag: Optional[MaxCompletionFlag]
    var _load_fn: Optional[MaxFlagLoadFn]
    var _ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _release_fn: MaxReleaseHookFn
    var _owns_ctx: Bool
    var target_value: UInt64

    def __init__(
        out self,
        flag: MaxCompletionFlag,
        target_value: UInt64 = 1,
    ):
        self._flag = Optional(flag.copy())
        self._load_fn = None
        self._ctx = None
        self._release_fn = _noop_release_hook
        self._owns_ctx = False
        self.target_value = target_value

    def __init__(
        out self,
        load_fn: MaxFlagLoadFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        target_value: UInt64 = 1,
        release_fn: MaxReleaseHookFn = _noop_release_hook,
        owns_ctx: Bool = False,
    ):
        """Constructs a non-blocking poller over an external `CompletionFlag.load` thunk.
        """
        self._flag = None
        self._load_fn = Optional(load_fn)
        self._ctx = Optional(ctx)
        self._release_fn = release_fn
        self._owns_ctx = owns_ctx
        self.target_value = target_value

    def __init__(out self, *, deinit move: Self):
        self._flag = move._flag^
        self._load_fn = move._load_fn
        self._ctx = move._ctx
        self._release_fn = move._release_fn
        self._owns_ctx = move._owns_ctx
        self.target_value = move.target_value

    def __deinit__(deinit self):
        if self._owns_ctx:
            if case .some(c) = self._ctx:
                self._release_fn(c)

    @inline(.always)
    def current_value(self) -> UInt64:
        if case .some(ref f) = self._flag:
            return f.load()
        if case .some(lfn) = self._load_fn:
            if case .some(c) = self._ctx:
                return lfn(c)
        return 0

    @inline(.always)
    def is_ready(self) -> Bool:
        """Strictly non-blocking `CompletionFlag.load() >= target_value` poll.
        """
        return self.current_value() >= self.target_value


# ===-----------------------------------------------------------------------===#
# Gap 13.1: True MAX Directionality (Host->GPU Gate + GPU->Host HAL/CUDA)
# ===-----------------------------------------------------------------------===#


struct HostToGpuGate(Copyable, Defaultable, Movable):
    """Host->GPU release gate matching real MAX `max.gpu.host.CompletionFlag`.

    In MAX (`device_context_dispatch/host_types.mojo:357-376`,
    `hal/extensions/completion_flag.mojo:94`), `CompletionFlag` is a 64-bit
    flag that **the host signals** (`signal_release(seq)`) and a **GPU stream
    or pre-enqueued `DeviceGraph` waits on** (`DeviceStream.wait_for_flag`).

    This enables pre-enqueueing GPU graph replays ahead of time and releasing
    them with sub-microsecond latency the instant the final network packet or
    batch item arrives on a Perno `CoreShard`.
    """

    var _flag: MaxCompletionFlag

    def __init__(out self):
        self._flag = MaxCompletionFlag()

    def __init__(out self, flag: MaxCompletionFlag):
        self._flag = flag.copy()

    @inline(.always)
    def signal_release(self, seq: UInt64 = 1):
        """Host signals the GPU queue / pre-enqueued `DeviceGraph` to proceed.
        """
        self._flag.signal(seq)

    @inline(.always)
    def current_seq(self) -> UInt64:
        """Returns the last sequence value signaled by the host."""
        return self._flag.load()

    @inline(.always)
    def is_released(self, target_seq: UInt64 = 1) -> Bool:
        return self._flag.load() >= target_seq

    @inline(.always)
    def reset(self):
        self._flag.reset()

    @inline(.always)
    def raw_flag(self) -> MaxCompletionFlag:
        return self._flag.copy()


comptime DeviceGraphGate = HostToGpuGate
comptime MaxHalEventReadyFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> Bool


struct _HalEventState(Defaultable, Movable):
    var ready: Atomic[UInt8]

    def __init__(out self):
        self.ready = Atomic[UInt8](0)

    def __init__(out self, *, deinit move: Self):
        self.ready = Atomic[UInt8](move.ready.load[ordering=.relaxed]())


struct MaxHalEventPoller(Deinitable, EventQueryProvider):
    """Cross-vendor GPU->Host completion poller matching MAX HAL `Event[EVENT_FLAG_CPU_VISIBLE].is_ready()`.

    Fits inside `PendingGpuSlot`'s 64 B inline buffer (`alloc_spy == 0`).
    Works with either a host-simulated/mock `MaxHalEventPoller` handle or a
    real MAX HAL `Event.is_ready()` thunk on GPU hosts (Metal / HIP / CUDA).
    """

    var _state: Optional[ArcPointer[_HalEventState]]
    var _ready_fn: Optional[MaxHalEventReadyFn]
    var _ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _release_fn: MaxReleaseHookFn
    var _owns_ctx: Bool

    def __init__(out self):
        self._state = Optional(ArcPointer(_HalEventState()))
        self._ready_fn = None
        self._ctx = None
        self._release_fn = _noop_release_hook
        self._owns_ctx = False

    def __init__(
        out self,
        ready_fn: MaxHalEventReadyFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        release_fn: MaxReleaseHookFn = _noop_release_hook,
        owns_ctx: Bool = False,
    ):
        """Wraps a real MAX HAL `Event[EVENT_FLAG_CPU_VISIBLE].is_ready()` thunk.
        """
        self._state = None
        self._ready_fn = Optional(ready_fn)
        self._ctx = Optional(ctx)
        self._release_fn = release_fn
        self._owns_ctx = owns_ctx

    def __init__(out self, *, deinit move: Self):
        self._state = move._state^
        self._ready_fn = move._ready_fn
        self._ctx = move._ctx
        self._release_fn = move._release_fn
        self._owns_ctx = move._owns_ctx

    def __deinit__(deinit self):
        if self._owns_ctx:
            if case .some(c) = self._ctx:
                self._release_fn(c)

    def clone_handle(self) -> MaxHalEventPoller:
        """Creates a second handle referencing the same HAL event state."""
        var out = MaxHalEventPoller()
        if case .some(ref st) = self._state:
            out._state = Optional(st.copy())
        out._ready_fn = self._ready_fn
        out._ctx = self._ctx
        out._release_fn = _noop_release_hook
        out._owns_ctx = False
        return out^

    @inline(.always)
    def mark_ready(self):
        """Marks an inline/simulated HAL event ready (GPU->Host completion)."""
        if case .some(ref st) = self._state:
            st[].ready.store[ordering=.release](UInt8(1))

    @inline(.always)
    def reset(self):
        if case .some(ref st) = self._state:
            st[].ready.store[ordering=.release](UInt8(0))

    @inline(.always)
    def is_ready(self) -> Bool:
        """Strictly non-blocking HAL `Event.is_ready()` check."""
        if case .some(ref st) = self._state:
            return st[].ready.load[ordering=.acquire]() != UInt8(0)
        if case .some(rfn) = self._ready_fn:
            if case .some(c) = self._ctx:
                return rfn(c)
        return False


struct MaxCudaHostCallbackBridge[Q: EventQueryProvider = MaxGpuEventPoller](
    Copyable, Movable
):
    """CUDA GPU->Host push adapter for `DeviceStream.enqueue_host_func` (Gap 13.1).

    Provides an ABI-clean callback payload `(bridge_ptr, op_ptr)` that CUDA's
    host callback thread invokes via `on_cuda_host_func_complete(raw_ctx)`,
    directly waking the owning `CoreShard` via `GpuCompletionBridge.notify_external`
    with zero polling overhead.
    """

    var bridge: MutPointer[
        GpuCompletionBridge[Self.Q], MutUnsafeUntrackedOrigin
    ]
    var op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        bridge: MutPointer[
            GpuCompletionBridge[Self.Q], MutUnsafeUntrackedOrigin
        ],
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ):
        self.bridge = bridge
        self.op = op

    @inline(.always)
    def trigger(self):
        """Wakes the owning `CoreShard` from a CUDA host callback thread."""
        self.bridge[].notify_external(self.op)

    @staticmethod
    def callback_trampoline(
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        """Thin C-compatible host callback entrypoint for `enqueue_host_func`.
        """
        var payload = raw_ctx.unsafe_bitcast[Self]()
        payload[].trigger()


# ===-----------------------------------------------------------------------===#
# Gap 13.2: Linear Zero-Alloc `PinnedBufPool` & `PinnedBufLease`
# ===-----------------------------------------------------------------------===#


struct PinnedBufLease(
    not Deinitable else "Release PinnedBufLease via lease^.release() to return GPU-pinned DMA memory without leaking.",
    IoBuffer,
    Movable,
):
    """Linear (`not Deinitable`) GPU-pinned 4096B DMA-aligned buffer lease (`Gap 13.2`).

    Implements `perno.core.traits.IoBuffer` with `io_domain_kind() ==
    IoBufferDomain.GPU_PINNED` (`3`) so proactors and GPU pipelines share one
    zero-copy buffer without per-op heap allocation (`alloc_spy == 0`).
    """

    var _pool: MutPointer[PinnedBufPool, MutUnsafeUntrackedOrigin]
    var _ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var _slot_idx: Int
    var _byte_len: Int
    var _reg_index: Int32

    @inline(.always)
    def __init__(
        out self,
        pool: MutPointer[PinnedBufPool, MutUnsafeUntrackedOrigin],
        ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        slot_idx: Int,
        byte_len: Int,
        reg_index: Int32 = -1,
    ):
        self._pool = pool
        self._ptr = ptr
        self._slot_idx = slot_idx
        self._byte_len = byte_len
        self._reg_index = reg_index

    @inline(.always)
    def io_ptr(mut self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        return self._ptr

    @inline(.always)
    def io_len(self) -> Int:
        return self._byte_len

    @inline(.always)
    def io_domain_kind(self) -> IoBufferDomain:
        return IoBufferDomain.GPU_PINNED

    @inline(.always)
    def io_reg_index(self) -> Int32:
        return self._reg_index

    @inline(.always)
    def slot_index(self) -> Int:
        return self._slot_idx

    @inline(.always)
    def unsafe_ptr[
        dtype: DType = DType.uint8
    ](self) -> MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin]:
        return self._ptr.unsafe_bitcast[Scalar[dtype]]()

    @inline(.always)
    def elem_count[dtype: DType = DType.uint8](self) -> Int:
        return self._byte_len // size_of[Scalar[dtype]]()

    @inline(.always)
    def as_span[
        dtype: DType = DType.uint8
    ](ref self) -> Span[Scalar[dtype], origin_of(self)]:
        return Span[Scalar[dtype], origin_of(self)](
            unsafe_ptr=self._ptr.unsafe_bitcast[Scalar[dtype]]()
            .unsafe_mut_cast[origin_of(self).mut]()
            .unsafe_origin_cast[origin_of(self)](),
            length=self._byte_len // size_of[Scalar[dtype]](),
        )

    @inline(.always)
    def is_dma_aligned(self) -> Bool:
        return (UInt(Int(self._ptr)) & UInt(4095)) == UInt(0)

    @inline(.always)
    def release(deinit self):
        """Returns this pinned DMA buffer slot back to its `PinnedBufPool` in O(1).
        """
        self._pool[]._return_slot(self._slot_idx)


struct PinnedBufPool(Deinitable, not Movable):
    """Pre-allocated 4096B DMA-aligned GPU-pinned buffer pool (`alloc_spy == 0`, Gap 13.2).

    Allocates one contiguous 4096B-aligned backing slab at construction and hands
    out linear `PinnedBufLease`s in O(1) with zero per-op heap allocations.
    """

    var _slab: Allocation[UInt8, alignment=HOST_DMA_ALIGN]
    var _base_ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var _slot_stride: Int
    var _slot_bytes: Int
    var _capacity: Int
    var _free_stack: List[Int]
    var _base_reg_index: Int32

    def __init__(
        out self,
        slot_count: Int,
        slot_bytes: Int,
        base_reg_index: Int32 = -1,
    ):
        var cap = slot_count if slot_count > 0 else 1
        var req_bytes = slot_bytes if slot_bytes > 0 else 4096
        # Round each slot stride up to 4096B so EVERY slot is 4096B DMA-aligned.
        var stride = ((req_bytes + 4095) // 4096) * 4096
        var total_bytes = cap * stride
        self._slab = alloc(
            Layout[UInt8, alignment=HOST_DMA_ALIGN](length=total_bytes)
        )
        self._base_ptr = self._slab.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        for i in range(total_bytes):
            self._base_ptr[unsafe_offset=i] = UInt8(0)
        self._slot_stride = stride
        self._slot_bytes = req_bytes
        self._capacity = cap
        self._free_stack = List[Int](capacity=cap)
        for i in range(cap - 1, -1, -1):
            self._free_stack.append(i)
        self._base_reg_index = base_reg_index

    def __deinit__(deinit self):
        dealloc(self._slab^)

    @inline(.always)
    def capacity(self) -> Int:
        return self._capacity

    @inline(.always)
    def available(self) -> Int:
        return len(self._free_stack)

    @inline(.always)
    def in_use(self) -> Int:
        return self._capacity - len(self._free_stack)

    @inline(.always)
    def slot_bytes(self) -> Int:
        return self._slot_bytes

    @inline(.always)
    def _return_slot(mut self, slot_idx: Int):
        if slot_idx >= 0 and slot_idx < self._capacity:
            self._free_stack.append(slot_idx)

    @inline(.always)
    def try_acquire(mut self) -> Optional[PinnedBufLease]:
        """Acquires a linear 4096B-aligned `PinnedBufLease` in O(1) (`alloc_spy == 0`).
        """
        if len(self._free_stack) == 0:
            return None
        var idx = self._free_stack.pop()
        var ptr = self._base_ptr.unsafe_offset(idx * self._slot_stride)
        var reg = self._base_reg_index + Int32(
            idx
        ) if self._base_reg_index >= 0 else Int32(-1)
        var pool_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return Optional(
            PinnedBufLease(pool_ptr, ptr, idx, self._slot_bytes, reg)
        )

    @inline(.always)
    def acquire(mut self) raises IoError -> PinnedBufLease:
        """Acquires a `PinnedBufLease` or raises `IoError.NO_BUFS` when exhausted.
        """
        var opt = self.try_acquire()
        if not Bool(opt):
            opt^.deinit_assert_empty()
            raise IoError.NO_BUFS
        var lease = opt.unsafe_take()
        opt^.deinit_assert_empty()
        return lease^
