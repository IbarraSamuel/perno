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

from std.atomic import Atomic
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

from perno.core.traits import IoBuffer, IoBufferDomain
from perno_gpu.domain import EventQueryProvider, PinnedMemProvider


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

    comptime _HostPtr = MutPointer[Scalar[Self.dtype], MutUntrackedOrigin]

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
            .unsafe_origin_cast[MutUntrackedOrigin]()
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
    MutOpaquePointer[MutUntrackedOrigin]
) thin -> None
comptime MaxFlagLoadFn = def(
    MutOpaquePointer[MutUntrackedOrigin]
) thin -> UInt64


def _noop_release_hook(ctx: MutOpaquePointer[MutUntrackedOrigin]):
    pass


def _arc_slab_release(ctx: MutOpaquePointer[MutUntrackedOrigin]):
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

    var _ptr: MutPointer[UInt8, MutUntrackedOrigin]
    var _byte_len: Int
    var _reg_index: Int32
    var _owner_ctx: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var _release_fn: MaxReleaseHookFn

    def __init__(
        out self,
        ptr: MutPointer[UInt8, MutUntrackedOrigin],
        byte_len: Int,
        reg_index: Int32 = -1,
        owner_ctx: Optional[MutOpaquePointer[MutUntrackedOrigin]] = None,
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
            MutUntrackedOrigin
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
    def ptr(mut self) -> MutPointer[UInt8, MutUntrackedOrigin]:
        return self._ptr

    @inline(.always)
    def byte_len(self) -> Int:
        return self._byte_len

    @inline(.always)
    def io_ptr(mut self) -> MutPointer[UInt8, MutUntrackedOrigin]:
        return self._ptr

    @inline(.always)
    def io_len(self) -> Int:
        return self._byte_len

    @inline(.always)
    def io_domain_kind(self) -> UInt8:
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
    var _ctx: Optional[MutOpaquePointer[MutUntrackedOrigin]]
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
        ctx: MutOpaquePointer[MutUntrackedOrigin],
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
