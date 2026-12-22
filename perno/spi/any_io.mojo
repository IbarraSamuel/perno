"""Type-erased, `IoGroup`-safe `AnyIo` capability for dynamic-dispatch boundaries.

`AnyIo` erases any concrete `I: Io` (`FiberIo[P]`, `ProactorIo[P]`, `EagerIo`,
etc.) behind a compact **16-byte** `(ptr, static_vtable_ptr)` handle whose
function table lives in read-only static memory (`global_constant`), so
`AnyIo.from_io(io)` performs zero allocations and zero vtable copies.

Scope & Discipline:
- **Use ONLY at dynamic-dispatch boundaries** (e.g., stored web route handlers,
  erased middleware/service tables, plugin callbacks) where monomorphizing over
  `I: Io` is impossible.
- **Never use inside hot protocol loops** (TLS, HTTP/1.1, HTTP/2, WebSocket
  framing, socket copy loops); keep those generic over `I: Io`.
- **Full `IoGroup` / `ScopedIoGroup` & `SimProactor` DST safety**: `io_spawn_raw`
  and `io_spawn_raw_with_stack` wrap the spawned child fiber's concrete `I` back
  into a stack-local `AnyIo` before invoking `entry`, allocating the small
  trampoline box from `io.io_shard_slab_ptr()` (`alloc_spy == 0`).
"""

from std.builtin.globals import global_constant
from std.collections import List
from std.ffi import c_int
from std.memory import (
    Allocation,
    ImmOpaquePointer,
    ImmPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import align_of, inlined_assembly, size_of

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import WorkerHandle
from perno.core.linear import BufferRecycler, BufLease
from perno.core.stop import StopToken
from perno.core.traits import Sender
from perno.core.waker import WaitNode
from perno.io.traits import (
    Io,
    IoSpawnEntryFn,
    _WaitOpReceiver,
    _WaitOpState,
)
from perno.mem.slab import SlabAllocator, size_class_for_bytes
from perno.proactor.traits import BlockingWorkFn, ProactorFileStat
from perno.sys.socket import iovec, msghdr, sockaddr_storage


# ===-----------------------------------------------------------------------===#
# Static Vtable Function Pointer Signatures
# ===-----------------------------------------------------------------------===#

comptime _AnyWorkerFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> MutPointer[WorkerHandle, MutUnsafeUntrackedOrigin]
comptime _AnyBoolFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> Bool
comptime _AnyU64Fn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> UInt64
comptime _AnySlabPtrFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]]
comptime _AnyFillRandomFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    Int,
) thin raises IoError -> None
comptime _AnySpawnRawFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ImmPointer[_AnyIoOps, ImmStaticOrigin],
    IoSpawnEntryFn,
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
) thin raises IoError -> None
comptime _AnySpawnRawStackFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ImmPointer[_AnyIoOps, ImmStaticOrigin],
    IoSpawnEntryFn,
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    Int,
) thin raises IoError -> None
comptime _AnySpawnTaskFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ImmPointer[_AnyIoOps, ImmStaticOrigin],
    def(mut AnyIo, MutOpaquePointer[MutUnsafeUntrackedOrigin]) thin -> None,
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    Int,
) thin raises IoError -> None
comptime _AnyAwaitWaitNodeFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
) thin raises IoError -> None
comptime _AnyVoidErrFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin raises IoError -> None
comptime _AnySleepNsFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], UInt64
) thin raises IoError -> None
comptime _AnySleepWithFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Duration, StopToken
) thin raises IoError -> None
comptime _AnyAcceptFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32
) thin raises IoError -> Int32
comptime _AnyAcceptStopFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, StopToken
) thin raises IoError -> Int32
comptime _AnyConnectFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
    UInt32,
) thin raises IoError -> None
comptime _AnyConnectWithFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
    UInt32,
    Optional[Duration],
    StopToken,
) thin raises IoError -> None
comptime _AnyTcpBindFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    sockaddr_storage,
    UInt32,
    Bool,
    Int32,
) thin raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]
comptime _AnyTcpConnectFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    sockaddr_storage,
    UInt32,
) thin raises IoError -> Int32
comptime _AnyTcpConnectWithFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    sockaddr_storage,
    UInt32,
    Optional[Duration],
    StopToken,
) thin raises IoError -> Int32
comptime _AnyRecvFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    Int,
) thin raises IoError -> Int
comptime _AnyRecvTimeoutFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    Int,
    UInt64,
) thin raises IoError -> Int
comptime _AnyRecvStopFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    Int,
    StopToken,
) thin raises IoError -> Int
comptime _AnyRecvWithFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    Int,
    Optional[Duration],
    StopToken,
) thin raises IoError -> Int
comptime _AnyRecvBufFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, UInt16
) thin raises IoError -> BufLease
comptime _AnyRecvBufTimeoutFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, UInt16, UInt64
) thin raises IoError -> BufLease
comptime _AnyRecvBufStopFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, UInt16, StopToken
) thin raises IoError -> BufLease
comptime _AnyRecvBufTimeoutStopFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, UInt16, UInt64, StopToken
) thin raises IoError -> BufLease
comptime _AnySendFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    Int,
) thin raises IoError -> Int
comptime _AnySendTimeoutFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    Int,
    UInt64,
) thin raises IoError -> Int
comptime _AnySendStopFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    Int,
    StopToken,
) thin raises IoError -> Int
comptime _AnySendWithFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    Int,
    Optional[Duration],
    StopToken,
) thin raises IoError -> Int
comptime _AnyWritevFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
    Int,
) thin raises IoError -> Int
comptime _AnyWritevWithFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
    Int,
    Optional[Duration],
    StopToken,
) thin raises IoError -> Int
comptime _AnyReadvFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    MutPointer[iovec, MutUnsafeUntrackedOrigin],
    Int,
) thin raises IoError -> Int
comptime _AnyPollFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    Optional[Duration],
    StopToken,
) thin raises IoError -> None
comptime _AnyShutdownFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, Int32
) thin raises IoError -> None
comptime _AnyAddrFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32
) thin raises IoError -> Tuple[sockaddr_storage, UInt32]
comptime _AnyCloseFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32
) thin raises IoError -> None
comptime _AnyUdpUnboundFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin raises IoError -> Int32
comptime _AnyUdpBindFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    sockaddr_storage,
    UInt32,
    Bool,
) thin raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]
comptime _AnyMsgFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    MutPointer[msghdr, MutUnsafeUntrackedOrigin],
) thin raises IoError -> Int
comptime _AnyMsgTimeoutFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    UInt64,
) thin raises IoError -> Int
comptime _AnyMsgStopFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    StopToken,
) thin raises IoError -> Int
comptime _AnyWaitPidFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32
) thin raises IoError -> None
comptime _AnyWaitPidStopFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, StopToken
) thin raises IoError -> None
comptime _AnyRecycleBufFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], UInt16, UInt16, UInt32
) thin -> None
comptime _AnyFileOpenFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], String, c_int, c_int
) thin raises IoError -> Int32
comptime _AnyOpenatDirfdFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, String, c_int, c_int
) thin raises IoError -> Int32
comptime _AnyFileReadFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    Int,
    Int64,
) thin raises IoError -> Int
comptime _AnyFileWriteFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    Int32,
    ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    Int,
    Int64,
) thin raises IoError -> Int
comptime _AnyFsyncFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, Bool
) thin raises IoError -> None
comptime _AnyFstatFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32
) thin raises IoError -> ProactorFileStat
comptime _AnyStatxFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], String, Bool
) thin raises IoError -> ProactorFileStat
comptime _AnyMkdiratFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], String, c_int
) thin raises IoError -> None
comptime _AnyUnlinkatFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], String, Bool
) thin raises IoError -> None
comptime _AnyUnlinkatDirfdFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, String, Bool
) thin raises IoError -> None
comptime _AnyRenameatFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], String, String
) thin raises IoError -> None
comptime _AnyFtruncateFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], Int32, Int64
) thin raises IoError -> None
comptime _AnyReadDirFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], String
) thin raises IoError -> List[String]
comptime _AnyCanonicalizeFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], String
) thin raises IoError -> String
comptime _AnyBlockingFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    BlockingWorkFn,
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
) thin raises IoError -> Int32
comptime _AnySimDnsLookupFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], String
) thin raises IoError -> Tuple[List[String], UInt16]


@fieldwise_init
struct _AnyIoOps(Copyable, Movable, TrivialRegisterPassable):
    var worker_fn: _AnyWorkerFn
    var supports_concurrency_fn: _AnyBoolFn
    var is_simulated_fn: _AnyBoolFn
    var now_ns_fn: _AnyU64Fn
    var wall_now_ns_fn: _AnyU64Fn
    var fill_random_fn: _AnyFillRandomFn
    var shard_slab_ptr_fn: _AnySlabPtrFn
    var spawn_raw_fn: _AnySpawnRawFn
    var spawn_raw_stack_fn: _AnySpawnRawStackFn
    var spawn_task_fn: _AnySpawnTaskFn
    var await_wait_node_fn: _AnyAwaitWaitNodeFn
    var yield_fn: _AnyVoidErrFn
    var sleep_ns_fn: _AnySleepNsFn
    var sleep_with_fn: _AnySleepWithFn
    var accept_fn: _AnyAcceptFn
    var accept_stop_fn: _AnyAcceptStopFn
    var connect_fn: _AnyConnectFn
    var connect_with_fn: _AnyConnectWithFn
    var tcp_bind_fn: _AnyTcpBindFn
    var tcp_connect_fn: _AnyTcpConnectFn
    var tcp_connect_with_fn: _AnyTcpConnectWithFn
    var recv_fn: _AnyRecvFn
    var recv_timeout_fn: _AnyRecvTimeoutFn
    var recv_stop_fn: _AnyRecvStopFn
    var recv_with_fn: _AnyRecvWithFn
    var try_recv_fn: _AnyRecvFn
    var recv_buf_fn: _AnyRecvBufFn
    var recv_buf_timeout_fn: _AnyRecvBufTimeoutFn
    var recv_buf_stop_fn: _AnyRecvBufStopFn
    var recv_buf_timeout_stop_fn: _AnyRecvBufTimeoutStopFn
    var send_fn: _AnySendFn
    var send_timeout_fn: _AnySendTimeoutFn
    var send_stop_fn: _AnySendStopFn
    var send_with_fn: _AnySendWithFn
    var writev_fn: _AnyWritevFn
    var writev_with_fn: _AnyWritevWithFn
    var readv_fn: _AnyReadvFn
    var poll_readable_fn: _AnyPollFn
    var poll_writable_fn: _AnyPollFn
    var shutdown_fn: _AnyShutdownFn
    var local_addr_fn: _AnyAddrFn
    var peer_addr_fn: _AnyAddrFn
    var close_fn: _AnyCloseFn
    var udp_unbound_fn: _AnyUdpUnboundFn
    var udp_bind_fn: _AnyUdpBindFn
    var recv_from_fn: _AnyMsgFn
    var recv_from_timeout_fn: _AnyMsgTimeoutFn
    var recv_from_stop_fn: _AnyMsgStopFn
    var send_to_fn: _AnyMsgFn
    var pipe_read_fn: _AnyRecvFn
    var pipe_write_fn: _AnySendFn
    var wait_pid_fn: _AnyWaitPidFn
    var wait_pid_stop_fn: _AnyWaitPidStopFn
    var recycle_buf_fn: _AnyRecycleBufFn
    var file_open_fn: _AnyFileOpenFn
    var openat_fn: _AnyFileOpenFn
    var openat_dirfd_fn: _AnyOpenatDirfdFn
    var file_read_fn: _AnyFileReadFn
    var file_write_fn: _AnyFileWriteFn
    var fsync_fn: _AnyFsyncFn
    var fstat_fn: _AnyFstatFn
    var statx_fn: _AnyStatxFn
    var mkdirat_fn: _AnyMkdiratFn
    var unlinkat_fn: _AnyUnlinkatFn
    var unlinkat_dirfd_fn: _AnyUnlinkatDirfdFn
    var renameat_fn: _AnyRenameatFn
    var ftruncate_fn: _AnyFtruncateFn
    var read_dir_fn: _AnyReadDirFn
    var canonicalize_fn: _AnyCanonicalizeFn
    var blocking_fn: _AnyBlockingFn
    var sim_dns_lookup_fn: _AnySimDnsLookupFn


# ===-----------------------------------------------------------------------===#
# Zero-Alloc Slab-Backed Spawn Trampolines (`IoGroup` / `ScopedIoGroup` Safe)
# ===-----------------------------------------------------------------------===#


struct _AnySpawnRawBox(Deinitable, Movable):
    var ops: ImmPointer[_AnyIoOps, ImmStaticOrigin]
    var entry: IoSpawnEntryFn
    var arg: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var slab: Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]]

    @inline(.always)
    def __init__(
        out self,
        ops: ImmPointer[_AnyIoOps, ImmStaticOrigin],
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        slab: Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]],
    ):
        self.ops = ops
        self.entry = entry
        self.arg = arg
        self.slab = slab


@inline(.always)
def _alloc_any_spawn_raw_box[
    I: Io
](mut io: I) -> Tuple[
    MutPointer[_AnySpawnRawBox, MutUnsafeUntrackedOrigin],
    Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]],
]:
    comptime assert size_of[_AnySpawnRawBox]() <= 64
    comptime cls = size_class_for_bytes(size_of[_AnySpawnRawBox]())
    comptime if cls >= 0 and align_of[_AnySpawnRawBox]() <= 64:
        var slab_opt = io.io_shard_slab_ptr()
        if case .some(slab) = slab_opt:
            if case .some(blk) = slab[].alloc_class(cls):
                return (blk.unsafe_bitcast[_AnySpawnRawBox](), slab_opt)
    var ba = alloc(Layout[_AnySpawnRawBox](length=1))
    return (
        ba^.unsafe_leak().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]](None),
    )


@inline(.always)
def _free_any_spawn_raw_box(
    box_ptr: MutPointer[_AnySpawnRawBox, MutUnsafeUntrackedOrigin]
):
    var slab_opt = box_ptr[].slab
    box_ptr.unsafe_deinit_pointee()
    comptime cls = size_class_for_bytes(size_of[_AnySpawnRawBox]())
    comptime if cls >= 0 and align_of[_AnySpawnRawBox]() <= 64:
        if case .some(slab) = slab_opt:
            slab[].free_class(cls, box_ptr.unsafe_bitcast[NoneType]())
            return
    dealloc(
        Allocation(
            unsafe_owned_ptr=box_ptr,
            layout=Layout[_AnySpawnRawBox](length=1),
        )
    )


def _any_spawn_raw_trampoline(
    concrete_io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    box_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    """Re-wraps the child fiber's concrete `I` into `AnyIo` before invoking `entry`.

    Guarantees `IoGroup.for_io(any_io).spawn(any_io, ...)` and
    `with any_io.scope() as grp:` receive a valid `MutPointer[AnyIo]` instead
    of a raw `FiberIo[P]*` (zero SIGSEGVs, zero heap allocs via shard slab).
    """
    var box_ptr = box_opaque.unsafe_bitcast[_AnySpawnRawBox]()
    var child_any = AnyIo(concrete_io_opaque, box_ptr[].ops)
    var entry = box_ptr[].entry
    var arg = box_ptr[].arg
    _free_any_spawn_raw_box(box_ptr)
    var child_ptr = (
        Pointer(to=child_any)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](child_ptr)
    entry(child_ptr, arg)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](child_ptr)
    _ = child_any


struct _AnySpawnTaskBox(Deinitable, Movable):
    var ops: ImmPointer[_AnyIoOps, ImmStaticOrigin]
    var fn_ptr: def(
        mut AnyIo, MutOpaquePointer[MutUnsafeUntrackedOrigin]
    ) thin -> None
    var user_arg: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var slab: Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]]

    @inline(.always)
    def __init__(
        out self,
        ops: ImmPointer[_AnyIoOps, ImmStaticOrigin],
        fn_ptr: def(
            mut AnyIo, MutOpaquePointer[MutUnsafeUntrackedOrigin]
        ) thin -> None,
        user_arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        slab: Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]],
    ):
        self.ops = ops
        self.fn_ptr = fn_ptr
        self.user_arg = user_arg
        self.slab = slab


@inline(.always)
def _alloc_any_spawn_task_box[
    I: Io
](mut io: I) -> Tuple[
    MutPointer[_AnySpawnTaskBox, MutUnsafeUntrackedOrigin],
    Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]],
]:
    comptime assert size_of[_AnySpawnTaskBox]() <= 64
    comptime cls = size_class_for_bytes(size_of[_AnySpawnTaskBox]())
    comptime if cls >= 0 and align_of[_AnySpawnTaskBox]() <= 64:
        var slab_opt = io.io_shard_slab_ptr()
        if case .some(slab) = slab_opt:
            if case .some(blk) = slab[].alloc_class(cls):
                return (blk.unsafe_bitcast[_AnySpawnTaskBox](), slab_opt)
    var ba = alloc(Layout[_AnySpawnTaskBox](length=1))
    return (
        ba^.unsafe_leak().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]](None),
    )


@inline(.always)
def _free_any_spawn_task_box(
    box_ptr: MutPointer[_AnySpawnTaskBox, MutUnsafeUntrackedOrigin]
):
    var slab_opt = box_ptr[].slab
    box_ptr.unsafe_deinit_pointee()
    comptime cls = size_class_for_bytes(size_of[_AnySpawnTaskBox]())
    comptime if cls >= 0 and align_of[_AnySpawnTaskBox]() <= 64:
        if case .some(slab) = slab_opt:
            slab[].free_class(cls, box_ptr.unsafe_bitcast[NoneType]())
            return
    dealloc(
        Allocation(
            unsafe_owned_ptr=box_ptr,
            layout=Layout[_AnySpawnTaskBox](length=1),
        )
    )


def _any_spawn_task_trampoline(
    concrete_io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    box_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var box_ptr = box_opaque.unsafe_bitcast[_AnySpawnTaskBox]()
    var child_any = AnyIo(concrete_io_opaque, box_ptr[].ops)
    var fn_ptr = box_ptr[].fn_ptr
    var user_arg = box_ptr[].user_arg
    _free_any_spawn_task_box(box_ptr)
    fn_ptr(child_any, user_arg)


# ===-----------------------------------------------------------------------===#
# Monomorphized Thunks per Concrete `I: Io`
# ===-----------------------------------------------------------------------===#


def _any_worker[
    I: Io
](p: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> MutPointer[
    WorkerHandle, MutUnsafeUntrackedOrigin
]:
    return Pointer(to=p.unsafe_bitcast[I]()[].worker()).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()


def _any_supports_concurrency[
    I: Io
](p: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Bool:
    return p.unsafe_bitcast[I]()[].supports_concurrency()


def _any_is_simulated[
    I: Io
](p: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Bool:
    return p.unsafe_bitcast[I]()[].io_is_simulated()


def _any_now_ns[I: Io](p: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> UInt64:
    return p.unsafe_bitcast[I]()[].io_now_ns()


def _any_wall_now_ns[
    I: Io
](p: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> UInt64:
    return p.unsafe_bitcast[I]()[].io_wall_now_ns()


def _any_fill_random[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    length: Int,
) raises IoError:
    p.unsafe_bitcast[I]()[].io_fill_random(
        Span[mut=True, UInt8, MutUnsafeUntrackedOrigin](
            unsafe_ptr=buf, length=length
        )
    )


def _any_shard_slab_ptr[
    I: Io
](p: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Optional[
    MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]
]:
    return p.unsafe_bitcast[I]()[].io_shard_slab_ptr()


def _any_spawn_raw[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ops: ImmPointer[_AnyIoOps, ImmStaticOrigin],
    entry: IoSpawnEntryFn,
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
) raises IoError:
    ref concrete = p.unsafe_bitcast[I]()[]
    var alloc_res = _alloc_any_spawn_raw_box(concrete)
    var box_ptr = alloc_res[0]
    box_ptr.unsafe_write(_AnySpawnRawBox(ops, entry, arg, alloc_res[1]))
    try:
        concrete.io_spawn_raw(
            _any_spawn_raw_trampoline,
            box_ptr.unsafe_bitcast[NoneType](),
            done_node,
        )
    except err:
        _free_any_spawn_raw_box(box_ptr)
        raise err


def _any_spawn_raw_stack[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ops: ImmPointer[_AnyIoOps, ImmStaticOrigin],
    entry: IoSpawnEntryFn,
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    usable_stack_bytes: Int,
) raises IoError:
    ref concrete = p.unsafe_bitcast[I]()[]
    var alloc_res = _alloc_any_spawn_raw_box(concrete)
    var box_ptr = alloc_res[0]
    box_ptr.unsafe_write(_AnySpawnRawBox(ops, entry, arg, alloc_res[1]))
    try:
        concrete.io_spawn_raw_with_stack(
            _any_spawn_raw_trampoline,
            box_ptr.unsafe_bitcast[NoneType](),
            done_node,
            usable_stack_bytes,
        )
    except err:
        _free_any_spawn_raw_box(box_ptr)
        raise err


def _any_spawn_task[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ops: ImmPointer[_AnyIoOps, ImmStaticOrigin],
    fn_ptr: def(
        mut AnyIo, MutOpaquePointer[MutUnsafeUntrackedOrigin]
    ) thin -> None,
    user_arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    usable_stack_bytes: Int,
) raises IoError:
    ref concrete = p.unsafe_bitcast[I]()[]
    var alloc_res = _alloc_any_spawn_task_box(concrete)
    var box_ptr = alloc_res[0]
    box_ptr.unsafe_write(_AnySpawnTaskBox(ops, fn_ptr, user_arg, alloc_res[1]))
    try:
        if usable_stack_bytes <= 0:
            concrete.io_spawn_raw(
                _any_spawn_task_trampoline,
                box_ptr.unsafe_bitcast[NoneType](),
                done_node,
            )
        else:
            concrete.io_spawn_raw_with_stack(
                _any_spawn_task_trampoline,
                box_ptr.unsafe_bitcast[NoneType](),
                done_node,
                usable_stack_bytes,
            )
    except err:
        _free_any_spawn_task_box(box_ptr)
        raise err


def _any_await_wait_node[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
) raises IoError:
    p.unsafe_bitcast[I]()[].io_await_wait_node(node)


def _any_yield[
    I: Io
](p: MutOpaquePointer[MutUnsafeUntrackedOrigin]) raises IoError:
    p.unsafe_bitcast[I]()[].io_yield()


def _any_sleep_ns[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], delay_ns: UInt64
) raises IoError:
    p.unsafe_bitcast[I]()[].io_sleep_ns(delay_ns)


def _any_sleep_with[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    duration: Duration,
    stop_token: StopToken,
) raises IoError:
    p.unsafe_bitcast[I]()[].io_sleep_with(duration, stop_token)


def _any_accept[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], listen_fd: Int32
) raises IoError -> Int32:
    return p.unsafe_bitcast[I]()[].io_accept(listen_fd)


def _any_accept_stop[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    listen_fd: Int32,
    stop_token: StopToken,
) raises IoError -> Int32:
    return p.unsafe_bitcast[I]()[].io_accept_stoppable(listen_fd, stop_token)


def _any_connect[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
    addr_len: UInt32,
) raises IoError:
    p.unsafe_bitcast[I]()[].io_connect(fd, addr_ptr, addr_len)


def _any_connect_with[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
    addr_len: UInt32,
    timeout: Optional[Duration],
    stop_token: StopToken,
) raises IoError:
    p.unsafe_bitcast[I]()[].io_connect_with(
        fd, addr_ptr, addr_len, timeout, stop_token
    )


def _any_tcp_bind[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    addr_storage: sockaddr_storage,
    addr_len: UInt32,
    reuse_port: Bool,
    backlog: Int32,
) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
    return p.unsafe_bitcast[I]()[].io_tcp_bind(
        addr_storage, addr_len, reuse_port, backlog
    )


def _any_tcp_connect[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    addr_storage: sockaddr_storage,
    addr_len: UInt32,
) raises IoError -> Int32:
    return p.unsafe_bitcast[I]()[].io_tcp_connect(addr_storage, addr_len)


def _any_tcp_connect_with[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    addr_storage: sockaddr_storage,
    addr_len: UInt32,
    timeout: Optional[Duration],
    stop_token: StopToken,
) raises IoError -> Int32:
    return p.unsafe_bitcast[I]()[].io_tcp_connect_with(
        addr_storage, addr_len, timeout, stop_token
    )


def _any_recv[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    length: Int,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_recv(fd, buf, length)


def _any_recv_timeout[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    length: Int,
    timeout_ns: UInt64,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_recv_timeout(fd, buf, length, timeout_ns)


def _any_recv_stop[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    length: Int,
    stop_token: StopToken,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_recv_stoppable(
        fd, buf, length, stop_token
    )


def _any_recv_with[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    length: Int,
    timeout: Optional[Duration],
    stop_token: StopToken,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_recv_with(
        fd, buf, length, timeout, stop_token
    )


def _any_try_recv[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    length: Int,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_try_recv(fd, buf, length)


def _any_recv_buf[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], fd: Int32, bgid: UInt16
) raises IoError -> BufLease:
    return p.unsafe_bitcast[I]()[].io_recv_buffered(fd, bgid)


def _any_recv_buf_timeout[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    bgid: UInt16,
    timeout_ns: UInt64,
) raises IoError -> BufLease:
    return p.unsafe_bitcast[I]()[].io_recv_buffered_timeout(
        fd, bgid, timeout_ns
    )


def _any_recv_buf_stop[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    bgid: UInt16,
    stop_token: StopToken,
) raises IoError -> BufLease:
    return p.unsafe_bitcast[I]()[].io_recv_buffered_stoppable(
        fd, bgid, stop_token
    )


def _any_recv_buf_timeout_stop[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    bgid: UInt16,
    timeout_ns: UInt64,
    stop_token: StopToken,
) raises IoError -> BufLease:
    return p.unsafe_bitcast[I]()[].io_recv_buffered_timeout_stoppable(
        fd, bgid, timeout_ns, stop_token
    )


def _any_send[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    length: Int,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_send(fd, buf, length)


def _any_send_timeout[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    length: Int,
    timeout_ns: UInt64,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_send_timeout(fd, buf, length, timeout_ns)


def _any_send_stop[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    length: Int,
    stop_token: StopToken,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_send_stoppable(
        fd, buf, length, stop_token
    )


def _any_send_with[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    length: Int,
    timeout: Optional[Duration],
    stop_token: StopToken,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_send_with(
        fd, buf, length, timeout, stop_token
    )


def _any_writev[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
    iovcnt: Int,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_writev(fd, iov, iovcnt)


def _any_writev_with[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
    iovcnt: Int,
    timeout: Optional[Duration],
    stop_token: StopToken,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_writev_with(
        fd, iov, iovcnt, timeout, stop_token
    )


def _any_readv[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
    iovcnt: Int,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_readv(fd, iov, iovcnt)


def _any_poll_readable[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    timeout: Optional[Duration],
    stop_token: StopToken,
) raises IoError:
    p.unsafe_bitcast[I]()[].io_poll_readable(fd, timeout, stop_token)


def _any_poll_writable[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    timeout: Optional[Duration],
    stop_token: StopToken,
) raises IoError:
    p.unsafe_bitcast[I]()[].io_poll_writable(fd, timeout, stop_token)


def _any_shutdown[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], fd: Int32, how: Int32
) raises IoError:
    p.unsafe_bitcast[I]()[].io_shutdown(fd, how)


def _any_local_addr[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], fd: Int32
) raises IoError -> Tuple[sockaddr_storage, UInt32]:
    return p.unsafe_bitcast[I]()[].io_local_addr(fd)


def _any_peer_addr[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], fd: Int32
) raises IoError -> Tuple[sockaddr_storage, UInt32]:
    return p.unsafe_bitcast[I]()[].io_peer_addr(fd)


def _any_close[
    I: Io
](p: MutOpaquePointer[MutUnsafeUntrackedOrigin], fd: Int32) raises IoError:
    p.unsafe_bitcast[I]()[].io_close(fd)


def _any_udp_unbound[
    I: Io
](p: MutOpaquePointer[MutUnsafeUntrackedOrigin]) raises IoError -> Int32:
    return p.unsafe_bitcast[I]()[].io_udp_unbound()


def _any_udp_bind[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    addr_storage: sockaddr_storage,
    addr_len: UInt32,
    reuse_port: Bool,
) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
    return p.unsafe_bitcast[I]()[].io_udp_bind(
        addr_storage, addr_len, reuse_port
    )


def _any_recv_from[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_recv_from(fd, msg)


def _any_recv_from_timeout[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    timeout_ns: UInt64,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_recv_from_timeout(fd, msg, timeout_ns)


def _any_recv_from_stop[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    stop_token: StopToken,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_recv_from_stoppable(fd, msg, stop_token)


def _any_send_to[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_send_to(fd, msg)


def _any_pipe_read[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    length: Int,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_pipe_read(fd, buf, length)


def _any_pipe_write[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    length: Int,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_pipe_write(fd, buf, length)


def _any_wait_pid[
    I: Io
](p: MutOpaquePointer[MutUnsafeUntrackedOrigin], pid: Int32) raises IoError:
    p.unsafe_bitcast[I]()[].io_wait_pid(pid)


def _any_wait_pid_stop[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    pid: Int32,
    stop_token: StopToken,
) raises IoError:
    p.unsafe_bitcast[I]()[].io_wait_pid_stoppable(pid, stop_token)


def _any_recycle_buf[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    bgid: UInt16,
    bid: UInt16,
    flags: UInt32,
):
    p.unsafe_bitcast[I]()[].io_recycle_buf(bgid, bid, flags)


def _any_file_open[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    path: String,
    flags: c_int,
    mode: c_int,
) raises IoError -> Int32:
    return p.unsafe_bitcast[I]()[].io_file_open(path, flags, mode)


def _any_openat[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    path: String,
    flags: c_int,
    mode: c_int,
) raises IoError -> Int32:
    return p.unsafe_bitcast[I]()[].io_openat(path, flags, mode)


def _any_openat_dirfd[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    dirfd: Int32,
    rel_path: String,
    flags: c_int,
    mode: c_int,
) raises IoError -> Int32:
    return p.unsafe_bitcast[I]()[].io_openat(dirfd, rel_path, flags, mode)


def _any_file_read[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    length: Int,
    offset: Int64,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_file_read(fd, buf, length, offset)


def _any_file_write[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    fd: Int32,
    buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    length: Int,
    offset: Int64,
) raises IoError -> Int:
    return p.unsafe_bitcast[I]()[].io_file_write(fd, buf, length, offset)


def _any_fsync[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], fd: Int32, full_sync: Bool
) raises IoError:
    p.unsafe_bitcast[I]()[].io_fsync(fd, full_sync)


def _any_fstat[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], fd: Int32
) raises IoError -> ProactorFileStat:
    return p.unsafe_bitcast[I]()[].io_fstat(fd)


def _any_statx[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    path: String,
    follow_symlinks: Bool,
) raises IoError -> ProactorFileStat:
    return p.unsafe_bitcast[I]()[].io_statx(path, follow_symlinks)


def _any_mkdirat[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], path: String, mode: c_int
) raises IoError:
    p.unsafe_bitcast[I]()[].io_mkdirat(path, mode)


def _any_unlinkat[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], path: String, is_dir: Bool
) raises IoError:
    p.unsafe_bitcast[I]()[].io_unlinkat(path, is_dir)


def _any_unlinkat_dirfd[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    dirfd: Int32,
    rel_path: String,
    is_dir: Bool,
) raises IoError:
    p.unsafe_bitcast[I]()[].io_unlinkat(dirfd, rel_path, is_dir)


def _any_renameat[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], src: String, dst: String
) raises IoError:
    p.unsafe_bitcast[I]()[].io_renameat(src, dst)


def _any_ftruncate[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], fd: Int32, size: Int64
) raises IoError:
    p.unsafe_bitcast[I]()[].io_ftruncate(fd, size)


def _any_read_dir[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], path: String
) raises IoError -> List[String]:
    return p.unsafe_bitcast[I]()[].io_read_dir(path)


def _any_canonicalize[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], path: String
) raises IoError -> String:
    return p.unsafe_bitcast[I]()[].io_canonicalize(path)


def _any_blocking[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    work_fn: BlockingWorkFn,
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) raises IoError -> Int32:
    return p.unsafe_bitcast[I]()[].io_blocking(work_fn, ctx)


def _any_sim_dns_lookup[
    I: Io
](
    p: MutOpaquePointer[MutUnsafeUntrackedOrigin], host: String
) raises IoError -> Tuple[List[String], UInt16]:
    return p.unsafe_bitcast[I]()[].io_sim_dns_lookup(host)


def _make_any_io_ops[I: Io]() -> _AnyIoOps:
    return _AnyIoOps(
        worker_fn=_any_worker[I],
        supports_concurrency_fn=_any_supports_concurrency[I],
        is_simulated_fn=_any_is_simulated[I],
        now_ns_fn=_any_now_ns[I],
        wall_now_ns_fn=_any_wall_now_ns[I],
        fill_random_fn=_any_fill_random[I],
        shard_slab_ptr_fn=_any_shard_slab_ptr[I],
        spawn_raw_fn=_any_spawn_raw[I],
        spawn_raw_stack_fn=_any_spawn_raw_stack[I],
        spawn_task_fn=_any_spawn_task[I],
        await_wait_node_fn=_any_await_wait_node[I],
        yield_fn=_any_yield[I],
        sleep_ns_fn=_any_sleep_ns[I],
        sleep_with_fn=_any_sleep_with[I],
        accept_fn=_any_accept[I],
        accept_stop_fn=_any_accept_stop[I],
        connect_fn=_any_connect[I],
        connect_with_fn=_any_connect_with[I],
        tcp_bind_fn=_any_tcp_bind[I],
        tcp_connect_fn=_any_tcp_connect[I],
        tcp_connect_with_fn=_any_tcp_connect_with[I],
        recv_fn=_any_recv[I],
        recv_timeout_fn=_any_recv_timeout[I],
        recv_stop_fn=_any_recv_stop[I],
        recv_with_fn=_any_recv_with[I],
        try_recv_fn=_any_try_recv[I],
        recv_buf_fn=_any_recv_buf[I],
        recv_buf_timeout_fn=_any_recv_buf_timeout[I],
        recv_buf_stop_fn=_any_recv_buf_stop[I],
        recv_buf_timeout_stop_fn=_any_recv_buf_timeout_stop[I],
        send_fn=_any_send[I],
        send_timeout_fn=_any_send_timeout[I],
        send_stop_fn=_any_send_stop[I],
        send_with_fn=_any_send_with[I],
        writev_fn=_any_writev[I],
        writev_with_fn=_any_writev_with[I],
        readv_fn=_any_readv[I],
        poll_readable_fn=_any_poll_readable[I],
        poll_writable_fn=_any_poll_writable[I],
        shutdown_fn=_any_shutdown[I],
        local_addr_fn=_any_local_addr[I],
        peer_addr_fn=_any_peer_addr[I],
        close_fn=_any_close[I],
        udp_unbound_fn=_any_udp_unbound[I],
        udp_bind_fn=_any_udp_bind[I],
        recv_from_fn=_any_recv_from[I],
        recv_from_timeout_fn=_any_recv_from_timeout[I],
        recv_from_stop_fn=_any_recv_from_stop[I],
        send_to_fn=_any_send_to[I],
        pipe_read_fn=_any_pipe_read[I],
        pipe_write_fn=_any_pipe_write[I],
        wait_pid_fn=_any_wait_pid[I],
        wait_pid_stop_fn=_any_wait_pid_stop[I],
        recycle_buf_fn=_any_recycle_buf[I],
        file_open_fn=_any_file_open[I],
        openat_fn=_any_openat[I],
        openat_dirfd_fn=_any_openat_dirfd[I],
        file_read_fn=_any_file_read[I],
        file_write_fn=_any_file_write[I],
        fsync_fn=_any_fsync[I],
        fstat_fn=_any_fstat[I],
        statx_fn=_any_statx[I],
        mkdirat_fn=_any_mkdirat[I],
        unlinkat_fn=_any_unlinkat[I],
        unlinkat_dirfd_fn=_any_unlinkat_dirfd[I],
        renameat_fn=_any_renameat[I],
        ftruncate_fn=_any_ftruncate[I],
        read_dir_fn=_any_read_dir[I],
        canonicalize_fn=_any_canonicalize[I],
        blocking_fn=_any_blocking[I],
        sim_dns_lookup_fn=_any_sim_dns_lookup[I],
    )


# ===-----------------------------------------------------------------------===#
# Public 16-Byte `AnyIo` Handle
# ===-----------------------------------------------------------------------===#


struct AnyIo(BufferRecycler, Copyable, Io, Movable):
    """Compact (16 B) type-erased `Io` capability for dynamic-dispatch boundaries.

    Strictly for erased handler/plugin boundaries (never protocol hot loops).
    The underlying concrete `I: Io` must outlive every `AnyIo` derived from it.
    """

    var _io_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var _ops: ImmPointer[_AnyIoOps, ImmStaticOrigin]

    @doc_hidden
    @inline(.always)
    def __init__(
        out self,
        io_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        ops: ImmPointer[_AnyIoOps, ImmStaticOrigin],
    ):
        self._io_ptr = io_ptr
        self._ops = ops

    @staticmethod
    @inline(.always)
    def from_io[I: Io](mut io: I) -> Self:
        """Wraps a live concrete `I: Io` in a 16-byte `AnyIo` (0 allocs, static vtable).
        """
        comptime if I == AnyIo:
            return rebind[AnyIo](io).copy()
        comptime static_ops = _make_any_io_ops[I]()
        return Self(
            Pointer(to=io)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            Pointer(to=global_constant[static_ops]()),
        )

    @inline(.always)
    def worker[origin: MutOrigin](ref[origin] self) -> ref[origin] WorkerHandle:
        return (
            self._ops[].worker_fn(self._io_ptr).unsafe_origin_cast[origin]()[]
        )

    @inline(.always)
    def supports_concurrency(self) -> Bool:
        return self._ops[].supports_concurrency_fn(self._io_ptr)

    @inline(.always)
    def io_is_simulated(self) -> Bool:
        return self._ops[].is_simulated_fn(self._io_ptr)

    @inline(.always)
    def io_shard_id(self) -> Int:
        return Int(self._ops[].worker_fn(self._io_ptr)[].shard_id)

    @inline(.always)
    def io_now_ns(mut self) -> UInt64:
        return self._ops[].now_ns_fn(self._io_ptr)

    @inline(.always)
    def io_wall_now_ns(mut self) -> UInt64:
        return self._ops[].wall_now_ns_fn(self._io_ptr)

    @inline(.always)
    def io_fill_random(mut self, buf: Span[mut=True, UInt8, _]) raises IoError:
        self._ops[].fill_random_fn(
            self._io_ptr,
            buf.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            len(buf),
        )

    @inline(.always)
    def io_shard_slab_ptr(
        mut self,
    ) -> Optional[MutPointer[SlabAllocator[], MutUnsafeUntrackedOrigin]]:
        return self._ops[].shard_slab_ptr_fn(self._io_ptr)

    def async_op[S: Sender](mut self, var sender: S) raises IoError -> S.Value:
        var state = _WaitOpState[S.Value, S.Error]()
        var state_ptr = Pointer(to=state).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wn_ptr = Pointer(to=state.wait_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var op = sender^.connect(_WaitOpReceiver[S.Value, S.Error](state_ptr))
        op.start(self.worker())
        self.io_await_wait_node(wn_ptr)
        var res = state.take_or_raise()
        deinit(op^)
        deinit(state^)
        return res^

    def async_run[F: def(mut Self) -> None](mut self, var f: F):
        f(self)

    def async_run[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        f(self)

    def concurrent[F: def(mut Self) -> None](mut self, var f: F) raises IoError:
        f(self)

    def concurrent[
        F: def(mut Self) raises IoError -> None
    ](mut self, var f: F) raises IoError:
        f(self)

    def io_spawn_raw(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
    ) raises IoError:
        self._ops[].spawn_raw_fn(self._io_ptr, self._ops, entry, arg, done_node)

    def io_spawn_raw_with_stack(
        mut self,
        entry: IoSpawnEntryFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
        usable_stack_bytes: Int,
    ) raises IoError:
        self._ops[].spawn_raw_stack_fn(
            self._io_ptr,
            self._ops,
            entry,
            arg,
            done_node,
            usable_stack_bytes,
        )

    def spawn_task(
        mut self,
        fn_ptr: def(
            mut AnyIo, MutOpaquePointer[MutUnsafeUntrackedOrigin]
        ) thin -> None,
        user_arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        done_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
        usable_stack_bytes: Int = 0,
    ) raises IoError:
        """Spawns a fiber task receiving a valid child `AnyIo` bound to the spawned fiber's `Io`.
        """
        self._ops[].spawn_task_fn(
            self._io_ptr,
            self._ops,
            fn_ptr,
            user_arg,
            done_node,
            usable_stack_bytes,
        )

    def io_await_wait_node(
        mut self, node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin]
    ) raises IoError:
        self._ops[].await_wait_node_fn(self._io_ptr, node)

    def io_yield(mut self) raises IoError:
        self._ops[].yield_fn(self._io_ptr)

    def io_sleep_ns(mut self, delay_ns: UInt64) raises IoError:
        self._ops[].sleep_ns_fn(self._io_ptr, delay_ns)

    def io_sleep_with(
        mut self,
        duration: Duration,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._ops[].sleep_with_fn(self._io_ptr, duration, stop_token)

    def io_accept(mut self, listen_fd: Int32) raises IoError -> Int32:
        return self._ops[].accept_fn(self._io_ptr, listen_fd)

    def io_accept_stoppable(
        mut self, listen_fd: Int32, stop_token: StopToken
    ) raises IoError -> Int32:
        return self._ops[].accept_stop_fn(self._io_ptr, listen_fd, stop_token)

    def io_connect(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
    ) raises IoError:
        self._ops[].connect_fn(
            self._io_ptr,
            fd,
            addr_ptr.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            addr_len,
        )

    def io_connect_with(
        mut self,
        fd: Int32,
        addr_ptr: ImmOpaquePointer[_],
        addr_len: UInt32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._ops[].connect_with_fn(
            self._io_ptr,
            fd,
            addr_ptr.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            addr_len,
            timeout,
            stop_token,
        )

    def io_tcp_bind(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        reuse_port: Bool = True,
        backlog: Int32 = 128,
    ) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
        return self._ops[].tcp_bind_fn(
            self._io_ptr, addr_storage, addr_len, reuse_port, backlog
        )

    def io_tcp_connect(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
    ) raises IoError -> Int32:
        return self._ops[].tcp_connect_fn(self._io_ptr, addr_storage, addr_len)

    def io_tcp_connect_with(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int32:
        return self._ops[].tcp_connect_with_fn(
            self._io_ptr, addr_storage, addr_len, timeout, stop_token
        )

    def io_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        return self._ops[].recv_fn(self._io_ptr, fd, buf, length)

    def io_recv_timeout(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        return self._ops[].recv_timeout_fn(
            self._io_ptr, fd, buf, length, timeout_ns
        )

    def io_recv_stoppable(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self._ops[].recv_stop_fn(
            self._io_ptr, fd, buf, length, stop_token
        )

    def io_recv_with(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ops[].recv_with_fn(
            self._io_ptr, fd, buf, length, timeout, stop_token
        )

    def io_try_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        return self._ops[].try_recv_fn(self._io_ptr, fd, buf, length)

    def io_recv_buffered(
        mut self, fd: Int32, bgid: UInt16
    ) raises IoError -> BufLease:
        return self._ops[].recv_buf_fn(self._io_ptr, fd, bgid)

    def io_recv_buffered_timeout(
        mut self, fd: Int32, bgid: UInt16, timeout_ns: UInt64
    ) raises IoError -> BufLease:
        return self._ops[].recv_buf_timeout_fn(
            self._io_ptr, fd, bgid, timeout_ns
        )

    def io_recv_buffered_stoppable(
        mut self, fd: Int32, bgid: UInt16, stop_token: StopToken
    ) raises IoError -> BufLease:
        return self._ops[].recv_buf_stop_fn(self._io_ptr, fd, bgid, stop_token)

    def io_recv_buffered_timeout_stoppable(
        mut self,
        fd: Int32,
        bgid: UInt16,
        timeout_ns: UInt64,
        stop_token: StopToken,
    ) raises IoError -> BufLease:
        return self._ops[].recv_buf_timeout_stop_fn(
            self._io_ptr, fd, bgid, timeout_ns, stop_token
        )

    def io_send(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        return self._ops[].send_fn(
            self._io_ptr,
            fd,
            buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            length,
        )

    def io_send_timeout(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        return self._ops[].send_timeout_fn(
            self._io_ptr,
            fd,
            buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            length,
            timeout_ns,
        )

    def io_send_stoppable(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self._ops[].send_stop_fn(
            self._io_ptr,
            fd,
            buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            length,
            stop_token,
        )

    def io_send_with(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ops[].send_with_fn(
            self._io_ptr,
            fd,
            buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            length,
            timeout,
            stop_token,
        )

    def io_writev(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        return self._ops[].writev_fn(self._io_ptr, fd, iov, iovcnt)

    def io_writev_with(
        mut self,
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> Int:
        return self._ops[].writev_with_fn(
            self._io_ptr, fd, iov, iovcnt, timeout, stop_token
        )

    def io_readv(
        mut self,
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
    ) raises IoError -> Int:
        return self._ops[].readv_fn(self._io_ptr, fd, iov, iovcnt)

    def io_poll_readable(
        mut self,
        fd: Int32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._ops[].poll_readable_fn(self._io_ptr, fd, timeout, stop_token)

    def io_poll_writable(
        mut self,
        fd: Int32,
        timeout: Optional[Duration] = None,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        self._ops[].poll_writable_fn(self._io_ptr, fd, timeout, stop_token)

    def io_shutdown(mut self, fd: Int32, how: Int32) raises IoError:
        self._ops[].shutdown_fn(self._io_ptr, fd, how)

    def io_local_addr(
        mut self, fd: Int32
    ) raises IoError -> Tuple[sockaddr_storage, UInt32]:
        return self._ops[].local_addr_fn(self._io_ptr, fd)

    def io_peer_addr(
        mut self, fd: Int32
    ) raises IoError -> Tuple[sockaddr_storage, UInt32]:
        return self._ops[].peer_addr_fn(self._io_ptr, fd)

    def io_close(mut self, fd: Int32) raises IoError:
        self._ops[].close_fn(self._io_ptr, fd)

    def io_udp_unbound(mut self) raises IoError -> Int32:
        return self._ops[].udp_unbound_fn(self._io_ptr)

    def io_udp_bind(
        mut self,
        addr_storage: sockaddr_storage,
        addr_len: UInt32,
        reuse_port: Bool = False,
    ) raises IoError -> Tuple[Int32, sockaddr_storage, UInt32]:
        return self._ops[].udp_bind_fn(
            self._io_ptr, addr_storage, addr_len, reuse_port
        )

    def io_recv_from(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int:
        return self._ops[].recv_from_fn(self._io_ptr, fd, msg)

    def io_recv_from_timeout(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        timeout_ns: UInt64,
    ) raises IoError -> Int:
        return self._ops[].recv_from_timeout_fn(
            self._io_ptr, fd, msg, timeout_ns
        )

    def io_recv_from_stoppable(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        stop_token: StopToken,
    ) raises IoError -> Int:
        return self._ops[].recv_from_stop_fn(self._io_ptr, fd, msg, stop_token)

    def io_send_to(
        mut self,
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int:
        return self._ops[].send_to_fn(self._io_ptr, fd, msg)

    def io_pipe_read(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) raises IoError -> Int:
        return self._ops[].pipe_read_fn(self._io_ptr, fd, buf, length)

    def io_pipe_write(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
    ) raises IoError -> Int:
        return self._ops[].pipe_write_fn(
            self._io_ptr,
            fd,
            buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            length,
        )

    def io_wait_pid(mut self, pid: Int32) raises IoError:
        self._ops[].wait_pid_fn(self._io_ptr, pid)

    def io_wait_pid_stoppable(
        mut self, pid: Int32, stop_token: StopToken
    ) raises IoError:
        self._ops[].wait_pid_stop_fn(self._io_ptr, pid, stop_token)

    def io_recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self._ops[].recycle_buf_fn(self._io_ptr, bgid, bid, flags)

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self._ops[].recycle_buf_fn(self._io_ptr, bgid, bid, flags)

    def io_file_open(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Int32:
        return self._ops[].file_open_fn(self._io_ptr, path, flags, mode)

    def io_openat(
        mut self, path: String, flags: c_int, mode: c_int = 0o644
    ) raises IoError -> Int32:
        return self._ops[].openat_fn(self._io_ptr, path, flags, mode)

    def io_openat(
        mut self,
        dirfd: Int32,
        rel_path: String,
        flags: c_int,
        mode: c_int = 0o644,
    ) raises IoError -> Int32:
        return self._ops[].openat_dirfd_fn(
            self._io_ptr, dirfd, rel_path, flags, mode
        )

    def io_file_read(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        return self._ops[].file_read_fn(self._io_ptr, fd, buf, length, offset)

    def io_file_write(
        mut self,
        fd: Int32,
        buf: ImmPointer[UInt8, _],
        length: Int,
        offset: Int64,
    ) raises IoError -> Int:
        return self._ops[].file_write_fn(
            self._io_ptr,
            fd,
            buf.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            length,
            offset,
        )

    def io_fsync(mut self, fd: Int32, full_sync: Bool) raises IoError:
        self._ops[].fsync_fn(self._io_ptr, fd, full_sync)

    def io_fstat(mut self, fd: Int32) raises IoError -> ProactorFileStat:
        return self._ops[].fstat_fn(self._io_ptr, fd)

    def io_statx(
        mut self, path: String, follow_symlinks: Bool = True
    ) raises IoError -> ProactorFileStat:
        return self._ops[].statx_fn(self._io_ptr, path, follow_symlinks)

    def io_mkdirat(mut self, path: String, mode: c_int = 0o755) raises IoError:
        self._ops[].mkdirat_fn(self._io_ptr, path, mode)

    def io_unlinkat(
        mut self, path: String, is_dir: Bool = False
    ) raises IoError:
        self._ops[].unlinkat_fn(self._io_ptr, path, is_dir)

    def io_unlinkat(
        mut self, dirfd: Int32, rel_path: String, is_dir: Bool = False
    ) raises IoError:
        self._ops[].unlinkat_dirfd_fn(self._io_ptr, dirfd, rel_path, is_dir)

    def io_renameat(mut self, src: String, dst: String) raises IoError:
        self._ops[].renameat_fn(self._io_ptr, src, dst)

    def io_ftruncate(mut self, fd: Int32, size: Int64) raises IoError:
        self._ops[].ftruncate_fn(self._io_ptr, fd, size)

    def io_read_dir(mut self, path: String) raises IoError -> List[String]:
        return self._ops[].read_dir_fn(self._io_ptr, path)

    def io_canonicalize(mut self, path: String) raises IoError -> String:
        return self._ops[].canonicalize_fn(self._io_ptr, path)

    def io_blocking(
        mut self,
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises IoError -> Int32:
        return self._ops[].blocking_fn(self._io_ptr, work_fn, ctx)

    def io_sim_dns_lookup(
        mut self, host: String
    ) raises IoError -> Tuple[List[String], UInt16]:
        return self._ops[].sim_dns_lookup_fn(self._io_ptr, host)
