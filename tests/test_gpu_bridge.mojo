"""Wave 6 Test Suite (`M6-T`): `perno_gpu` Domain, `IoBuffer`, `GpuCompletionBridge`, & LD-6 Isolation."""

from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.ffi import OwnedDLHandle
from std.memory import (
    Allocation,
    ImmPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    OwnedPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.os import getenv, remove
from std.os.path import exists
from std.subprocess import run
from std.sys import CompilationTarget, inlined_assembly, size_of
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from perno.core.error import IoError
from perno.core.header import (
    CompleteFn,
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.traits import (
    IoBuffer,
    IoBufferDomain,
    OperationState,
    Receiver,
    Sender,
)
from perno.core.waker import (
    DoorbellHandle,
    PARK_PARKED,
    PARK_RUNNING,
    ShardWaker,
    TickPollHook,
    WaitNode,
)
from perno.io import (
    File,
    Io,
    OpenOptions,
    ProactorIo,
    SockAddr,
    TcpListener,
    TcpStream,
)
from perno.io.fs import FileReadAtSender, FileWriteAtSender
from perno.io.tcp import RecvSender, SendSender
from perno.proactor import DefaultProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor, ProactorConfig
from perno.sched.ops import block_on
from perno.sched.worker import CoreShard
from perno.sys.arch import cpu_relax
from perno.sys.posix import (
    MAP_ANONYMOUS,
    MAP_PRIVATE,
    PROT_READ,
    PROT_WRITE,
    getpid,
    mmap,
    munmap,
)
from perno.sys.thread import Thread

from perno_gpu.domain import (
    DEFAULT_GPU_POLL_INTERVAL_NS,
    EventQueryProvider,
    GpuCompletionBridge,
    PinnedIoBuffer,
    PinnedMemProvider,
)
from perno_gpu.max_bridge import (
    DeviceGraphGate,
    HostToGpuGate,
    MaxCompletionFlag,
    MaxCudaHostCallbackBridge,
    MaxGpuEventPoller,
    MaxHalEventPoller,
    MaxHostBuffer,
    MaxPinnedIoBuffer,
    PinnedBufLease,
    PinnedBufPool,
)
from perno_gpu.pipeline import (
    GpuBackendKind,
    GpuPipelineExecutor,
    gpu_bias,
    gpu_clamp,
    gpu_relu,
    gpu_scale,
)


# ===-----------------------------------------------------------------------===#
# Shared Helpers & Allocation / Leak Accounting
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _pin_keep_alive(p: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


@inline(.always)
def _pin_stack[T: AnyType](mut val: T):
    """Compiler barrier preventing Mojo ASAP `lifetime.end` / `__deinit__`
    before untracked-pointer or async uses complete."""
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=val).unsafe_bitcast[NoneType]())


def _unlink_file(path: String):
    if exists(path):
        try:
            remove(path)
        except:
            pass


struct _LeakTracker(Defaultable, not Movable):
    var allocs: Atomic[Int64]
    var frees: Atomic[Int64]

    def __init__(out self):
        self.allocs = Atomic[Int64](0)
        self.frees = Atomic[Int64](0)

    def on_alloc(mut self):
        _ = self.allocs.fetch_add[ordering=Ordering.relaxed](Int64(1))

    def on_free(mut self):
        _ = self.frees.fetch_add[ordering=Ordering.relaxed](Int64(1))

    def live_count(self) -> Int64:
        return (
            self.allocs.load[ordering=Ordering.acquire]()
            - self.frees.load[ordering=Ordering.acquire]()
        )


# ===-----------------------------------------------------------------------===#
# Test Doubles: `MockPinnedHostBuffer` & `MockGpuCompletionFlag`
# ===-----------------------------------------------------------------------===#


struct MockPinnedHostBuffer(Deinitable, PinnedMemProvider):
    """Test double for `max.gpu.host.HostBuffer` implementing `PinnedMemProvider`.
    """

    var _ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var _len: Int
    var _alloc_len: Int
    var _owns: Bool
    var _tracker: Optional[MutPointer[_LeakTracker, MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        byte_len: Int,
        tracker: Optional[
            MutPointer[_LeakTracker, MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        var alloc_len = byte_len if byte_len > 0 else 1
        var a = alloc(Layout[UInt8](length=alloc_len))
        var p = a.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        for i in range(alloc_len):
            p.unsafe_offset(i).unsafe_write(UInt8(0))
        _ = a^.unsafe_leak()
        self._ptr = p
        self._len = byte_len
        self._alloc_len = alloc_len
        self._owns = True
        self._tracker = tracker
        if case .some(t) = self._tracker:
            t[].on_alloc()

    def __init__(out self, *, deinit move: Self):
        self._ptr = move._ptr
        self._len = move._len
        self._alloc_len = move._alloc_len
        self._owns = move._owns
        self._tracker = move._tracker

    def __deinit__(deinit self):
        if self._owns:
            if case .some(t) = self._tracker:
                t[].on_free()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=self._ptr,
                    layout=Layout[UInt8](length=self._alloc_len),
                )
            )

    def ptr(mut self) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        return self._ptr

    def byte_len(self) -> Int:
        return self._len


struct MockGpuCompletionFlag(Deinitable, EventQueryProvider):
    """Non-blocking test double for `max.gpu.host.CompletionFlag`."""

    var _flag_ptr: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]
    var _owns: Bool
    var _tracker: Optional[MutPointer[_LeakTracker, MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        initial_ready: Bool = False,
        tracker: Optional[
            MutPointer[_LeakTracker, MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        var fa = alloc(Layout[Atomic[UInt8]](length=1))
        var fp = fa.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        fp.unsafe_write(Atomic[UInt8](UInt8(1) if initial_ready else UInt8(0)))
        _ = fa^.unsafe_leak()
        self._flag_ptr = fp
        self._owns = True
        self._tracker = tracker
        if case .some(t) = self._tracker:
            t[].on_alloc()

    def __init__(out self, *, deinit move: Self):
        self._flag_ptr = move._flag_ptr
        self._owns = move._owns
        self._tracker = move._tracker

    def __deinit__(deinit self):
        if self._owns:
            if case .some(t) = self._tracker:
                t[].on_free()
            self._flag_ptr.unsafe_deinit_pointee()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=self._flag_ptr,
                    layout=Layout[Atomic[UInt8]](length=1),
                )
            )

    def flag_ptr(
        mut self,
    ) -> MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]:
        return self._flag_ptr

    def mark_ready(mut self):
        self._flag_ptr[].store[ordering=Ordering.release](UInt8(1))

    def is_ready(self) -> Bool:
        return self._flag_ptr[].load[ordering=Ordering.acquire]() != UInt8(0)


# ===-----------------------------------------------------------------------===#
# 1. `PinnedIoBuffer` & `IoBuffer` Trait Conformance Tests
# ===-----------------------------------------------------------------------===#


def _assert_io_buffer_contract[
    B: IoBuffer
](mut buf: B, expected_len: Int, expected_reg: Int32) raises:
    var p = buf.io_ptr()
    assert_true(UInt(Int(p)) != UInt(0), "IoBuffer.io_ptr() must be non-null")
    assert_equal(buf.io_len(), expected_len)
    assert_equal(buf.io_domain_kind(), IoBufferDomain.GPU_PINNED)
    assert_equal(buf.io_domain_kind().raw_value(), UInt8(3))
    assert_equal(buf.io_reg_index(), expected_reg)


def test_pinned_io_buffer_trait_and_zero_leak() raises:
    var tracker = _LeakTracker()
    var tracker_ptr = Pointer(to=tracker).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(tracker_ptr.unsafe_bitcast[NoneType]())

    # Scope 1: default reg_index (-1)
    var prov1 = MockPinnedHostBuffer(256, Optional(tracker_ptr))
    var pinned1 = PinnedIoBuffer[MockPinnedHostBuffer](prov1^)
    _assert_io_buffer_contract(pinned1, 256, Int32(-1))

    var ptr1 = pinned1.io_ptr()
    for i in range(256):
        ptr1.unsafe_offset(i).unsafe_write(UInt8((i * 7 + 3) & 0xFF))
    for i in range(256):
        assert_equal(ptr1.unsafe_offset(i)[], UInt8((i * 7 + 3) & 0xFF))
    _ = pinned1^

    assert_equal(tracker.allocs.load[ordering=Ordering.acquire](), Int64(1))
    assert_equal(tracker.live_count(), Int64(0))

    # Scope 2: explicit registered buffer index + move transfer
    var prov2 = MockPinnedHostBuffer(4096, Optional(tracker_ptr))
    var pinned2 = PinnedIoBuffer[MockPinnedHostBuffer](
        prov2^, reg_index=Int32(4)
    )
    var pinned2_moved = pinned2^
    _assert_io_buffer_contract(pinned2_moved, 4096, Int32(4))
    _ = pinned2_moved^

    assert_equal(tracker.allocs.load[ordering=Ordering.acquire](), Int64(2))
    assert_equal(tracker.live_count(), Int64(0))


# ===-----------------------------------------------------------------------===#
# 2. NIC / File -> `PinnedIoBuffer` DMA Flow (`SimProactor` & `KqueueProactor`)
# ===-----------------------------------------------------------------------===#


def test_sim_proactor_nic_and_file_to_pinned_io_buffer() raises:
    var tracker = _LeakTracker()
    var tracker_ptr = Pointer(to=tracker).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(tracker_ptr.unsafe_bitcast[NoneType]())

    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var proactor_ptr = shard.proactor_ptr()

    # 1. NIC socket pair -> PinnedIoBuffer RX DMA flow
    var pair = proactor_ptr[].create_socket_pair()
    var tx_fd = pair[0]
    var rx_fd = pair[1]

    comptime MSG_LEN = 128
    var tx_buf = Array[UInt8, MSG_LEN](fill=UInt8(0))
    for i in range(MSG_LEN):
        tx_buf[i] = UInt8((i * 11 + 5) & 0xFF)

    var rx_pinned = PinnedIoBuffer[MockPinnedHostBuffer](
        MockPinnedHostBuffer(MSG_LEN, Optional(tracker_ptr))
    )
    assert_equal(rx_pinned.io_domain_kind(), IoBufferDomain.GPU_PINNED)
    assert_equal(rx_pinned.io_domain_kind().raw_value(), UInt8(3))

    var sent = shard.block_on(
        SendSender[SimProactor](
            proactor_ptr,
            tx_fd,
            tx_buf.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            MSG_LEN,
        )
    )
    assert_equal(sent, MSG_LEN)

    var recvd = shard.block_on(
        RecvSender[SimProactor](
            proactor_ptr,
            rx_fd,
            rx_pinned.io_ptr(),
            rx_pinned.io_len(),
        )
    )
    assert_equal(recvd, MSG_LEN)

    var rx_ptr = rx_pinned.io_ptr()
    for i in range(MSG_LEN):
        assert_equal(rx_ptr.unsafe_offset(i)[], tx_buf[i])

    # 2. PinnedIoBuffer -> SimProactor virtual disk file -> second PinnedIoBuffer
    var file_fd = proactor_ptr[].create_file(0)
    var dst_pinned = PinnedIoBuffer[MockPinnedHostBuffer](
        MockPinnedHostBuffer(MSG_LEN, Optional(tracker_ptr))
    )

    var nw = shard.block_on(
        FileWriteAtSender[SimProactor](
            proactor_ptr,
            file_fd,
            rx_pinned.io_ptr().unsafe_mut_cast[False](),
            rx_pinned.io_len(),
            Int64(0),
        )
    )
    assert_equal(nw, MSG_LEN)

    var nr = shard.block_on(
        FileReadAtSender[SimProactor](
            proactor_ptr,
            file_fd,
            dst_pinned.io_ptr(),
            dst_pinned.io_len(),
            Int64(0),
        )
    )
    assert_equal(nr, MSG_LEN)

    var dst_ptr = dst_pinned.io_ptr()
    for i in range(MSG_LEN):
        assert_equal(dst_ptr.unsafe_offset(i)[], tx_buf[i])

    assert_true(proactor_ptr[].verify_zero_leaks())
    _ = tx_buf
    _ = rx_pinned^
    _ = dst_pinned^
    _ = shard
    assert_equal(tracker.live_count(), Int64(0))


def test_kqueue_proactor_nic_and_file_to_pinned_io_buffer() raises:
    comptime if (
        not CompilationTarget.is_macos() and not CompilationTarget.is_linux()
    ):
        return

    var tracker = _LeakTracker()
    var tracker_ptr = Pointer(to=tracker).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(tracker_ptr.unsafe_bitcast[NoneType]())

    var pid = getpid()
    var file_path = String(t"/tmp/perno_gpu_dma_{pid}.bin")
    _unlink_file(file_path)

    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var proactor_ptr = shard.proactor_ptr()
    var io = ProactorIo[DefaultProactor](shard)

    try:
        comptime PAYLOAD_LEN = 256
        var tx_pinned = PinnedIoBuffer[MockPinnedHostBuffer](
            MockPinnedHostBuffer(PAYLOAD_LEN, Optional(tracker_ptr))
        )
        var rx_pinned = PinnedIoBuffer[MockPinnedHostBuffer](
            MockPinnedHostBuffer(PAYLOAD_LEN, Optional(tracker_ptr))
        )
        var file_rx_pinned = PinnedIoBuffer[MockPinnedHostBuffer](
            MockPinnedHostBuffer(PAYLOAD_LEN, Optional(tracker_ptr))
        )

        var tx_ptr = tx_pinned.io_ptr()
        for i in range(PAYLOAD_LEN):
            tx_ptr.unsafe_offset(i).unsafe_write(UInt8((i * 13 + 7) & 0xFF))

        # 1. TCP loopback NIC -> PinnedIoBuffer via DefaultProactor
        var listener = TcpListener.bind(SockAddr.loopback(0))
        var addr = listener.local_addr()
        var client = TcpStream.connect(io, addr)
        var server = listener.accept(io)

        var total_sent = 0
        while total_sent < PAYLOAD_LEN:
            var n = shard.block_on(
                SendSender[DefaultProactor](
                    proactor_ptr,
                    client.fd,
                    tx_pinned.io_ptr()
                    .unsafe_offset(total_sent)
                    .unsafe_mut_cast[False](),
                    PAYLOAD_LEN - total_sent,
                )
            )
            assert_true(n > 0)
            total_sent += n

        var total_recvd = 0
        while total_recvd < PAYLOAD_LEN:
            var n = shard.block_on(
                RecvSender[DefaultProactor](
                    proactor_ptr,
                    server.fd,
                    rx_pinned.io_ptr().unsafe_offset(total_recvd),
                    PAYLOAD_LEN - total_recvd,
                )
            )
            assert_true(n > 0)
            total_recvd += n

        var rx_ptr = rx_pinned.io_ptr()
        for i in range(PAYLOAD_LEN):
            assert_equal(rx_ptr.unsafe_offset(i)[], tx_ptr.unsafe_offset(i)[])

        client^.close(io)
        server^.close(io)
        listener^.close(io)

        # 2. PinnedIoBuffer -> File write_at -> sync_all -> read_at -> PinnedIoBuffer
        var opts = (
            OpenOptions()
            .with_read(True)
            .with_write(True)
            .with_create(True)
            .with_truncate(True)
        )
        var f = File.open(file_path, opts)
        var nw = f.write_at(
            io,
            Int64(0),
            rx_pinned.io_ptr().unsafe_mut_cast[False](),
            rx_pinned.io_len(),
        )
        assert_equal(nw, PAYLOAD_LEN)
        f.sync_all(io, full_sync=False)
        var nr = f.read_at(
            io,
            Int64(0),
            file_rx_pinned.io_ptr(),
            file_rx_pinned.io_len(),
        )
        assert_equal(nr, PAYLOAD_LEN)
        f^.close(io)

        var file_ptr = file_rx_pinned.io_ptr()
        for i in range(PAYLOAD_LEN):
            assert_equal(file_ptr.unsafe_offset(i)[], tx_ptr.unsafe_offset(i)[])

        _ = tx_pinned^
        _ = rx_pinned^
        _ = file_rx_pinned^
    finally:
        _unlink_file(file_path)

    _ = io
    _ = shard
    assert_equal(tracker.live_count(), Int64(0))


# ===-----------------------------------------------------------------------===#
# 3. `GpuCompletionBridge`: Step C `TickPollHook` & External `ShardWaker` Tests
# ===-----------------------------------------------------------------------===#


struct _GpuOpCompletionLog(Defaultable, not Movable):
    var completed_count: Atomic[Int]
    var last_tag: Atomic[UInt32]
    var sum_tags: Atomic[Int64]
    var waker_dispatches: Atomic[Int]

    def __init__(out self):
        self.completed_count = Atomic[Int](0)
        self.last_tag = Atomic[UInt32](0)
        self.sum_tags = Atomic[Int64](0)
        self.waker_dispatches = Atomic[Int](0)


struct _GpuTrackedOp(not Movable):
    var header: IntrusiveOpHeader
    var log: MutPointer[_GpuOpCompletionLog, MutUnsafeUntrackedOrigin]
    var op_id: UInt32

    def __init__(
        out self,
        log: MutPointer[_GpuOpCompletionLog, MutUnsafeUntrackedOrigin],
        op_id: UInt32,
        complete_fn: CompleteFn = _gpu_tracked_op_complete,
    ):
        self.header = IntrusiveOpHeader(OpKind.POLL, complete_fn, op_id)
        self.log = log
        self.op_id = op_id


def _gpu_tracked_op_complete(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var self_ptr = op.unsafe_bitcast[_GpuTrackedOp]()
    op[].res = res
    op[].flags = flags
    op[].state = OpStateCode.DONE
    self_ptr[].log[].last_tag.store[ordering=Ordering.release](self_ptr[].op_id)
    _ = (
        self_ptr[]
        .log[]
        .sum_tags.fetch_add[ordering=Ordering.relaxed](Int64(self_ptr[].op_id))
    )
    _ = self_ptr[].log[].completed_count.fetch_add[ordering=Ordering.release](1)


def _gpu_external_waker_complete(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var self_ptr = op.unsafe_bitcast[_GpuTrackedOp]()
    op[].res = res
    op[].flags = flags
    op[].state = OpStateCode.DONE
    _ = (
        self_ptr[]
        .log[]
        .waker_dispatches.fetch_add[ordering=Ordering.release](1)
    )
    _ = self_ptr[].log[].completed_count.fetch_add[ordering=Ordering.release](1)


def test_gpu_completion_bridge_step_c_nonblocking_poll() raises:
    var tracker = _LeakTracker()
    var tracker_ptr = Pointer(to=tracker).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(tracker_ptr.unsafe_bitcast[NoneType]())

    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MockGpuCompletionFlag](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var log = _GpuOpCompletionLog()
    var log_ptr = Pointer(to=log).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())

    # Register 3 pending GPU events (initially unready)
    var ev1 = MockGpuCompletionFlag(False, Optional(tracker_ptr))
    var ev2 = MockGpuCompletionFlag(False, Optional(tracker_ptr))
    var ev3 = MockGpuCompletionFlag(False, Optional(tracker_ptr))
    var f1 = ev1.flag_ptr()
    var f2 = ev2.flag_ptr()
    var f3 = ev3.flag_ptr()

    var op1 = _GpuTrackedOp(log_ptr, UInt32(10))
    var op2 = _GpuTrackedOp(log_ptr, UInt32(20))
    var op3 = _GpuTrackedOp(log_ptr, UInt32(30))
    _pin_keep_alive(
        Pointer(to=op1)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=op2)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=op3)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var op1_ptr = Pointer(to=op1.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var op2_ptr = Pointer(to=op2.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var op3_ptr = Pointer(to=op3.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    bridge.register_event(ev1^, op1_ptr)
    bridge.register_event(ev2^, op2_ptr)
    bridge.register_event(ev3^, op3_ptr)
    assert_equal(bridge.pending_count(), 3)

    # Tick 1: none ready -> non-blocking poll completes 0 ops and never stalls
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 0)
    assert_equal(bridge.pending_count(), 3)

    # Flip event 2 out-of-order; Step C must complete only op2
    f2[].store[ordering=Ordering.release](UInt8(1))
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 1)
    assert_equal(log.last_tag.load[ordering=Ordering.acquire](), UInt32(20))
    assert_equal(bridge.pending_count(), 2)
    assert_true(op2.header.is_done())
    assert_false(op1.header.is_done())
    assert_false(op3.header.is_done())

    # Flip events 1 and 3; next Step C drains remaining two
    f1[].store[ordering=Ordering.release](UInt8(1))
    f3[].store[ordering=Ordering.release](UInt8(1))
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 3)
    assert_equal(log.sum_tags.load[ordering=Ordering.acquire](), Int64(60))
    assert_equal(bridge.pending_count(), 0)
    assert_true(op1.header.is_done())
    assert_true(op3.header.is_done())
    _pin_keep_alive(
        Pointer(to=op1)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=op2)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=op3)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())

    # Also verify notify_external() injects onto MPSC inbox and increments counter
    var op_ext = _GpuTrackedOp(log_ptr, UInt32(40))
    op_ext.header.complete_fn = _gpu_external_waker_complete
    _pin_keep_alive(
        Pointer(to=op_ext)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var op_ext_ptr = Pointer(to=op_ext.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    bridge.notify_external(op_ext_ptr)
    assert_equal(bridge.total_external_wakes(), 1)
    _ = shard.run_one_tick()
    assert_equal(log.waker_dispatches.load[ordering=Ordering.acquire](), 1)
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 4)
    assert_true(op_ext.header.is_done())
    _pin_keep_alive(
        Pointer(to=op_ext)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )

    # Clear pending flags and drop bridge -> zero leaks!
    _ = bridge^
    _ = shard
    assert_equal(tracker.allocs.load[ordering=Ordering.acquire](), Int64(3))
    assert_equal(tracker.live_count(), Int64(0))


struct _ShardLoopArgs:
    var shard: MutPointer[CoreShard[DefaultProactor], MutUnsafeUntrackedOrigin]
    var stop_flag: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        shard: MutPointer[CoreShard[DefaultProactor], MutUnsafeUntrackedOrigin],
        stop_flag: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
    ):
        self.shard = shard
        self.stop_flag = stop_flag


def _shard_loop_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_ShardLoopArgs]()
    a[].shard[].run_loop(a[].stop_flag[])
    return arg


def test_gpu_completion_bridge_external_waker_on_parked_kqueue_shard() raises:
    comptime if (
        not CompilationTarget.is_macos() and not CompilationTarget.is_linux()
    ):
        return

    var tracker = _LeakTracker()
    var tracker_ptr = Pointer(to=tracker).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(tracker_ptr.unsafe_bitcast[NoneType]())

    var shard_alloc = alloc(Layout[CoreShard[DefaultProactor]](length=1))
    var shard_ptr = shard_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _mk_live_shard() -> CoreShard[DefaultProactor]:
        return CoreShard[DefaultProactor](shard_id=UInt16(0), minimal_spin=True)

    shard_ptr.unsafe_write(init_with=_mk_live_shard)

    try:
        var bridge = GpuCompletionBridge[MockGpuCompletionFlag](
            shard_ptr[].waker()
        )
        var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
        shard_ptr[].set_tick_poll_hook(bridge.as_tick_poll_hook())

        var log = _GpuOpCompletionLog()
        var log_ptr = Pointer(to=log).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())

        # 1. Register an unready GPU flag for Step C polling
        var ev_poll = MockGpuCompletionFlag(False, Optional(tracker_ptr))
        var ev_poll_flag = ev_poll.flag_ptr()
        var op_poll = _GpuTrackedOp(log_ptr, UInt32(101))
        _pin_keep_alive(
            Pointer(to=op_poll)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var op_poll_ptr = Pointer(to=op_poll.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        bridge.register_event(ev_poll^, op_poll_ptr)

        # 2. Prepare a separate intrusive op woken directly via external ShardWaker
        var op_wake = _GpuTrackedOp(log_ptr, UInt32(202))
        op_wake.header.complete_fn = _gpu_external_waker_complete
        _pin_keep_alive(
            Pointer(to=op_wake)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var op_wake_ptr = Pointer(to=op_wake.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        var stop_flag = Atomic[UInt8](0)
        var stop_ptr = Pointer(to=stop_flag).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _pin_keep_alive(stop_ptr.unsafe_bitcast[NoneType]())
        var args_alloc = alloc(Layout[_ShardLoopArgs](length=1))
        var args_ptr = args_alloc.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        args_ptr.unsafe_write(_ShardLoopArgs(shard_ptr, stop_ptr))

        var worker_thread: Thread
        try:
            worker_thread = Thread.spawn(
                _shard_loop_entry, args_ptr.unsafe_bitcast[NoneType]()
            )
        except e:
            dealloc(args_alloc^)
            raise e^

        try:
            # Wait until the shard actually enters PARK_PARKED inside kevent64
            var park_ptr = shard_ptr[].park_state_ptr()
            var spin_wait = 0
            while park_ptr[].load[ordering=Ordering.acquire]() != PARK_PARKED:
                cpu_relax()
                spin_wait += 1
                if spin_wait > 5_000_000:
                    break

            # Mark GPU flag ready and wake the parked shard externally via bridge.notify_external!
            # Zero dedicated polling threads are spawned by perno_gpu; external callback
            # simply marks readiness / pushes completion and rings ShardWaker.
            ev_poll_flag[].store[ordering=Ordering.release](UInt8(1))
            bridge.notify_external(op_wake_ptr)

            # Wait for both the external ShardWaker MPSC op and Step C TickPollHook op
            var wait_iters = 0
            while log.completed_count.load[ordering=Ordering.acquire]() < 2:
                cpu_relax()
                wait_iters += 1
                if wait_iters >= 50_000_000:
                    raise Error(
                        "timed out waiting for parked shard to complete GPU ops"
                    )
        finally:
            stop_flag.store[ordering=Ordering.release](UInt8(1))
            shard_ptr[].doorbell().ring_if_parked()
            _ = worker_thread.join()
            dealloc(args_alloc^)

        assert_equal(log.waker_dispatches.load[ordering=Ordering.acquire](), 1)
        assert_equal(log.sum_tags.load[ordering=Ordering.acquire](), Int64(101))
        assert_equal(bridge.total_external_wakes(), 1)
        assert_equal(bridge.total_polled_ready(), 1)
        assert_true(op_poll.header.is_done())
        assert_true(op_wake.header.is_done())
        assert_equal(bridge.pending_count(), 0)

        _pin_keep_alive(stop_ptr.unsafe_bitcast[NoneType]())
        _pin_keep_alive(
            Pointer(to=op_poll)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=op_wake)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
        _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
        _ = bridge^
    finally:
        shard_ptr.unsafe_deinit_pointee()
        dealloc(shard_alloc^)

    _pin_keep_alive(tracker_ptr.unsafe_bitcast[NoneType]())
    assert_equal(tracker.live_count(), Int64(0))


struct _ConcurrentNotifyArgs(Movable):
    var bridge: MutPointer[
        GpuCompletionBridge[MockGpuCompletionFlag], MutUnsafeUntrackedOrigin
    ]
    var ops: MutPointer[_GpuTrackedOp, MutUnsafeUntrackedOrigin]
    var count: Int
    var use_node_api: Bool
    var start_barrier: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        bridge: MutPointer[
            GpuCompletionBridge[MockGpuCompletionFlag], MutUnsafeUntrackedOrigin
        ],
        ops: MutPointer[_GpuTrackedOp, MutUnsafeUntrackedOrigin],
        count: Int,
        use_node_api: Bool,
        start_barrier: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin],
    ):
        self.bridge = bridge
        self.ops = ops
        self.count = count
        self.use_node_api = use_node_api
        self.start_barrier = start_barrier


def _concurrent_notify_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_ConcurrentNotifyArgs]()
    _ = a[].start_barrier[].fetch_add[ordering=Ordering.release](1)
    while a[].start_barrier[].load[ordering=Ordering.acquire]() < 2:
        cpu_relax()
    for i in range(a[].count):
        var hdr_ptr = Pointer(
            to=a[].ops.unsafe_offset(i)[].header
        ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        if a[].use_node_api and (i & 1) == 1:
            a[].bridge[].notify_external_node(hdr_ptr[].as_mpsc_node_ptr())
        else:
            a[].bridge[].notify_external(hdr_ptr)
        if (i & 7) == 7:
            cpu_relax()
    return arg


def test_gpu_completion_bridge_concurrent_notify_external_vs_poll_pending() raises:
    comptime if (
        not CompilationTarget.is_macos() and not CompilationTarget.is_linux()
    ):
        return

    comptime NUM_POLL_OPS: Int = 16
    comptime EXT_OPS_PER_THREAD: Int = 100
    comptime TOTAL_EXT_OPS: Int = 2 * EXT_OPS_PER_THREAD

    var tracker = _LeakTracker()
    var tracker_ptr = Pointer(to=tracker).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(tracker_ptr.unsafe_bitcast[NoneType]())

    var shard_alloc = alloc(Layout[CoreShard[DefaultProactor]](length=1))
    var shard_ptr = shard_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _mk_live_shard() -> CoreShard[DefaultProactor]:
        return CoreShard[DefaultProactor](shard_id=UInt16(0), minimal_spin=True)

    shard_ptr.unsafe_write(init_with=_mk_live_shard)

    var bridge_alloc = alloc(
        Layout[GpuCompletionBridge[MockGpuCompletionFlag]](length=1)
    )
    var bridge_ptr = bridge_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _mk_bridge() {
        imm shard_ptr
    } -> GpuCompletionBridge[MockGpuCompletionFlag]:
        return GpuCompletionBridge[MockGpuCompletionFlag](shard_ptr[].waker())

    bridge_ptr.unsafe_write(init_with=_mk_bridge)
    shard_ptr[].set_tick_poll_hook(bridge_ptr[].as_tick_poll_hook())

    var log = _GpuOpCompletionLog()
    var log_ptr = Pointer(to=log).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())

    var poll_ops_alloc = alloc(Layout[_GpuTrackedOp](length=NUM_POLL_OPS))
    var poll_ops_ptr = poll_ops_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var ext_ops_alloc = alloc(Layout[_GpuTrackedOp](length=TOTAL_EXT_OPS))
    var ext_ops_ptr = ext_ops_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var flag_ptrs = List[MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]](
        capacity=NUM_POLL_OPS
    )

    for i in range(NUM_POLL_OPS):
        var tag_i = UInt32(i + 1)

        def _mk_poll_op() {imm log_ptr, imm tag_i} -> _GpuTrackedOp:
            return _GpuTrackedOp(log_ptr, tag_i)

        poll_ops_ptr.unsafe_offset(i).unsafe_write(init_with=_mk_poll_op)
        var ev = MockGpuCompletionFlag(False, Optional(tracker_ptr))
        flag_ptrs.append(ev.flag_ptr())
        var hdr_ptr = Pointer(
            to=poll_ops_ptr.unsafe_offset(i)[].header
        ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        bridge_ptr[].register_event(ev^, hdr_ptr)

    for i in range(TOTAL_EXT_OPS):
        var tag_i = UInt32(1000 + i)

        def _mk_ext_op() {imm log_ptr, imm tag_i} -> _GpuTrackedOp:
            return _GpuTrackedOp(log_ptr, tag_i, _gpu_external_waker_complete)

        ext_ops_ptr.unsafe_offset(i).unsafe_write(init_with=_mk_ext_op)

    var stop_flag = Atomic[UInt8](0)
    var stop_ptr = Pointer(to=stop_flag).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(stop_ptr.unsafe_bitcast[NoneType]())
    var s_args_alloc = alloc(Layout[_ShardLoopArgs](length=1))
    var s_args_ptr = s_args_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    s_args_ptr.unsafe_write(_ShardLoopArgs(shard_ptr, stop_ptr))

    var start_barrier = Atomic[Int](0)
    var barrier_ptr = Pointer(to=start_barrier).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var n_args_alloc = alloc(Layout[_ConcurrentNotifyArgs](length=2))
    var n_args_ptr = n_args_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    n_args_ptr.unsafe_offset(0).unsafe_write(
        _ConcurrentNotifyArgs(
            bridge_ptr,
            ext_ops_ptr,
            EXT_OPS_PER_THREAD,
            False,
            barrier_ptr,
        )
    )
    n_args_ptr.unsafe_offset(1).unsafe_write(
        _ConcurrentNotifyArgs(
            bridge_ptr,
            ext_ops_ptr.unsafe_offset(EXT_OPS_PER_THREAD),
            EXT_OPS_PER_THREAD,
            True,
            barrier_ptr,
        )
    )

    try:
        var shard_thread = Thread.spawn(
            _shard_loop_entry, s_args_ptr.unsafe_bitcast[NoneType]()
        )
        try:
            var t0 = Thread.spawn(
                _concurrent_notify_entry,
                n_args_ptr.unsafe_offset(0).unsafe_bitcast[NoneType](),
            )
            var t1 = Thread.spawn(
                _concurrent_notify_entry,
                n_args_ptr.unsafe_offset(1).unsafe_bitcast[NoneType](),
            )

            # Flip GPU completion flags concurrently while t0/t1 hammer
            # bridge.notify_external / notify_external_node and CoreShard runs poll_pending!
            for i in range(NUM_POLL_OPS):
                flag_ptrs[i][].store[ordering=Ordering.release](UInt8(1))
                for _ in range(50):
                    cpu_relax()

            _ = t0.join()
            _ = t1.join()
            _pin_stack(start_barrier)

            var wait_iters = 0
            while (
                log.completed_count.load[ordering=Ordering.acquire]()
                < NUM_POLL_OPS + TOTAL_EXT_OPS
            ):
                cpu_relax()
                wait_iters += 1
                if wait_iters >= 100_000_000:
                    raise Error(
                        "timed out waiting for concurrent GPU bridge ops"
                    )
        finally:
            stop_flag.store[ordering=Ordering.release](UInt8(1))
            shard_ptr[].doorbell().ring_if_parked()
            _ = shard_thread.join()

        assert_equal(bridge_ptr[].total_external_wakes(), TOTAL_EXT_OPS)
        assert_equal(bridge_ptr[].total_polled_ready(), NUM_POLL_OPS)
        assert_equal(bridge_ptr[].pending_count(), 0)
        assert_equal(
            log.waker_dispatches.load[ordering=Ordering.acquire](),
            TOTAL_EXT_OPS,
        )
        assert_equal(
            log.completed_count.load[ordering=Ordering.acquire](),
            NUM_POLL_OPS + TOTAL_EXT_OPS,
        )
        var expected_poll_sum = Int64(NUM_POLL_OPS * (NUM_POLL_OPS + 1) // 2)
        assert_equal(
            log.sum_tags.load[ordering=Ordering.acquire](), expected_poll_sum
        )
        for i in range(NUM_POLL_OPS):
            assert_true(poll_ops_ptr.unsafe_offset(i)[].header.is_done())
        for i in range(TOTAL_EXT_OPS):
            assert_true(ext_ops_ptr.unsafe_offset(i)[].header.is_done())
    finally:
        bridge_ptr.unsafe_deinit_pointee()
        dealloc(bridge_alloc^)
        shard_ptr.unsafe_deinit_pointee()
        dealloc(shard_alloc^)
        dealloc(s_args_alloc^)
        dealloc(n_args_alloc^)
        dealloc(poll_ops_alloc^)
        dealloc(ext_ops_alloc^)

    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
    _pin_keep_alive(tracker_ptr.unsafe_bitcast[NoneType]())
    assert_equal(tracker.live_count(), Int64(0))


def test_max_bridge_host_buffer_and_completion_flag_poller() raises:
    var host_buf = MaxHostBuffer[DType.uint8](128)
    for i in range(128):
        host_buf[i] = UInt8((i * 3 + 1) & 0xFF)

    # BL-06 regression: MaxHostBuffer.as_span() uses unsafe_ptr= and tracks origin_of(self)
    var host_span = host_buf.as_span()
    assert_equal(len(host_span), 128)
    assert_equal(host_span[0], UInt8(1))
    assert_equal(host_span[10], UInt8(31))
    host_span[1] = UInt8(0xAA)
    assert_equal(host_buf[1], UInt8(0xAA))
    host_span[1] = UInt8(4)

    var f32_buf = MaxHostBuffer[DType.float32](8)
    var f32_span = f32_buf.as_span()
    f32_span[0] = Float32(3.25)
    assert_equal(f32_buf[0], Float32(3.25))
    _ = f32_buf^

    var max_io_buf = MaxPinnedIoBuffer.from_host_buffer(
        host_buf, reg_index=Int32(2)
    )
    _assert_io_buffer_contract(max_io_buf, 128, Int32(2))
    assert_equal(max_io_buf.io_ptr()[], UInt8(1))
    assert_equal(max_io_buf.io_ptr().unsafe_offset(10)[], UInt8(31))

    # Also test wrapping MaxPinnedIoBuffer inside PinnedIoBuffer[MaxPinnedIoBuffer]
    var wrapped = PinnedIoBuffer[MaxPinnedIoBuffer](
        MaxPinnedIoBuffer.from_host_buffer(host_buf, reg_index=Int32(7)),
        reg_index=Int32(7),
    )
    _assert_io_buffer_contract(wrapped, 128, Int32(7))

    var flag = MaxCompletionFlag()
    assert_equal(flag.load(), UInt64(0))

    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var log = _GpuOpCompletionLog()
    var log_ptr = Pointer(to=log).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())

    var op = _GpuTrackedOp(log_ptr, UInt32(55))
    _pin_keep_alive(
        Pointer(to=op)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var op_ptr = Pointer(to=op.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    bridge.register_event(
        MaxGpuEventPoller(flag, target_value=UInt64(2)), op_ptr
    )

    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 0)

    # Signal value=1 (below target_value=2): still non-blocking and pending
    flag.signal(UInt64(1))
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 0)

    # Signal target_value=2: Step C TickPollHook completes op
    flag.signal(UInt64(2))
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 1)
    assert_equal(log.last_tag.load[ordering=Ordering.acquire](), UInt32(55))
    assert_equal(bridge.pending_count(), 0)
    assert_true(op.header.is_done())
    _pin_keep_alive(
        Pointer(to=op)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())

    _ = wrapped^
    _ = max_io_buf^
    _ = host_buf^
    _ = bridge^
    _ = shard

    # BL-09 regression: OwnedPointer-backed GpuCompletionBridge needs no manual `_ = bridge` after last read
    var shard2 = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge2 = GpuCompletionBridge[MaxGpuEventPoller](shard2.waker())
    assert_equal(bridge2.total_external_wakes(), 0)
    _ = shard2


# ===-----------------------------------------------------------------------===#
# 4. LD-6 Verification: Zero `max` Imports Inside Core `perno/`
# ===-----------------------------------------------------------------------===#


def _has_max_import_line(src: String) -> Bool:
    if "max" not in src:
        return False
    var lines = src.split("\n")
    for raw_line in lines:
        var line = String(raw_line).strip()
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        if (
            line.startswith("import max.")
            or line == "import max"
            or line.startswith("import max ")
            or line.startswith("from max.")
            or line.startswith("from max ")
        ):
            return True
    return False


def test_core_perno_has_zero_max_imports_ld6() raises:
    var perno_root = String("perno") if exists("perno") else String(
        "/Users/samuel/coding/mojo/perno/perno"
    )
    var file_list_out = run(String(t"find {perno_root} -name '*.mojo' | sort"))
    var paths = file_list_out.split("\n")
    var checked = 0
    for raw_path in paths:
        var p = String(raw_path).strip()
        if p.byte_length() == 0:
            continue
        var src: String
        with open(p, "r") as f:
            src = f.read()
        assert_false(
            _has_max_import_line(src),
            String(t"LD-6 violation: forbidden `max` import in {p}"),
        )
        checked += 1

    assert_true(checked >= 25, "expected >= 25 core perno/*.mojo files checked")

    # Sanity check that the detector itself catches `from max...` / `import max...`
    assert_true(_has_max_import_line("from max.gpu.host import HostBuffer\n"))
    assert_true(_has_max_import_line("  import max.driver as md\n"))
    assert_false(
        _has_max_import_line("# from max.gpu.host import HostBuffer\n")
    )


def test_gpu_bridge_single_completion_guard_and_cancel_bl26() raises:
    """BL-26 regression: single-completion guard across TickPollHook & notify_external + cancel_event.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var log = _GpuOpCompletionLog()
    var log_ptr = Pointer(to=log).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    # Case 1: Both poll flag AND notify_external fire on the same op -> exactly 1 callback!
    var op1 = _GpuTrackedOp(log_ptr, UInt32(101))
    var op1_ptr = Pointer(to=op1.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var flag1 = MaxCompletionFlag()
    bridge.register_event(
        MaxGpuEventPoller(flag1, target_value=UInt64(1)), op1_ptr
    )
    flag1.signal(UInt64(1))
    bridge.notify_external(op1_ptr)
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 1)
    assert_equal(bridge.pending_count(), 0)
    assert_true(op1.header.is_done())

    # Case 2: Poll fires first, THEN notify_external arrives -> still exactly 1 callback!
    var op2 = _GpuTrackedOp(log_ptr, UInt32(102))
    var op2_ptr = Pointer(to=op2.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var flag2 = MaxCompletionFlag()
    bridge.register_event(
        MaxGpuEventPoller(flag2, target_value=UInt64(1)), op2_ptr
    )
    flag2.signal(UInt64(1))
    _ = shard.run_one_tick()
    bridge.notify_external(op2_ptr)
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 2)
    assert_equal(bridge.pending_count(), 0)

    # Case 3: cancel_event removes slot, drops provider (0 leaks), and suppresses late notify
    var tracker = _LeakTracker()
    var tracker_ptr = Pointer(to=tracker).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var op3 = _GpuTrackedOp(log_ptr, UInt32(103))
    var op3_ptr = Pointer(to=op3.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var ev3 = MockGpuCompletionFlag(False, Optional(tracker_ptr))
    _ = bridge.register_poll(ev3^, op3_ptr)
    assert_equal(bridge.pending_count(), 1)
    assert_equal(tracker.live_count(), Int64(1))

    assert_true(bridge.cancel_event(op3_ptr))
    assert_false(bridge.cancel_event(op3_ptr))
    assert_equal(bridge.pending_count(), 0)
    assert_equal(tracker.live_count(), Int64(0))

    # Calling notify_external after cancel must NOT invoke callback
    bridge.notify_external(op3_ptr)
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 2)

    # Case 4: cancel_event on ArcPointer-backed MaxCompletionFlag suppresses both late signal and notify
    var op4 = _GpuTrackedOp(log_ptr, UInt32(104))
    var op4_ptr = Pointer(to=op4.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var flag4 = MaxCompletionFlag()
    bridge.register_event(
        MaxGpuEventPoller(flag4, target_value=UInt64(1)), op4_ptr
    )
    assert_equal(bridge.pending_count(), 1)
    assert_true(bridge.cancel_event(op4_ptr))
    assert_equal(bridge.pending_count(), 0)
    flag4.signal(UInt64(1))
    bridge.notify_external(op4_ptr)
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 2)

    _pin_keep_alive(
        Pointer(to=op1)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=op2)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=op3)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=op4)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
    _pin_keep_alive(tracker_ptr.unsafe_bitcast[NoneType]())
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    _ = bridge^
    _ = shard


def test_max_host_buffer_dma_alignment_bl35() raises:
    """BL-35 regression: MaxHostBuffer guarantees >= 64B and 4096B DMA alignment for all sizes.
    """
    var bufs = List[MaxHostBuffer[DType.float64]](capacity=16)
    for _ in range(16):
        var b = MaxHostBuffer[DType.float64](1)
        var addr = UInt(Int(b.unsafe_ptr()))
        assert_equal(addr & UInt(63), UInt(0))
        assert_equal(addr & UInt(4095), UInt(0))
        bufs.append(b^)
    var b0 = MaxHostBuffer[DType.uint8](0)
    assert_equal(UInt(Int(b0.unsafe_ptr())) & UInt(4095), UInt(0))
    var bf32 = MaxHostBuffer[DType.float32](7)
    assert_equal(UInt(Int(bf32.unsafe_ptr())) & UInt(4095), UInt(0))
    _ = bufs^
    _ = b0^
    _ = bf32^


struct _R2ReuseOpCtx(Defaultable, not Movable):
    var op: IntrusiveOpHeader
    var job1_done: Int
    var job2_done: Int

    def __init__(out self):
        self.op = IntrusiveOpHeader()
        self.job1_done = 0
        self.job2_done = 0


def _r2_job1_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    hdr.unsafe_bitcast[_R2ReuseOpCtx]()[].job1_done += 1


def _r2_job2_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    hdr.unsafe_bitcast[_R2ReuseOpCtx]()[].job2_done += 1


def _r2_uaf_done_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    pass


def test_r2_edge06_notify_external_clears_slot_no_uaf_no_theft() raises:
    """R2-EDGE-06 regression: notify_external deactivates matching poll slot (0 UAF, 0 Job 2 theft).
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge(shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    # Case A: Reused op for Job 2 must NOT be prematurely completed by stale Job 1 flag
    def _mk_ctx() -> _R2ReuseOpCtx:
        return _R2ReuseOpCtx()

    var ctx_box = OwnedPointer[_R2ReuseOpCtx](init_with=_mk_ctx)
    var ctx = (
        ctx_box.ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var hdr_ptr = Pointer(to=ctx[].op).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var flag1 = MaxCompletionFlag()
    var flag2 = MaxCompletionFlag()

    hdr_ptr[].reset(OpKind.NOP, _r2_job1_cb)
    _ = bridge.register_poll(MaxGpuEventPoller(flag1, 1), hdr_ptr)
    assert_equal(bridge.pending_count(), 1)

    bridge.notify_external(hdr_ptr)
    assert_equal(bridge.pending_count(), 0)
    _ = shard.run_one_tick()
    assert_equal(ctx[].job1_done, 1)
    assert_equal(bridge.pending_count(), 0)

    # Reuse hdr_ptr for Job 2 while flag2 is still 0
    hdr_ptr[].reset(OpKind.NOP, _r2_job2_cb)
    hdr_ptr[].state = OpStateCode.SUBMITTED
    _ = bridge.register_poll(MaxGpuEventPoller(flag2, 1), hdr_ptr)
    assert_equal(bridge.pending_count(), 1)

    # Signal stale Job 1 flag -> must NOT steal Job 2!
    flag1.signal(1)
    _ = shard.run_one_tick()
    assert_equal(ctx[].job2_done, 0)
    assert_equal(hdr_ptr[].state, OpStateCode.SUBMITTED)
    assert_equal(bridge.pending_count(), 1)

    # Signal Job 2 flag -> completes Job 2 cleanly
    flag2.signal(1)
    _ = shard.run_one_tick()
    assert_equal(ctx[].job2_done, 1)
    assert_equal(bridge.pending_count(), 0)
    _ = ctx_box^

    # Case B: Unmapped op page after notify_external must NEVER UAF when stale flag becomes ready
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var tracker = _LeakTracker()
        var tracker_ptr = Pointer(to=tracker).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var mapped = mmap(
            None,
            16384,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
        guard case .some(raw_page) = mapped else:
            raise Error("mmap failed in R2-EDGE-06 test")
        var op_ptr = raw_page.unsafe_bitcast[IntrusiveOpHeader]()
        op_ptr[].reset(OpKind.NOP, _r2_uaf_done_cb)
        var flag_uaf = MaxCompletionFlag()
        var ev = MockGpuCompletionFlag(False, Optional(tracker_ptr))
        _ = bridge.register_poll(MaxGpuEventPoller(flag_uaf, 1), op_ptr)
        _ = bridge.register_poll(ev^, op_ptr)
        assert_equal(bridge.pending_count(), 2)
        assert_equal(tracker.live_count(), Int64(1))

        bridge.notify_external(op_ptr)
        _ = shard.run_one_tick()
        assert_equal(bridge.pending_count(), 0)
        assert_equal(tracker.live_count(), Int64(0))

        # Unmap op memory and flip stale flag -> tick poll must not dereference unmapped op_ptr
        _ = munmap(raw_page, 16384)
        flag_uaf.signal(1)
        _ = shard.run_one_tick()
        assert_equal(bridge.pending_count(), 0)
        _pin_keep_alive(tracker_ptr.unsafe_bitcast[NoneType]())

    shard.set_tick_poll_hook(TickPollHook())
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    _ = bridge^
    _ = shard


struct _R2RaceOpItem(Defaultable, not Movable):
    var op: IntrusiveOpHeader
    var count: Atomic[Int]

    def __init__(out self):
        self.op = IntrusiveOpHeader()
        self.count = Atomic[Int](0)


def _r2_race_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    _ = hdr.unsafe_bitcast[_R2RaceOpItem]()[].count.fetch_add[
        ordering=Ordering.release
    ](1)


def _r2_always_ready(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Bool:
    return True


@fieldwise_init
struct _R2RaceArgs(Copyable, Movable):
    var bridge: MutPointer[GpuCompletionBridge[], MutUnsafeUntrackedOrigin]
    var item_ptrs: MutPointer[
        MutPointer[_R2RaceOpItem, MutUnsafeUntrackedOrigin],
        MutUnsafeUntrackedOrigin,
    ]
    var go_idx: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin]
    var n: Int


def _r2_race_ext_worker(
    raw: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    var args = raw.unsafe_bitcast[_R2RaceArgs]()
    for i in range(args[].n):
        while args[].go_idx[].load[ordering=Ordering.acquire]() < i:
            cpu_relax()
        var spin = i & 15
        for _ in range(spin):
            cpu_relax()
        var item_p = args[].item_ptrs[unsafe_offset=i]
        var op_ptr = Pointer(to=item_p[].op).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        args[].bridge[].notify_external(op_ptr)
    return raw


def test_r2_edge07_concurrent_register_poll_vs_notify_external() raises:
    """R2-EDGE-07 regression: atomic CAS in register_poll_raw prevents INIT->SUBMITTED vs DONE double completion.
    """
    comptime N = 4000
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge(shard.waker())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    def _mk_item() -> _R2RaceOpItem:
        return _R2RaceOpItem()

    var items = List[OwnedPointer[_R2RaceOpItem]](capacity=N)
    var ptrs_list = List[MutPointer[_R2RaceOpItem, MutUnsafeUntrackedOrigin]](
        capacity=N
    )
    for _ in range(N):
        var box = OwnedPointer[_R2RaceOpItem](init_with=_mk_item)
        var p = (
            box.ptr()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        p[].op.reset(OpKind.NOP, _r2_race_cb)
        ptrs_list.append(p)
        items.append(box^)
    var ptrs = ptrs_list.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _mk_go() -> Atomic[Int]:
        return Atomic[Int](-1)

    var go_box = OwnedPointer[Atomic[Int]](init_with=_mk_go)
    var go_ptr = (
        go_box.ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )

    var args = _R2RaceArgs(
        Pointer(to=bridge).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        ptrs,
        go_ptr,
        N,
    )
    var th = Thread.spawn(
        _r2_race_ext_worker,
        Pointer(to=args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
    )
    var dummy_ctx = MutOpaquePointer[MutUnsafeUntrackedOrigin](
        unsafe_from_address=8
    )

    for i in range(N):
        var item_p = ptrs[unsafe_offset=i]
        var op_ptr = Pointer(to=item_p[].op).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        go_ptr[].store[ordering=Ordering.release](i)
        var main_spin = (i >> 4) & 7
        for _ in range(main_spin):
            cpu_relax()
        _ = bridge.register_poll_raw(_r2_always_ready, dummy_ctx, op_ptr)
        _ = shard.run_one_tick()

    _ = th.join()
    for _ in range(20):
        _ = shard.run_one_tick()

    var zero_cnt = 0
    var one_cnt = 0
    var double_cnt = 0
    for i in range(N):
        var c = ptrs[unsafe_offset=i][].count.load[ordering=Ordering.acquire]()
        if c == 0:
            zero_cnt += 1
        elif c == 1:
            one_cnt += 1
        else:
            double_cnt += 1

    assert_equal(zero_cnt, 0)
    assert_equal(one_cnt, N)
    assert_equal(double_cnt, 0)
    assert_equal(bridge.pending_count(), 0)

    shard.set_tick_poll_hook(TickPollHook())
    _ = ptrs_list^
    _ = args^
    _ = go_box^
    _ = items^
    _ = bridge^
    _ = shard


def test_fused_gpu_pipeline_bridge_integration() raises:
    """Verifies fused GPU op-table composition integrated with `MaxHostBuffer` & `GpuCompletionBridge`.
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var stage = (
        gpu_scale[DType.float32](2.0)
        | gpu_bias[DType.float32](1.0)
        | gpu_relu[DType.float32]()
        | gpu_clamp[DType.float32](0.0, 10.0)
    )
    assert_equal(stage.op_count(), 4)

    var src = MaxHostBuffer[DType.float32](32)
    var dst = MaxHostBuffer[DType.float32](32)
    for i in range(32):
        src[i] = Float32(i) - 5.0

    var exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_ASYNC_WORKER
    )
    var receipt = shard.block_on(exec.submit_sender(stage, src, dst, bridge))
    assert_equal(receipt.elem_count, 32)
    assert_equal(receipt.ops_fused, 4)
    assert_equal(receipt.dispatch_count, 1)
    assert_equal(bridge.pending_count(), 0)
    assert_equal(exec.stats().blocking_sync_calls, 0)

    for i in range(32):
        var expected = stage.eval_scalar(src[i])
        var diff = dst[i] - expected
        assert_true(diff >= Float32(-1e-5) and diff <= Float32(1e-5))

    exec.shutdown()
    _ = exec^
    _ = src^
    _ = dst^
    _ = bridge^
    _ = shard


def test_wave3_tick_poll_hook_pending_deadline() raises:
    """Verifies `TickPollHook.pending_poll_interval_ns` and `has_pending_work()` clamping (`Gap 13.1`).
    """
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxHalEventPoller](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    var hook = bridge.as_tick_poll_hook(pending_poll_interval_ns=UInt64(25_000))
    assert_true(hook.is_active())
    assert_equal(hook.pending_poll_interval_ns, UInt64(25_000))
    # Idle (0 pending GPU ops) -> must NOT clamp park timeout!
    assert_false(hook.has_pending_work())
    assert_false(Bool(hook.pending_poll_deadline_ns()))

    var log = _GpuOpCompletionLog()
    var log_ptr = Pointer(to=log).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
    var op = _GpuTrackedOp(log_ptr, UInt32(7))
    _pin_keep_alive(
        Pointer(to=op)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var op_ptr = Pointer(to=op.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var hal_ev = MaxHalEventPoller()
    var hal_ctl = hal_ev.clone_handle()
    _ = bridge.register_poll(hal_ev^, op_ptr)

    # Active pending GPU op -> clamps park wait interval to 25_000 ns
    assert_true(hook.has_pending_work())
    assert_equal(
        hook.pending_poll_deadline_ns().or_else(UInt64(0)), UInt64(25_000)
    )

    # Signal ready and poll -> returns to idle (None)
    hal_ctl.mark_ready()
    shard.set_tick_poll_hook(hook)
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 1)
    assert_false(hook.has_pending_work())
    assert_false(Bool(hook.pending_poll_deadline_ns()))
    assert_true(DEFAULT_GPU_POLL_INTERVAL_NS == UInt64(50_000))
    _pin_keep_alive(
        Pointer(to=op)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    _ = hal_ctl^
    _ = op
    _ = log
    _ = bridge^
    _ = shard


def test_wave3_host_to_gpu_gate_and_hal_event_poller_and_cuda_cb() raises:
    """Verifies Host->GPU `HostToGpuGate`/`DeviceGraphGate`, GPU->Host `MaxHalEventPoller`, and `MaxCudaHostCallbackBridge` (`Gap 13.1`).
    """
    # 1. Host -> GPU gate (true MAX CompletionFlag direction)
    var gate = HostToGpuGate()
    var graph_gate: DeviceGraphGate = gate.copy()
    assert_false(gate.is_released(1))
    assert_equal(graph_gate.current_seq(), UInt64(0))
    gate.signal_release(1)
    assert_true(graph_gate.is_released(1))
    assert_equal(graph_gate.current_seq(), UInt64(1))
    gate.reset()
    assert_false(graph_gate.is_released(1))

    # 2. GPU -> Host push callback via MaxCudaHostCallbackBridge
    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxHalEventPoller](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var log = _GpuOpCompletionLog()
    var log_ptr = Pointer(to=log).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
    var op = _GpuTrackedOp(log_ptr, UInt32(55))
    _pin_keep_alive(
        Pointer(to=op)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var op_ptr = Pointer(to=op.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var ev = MaxHalEventPoller()
    _ = bridge.register_poll(ev^, op_ptr)

    var cb_payload = MaxCudaHostCallbackBridge[MaxHalEventPoller](
        bridge_ptr, op_ptr
    )
    var cb_ptr = (
        Pointer(to=cb_payload)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(cb_ptr)
    MaxCudaHostCallbackBridge[MaxHalEventPoller].callback_trampoline(cb_ptr)

    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 1)
    assert_equal(log.sum_tags.load[ordering=Ordering.acquire](), Int64(55))
    assert_equal(bridge.total_external_wakes(), 1)
    assert_equal(bridge.pending_count(), 0)
    _pin_keep_alive(
        Pointer(to=op)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    _ = cb_payload
    _ = op
    _ = log
    _ = bridge^
    _ = shard


def _inline_hal_ready(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> Bool:
    var p = ctx.unsafe_bitcast[Atomic[UInt8]]()
    return p[].load[ordering=Ordering.acquire]() != UInt8(0)


def test_wave3_zero_alloc_inline_register_poll() raises:
    """Verifies inline 64B SBO `register_poll` incurs 0 heap allocations (`alloc_spy == 0`, `Gap 13.1`).
    """
    comptime assert size_of[MaxHalEventPoller]() <= 64

    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    if getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1":
        assert_true(spy_active, "alloc_spy required for register_poll check")

    var shard = CoreShard[SimProactor](shard_id=UInt16(0))
    var bridge = GpuCompletionBridge[MaxHalEventPoller](shard.waker())
    var bridge_ptr = Pointer(to=bridge).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _pin_keep_alive(bridge_ptr.unsafe_bitcast[NoneType]())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var flag = Atomic[UInt8](1)
    var flag_ptr = (
        Pointer(to=flag)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(flag_ptr)
    var log = _GpuOpCompletionLog()
    var log_ptr = Pointer(to=log).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    _pin_keep_alive(log_ptr.unsafe_bitcast[NoneType]())

    # Warm one slot so the backing Vec/List capacity is already initialized
    var warm_op = _GpuTrackedOp(log_ptr, UInt32(1))
    _pin_keep_alive(
        Pointer(to=warm_op)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var warm_ptr = Pointer(to=warm_op.header).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    _ = bridge.register_poll(
        MaxHalEventPoller(_inline_hal_ready, flag_ptr), warm_ptr
    )
    _ = shard.run_one_tick()
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 1)
    _ = warm_op

    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()

    for i in range(64):
        var op = _GpuTrackedOp(log_ptr, UInt32(i))
        _pin_keep_alive(
            Pointer(to=op)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var op_ptr = Pointer(to=op.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _ = bridge.register_poll(
            MaxHalEventPoller(_inline_hal_ready, flag_ptr), op_ptr
        )
        _ = shard.run_one_tick()
        assert_true(op.header.is_done())
        _ = op

    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        assert_equal(
            allocs,
            UInt64(0),
            String(t"register_poll SBO fast path allocated {allocs} times!"),
        )
    assert_equal(log.completed_count.load[ordering=Ordering.acquire](), 65)
    assert_equal(bridge.pending_count(), 0)
    _ = flag
    _ = log
    _ = bridge^
    _ = shard


def test_wave3_pinned_buf_pool_linear_zero_alloc() raises:
    """Verifies linear `PinnedBufPool`/`PinnedBufLease` (`IoBufferDomain.GPU_PINNED`, 4096B DMA, `alloc_spy == 0`, `Gap 13.2`).
    """
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    if getenv("PERNO_REQUIRE_ALLOC_SPY", "") == "1":
        assert_true(
            spy_active, "alloc_spy required for PinnedBufPool zero-alloc check"
        )

    var pool = PinnedBufPool(slot_count=2, slot_bytes=4096, base_reg_index=10)
    assert_equal(pool.capacity(), 2)
    assert_equal(pool.available(), 2)
    assert_equal(pool.in_use(), 0)

    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()

    for _ in range(128):
        var l0 = pool.acquire()
        var l1_opt = pool.try_acquire()
        var has_l1 = Bool(l1_opt)
        var aligned0 = l0.is_dma_aligned()
        var aligned1 = False
        var dom0 = l0.io_domain_kind()
        var dom1 = IoBufferDomain.HOST
        var len0 = l0.io_len()
        var reg0 = l0.io_reg_index()
        var reg1 = Int32(-1)
        var avail_full = 0
        var in_use_full = 0
        var saw_no_bufs = False
        if has_l1:
            var l1 = l1_opt.unsafe_take()
            l1_opt^.deinit_assert_empty()
            aligned1 = l1.is_dma_aligned()
            dom1 = l1.io_domain_kind()
            reg1 = l1.io_reg_index()
            avail_full = pool.available()
            in_use_full = pool.in_use()

            # Exhausted pool raises IoError.NO_BUFS
            try:
                var extra = pool.acquire()
                extra^.release()
            except err:
                saw_no_bufs = err == IoError.NO_BUFS
            l1^.release()
        else:
            l1_opt^.deinit_assert_empty()

        # Write & read back via typed DMA span
        l0.unsafe_ptr[DType.float32]()[unsafe_offset=0] = Float32(42.5)
        var readback = l0.as_span[DType.float32]()[0]
        l0^.release()

        assert_true(has_l1)
        assert_true(aligned0)
        assert_true(aligned1)
        assert_equal(dom0, IoBufferDomain.GPU_PINNED)
        assert_equal(dom1, IoBufferDomain.GPU_PINNED)
        assert_equal(len0, 4096)
        assert_equal(reg0, Int32(10))
        assert_equal(reg1, Int32(11))
        assert_equal(avail_full, 0)
        assert_equal(in_use_full, 2)
        assert_true(saw_no_bufs)
        assert_equal(readback, Float32(42.5))
        assert_equal(pool.available(), 2)
        assert_equal(pool.in_use(), 0)

    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        assert_equal(
            allocs,
            UInt64(0),
            String(t"PinnedBufPool hot acquire/release allocated {allocs}!"),
        )
    _ = pool^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
