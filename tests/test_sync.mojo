from std.atomic import Atomic, Ordering
from std.builtin.rebind import downcast, rebind_var
from std.collections import Array
from std.ffi import OwnedDLHandle
from std.memory import Layout, MutOpaquePointer, alloc, dealloc
from std.os import abort, getenv
from std.sys import inlined_assembly
from std.sys.info import size_of, align_of
from std.time import sleep
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from perno.core.combinators import (
    ComposableSender,
    then,
    with_stop_token,
    with_timeout,
)
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import IntrusiveOpHeader, TimerNode, WorkerHandle
from perno.core.stop import (
    StopAwareSender,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import (
    Receiver,
    Send,
    SendBytes,
    SendInt,
    SendList,
    SendOptional,
    SendResult,
    SendScalar,
    SendString,
    Sync,
)
from perno.core.waker import DoorbellHandle, PARK_PARKED, ShardWaker
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io.traits import IoGroup
from perno.mem.slab import SlabAllocator
from perno.proactor import DefaultProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import ProactorConfig
from perno.sched.worker import CoreShard
from perno.sync.channels import (
    CoreMpscChannel,
    CoreSpscChannel,
    LocalOneshotSender,
    OneshotChannel,
    OneshotSender,
    OneshotSlot,
    local_oneshot_channel,
    oneshot_channel,
)
from perno.sync.primitives import (
    AsyncMutex,
    AsyncMutexGuard,
    AsyncRwLock,
    AsyncRwReadGuard,
    AsyncRwWriteGuard,
    AsyncSemaphore,
    BoundedChannel,
    Broadcast,
    BroadcastReceiver,
    BroadcastRecvResult,
    BroadcastRecvSender,
    LocalBoundedChannel,
    LocalBroadcast,
    LocalBroadcastReceiver,
    LocalBroadcastRecvSender,
    LocalMutex,
    LocalMutexGuard,
    LocalNotify,
    LocalRwLock,
    LocalRwReadGuard,
    LocalRwReadRawSender,
    LocalRwReadSender,
    LocalRwWriteGuard,
    LocalRwWriteRawSender,
    LocalRwWriteSender,
    LocalSemaphore,
    LocalSemaphorePermit,
    LocalWatch,
    MutexLockSender,
    NotifiedSender,
    Notify,
    RwReadRawSender,
    RwReadSender,
    RwWriteRawSender,
    RwWriteSender,
    SemaphoreAcquireSender,
    SemaphorePermit,
    SemaphorePermitSender,
    Watch,
)
from perno.sys.arch import cpu_relax
from perno.sys.thread import Thread
from perno.sync.spsc import RigtorpSpsc, verify_spsc_abi
from perno.sync.mpsc import (
    VyukovMpscNode,
    VyukovMpscQueue,
    PopResult,
    verify_mpsc_abi,
)


@inline(.always)
def _pin_stack[T: AnyType](mut val: T):
    """Compiler barrier preventing Mojo ASAP `lifetime.end` / `__deinit__`
    before untracked-pointer or async uses complete."""
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=val).unsafe_bitcast[NoneType]())


struct SpscMessage(Copyable, Movable):
    var seq: UInt64
    var tag: UInt64
    var checksum: UInt64

    def __init__(out self, seq: UInt64, tag: UInt64):
        self.seq = seq
        self.tag = tag
        self.checksum = seq ^ (tag * UInt64(0x9E3779B97F4A7C15))


struct SpscProducerArgs:
    var ring: MutPointer[RigtorpSpsc[UInt64, 256], MutUntrackedOrigin]
    var count: UInt64
    var done: MutPointer[Atomic[UInt8], MutUntrackedOrigin]

    def __init__(
        out self,
        ring: MutPointer[RigtorpSpsc[UInt64, 256], MutUntrackedOrigin],
        count: UInt64,
        done: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
    ):
        self.ring = ring
        self.count = count
        self.done = done


struct SpscStructProducerArgs:
    var ring: MutPointer[RigtorpSpsc[SpscMessage, 256], MutUntrackedOrigin]
    var count: UInt64

    def __init__(
        out self,
        ring: MutPointer[RigtorpSpsc[SpscMessage, 256], MutUntrackedOrigin],
        count: UInt64,
    ):
        self.ring = ring
        self.count = count


struct MpscTestNode:
    var node: VyukovMpscNode
    var producer_id: UInt32
    var seq: UInt32

    def __init__(out self, producer_id: UInt32, seq: UInt32):
        self.node = VyukovMpscNode()
        self.producer_id = producer_id
        self.seq = seq


struct MpscProducerArgs(Movable):
    var queue: MutPointer[VyukovMpscQueue, MutUntrackedOrigin]
    var nodes: MutPointer[MpscTestNode, MutUntrackedOrigin]
    var producer_id: UInt32
    var count: UInt32
    var start_barrier: MutPointer[Atomic[UInt32], MutUntrackedOrigin]

    def __init__(
        out self,
        queue: MutPointer[VyukovMpscQueue, MutUntrackedOrigin],
        nodes: MutPointer[MpscTestNode, MutUntrackedOrigin],
        producer_id: UInt32,
        count: UInt32,
        start_barrier: MutPointer[Atomic[UInt32], MutUntrackedOrigin],
    ):
        self.queue = queue
        self.nodes = nodes
        self.producer_id = producer_id
        self.count = count
        self.start_barrier = start_barrier


def _spsc_producer_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var args = arg.unsafe_bitcast[SpscProducerArgs]()
    var ring = args[].ring
    var count = args[].count
    var i: UInt64 = 0
    while i < count:
        while not ring[].try_push(i):
            cpu_relax()
        i += 1
    args[].done[].store[ordering=Ordering.release](UInt8(1))
    return arg


def _spsc_struct_producer_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var args = arg.unsafe_bitcast[SpscStructProducerArgs]()
    var ring = args[].ring
    var count = args[].count
    var i: UInt64 = 0
    while i < count:
        var msg = SpscMessage(i, i ^ UInt64(0xA5A5A5A55A5A5A5A))
        while not ring[].try_push(msg^):
            msg = SpscMessage(i, i ^ UInt64(0xA5A5A5A55A5A5A5A))
            cpu_relax()
        i += 1
    return arg


def _mpsc_producer_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var args = arg.unsafe_bitcast[MpscProducerArgs]()
    var queue = args[].queue
    var nodes = args[].nodes
    var count = Int(args[].count)
    var barrier = args[].start_barrier

    _ = barrier[].fetch_add[ordering=Ordering.acquire_release](UInt32(1))
    while barrier[].load[ordering=Ordering.acquire]() != UInt32(4):
        cpu_relax()

    for i in range(count):
        var node_ptr = nodes.unsafe_offset(i).unsafe_bitcast[VyukovMpscNode]()
        queue[].push(node_ptr)

    return arg


def test_spsc_abi_basic_and_wraparound() raises:
    verify_spsc_abi()
    var ring = RigtorpSpsc[UInt64, 8]()
    assert_true(ring.is_empty())
    assert_true(ring.try_pop() is None)

    for i in range(8):
        assert_true(ring.try_push(UInt64(i + 100)))
    assert_equal(ring.len(), 8)
    assert_false(ring.try_push(UInt64(999)))

    for round_idx in range(16):
        var val = ring.try_pop()
        guard case .some(v) = val else:
            raise Error("expected element in SPSC wraparound test")
        assert_equal(v, UInt64(round_idx + 100))
        assert_true(ring.try_push(UInt64(round_idx + 108)))

    for round_idx in range(16, 24):
        var val = ring.try_pop()
        guard case .some(v) = val else:
            raise Error("expected trailing element in SPSC wraparound test")
        assert_equal(v, UInt64(round_idx + 100))

    assert_true(ring.is_empty())
    assert_true(ring.try_pop() is None)


def test_spsc_multithreaded_stress_millions() raises:
    comptime TOTAL_MSGS: UInt64 = 2_000_000
    var ring_alloc = alloc(Layout[RigtorpSpsc[UInt64, 256]](length=1))
    var ring_ptr = ring_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    ring_ptr.unsafe_write(RigtorpSpsc[UInt64, 256]())

    try:
        var done = Atomic[UInt8](0)
        var args = SpscProducerArgs(
            ring_ptr,
            TOTAL_MSGS,
            Pointer(to=done).unsafe_origin_cast[MutUntrackedOrigin](),
        )

        var producer = Thread.spawn(
            _spsc_producer_entry,
            Pointer(to=args)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )

        var expected: UInt64 = 0
        while expected < TOTAL_MSGS:
            if case .some(val) = ring_ptr[].try_pop():
                if val != expected:
                    raise Error(
                        String(t"SPSC mismatch: got {val}, expected {expected}")
                    )
                expected += 1
            else:
                cpu_relax()

        _ = producer.join()
        assert_equal(done.load[ordering=Ordering.acquire](), UInt8(1))
        assert_true(ring_ptr[].try_pop() is None)
        _ = args
        _ = done
    finally:
        _ = ring_ptr.unsafe_take_pointee()
        dealloc(ring_alloc^)


def test_spsc_multithreaded_struct_integrity() raises:
    comptime TOTAL_MSGS: UInt64 = 500_000
    var ring_alloc = alloc(Layout[RigtorpSpsc[SpscMessage, 256]](length=1))
    var ring_ptr = ring_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    ring_ptr.unsafe_write(RigtorpSpsc[SpscMessage, 256]())

    try:
        var args = SpscStructProducerArgs(ring_ptr, TOTAL_MSGS)
        var producer = Thread.spawn(
            _spsc_struct_producer_entry,
            Pointer(to=args)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )

        var expected: UInt64 = 0
        while expected < TOTAL_MSGS:
            if case .some(msg) = ring_ptr[].try_pop():
                var expected_tag = expected ^ UInt64(0xA5A5A5A55A5A5A5A)
                var expected_sum = expected ^ (
                    expected_tag * UInt64(0x9E3779B97F4A7C15)
                )
                if (
                    msg.seq != expected
                    or msg.tag != expected_tag
                    or msg.checksum != expected_sum
                ):
                    raise Error(
                        String(t"SPSC struct mismatch at seq={expected}")
                    )
                expected += 1
            else:
                cpu_relax()

        _ = producer.join()
        assert_true(ring_ptr[].try_pop() is None)
        _ = args
    finally:
        _ = ring_ptr.unsafe_take_pointee()
        dealloc(ring_alloc^)


def test_vyukov_mpsc_node_abi_and_basic() raises:
    verify_mpsc_abi()
    assert_equal(size_of[VyukovMpscNode](), 8)
    assert_equal(align_of[VyukovMpscNode](), 8)

    var q = VyukovMpscQueue()
    assert_false(q.has_pending_nonblocking())
    var r0 = q.try_pop()
    assert_true(r0.is_empty())

    var n1 = MpscTestNode(0, 10)
    var n2 = MpscTestNode(0, 20)
    q.push(
        Pointer(to=n1)
        .unsafe_bitcast[VyukovMpscNode]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    q.push(
        Pointer(to=n2)
        .unsafe_bitcast[VyukovMpscNode]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    assert_true(q.has_pending_nonblocking())

    var p1 = q.try_pop()
    assert_true(p1.is_item())
    var item1 = p1.take_item().unsafe_bitcast[MpscTestNode]()
    assert_equal(item1[].seq, UInt32(10))

    var p2 = q.try_pop()
    assert_true(p2.is_item())
    var item2 = p2.take_item().unsafe_bitcast[MpscTestNode]()
    assert_equal(item2[].seq, UInt32(20))

    assert_false(q.has_pending_nonblocking())
    assert_true(q.try_pop().is_empty())
    _ = n1
    _ = n2


def test_vyukov_mpsc_multi_producer_stress() raises:
    comptime NUM_PRODUCERS = 4
    comptime PER_PRODUCER = 250_000
    comptime TOTAL_ITEMS = NUM_PRODUCERS * PER_PRODUCER

    var q_alloc = alloc(Layout[VyukovMpscQueue](length=1))
    var q_ptr = q_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    q_ptr.unsafe_write(VyukovMpscQueue())

    var nodes_alloc = alloc(Layout[MpscTestNode](length=TOTAL_ITEMS))
    var nodes_ptr = nodes_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    for p in range(NUM_PRODUCERS):
        for i in range(PER_PRODUCER):
            nodes_ptr.unsafe_offset(p * PER_PRODUCER + i).unsafe_write(
                MpscTestNode(UInt32(p), UInt32(i))
            )

    try:
        var barrier = Atomic[UInt32](0)
        var barrier_ptr = Pointer(to=barrier).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        var args_list = List[MpscProducerArgs](capacity=NUM_PRODUCERS)
        for p in range(NUM_PRODUCERS):
            args_list.append(
                MpscProducerArgs(
                    q_ptr,
                    nodes_ptr.unsafe_offset(p * PER_PRODUCER),
                    UInt32(p),
                    UInt32(PER_PRODUCER),
                    barrier_ptr,
                )
            )

        var threads = List[Thread](capacity=NUM_PRODUCERS)
        for p in range(NUM_PRODUCERS):
            var arg_ptr = (
                Pointer(to=args_list[p])
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            threads.append(Thread.spawn(_mpsc_producer_entry, arg_ptr))

        var next_expected = List[UInt32](capacity=NUM_PRODUCERS)
        for _ in range(NUM_PRODUCERS):
            next_expected.append(UInt32(0))

        var received = 0
        while received < TOTAL_ITEMS:
            var res = q_ptr[].try_pop()
            if res.is_item():
                var item = res.take_item().unsafe_bitcast[MpscTestNode]()
                var pid = Int(item[].producer_id)
                var seq = item[].seq
                if pid < 0 or pid >= NUM_PRODUCERS:
                    raise Error(String(t"invalid producer_id {pid}"))
                if seq != next_expected[pid]:
                    raise Error(
                        String(
                            t"out-of-order or lost item for producer {pid}: got"
                            t" {seq}, expected {next_expected[pid]}"
                        )
                    )
                next_expected[pid] = seq + 1
                received += 1
            elif res.is_retry_later():
                assert_true(
                    q_ptr[].has_pending_nonblocking(),
                    (
                        "has_pending_nonblocking must treat RetryLater as"
                        " non-empty"
                    ),
                )
                cpu_relax()
            else:
                cpu_relax()

        for p in range(NUM_PRODUCERS):
            _ = threads[p].join()
            assert_equal(next_expected[p], UInt32(PER_PRODUCER))

        assert_equal(received, TOTAL_ITEMS)
        assert_false(q_ptr[].has_pending_nonblocking())
        assert_true(q_ptr[].try_pop().is_empty())
        _ = args_list^
        _ = barrier
    finally:
        dealloc(q_alloc^)
        dealloc(nodes_alloc^)


struct _SpscBatchProducerArgs:
    var ring: MutPointer[RigtorpSpsc[UInt64, 1024], MutUntrackedOrigin]
    var count: UInt64

    def __init__(
        out self,
        ring: MutPointer[RigtorpSpsc[UInt64, 1024], MutUntrackedOrigin],
        count: UInt64,
    ):
        self.ring = ring
        self.count = count


def _spsc_batch_producer_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var args = arg.unsafe_bitcast[_SpscBatchProducerArgs]()
    var ring = args[].ring
    var total = Int(args[].count)
    var buf = Array[UInt64, 16](fill=UInt64(0))
    var bp = buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var sent = 0
    while sent < total:
        var rem = total - sent
        var k = 16 if rem > 16 else rem
        for j in range(k):
            bp[unsafe_offset=j] = UInt64(sent + j)
        var pushed = 0
        while pushed < k:
            var c = ring[].try_push_batch(bp.unsafe_offset(pushed), k - pushed)
            if c == 0:
                cpu_relax()
            pushed += c
        sent += k
    return arg


def test_spsc_try_pop_into_and_batch_wraparound() raises:
    # 1. Single-threaded wraparound & partial push/pop with CAP=16 and odd batch sizes
    var ring = RigtorpSpsc[UInt64, 16]()
    var src = Array[UInt64, 24](fill=UInt64(0))
    var dst = Array[UInt64, 24](fill=UInt64(0))
    var sp = src.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var dp = dst.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    # Zero/negative batch sizes are safe no-ops
    assert_equal(ring.try_push_batch(sp, 0), 0)
    assert_equal(ring.try_pop_batch(dp, 0), 0)
    var out_v: UInt64 = 999
    assert_false(ring.try_pop_into(out_v))
    assert_equal(out_v, UInt64(999))

    # Oversized batch clamps to CAP=16
    for i in range(24):
        sp[unsafe_offset=i] = UInt64(1000 + i)
    assert_equal(ring.try_push_batch(sp, 20), 16)
    assert_equal(ring.try_push_batch(sp, 4), 0)

    # Pop 5 via try_pop_into + 11 via try_pop_batch
    for i in range(5):
        assert_true(ring.try_pop_into(out_v))
        assert_equal(out_v, UInt64(1000 + i))
    assert_equal(ring.try_pop_batch(dp, 20), 11)
    for i in range(11):
        assert_equal(dp[unsafe_offset=i], UInt64(1005 + i))
    assert_true(ring.is_empty())

    # Repeated odd-sized batches forcing 2-segment wraparound on every cycle
    var next_in: UInt64 = 0
    var next_out: UInt64 = 0
    for _ in range(200):
        for j in range(11):
            sp[unsafe_offset=j] = next_in + UInt64(j)
        var pushed = ring.try_push_batch(sp, 11)
        assert_equal(pushed, 11)
        next_in += 11
        var popped = ring.try_pop_batch(dp, 7)
        assert_equal(popped, 7)
        for j in range(7):
            assert_equal(dp[unsafe_offset=j], next_out + UInt64(j))
        next_out += 7
        var popped2 = ring.try_pop_batch(dp, 4)
        assert_equal(popped2, 4)
        for j in range(4):
            assert_equal(dp[unsafe_offset=j], next_out + UInt64(j))
        next_out += 4
    assert_equal(next_out, next_in)
    assert_true(ring.is_empty())

    # 2. Multi-threaded 2,000,000-msg batched streaming stress (CAP=1024, B=16)
    comptime TOTAL_BATCH_MSGS: UInt64 = 2_000_000
    var ring_alloc = alloc(Layout[RigtorpSpsc[UInt64, 1024]](length=1))
    var ring_ptr = ring_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    ring_ptr.unsafe_write(RigtorpSpsc[UInt64, 1024]())
    try:
        var args = _SpscBatchProducerArgs(ring_ptr, TOTAL_BATCH_MSGS)
        var prod = Thread.spawn(
            _spsc_batch_producer_entry,
            Pointer(to=args)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var rx_buf = Array[UInt64, 16](fill=UInt64(0))
        var rp = rx_buf.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var expected: UInt64 = 0
        while expected < TOTAL_BATCH_MSGS:
            var got = ring_ptr[].try_pop_batch(rp, 16)
            if got == 0:
                cpu_relax()
                continue
            for j in range(got):
                if rp[unsafe_offset=j] != expected:
                    raise Error(
                        String(
                            t"SPSC batch mismatch: got {rp[unsafe_offset=j]},"
                            t" expected {expected}"
                        )
                    )
                expected += 1
        _ = prod.join()
        assert_true(ring_ptr[].is_empty())
        _ = args
    finally:
        _ = ring_ptr.unsafe_take_pointee()
        dealloc(ring_alloc^)


@fieldwise_init
struct _SendInt(Copyable, Defaultable, Deinitable, Movable, Send):
    var val: Int

    def __init__(out self):
        self.val = 0


def test_pop_result_union_and_match_bl40() raises:
    """BL-40 & BL-42 regression: PopResult is a 16B __union with reflection Equatable & match.
    """
    assert_equal(size_of[PopResult](), 16)
    var n = VyukovMpscNode()
    var np = Pointer(to=n).unsafe_origin_cast[MutUntrackedOrigin]()

    var r_empty = PopResult.empty()
    var r_retry = PopResult.retry_later()
    var r_item = PopResult.item(np)

    assert_true(r_empty == PopResult.empty())
    assert_true(r_retry == PopResult.retry_later())
    assert_true(r_item == PopResult.item(np))
    assert_true(r_empty != r_retry)
    assert_true(r_item != r_empty)

    assert_true(r_empty.is_empty())
    assert_false(r_empty.is_item())
    assert_true(r_empty.node_opt() is None)
    assert_true(r_retry.is_retry_later())
    assert_true(r_item.is_item())
    assert_equal(Int(r_item.take_item()), Int(np))

    var matched: Int
    match r_item:
        case .item(ptr):
            matched = Int(ptr)
        case .retry_later():
            matched = 1
        case .empty():
            matched = 0
    assert_equal(matched, Int(np))
    _ = n


def _send_10_recv_3_and_drop(mut slab: SlabAllocator) raises:
    var ch = CoreMpscChannel[_SendInt]()
    for i in range(10):
        assert_true(ch.send_slab(slab, _SendInt(i)))
    for i in range(3):
        var got = ch.try_recv()
        guard case .some(v) = got else:
            raise Error("expected slab item from CoreMpscChannel.try_recv()")
        assert_equal(v.val, i)
    # Dropping ch here frees the remaining 7 slab envelopes via SlabAllocator.free_remote_raw.


def test_core_mpsc_channel_slab_envelope_reclaim_bl24() raises:
    """BL-24 regression: CoreMpscChannel.try_recv() and __deinit__() return 100% of slab blocks.
    """
    var slab = SlabAllocator(shard_id=UInt16(0))
    # Prime class 0 segment so we can inspect seg.count_free() before and after
    var probe_p = slab.alloc_bytes(64)
    guard case .some(pp) = probe_p else:
        raise Error("slab prime alloc failed")
    var seg = SlabAllocator.segment_for_ptr(pp)
    slab.free(pp)
    assert_equal(seg[].count_free(), seg[].capacity)

    _send_10_recv_3_and_drop(slab)
    var reclaimed = slab.reclaim_remote_frees()
    assert_equal(reclaimed, 10)
    assert_equal(seg[].count_free(), seg[].capacity)
    assert_equal(slab.remote_reclaimed(), 10)


def test_mpsc_has_pending_nonblocking_last_item_r2_edge_02() raises:
    """R2-EDGE-02 regression: `has_pending_nonblocking()` must return `True` when
    a single unconsumed real node remains (`head == tail != stub`, `next == 0`).
    """
    var q = VyukovMpscQueue()
    var n1 = VyukovMpscNode()
    var n2 = VyukovMpscNode()
    var p1 = Pointer(to=n1).unsafe_origin_cast[MutUntrackedOrigin]()
    var p2 = Pointer(to=n2).unsafe_origin_cast[MutUntrackedOrigin]()
    assert_false(q.has_pending_nonblocking())
    q.push(p1)
    q.push(p2)
    assert_true(q.has_pending_nonblocking())
    var r1 = q.try_pop()
    assert_true(r1.is_item())
    assert_equal(Int(r1.take_item()), Int(p1))
    # Now head == tail == p2 != stub and p2.next == 0!
    assert_true(
        q.has_pending_nonblocking(),
        "has_pending_nonblocking() returned False with 1 unconsumed real node",
    )
    var r2 = q.try_pop()
    assert_true(r2.is_item())
    assert_equal(Int(r2.take_item()), Int(p2))
    assert_false(q.has_pending_nonblocking())
    _ = n1
    _ = n2

    var ch = CoreMpscChannel[_SendInt]()
    _ = ch.send_and_wake(_SendInt(111))
    _ = ch.send_and_wake(_SendInt(222))
    assert_true(ch.has_pending_nonblocking())
    var c1 = ch.try_recv()
    assert_true(Bool(c1))
    assert_equal(c1.value().val, 111)
    assert_true(
        ch.has_pending_nonblocking(),
        "CoreMpscChannel.has_pending_nonblocking() missed last unconsumed item",
    )
    var c2 = ch.try_recv()
    assert_true(Bool(c2))
    assert_equal(c2.value().val, 222)
    assert_false(ch.has_pending_nonblocking())


struct _SpscBytesProdArgs:
    var ring: MutPointer[RigtorpSpsc[List[UInt8], 16], MutUntrackedOrigin]
    var total: Int

    def __init__(
        out self,
        ring: MutPointer[RigtorpSpsc[List[UInt8], 16], MutUntrackedOrigin],
        total: Int,
    ):
        self.ring = ring
        self.total = total


def _make_payload_bytes(seq: Int) -> List[UInt8]:
    var s = String("perno_r2_spsc_payload_") + String(seq)
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


def _spsc_bytes_prod_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_SpscBytesProdArgs]()
    var batch = List[List[UInt8]]()
    var sent = 0
    while sent < a[].total:
        batch.clear()
        var chunk = 7 if (a[].total - sent) >= 7 else (a[].total - sent)
        for k in range(chunk):
            batch.append(_make_payload_bytes(sent + k))
        var pushed = a[].ring[].try_push_batch(batch.unsafe_ptr(), chunk)
        if pushed == 0:
            cpu_relax()
        sent += pushed
    return arg


def test_spsc_len_u64_wraparound_and_unrolled_batch_r2_edge_18_perf_06() raises:
    """R2-EDGE-18 + R2-PERF-06 regression: wraparound-safe `RigtorpSpsc.len()`
    across `UInt64.max` and 4x-unrolled bitmasked batch push/pop integrity for
    both trivial (`UInt64`) and non-trivial (`String` & `List[UInt8]`) types."""
    # 1. R2-EDGE-18: UInt64 wraparound on len()
    var wq = RigtorpSpsc[Int, 4]()
    wq._prod.tail.store[ordering=Ordering.relaxed](UInt64.max - UInt64(1))
    wq._prod.cached_head = UInt64.max - UInt64(1)
    wq._cons.head.store[ordering=Ordering.relaxed](UInt64.max - UInt64(1))
    wq._cons.cached_tail = UInt64.max - UInt64(1)
    assert_true(wq.try_push(10))
    assert_true(wq.try_push(20))
    assert_true(wq.try_push(30))
    assert_equal(wq.len(), 3)
    assert_equal(wq.try_pop().or_else(-1), 10)
    assert_equal(wq.len(), 2)
    assert_equal(wq.try_pop().or_else(-1), 20)
    assert_equal(wq.try_pop().or_else(-1), 30)
    assert_equal(wq.len(), 0)

    # 2. R2-PERF-06: 4x-unrolled batch sizes (1, 3, 4, 5, 7, 16, 64) + negative/oversize
    var bq = RigtorpSpsc[UInt64, 64]()
    var src = Array[UInt64, 80](fill=UInt64(0))
    var dst = Array[UInt64, 80](fill=UInt64(0))
    var sp = src.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var dp = dst.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    assert_equal(bq.try_push_batch(sp, -3), 0)
    assert_equal(bq.try_pop_batch(dp, -2), 0)
    var sizes = [1, 3, 4, 5, 7, 16, 64]
    var seq: UInt64 = 0
    for s_idx in range(len(sizes)):
        var b = sizes[s_idx]
        for j in range(b):
            sp[unsafe_offset=j] = seq + UInt64(j)
        assert_equal(bq.try_push_batch(sp, b), b)
        assert_equal(bq.len(), b)
        assert_equal(bq.try_pop_batch(dp, b), b)
        for j in range(b):
            assert_equal(dp[unsafe_offset=j], seq + UInt64(j))
        seq += UInt64(b)
    assert_equal(bq.len(), 0)

    # 3. Single-thread heap String batch push/pop across wraparound
    var st_ring = RigtorpSpsc[String, 16]()
    var st_in = List[String]()
    var st_out = List[String]()
    for _ in range(5):
        st_out.append(String(""))
    var st_sent = 0
    var st_recvd = 0
    while st_recvd < 128:
        if st_sent < 128:
            st_in.clear()
            var chunk = 7 if (128 - st_sent) >= 7 else (128 - st_sent)
            for k in range(chunk):
                st_in.append(
                    String("perno_r2_spsc_payload_") + String(st_sent + k)
                )
            st_sent += st_ring.try_push_batch(st_in.unsafe_ptr(), chunk)
        var got = st_ring.try_pop_batch(st_out.unsafe_ptr(), 5)
        for k in range(got):
            assert_equal(
                st_out[k],
                String("perno_r2_spsc_payload_") + String(st_recvd + k),
            )
        st_recvd += got
    assert_true(st_ring.is_empty())

    # 4. 2-thread non-trivial heap-owning batch stress across wraparound.
    # Uses deep-copied `List[UInt8]` instead of COW ref-counted `String` so
    # TSan does not false-positive on stdlib `String._drop_ref`'s standalone
    # `fence(.acquire)` after `fetch_sub(.release)`.
    comptime STR_TOTAL = 2000
    var sring_alloc = alloc(Layout[RigtorpSpsc[List[UInt8], 16]](length=1))
    var sring_ptr = sring_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    sring_ptr.unsafe_write(RigtorpSpsc[List[UInt8], 16]())
    try:
        var sargs = _SpscBytesProdArgs(sring_ptr, STR_TOTAL)
        var th = Thread.spawn(
            _spsc_bytes_prod_entry,
            Pointer(to=sargs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var rbuf = List[List[UInt8]]()
        for _ in range(5):
            rbuf.append(List[UInt8]())
        var recvd = 0
        while recvd < STR_TOTAL:
            var got = sring_ptr[].try_pop_batch(rbuf.unsafe_ptr(), 5)
            if got == 0:
                cpu_relax()
                continue
            for k in range(got):
                var expected = _make_payload_bytes(recvd + k)
                assert_equal(len(rbuf[k]), len(expected))
                for b_idx in range(len(expected)):
                    assert_equal(rbuf[k][b_idx], expected[b_idx])
            recvd += got
        _ = th.join()
        assert_equal(recvd, STR_TOTAL)
        assert_true(sring_ptr[].is_empty())
        _ = sargs
    finally:
        _ = sring_ptr.unsafe_take_pointee()
        dealloc(sring_alloc^)


def _sync_test_wake_cb(ctx: MutOpaquePointer[MutUntrackedOrigin]):
    var p = ctx.unsafe_bitcast[Int]()
    p[] += 1


def test_r3_ux03_send_wrappers_and_spsc_batch_bind() raises:
    """R3-UX-03 regression: zero-cost SendInt/SendScalar/SendString/SendBytes and SPSC batch/bind helpers.
    """
    # 1. SendInt, SendScalar, SendString, SendBytes value semantics & channels
    var si = SendInt(42)
    assert_equal(si, SendInt(42))
    assert_true(SendInt(1) < si)
    assert_equal(String(si), "42")

    var sf = SendScalar[DType.float64](3.5)
    assert_equal(sf, SendScalar[DType.float64](3.5))
    var sb_bool = SendScalar[DType.bool](True)
    assert_equal(sb_bool, SendScalar[DType.bool](True))

    var ss1 = SendString(String("hello"))
    var ss2 = SendString("hello")
    assert_equal(ss1, ss2)
    assert_equal(String(ss1), "hello")

    var raw_bytes = List[UInt8]()
    raw_bytes.append(UInt8(1))
    raw_bytes.append(UInt8(2))
    raw_bytes.append(UInt8(3))
    var sbytes = SendBytes(raw_bytes^)
    assert_equal(len(sbytes), 3)

    # Round-trip through CoreMpscChannel and OneshotChannel
    var mpsc = CoreMpscChannel[SendString]()
    assert_true(mpsc.send_and_wake(SendString("cross-core")))
    assert_equal(
        mpsc.try_recv().or_else(SendString()), SendString("cross-core")
    )

    var mpsc_b = CoreMpscChannel[SendBytes]()
    assert_true(mpsc_b.send_and_wake(sbytes.copy()))
    var got_b = mpsc_b.try_recv().or_else(SendBytes())
    assert_equal(got_b, sbytes)

    var os_ch = OneshotChannel[SendScalar[DType.float64]]()
    var tx_s, rx_s = os_ch.split()
    tx_s^.send(SendScalar[DType.float64](9.25))
    assert_equal(
        rx_s.try_recv().or_else(SendScalar[DType.float64](0.0)),
        SendScalar[DType.float64](9.25),
    )
    _ = os_ch

    # 2. CoreSpscChannel Span batch helpers + safe bind(doorbell, sender_bits, id)
    var park_state = Atomic[UInt8](PARK_PARKED)
    var sender_bits = Atomic[UInt64](0)
    var wakes = 0
    var db = DoorbellHandle(
        Pointer(to=park_state).unsafe_origin_cast[MutUntrackedOrigin](),
        _sync_test_wake_cb,
        Pointer(to=wakes)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )

    var ch = CoreSpscChannel[SendInt, 32]()
    ch.bind(db, sender_bits, UInt8(5))

    var tx_batch = List[SendInt]()
    for i in range(10):
        tx_batch.append(SendInt(i * 10))
    var sent = ch.send_batch_and_wake(Span(tx_batch))
    assert_equal(sent, 10)
    assert_equal(ch.len(), 10)
    assert_equal(sender_bits.load[ordering=Ordering.acquire](), UInt64(1) << 5)
    assert_equal(wakes, 1)

    var rx_batch = List[SendInt](length=10, fill=SendInt(-1))
    var recvd = ch.try_recv_batch(Span(rx_batch))
    assert_equal(recvd, 10)
    assert_true(ch.is_empty())
    for i in range(10):
        assert_equal(rx_batch[i], SendInt(i * 10))

    # try_send_batch + try_recv_into
    assert_equal(ch.try_send_batch(Span(tx_batch)), 10)
    var single = SendInt(-1)
    assert_true(ch.try_recv_into(single))
    assert_equal(single, SendInt(0))
    assert_equal(ch.len(), 9)

    _ = park_state
    _ = sender_bits
    _ = wakes


# ===-----------------------------------------------------------------------===#
# Wave 1 Regression Tests (9.2 OneshotOpState races, 3.5 Send* compound wrappers)
# ===-----------------------------------------------------------------------===#


struct _OneshotTestRecv(Receiver):
    var got_val: MutPointer[Int, MutUntrackedOrigin]
    var got_err: MutPointer[Int32, MutUntrackedOrigin]

    def __init__(
        out self,
        got_val: MutPointer[Int, MutUntrackedOrigin],
        got_err: MutPointer[Int32, MutUntrackedOrigin],
    ):
        self.got_val = got_val
        self.got_err = got_err

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime assert T == SendInt
        var v = rebind_var[SendInt](value^)
        self.got_val[] = v.value

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        comptime if E == IoError:
            self.got_err[] = Pointer(to=err).unsafe_bitcast[IoError]()[].code

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.got_err[] = IoError.STOPPED.code


def _sync_fifo_counter_push(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var cnt = shard.unsafe_bitcast[Atomic[Int]]()
    _ = cnt[].fetch_add[ordering=Ordering.release](1)


def _sync_noop_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
    delay_ns: UInt64,
):
    pass


def _sync_noop_cancel_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
):
    pass


struct _OneshotThreadSendArgs:
    var tx_slot: Optional[OneshotSender[SendInt]]
    var go: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var payload: Int

    def __init__(
        out self,
        var tx: OneshotSender[SendInt],
        go: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
        payload: Int,
    ):
        self.tx_slot = Optional(tx^)
        self.go = go
        self.payload = payload


def _oneshot_thread_send_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_OneshotThreadSendArgs]()
    while a[].go[].load[ordering=Ordering.acquire]() == 0:
        cpu_relax()
    if a[].tx_slot:
        var tx = a[].tx_slot.take()
        tx^.send(SendInt(a[].payload))
    return arg


def _park_and_drop_oneshot_op(
    mut mpsc: VyukovMpscQueue,
    waker: ShardWaker,
    mut wh: WorkerHandle,
    payload: Int,
) raises:
    """Parks `OneshotOpState` on stack, triggers cross-thread send into `mpsc`,
    then returns (destroying `OneshotOpState`) BEFORE `mpsc` is drained!
    """
    var tx, rx = oneshot_channel[SendInt](waker)
    var got_val = -1
    var got_err: Int32 = 0
    var op = rx^.connect(
        _OneshotTestRecv(
            Pointer(to=got_val).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=got_err).unsafe_origin_cast[MutUntrackedOrigin](),
        )
    )
    op.start(wh)

    var go = Atomic[UInt8](0)
    var args = _OneshotThreadSendArgs(
        tx^,
        Pointer(to=go).unsafe_origin_cast[MutUntrackedOrigin](),
        payload,
    )
    var th = Thread.spawn(
        _oneshot_thread_send_entry,
        Pointer(to=args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go.store[ordering=Ordering.release](UInt8(1))
    # Wait until remote thread has pushed `slot.wake_hdr` into `mpsc`
    while not mpsc.has_pending_nonblocking():
        cpu_relax()
    _ = th.join()
    _ = args
    _ = go
    # `op` is destroyed right here while `wake_hdr` is STILL queued in `mpsc`!
    _ = op


def _clobber_stack_frame() -> Int:
    var junk = Array[UInt64, 64](fill=UInt64(0xDEADBEEFDEADBEEF))
    var acc = 0
    for i in range(64):
        acc += Int(junk[i] & UInt64(1))
    return acc


def test_oneshot_slot_wake_drop_uaf_and_local_sender_9_2() raises:
    """9.2 regressions:
    1) `LocalOneshotSender` is `!Send`; `OneshotSender` is `Send`.
    2) `OneshotSlot.wake_hdr` sits at offset 0 of `OneshotSlot`.
    3) Cross-thread drop-after-send before MPSC drain never UAFs dropped `OneshotOpState`.
    4) Off-thread send on waker-less `OneshotOpState` never mutates receiver's `fifo_queue`.
    """
    comptime assert not conforms_to(LocalOneshotSender[SendInt], Send)
    comptime assert conforms_to(OneshotSender[SendInt], Send)

    # Verify wake_hdr is at offset 0 of OneshotSlot
    var probe_slot = OneshotSlot[SendInt]()
    assert_equal(
        Int(Pointer(to=probe_slot)), Int(Pointer(to=probe_slot.wake_hdr))
    )
    _ = probe_slot

    # 1. LocalOneshotSender via local_oneshot_channel() & OneshotChannel.split_local()
    var ltx, lrx = local_oneshot_channel[SendInt]()
    ltx^.send(SendInt(77))
    assert_equal(lrx.try_recv().or_else(SendInt(-1)), SendInt(77))

    var local_ch = OneshotChannel[SendInt]()
    var ltx2, lrx2 = local_ch.split_local()
    ltx2^.close()
    assert_true(lrx2.is_closed())
    _ = local_ch

    # 2. Race B: drop OneshotOpState on stack BEFORE draining mpsc_inbox (200 rounds)
    var mpsc = VyukovMpscQueue()
    var park_state = Atomic[UInt8](PARK_PARKED)
    var wakes = 0
    var db = DoorbellHandle(
        Pointer(to=park_state).unsafe_origin_cast[MutUntrackedOrigin](),
        _sync_test_wake_cb,
        Pointer(to=wakes)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var waker = ShardWaker(
        Pointer(to=mpsc).unsafe_origin_cast[MutUntrackedOrigin](), db.copy()
    )
    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))

    for i in range(200):
        park_state.store[ordering=Ordering.release](PARK_PARKED)
        _park_and_drop_oneshot_op(mpsc, waker, wh, 1000 + i)
        _ = _clobber_stack_frame()
        # Drain queued wake node AFTER OneshotOpState was destroyed & stack clobbered!
        var drained = False
        while not drained:
            match mpsc.try_pop():
                case .item(node_ptr):
                    var hdr = node_ptr.unsafe_bitcast[IntrusiveOpHeader]()
                    hdr[].complete(wh, hdr[].res, hdr[].flags)
                    drained = True
                case .retry_later():
                    cpu_relax()
                case .empty():
                    raise Error("expected wake_hdr in mpsc_inbox")
    assert_equal(wakes, 200)
    assert_false(mpsc.has_pending_nonblocking())

    # 3. Race A: off-thread send on waker-less OneshotOpState NEVER calls local_worker.push_fifo!
    var fifo_pushes = Atomic[Int](0)
    var fake_wh = WorkerHandle(
        shard_ptr=Pointer(to=fifo_pushes)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        now_ns_ptr=Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin](),
        shard_id=UInt16(0),
        inline_depth=UInt8(0),
        in_block_on=False,
        push_lifo_fn=_sync_fifo_counter_push,
        push_fifo_fn=_sync_fifo_counter_push,
        schedule_timer_fn=_sync_noop_timer,
        cancel_timer_fn=_sync_noop_cancel_timer,
    )
    var tx_nw, rx_nw = oneshot_channel[SendInt]()
    var gv = -1
    var ge: Int32 = 0
    var op_nw = rx_nw^.connect(
        _OneshotTestRecv(
            Pointer(to=gv).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=ge).unsafe_origin_cast[MutUntrackedOrigin](),
        )
    )
    op_nw.start(fake_wh)
    var go_nw = Atomic[UInt8](0)
    var nw_args = _OneshotThreadSendArgs(
        tx_nw^,
        Pointer(to=go_nw).unsafe_origin_cast[MutUntrackedOrigin](),
        55,
    )
    var th_nw = Thread.spawn(
        _oneshot_thread_send_entry,
        Pointer(to=nw_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go_nw.store[ordering=Ordering.release](UInt8(1))
    _ = th_nw.join()
    assert_equal(
        fifo_pushes.load[ordering=Ordering.acquire](),
        0,
        "off-thread send mutated receiver's thread-confined fifo_queue!",
    )
    _ = op_nw
    _ = nw_args
    _ = go_nw
    _ = park_state
    _ = wakes
    _ = now_ns


def test_send_optional_list_result_wrappers_3_5() raises:
    """3.5 regression: strictly `Send`-constrained `SendOptional`, `SendList`, `SendResult`.
    """
    comptime assert conforms_to(SendOptional[SendInt], Send)
    comptime assert conforms_to(SendList[SendString], Send)
    comptime assert conforms_to(SendResult[SendInt, SendString], Send)

    # 1. SendOptional
    var opt_none = SendOptional[SendInt].none()
    assert_true(opt_none.is_none())
    assert_false(Bool(opt_none))
    assert_equal(String(opt_none), "SendOptional(None)")
    assert_equal(opt_none^.or_else(SendInt(99)), SendInt(99))

    var opt_some = SendOptional[SendInt].some(SendInt(42))
    assert_true(opt_some.is_some())
    assert_true(Bool(opt_some))
    assert_equal(opt_some, SendOptional[SendInt](SendInt(42)))
    assert_equal(String(opt_some), "SendOptional(42)")

    var mpsc_opt = CoreMpscChannel[SendOptional[SendInt]]()
    assert_true(mpsc_opt.send_and_wake(opt_some^))
    var got_opt = mpsc_opt.try_recv().or_else(SendOptional[SendInt].none())
    assert_equal(got_opt^.or_else(SendInt(-1)), SendInt(42))

    # 2. SendList
    var sl = SendList[SendString](capacity=4)
    assert_true(sl.is_empty())
    sl.append(SendString("alpha"))
    sl.append(SendString("beta"))
    assert_equal(len(sl), 2)
    assert_equal(sl[0], SendString("alpha"))
    assert_equal(String(sl), "SendList([alpha, beta])")

    var spsc_list = CoreSpscChannel[SendList[SendString], 8]()
    assert_true(spsc_list.try_send(sl^))
    var got_sl = spsc_list.try_recv().or_else(SendList[SendString]())
    assert_equal(len(got_sl), 2)
    assert_equal(got_sl.pop(), SendString("beta"))
    assert_equal(got_sl.pop(), SendString("alpha"))
    assert_true(got_sl.is_empty())

    # 3. SendResult (including pattern matching + channel round-trip)
    var r_ok = SendResult[SendInt, SendString].ok(SendInt(200))
    var r_err = SendResult[SendInt, SendString].err(SendString("boom"))
    assert_true(r_ok.is_ok())
    assert_false(r_ok.is_err())
    assert_true(r_err.is_err())
    assert_true(r_ok != r_err)
    assert_equal(r_ok.copy(), SendResult[SendInt, SendString].ok(SendInt(200)))

    var os_res = OneshotChannel[SendResult[SendInt, SendString]]()
    var rtx, rrx = os_res.split()
    rtx^.send(r_ok^)
    var recv_r = rrx.try_recv().or_else(
        SendResult[SendInt, SendString].err(SendString("missing"))
    )
    var matched_code: Int
    match recv_r:
        case .ok(v):
            matched_code = v.value
        case .err(_):
            matched_code = -1
    assert_equal(matched_code, 200)
    assert_equal(recv_r^.take_ok(), SendInt(200))
    assert_equal(r_err.copy().take_err(), SendString("boom"))
    assert_equal(r_err^.unwrap_or(SendInt(7)), SendInt(7))
    _ = os_res


# ===-----------------------------------------------------------------------===#
# Wave 2 (3.1): Fiber-Awaitable Sync Primitives & Backpressured Channels
# ===-----------------------------------------------------------------------===#


struct _PrimOutcome:
    var values: Int
    var errors: Int
    var stopped: Int
    var last_err: Int32
    var last_u64: UInt64
    var last_int: Int
    var order_log: List[Int]

    def __init__(out self):
        self.values = 0
        self.errors = 0
        self.stopped = 0
        self.last_err = 0
        self.last_u64 = 0
        self.last_int = -1
        self.order_log = List[Int]()

    def reset(mut self):
        self.values = 0
        self.errors = 0
        self.stopped = 0
        self.last_err = 0
        self.last_u64 = 0
        self.last_int = -1
        self.order_log.clear()


struct _PrimVoidRecv(Receiver, StopTokenProvider):
    var outcome: MutPointer[_PrimOutcome, MutUntrackedOrigin]
    var tag: Int
    var tok: StopToken

    def __init__(
        out self,
        outcome: MutPointer[_PrimOutcome, MutUntrackedOrigin],
        tag: Int = 0,
        tok: StopToken = StopToken(),
    ):
        self.outcome = outcome
        self.tag = tag
        self.tok = tok.copy()

    def get_stop_token(self) -> StopToken:
        return self.tok.copy()

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        self.outcome[].values += 1
        if self.tag != 0:
            self.outcome[].order_log.append(self.tag)
        comptime if T == UInt64:
            self.outcome[].last_u64 = rebind_var[UInt64](value^)
        elif T == Int:
            self.outcome[].last_int = rebind_var[Int](value^)
        elif T == SendInt:
            var si = rebind_var[SendInt](value^)
            self.outcome[].last_int = si.value
        elif T == SemaphorePermit:
            var p = rebind_var[SemaphorePermit](value^)
            _ = p^.forget()
        elif T == LocalSemaphorePermit:
            var p = rebind_var[LocalSemaphorePermit](value^)
            _ = p^.forget()
        elif T == AsyncMutexGuard:
            var lk = rebind_var[AsyncMutexGuard](value^)
            lk^.forget()
        elif T == LocalMutexGuard:
            var lk = rebind_var[LocalMutexGuard](value^)
            lk^.forget()
        elif T == AsyncRwReadGuard:
            var lk = rebind_var[AsyncRwReadGuard](value^)
            lk^.forget()
        elif T == AsyncRwWriteGuard:
            var lk = rebind_var[AsyncRwWriteGuard](value^)
            lk^.forget()
        elif T == LocalRwReadGuard:
            var lk = rebind_var[LocalRwReadGuard](value^)
            lk^.forget()
        elif T == LocalRwWriteGuard:
            var lk = rebind_var[LocalRwWriteGuard](value^)
            lk^.forget()
        elif T == BroadcastRecvResult[Int]:
            var br = rebind_var[BroadcastRecvResult[Int]](value^)
            match br:
                case .value(v):
                    self.outcome[].last_int = v
                case .lagged(skipped):
                    self.outcome[].last_int = -1000 - skipped
                case .closed():
                    self.outcome[].last_int = -9999
        elif T == BroadcastRecvResult[SendInt]:
            var br = rebind_var[BroadcastRecvResult[SendInt]](value^)
            match br:
                case .value(v):
                    self.outcome[].last_int = v.value
                case .lagged(skipped):
                    self.outcome[].last_int = -1000 - skipped
                case .closed():
                    self.outcome[].last_int = -9999
        else:
            _ = rebind_var[NoneType](value^)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        self.outcome[].errors += 1
        comptime if E == IoError:
            self.outcome[].last_err = (
                Pointer(to=err).unsafe_bitcast[IoError]()[].code
            )

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.outcome[].stopped += 1
        self.outcome[].last_err = IoError.STOPPED.code


struct _PrimStringRecv(Receiver, StopTokenProvider):
    var out_str: MutPointer[String, MutUntrackedOrigin]
    var outcome: MutPointer[_PrimOutcome, MutUntrackedOrigin]
    var tok: StopToken

    def __init__(
        out self,
        out_str: MutPointer[String, MutUntrackedOrigin],
        outcome: MutPointer[_PrimOutcome, MutUntrackedOrigin],
        tok: StopToken = StopToken(),
    ):
        self.out_str = out_str
        self.outcome = outcome
        self.tok = tok.copy()

    def get_stop_token(self) -> StopToken:
        return self.tok.copy()

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime assert T == SendString
        var s = rebind_var[SendString](value^)
        self.out_str[] = s.value.copy()
        self.outcome[].values += 1

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        self.outcome[].errors += 1
        comptime if E == IoError:
            self.outcome[].last_err = (
                Pointer(to=err).unsafe_bitcast[IoError]()[].code
            )

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.outcome[].stopped += 1
        self.outcome[].last_err = IoError.STOPPED.code


struct _PrimZeroAllocRecv(Receiver, StopTokenProvider):
    """Allocation-free receiver for `alloc_spy == 0` steady-state checks."""

    var values: MutPointer[Int, MutUntrackedOrigin]
    var stopped: MutPointer[Int, MutUntrackedOrigin]
    var last_int: MutPointer[Int, MutUntrackedOrigin]
    var tok: StopToken

    def __init__(
        out self,
        values: MutPointer[Int, MutUntrackedOrigin],
        stopped: MutPointer[Int, MutUntrackedOrigin],
        last_int: MutPointer[Int, MutUntrackedOrigin],
        tok: StopToken = StopToken(),
    ):
        self.values = values
        self.stopped = stopped
        self.last_int = last_int
        self.tok = tok.copy()

    def get_stop_token(self) -> StopToken:
        return self.tok.copy()

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        self.values[] += 1
        comptime if T == Int:
            self.last_int[] = rebind_var[Int](value^)
        elif T == UInt64:
            self.last_int[] = Int(rebind_var[UInt64](value^))
        elif T == SemaphorePermit:
            var p = rebind_var[SemaphorePermit](value^)
            p^.release()
        elif T == LocalSemaphorePermit:
            var p = rebind_var[LocalSemaphorePermit](value^)
            p^.release()
        elif T == AsyncMutexGuard:
            var lk = rebind_var[AsyncMutexGuard](value^)
            lk^.unlock()
        elif T == LocalMutexGuard:
            var lk = rebind_var[LocalMutexGuard](value^)
            lk^.unlock()
        elif T == AsyncRwReadGuard:
            var lk = rebind_var[AsyncRwReadGuard](value^)
            lk^.unlock()
        elif T == AsyncRwWriteGuard:
            var lk = rebind_var[AsyncRwWriteGuard](value^)
            lk^.unlock()
        elif T == LocalRwReadGuard:
            var lk = rebind_var[LocalRwReadGuard](value^)
            lk^.unlock()
        elif T == LocalRwWriteGuard:
            var lk = rebind_var[LocalRwWriteGuard](value^)
            lk^.unlock()
        elif T == BroadcastRecvResult[Int]:
            var br = rebind_var[BroadcastRecvResult[Int]](value^)
            match br:
                case .value(v):
                    self.last_int[] = v
                case .lagged(skipped):
                    self.last_int[] = -1000 - skipped
                case .closed():
                    self.last_int[] = -9999
        else:
            _ = rebind_var[NoneType](value^)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        pass

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.stopped[] += 1


def test_sync_prim_semaphore_fast_fifo_and_permits() raises:
    comptime assert conforms_to(AsyncSemaphore, Sync)
    comptime assert not conforms_to(LocalSemaphore, Sync)
    comptime assert conforms_to(SemaphoreAcquireSender, ComposableSender)
    comptime assert conforms_to(SemaphoreAcquireSender, StopAwareSender)
    comptime assert conforms_to(SemaphoreAcquireSender, Send)
    comptime assert conforms_to(SemaphorePermitSender, ComposableSender)
    comptime assert conforms_to(SemaphorePermitSender, StopAwareSender)
    comptime assert conforms_to(SemaphorePermit, Send)
    comptime assert not conforms_to(LocalSemaphorePermit, Send)

    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))
    var st = _PrimOutcome()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. Cross-shard AsyncSemaphore: fast path, RAII permit, move, forget
    var sem = AsyncSemaphore(3)
    assert_equal(sem.permits(), 3)
    assert_equal(sem.available_permits(), 3)
    assert_false(sem.is_closed())
    assert_true(sem.try_acquire(2))
    assert_equal(sem.permits(), 1)
    assert_false(sem.try_acquire(2))

    # RAII permit auto-releases on scope exit
    if case .some(var p1) = sem.try_acquire_permit(1):
        assert_equal(sem.permits(), 0)
        assert_equal(p1.num_permits(), 1)
        var p2 = p1^
        assert_equal(p2.num_permits(), 1)
        _ = p2^
    assert_equal(sem.permits(), 1)

    # 2. Strict FIFO fairness: waiter A wants 2 permits, waiter B wants 1 permit
    var op_a = sem.acquire(2).connect(_PrimVoidRecv(st_ptr, tag=1))
    op_a.start(wh)
    assert_equal(st.values, 0)
    assert_equal(sem.waiter_count(), 1)
    # No barging: try_acquire(1) MUST fail while A is waiting at head!
    assert_false(sem.try_acquire(1))

    var op_b = sem.acquire(1).connect(_PrimVoidRecv(st_ptr, tag=2))
    op_b.start(wh)
    assert_equal(st.values, 0)
    assert_equal(sem.waiter_count(), 2)

    # Releasing 1 permit gives total 2 -> A wakes FIRST; B still waits!
    sem.release(1)
    assert_equal(st.values, 1)
    assert_equal(len(st.order_log), 1)
    assert_equal(st.order_log[0], 1)
    assert_equal(sem.permits(), 0)
    assert_equal(sem.waiter_count(), 1)

    # Releasing 1 more permit wakes B SECOND!
    sem.release(1)
    assert_equal(st.values, 2)
    assert_equal(st.order_log[1], 2)
    assert_equal(sem.permits(), 0)
    assert_equal(sem.waiter_count(), 0)
    _ = op_a
    _ = op_b

    # 3. Head waiter StopToken cancel unblocks smaller waiter behind it!
    sem.release(1)  # 1 permit available
    st.reset()
    var stop_head = StopSource()
    var op_head = sem.acquire(2).connect(
        _PrimVoidRecv(st_ptr, tag=10, tok=stop_head.token())
    )
    var op_behind = sem.acquire(1).connect(_PrimVoidRecv(st_ptr, tag=20))
    op_head.start(wh)
    op_behind.start(wh)
    assert_equal(st.values, 0)
    assert_equal(st.stopped, 0)
    assert_equal(sem.waiter_count(), 2)

    # Cancel head waiter -> behind waiter immediately acquires the 1 existing permit!
    assert_true(stop_head.request_stop(wh))
    assert_equal(st.stopped, 1)
    assert_equal(st.values, 1)
    assert_equal(st.order_log[0], 20)
    assert_equal(sem.permits(), 0)
    assert_equal(sem.waiter_count(), 0)
    _ = op_head
    _ = op_behind
    _ = stop_head

    # 4. Close semantics
    st.reset()
    var op_c = sem.acquire(1).connect(_PrimVoidRecv(st_ptr, tag=30))
    op_c.start(wh)
    assert_equal(sem.waiter_count(), 1)
    sem.close()
    assert_true(sem.is_closed())
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.CANCELED.code)
    assert_false(sem.try_acquire(1))
    var op_c2 = sem.acquire(1).connect(_PrimVoidRecv(st_ptr))
    op_c2.start(wh)
    assert_equal(st.errors, 2)
    assert_equal(st.last_err, IoError.CANCELED.code)
    _ = op_c
    _ = op_c2
    _ = sem

    # 5. Shard-local zero-atomic LocalSemaphore
    var lsem = LocalSemaphore(1)
    st.reset()
    if case .some(var lp) = lsem.try_acquire_permit(1):
        assert_equal(lsem.permits(), 0)
        var lop1 = lsem.acquire(1).connect(_PrimVoidRecv(st_ptr, tag=1))
        var lop2 = lsem.acquire_permit(1).connect(_PrimVoidRecv(st_ptr, tag=2))
        lop1.start(wh)
        lop2.start(wh)
        assert_equal(st.values, 0)
        lp^.release()  # wakes lop1
        assert_equal(st.values, 1)
        assert_equal(st.order_log[0], 1)
        lsem.release(1)  # wakes lop2
        assert_equal(st.values, 2)
        assert_equal(st.order_log[1], 2)
        _ = lop1
        _ = lop2
    lsem.release(2)
    assert_equal(lsem.permits(), 2)
    lsem.close()
    assert_true(lsem.is_closed())
    assert_false(lsem.try_acquire(1))
    _ = lsem
    _ = st
    _ = now_ns


def test_sync_prim_mutex_and_notify() raises:
    comptime assert conforms_to(AsyncMutex, Sync)
    comptime assert not conforms_to(LocalMutex, Sync)
    comptime assert conforms_to(MutexLockSender, ComposableSender)
    comptime assert conforms_to(MutexLockSender, StopAwareSender)
    comptime assert conforms_to(Notify, Sync)
    comptime assert not conforms_to(LocalNotify, Sync)
    comptime assert conforms_to(NotifiedSender, ComposableSender)
    comptime assert conforms_to(NotifiedSender, StopAwareSender)

    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))
    var st = _PrimOutcome()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. AsyncMutex FIFO handoff + middle StopToken cancel + RAII guard
    var mtx = AsyncMutex()
    assert_false(mtx.is_locked())
    if case .some(var lk) = mtx.try_lock_guard():
        assert_true(mtx.is_locked())
        assert_false(mtx.try_lock())
        _ = lk^
    assert_false(mtx.is_locked())

    assert_true(mtx.try_lock())
    var stop_mid = StopSource()
    var m1 = mtx.lock().connect(_PrimVoidRecv(st_ptr, tag=1))
    var m2 = mtx.lock().connect(
        _PrimVoidRecv(st_ptr, tag=2, tok=stop_mid.token())
    )
    var m3 = mtx.lock_raw().connect(_PrimVoidRecv(st_ptr, tag=3))
    m1.start(wh)
    m2.start(wh)
    m3.start(wh)
    assert_equal(st.values, 0)

    # Cancel middle waiter #2 before unlock
    assert_true(stop_mid.request_stop(wh))
    assert_equal(st.stopped, 1)
    assert_true(mtx.is_locked())

    # Unlock hands directly to #1 (our _PrimVoidRecv forgets the guard so lock stays held)
    mtx.unlock()
    assert_equal(st.values, 1)
    assert_equal(st.order_log[0], 1)
    assert_true(mtx.is_locked())

    # Next unlock skips canceled #2 and hands directly to #3
    mtx.unlock()
    assert_equal(st.values, 2)
    assert_equal(st.order_log[1], 3)
    assert_true(mtx.is_locked())

    # Final unlock releases mutex cleanly
    mtx.unlock()
    assert_false(mtx.is_locked())
    _ = m1
    _ = m2
    _ = m3
    _ = stop_mid
    _ = mtx

    # 2. LocalMutex zero-atomic FIFO
    var lmtx = LocalMutex()
    st.reset()
    assert_true(lmtx.try_lock())
    var lm1 = lmtx.lock().connect(_PrimVoidRecv(st_ptr, tag=11))
    var lm2 = lmtx.lock_raw().connect(_PrimVoidRecv(st_ptr, tag=22))
    lm1.start(wh)
    lm2.start(wh)
    lmtx.unlock()
    assert_equal(st.order_log[0], 11)
    lmtx.unlock()
    assert_equal(st.order_log[1], 22)
    lmtx.unlock()
    assert_false(lmtx.is_locked())
    _ = lm1
    _ = lm2
    _ = lmtx

    # 3. Notify: permit saturation, FIFO notify_one, notify_all, StopToken cancel
    var ntf = Notify()
    st.reset()
    # Two notify_one calls saturate at 1 stored permit
    ntf.notify_one()
    ntf.notify_one()
    var n0 = ntf.notified().connect(_PrimVoidRecv(st_ptr, tag=1))
    n0.start(wh)
    assert_equal(st.values, 1)
    _ = n0

    # Next two notified() park; notify_one wakes oldest (#2)
    var n1 = ntf.notified().connect(_PrimVoidRecv(st_ptr, tag=2))
    var n2 = ntf.notified().connect(_PrimVoidRecv(st_ptr, tag=3))
    n1.start(wh)
    n2.start(wh)
    assert_equal(ntf.waiter_count(), 2)
    ntf.notify_one()
    assert_equal(st.values, 2)
    assert_equal(st.order_log[1], 2)
    assert_equal(ntf.waiter_count(), 1)

    # Add two more + one canceled waiter, then notify_all wakes remaining 3
    var stop_n = StopSource()
    var n3 = ntf.notified().connect(
        _PrimVoidRecv(st_ptr, tag=4, tok=stop_n.token())
    )
    var n4 = ntf.notified().connect(_PrimVoidRecv(st_ptr, tag=5))
    n3.start(wh)
    n4.start(wh)
    assert_true(stop_n.request_stop(wh))
    assert_equal(st.stopped, 1)
    assert_equal(ntf.waiter_count(), 2)
    ntf.notify_all()
    assert_equal(st.values, 4)
    assert_equal(ntf.waiter_count(), 0)
    # notify_all does NOT store a permit for subsequent waiters
    assert_false(ntf.try_consume())
    _ = n1
    _ = n2
    _ = n3
    _ = n4
    _ = stop_n
    _ = ntf

    # 4. LocalNotify
    var lntf = LocalNotify()
    st.reset()
    var ln1 = lntf.notified().connect(_PrimVoidRecv(st_ptr, tag=7))
    var ln2 = lntf.notified().connect(_PrimVoidRecv(st_ptr, tag=8))
    ln1.start(wh)
    ln2.start(wh)
    lntf.notify_all()
    assert_equal(st.values, 2)
    assert_equal(st.order_log[0], 7)
    assert_equal(st.order_log[1], 8)
    _ = ln1
    _ = ln2
    _ = lntf
    _ = st
    _ = now_ns


def test_sync_prim_watch() raises:
    comptime assert conforms_to(Watch[SendInt], Sync)
    comptime assert not conforms_to(LocalWatch[SendInt], Sync)

    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))
    var st = _PrimOutcome()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    var w = Watch[Int](10)
    assert_equal(w.version(), UInt64(0))
    assert_equal(w.borrow(), 10)
    var rx = w.subscribe()
    assert_false(rx.has_changed())
    assert_equal(rx.borrow(), 10)

    def _double_ref(v: Int) -> Int:
        return v * 2

    assert_equal(w.with_borrow(_double_ref), 20)

    # Park two watchers + one StopToken-canceled watcher on version 0
    var stop_w = StopSource()
    var wop1 = rx.changed().connect(_PrimVoidRecv(st_ptr, tag=1))
    var wop2 = w.changed(UInt64(0)).connect(_PrimVoidRecv(st_ptr, tag=2))
    var wop3 = w.changed(UInt64(0)).connect(
        _PrimVoidRecv(st_ptr, tag=3, tok=stop_w.token())
    )
    wop1.start(wh)
    wop2.start(wh)
    wop3.start(wh)
    assert_equal(st.values, 0)
    assert_true(stop_w.request_stop(wh))
    assert_equal(st.stopped, 1)

    # Publish 42 -> version becomes 1 and wakes both remaining watchers
    assert_true(w.send(42))
    assert_equal(w.version(), UInt64(1))
    assert_equal(st.values, 2)
    assert_equal(st.last_u64, UInt64(1))
    assert_true(rx.has_changed())
    assert_equal(rx.borrow_and_update(), 42)
    assert_false(rx.has_changed())
    assert_equal(rx.seen_version(), UInt64(1))
    _ = wop1
    _ = wop2
    _ = wop3
    _ = stop_w

    # Immediate completion when seen_version is stale
    var prev_val = w.send_replace(99)
    assert_equal(prev_val, 42)
    assert_equal(w.version(), UInt64(2))
    st.reset()
    var wop_imm = w.changed(UInt64(1)).connect(_PrimVoidRecv(st_ptr))
    wop_imm.start(wh)
    assert_equal(st.values, 1)
    assert_equal(st.last_u64, UInt64(2))
    _ = wop_imm

    # Close wakes pending waiter with IoError.EOF
    st.reset()
    var wop_cl = w.changed(UInt64(2)).connect(_PrimVoidRecv(st_ptr))
    wop_cl.start(wh)
    assert_equal(st.errors, 0)
    w.close()
    assert_true(w.is_closed())
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.EOF.code)
    assert_false(w.send(100))
    assert_equal(w.borrow(), 99)
    _ = wop_cl
    _ = w

    # LocalWatch zero-copy borrow + changed
    var lw = LocalWatch[Int](7)
    var lrx = lw.subscribe()
    assert_equal(lw.borrow(), 7)
    st.reset()
    var lwop = lrx.changed().connect(_PrimVoidRecv(st_ptr))
    lwop.start(wh)
    assert_equal(st.values, 0)
    assert_true(lw.send(88))
    assert_equal(st.values, 1)
    assert_equal(st.last_u64, UInt64(1))
    assert_equal(lrx.borrow_and_update(), 88)
    _ = lwop
    _ = lw
    _ = st
    _ = now_ns


def test_sync_prim_bounded_channel() raises:
    comptime assert conforms_to(BoundedChannel[SendInt], Sync)
    comptime assert not conforms_to(LocalBoundedChannel[SendInt], Sync)

    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))
    var st = _PrimOutcome()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. Ring wraparound + try_send_or_return
    var ch = BoundedChannel[Int](2)
    assert_equal(ch.capacity(), 2)
    assert_true(ch.is_empty())
    for i in range(50):
        assert_true(ch.try_send(i * 10))
        assert_true(ch.try_send(i * 10 + 1))
        assert_true(ch.is_full())
        var rejected = ch.try_send_or_return(999)
        assert_equal(rejected.or_else(-1), 999)
        assert_equal(ch.try_recv().or_else(-1), i * 10)
        assert_equal(ch.try_recv().or_else(-1), i * 10 + 1)
    assert_true(ch.is_empty())

    # 2. Backpressure: send waits when full, FIFO wake on recv, middle StopToken cancel
    assert_true(ch.try_send(10))
    assert_true(ch.try_send(20))
    var stop_s = StopSource()
    var sop1 = ch.send(30).connect(_PrimVoidRecv(st_ptr, tag=1))
    var sop2 = ch.send(999).connect(
        _PrimVoidRecv(st_ptr, tag=2, tok=stop_s.token())
    )
    var sop3 = ch.send(40).connect(_PrimVoidRecv(st_ptr, tag=3))
    sop1.start(wh)
    sop2.start(wh)
    sop3.start(wh)
    assert_equal(st.values, 0)

    # Cancel middle sender (999)
    assert_true(stop_s.request_stop(wh))
    assert_equal(st.stopped, 1)

    # Recv 10 -> wakes sop1 (moves 30 into ring)
    assert_equal(ch.try_recv().or_else(-1), 10)
    assert_equal(st.values, 1)
    assert_equal(st.order_log[0], 1)

    # Recv 20 -> skips canceled sop2, wakes sop3 (moves 40 into ring)
    assert_equal(ch.try_recv().or_else(-1), 20)
    assert_equal(st.values, 2)
    assert_equal(st.order_log[1], 3)

    assert_equal(ch.try_recv().or_else(-1), 30)
    assert_equal(ch.try_recv().or_else(-1), 40)
    assert_true(ch.is_empty())
    _ = sop1
    _ = sop2
    _ = sop3
    _ = stop_s

    # 3. Direct handoff when empty + recv StopToken cancel
    st.reset()
    var stop_r = StopSource()
    var rop1 = ch.recv().connect(_PrimVoidRecv(st_ptr, tag=100))
    var rop2 = ch.recv().connect(
        _PrimVoidRecv(st_ptr, tag=200, tok=stop_r.token())
    )
    var rop3 = ch.recv().connect(_PrimVoidRecv(st_ptr, tag=300))
    rop1.start(wh)
    rop2.start(wh)
    rop3.start(wh)
    assert_equal(st.values, 0)
    assert_true(stop_r.request_stop(wh))
    assert_equal(st.stopped, 1)

    assert_true(ch.try_send(777))
    assert_equal(st.values, 1)
    assert_equal(st.order_log[0], 100)
    assert_equal(st.last_int, 777)

    var sop_direct = ch.send(888).connect(_PrimVoidRecv(st_ptr, tag=400))
    sop_direct.start(wh)
    assert_equal(st.values, 3)  # rop3 woken with 888 AND sop_direct completed!
    assert_equal(st.last_int, 888)
    _ = rop1
    _ = rop2
    _ = rop3
    _ = sop_direct
    _ = stop_r

    # 4. Close semantics with owned heap-backed SendString (verifies no leak/double-free)
    var sch = BoundedChannel[SendString](2)
    st.reset()
    assert_true(sch.try_send(SendString("first")))
    assert_true(sch.try_send(SendString("second")))
    var blocked_send = sch.send(SendString("dropped_on_close")).connect(
        _PrimVoidRecv(st_ptr)
    )
    blocked_send.start(wh)
    assert_equal(st.errors, 0)
    sch.close()
    assert_true(sch.is_closed())
    # Blocked sender wakes with IoError.PIPE and cleanly drops unsent SendString
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.PIPE.code)
    assert_false(sch.try_send(SendString("rejected")))
    # Buffered items remain drainable in FIFO order!
    var got_s = String()
    var r_str1 = sch.recv().connect(
        _PrimStringRecv(
            Pointer(to=got_s).unsafe_origin_cast[MutUntrackedOrigin](), st_ptr
        )
    )
    r_str1.start(wh)
    assert_equal(got_s, "first")
    var r_str2 = sch.recv().connect(
        _PrimStringRecv(
            Pointer(to=got_s).unsafe_origin_cast[MutUntrackedOrigin](), st_ptr
        )
    )
    r_str2.start(wh)
    assert_equal(got_s, "second")
    # Now empty + closed -> IoError.EOF
    var r_eof = sch.recv().connect(
        _PrimStringRecv(
            Pointer(to=got_s).unsafe_origin_cast[MutUntrackedOrigin](), st_ptr
        )
    )
    r_eof.start(wh)
    assert_equal(st.last_err, IoError.EOF.code)
    _pin_stack(got_s)
    _ = blocked_send
    _ = r_str1
    _ = r_str2
    _ = r_eof
    _ = sch

    # 5. Close on empty channel wakes waiting receivers with IoError.EOF
    st.reset()
    var r_wait_cl = ch.recv().connect(_PrimVoidRecv(st_ptr))
    r_wait_cl.start(wh)
    ch.close()
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.EOF.code)
    _ = r_wait_cl
    _ = ch

    # 6. LocalBoundedChannel zero-atomic backpressure + close
    var lch = LocalBoundedChannel[Int](2)
    st.reset()
    assert_true(lch.try_send(1))
    assert_true(lch.try_send(2))
    var lsop = lch.send(3).connect(_PrimVoidRecv(st_ptr, tag=9))
    lsop.start(wh)
    assert_equal(st.values, 0)
    assert_equal(lch.try_recv().or_else(-1), 1)
    assert_equal(st.values, 1)
    assert_equal(lch.try_recv().or_else(-1), 2)
    assert_equal(lch.try_recv().or_else(-1), 3)
    lch.close()
    var lrop_eof = lch.recv().connect(_PrimVoidRecv(st_ptr))
    lrop_eof.start(wh)
    assert_equal(st.last_err, IoError.EOF.code)
    _ = lsop
    _ = lrop_eof
    _ = lch
    _ = st
    _ = now_ns


struct _CrossShardSyncArgs:
    var ready: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var sem: MutPointer[AsyncSemaphore, MutUntrackedOrigin]
    var mtx: MutPointer[AsyncMutex, MutUntrackedOrigin]
    var ntf: MutPointer[Notify, MutUntrackedOrigin]
    var watch: MutPointer[Watch[SendInt], MutUntrackedOrigin]
    var ch: MutPointer[BoundedChannel[SendInt], MutUntrackedOrigin]
    var stop_src: MutPointer[StopSource, MutUntrackedOrigin]
    var step: MutPointer[Atomic[UInt8], MutUntrackedOrigin]

    def __init__(
        out self,
        ready: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
        sem: MutPointer[AsyncSemaphore, MutUntrackedOrigin],
        mtx: MutPointer[AsyncMutex, MutUntrackedOrigin],
        ntf: MutPointer[Notify, MutUntrackedOrigin],
        watch: MutPointer[Watch[SendInt], MutUntrackedOrigin],
        ch: MutPointer[BoundedChannel[SendInt], MutUntrackedOrigin],
        stop_src: MutPointer[StopSource, MutUntrackedOrigin],
        step: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
    ):
        self.ready = ready
        self.sem = sem
        self.mtx = mtx
        self.ntf = ntf
        self.watch = watch
        self.ch = ch
        self.stop_src = stop_src
        self.step = step


def _cross_shard_waker_thread(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_CrossShardSyncArgs]()
    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))

    # Step 1: release semaphore once waiter is queued
    while a[].sem[].waiter_count() == 0:
        cpu_relax()
    a[].sem[].release(1)

    # Step 2: unlock mutex once main signals step == 2
    while a[].step[].load[ordering=Ordering.acquire]() < UInt8(2):
        cpu_relax()
    while not a[].mtx[].is_locked():
        cpu_relax()
    # Brief spin to let main park on mtx.lock()
    for _ in range(2000):
        cpu_relax()
    a[].mtx[].unlock()

    # Step 3: notify_one once waiter queued
    while a[].step[].load[ordering=Ordering.acquire]() < UInt8(3):
        cpu_relax()
    while a[].ntf[].waiter_count() == 0:
        cpu_relax()
    a[].ntf[].notify_one()

    # Step 4: watch.send once step == 4
    while a[].step[].load[ordering=Ordering.acquire]() < UInt8(4):
        cpu_relax()
    for _ in range(2000):
        cpu_relax()
    _ = a[].watch[].send(SendInt(5150))

    # Step 5: ch.try_send to wake blocked recv
    while a[].step[].load[ordering=Ordering.acquire]() < UInt8(5):
        cpu_relax()
    for _ in range(2000):
        cpu_relax()
    _ = a[].ch[].try_send(SendInt(4242))

    # Step 6: ch.try_recv to wake backpressured send
    while a[].step[].load[ordering=Ordering.acquire]() < UInt8(6):
        cpu_relax()
    for _ in range(2000):
        cpu_relax()
    _ = a[].ch[].try_recv()

    # Step 7: cross-thread StopSource.request_stop on parked semaphore waiter
    while a[].step[].load[ordering=Ordering.acquire]() < UInt8(7):
        cpu_relax()
    while a[].sem[].waiter_count() == 0:
        cpu_relax()
    _ = a[].stop_src[].request_stop(wh)

    a[].ready[].store[ordering=Ordering.release](UInt8(1))
    _ = now_ns
    return arg


struct _OffThreadSemReleaseArgs:
    var sem: MutPointer[AsyncSemaphore, MutUntrackedOrigin]
    var go: MutPointer[Atomic[UInt8], MutUntrackedOrigin]

    def __init__(
        out self,
        sem: MutPointer[AsyncSemaphore, MutUntrackedOrigin],
        go: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
    ):
        self.sem = sem
        self.go = go


def _off_thread_sem_release_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_OffThreadSemReleaseArgs]()
    while a[].go[].load[ordering=Ordering.acquire]() == UInt8(0):
        cpu_relax()
    a[].sem[].release(1)
    return arg


def _tag_sem_val(var _x: NoneType) -> Int:
    return 777


def test_sync_prim_core_shard_block_on_and_cross_thread_wake() raises:
    # 1. Cross-thread wakeups into parked CoreShard.block_on via ShardWaker.wake_header
    var shard = CoreShard()
    var waker = shard.waker()
    var sem = AsyncSemaphore(0)
    var mtx = AsyncMutex()
    var ntf = Notify()
    var watch = Watch[SendInt](SendInt(1))
    var ch = BoundedChannel[SendInt](1)
    var stop_src = StopSource()
    var step = Atomic[UInt8](UInt8(1))
    var done = Atomic[UInt8](UInt8(0))

    var args = _CrossShardSyncArgs(
        Pointer(to=done).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=sem).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=mtx).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=ntf).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=watch).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=ch).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=stop_src).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=step).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var th = Thread.spawn(
        _cross_shard_waker_thread,
        Pointer(to=args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )

    # Step 1: Semaphore acquire + composable pipe `| then(...)`
    var piped = shard.block_on(
        sem.acquire(1).with_waker(waker) | then(_tag_sem_val)
    )
    assert_equal(piped, 777)

    # Step 2: Mutex lock woken by foreign thread unlock
    assert_true(mtx.try_lock())
    step.store[ordering=Ordering.release](UInt8(2))
    var lk = shard.block_on(mtx.lock().with_waker(waker))
    assert_true(mtx.is_locked())
    lk^.unlock()
    assert_false(mtx.is_locked())

    # Step 3: Notify woken by foreign thread notify_one
    step.store[ordering=Ordering.release](UInt8(3))
    _ = shard.block_on(ntf.notified().with_waker(waker))

    # Step 4: Watch woken by foreign thread send
    step.store[ordering=Ordering.release](UInt8(4))
    var new_ver = shard.block_on(watch.changed(UInt64(0)).with_waker(waker))
    assert_equal(new_ver, UInt64(1))
    assert_equal(watch.borrow(), SendInt(5150))

    # Step 5: BoundedChannel recv woken by foreign thread send
    step.store[ordering=Ordering.release](UInt8(5))
    var got_item = shard.block_on(ch.recv().with_waker(waker))
    assert_equal(got_item, SendInt(4242))

    # Step 6: BoundedChannel backpressured send woken by foreign thread recv
    assert_true(ch.try_send(SendInt(100)))
    step.store[ordering=Ordering.release](UInt8(6))
    _ = shard.block_on(ch.send(SendInt(200)).with_waker(waker))
    assert_equal(ch.try_recv().or_else(SendInt(-1)), SendInt(200))

    # Step 7: Cross-thread StopToken cancellation wakes parked block_on cleanly
    step.store[ordering=Ordering.release](UInt8(7))
    var got_stopped = False
    try:
        _ = shard.block_on(
            sem.acquire(1).with_waker(waker) | with_stop_token(stop_src.token())
        )
    except:
        got_stopped = True
    assert_true(got_stopped)

    _ = th.join()
    _pin_stack(stop_src)
    _pin_stack(args)
    _pin_stack(step)
    _pin_stack(sem)
    _pin_stack(mtx)
    _pin_stack(ntf)
    _pin_stack(watch)
    _pin_stack(ch)
    _pin_stack(done)
    assert_true(stop_src.stop_requested())
    assert_equal(done.load[ordering=Ordering.acquire](), UInt8(1))

    # 2. Composable `with_timeout` on blocked semaphore using SimProactor virtual clock!
    var sim_shard = CoreShard[SimProactor](
        shard_id=UInt16(0), config=ProactorConfig(seed=UInt64(42))
    )
    var timed_out = False
    try:
        _ = sim_shard.block_on(sem.acquire(1) | with_timeout(Duration.ms(5)))
    except:
        timed_out = True
    assert_true(timed_out)
    assert_equal(sem.waiter_count(), 0)

    # 3. Race-A guard: off-thread release on waker-less waiter NEVER mutates fifo_queue!
    var fifo_pushes = Atomic[Int](0)
    var now_ns: UInt64 = 0
    var fake_wh = WorkerHandle(
        shard_ptr=Pointer(to=fifo_pushes)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        now_ns_ptr=Pointer(to=now_ns).unsafe_origin_cast[MutUntrackedOrigin](),
        shard_id=UInt16(0),
        inline_depth=UInt8(0),
        in_block_on=False,
        push_lifo_fn=_sync_fifo_counter_push,
        push_fifo_fn=_sync_fifo_counter_push,
        schedule_timer_fn=_sync_noop_timer,
        cancel_timer_fn=_sync_noop_cancel_timer,
    )
    var sem_nw = AsyncSemaphore(0)
    var st = _PrimOutcome()
    var op_nw = sem_nw.acquire(1).connect(
        _PrimVoidRecv(Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op_nw.start(fake_wh)
    var go_nw = Atomic[UInt8](UInt8(0))
    var rel_args = _OffThreadSemReleaseArgs(
        Pointer(to=sem_nw).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=go_nw).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var th_nw = Thread.spawn(
        _off_thread_sem_release_entry,
        Pointer(to=rel_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go_nw.store[ordering=Ordering.release](UInt8(1))
    _ = th_nw.join()
    assert_equal(
        fifo_pushes.load[ordering=Ordering.acquire](),
        0,
        "off-thread semaphore release mutated foreign fifo_queue!",
    )
    _ = op_nw
    _pin_stack(st)
    _pin_stack(now_ns)
    _pin_stack(sem_nw)
    _pin_stack(rel_args)
    _pin_stack(go_nw)

    # 4. Multi-fiber FiberIo.async_op backpressure + mutex + stoppable cancel!
    var exec = FiberExecutor(sim_shard)

    def _fiber_sync_suite(mut io: FiberIo[SimProactor]) raises -> Int:
        var f_ch = BoundedChannel[Int](3)
        var f_mtx = LocalMutex()
        var f_sem = LocalSemaphore(0)
        var f_ch_ptr = Pointer(to=f_ch).unsafe_origin_cast[MutUntrackedOrigin]()
        var f_mtx_ptr = Pointer(to=f_mtx).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var f_sem_ptr = Pointer(to=f_sem).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var sum_out = 0
        var sum_ptr = Pointer(to=sum_out).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var grp = IoGroup.for_io(io)

        var f_ch_ptr1 = f_ch_ptr
        var f_mtx_ptr1 = f_mtx_ptr

        def _producer(
            mut fio: FiberIo[SimProactor],
        ) raises {var f_ch_ptr1, var f_mtx_ptr1}:
            for i in range(1, 21):
                var lk = fio.async_op(f_mtx_ptr1[].lock())
                lk^.unlock()
                _ = fio.async_op(f_ch_ptr1[].send(i))
            f_ch_ptr1[].close()

        var f_ch_ptr2 = f_ch_ptr
        var sum_ptr2 = sum_ptr
        var f_sem_ptr2 = f_sem_ptr

        def _consumer(
            mut fio: FiberIo[SimProactor],
        ) raises {var f_ch_ptr2, var sum_ptr2, var f_sem_ptr2}:
            while True:
                try:
                    var v = fio.async_op(f_ch_ptr2[].recv())
                    sum_ptr2[] += v
                except err:
                    if err == IoError.EOF:
                        break
                    raise err
            f_sem_ptr2[].release(1)

        grp.spawn(io, _producer)
        grp.spawn(io, _consumer)
        _ = io.async_op(f_sem.acquire(1))
        grp^.wait_all_raising(io)

        # Verify async_op_stoppable cancels parked acquire immediately
        var f_stop = StopSource()
        var f_stop_ptr = Pointer(to=f_stop).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var f_cancel_sem = AsyncSemaphore(0)
        var f_csem_ptr = Pointer(to=f_cancel_sem).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _canceler(
            mut fio: FiberIo[SimProactor],
        ) raises {var f_stop_ptr, var f_csem_ptr}:
            while f_csem_ptr[].waiter_count() == 0:
                fio.yield_now()
            _ = f_stop_ptr[].request_stop(fio.worker())

        var grp2 = IoGroup.for_io(io)
        grp2.spawn(io, _canceler)
        var fiber_stopped = False
        try:
            _ = io.async_op_stoppable(f_cancel_sem.acquire(1), f_stop.token())
        except err:
            if err == IoError.STOPPED:
                fiber_stopped = True
            else:
                raise err
        grp2^.wait_all_raising(io)
        assert_true(fiber_stopped)
        _ = f_cancel_sem
        _ = f_stop
        _ = f_sem
        _ = f_mtx
        _ = f_ch
        return sum_out

    var fiber_sum = exec.run_fiber(_fiber_sync_suite)
    assert_equal(fiber_sum, 210)  # sum(1..20)
    _ = exec^
    _ = sim_shard^
    _ = args
    _ = stop_src
    _ = ch
    _ = watch
    _ = ntf
    _ = mtx
    _ = sem
    _ = shard^


def test_sync_prim_zero_alloc_spy() raises:
    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))

    # Construct all primitives BEFORE resetting alloc_spy (only BoundedChannel
    # allocates its fixed ring once at construction; hot paths must be 0 allocs).
    var sem = AsyncSemaphore(2)
    var lsem = LocalSemaphore(2)
    var mtx = AsyncMutex()
    var lmtx = LocalMutex()
    var ntf = Notify()
    var lntf = LocalNotify()
    var watch = Watch[Int](0)
    var lwatch = LocalWatch[Int](0)
    var ch = BoundedChannel[Int](4)
    var lch = LocalBoundedChannel[Int](4)
    var rw = AsyncRwLock()
    var lrw = LocalRwLock()
    var bcast = Broadcast[Int, 8]()
    var lbcast = LocalBroadcast[Int, 8]()
    var brx = bcast.subscribe()
    var lbrx = lbcast.subscribe()

    var vals = 0
    var stops = 0
    var last_i = 0
    var vp = Pointer(to=vals).unsafe_origin_cast[MutUntrackedOrigin]()
    var sp = Pointer(to=stops).unsafe_origin_cast[MutUntrackedOrigin]()
    var lp = Pointer(to=last_i).unsafe_origin_cast[MutUntrackedOrigin]()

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
            spy_active, "PERNO_REQUIRE_ALLOC_SPY=1 but alloc_spy missing"
        )

    if spy_active:
        var reset_fn = dl.get_function[NoneType](
            "perno_alloc_spy_thread_reset"
        ) if thread_spy else dl.get_function[NoneType]("perno_alloc_spy_reset")
        var count_fn = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        ) if thread_spy else dl.get_function[UInt64]("perno_alloc_spy_count")
        reset_fn()
        var probe = List[Int](capacity=16)
        probe.append(1)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](probe.unsafe_ptr())
        assert_true(count_fn() > UInt64(0), "alloc_spy probe failed")
        _ = probe^
        reset_fn()

    for i in range(500):
        # 1. AsyncSemaphore & LocalSemaphore (uncontended + contended + cancel)
        var op_s1 = sem.acquire_permit(1).connect(
            _PrimZeroAllocRecv(vp, sp, lp)
        )
        op_s1.start(wh)
        _ = op_s1

        assert_true(sem.try_acquire(2))
        var stop_a = StopSource()
        var op_sw = sem.acquire(1).connect(_PrimZeroAllocRecv(vp, sp, lp))
        var op_sc = sem.acquire(1).connect(
            _PrimZeroAllocRecv(vp, sp, lp, stop_a.token())
        )
        op_sw.start(wh)
        op_sc.start(wh)
        _ = stop_a.request_stop(wh)
        sem.release(2)
        sem.release(1)  # return op_sw's acquired permit
        _ = op_sw
        _ = op_sc
        _ = stop_a

        var op_ls = lsem.acquire_permit(1).connect(
            _PrimZeroAllocRecv(vp, sp, lp)
        )
        op_ls.start(wh)
        _ = op_ls

        # 2. AsyncMutex & LocalMutex (uncontended + contended)
        assert_true(mtx.try_lock())
        var op_m = mtx.lock().connect(_PrimZeroAllocRecv(vp, sp, lp))
        op_m.start(wh)
        mtx.unlock()  # wakes op_m, whose recv unlocks immediately
        _ = op_m

        assert_true(lmtx.try_lock())
        var op_lm = lmtx.lock().connect(_PrimZeroAllocRecv(vp, sp, lp))
        op_lm.start(wh)
        lmtx.unlock()
        _ = op_lm

        # 3. Notify & LocalNotify
        var op_n = ntf.notified().connect(_PrimZeroAllocRecv(vp, sp, lp))
        op_n.start(wh)
        ntf.notify_one()
        _ = op_n

        var op_ln = lntf.notified().connect(_PrimZeroAllocRecv(vp, sp, lp))
        op_ln.start(wh)
        lntf.notify_one()
        _ = op_ln

        # 4. Watch & LocalWatch
        var ver = watch.version()
        var op_w = watch.changed(ver).connect(_PrimZeroAllocRecv(vp, sp, lp))
        op_w.start(wh)
        _ = watch.send(i + 1)
        _ = op_w

        var lver = lwatch.version()
        var op_lw = lwatch.changed(lver).connect(_PrimZeroAllocRecv(vp, sp, lp))
        op_lw.start(wh)
        _ = lwatch.send(i + 1)
        _ = op_lw

        # 5. BoundedChannel & LocalBoundedChannel (handoff + backpressure)
        var op_r = ch.recv().connect(_PrimZeroAllocRecv(vp, sp, lp))
        op_r.start(wh)
        var op_s = ch.send(i).connect(_PrimZeroAllocRecv(vp, sp, lp))
        op_s.start(wh)
        _ = op_r
        _ = op_s

        var op_lr = lch.recv().connect(_PrimZeroAllocRecv(vp, sp, lp))
        op_lr.start(wh)
        var op_lsend = lch.send(i).connect(_PrimZeroAllocRecv(vp, sp, lp))
        op_lsend.start(wh)
        _ = op_lr
        _ = op_lsend

        # 6. AsyncRwLock & LocalRwLock (concurrent readers + writer fairness + cancel)
        var rw_op_r1 = rw.read().connect(_PrimZeroAllocRecv(vp, sp, lp))
        rw_op_r1.start(wh)
        _ = rw_op_r1

        assert_true(rw.try_write_raw())
        var stop_rw = StopSource()
        var rw_op_w = rw.write().connect(_PrimZeroAllocRecv(vp, sp, lp))
        var rw_op_rc = rw.read().connect(
            _PrimZeroAllocRecv(vp, sp, lp, stop_rw.token())
        )
        var rw_op_r2 = rw.read().connect(_PrimZeroAllocRecv(vp, sp, lp))
        rw_op_w.start(wh)
        rw_op_rc.start(wh)
        rw_op_r2.start(wh)
        _ = stop_rw.request_stop(wh)
        rw.write_unlock()
        _ = rw_op_w
        _ = rw_op_rc
        _ = rw_op_r2
        _ = stop_rw

        assert_true(lrw.try_write_raw())
        var lrw_op_r = lrw.read().connect(_PrimZeroAllocRecv(vp, sp, lp))
        lrw_op_r.start(wh)
        lrw.write_unlock()
        _ = lrw_op_r

        # 7. Broadcast & LocalBroadcast (parked recv + wake + send)
        var brx_op = brx.recv().connect(_PrimZeroAllocRecv(vp, sp, lp))
        brx_op.start(wh)
        _ = bcast.send(i)
        _ = brx_op

        var lbrx_op = lbrx.recv().connect(_PrimZeroAllocRecv(vp, sp, lp))
        lbrx_op.start(wh)
        _ = lbcast.send(i)
        _ = lbrx_op

    if spy_active:
        var count_fn = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        ) if thread_spy else dl.get_function[UInt64]("perno_alloc_spy_count")
        var allocs = count_fn()
        assert_equal(
            allocs,
            UInt64(0),
            String(
                t"Expected 0 heap allocations on sync primitive hot paths, got"
                t" {allocs}"
            ),
        )

    assert_equal(stops, 500 * 2)
    assert_true(vals >= 500 * 17)
    _ = lbrx
    _ = brx
    _ = lbcast
    _ = bcast
    _ = lrw
    _ = rw
    _ = lch
    _ = ch
    _ = lwatch
    _ = watch
    _ = lntf
    _ = ntf
    _ = lmtx
    _ = mtx
    _ = lsem
    _ = sem
    _ = now_ns


# ===-----------------------------------------------------------------------===#
# Gap 3.1: AsyncRwLock / LocalRwLock & Broadcast / LocalBroadcast Tests
# ===-----------------------------------------------------------------------===#


def test_sync_prim_rwlock() raises:
    comptime assert conforms_to(AsyncRwLock, Sync)
    comptime assert not conforms_to(LocalRwLock, Sync)
    comptime assert conforms_to(AsyncRwReadGuard, Send)
    comptime assert conforms_to(AsyncRwWriteGuard, Send)
    comptime assert not conforms_to(LocalRwReadGuard, Send)
    comptime assert not conforms_to(LocalRwWriteGuard, Send)
    comptime assert conforms_to(RwReadSender, ComposableSender)
    comptime assert conforms_to(RwReadSender, StopAwareSender)
    comptime assert conforms_to(RwReadSender, Send)
    comptime assert conforms_to(RwWriteSender, ComposableSender)
    comptime assert conforms_to(RwWriteSender, StopAwareSender)
    comptime assert conforms_to(RwWriteSender, Send)
    comptime assert conforms_to(RwReadRawSender, ComposableSender)
    comptime assert conforms_to(RwWriteRawSender, ComposableSender)
    comptime assert conforms_to(LocalRwReadSender, ComposableSender)
    comptime assert conforms_to(LocalRwReadSender, StopAwareSender)
    comptime assert not conforms_to(LocalRwReadSender, Send)
    comptime assert conforms_to(LocalRwWriteSender, ComposableSender)
    comptime assert conforms_to(LocalRwWriteSender, StopAwareSender)
    comptime assert not conforms_to(LocalRwWriteSender, Send)

    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))
    var st = _PrimOutcome()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. Concurrent shared readers, exclusive writer rejection, RAII drop
    var rw = AsyncRwLock()
    assert_false(rw.is_locked())
    assert_false(rw.is_write_locked())
    assert_equal(rw.reader_count(), 0)

    if case .some(var r1) = rw.try_read():
        if case .some(var r2) = rw.try_read():
            if case .some(var r3) = rw.try_read():
                assert_true(rw.is_locked())
                assert_false(rw.is_write_locked())
                assert_equal(rw.reader_count(), 3)
                assert_true(rw.try_write() is None)
                _ = r3^
            assert_equal(rw.reader_count(), 2)
            _ = r2^
        assert_equal(rw.reader_count(), 1)
        _ = r1^
    assert_false(rw.is_locked())
    assert_equal(rw.reader_count(), 0)

    # 2. Writer-fairness: queued writer blocks incoming readers; batch wake of readers
    assert_true(rw.try_read_raw())
    assert_equal(rw.reader_count(), 1)

    var op_w1 = rw.write_raw().connect(_PrimVoidRecv(st_ptr, tag=1))
    op_w1.start(wh)
    assert_equal(st.values, 0)
    assert_equal(rw.waiter_count(), 1)

    # New reader MUST NOT barge ahead of queued writer W1!
    assert_true(rw.try_read() is None)
    assert_false(rw.try_read_raw())

    var op_r2 = rw.read_raw().connect(_PrimVoidRecv(st_ptr, tag=2))
    var op_r3 = rw.read_raw().connect(_PrimVoidRecv(st_ptr, tag=3))
    var op_w2 = rw.write_raw().connect(_PrimVoidRecv(st_ptr, tag=4))
    op_r2.start(wh)
    op_r3.start(wh)
    op_w2.start(wh)
    assert_equal(rw.waiter_count(), 4)

    # Active reader releases -> W1 acquires exclusively; R2, R3, W2 remain parked
    rw.read_unlock()
    assert_equal(st.values, 1)
    assert_equal(st.order_log[0], 1)
    assert_true(rw.is_write_locked())
    assert_equal(rw.waiter_count(), 3)

    # W1 releases -> R2 and R3 BOTH wake concurrently, W2 remains blocked at head!
    rw.write_unlock()
    assert_equal(st.values, 3)
    assert_equal(st.order_log[1], 2)
    assert_equal(st.order_log[2], 3)
    assert_false(rw.is_write_locked())
    assert_equal(rw.reader_count(), 2)
    assert_equal(rw.waiter_count(), 1)
    assert_true(rw.try_read() is None)  # W2 still waiting

    # R2 and R3 release -> W2 acquires exclusively
    rw.read_unlock()
    assert_true(rw.is_locked())
    assert_false(rw.is_write_locked())
    rw.read_unlock()
    assert_equal(st.values, 4)
    assert_equal(st.order_log[3], 4)
    assert_true(rw.is_write_locked())
    assert_equal(rw.waiter_count(), 0)
    rw.write_unlock()
    assert_false(rw.is_locked())
    _ = op_w1
    _ = op_r2
    _ = op_r3
    _ = op_w2

    # 3. StopToken cancellation of queued writer unblocks readers queued behind it!
    st.reset()
    assert_true(rw.try_read_raw())
    var stop_w = StopSource()
    var op_wc = rw.write_raw().connect(
        _PrimVoidRecv(st_ptr, tag=10, tok=stop_w.token())
    )
    var op_rb1 = rw.read_raw().connect(_PrimVoidRecv(st_ptr, tag=11))
    var op_rb2 = rw.read_raw().connect(_PrimVoidRecv(st_ptr, tag=12))
    op_wc.start(wh)
    op_rb1.start(wh)
    op_rb2.start(wh)
    assert_equal(rw.waiter_count(), 3)

    # Cancel blocking writer -> R11 and R12 immediately acquire shared read access!
    assert_true(stop_w.request_stop(wh))
    assert_equal(st.stopped, 1)
    assert_equal(st.values, 2)
    assert_equal(st.order_log[0], 11)
    assert_equal(st.order_log[1], 12)
    assert_equal(rw.reader_count(), 3)
    assert_equal(rw.waiter_count(), 0)
    rw.read_unlock()
    rw.read_unlock()
    rw.read_unlock()
    assert_false(rw.is_locked())
    _ = op_wc
    _ = op_rb1
    _ = op_rb2
    _ = stop_w

    # 4. AsyncRwWriteGuard.downgrade() wakes contiguous queued readers
    st.reset()
    if case .some(var wg) = rw.try_write():
        assert_true(rw.is_write_locked())
        var op_dr1 = rw.read_raw().connect(_PrimVoidRecv(st_ptr, tag=21))
        var op_dr2 = rw.read_raw().connect(_PrimVoidRecv(st_ptr, tag=22))
        var op_dw = rw.write_raw().connect(_PrimVoidRecv(st_ptr, tag=23))
        op_dr1.start(wh)
        op_dr2.start(wh)
        op_dw.start(wh)
        assert_equal(st.values, 0)

        var rg = wg^.downgrade()
        assert_false(rw.is_write_locked())
        assert_equal(rw.reader_count(), 3)
        assert_equal(st.values, 2)
        assert_equal(rw.waiter_count(), 1)
        _ = rg^
        rw.read_unlock()
        rw.read_unlock()
        assert_true(rw.is_write_locked())
        assert_equal(st.values, 3)
        rw.write_unlock()
        _ = op_dr1
        _ = op_dr2
        _ = op_dw
    assert_false(rw.is_locked())

    # 5. Dropping queued writer OperationState unblocks queued readers
    st.reset()
    assert_true(rw.try_read_raw())
    var op_rb_keep = rw.read_raw().connect(_PrimVoidRecv(st_ptr, tag=31))
    var drop_scope = True
    if drop_scope:
        var op_w_drop = rw.write_raw().connect(_PrimVoidRecv(st_ptr, tag=30))
        op_w_drop.start(wh)
        op_rb_keep.start(wh)
        assert_equal(st.values, 0)
        assert_equal(rw.waiter_count(), 2)
        _ = op_w_drop  # dropped while queued!
    assert_equal(st.values, 1)
    assert_equal(rw.reader_count(), 2)
    rw.read_unlock()
    rw.read_unlock()
    _ = op_rb_keep
    _ = rw

    # 6. LocalRwLock zero-atomic variant (readers, writer fairness, downgrade, cancel)
    var lrw = LocalRwLock()
    st.reset()
    if case .some(var lw) = lrw.try_write():
        assert_true(lrw.is_write_locked())
        var stop_l = StopSource()
        var lop_r1 = lrw.read_raw().connect(_PrimVoidRecv(st_ptr, tag=41))
        var lop_rc = lrw.read_raw().connect(
            _PrimVoidRecv(st_ptr, tag=42, tok=stop_l.token())
        )
        var lop_w = lrw.write_raw().connect(_PrimVoidRecv(st_ptr, tag=43))
        lop_r1.start(wh)
        lop_rc.start(wh)
        lop_w.start(wh)
        assert_true(stop_l.request_stop(wh))
        assert_equal(st.stopped, 1)
        var lrg = lw^.downgrade()
        assert_equal(lrw.reader_count(), 2)
        assert_equal(st.values, 1)
        _ = lrg^
        lrw.read_unlock()
        assert_true(lrw.is_write_locked())
        assert_equal(st.values, 2)
        lrw.write_unlock()
        _ = lop_r1
        _ = lop_rc
        _ = lop_w
        _ = stop_l
    assert_false(lrw.is_locked())
    _ = lrw
    _ = st
    _ = now_ns


def test_sync_prim_broadcast() raises:
    comptime assert conforms_to(Broadcast[SendInt, 8], Sync)
    comptime assert not conforms_to(LocalBroadcast[SendInt, 8], Sync)
    comptime assert conforms_to(BroadcastReceiver[SendInt, 8], Send)
    comptime assert not conforms_to(LocalBroadcastReceiver[SendInt, 8], Send)
    comptime assert conforms_to(
        BroadcastRecvSender[SendInt, 8], ComposableSender
    )
    comptime assert conforms_to(
        BroadcastRecvSender[SendInt, 8], StopAwareSender
    )
    comptime assert conforms_to(BroadcastRecvSender[SendInt, 8], Send)
    comptime assert conforms_to(
        LocalBroadcastRecvSender[SendInt, 8], ComposableSender
    )
    comptime assert conforms_to(
        LocalBroadcastRecvSender[SendInt, 8], StopAwareSender
    )
    comptime assert not conforms_to(LocalBroadcastRecvSender[SendInt, 8], Send)

    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))
    var st = _PrimOutcome()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. 1->N fan-out, independent cursors, resubscribe, subscribe_from_earliest
    var bcast = Broadcast[Int, 4]()
    assert_equal(bcast.capacity(), 4)
    assert_true(bcast.is_empty())
    assert_false(bcast.is_closed())

    var rx1 = bcast.subscribe()
    var rx2 = bcast.subscribe()
    assert_true(rx1.is_empty())
    assert_true(rx1.try_recv() is None)

    assert_true(bcast.send(10))
    assert_true(bcast.send(20))
    assert_equal(bcast.tail_seq(), UInt64(2))
    assert_equal(rx1.len(), 2)
    assert_equal(rx2.len(), 2)

    var rx_late_tail = rx1.resubscribe()
    var rx_late_all = bcast.subscribe_from_earliest()
    assert_equal(rx_late_tail.len(), 0)
    assert_equal(rx_late_all.len(), 2)

    assert_equal(
        rx1.try_recv().or_else(BroadcastRecvResult[Int].closed()).take_value(),
        10,
    )
    assert_equal(rx1.len(), 1)
    assert_equal(rx2.len(), 2)
    assert_equal(
        rx1.try_recv().or_else(BroadcastRecvResult[Int].closed()).take_value(),
        20,
    )
    assert_true(rx1.try_recv() is None)

    assert_equal(
        rx2.try_recv().or_else(BroadcastRecvResult[Int].closed()).take_value(),
        10,
    )
    assert_equal(
        rx2.try_recv().or_else(BroadcastRecvResult[Int].closed()).take_value(),
        20,
    )
    assert_equal(
        rx_late_all.try_recv()
        .or_else(BroadcastRecvResult[Int].closed())
        .take_value(),
        10,
    )
    assert_equal(
        rx_late_all.try_recv()
        .or_else(BroadcastRecvResult[Int].closed())
        .take_value(),
        20,
    )
    assert_true(rx_late_tail.try_recv() is None)

    # 2. Lag detection and automatic recovery (CAP=4)
    # Current tail=2. rx_slow stays at 2; send 6 items (2..7) -> tail=8, oldest=4 -> lagged(2)!
    var rx_slow = bcast.subscribe()
    for v in range(100, 106):
        assert_true(bcast.send(v))
    assert_equal(bcast.tail_seq(), UInt64(8))
    assert_equal(bcast.oldest_seq(), UInt64(4))

    var lag_res = rx_slow.try_recv()
    guard case .some(lr) = lag_res else:
        raise Error("expected lagged result from BroadcastReceiver")
    assert_true(lr.is_lagged())
    assert_equal(lr.lagged_count(), 2)
    assert_equal(rx_slow.next_seq(), UInt64(4))
    # Subsequent receives recover seamlessly from oldest_seq (102, 103, 104, 105)
    for expected_v in range(102, 106):
        var vr = rx_slow.try_recv()
        guard case .some(val_res) = vr else:
            raise Error("expected recovered value after lag")
        assert_true(val_res.is_value())
        assert_equal(val_res.copy().take_value(), expected_v)
    assert_true(rx_slow.try_recv() is None)

    # 3. Async recv() fan-out + StopToken cancel + lag while parked
    st.reset()
    var rx_a = bcast.subscribe()
    var rx_b = bcast.subscribe()
    var stop_rx = StopSource()
    var rx_c = bcast.subscribe()

    var op_a = rx_a.recv().connect(_PrimVoidRecv(st_ptr, tag=1))
    var op_b = rx_b.recv().connect(_PrimVoidRecv(st_ptr, tag=2))
    var op_c = rx_c.recv().connect(
        _PrimVoidRecv(st_ptr, tag=3, tok=stop_rx.token())
    )
    op_a.start(wh)
    op_b.start(wh)
    op_c.start(wh)
    assert_equal(bcast.waiter_count(), 3)

    assert_true(stop_rx.request_stop(wh))
    assert_equal(st.stopped, 1)
    assert_equal(bcast.waiter_count(), 2)
    # Stopped recv did NOT advance rx_c's cursor!
    assert_equal(rx_c.next_seq(), bcast.tail_seq())

    assert_true(bcast.send(777))
    assert_equal(st.values, 2)
    assert_equal(st.last_int, 777)
    assert_equal(
        rx_c.try_recv().or_else(BroadcastRecvResult[Int].closed()).take_value(),
        777,
    )
    _ = op_a
    _ = op_b
    _ = op_c
    _ = stop_rx

    # 4. Close draining & parked waiter close with non-trivial SendString
    var sbcast = Broadcast[SendString, 3]()
    var srx = sbcast.subscribe()
    # Overwrite ring multiple times to verify old SendString elements are cleanly destroyed
    for i in range(10):
        assert_true(sbcast.send(SendString(String("msg_") + String(i))))
    # Catch srx up via lag + drain remaining 3 after close
    var srx_lag = srx.try_recv()
    guard case .some(sl) = srx_lag else:
        raise Error("expected lagged SendString result")
    assert_true(sl.is_lagged())
    assert_equal(sl.lagged_count(), 7)
    sbcast.close()
    assert_false(sbcast.send(SendString("after_close")))
    for expected_i in range(7, 10):
        var sr_opt = srx.try_recv()
        guard case .some(sr) = sr_opt else:
            raise Error("expected buffered SendString after close")
        assert_equal(
            sr.copy().take_value().value, String("msg_") + String(expected_i)
        )
    var sr_end = srx.try_recv()
    guard case .some(sr_cl) = sr_end else:
        raise Error("expected closed SendString result")
    assert_true(sr_cl.is_closed())
    _ = srx
    _ = sbcast

    # Close draining check on Broadcast[Int, 4] + parked waiter wake:
    var cbcast = Broadcast[Int, 4]()
    var crx_buffered = cbcast.subscribe()
    var crx_parked = cbcast.subscribe()
    assert_true(cbcast.send(501))
    assert_true(cbcast.send(502))
    # Drain crx_parked to tail=2, then park it
    assert_equal(
        crx_parked.try_recv()
        .or_else(BroadcastRecvResult[Int].closed())
        .take_value(),
        501,
    )
    assert_equal(
        crx_parked.try_recv()
        .or_else(BroadcastRecvResult[Int].closed())
        .take_value(),
        502,
    )

    st.reset()
    var op_wait_close = crx_parked.recv().connect(_PrimVoidRecv(st_ptr, tag=99))
    op_wait_close.start(wh)
    assert_equal(cbcast.waiter_count(), 1)
    cbcast.close()
    assert_true(cbcast.is_closed())
    assert_false(cbcast.send(503))
    assert_equal(st.values, 1)
    assert_equal(st.last_int, -9999)  # BroadcastRecvResult.closed()

    # crx_buffered still drains 501, 502 before seeing .closed()!
    assert_equal(
        crx_buffered.try_recv()
        .or_else(BroadcastRecvResult[Int].closed())
        .take_value(),
        501,
    )
    assert_equal(
        crx_buffered.try_recv()
        .or_else(BroadcastRecvResult[Int].closed())
        .take_value(),
        502,
    )
    var closed_res = crx_buffered.try_recv()
    guard case .some(cr_cl) = closed_res else:
        raise Error("expected closed result")
    assert_true(cr_cl.is_closed())
    _ = op_wait_close
    _ = cbcast
    _ = bcast

    # 5. LocalBroadcast zero-atomic variant: fan-out, lag recovery, SendString overwrite, close, StopToken
    var lb = LocalBroadcast[SendString, 3]()
    var lrx1 = lb.subscribe()
    var lrx2 = lb.subscribe()
    for i in range(6):
        assert_true(lb.send(SendString(String("loc_") + String(i))))
    var llag = lrx1.try_recv()
    guard case .some(ll1) = llag else:
        raise Error("expected lagged LocalBroadcast result")
    assert_true(ll1.is_lagged())
    assert_equal(ll1.lagged_count(), 3)
    assert_equal(
        lrx1.try_recv()
        .or_else(BroadcastRecvResult[SendString].closed())
        .take_value()
        .value,
        "loc_3",
    )
    assert_equal(
        lrx1.try_recv()
        .or_else(BroadcastRecvResult[SendString].closed())
        .take_value()
        .value,
        "loc_4",
    )
    assert_equal(
        lrx1.try_recv()
        .or_else(BroadcastRecvResult[SendString].closed())
        .take_value()
        .value,
        "loc_5",
    )
    assert_true(lrx1.try_recv() is None)

    var llag2 = lrx2.try_recv()
    guard case .some(ll2) = llag2 else:
        raise Error("expected lagged LocalBroadcast result for lrx2")
    assert_equal(ll2.lagged_count(), 3)
    lb.close()
    assert_false(lb.send(SendString("after_close")))
    assert_equal(
        lrx2.try_recv()
        .or_else(BroadcastRecvResult[SendString].closed())
        .take_value()
        .value,
        "loc_3",
    )
    assert_equal(
        lrx2.try_recv()
        .or_else(BroadcastRecvResult[SendString].closed())
        .take_value()
        .value,
        "loc_4",
    )
    assert_equal(
        lrx2.try_recv()
        .or_else(BroadcastRecvResult[SendString].closed())
        .take_value()
        .value,
        "loc_5",
    )
    assert_true(
        lrx2.try_recv()
        .or_else(BroadcastRecvResult[SendString].value(SendString()))
        .is_closed()
    )

    var lb_stop = LocalBroadcast[Int, 4]()
    var lrx_stop = lb_stop.subscribe()
    var lstop_src = StopSource()
    st.reset()
    var lop_stop = lrx_stop.recv().connect(
        _PrimVoidRecv(st_ptr, tag=77, tok=lstop_src.token())
    )
    lop_stop.start(wh)
    assert_equal(lb_stop.waiter_count(), 1)
    assert_true(lstop_src.request_stop(wh))
    assert_equal(st.stopped, 1)
    assert_equal(lb_stop.waiter_count(), 0)
    assert_true(lb_stop.send(888))
    assert_equal(
        lrx_stop.try_recv()
        .or_else(BroadcastRecvResult[Int].closed())
        .take_value(),
        888,
    )
    _ = lop_stop
    _ = lstop_src
    _ = lb_stop
    _ = lb
    _ = st
    _ = now_ns


struct _CrossShardRwBcastArgs:
    var rw: MutPointer[AsyncRwLock, MutUntrackedOrigin]
    var bcast: MutPointer[Broadcast[SendInt, 4], MutUntrackedOrigin]
    var stop_src: MutPointer[StopSource, MutUntrackedOrigin]
    var step: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var done: MutPointer[Atomic[UInt8], MutUntrackedOrigin]

    def __init__(
        out self,
        rw: MutPointer[AsyncRwLock, MutUntrackedOrigin],
        bcast: MutPointer[Broadcast[SendInt, 4], MutUntrackedOrigin],
        stop_src: MutPointer[StopSource, MutUntrackedOrigin],
        step: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
        done: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
    ):
        self.rw = rw
        self.bcast = bcast
        self.stop_src = stop_src
        self.step = step
        self.done = done


def _cross_shard_rw_bcast_waker(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_CrossShardRwBcastArgs]()
    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))

    # Step 1: write_unlock once waiter queued on AsyncRwLock.write()
    while a[].rw[].waiter_count() == 0:
        cpu_relax()
    a[].rw[].write_unlock()

    # Step 2: write_unlock once reader queued on AsyncRwLock.read()
    while a[].step[].load[ordering=Ordering.acquire]() < UInt8(2):
        cpu_relax()
    while a[].rw[].waiter_count() == 0:
        cpu_relax()
    a[].rw[].write_unlock()

    # Step 3: broadcast.send once waiter queued on BroadcastReceiver.recv()
    while a[].step[].load[ordering=Ordering.acquire]() < UInt8(3):
        cpu_relax()
    while a[].bcast[].waiter_count() == 0:
        cpu_relax()
    _ = a[].bcast[].send(SendInt(9001))

    # Step 4: cross-thread StopSource.request_stop on parked BroadcastReceiver.recv()
    while a[].step[].load[ordering=Ordering.acquire]() < UInt8(4):
        cpu_relax()
    while a[].bcast[].waiter_count() == 0:
        cpu_relax()
    _ = a[].stop_src[].request_stop(wh)

    a[].done[].store[ordering=Ordering.release](UInt8(1))
    _ = now_ns
    return arg


struct _RwMtStressArgs:
    var rw: MutPointer[AsyncRwLock, MutUntrackedOrigin]
    var shared_a: MutPointer[Int, MutUntrackedOrigin]
    var shared_b: MutPointer[Int, MutUntrackedOrigin]
    var go: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var is_writer: Bool
    var iters: Int

    def __init__(
        out self,
        rw: MutPointer[AsyncRwLock, MutUntrackedOrigin],
        shared_a: MutPointer[Int, MutUntrackedOrigin],
        shared_b: MutPointer[Int, MutUntrackedOrigin],
        go: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
        is_writer: Bool,
        iters: Int,
    ):
        self.rw = rw
        self.shared_a = shared_a
        self.shared_b = shared_b
        self.go = go
        self.is_writer = is_writer
        self.iters = iters


def _rw_mt_stress_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_RwMtStressArgs]()
    while a[].go[].load[ordering=Ordering.acquire]() == UInt8(0):
        cpu_relax()
    for _ in range(a[].iters):
        if a[].is_writer:
            while True:
                if case .some(var wg) = a[].rw[].try_write():
                    a[].shared_a[] += 1
                    a[].shared_b[] += 1
                    wg^.unlock()
                    break
                cpu_relax()
        else:
            while True:
                if case .some(var rg) = a[].rw[].try_read():
                    if a[].shared_a[] != a[].shared_b[]:
                        abort("AsyncRwLock torn read observed!")
                    rg^.unlock()
                    break
                cpu_relax()
    return arg


struct _BcastMtProdArgs:
    var bcast: MutPointer[Broadcast[SendInt, 16], MutUntrackedOrigin]
    var go: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var count: Int

    def __init__(
        out self,
        bcast: MutPointer[Broadcast[SendInt, 16], MutUntrackedOrigin],
        go: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
        count: Int,
    ):
        self.bcast = bcast
        self.go = go
        self.count = count


def _bcast_mt_prod_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_BcastMtProdArgs]()
    while a[].go[].load[ordering=Ordering.acquire]() == UInt8(0):
        cpu_relax()
    for i in range(a[].count):
        _ = a[].bcast[].send(SendInt(i))
    a[].bcast[].close()
    return arg


struct _BcastMtConsArgs:
    var rx: BroadcastReceiver[SendInt, 16]
    var go: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var last_val: Int
    var lagged_events: Int
    var recv_count: Int

    def __init__(
        out self,
        var rx: BroadcastReceiver[SendInt, 16],
        go: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
    ):
        self.rx = rx^
        self.go = go
        self.last_val = -1
        self.lagged_events = 0
        self.recv_count = 0


def _bcast_mt_cons_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_BcastMtConsArgs]()
    while a[].go[].load[ordering=Ordering.acquire]() == UInt8(0):
        cpu_relax()
    while True:
        if case .some(res) = a[].rx.try_recv():
            if res.is_closed():
                break
            if res.is_lagged():
                a[].lagged_events += 1
            else:
                var v = res.copy().take_value().value
                if v <= a[].last_val:
                    abort("Broadcast out-of-order value observed!")
                a[].last_val = v
                a[].recv_count += 1
        else:
            cpu_relax()
    return arg


def test_sync_prim_rwlock_broadcast_cross_shard_and_fibers() raises:
    # 1. Cross-thread ShardWaker wakeups into CoreShard.block_on + with_timeout
    var shard = CoreShard()
    var waker = shard.waker()
    var rw = AsyncRwLock()
    var bcast = Broadcast[SendInt, 4]()
    var rx = bcast.subscribe()
    var stop_src = StopSource()
    var step = Atomic[UInt8](UInt8(1))
    var done = Atomic[UInt8](UInt8(0))

    assert_true(rw.try_write_raw())
    var args = _CrossShardRwBcastArgs(
        Pointer(to=rw).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=bcast).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=stop_src).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=step).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=done).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var th = Thread.spawn(
        _cross_shard_rw_bcast_waker,
        Pointer(to=args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )

    # Step 1: write lock woken by foreign thread
    var wg = shard.block_on(rw.write().with_waker(waker))
    assert_true(rw.is_write_locked())
    wg^.forget()
    step.store[ordering=Ordering.release](UInt8(2))

    # Step 2: read lock woken by foreign thread
    var rg = shard.block_on(rw.read().with_waker(waker))
    assert_equal(rw.reader_count(), 1)
    rg^.unlock()
    assert_false(rw.is_locked())

    # Step 3: broadcast recv woken by foreign thread
    step.store[ordering=Ordering.release](UInt8(3))
    var bres = shard.block_on(rx.recv().with_waker(waker))
    assert_true(bres.is_value())
    assert_equal(bres^.take_value().value, 9001)

    # Step 4: cross-thread StopToken cancel on parked BroadcastReceiver.recv()
    step.store[ordering=Ordering.release](UInt8(4))
    var b_stopped = False
    try:
        _ = shard.block_on(
            rx.recv().with_waker(waker) | with_stop_token(stop_src.token())
        )
    except err:
        assert_true(String(err).find("STOPPED") != -1)
        b_stopped = True
    assert_true(b_stopped)

    _ = th.join()
    assert_equal(done.load[ordering=Ordering.acquire](), UInt8(1))
    _pin_stack(args)

    # 2. with_timeout on contended AsyncRwLock and idle BroadcastReceiver
    var sim_shard = CoreShard[SimProactor](
        shard_id=UInt16(0), config=ProactorConfig(seed=UInt64(99))
    )
    assert_true(rw.try_write_raw())
    var rw_timed_out = False
    try:
        _ = sim_shard.block_on(rw.write() | with_timeout(Duration.ms(3)))
    except:
        rw_timed_out = True
    assert_true(rw_timed_out)
    assert_equal(rw.waiter_count(), 0)
    rw.write_unlock()

    var bcast_timed_out = False
    try:
        _ = sim_shard.block_on(rx.recv() | with_timeout(Duration.ms(3)))
    except:
        bcast_timed_out = True
    assert_true(bcast_timed_out)
    assert_equal(bcast.waiter_count(), 0)

    # 3. Multi-fiber FiberIo.async_op & async_op_stoppable for RwLock & Broadcast
    var exec = FiberExecutor(sim_shard)

    def _fiber_rw_bcast_suite(mut io: FiberIo[SimProactor]) raises -> Int:
        var frw = AsyncRwLock()
        var flrw = LocalRwLock()
        var fb = Broadcast[Int, 4]()
        var flb = LocalBroadcast[Int, 4]()
        var frx1 = fb.subscribe()
        var frx2 = fb.subscribe()
        var lrx1 = flb.subscribe()

        var frw_p = Pointer(to=frw).unsafe_origin_cast[MutUntrackedOrigin]()
        var flrw_p = Pointer(to=flrw).unsafe_origin_cast[MutUntrackedOrigin]()
        var fb_p = Pointer(to=fb).unsafe_origin_cast[MutUntrackedOrigin]()
        var flb_p = Pointer(to=flb).unsafe_origin_cast[MutUntrackedOrigin]()
        var frx1_p = Pointer(to=frx1).unsafe_origin_cast[MutUntrackedOrigin]()
        var frx2_p = Pointer(to=frx2).unsafe_origin_cast[MutUntrackedOrigin]()
        var lrx1_p = Pointer(to=lrx1).unsafe_origin_cast[MutUntrackedOrigin]()

        var shared_val = 0
        var active_readers = 0
        var max_concurrent_readers = 0
        var sum_sub1 = 0
        var sum_sub2 = 0
        var sum_lsub = 0

        var sv_p = Pointer(to=shared_val).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var ar_p = Pointer(to=active_readers).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var mcr_p = Pointer(to=max_concurrent_readers).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var s1_p = Pointer(to=sum_sub1).unsafe_origin_cast[MutUntrackedOrigin]()
        var s2_p = Pointer(to=sum_sub2).unsafe_origin_cast[MutUntrackedOrigin]()
        var sl_p = Pointer(to=sum_lsub).unsafe_origin_cast[MutUntrackedOrigin]()

        var grp = IoGroup.for_io(io)

        def _reader_fiber1(
            mut fio: FiberIo[SimProactor],
        ) raises {var frw_p, var flrw_p, var ar_p, var mcr_p, var sv_p}:
            for _ in range(5):
                var g = fio.async_op(frw_p[].read())
                ar_p[] += 1
                if ar_p[] > mcr_p[]:
                    mcr_p[] = ar_p[]
                _ = sv_p[]
                fio.yield_now()
                ar_p[] -= 1
                g^.unlock()

                var lg = fio.async_op(flrw_p[].read())
                lg^.unlock()

        def _reader_fiber2(
            mut fio: FiberIo[SimProactor],
        ) raises {var frw_p, var flrw_p, var ar_p, var mcr_p, var sv_p}:
            for _ in range(5):
                var g = fio.async_op(frw_p[].read())
                ar_p[] += 1
                if ar_p[] > mcr_p[]:
                    mcr_p[] = ar_p[]
                _ = sv_p[]
                fio.yield_now()
                ar_p[] -= 1
                g^.unlock()

                var lg = fio.async_op(flrw_p[].read())
                lg^.unlock()

        def _writer_fiber(
            mut fio: FiberIo[SimProactor],
        ) raises {var frw_p, var flrw_p, var ar_p, var sv_p}:
            for _ in range(4):
                var g = fio.async_op(frw_p[].write())
                assert_equal(ar_p[], 0)
                sv_p[] += 10
                fio.yield_now()
                assert_equal(ar_p[], 0)
                g^.unlock()

                var lg = fio.async_op(flrw_p[].write())
                lg^.unlock()

        def _bcast_pub(
            mut fio: FiberIo[SimProactor],
        ) raises {var fb_p, var flb_p}:
            for i in range(1, 9):
                _ = fb_p[].send(i)
                _ = flb_p[].send(i * 10)
                fio.yield_now()
            fb_p[].close()
            flb_p[].close()

        def _bcast_sub1(
            mut fio: FiberIo[SimProactor],
        ) raises {var frx1_p, var s1_p}:
            while True:
                var res = fio.async_op(frx1_p[].recv())
                if res.is_closed():
                    break
                if res.is_value():
                    s1_p[] += res^.take_value()

        def _bcast_sub2(
            mut fio: FiberIo[SimProactor],
        ) raises {var frx2_p, var s2_p}:
            while True:
                var res = fio.async_op(frx2_p[].recv())
                if res.is_closed():
                    break
                if res.is_value():
                    s2_p[] += res^.take_value()

        def _lbcast_sub(
            mut fio: FiberIo[SimProactor],
        ) raises {var lrx1_p, var sl_p}:
            while True:
                var res = fio.async_op(lrx1_p[].recv())
                if res.is_closed():
                    break
                if res.is_value():
                    sl_p[] += res^.take_value()

        grp.spawn(io, _reader_fiber1)
        grp.spawn(io, _reader_fiber2)
        grp.spawn(io, _writer_fiber)
        grp.spawn(io, _bcast_sub1)
        grp.spawn(io, _bcast_sub2)
        grp.spawn(io, _lbcast_sub)
        grp.spawn(io, _bcast_pub)
        grp^.wait_all_raising(io)

        assert_equal(shared_val, 40)
        assert_true(max_concurrent_readers >= 2)
        assert_equal(sum_sub1, 36)
        assert_equal(sum_sub2, 36)
        assert_equal(sum_lsub, 360)

        # Verify async_op_stoppable cancels parked AsyncRwLock.write()
        assert_true(frw.try_write_raw())
        var f_stop = StopSource()
        var f_stop_p = Pointer(to=f_stop).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _rw_canceler(
            mut fio: FiberIo[SimProactor],
        ) raises {var f_stop_p, var frw_p}:
            while frw_p[].waiter_count() == 0:
                fio.yield_now()
            _ = f_stop_p[].request_stop(fio.worker())

        var grp2 = IoGroup.for_io(io)
        grp2.spawn(io, _rw_canceler)
        var rw_stopped = False
        try:
            _ = io.async_op_stoppable(frw.write(), f_stop.token())
        except err:
            if err == IoError.STOPPED:
                rw_stopped = True
            else:
                raise err
        grp2^.wait_all_raising(io)
        assert_true(rw_stopped)
        frw.write_unlock()
        assert_false(frw.is_locked())

        _pin_stack(active_readers)
        _ = f_stop
        _ = lrx1
        _ = frx2
        _ = frx1
        _ = flb
        _ = fb
        _ = flrw
        _ = frw
        return shared_val + sum_sub1 + sum_sub2 + sum_lsub

    var total_res = exec.run_fiber(_fiber_rw_bcast_suite)
    assert_equal(total_res, 40 + 36 + 36 + 360)
    _ = exec^
    _ = sim_shard^
    _ = stop_src
    _ = rx
    _ = bcast
    _ = rw
    _ = shard^


def test_sync_prim_rwlock_broadcast_multithread_tsan() raises:
    # 1. Multi-threaded AsyncRwLock stress (2 writers + 2 readers, invariant: shared_a == shared_b)
    var rw = AsyncRwLock()
    var shared_a = 0
    var shared_b = 0
    var go = Atomic[UInt8](UInt8(0))

    var rw_p = Pointer(to=rw).unsafe_origin_cast[MutUntrackedOrigin]()
    var a_p = Pointer(to=shared_a).unsafe_origin_cast[MutUntrackedOrigin]()
    var b_p = Pointer(to=shared_b).unsafe_origin_cast[MutUntrackedOrigin]()
    var go_p = Pointer(to=go).unsafe_origin_cast[MutUntrackedOrigin]()

    var w1_args = _RwMtStressArgs(rw_p, a_p, b_p, go_p, True, 2000)
    var w2_args = _RwMtStressArgs(rw_p, a_p, b_p, go_p, True, 2000)
    var r1_args = _RwMtStressArgs(rw_p, a_p, b_p, go_p, False, 4000)
    var r2_args = _RwMtStressArgs(rw_p, a_p, b_p, go_p, False, 4000)

    var t_w1 = Thread.spawn(
        _rw_mt_stress_entry,
        Pointer(to=w1_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var t_w2 = Thread.spawn(
        _rw_mt_stress_entry,
        Pointer(to=w2_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var t_r1 = Thread.spawn(
        _rw_mt_stress_entry,
        Pointer(to=r1_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var t_r2 = Thread.spawn(
        _rw_mt_stress_entry,
        Pointer(to=r2_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go.store[ordering=Ordering.release](UInt8(1))
    _ = t_w1.join()
    _ = t_w2.join()
    _ = t_r1.join()
    _ = t_r2.join()
    assert_equal(shared_a, 4000)
    assert_equal(shared_b, 4000)
    _pin_stack(w1_args)
    _pin_stack(w2_args)
    _pin_stack(r1_args)
    _pin_stack(r2_args)

    # 2. Multi-threaded Broadcast 1->2 stress (with ring wraparound & lag recovery)
    var bcast = Broadcast[SendInt, 16]()
    var b_go = Atomic[UInt8](UInt8(0))
    var b_go_p = Pointer(to=b_go).unsafe_origin_cast[MutUntrackedOrigin]()
    var prod_args = _BcastMtProdArgs(
        Pointer(to=bcast).unsafe_origin_cast[MutUntrackedOrigin](),
        b_go_p,
        5000,
    )
    var c1_args = _BcastMtConsArgs(bcast.subscribe(), b_go_p)
    var c2_args = _BcastMtConsArgs(bcast.subscribe(), b_go_p)

    var t_prod = Thread.spawn(
        _bcast_mt_prod_entry,
        Pointer(to=prod_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var t_c1 = Thread.spawn(
        _bcast_mt_cons_entry,
        Pointer(to=c1_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var t_c2 = Thread.spawn(
        _bcast_mt_cons_entry,
        Pointer(to=c2_args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    b_go.store[ordering=Ordering.release](UInt8(1))
    _ = t_prod.join()
    _ = t_c1.join()
    _ = t_c2.join()
    assert_true(c1_args.recv_count > 0)
    assert_true(c2_args.recv_count > 0)
    assert_equal(c1_args.last_val, 4999)
    assert_equal(c2_args.last_val, 4999)
    _pin_stack(prod_args)
    _pin_stack(c1_args)
    _pin_stack(c2_args)
    _ = bcast
    _ = rw


struct _P01SyncStopArgs:
    var src_ptr: MutPointer[StopSource, MutUntrackedOrigin]
    var go_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]

    def __init__(
        out self,
        src_ptr: MutPointer[StopSource, MutUntrackedOrigin],
        go_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
    ):
        self.src_ptr = src_ptr
        self.go_flag = go_flag


def _p01_sync_foreign_stop_thread(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_P01SyncStopArgs]()
    var foreign_shard = CoreShard(shard_id=UInt16(1))
    var foreign_wh = foreign_shard.worker_handle()
    while a[].go_flag[].load[ordering=Ordering.acquire]() == 0:
        cpu_relax()
    sleep(0.003)
    _ = a[].src_ptr[].request_stop(foreign_wh)
    _ = foreign_shard^
    return arg


def _run_foreign_stop_expect_stopped[
    S: ComposableSender & Deinitable
](
    mut shard: CoreShard[DefaultProactor], var sender: S
) raises where conforms_to(S.Value, Deinitable):
    var src = StopSource()
    var go = Atomic[UInt8](0)
    var args = _P01SyncStopArgs(
        Pointer(to=src).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=go).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var th = Thread.spawn(
        _p01_sync_foreign_stop_thread,
        Pointer(to=args)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go.store[ordering=Ordering.release](UInt8(1))
    var got_stopped = False
    try:
        var v = shard.block_on(sender^ | with_stop_token(src.token()))
        _ = rebind_var[downcast[S.Value, Deinitable]](v^)
    except err:
        assert_true("STOPPED" in String(err))
        got_stopped = True
    _ = th.join()
    assert_true(got_stopped)
    _pin_stack(args)
    _pin_stack(go)
    _pin_stack(src)


def test_p0_1_cross_thread_stop_all_sync_primitives_without_waker() raises:
    """P0-1 regression: cross-thread `StopSource.request_stop(foreign_shard_wh)`
    safely marshals back to the owning `CoreShard` across ALL 8 cross-shard
    primitives (even WITHOUT `.with_waker(...)`) AND all 8 `Local*` primitives,
    never completing on a foreign worker or racing on unlocked waiter lists.
    """
    var shard = CoreShard(shard_id=UInt16(0))

    # 1. Cross-shard primitives WITHOUT explicit `.with_waker(...)`:
    var sem = AsyncSemaphore(0)
    _run_foreign_stop_expect_stopped(shard, sem.acquire(1))
    assert_equal(sem.waiter_count(), 0)

    var mtx = AsyncMutex()
    assert_true(mtx.try_lock())
    _run_foreign_stop_expect_stopped(shard, mtx.lock())
    mtx.unlock()
    assert_false(mtx.is_locked())
    assert_true(mtx.try_lock())
    mtx.unlock()

    var ntf = Notify()
    _run_foreign_stop_expect_stopped(shard, ntf.notified())
    assert_equal(ntf.waiter_count(), 0)

    var wch = Watch[SendInt](SendInt(10))
    _run_foreign_stop_expect_stopped(shard, wch.changed(UInt64(0)))
    assert_true(wch.send(SendInt(20)))
    assert_equal(wch.version(), UInt64(1))

    var ch = BoundedChannel[SendInt](1)
    _run_foreign_stop_expect_stopped(shard, ch.recv())
    assert_true(ch.try_send(SendInt(1)))
    _run_foreign_stop_expect_stopped(shard, ch.send(SendInt(2)))
    assert_equal(ch.try_recv().or_else(SendInt(-1)), SendInt(1))

    var rw = AsyncRwLock()
    assert_true(rw.try_write_raw())
    _run_foreign_stop_expect_stopped(shard, rw.write())
    _run_foreign_stop_expect_stopped(shard, rw.read())
    assert_equal(rw.waiter_count(), 0)
    rw.write_unlock()

    var bcast = Broadcast[SendInt, 4]()
    var brx = bcast.subscribe()
    _run_foreign_stop_expect_stopped(shard, brx.recv())
    assert_equal(bcast.waiter_count(), 0)

    # 2. Shard-local `Local*` primitives cancelled by cross-thread StopSource:
    var lsem = LocalSemaphore(0)
    _run_foreign_stop_expect_stopped(shard, lsem.acquire(1))
    assert_equal(lsem.waiter_count(), 0)

    var lmtx = LocalMutex()
    assert_true(lmtx.try_lock())
    _run_foreign_stop_expect_stopped(shard, lmtx.lock())
    lmtx.unlock()
    assert_false(lmtx.is_locked())
    assert_true(lmtx.try_lock())
    lmtx.unlock()

    var lntf = LocalNotify()
    _run_foreign_stop_expect_stopped(shard, lntf.notified())
    assert_equal(lntf.waiter_count(), 0)

    var lwch = LocalWatch[Int](42)
    _run_foreign_stop_expect_stopped(shard, lwch.changed(UInt64(0)))
    assert_true(lwch.send(99))
    assert_equal(lwch.version(), UInt64(1))

    var lch = LocalBoundedChannel[Int](1)
    _run_foreign_stop_expect_stopped(shard, lch.recv())
    assert_true(lch.try_send(11))
    _run_foreign_stop_expect_stopped(shard, lch.send(22))
    assert_equal(lch.try_recv().or_else(-1), 11)

    var lrw = LocalRwLock()
    assert_true(lrw.try_write_raw())
    _run_foreign_stop_expect_stopped(shard, lrw.write())
    _run_foreign_stop_expect_stopped(shard, lrw.read())
    assert_equal(lrw.waiter_count(), 0)
    lrw.write_unlock()

    var lbcast = LocalBroadcast[Int, 4]()
    var lbrx = lbcast.subscribe()
    _run_foreign_stop_expect_stopped(shard, lbrx.recv())
    assert_equal(lbcast.waiter_count(), 0)

    _ = lbcast
    _ = lrw
    _ = lch
    _ = lwch
    _ = lntf
    _ = lmtx
    _ = lsem
    _ = bcast
    _ = rw
    _ = ch
    _ = wch
    _ = ntf
    _ = mtx
    _ = sem
    _ = shard^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
