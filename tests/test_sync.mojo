from std.atomic import Atomic, Ordering
from std.collections import Array
from std.memory import Layout, alloc, dealloc
from std.sys.info import size_of, align_of
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from perno.core.traits import (
    Send,
    SendBytes,
    SendInt,
    SendScalar,
    SendString,
)
from perno.core.waker import DoorbellHandle, PARK_PARKED
from perno.mem.slab import SlabAllocator
from perno.sync.channels import (
    CoreMpscChannel,
    CoreSpscChannel,
    OneshotChannel,
    oneshot_channel,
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


struct _SpscStrProdArgs:
    var ring: MutPointer[RigtorpSpsc[String, 16], MutUntrackedOrigin]
    var total: Int

    def __init__(
        out self,
        ring: MutPointer[RigtorpSpsc[String, 16], MutUntrackedOrigin],
        total: Int,
    ):
        self.ring = ring
        self.total = total


def _spsc_str_prod_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_SpscStrProdArgs]()
    var batch = List[String]()
    var sent = 0
    while sent < a[].total:
        batch.clear()
        var chunk = 7 if (a[].total - sent) >= 7 else (a[].total - sent)
        for k in range(chunk):
            batch.append(String("perno_r2_spsc_payload_") + String(sent + k))
        var pushed = a[].ring[].try_push_batch(batch.unsafe_ptr(), chunk)
        if pushed == 0:
            cpu_relax()
        sent += pushed
    return arg


def test_spsc_len_u64_wraparound_and_unrolled_batch_r2_edge_18_perf_06() raises:
    """R2-EDGE-18 + R2-PERF-06 regression: wraparound-safe `RigtorpSpsc.len()`
    across `UInt64.max` and 4x-unrolled bitmasked batch push/pop integrity for
    both trivial (`UInt64`) and non-trivial (`String`) types."""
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

    # 3. 2-thread non-trivial String batch stress across wraparound
    comptime STR_TOTAL = 2000
    var sring_alloc = alloc(Layout[RigtorpSpsc[String, 16]](length=1))
    var sring_ptr = sring_alloc.unsafe_ptr().unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    sring_ptr.unsafe_write(RigtorpSpsc[String, 16]())
    try:
        var sargs = _SpscStrProdArgs(sring_ptr, STR_TOTAL)
        var th = Thread.spawn(
            _spsc_str_prod_entry,
            Pointer(to=sargs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var rbuf = List[String]()
        for _ in range(5):
            rbuf.append(String(""))
        var recvd = 0
        while recvd < STR_TOTAL:
            var got = sring_ptr[].try_pop_batch(rbuf.unsafe_ptr(), 5)
            if got == 0:
                cpu_relax()
                continue
            for k in range(got):
                assert_equal(
                    rbuf[k],
                    String("perno_r2_spsc_payload_") + String(recvd + k),
                )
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
