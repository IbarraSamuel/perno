from std.atomic import Atomic, Ordering
from std.collections import Array
from std.ffi import OwnedDLHandle
from std.memory import (
    Allocation,
    ImmPointer,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
    forget_deinit,
)
from std.sys import inlined_assembly
from std.sys.info import align_of, size_of
from std.time import sleep
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from perno.bytes import BufChain, Bytes, BytesMut
from perno.core.combinators import (
    IoSelect,
    Just,
    JustError,
    LetValue,
    PinnedSlot,
    SelectValue,
    SleepSender,
    Then,
    WhenAll,
    WithStopToken,
    WithTimeout,
    with_stop_token,
)
from perno.core.duration import Duration, verify_duration_abi
from perno.core.error import IoError, IoErrorContext
from perno.core.header import (
    CANCEL_TAG_BIT,
    IntrusiveOpHeader,
    IntrusiveOpQueue,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
    verify_header_abi,
)
from perno.core.linear import (
    BufLease,
    BufLeaseScope,
    InFlightOp,
    OwnedInFlightOp,
    ScopedInFlightOp,
)
from perno.core.stop import (
    OptionalStopSlot,
    StopCallbackNode,
    StopSource,
    StopToken,
    StopTokenProvider,
    TimeoutStopGuard,
)
from perno.core.timer import (
    Interval,
    IntervalTickOp,
    IntervalTickSender,
    MissedTickBehavior,
)
from perno.core.traits import (
    AsyncCancelSink,
    BufferRecycler,
    IoBuffer,
    IoBufferDomain,
    OperationState,
    Receiver,
    Send,
    Sender,
    Sync,
)
from perno.core.trampoline import (
    INLINE_DEPTH_LIMIT,
    dispatch_deferred,
    run_or_defer,
)
from perno.core.waker import (
    DoorbellHandle,
    ParkState,
    PARK_PARKED,
    PARK_RUNNING,
    PARK_WAKING,
    ShardWaker,
    SuspensionHook,
    TickPollHook,
    WaitNode,
)
from perno.io.traits import EagerIo, Io
from perno.mem.arena import CancelQuarantine
from perno.mem.wheel import TICK_NS, TimingWheel
from perno.proactor.traits import RingProfile
from perno.service import (
    IdentityLayer,
    Layer,
    Service,
    ServiceBuilder,
    map_error,
    map_request,
    map_response,
    observe,
    service_fn,
    stop_check,
    try_service_fn,
)
from perno.sched.worker import CoreShard
from perno.sync.mpsc import VyukovMpscNode, VyukovMpscQueue
from perno.sys.arch import cpu_relax
from perno.sys.linux_uring import IORING_CQE_F_MORE, IORING_CQE_F_NOTIF
from perno.sys.random import fill_random, random_u64
from perno.sys.socket import iovec
from perno.sys.thread import Thread
from support.alloc_spy_guard import assert_alloc_spy_required


# ===-----------------------------------------------------------------------===#
# Minimal local harness: Worker + LIFO/FIFO + TimingWheel + BufferRecycler
# ===-----------------------------------------------------------------------===#


struct _LocalWorkerEnv(not Movable):
    var lifo_slot: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var fifo_queue: IntrusiveOpQueue
    var wheel: TimingWheel
    var now_ns: UInt64
    var lifo_pushes: Int

    def __init__(out self, start_ns: UInt64 = 1_000_000):
        self.lifo_slot = None
        self.fifo_queue = IntrusiveOpQueue()
        self.wheel = TimingWheel(start_ns)
        self.now_ns = start_ns
        self.lifo_pushes = 0


def _env_push_lifo(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var env = shard.unsafe_bitcast[_LocalWorkerEnv]()
    env[].lifo_pushes += 1
    if case .some(prev) = env[].lifo_slot:
        env[].fifo_queue.push_back(prev)
    env[].lifo_slot = op


def _env_push_fifo(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var env = shard.unsafe_bitcast[_LocalWorkerEnv]()
    env[].fifo_queue.push_back(op)


def _env_schedule_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
    delay_ns: UInt64,
):
    var env = shard.unsafe_bitcast[_LocalWorkerEnv]()
    if case .some(hdr) = node[].header:
        env[].wheel.insert(node, hdr, delay_ns, env[].now_ns)


def _env_cancel_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
):
    var env = shard.unsafe_bitcast[_LocalWorkerEnv]()
    env[].wheel.cancel(node)


def _make_worker(mut env: _LocalWorkerEnv) -> WorkerHandle:
    return WorkerHandle(
        shard_ptr=Pointer(to=env)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
        now_ns_ptr=Pointer(to=env.now_ns).unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        shard_id=UInt16(0),
        inline_depth=UInt8(0),
        in_block_on=False,
        push_lifo_fn=_env_push_lifo,
        push_fifo_fn=_env_push_fifo,
        schedule_timer_fn=_env_schedule_timer,
        cancel_timer_fn=_env_cancel_timer,
    )


def _drain_worker(mut worker: WorkerHandle):
    guard case .some(sp) = worker.shard_ptr else:
        return
    var env = sp.unsafe_bitcast[_LocalWorkerEnv]()
    while True:
        if case .some(op) = env[].lifo_slot:
            var op_ptr = op
            env[].lifo_slot = None
            worker.inline_depth = UInt8(0)
            dispatch_deferred(worker, op_ptr)
            continue
        if case .some(op) = env[].fifo_queue.pop_front():
            worker.inline_depth = UInt8(0)
            dispatch_deferred(worker, op)
            continue
        break


# ===-----------------------------------------------------------------------===#
# Test Receivers & Senders
# ===-----------------------------------------------------------------------===#


struct _IntCounter(Movable):
    var value: Int
    var err_code: Int32
    var stopped: Bool

    def __init__(out self):
        self.value = -1
        self.err_code = 0
        self.stopped = False


struct _IntReceiver(Receiver):
    var out_ptr: MutPointer[_IntCounter, MutUntrackedOrigin]

    def __init__(
        out self, out_ptr: MutPointer[_IntCounter, MutUntrackedOrigin]
    ):
        self.out_ptr = out_ptr

    def set_value[
        V: Movable
    ](deinit self, mut worker: WorkerHandle, var value: V):
        var out_v = (
            Pointer(to=value).unsafe_bitcast[Int]().unsafe_take_pointee()
        )
        forget_deinit(value^)
        self.out_ptr[].value = out_v

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var e = rebind[IoError](err)
        self.out_ptr[].err_code = e.code

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.out_ptr[].stopped = True


struct _SelectIntReceiver(Receiver):
    var out_ptr: MutPointer[_IntCounter, MutUntrackedOrigin]

    def __init__(
        out self, out_ptr: MutPointer[_IntCounter, MutUntrackedOrigin]
    ):
        self.out_ptr = out_ptr

    def set_value[
        V: Movable
    ](deinit self, mut worker: WorkerHandle, var value: V):
        var sv = (
            Pointer(to=value)
            .unsafe_bitcast[SelectValue[Int, Int]]()
            .unsafe_take_pointee()
        )
        forget_deinit(value^)
        if sv.is_first():
            self.out_ptr[].value = sv^.take_first()
        else:
            self.out_ptr[].value = sv^.take_second()

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var e = rebind[IoError](err)
        self.out_ptr[].err_code = e.code

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.out_ptr[].stopped = True


struct _MockRecycler(BufferRecycler):
    var recycled_count: Int
    var last_bgid: UInt16
    var last_bid: UInt16

    def __init__(out self):
        self.recycled_count = 0
        self.last_bgid = 0
        self.last_bid = 0

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self.recycled_count += 1
        self.last_bgid = bgid
        self.last_bid = bid


struct _LeaseConsumerReceiver(Receiver):
    var recycler: MutPointer[_MockRecycler, MutUntrackedOrigin]
    var observed_len: MutPointer[Int, MutUntrackedOrigin]

    def __init__(
        out self,
        recycler: MutPointer[_MockRecycler, MutUntrackedOrigin],
        observed_len: MutPointer[Int, MutUntrackedOrigin],
    ):
        self.recycler = recycler
        self.observed_len = observed_len

    def set_value[
        V: Movable
    ](deinit self, mut worker: WorkerHandle, var value: V):
        var lease = (
            Pointer(to=value).unsafe_bitcast[BufLease]().unsafe_take_pointee()
        )
        forget_deinit(value^)
        self.observed_len[] = lease.len
        lease^.release(self.recycler[])

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        _ = err^

    def set_stopped(deinit self, mut worker: WorkerHandle):
        pass


# Non-movable child OpState sender for LetValue test
struct _PinnedChildOpState[R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var receiver: MaybeUninit[Self.R]
    var has_recv: Bool
    var payload: Int

    def __init__(out self, var receiver: Self.R, payload: Int):
        self.header = IntrusiveOpHeader()
        self.receiver = MaybeUninit[Self.R](receiver^)
        self.has_recv = True
        self.payload = payload

    def __deinit__(deinit self):
        if self.has_recv:
            self.receiver.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.receiver^)

    def start(mut self, mut worker: WorkerHandle):
        self.header.state = OpStateCode.SUBMITTED
        self.header.res = Int32(self.payload)
        self.header.complete_fn = Self._on_complete
        var self_hdr = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        worker.push_lifo(self_hdr)

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].receiver.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, Int(res) + 100)


struct _PinnedChildSender(Sender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _PinnedChildOpState[R]

    var base: Int

    def __init__(out self, base: Int):
        self.base = base

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](receiver^, self.base)


# Deferred controllable sender for WhenAll / IoSelect / WithTimeout tests
struct _ManualOpControl(Movable):
    var op_ptr: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var finished: Bool

    def __init__(out self):
        self.op_ptr = None
        self.finished = False


struct _ManualOpState[R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var receiver: MaybeUninit[Self.R]
    var has_recv: Bool
    var ctrl: MutPointer[_ManualOpControl, MutUntrackedOrigin]
    var result_val: Int

    def __init__(
        out self,
        var receiver: Self.R,
        ctrl: MutPointer[_ManualOpControl, MutUntrackedOrigin],
        result_val: Int,
    ):
        self.header = IntrusiveOpHeader()
        self.receiver = MaybeUninit[Self.R](receiver^)
        self.has_recv = True
        self.ctrl = ctrl
        self.result_val = result_val

    def __deinit__(deinit self):
        if self.has_recv:
            self.receiver.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.receiver^)

    def start(mut self, mut worker: WorkerHandle):
        self.header.state = OpStateCode.SUBMITTED
        self.header.complete_fn = Self._on_complete
        self.ctrl[].op_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    @staticmethod
    def _on_complete(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        self_ptr[].ctrl[].finished = True
        self_ptr[].header.state = OpStateCode.DONE
        if self_ptr[].has_recv:
            self_ptr[].has_recv = False
            var r = self_ptr[].receiver.unsafe_ptr().unsafe_take_pointee()
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, self_ptr[].result_val)


struct _PairSumReceiver(Receiver):
    var out_ptr: MutPointer[Int, MutUntrackedOrigin]

    def __init__(out self, out_ptr: MutPointer[Int, MutUntrackedOrigin]):
        self.out_ptr = out_ptr

    def set_value[
        V: Movable
    ](deinit self, mut worker: WorkerHandle, var value: V):
        var tup = (
            Pointer(to=value)
            .unsafe_bitcast[Tuple[Int, Int]]()
            .unsafe_take_pointee()
        )
        forget_deinit(value^)
        self.out_ptr[] = tup[0] + tup[1]

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        _ = err^

    def set_stopped(deinit self, mut worker: WorkerHandle):
        pass


struct _ManualSender(Sender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _ManualOpState[R]

    var ctrl: MutPointer[_ManualOpControl, MutUntrackedOrigin]
    var result_val: Int

    def __init__(
        out self,
        ctrl: MutPointer[_ManualOpControl, MutUntrackedOrigin],
        result_val: Int,
    ):
        self.ctrl = ctrl
        self.result_val = result_val

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](receiver^, self.ctrl, self.result_val)


struct _MockIoBuffer(IoBuffer):
    var ptr_val: MutPointer[UInt8, MutUntrackedOrigin]
    var length: Int
    var domain: IoBufferDomain
    var reg_idx: Int32

    def __init__(
        out self,
        ptr_val: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        domain: IoBufferDomain = IoBufferDomain.HOST,
        reg_idx: Int32 = Int32(-1),
    ):
        self.ptr_val = ptr_val
        self.length = length
        self.domain = domain
        self.reg_idx = reg_idx

    def io_ptr(mut self) -> MutPointer[UInt8, MutUntrackedOrigin]:
        return self.ptr_val

    def io_len(self) -> Int:
        return self.length

    def io_domain_kind(self) -> IoBufferDomain:
        return self.domain

    def io_reg_index(self) -> Int32:
        return self.reg_idx


# ===-----------------------------------------------------------------------===#
# Tests
# ===-----------------------------------------------------------------------===#


def test_header_and_error_abi() raises:
    verify_header_abi()
    assert_equal(size_of[IntrusiveOpHeader](), 32)
    assert_equal(align_of[IntrusiveOpHeader](), 8)
    assert_equal(CANCEL_TAG_BIT, UInt64(1))

    # Verify ABI overlay between IntrusiveOpHeader and VyukovMpscNode at offset 0
    var hdr = IntrusiveOpHeader()
    var hdr_ptr = Pointer(to=hdr).unsafe_origin_cast[MutUntrackedOrigin]()
    var mpsc_node = hdr.as_mpsc_node_ptr()
    assert_equal(UInt(Int(hdr_ptr)), UInt(Int(mpsc_node)))
    assert_equal(mpsc_node[].next.load[ordering=Ordering.relaxed](), UInt(0))

    assert_equal(size_of[OpKind](), 1)
    assert_equal(size_of[OpStateCode](), 1)
    assert_equal(size_of[IoBufferDomain](), 1)
    assert_equal(OpStateCode.INIT.raw_value(), UInt8(0))
    assert_equal(OpStateCode.SUBMITTED.raw_value(), UInt8(1))
    assert_equal(OpStateCode.CANCEL_PENDING.raw_value(), UInt8(2))
    assert_equal(OpStateCode.DONE.raw_value(), UInt8(3))
    assert_equal(OpStateCode.WAIT_NOTIF.raw_value(), UInt8(4))
    assert_equal(OpStateCode.DRAINING.raw_value(), UInt8(5))
    assert_equal(String(OpStateCode.DONE), "OpStateCode.DONE")
    assert_equal(String(OpKind.RECV), "OpKind.RECV")

    assert_true(IoError.AGAIN.is_would_block())
    assert_false(IoError.OK.is_would_block())
    assert_equal(IoError.from_errno(Int32(0)), IoError.OK)


def test_just_just_error_then_let_value_and_linear_buf_lease() raises:
    var env = _LocalWorkerEnv()
    var worker = _make_worker(env)

    # Just + Then
    def _double(var x: Int) -> Int:
        return x * 2

    var res1 = _IntCounter()
    var s1 = Then(Just(Int(21)), _double)
    var op1 = s1^.connect(
        _IntReceiver(Pointer(to=res1).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op1.start(worker)
    _drain_worker(worker)
    _ = op1
    assert_equal(res1.value, 42)
    assert_equal(res1.err_code, Int32(0))

    # JustError
    var res2 = _IntCounter()
    var s2 = JustError[IoError, Int](IoError.NO_BUFS)
    var op2 = s2^.connect(
        _IntReceiver(Pointer(to=res2).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op2.start(worker)
    _drain_worker(worker)
    _ = op2
    assert_equal(res2.err_code, IoError.NO_BUFS.code)

    # LetValue with not-Movable child OpState
    def _make_pinned(var x: Int) -> _PinnedChildSender:
        return _PinnedChildSender(x * 2)

    var res3 = _IntCounter()
    var s3 = LetValue(Just(Int(15)), _make_pinned)
    var op3 = s3^.connect(
        _IntReceiver(Pointer(to=res3).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op3.start(worker)
    _drain_worker(worker)
    _ = op3
    assert_equal(res3.value, 130)

    # Linear BufLease flow through Just -> Then -> Receiver
    var buf_byte = UInt8(0x7F)
    var recycler = _MockRecycler()
    var observed_len = 0
    var lease = BufLease(
        UInt16(2),
        UInt16(9),
        Pointer(to=buf_byte).unsafe_origin_cast[MutUntrackedOrigin](),
        64,
        UInt32(0),
    )

    def _pass_lease(var l: BufLease) -> BufLease:
        return l^

    var s_lease = Then(Just(lease^), _pass_lease)
    var op_lease = s_lease^.connect(
        _LeaseConsumerReceiver(
            Pointer(to=recycler).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=observed_len).unsafe_origin_cast[MutUntrackedOrigin](),
        )
    )
    op_lease.start(worker)
    _drain_worker(worker)
    _ = op_lease
    _ = buf_byte
    assert_equal(observed_len, 64)
    assert_equal(recycler.recycled_count, 1)
    assert_equal(recycler.last_bgid, UInt16(2))
    assert_equal(recycler.last_bid, UInt16(9))
    _ = env


def test_when_all_io_select_and_with_timeout() raises:
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)

    # WhenAll: two asynchronous branches completing in reverse order
    var c1 = _ManualOpControl()
    var c2 = _ManualOpControl()
    var sum_out = 0

    var wa = WhenAll(
        _ManualSender(
            Pointer(to=c1).unsafe_origin_cast[MutUntrackedOrigin](), 10
        ),
        _ManualSender(
            Pointer(to=c2).unsafe_origin_cast[MutUntrackedOrigin](), 32
        ),
    )
    var op_wa = wa^.connect(
        _PairSumReceiver(
            Pointer(to=sum_out).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_wa.start(worker)
    assert_true(c1.op_ptr is not None and c2.op_ptr is not None)
    # Complete second branch first
    if case .some(p2) = c2.op_ptr:
        p2[].complete(worker, Int32(0), UInt32(0))
    assert_equal(sum_out, 0)
    if case .some(p1) = c1.op_ptr:
        p1[].complete(worker, Int32(0), UInt32(0))
    _ = op_wa
    _ = c1
    _ = c2
    assert_equal(sum_out, 42)

    # IoSelect: winner completes first -> enters non-blocking Draining until loser completes
    var sc1 = _ManualOpControl()
    var sc2 = _ManualOpControl()
    var sel_res = _IntCounter()
    var sel = IoSelect(
        _ManualSender(
            Pointer(to=sc1).unsafe_origin_cast[MutUntrackedOrigin](), 77
        ),
        _ManualSender(
            Pointer(to=sc2).unsafe_origin_cast[MutUntrackedOrigin](), 88
        ),
    )
    var op_sel = sel^.connect(
        _SelectIntReceiver(
            Pointer(to=sel_res).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_sel.start(worker)
    if case .some(sp1) = sc1.op_ptr:
        sp1[].complete(worker, Int32(0), UInt32(0))
    assert_true(op_sel._draining)
    assert_equal(sel_res.value, -1)
    if case .some(sp2) = sc2.op_ptr:
        sp2[].complete(worker, IoError.CANCELED.code, UInt32(0))
    _drain_worker(worker)
    assert_false(op_sel._draining)
    _ = op_sel
    _ = sc1
    _ = sc2
    assert_equal(sel_res.value, 77)

    # WithTimeout: Case A (completes before timeout)
    var tc1 = _ManualOpControl()
    var tr1 = _IntCounter()
    var wt1 = WithTimeout(
        _ManualSender(
            Pointer(to=tc1).unsafe_origin_cast[MutUntrackedOrigin](), 99
        ),
        TICK_NS * UInt64(10),
    )
    var op_wt1 = wt1^.connect(
        _IntReceiver(Pointer(to=tr1).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op_wt1.start(worker)
    if case .some(tp1) = tc1.op_ptr:
        tp1[].complete(worker, Int32(0), UInt32(0))
    _drain_worker(worker)
    _ = op_wt1
    _ = tc1
    assert_equal(tr1.value, 99)
    assert_true(env.wheel.next_deadline_ns(env.now_ns) is None)

    # WithTimeout: Case B (timer expires -> IoError.TIMED_OUT)
    var tc2 = _ManualOpControl()
    var tr2 = _IntCounter()
    var wt2 = WithTimeout(
        _ManualSender(
            Pointer(to=tc2).unsafe_origin_cast[MutUntrackedOrigin](), 123
        ),
        TICK_NS * UInt64(4),
    )
    var op_wt2 = wt2^.connect(
        _IntReceiver(Pointer(to=tr2).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op_wt2.start(worker)
    env.now_ns += TICK_NS * UInt64(6)
    _ = env.wheel.advance(env.now_ns, worker)
    if case .some(tp2) = tc2.op_ptr:
        if not tc2.finished:
            tp2[].complete(worker, IoError.CANCELED.code, UInt32(0))
    _drain_worker(worker)
    _ = op_wt2
    _ = tc2
    assert_equal(tr2.err_code, IoError.TIMED_OUT.code)
    _ = env


def test_stop_source_token_and_callbacks() raises:
    var env = _LocalWorkerEnv()
    var worker = _make_worker(env)

    var src = StopSource()
    var tok = src.token()
    assert_false(tok.stop_requested())

    var hits = 0
    var hits_ptr = MutOpaquePointer[MutUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=hits))
    )

    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut w: WorkerHandle
    ):
        ctx.unsafe_bitcast[Int]()[] += 1

    var cb1 = StopCallbackNode(_on_stop, hits_ptr)
    var cb2 = StopCallbackNode(_on_stop, hits_ptr)
    assert_true(
        tok.register_callback(
            Pointer(to=cb1).unsafe_origin_cast[MutUntrackedOrigin](), worker
        )
    )
    assert_true(
        tok.register_callback(
            Pointer(to=cb2).unsafe_origin_cast[MutUntrackedOrigin](), worker
        )
    )
    tok.unregister_callback(
        Pointer(to=cb2).unsafe_origin_cast[MutUntrackedOrigin]()
    )

    assert_true(src.request_stop(worker))
    assert_false(src.request_stop(worker))
    assert_true(tok.stop_requested())
    assert_equal(hits, 1)
    _ = cb1
    _ = cb2

    # Registering after stop fires immediately and returns False
    var cb3 = StopCallbackNode(_on_stop, hits_ptr)
    assert_false(
        tok.register_callback(
            Pointer(to=cb3).unsafe_origin_cast[MutUntrackedOrigin](), worker
        )
    )
    _ = cb3
    assert_equal(hits, 2)
    _ = env


struct _TrampolineChainNode(not Movable):
    var header: IntrusiveOpHeader
    var remaining: Int
    var total_steps: MutPointer[Int, MutUntrackedOrigin]
    var saw_depth_bound: MutPointer[Bool, MutUntrackedOrigin]

    def __init__(
        out self,
        remaining: Int,
        total_steps: MutPointer[Int, MutUntrackedOrigin],
        saw_depth_bound: MutPointer[Bool, MutUntrackedOrigin],
    ):
        self.header = IntrusiveOpHeader()
        self.remaining = remaining
        self.total_steps = total_steps
        self.saw_depth_bound = saw_depth_bound

    @staticmethod
    def step(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var self_ptr = op.unsafe_bitcast[Self]()
        if worker.inline_depth <= INLINE_DEPTH_LIMIT:
            self_ptr[].saw_depth_bound[] = True
        self_ptr[].total_steps[] += 1
        self_ptr[].remaining -= 1
        if self_ptr[].remaining > 0:
            run_or_defer(worker, op, res, flags)

    def start(mut self, mut worker: WorkerHandle):
        self.header.complete_fn = Self.step
        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        run_or_defer(worker, hdr_ptr, Int32(0), UInt32(0))


def test_trampoline_bounded_inline_depth_16_deep_recursion() raises:
    assert_equal(INLINE_DEPTH_LIMIT, UInt8(16))
    var env = _LocalWorkerEnv()
    var worker = _make_worker(env)

    var total_steps = 0
    var saw_bound = False
    var node = _TrampolineChainNode(
        1200,
        Pointer(to=total_steps).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=saw_bound).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    node.start(worker)
    _drain_worker(worker)
    _ = node

    assert_equal(total_steps, 1200)
    assert_true(saw_bound)
    # 1200 / 16 = 75 LIFO deferrals
    assert_true(env.lifo_pushes >= 70)
    _ = env


def test_waker_doorbell_wait_node_tick_poll_and_iobuffer() raises:
    var env = _LocalWorkerEnv()
    var worker = _make_worker(env)

    var park_state = Atomic[UInt8](PARK_RUNNING)
    var wake_calls = 0

    def _wake_cb(ctx: MutOpaquePointer[MutUntrackedOrigin]):
        ctx.unsafe_bitcast[Int]()[] += 1

    var doorbell = DoorbellHandle(
        Pointer(to=park_state).unsafe_origin_cast[MutUntrackedOrigin](),
        _wake_cb,
        MutOpaquePointer[MutUntrackedOrigin](
            unsafe_from_address=Int(Pointer(to=wake_calls))
        ),
    )

    # Must NOT wake when RUNNING
    doorbell.ring_if_parked()
    assert_equal(wake_calls, 0)

    # Must wake once when PARKED -> transitions to WAKING
    park_state.store[ordering=Ordering.release](PARK_PARKED)
    doorbell.ring_if_parked()
    assert_equal(wake_calls, 1)
    assert_equal(park_state.load[ordering=Ordering.acquire](), PARK_WAKING)

    # Second ring while WAKING does not call wake_fn again
    doorbell.ring_if_parked()
    assert_equal(wake_calls, 1)

    # ShardWaker pushes VyukovMpscNode and rings doorbell
    var mpsc = VyukovMpscQueue()
    park_state.store[ordering=Ordering.release](PARK_PARKED)
    var waker = ShardWaker(
        Pointer(to=mpsc).unsafe_origin_cast[MutUntrackedOrigin](),
        doorbell.copy(),
    )
    var mnode = VyukovMpscNode()
    waker.wake_with_node(
        Pointer(to=mnode).unsafe_origin_cast[MutUntrackedOrigin]()
    )
    assert_equal(wake_calls, 2)
    var popped = mpsc.try_pop()
    assert_true(popped.is_item())
    _ = mnode
    _ = park_state

    # SuspensionHook / WaitNode
    var wn = WaitNode()
    assert_false(wn.is_done())
    wn.notify_done(worker, Int64(42), Int32(0))
    assert_true(wn.is_done())
    assert_equal(wn.result, Int64(42))

    # TickPollHook
    var polls = 0

    def _poll_cb(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut w: WorkerHandle
    ) -> Int:
        ctx.unsafe_bitcast[Int]()[] += 1
        return 1

    var hook = TickPollHook(
        _poll_cb,
        Optional(
            MutOpaquePointer[MutUntrackedOrigin](
                unsafe_from_address=Int(Pointer(to=polls))
            )
        ),
    )
    assert_true(hook.is_active())
    assert_equal(hook.poll(worker), 1)
    assert_equal(polls, 1)

    # IoBuffer trait conformance
    var byte_val = UInt8(0xAB)
    var buf = _MockIoBuffer(
        Pointer(to=byte_val).unsafe_origin_cast[MutUntrackedOrigin](),
        128,
        IoBufferDomain.GPU_PINNED,
        Int32(5),
    )
    assert_equal(buf.io_len(), 128)
    assert_equal(buf.io_domain_kind(), IoBufferDomain.GPU_PINNED)
    assert_equal(buf.io_domain_kind().raw_value(), UInt8(3))
    assert_equal(buf.io_reg_index(), Int32(5))
    _ = byte_val
    _ = env


def test_zero_heap_allocations_via_alloc_spy() raises:
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)

    var env = _LocalWorkerEnv()
    var worker = _make_worker(env)
    var res = _IntCounter()
    var out_ptr = Pointer(to=res).unsafe_origin_cast[MutUntrackedOrigin]()

    var buf_byte = UInt8(0x11)
    var buf_ptr = Pointer(to=buf_byte).unsafe_origin_cast[MutUntrackedOrigin]()
    var recycler = _MockRecycler()
    var rec_ptr = Pointer(to=recycler).unsafe_origin_cast[MutUntrackedOrigin]()
    var lease_len = 0
    var len_ptr = Pointer(to=lease_len).unsafe_origin_cast[MutUntrackedOrigin]()

    def _add5(var x: Int) -> Int:
        return x + 5

    def _to_pinned(var x: Int) -> _PinnedChildSender:
        return _PinnedChildSender(x)

    if spy_active:
        var reset_fn = dl.get_function[NoneType](
            "perno_alloc_spy_thread_reset"
        ) if thread_spy else dl.get_function[NoneType]("perno_alloc_spy_reset")
        var count_fn = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        ) if thread_spy else dl.get_function[UInt64]("perno_alloc_spy_count")

        # Live positive probe: verify alloc_spy genuinely intercepts heap allocs
        # on this thread before asserting 0 on the Layer 0 hot path.
        reset_fn()
        var probe = List[Int](capacity=32)
        probe.append(1)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](probe.unsafe_ptr())
        var probe_allocs = count_fn()
        _ = probe^
        assert_true(
            probe_allocs > UInt64(0),
            "alloc_spy probe failed to observe heap allocation",
        )

        reset_fn()

        for _ in range(1000):
            var s = LetValue(Then(Just(Int(10)), _add5), _to_pinned)
            var op = s^.connect(_IntReceiver(out_ptr))
            op.start(worker)
            _drain_worker(worker)
            _ = op

            var lease = BufLease(UInt16(0), UInt16(1), buf_ptr, 32, UInt32(0))
            var sop = Just(lease^).connect(
                _LeaseConsumerReceiver(rec_ptr, len_ptr)
            )
            sop.start(worker)
            _drain_worker(worker)
            _ = sop

            var slp_op = SleepSender(TICK_NS * UInt64(2)).connect(
                _NoneReceiver()
            )
            slp_op.start(worker)
            env.now_ns += TICK_NS * UInt64(3)
            _ = env.wheel.advance(env.now_ns, worker)
            _drain_worker(worker)
            _ = slp_op

        var allocs = count_fn()
        assert_equal(
            allocs,
            UInt64(0),
            String(
                t"expected 0 heap allocations on Layer 0 hot path, got {allocs}"
            ),
        )
    else:
        var s = LetValue(Then(Just(Int(10)), _add5), _to_pinned)
        var op = s^.connect(_IntReceiver(out_ptr))
        op.start(worker)
        _drain_worker(worker)
        _ = op

    _ = buf_byte
    _ = recycler
    _ = lease_len
    assert_equal(res.value, 115)
    _ = env


struct _NoneReceiver(Receiver):
    def __init__(out self):
        pass

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        forget_deinit(value^)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        pass

    def set_stopped(deinit self, mut worker: WorkerHandle):
        pass


struct _MockCancelSink(AsyncCancelSink, Defaultable):
    var submits: Int
    var cancels: Int
    var complete_res: Int32
    var auto_complete_on_harvest: Bool
    var pending: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]

    def __init__(out self):
        self.submits = 0
        self.cancels = 0
        self.complete_res = Int32(16)
        self.auto_complete_on_harvest = True
        self.pending = None

    def submit_fake_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self.submits += 1
        op[].state = OpStateCode.SUBMITTED
        self.pending = Optional(op)

    def submit_cancel(
        mut self, target_op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        self.cancels += 1
        if case .some(p) = self.pending:
            if p == target_op:
                target_op[].res = IoError.CANCELED.code
                target_op[].state = OpStateCode.DONE
                self.pending = None

    def harvest_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        if self.auto_complete_on_harvest:
            if case .some(op) = self.pending:
                var op_ptr = op
                self.pending = None
                op_ptr[].complete(worker, self.complete_res, UInt32(0))
                return 1
        return 0

    def poll_and_wait(
        mut self, timeout_ns: Optional[UInt64], mut worker: WorkerHandle
    ) -> Int:
        return self.harvest_completions(64, worker)


def _use_buf_lease_scope_io_error(
    mut rec: _MockRecycler, raw: MutPointer[UInt8, MutUntrackedOrigin]
) raises IoError:
    var lease = BufLease(UInt16(0), UInt16(7), raw, 4, UInt32(0))
    with lease^.scope(rec) as sp:
        _ = sp[0]
        raise IoError.AGAIN


def _use_buf_lease_scope_std_error(
    mut rec: _MockRecycler, raw: MutPointer[UInt8, MutUntrackedOrigin]
) raises Error:
    var lease = BufLease(UInt16(0), UInt16(8), raw, 4, UInt32(0))
    with lease^.scope(rec) as sp:
        _ = sp[0]
        raise Error("scope boom")


def _use_scoped_inflight_io_error(
    mut sink: _MockCancelSink, mut wh: WorkerHandle
) raises IoError -> Int:
    var buf: Array[UInt8, 16] = [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0]
    with ScopedInFlightOp(
        buf.unsafe_ptr(), 16, Int32(3), sink, wh, OpKind.RECV
    ) as op:
        sink.submit_fake_recv(op[].header_ptr(), wh)
        raise IoError.TIMED_OUT


def _use_scoped_inflight_std_error(
    mut sink: _MockCancelSink, mut wh: WorkerHandle
) raises Error -> Int:
    var buf: Array[UInt8, 16] = [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0]
    with InFlightOp[origin_of(buf), _MockCancelSink].scope(
        buf.unsafe_ptr(), 16, Int32(3), sink, wh, OpKind.RECV
    ) as op:
        sink.submit_fake_recv(op[].header_ptr(), wh)
        raise Error("inflight boom")


def _use_scoped_inflight_happy(
    mut sink: _MockCancelSink, mut wh: WorkerHandle
) raises IoError -> Int:
    var buf: Array[UInt8, 16] = [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0]
    with ScopedInFlightOp(
        buf.unsafe_ptr(), 16, Int32(3), sink, wh, OpKind.RECV
    ) as op:
        sink.submit_fake_recv(op[].header_ptr(), wh)
        return op[].await_complete()


def _use_scoped_inflight_raise_before_submit(
    mut sink: _MockCancelSink, mut wh: WorkerHandle
) raises IoError -> Int:
    var buf: Array[UInt8, 16] = [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0]
    with ScopedInFlightOp(
        buf.unsafe_ptr(), 16, Int32(3), sink, wh, OpKind.RECV
    ) as op:
        _ = op[].buf_len()
        raise IoError.INVAL


def _use_scoped_inflight_exit_before_submit(
    mut sink: _MockCancelSink, mut wh: WorkerHandle
):
    var buf: Array[UInt8, 16] = [1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0, 0, 0, 0, 0]
    with InFlightOp[origin_of(buf), _MockCancelSink].scope(
        buf.unsafe_ptr(), 16, Int32(3), sink, wh, OpKind.RECV
    ) as op:
        _ = op[].fd()


def test_linear_buf_lease_scope_and_scoped_inflight_op() raises:
    """BL-08 & BL-10 regression: origin-tracked BufLease.as_span + linear owning scopes across IoError & Error.
    """
    var data: Array[UInt8, 4] = [10, 20, 30, 40]
    var raw = Pointer(to=data[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    var rec = _MockRecycler()

    # 1. BufLeaseScope shrinks from 48B -> 40B and handles normal, IoError, and Error exits
    comptime assert (
        size_of[BufLeaseScope[proactor_origin=origin_of(rec), _MockRecycler]]()
        == 40
    )

    var l0 = BufLease(UInt16(1), UInt16(5), raw, 4, UInt32(0))
    var sp0 = l0.as_span()
    var sp0_len = len(sp0)
    var sp0_first = sp0[0]
    var sp0_last = sp0[3]
    with l0^.scope(rec) as sp:
        assert_equal(sp[1], UInt8(20))
    assert_equal(sp0_len, 4)
    assert_equal(sp0_first, UInt8(10))
    assert_equal(sp0_last, UInt8(40))
    assert_equal(rec.recycled_count, 1)
    assert_equal(rec.last_bid, UInt16(5))

    var caught_io = False
    try:
        _use_buf_lease_scope_io_error(rec, raw)
    except e:
        caught_io = e == IoError.AGAIN
    assert_true(caught_io)
    assert_equal(rec.recycled_count, 2)
    assert_equal(rec.last_bid, UInt16(7))

    var caught_err = False
    try:
        _use_buf_lease_scope_std_error(rec, raw)
    except:
        caught_err = True
    assert_true(caught_err)
    assert_equal(rec.recycled_count, 3)
    assert_equal(rec.last_bid, UInt16(8))
    _ = data

    # 2. ScopedInFlightOp handles happy path, raises IoError, and raises Error cleanly
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var wh = _make_worker(env)
    var sink = _MockCancelSink()

    var got = _use_scoped_inflight_happy(sink, wh)
    assert_equal(got, 16)
    assert_equal(sink.submits, 1)
    assert_equal(sink.cancels, 0)

    var inflight_io = False
    try:
        _ = _use_scoped_inflight_io_error(sink, wh)
    except e:
        inflight_io = e == IoError.TIMED_OUT
    assert_true(inflight_io)
    assert_equal(sink.cancels, 1)

    var inflight_err = False
    try:
        _ = _use_scoped_inflight_std_error(sink, wh)
    except:
        inflight_err = True
    assert_true(inflight_err)
    assert_equal(sink.cancels, 2)

    # 3. Unsubmitted ScopedInFlightOp (raise or exit before header_ptr()) must NOT submit_cancel or hang!
    var unsubmitted_raised = False
    try:
        _ = _use_scoped_inflight_raise_before_submit(sink, wh)
    except e:
        unsubmitted_raised = e == IoError.INVAL
    assert_true(unsubmitted_raised)
    assert_equal(sink.cancels, 2)

    _use_scoped_inflight_exit_before_submit(sink, wh)
    assert_equal(sink.cancels, 2)
    _ = env


struct _FlagNoneReceiver(Receiver):
    var done_ptr: MutPointer[Bool, MutUntrackedOrigin]
    var err_ptr: MutPointer[Int32, MutUntrackedOrigin]
    var stopped_ptr: MutPointer[Bool, MutUntrackedOrigin]

    def __init__(
        out self,
        done_ptr: MutPointer[Bool, MutUntrackedOrigin],
        err_ptr: MutPointer[Int32, MutUntrackedOrigin],
        stopped_ptr: MutPointer[Bool, MutUntrackedOrigin],
    ):
        self.done_ptr = done_ptr
        self.err_ptr = err_ptr
        self.stopped_ptr = stopped_ptr

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        forget_deinit(value^)
        self.done_ptr[] = True

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = Pointer(to=err).unsafe_bitcast[IoError]()[]
        self.err_ptr[] = typed.code

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.stopped_ptr[] = True


struct _SelectNoneWinnerRecv(Receiver):
    var winner_ptr: MutPointer[Int, MutUntrackedOrigin]

    def __init__(out self, winner_ptr: MutPointer[Int, MutUntrackedOrigin]):
        self.winner_ptr = winner_ptr

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var sv = (
            Pointer(to=value)
            .unsafe_bitcast[SelectValue[NoneType, NoneType]]()
            .unsafe_take_pointee()
        )
        forget_deinit(value^)
        self.winner_ptr[] = 1 if sv.is_first() else 2

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        self.winner_ptr[] = -1

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.winner_ptr[] = -2


def test_sleep_sender_stop_cancellation_in_timeout_and_select() raises:
    """BL-11 regression: SleepSender honors StopToken in WithTimeout & IoSelect (0 dangling timers).
    """
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)

    # 1. WithTimeout(SleepSender(50 ticks), 3 ticks) cancels the 50-tick timer at tick 3!
    var done = False
    var err_code = Int32(0)
    var stopped = False
    var wt_op = WithTimeout(
        SleepSender(TICK_NS * UInt64(50)), TICK_NS * UInt64(3)
    ).connect(
        _FlagNoneReceiver(
            Pointer(to=done).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=err_code).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=stopped).unsafe_origin_cast[MutUntrackedOrigin](),
        )
    )
    wt_op.start(worker)
    env.now_ns += TICK_NS * UInt64(5)
    _ = env.wheel.advance(env.now_ns, worker)
    _drain_worker(worker)
    _ = wt_op
    assert_false(done)
    assert_equal(err_code, IoError.TIMED_OUT.code)
    assert_true(env.wheel.next_deadline_ns(env.now_ns) is None)

    # 2. IoSelect(SleepSender(2 ticks), SleepSender(100 ticks)) cancels 100-tick loser at tick 2!
    var winner = 0
    var sel_op = IoSelect(
        SleepSender(TICK_NS * UInt64(2)), SleepSender(TICK_NS * UInt64(100))
    ).connect(
        _SelectNoneWinnerRecv(
            Pointer(to=winner).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    sel_op.start(worker)
    env.now_ns += TICK_NS * UInt64(4)
    _ = env.wheel.advance(env.now_ns, worker)
    _drain_worker(worker)
    _ = sel_op
    assert_equal(winner, 1)
    assert_true(env.wheel.next_deadline_ns(env.now_ns) is None)
    _ = env


struct _StandaloneChainOp(not Movable):
    var hdr: IntrusiveOpHeader
    var remaining: Int
    var completed: Int
    var max_depth: Int

    def __init__(out self, remaining: Int):
        self.hdr = IntrusiveOpHeader(OpKind.TASK, _standalone_chain_cb)
        self.remaining = remaining
        self.completed = 0
        self.max_depth = 0


def _standalone_chain_cb(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var node = op.unsafe_bitcast[_StandaloneChainOp]()
    node[].completed += 1
    if Int(worker.inline_depth) > node[].max_depth:
        node[].max_depth = Int(worker.inline_depth)
    if node[].remaining > 1:
        node[].remaining -= 1
        if node[].remaining == 500:
            worker.push_fifo(op)
        elif node[].remaining == 499:
            worker.push_lifo(op)
        else:
            run_or_defer(worker, op, Int32(0), UInt32(0))


def test_standalone_trampoline_depth_1000_bl22() raises:
    """BL-22 & BL-41 regression: WorkerHandle.standalone() drains depth=1000 with 0 drops & 0 allocs.
    """
    var now_ns: UInt64 = 123_456
    # Unbound ImmPointer[UInt64, _] accepts Pointer(to=now_ns) directly (no unsafe_origin_cast!)
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))
    assert_false(Bool(wh.shard_ptr))
    assert_equal(wh.now_ns(), UInt64(123_456))
    assert_true(wh.is_standalone())

    var op = _StandaloneChainOp(1000)
    var op_ptr = Pointer(to=op).unsafe_origin_cast[MutUntrackedOrigin]()
    var hdr_ptr = op_ptr.unsafe_bitcast[IntrusiveOpHeader]()
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)
    if spy_active:
        var reset_fn = dl.get_function[NoneType](
            "perno_alloc_spy_thread_reset"
        ) if thread_spy else dl.get_function[NoneType]("perno_alloc_spy_reset")
        var count_fn = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        ) if thread_spy else dl.get_function[UInt64]("perno_alloc_spy_count")
        reset_fn()
        run_or_defer(wh, hdr_ptr, Int32(0), UInt32(0))
        assert_equal(count_fn(), UInt64(0))
    else:
        run_or_defer(wh, hdr_ptr, Int32(0), UInt32(0))
    assert_equal(op_ptr[].completed, 1000)
    assert_equal(op_ptr[].max_depth, Int(INLINE_DEPTH_LIMIT))
    assert_equal(Int(wh.inline_depth), 0)
    assert_false(wh._has_standalone_queue)
    assert_false(Bool(wh.shard_ptr))
    _ = op
    _ = now_ns


struct _BigSelectPayload(Copyable, Defaultable, Movable):
    var data: Array[UInt64, 8]

    def __init__(out self):
        self.data = Array[UInt64, 8](fill=UInt64(0))


def test_pinned_slot_linear_safety_and_select_value_union_bl27_bl40() raises:
    """BL-27, BL-40, BL-42 regression: conditional PinnedSlot, __union SelectValue, reflection IoError.
    """
    # 1. PinnedSlot[Int] is trivially Deinitable (implicit drop allowed)
    var trivial_slot = PinnedSlot[Int]()

    def _mk_42() -> Int:
        return 42

    trivial_slot.unsafe_write(init_with=_mk_42)
    assert_equal(trivial_slot.unsafe_assume_init(), 42)

    # 2. PinnedSlot[String] requires explicit unsafe_deinit / unsafe_forget
    var str_slot = PinnedSlot[String]()

    def _mk_hi() -> String:
        return String("pinned")

    str_slot.unsafe_write(init_with=_mk_hi)
    var got_str = str_slot.unsafe_assume_init().copy()
    str_slot^.unsafe_deinit()
    assert_equal(got_str, "pinned")

    var unused_slot = PinnedSlot[String]()
    unused_slot^.unsafe_forget()

    # 3. SelectValue[A, B] overlays arms (16B for Int, 72B for 64B payload) & supports A == B
    comptime assert size_of[SelectValue[Int, Int]]() == 16
    comptime assert (
        size_of[SelectValue[_BigSelectPayload, _BigSelectPayload]]() == 72
    )
    var s1 = SelectValue[String, String].first(String("alpha"))
    assert_true(s1.is_first())
    assert_false(s1.is_second())
    assert_equal(s1^.take_first(), "alpha")

    var s2 = SelectValue[String, String].second(String("beta"))
    assert_true(s2.is_second())
    assert_equal(s2^.take_second(), "beta")

    var s3 = SelectValue[Int, Int].first(777)
    var matched_val: Int
    match s3:
        case .first(v):
            matched_val = v
        case .second(v):
            matched_val = -v
    assert_equal(matched_val, 777)

    # 4. IoError reflection Equatable & match write_to
    assert_true(IoError.TIMED_OUT == IoError.TIMED_OUT)
    assert_true(IoError.TIMED_OUT != IoError.CANCELED)
    assert_equal(String(IoError.TIMED_OUT), "IoError(ETIMEDOUT)")
    assert_equal(String(IoError(-999)), "IoError(-999)")


struct _R2CleanCounter:
    var calls: Int

    def __init__(out self):
        self.calls = 0


def _r2_cleanup_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ctx: MutOpaquePointer[MutUntrackedOrigin],
):
    ctx.unsafe_bitcast[_R2CleanCounter]()[].calls += 1


def _use_scoped_inflight_raise_after_header_ptr_error(
    mut sink: _MockCancelSink, mut wh: WorkerHandle
) raises Error -> Int:
    var buf: Array[UInt8, 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    with InFlightOp[origin_of(buf), _MockCancelSink].scope(
        buf.unsafe_ptr(), 16, Int32(3), sink, wh, OpKind.RECV
    ) as op:
        var hdr = op[].header_ptr()
        _ = hdr
        raise Error("pre_submit_error_after_header_ptr")


def _use_scoped_inflight_raise_after_header_ptr_io(
    mut sink: _MockCancelSink, mut wh: WorkerHandle
) raises IoError -> Int:
    var buf: Array[UInt8, 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    with ScopedInFlightOp(
        buf.unsafe_ptr(), 16, Int32(3), sink, wh, OpKind.RECV
    ) as op:
        var hdr = op[].header_ptr()
        _ = hdr
        raise IoError.INVAL


def _r2_double_int(var x: Int) -> Int:
    return x * 2


def _r2_make_pinned(var x: Int) -> _PinnedChildSender:
    return _PinnedChildSender(x)


def test_r2_perf05_lean_opstate_and_optional_stop_slot() raises:
    """R2-PERF-05 regression: dead _pin/bools removed and OptionalStopSlot is 0 B when disabled.
    """
    comptime assert size_of[OptionalStopSlot[False]]() == 0
    comptime assert (
        size_of[OptionalStopSlot[True]]()
        >= size_of[StopCallbackNode]() + size_of[StopToken]()
    )

    comptime _PipeS = type_of(
        LetValue(Then(_PinnedChildSender(0), _r2_double_int), _r2_make_pinned)
    )
    comptime _PipeOp = _PipeS.OpState[_IntReceiver]
    # 2x _PinnedChildOpState (56 B + 64 B) + 1 B _has_op2 padded -> 128 B (down from 168 B)
    assert_true(
        size_of[_PipeOp]() <= 128,
        String(
            t"expected lean LetValue+Then OpState <= 128 B, got"
            t" {size_of[_PipeOp]()}"
        ),
    )

    # SleepOp with non-StopTokenProvider receiver omits 48 B StopCallbackNode+StopToken
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)
    var slp_op = SleepSender(TICK_NS * UInt64(2)).connect(_NoneReceiver())
    assert_true(
        size_of[type_of(slp_op)]() <= 96,
        String(
            t"expected lean SleepOp[_NoneReceiver] <= 96 B, got"
            t" {size_of[type_of(slp_op)]()}"
        ),
    )
    slp_op.start(worker)
    env.now_ns += TICK_NS * UInt64(3)
    _ = env.wheel.advance(env.now_ns, worker)
    _drain_worker(worker)
    _ = slp_op
    assert_true(env.wheel.is_empty())
    _ = env


def test_r2_edge12_edge13_multishot_f_more_and_scoped_pre_submit_unwind() raises:
    """R2-EDGE-12 & R2-EDGE-13 regressions: multishot F_MORE quarantine safety + pre-submit unwind.
    """
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var wh = _make_worker(env)
    var sink = _MockCancelSink()
    sink.auto_complete_on_harvest = False

    # 1. R2-EDGE-13: ScopedInFlightOp unwinding AFTER header_ptr() BEFORE submit_* must NOT cancel or hang
    var caught_err = False
    try:
        _ = _use_scoped_inflight_raise_after_header_ptr_error(sink, wh)
    except e:
        caught_err = String(e) == "pre_submit_error_after_header_ptr"
    assert_true(caught_err)
    assert_equal(sink.cancels, 0)

    var caught_io = False
    try:
        _ = _use_scoped_inflight_raise_after_header_ptr_io(sink, wh)
    except e:
        caught_io = e == IoError.INVAL
    assert_true(caught_io)
    assert_equal(sink.cancels, 0)

    # Direct InFlightOp after header_ptr() before submit_*: cancel_and_drain returns None immediately
    var raw_buf: Array[UInt8, 8] = [0, 0, 0, 0, 0, 0, 0, 0]
    var op_unsub = InFlightOp[origin_of(raw_buf), _MockCancelSink](
        raw_buf.unsafe_ptr(), 8, Int32(4), OpKind.RECV
    )
    var hdr_unsub = op_unsub.header_ptr()
    var unsub_state = hdr_unsub[].state
    var cancel_res = op_unsub^.cancel_and_drain(sink, wh)
    assert_equal(unsub_state, OpStateCode.INIT)
    assert_true(cancel_res is None)
    assert_equal(sink.cancels, 0)

    # 2. R2-EDGE-12: OwnedInFlightOp receiving multishot ACCEPT / RECV_BUFFERED CQE with F_MORE
    #    must stay non-DONE and enter CancelQuarantine (never premature cleanup / UAF).
    var q = CancelQuarantine()
    var counter = _R2CleanCounter()
    var ctx_ptr = (
        Pointer(to=counter)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    var hdr_alloc = alloc(Layout[IntrusiveOpHeader](length=2))
    var buf_alloc = alloc(Layout[UInt8](length=64))
    var h0 = hdr_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var h1 = h0.unsafe_offset(1)
    var b0 = buf_alloc.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    try:
        # Case A: Multishot ACCEPT delivers CQE with IORING_CQE_F_MORE
        var owned_acc = OwnedInFlightOp[_MockCancelSink](
            h0, b0, 64, Int32(5), OpKind.ACCEPT
        )
        var acc_init_state = h0[].state
        h0[].complete(wh, Int32(9), IORING_CQE_F_MORE)
        var acc_mid_state = h0[].state
        var acc_mid_done = owned_acc.is_done()
        owned_acc^.cancel_to_quarantine(sink, q, _r2_cleanup_cb, ctx_ptr)
        assert_equal(acc_init_state, OpStateCode.INIT)
        assert_equal(acc_mid_state, OpStateCode.SUBMITTED)
        assert_false(acc_mid_done)
        assert_equal(counter.calls, 0)
        assert_equal(q.len(), 1)
        assert_equal(sink.cancels, 1)
        assert_equal(q.reap(), 0)

        # In-flight multishot CQE with F_MORE arriving while CANCEL_PENDING keeps CANCEL_PENDING
        h0[].complete(wh, Int32(10), IORING_CQE_F_MORE)
        assert_equal(h0[].state, OpStateCode.CANCEL_PENDING)
        assert_equal(q.reap(), 0)
        assert_equal(counter.calls, 0)

        # Final terminating CQE (F_MORE == 0) transitions to DONE and allows reap
        h0[].complete(wh, IoError.CANCELED.code, UInt32(0))
        assert_equal(h0[].state, OpStateCode.DONE)
        assert_equal(q.reap(), 1)
        assert_equal(counter.calls, 1)
        assert_true(q.is_empty())

        # Case B: SEND_ZC F_MORE -> WAIT_NOTIF -> F_NOTIF -> DONE
        var owned_zc = OwnedInFlightOp[_MockCancelSink](
            h1, b0, 64, Int32(6), OpKind.SEND_ZC
        )
        h1[].complete(wh, Int32(64), IORING_CQE_F_MORE)
        var zc_mid_state = h1[].state
        var zc_mid_done = owned_zc.is_done()
        owned_zc^.cancel_to_quarantine(sink, q, _r2_cleanup_cb, ctx_ptr)
        assert_equal(zc_mid_state, OpStateCode.WAIT_NOTIF)
        assert_false(zc_mid_done)
        assert_equal(counter.calls, 1)
        assert_equal(q.len(), 1)
        # SEND_ZC in WAIT_NOTIF must NOT submit another cancel
        assert_equal(sink.cancels, 1)
        h1[].complete(wh, Int32(0), IORING_CQE_F_NOTIF)
        assert_equal(h1[].state, OpStateCode.DONE)
        assert_equal(q.reap(), 1)
        assert_equal(counter.calls, 2)
        assert_true(q.is_empty())
    finally:
        dealloc(buf_alloc^)
        dealloc(hdr_alloc^)
    _ = env


struct _StopStatusBox:
    var values: Int
    var errors: Int
    var stopped: Int
    var last_val: Int
    var last_err: Int32

    def __init__(out self):
        self.values = 0
        self.errors = 0
        self.stopped = 0
        self.last_val = 0
        self.last_err = 0


struct _StopStatusReceiver(Receiver):
    var box: MutPointer[_StopStatusBox, MutUntrackedOrigin]

    def __init__(out self, box: MutPointer[_StopStatusBox, MutUntrackedOrigin]):
        self.box = box

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        self.box[].values += 1
        comptime if T == Int:
            self.box[].last_val = rebind[Int](value)
        forget_deinit(value^)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        self.box[].errors += 1
        comptime if E == IoError:
            self.box[].last_err = rebind[IoError](err).code

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.box[].stopped += 1


def test_r3_ux_duration_ioerror_and_with_stop_token_zero_alloc() raises:
    """R3-UX-01 & R3-UX-05 regressions: Duration, complete IoError.write_to, and zero-alloc WithStopToken.
    """
    # 1. Duration constructors, arithmetic, comparisons, and Writable formatting
    verify_duration_abi()
    assert_true(Duration.ZERO.is_zero())
    assert_true(Duration.zero().is_zero())
    assert_equal(Duration.zero(), Duration.ZERO)

    var n_int: Int = 5
    var n_u64: UInt64 = 5
    assert_equal(Duration.ns(100).as_ns(), UInt64(100))
    assert_equal(Duration.ns(n_int).as_ns(), UInt64(5))
    assert_equal(Duration.ns(n_u64).as_ns(), UInt64(5))
    assert_equal(Duration.ns(-7).as_ns(), UInt64(0))
    assert_equal(Duration.from_ns(250).as_ns(), UInt64(250))
    assert_equal(Duration.us(150).as_us(), UInt64(150))
    assert_equal(Duration.ms(50).as_ms(), UInt64(50))
    assert_equal(Duration.secs(2).as_secs(), UInt64(2))

    var sum_d = Duration.ms(25) + Duration.us(500)
    assert_equal(sum_d.as_ns(), UInt64(25_500_000))
    assert_equal((sum_d - Duration.us(500)), Duration.ms(25))
    assert_equal((Duration.ms(1) - Duration.ms(5)), Duration.ZERO)
    assert_equal((Duration.ms(5) * 3), Duration.ms(15))
    assert_equal((3 * Duration.ms(5)), Duration.ms(15))
    assert_equal((Duration.ms(15) // UInt64(3)), Duration.ms(5))
    assert_true(Duration.us(10) < Duration.ms(1))
    assert_true(Duration.secs(1) >= Duration.ms(1000))
    assert_true(Duration.secs(2) > Duration.ms(1999))
    assert_equal(String(Duration.zero()), "0ns")
    assert_equal(String(Duration.ns(1234)), "1234ns")
    assert_equal(String(Duration.us(150)), "150us")
    assert_equal(String(Duration.ms(50)), "50ms")
    assert_equal(String(Duration.secs(2)), "2s")

    # 2. R3-UX-01: Complete IoError.write_to human-readable names
    assert_equal(String(IoError.FAULT), "IoError(EFAULT)")
    assert_equal(String(IoError.NOMEM), "IoError(ENOMEM)")
    assert_equal(String(IoError.ACCES), "IoError(EACCES)")
    assert_equal(String(IoError.EXIST), "IoError(EEXIST)")
    assert_equal(String(IoError.MFILE), "IoError(EMFILE)")
    assert_equal(String(IoError.ADDRINUSE), "IoError(EADDRINUSE)")
    assert_equal(String(IoError.ADDRNOTAVAIL), "IoError(EADDRNOTAVAIL)")
    assert_equal(String(IoError.CONNABORTED), "IoError(ECONNABORTED)")
    assert_equal(String(IoError.ISCONN), "IoError(EISCONN)")
    assert_equal(String(IoError.NOTCONN), "IoError(ENOTCONN)")
    assert_equal(String(IoError.INTR), "IoError(EINTR)")
    assert_equal(String(IoError.IO), "IoError(EIO)")
    assert_equal(String(IoError.OPNOTSUPP), "IoError(EOPNOTSUPP)")
    assert_equal(String(IoError.ALREADY), "IoError(EALREADY)")
    assert_equal(String(IoError.NETRESET), "IoError(ENETRESET)")
    assert_equal(String(IoError.CONNREFUSED), "IoError(ECONNREFUSED)")
    assert_equal(String(IoError.PIPE), "IoError(EPIPE)")
    assert_equal(String(IoError.CONNRESET), "IoError(ECONNRESET)")
    assert_equal(String(IoError.TIMED_OUT), "IoError(ETIMEDOUT)")
    assert_equal(String(IoError.CANCELED), "IoError(ECANCELED)")
    assert_equal(String(IoError.BADF), "IoError(EBADF)")
    assert_equal(String(IoError.NO_BUFS), "IoError(ENOBUFS)")
    assert_equal(String(IoError.AGAIN), "IoError(EAGAIN)")

    # 3. SleepSender(Duration) & WithTimeout(..., Duration) + WithStopToken[S]
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)
    var st = _StopStatusBox()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    # 3a. WithStopToken forwards value and error when not stopped
    var src_ok = StopSource()
    var op_val = WithStopToken(Just(Int(77)), src_ok.token()).connect(
        _StopStatusReceiver(st_ptr)
    )
    op_val.start(worker)
    _drain_worker(worker)
    _ = op_val
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 77)

    var op_err = WithStopToken(
        JustError[IoError](IoError.INVAL), src_ok.token()
    ).connect(_StopStatusReceiver(st_ptr))
    op_err.start(worker)
    _drain_worker(worker)
    _ = op_err
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.INVAL.code)

    # 3b. WithTimeout with Duration overload expires SleepSender(Duration)
    var op_tmo = WithTimeout(
        SleepSender(Duration.secs(5)), Duration.ms(2)
    ).connect(_StopStatusReceiver(st_ptr))
    op_tmo.start(worker)
    env.now_ns += Duration.ms(3).as_ns()
    _ = env.wheel.advance(env.now_ns, worker)
    _drain_worker(worker)
    _ = op_tmo
    assert_equal(st.errors, 2)
    assert_equal(st.last_err, IoError.TIMED_OUT.code)
    assert_true(env.wheel.is_empty())

    # 3c. WithStopToken cancels in-flight 10s SleepSender(Duration) AND pre-stopped token with 0 allocs!
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)
    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()

    for _ in range(200):
        var src_cancel = StopSource()
        var op_slp = WithStopToken(
            SleepSender(Duration.secs(10)), src_cancel.token()
        ).connect(_StopStatusReceiver(st_ptr))
        op_slp.start(worker)
        _ = src_cancel.request_stop(worker)
        _drain_worker(worker)
        _ = op_slp

        # Pre-stopped token also completes stopped with 0 heap allocs
        var op_pre = WithStopToken(
            SleepSender(Duration.secs(10)), src_cancel.token()
        ).connect(_StopStatusReceiver(st_ptr))
        op_pre.start(worker)
        _drain_worker(worker)
        _ = op_pre
        _ = src_cancel

    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        assert_equal(
            allocs,
            UInt64(0),
            String(t"WithStopToken allocated {allocs} times on heap!"),
        )
    assert_equal(st.stopped, 400)
    assert_true(env.wheel.is_empty())
    _ = src_ok
    _ = st
    _ = env


# ===-----------------------------------------------------------------------===#
# Wave 1 Regression Tests (9.1 StopState, 13.3 BufLease, 13.6/12.9 IoError,
# 5.2 CSPRNG, 11.1 RingProfile __enum, 9.3 WithStopToken parent forwarding)
# ===-----------------------------------------------------------------------===#


struct _SelfDestructStopCtx:
    var tok: StopToken
    var cb_alloc: MutPointer[StopCallbackNode, MutUntrackedOrigin]
    var hits: MutPointer[Int, MutUntrackedOrigin]

    def __init__(
        out self,
        tok: StopToken,
        cb_alloc: MutPointer[StopCallbackNode, MutUntrackedOrigin],
        hits: MutPointer[Int, MutUntrackedOrigin],
    ):
        self.tok = tok.copy()
        self.cb_alloc = cb_alloc
        self.hits = hits


def _self_destruct_stop_cb(
    ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
):
    var c = ctx.unsafe_bitcast[_SelfDestructStopCtx]()
    c[].hits[] += 1
    # Re-entrantly unregister AND destroy/free our own StopCallbackNode inside the callback!
    c[].tok.unregister_callback(c[].cb_alloc)
    c[].cb_alloc.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=c[].cb_alloc,
            layout=Layout[StopCallbackNode](length=1),
        )
    )


struct _ConcurrentStopCtx:
    var entered: Atomic[UInt8]
    var finished: Atomic[UInt8]
    var poison: Atomic[UInt64]
    var saw_poison: Atomic[UInt8]

    def __init__(out self):
        self.entered = Atomic[UInt8](0)
        self.finished = Atomic[UInt8](0)
        self.poison = Atomic[UInt64](UInt64(0x1122334455667788))
        self.saw_poison = Atomic[UInt8](0)


def _concurrent_stop_cb(
    ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
):
    var c = ctx.unsafe_bitcast[_ConcurrentStopCtx]()
    c[].entered.store[ordering=Ordering.release](UInt8(1))
    # Hold the callback active briefly while reading ctx so any premature UAF
    # from the remote unregistering thread would immediately poison `c[].poison`.
    for _ in range(256):
        if c[].poison.load[ordering=Ordering.acquire]() != UInt64(
            0x1122334455667788
        ):
            c[].saw_poison.store[ordering=Ordering.release](UInt8(1))
        cpu_relax()
    c[].finished.store[ordering=Ordering.release](UInt8(1))


struct _StopTriggerThreadArgs:
    var src_ptr: MutPointer[StopSource, MutUntrackedOrigin]
    var go_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]

    def __init__(
        out self,
        src_ptr: MutPointer[StopSource, MutUntrackedOrigin],
        go_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
    ):
        self.src_ptr = src_ptr
        self.go_flag = go_flag


def _stop_trigger_thread_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_StopTriggerThreadArgs]()
    while a[].go_flag[].load[ordering=Ordering.acquire]() == 0:
        cpu_relax()
    var now_ns: UInt64 = 0
    var wh = WorkerHandle.standalone(Pointer(to=now_ns))
    _ = a[].src_ptr[].request_stop(wh)
    _ = now_ns
    return arg


def test_stop_state_cpp20_self_destruct_and_concurrent_unregister_9_1() raises:
    """9.1 regression: C++20 `std::stop_state` protocol prevents UAF on concurrent
    `unregister_callback` while allowing same-thread self-unregister + node free.
    """
    var env = _LocalWorkerEnv()
    var worker = _make_worker(env)

    # 1. Same-thread callback re-entrantly unregisters AND frees its own StopCallbackNode
    var src1 = StopSource()
    var tok1 = src1.token()
    var hits = 0
    var second_hits = 0

    def _second_cb(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut w: WorkerHandle
    ):
        ctx.unsafe_bitcast[Int]()[] += 1

    var cb_second = StopCallbackNode(
        _second_cb,
        Pointer(to=second_hits)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    assert_true(
        tok1.register_callback(
            Pointer(to=cb_second).unsafe_origin_cast[MutUntrackedOrigin](),
            worker,
        )
    )

    var cb_heap = alloc(Layout[StopCallbackNode](length=1)).unsafe_leak()
    var sd_ctx = _SelfDestructStopCtx(
        tok1,
        cb_heap,
        Pointer(to=hits).unsafe_origin_cast[MutUntrackedOrigin](),
    )

    var sd_ptr = (
        Pointer(to=sd_ctx)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )

    def _mk_sd_node() {imm sd_ptr} -> StopCallbackNode:
        return StopCallbackNode(_self_destruct_stop_cb, sd_ptr)

    cb_heap.unsafe_write(init_with=_mk_sd_node)
    assert_true(tok1.register_callback(cb_heap, worker))
    assert_true(src1.request_stop(worker))
    assert_equal(hits, 1)
    assert_equal(second_hits, 1)
    _ = cb_second
    _ = sd_ctx
    _ = src1

    # 2. Cross-thread concurrent request_stop vs unregister_callback (200 rounds):
    #    unregister_callback MUST wait until the remote callback finishes before returning!
    for _ in range(200):
        var src = StopSource()
        var tok = src.token()
        var ctx = _ConcurrentStopCtx()
        var slot = OptionalStopSlot[True]()
        slot.arm(
            tok^,
            _concurrent_stop_cb,
            Pointer(to=ctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        assert_true(slot.register(worker))

        var go_flag = Atomic[UInt8](0)
        var targs = _StopTriggerThreadArgs(
            Pointer(to=src).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=go_flag).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var th = Thread.spawn(
            _stop_trigger_thread_entry,
            Pointer(to=targs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        go_flag.store[ordering=Ordering.release](UInt8(1))

        # Wait until the remote thread is actively inside _concurrent_stop_cb
        while ctx.entered.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()

        # Must block until _concurrent_stop_cb completes on the remote thread!
        slot.unregister_if_registered()
        assert_equal(
            ctx.finished.load[ordering=Ordering.acquire](),
            UInt8(1),
            (
                "unregister_if_registered returned before concurrent callback"
                " finished"
            ),
        )
        # Immediately poison ctx as if its stack frame were destroyed
        ctx.poison.store[ordering=Ordering.release](UInt64(0xDEADDEADDEADDEAD))
        _ = th.join()
        assert_equal(
            ctx.saw_poison.load[ordering=Ordering.acquire](),
            UInt8(0),
            "concurrent stop callback observed poisoned ctx (UAF!)",
        )
        _ = targs
        _ = go_flag
        _ = slot
        _ = ctx
        _ = src

    _ = env


struct _RefCountRecycler(BufferRecycler):
    var active: Array[Int, 8]
    var freed: Int
    var retained: Int

    def __init__(out self):
        self.active = Array[Int, 8](fill=0)
        self.freed = 0
        self.retained = 0

    def acquire(mut self, bid: UInt16):
        self.active[Int(bid)] += 1

    def retain_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32) -> Bool:
        var idx = Int(bid)
        if idx < 0 or idx >= 8 or self.active[idx] <= 0:
            return False
        self.active[idx] += 1
        self.retained += 1
        return True

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        var idx = Int(bid)
        if idx >= 0 and idx < 8 and self.active[idx] > 0:
            self.active[idx] -= 1
            if self.active[idx] == 0:
                self.freed += 1


def test_buf_lease_advance_slice_and_try_clone_13_3() raises:
    """13.3 regression: zero-copy `BufLease.advance`, `slice`, `try_clone`, `try_slice`
    with 0 extra bytes (`size_of[BufLease]() == 32`).
    """
    comptime assert size_of[BufLease]() == 32
    var data: Array[UInt8, 8] = [10, 20, 30, 40, 50, 60, 70, 80]
    var raw = Pointer(to=data[0]).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. Default BufferRecycler without retain_buf override returns None
    var plain_rec = _MockRecycler()
    var l_plain = BufLease(UInt16(0), UInt16(1), raw, 8, UInt32(0))
    var no_clone = l_plain.try_clone(plain_rec)
    var had_no_clone = Bool(no_clone)
    if no_clone:
        no_clone.unsafe_take().release(plain_rec)
    no_clone^.deinit_assert_empty()
    l_plain^.release(plain_rec)
    assert_false(had_no_clone)
    assert_equal(plain_rec.recycled_count, 1)

    # 2. Refcounted recycler: try_clone + advance + slice + try_slice
    var rec = _RefCountRecycler()
    rec.acquire(UInt16(3))
    var lease = BufLease(UInt16(0), UInt16(3), raw, 8, UInt32(0))
    var orig_len = len(lease)
    var orig_empty = lease.is_empty()

    # Clone while active (refcount 1 -> 2)
    var clone_opt = lease.try_clone(rec)
    var has_clone = Bool(clone_opt)
    var active_after_clone = rec.active[3]
    var retained_after_clone = rec.retained

    # try_slice clones and narrows to [2, 6) (refcount 2 -> 3)
    var sub_opt = lease.try_slice(rec, 2, 6)
    var has_sub = Bool(sub_opt)
    var active_after_sub = rec.active[3]

    # In-place advance on original (normal, negative no-op, clamped)
    lease.advance(-5)
    var len_after_neg = len(lease)
    lease.advance(3)
    var len_after_3 = len(lease)
    var b0_after_3 = lease.as_span()[0]
    var b4_after_3 = lease.as_span()[4]
    lease.advance(99)
    var len_after_99 = len(lease)
    var empty_after_99 = lease.is_empty()
    lease^.release(rec)
    var active_after_rel1 = rec.active[3]
    var freed_after_rel1 = rec.freed

    # Consuming slice on clone (clamped & inverted checks)
    var narrowed_len = -1
    var narrowed_b0 = UInt8(0)
    var narrowed_b3 = UInt8(0)
    var inv_empty = False
    if clone_opt:
        var c = clone_opt.unsafe_take()
        var narrowed = c^.slice(1, 5)
        narrowed_len = len(narrowed)
        narrowed_b0 = narrowed.as_span()[0]
        narrowed_b3 = narrowed.as_span()[3]
        var empty_inv = narrowed^.slice(4, 2)
        inv_empty = empty_inv.is_empty()
        empty_inv^.release(rec)
    clone_opt^.deinit_assert_empty()
    var active_after_rel2 = rec.active[3]
    var freed_after_rel2 = rec.freed

    var sub_len = -1
    var sub_b0 = UInt8(0)
    var sub_b3 = UInt8(0)
    if sub_opt:
        var s = sub_opt.unsafe_take()
        sub_len = len(s)
        sub_b0 = s.as_span()[0]
        sub_b3 = s.as_span()[3]
        s^.release(rec)
    sub_opt^.deinit_assert_empty()

    assert_equal(orig_len, 8)
    assert_false(orig_empty)
    assert_true(has_clone)
    assert_equal(active_after_clone, 2)
    assert_equal(retained_after_clone, 1)
    assert_true(has_sub)
    assert_equal(active_after_sub, 3)
    assert_equal(len_after_neg, 8)
    assert_equal(len_after_3, 5)
    assert_equal(b0_after_3, UInt8(40))
    assert_equal(b4_after_3, UInt8(80))
    assert_equal(len_after_99, 0)
    assert_true(empty_after_99)
    assert_equal(active_after_rel1, 2)
    assert_equal(freed_after_rel1, 0)
    assert_equal(narrowed_len, 4)
    assert_equal(narrowed_b0, UInt8(20))
    assert_equal(narrowed_b3, UInt8(50))
    assert_true(inv_empty)
    assert_equal(active_after_rel2, 1)
    assert_equal(freed_after_rel2, 0)
    assert_equal(sub_len, 4)
    assert_equal(sub_b0, UInt8(30))
    assert_equal(sub_b3, UInt8(60))
    assert_equal(rec.active[3], 0)
    assert_equal(rec.freed, 1)
    _ = data


def test_io_error_classifiers_and_ring_profile_enum_13_6_12_9_11_1() raises:
    """13.6, 12.9, 11.1 regressions: 4B `IoError` classifiers (`NFILE`, transient/retryable)
    and native 1B Mojo 1.3 `__enum RingProfile`.
    """
    comptime assert size_of[IoError]() == 4
    comptime assert size_of[RingProfile]() == 1

    assert_equal(IoError.NFILE.code, Int32(-23))
    assert_equal(String(IoError.NFILE), "IoError(ENFILE)")

    # Transient accept errors
    assert_true(IoError.AGAIN.is_transient_accept_error())
    assert_true(IoError.INTR.is_transient_accept_error())
    assert_true(IoError.CONNABORTED.is_transient_accept_error())
    assert_true(IoError.CONNRESET.is_transient_accept_error())
    assert_true(IoError.MFILE.is_transient_accept_error())
    assert_true(IoError.NFILE.is_transient_accept_error())
    assert_true(IoError.NO_BUFS.is_transient_accept_error())
    assert_true(IoError.NOMEM.is_transient_accept_error())
    assert_false(IoError.OK.is_transient_accept_error())
    assert_false(IoError.INVAL.is_transient_accept_error())
    assert_false(IoError.BADF.is_transient_accept_error())
    assert_false(IoError.ADDRINUSE.is_transient_accept_error())
    assert_false(IoError.STOPPED.is_transient_accept_error())
    assert_false(IoError.CANCELED.is_transient_accept_error())

    # Transient & retryable classifiers
    assert_true(IoError.TIMED_OUT.is_transient())
    assert_true(IoError.RING_FULL.is_transient())
    assert_true(IoError.NETRESET.is_transient())
    assert_false(IoError.CONNREFUSED.is_transient())
    assert_true(IoError.CONNREFUSED.is_retryable())
    assert_true(IoError.TIMED_OUT.is_retryable())
    assert_true(IoError.NFILE.is_retryable())
    assert_false(IoError.STOPPED.is_retryable())
    assert_false(IoError.CANCELED.is_retryable())
    assert_false(IoError.INVAL.is_retryable())
    assert_false(IoError.EOF.is_retryable())
    assert_false(IoError.PERM.is_retryable())
    assert_false(IoError.OK.is_retryable())

    # Native __enum RingProfile
    assert_true(RingProfile.LOW_LATENCY == RingProfile.LOW_LATENCY)
    assert_true(RingProfile.LOW_LATENCY != RingProfile.THROUGHPUT)
    assert_equal(String(RingProfile.LOW_LATENCY), "RingProfile.LOW_LATENCY")
    assert_equal(String(RingProfile.THROUGHPUT), "RingProfile.THROUGHPUT")
    assert_equal(
        String(RingProfile.MINIMAL_MEMORY), "RingProfile.MINIMAL_MEMORY"
    )


struct _RandomThreadArgs:
    var out_val: MutPointer[UInt64, MutUntrackedOrigin]
    var err_code: MutPointer[Int32, MutUntrackedOrigin]

    def __init__(
        out self,
        out_val: MutPointer[UInt64, MutUntrackedOrigin],
        err_code: MutPointer[Int32, MutUntrackedOrigin],
    ):
        self.out_val = out_val
        self.err_code = err_code


def _random_thread_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_RandomThreadArgs]()
    try:
        var buf = Array[UInt8, 64](fill=UInt8(0))
        fill_random(Span(buf))
        var acc: UInt64 = random_u64()
        for i in range(64):
            acc ^= UInt64(buf[i]) << UInt64((i & 7) * 8)
        a[].out_val[] = acc
        a[].err_code[] = 0
    except e:
        a[].err_code[] = e.code
    return arg


def test_sys_csprng_fill_random_and_multithreaded_5_2() raises:
    """5.2 regression: thread-safe zero-TLS OS CSPRNG (`fill_random` / `random_u64`).
    """
    # Empty span is a valid no-op
    var empty = List[UInt8]()
    fill_random(Span(empty))

    # Consecutive 32-byte fills differ and contain non-zero entropy
    var b1 = Array[UInt8, 32](fill=UInt8(0))
    var b2 = Array[UInt8, 32](fill=UInt8(0))
    fill_random(Span(b1))
    fill_random(Span(b2))
    var any_nonzero = False
    var any_diff = False
    for i in range(32):
        if b1[i] != 0:
            any_nonzero = True
        if b1[i] != b2[i]:
            any_diff = True
    assert_true(any_nonzero, "fill_random returned all zeros")
    assert_true(any_diff, "two consecutive 32-byte fill_random calls collided")

    # Larger buffer (4096 bytes)
    var big = List[UInt8](length=4096, fill=UInt8(0))
    fill_random(Span(big))
    var big_nonzero = 0
    for i in range(4096):
        if big[i] != 0:
            big_nonzero += 1
    assert_true(big_nonzero > 3500)

    # random_u64 uniqueness
    var r1 = random_u64()
    var r2 = random_u64()
    assert_true(r1 != r2)

    # 4 concurrent OS threads invoking fill_random + random_u64 simultaneously
    var outs = Array[UInt64, 4](fill=UInt64(0))
    var errs = Array[Int32, 4](fill=Int32(-1))
    var targs = List[_RandomThreadArgs](capacity=4)
    for i in range(4):
        targs.append(
            _RandomThreadArgs(
                Pointer(to=outs[i]).unsafe_origin_cast[MutUntrackedOrigin](),
                Pointer(to=errs[i]).unsafe_origin_cast[MutUntrackedOrigin](),
            )
        )
    var threads = List[Thread](capacity=4)
    for i in range(4):
        threads.append(
            Thread.spawn(
                _random_thread_entry,
                Pointer(to=targs[i])
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin](),
            )
        )
    for i in range(4):
        _ = threads[i].join()
        assert_equal(errs[i], Int32(0))
    assert_true(outs[0] != outs[1] or outs[1] != outs[2])
    _ = targs^
    _ = outs
    _ = errs


struct _ParentStopReceiver(Receiver, StopTokenProvider):
    var box: MutPointer[_StopStatusBox, MutUntrackedOrigin]
    var parent_tok: StopToken

    def __init__(
        out self,
        box: MutPointer[_StopStatusBox, MutUntrackedOrigin],
        parent_tok: StopToken,
    ):
        self.box = box
        self.parent_tok = parent_tok.copy()

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        self.box[].values += 1
        forget_deinit(value^)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        self.box[].errors += 1

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.box[].stopped += 1

    def get_stop_token(self) -> StopToken:
        return self.parent_tok.copy()


def test_with_stop_token_forwards_parent_and_user_tokens_9_3() raises:
    """9.3 Bug B regression: `WithStopToken` must forward BOTH parent receiver's
    `StopTokenProvider` AND user `tok` (never shadowing parent cancellation).
    """
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)

    # Case 1: Parent token cancels inner SleepSender even when user token is active!
    var parent_src = StopSource()
    var user_src = StopSource()
    var st1 = _StopStatusBox()
    var op1 = WithStopToken(
        SleepSender(Duration.secs(10)), user_src.token()
    ).connect(
        _ParentStopReceiver(
            Pointer(to=st1).unsafe_origin_cast[MutUntrackedOrigin](),
            parent_src.token(),
        )
    )
    op1.start(worker)
    assert_false(env.wheel.is_empty())
    assert_true(parent_src.request_stop(worker))
    _drain_worker(worker)
    _ = op1
    assert_equal(st1.stopped, 1)
    assert_true(env.wheel.is_empty())

    # Case 2: User token cancels inner SleepSender while parent token remains unstopped!
    var parent_src2 = StopSource()
    var user_src2 = StopSource()
    var st2 = _StopStatusBox()
    var op2 = WithStopToken(
        SleepSender(Duration.secs(10)), user_src2.token()
    ).connect(
        _ParentStopReceiver(
            Pointer(to=st2).unsafe_origin_cast[MutUntrackedOrigin](),
            parent_src2.token(),
        )
    )
    op2.start(worker)
    assert_true(user_src2.request_stop(worker))
    _drain_worker(worker)
    _ = op2
    assert_equal(st2.stopped, 1)
    assert_true(env.wheel.is_empty())
    _ = parent_src
    _ = user_src
    _ = parent_src2
    _ = user_src2
    _ = env


# ===-----------------------------------------------------------------------===#
# Wave 2 Tests (3.3 Interval, 12.9 IoErrorContext, 13.3 perno.bytes,
# 13.4 perno.service)
# ===-----------------------------------------------------------------------===#


struct _U64Box(Defaultable):
    var values: Int
    var errors: Int
    var stopped: Int
    var last: UInt64

    def __init__(out self):
        self.values = 0
        self.errors = 0
        self.stopped = 0
        self.last = 0


struct _U64Receiver(Receiver):
    var box: MutPointer[_U64Box, MutUntrackedOrigin]

    def __init__(out self, box: MutPointer[_U64Box, MutUntrackedOrigin]):
        self.box = box

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        self.box[].values += 1
        comptime if T == UInt64:
            self.box[].last = rebind[UInt64](value)
        forget_deinit(value^)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        self.box[].errors += 1

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.box[].stopped += 1


def test_interval_drift_free_missed_ticks_stop_and_zero_alloc_3_3() raises:
    """3.3: Drift-free `Interval`, `MissedTickBehavior.{BURST,DELAY,SKIP}`,
    `StopToken` cancellation, and `alloc_spy == 0`.
    """
    var t0 = UInt64(10_000_000)
    var env = _LocalWorkerEnv(t0)
    var worker = _make_worker(env)
    var box = _U64Box()
    var bp = Pointer(to=box).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. Drift-free over 10 ticks even with non-TICK_NS-multiple period (1 ms).
    var period = Duration.ms(1)
    var iv = Interval.every(period)
    for k in range(10):
        var op = iv.tick().connect(_U64Receiver(bp))
        op.start(worker)
        if k == 0:
            # First tick completes immediately inline at t0.
            assert_equal(box.values, 1)
            assert_equal(box.last, t0)
        else:
            # Advance past wheel round-up by 2 * TICK_NS; schedule must NOT drift!
            env.now_ns = t0 + UInt64(k) * period.as_ns() + UInt64(2) * TICK_NS
            _ = env.wheel.advance(env.now_ns, worker)
            _drain_worker(worker)
            assert_equal(box.values, k + 1)
            assert_equal(box.last, t0 + UInt64(k) * period.as_ns())
        _ = op
    assert_equal(iv.ticks, UInt64(10))
    assert_equal(iv.next_deadline_ns, t0 + UInt64(10) * period.as_ns())
    assert_true(env.wheel.is_empty())

    # 2. MissedTickBehavior.BURST catches up all missed ticks inline.
    var p2 = Duration.ms(5)
    var iv_burst = Interval.starting_at(
        env.now_ns, p2, MissedTickBehavior.Burst
    )
    var base_b = env.now_ns
    var op_b0 = iv_burst.tick().connect(_U64Receiver(bp))
    op_b0.start(worker)
    _ = op_b0
    assert_equal(box.last, base_b)
    # Jump 3.5 periods late -> ticks at +1p, +2p, +3p all fire immediately inline!
    env.now_ns = base_b + UInt64(3) * p2.as_ns() + p2.as_ns() // 2
    for j in range(1, 4):
        var op_bj = iv_burst.tick().connect(_U64Receiver(bp))
        op_bj.start(worker)
        _ = op_bj
        assert_equal(box.last, base_b + UInt64(j) * p2.as_ns())
    assert_equal(iv_burst.next_deadline_ns, base_b + UInt64(4) * p2.as_ns())

    # 3. MissedTickBehavior.DELAY restarts schedule from late `now_ns + period`.
    var iv_delay = Interval.starting_at(
        env.now_ns, p2, MissedTickBehavior.Delay
    )
    var base_d = env.now_ns
    env.now_ns = base_d + UInt64(3) * p2.as_ns() + UInt64(777)
    var op_d = iv_delay.tick().connect(_U64Receiver(bp))
    op_d.start(worker)
    _ = op_d
    assert_equal(box.last, base_d)
    assert_equal(iv_delay.next_deadline_ns, env.now_ns + p2.as_ns())

    # 4. MissedTickBehavior.SKIP drops missed ticks and stays grid-aligned.
    var iv_skip = Interval.starting_at(env.now_ns, p2, MissedTickBehavior.Skip)
    var base_s = env.now_ns
    env.now_ns = base_s + UInt64(3) * p2.as_ns() + UInt64(100)
    var op_s = iv_skip.tick().connect(_U64Receiver(bp))
    op_s.start(worker)
    _ = op_s
    assert_equal(box.last, base_s)
    assert_equal(iv_skip.next_deadline_ns, base_s + UInt64(4) * p2.as_ns())
    assert_equal(String(MissedTickBehavior.BURST), "MissedTickBehavior.BURST")
    assert_equal(String(MissedTickBehavior.DELAY), "MissedTickBehavior.DELAY")
    assert_equal(String(MissedTickBehavior.SKIP), "MissedTickBehavior.SKIP")

    # 5. StopToken cancels an in-flight tick cleanly.
    var src = StopSource()
    var iv_stop = Interval.starting_at(
        env.now_ns + Duration.secs(5).as_ns(), Duration.secs(5)
    )
    var prev_stopped = box.stopped
    var op_stp = (iv_stop.tick() | with_stop_token(src.token())).connect(
        _U64Receiver(bp)
    )
    op_stp.start(worker)
    assert_false(env.wheel.is_empty())
    assert_true(src.request_stop(worker))
    _drain_worker(worker)
    _ = op_stp
    assert_equal(box.stopped, prev_stopped + 1)
    assert_true(env.wheel.is_empty())

    # 6. Zero heap allocations (`alloc_spy == 0`) over 200 ticks!
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)
    var iv_fast = Interval(Duration.ms(1))
    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()
    for _ in range(200):
        var op_f = iv_fast.tick().connect(_U64Receiver(bp))
        op_f.start(worker)
        if not env.wheel.is_empty():
            env.now_ns = iv_fast.next_deadline_ns + TICK_NS
            _ = env.wheel.advance(env.now_ns, worker)
            _drain_worker(worker)
        _ = op_f
    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        assert_equal(
            allocs,
            UInt64(0),
            String(t"Interval.tick allocated {allocs} times on heap!"),
        )
    assert_equal(iv_fast.ticks, UInt64(200))
    _ = src
    _ = box
    _ = env


def test_io_error_context_cold_path_12_9() raises:
    """12.9: `IoError` stays strictly 4 bytes; cold `IoErrorContext` formats cleanly.
    """
    assert_equal(size_of[IoError](), 4)
    var ctx = IoError.MFILE.with_context(
        "accept", fd=7, shard_id=2, detail="fd table full"
    )
    assert_equal(
        String(ctx), "accept(fd=7, shard=2): IoError(EMFILE) [fd table full]"
    )
    assert_true(ctx.is_transient())
    assert_true(ctx.is_retryable())

    var ctx_min = IoError.CONNREFUSED.with_context("connect")
    assert_equal(String(ctx_min), "connect(): IoError(ECONNREFUSED)")
    assert_false(ctx_min.is_transient())
    assert_true(ctx_min.is_retryable())

    var ctx_shard_only = IoError.BADF.with_context("close", shard_id=0)
    assert_equal(String(ctx_shard_only), "close(shard=0): IoError(EBADF)")
    assert_false(ctx_shard_only.is_retryable())
    assert_equal(String(ctx_shard_only.to_error()), String(ctx_shard_only))


def test_perno_bytes_zero_copy_slice_mut_and_buf_chain_13_3() raises:
    """13.3: `Bytes` O(1) refcounted slicing, `BytesMut` split/freeze, and `BufChain` iovecs.
    """
    # 1. Static Bytes: zero refcount, zero heap allocations on slice/split/copy.
    var st = Bytes.from_static("hello world!")
    assert_true(st.is_static())
    assert_equal(st.ref_count(), 0)
    assert_equal(len(st), 12)
    var st_hi = st.slice(0, 5)
    assert_equal(st_hi, Bytes.from_static("hello"))

    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)
    var owned = Bytes.copy_from("0123456789abcdef")
    assert_false(owned.is_static())
    assert_true(owned.is_unique())
    assert_equal(owned.ref_count(), 1)

    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()
    for _ in range(200):
        var c1 = owned.copy()
        var c2 = c1.split_to(6)
        var c3 = c1.split_off(4)
        c2.advance(2)
        c3.truncate(3)
        assert_equal(len(c2), 4)
        assert_equal(len(c1), 4)
        assert_equal(len(c3), 3)
        assert_equal(owned.ref_count(), 4)
        _ = c1
        _ = c2
        _ = c3
    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        assert_equal(
            allocs,
            UInt64(0),
            String(t"Bytes copy/slice/split allocated {allocs} times!"),
        )
    assert_equal(owned.ref_count(), 1)
    assert_true(owned.is_unique())

    # 2. BytesMut: grow, put_u16_be/put_u32_be, disjoint split_to/split_off, O(1) freeze, front reclaim.
    var bm = BytesMut(capacity=8)
    bm.extend("HEADER")
    bm.put_u16_be(UInt16(0x0102))
    bm.put_u32_be(UInt32(0x03040506))
    assert_equal(len(bm), 12)
    var hdr = bm.split_to(6)
    var hdr_b = hdr^.freeze()
    assert_equal(hdr_b, Bytes.from_static("HEADER"))
    assert_equal(hdr_b.ref_count(), 2)  # shared with `bm`
    var body_b = bm^.freeze()
    assert_equal(len(body_b), 6)
    assert_equal(body_b[0], UInt8(0x01))
    assert_equal(body_b[1], UInt8(0x02))
    assert_equal(body_b[5], UInt8(0x06))
    assert_equal(body_b.ref_count(), 2)
    _ = hdr_b^
    assert_equal(body_b.ref_count(), 1)

    # Unique block front-reclaim avoids reallocation after advance().
    var bm2 = BytesMut(capacity=16)
    bm2.extend("0123456789ab")
    var orig_blk = bm2._block
    bm2.advance(10)
    bm2.extend("CDEFGHIJ")
    assert_equal(bm2._block, orig_blk)
    assert_equal(bm2^.freeze(), Bytes.from_static("abCDEFGHIJ"))

    # 3. BufChain: iovec filling and partial-write advance across segments.
    var chain = BufChain()
    chain.push(Bytes.from_static("HTTP/1.1 200 OK\r\n"))
    chain.push(Bytes.copy_from("Content-Length: 4\r\n\r\n"))
    var tail_mut = BytesMut(capacity=4)
    tail_mut.extend("PING")
    chain.push(tail_mut^)
    assert_equal(chain.segment_count(), 3)
    assert_equal(len(chain), 17 + 21 + 4)

    var iovs = Array[iovec, 4]()
    var n_iov = chain.fill_iovecs(
        iovs.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), 4
    )
    assert_equal(n_iov, 3)
    assert_equal(Int(iovs[0].iov_len), 17)
    assert_equal(Int(iovs[1].iov_len), 21)
    assert_equal(Int(iovs[2].iov_len), 4)

    # Simulate partial writev consuming 10 bytes (inside seg 0), then 25 bytes (across seg 0+1).
    chain.advance(10)
    assert_equal(chain.segment_count(), 3)
    assert_equal(len(chain), 32)
    chain.advance(25)
    assert_equal(chain.segment_count(), 2)
    assert_equal(len(chain), 7)
    assert_equal(chain.to_bytes(), Bytes.from_static("\n\r\nPING"))
    chain.advance(7)
    assert_true(chain.is_empty())
    assert_equal(chain.segment_count(), 0)


struct _IoEchoIntService(Defaultable, Deinitable, Service):
    """Custom polymorphic `Service` exercising explicit `mut io: I`."""

    comptime Request = Int
    comptime Response = Int
    comptime Error = IoError

    var calls: Int

    def __init__(out self):
        self.calls = 0

    def call[
        I: Io
    ](mut self, mut io: I, var req: Int, tok: StopToken) raises IoError -> Int:
        if tok.stop_requested():
            raise IoError.STOPPED
        if req < 0:
            raise IoError.INVAL
        self.calls += 1
        return req * 3 + (1 if io.io_is_simulated() else 0)


def _svc_double(var x: Int) -> Int:
    return x * 2


def _svc_add5(var x: Int) -> Int:
    return x + 5


def _svc_sub1(var x: Int) -> Int:
    return x - 1


def _svc_err_to_int(var e: IoError) -> Int:
    return Int(e.code)


def _svc_try_pos(var x: Int, tok: StopToken) raises IoError -> Int:
    if tok.stop_requested():
        raise IoError.STOPPED
    if x == 0:
        raise IoError.AGAIN
    return x + 100


def test_perno_service_zero_vtable_composition_and_zero_alloc_13_4() raises:
    """13.4: Zero-vtable, zero-TLS `Service` & `Layer` composable via `|` (`alloc_spy == 0`).
    """
    var io = EagerIo()
    var req_seen = 0
    var resp_seen = 0
    var req_p = Pointer(to=req_seen).unsafe_origin_cast[MutUntrackedOrigin]()
    var resp_p = Pointer(to=resp_seen).unsafe_origin_cast[MutUntrackedOrigin]()

    def _on_req(r: Int) {imm req_p}:
        req_p[] += r

    def _on_resp(r: Int) {imm resp_p}:
        resp_p[] += r

    # 1. Pipe composition: svc | map_request | map_response | observe | stop_check
    var svc = (
        service_fn(_svc_double)
        | map_request(_svc_add5)
        | map_response(_svc_sub1)
        | observe(_on_req, _on_resp)
        | stop_check()
    )
    # call(10): add5(10)=15 -> double(15)=30 -> sub1(30)=29
    assert_equal(svc.call(io, 10, StopToken()), 29)
    assert_equal(req_seen, 10)
    assert_equal(resp_seen, 29)

    # 2. StopToken cancellation short-circuits before inner service.
    var stop_src = StopSource()
    var env = _LocalWorkerEnv(UInt64(1_000))
    var worker = _make_worker(env)
    _ = stop_src.request_stop(worker)
    var got_stopped = False
    try:
        _ = svc.call(io, 99, stop_src.token())
    except err:
        got_stopped = err == IoError.STOPPED
    assert_true(got_stopped)
    assert_equal(req_seen, 10)  # observer & inner not invoked when stopped

    # 3. Layer | Layer -> StackLayer & ServiceBuilder & IdentityLayer
    var stack = (
        IdentityLayer() | map_request(_svc_add5) | map_response(_svc_sub1)
    )
    var svc2 = _IoEchoIntService() | stack^
    assert_equal(svc2.call(io, 4, StopToken()), 26)  # (4+5)*3 - 1 = 26

    var svc3 = (
        ServiceBuilder()
        .layer(map_request(_svc_add5))
        .layer(map_error(_svc_err_to_int))
        .service(try_service_fn(_svc_try_pos))
    )
    assert_equal(svc3.call(io, 2, StopToken()), 107)
    var mapped_err = 0
    try:
        _ = svc3.call(io, -5, StopToken())  # -5 + 5 = 0 -> IoError.AGAIN
    except code:
        mapped_err = code
    assert_equal(mapped_err, Int(IoError.AGAIN.code))

    # 4. Zero heap allocations (`alloc_spy == 0`) over 500 composed calls!
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)
    if spy_active:
        if thread_spy:
            dl.get_function[NoneType]("perno_alloc_spy_thread_reset")()
        else:
            dl.get_function[NoneType]("perno_alloc_spy_reset")()
    var acc = 0
    for i in range(500):
        acc += svc.call(io, i, StopToken())
    if spy_active:
        var allocs = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        )() if thread_spy else dl.get_function[UInt64](
            "perno_alloc_spy_count"
        )()
        assert_equal(
            allocs,
            UInt64(0),
            String(t"Composed Service.call allocated {allocs} times!"),
        )
    assert_true(acc > 0)
    _ = stop_src
    _ = env


struct _P01DelayedStopArgs:
    var src_ptr: MutPointer[StopSource, MutUntrackedOrigin]
    var go_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var delay_ms: Int
    var foreign_timers_after: MutPointer[Atomic[Int], MutUntrackedOrigin]

    def __init__(
        out self,
        src_ptr: MutPointer[StopSource, MutUntrackedOrigin],
        go_flag: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
        delay_ms: Int,
        foreign_timers_after: MutPointer[Atomic[Int], MutUntrackedOrigin],
    ):
        self.src_ptr = src_ptr
        self.go_flag = go_flag
        self.delay_ms = delay_ms
        self.foreign_timers_after = foreign_timers_after


def _p01_foreign_shard_stop_thread(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_P01DelayedStopArgs]()
    var foreign_shard = CoreShard(shard_id=UInt16(1))
    var foreign_wh = foreign_shard.worker_handle()
    while a[].go_flag[].load[ordering=Ordering.acquire]() == 0:
        cpu_relax()
    if a[].delay_ms > 0:
        sleep(Float64(a[].delay_ms) / 1000.0)
    _ = a[].src_ptr[].request_stop(foreign_wh)
    a[].foreign_timers_after[].store[ordering=Ordering.release](
        foreign_shard.active_timers()
    )
    _ = foreign_shard^
    return arg


def _p01_pin[T: AnyType](mut val: T):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=val).unsafe_bitcast[NoneType]())


def test_p0_1_cross_thread_stop_sleep_interval_with_timeout_and_guard() raises:
    """P0-1 regression: cross-thread `StopSource.request_stop(foreign_shard_wh)`
    marshals safely onto the owning `CoreShard` without racing on plain flags or
    touching a foreign `TimingWheel` across `SleepSender`, `Interval.tick()`,
    `WithTimeout`, and `TimeoutStopGuard`.
    """
    var shard = CoreShard(shard_id=UInt16(0))

    # 1. SleepSender cancelled from a foreign CoreShard thread.
    var src1 = StopSource()
    var go1 = Atomic[UInt8](0)
    var ft1 = Atomic[Int](-1)
    var args1 = _P01DelayedStopArgs(
        Pointer(to=src1).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=go1).unsafe_origin_cast[MutUntrackedOrigin](),
        5,
        Pointer(to=ft1).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var th1 = Thread.spawn(
        _p01_foreign_shard_stop_thread,
        Pointer(to=args1)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go1.store[ordering=Ordering.release](UInt8(1))
    var got_stopped1 = False
    try:
        _ = shard.block_on(
            SleepSender(Duration.secs(5)) | with_stop_token(src1.token())
        )
    except err:
        assert_true("STOPPED" in String(err))
        got_stopped1 = True
    _ = th1.join()
    assert_true(got_stopped1)
    assert_equal(shard.active_timers(), 0)
    assert_equal(ft1.load[ordering=Ordering.acquire](), 0)
    _p01_pin(args1)
    _p01_pin(go1)
    _p01_pin(ft1)
    _p01_pin(src1)

    # 2. Interval.tick() cancelled from a foreign CoreShard thread.
    var iv = Interval(Duration.secs(5))
    _ = shard.block_on(iv.tick())  # consume immediate first tick
    var src2 = StopSource()
    var go2 = Atomic[UInt8](0)
    var ft2 = Atomic[Int](-1)
    var args2 = _P01DelayedStopArgs(
        Pointer(to=src2).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=go2).unsafe_origin_cast[MutUntrackedOrigin](),
        5,
        Pointer(to=ft2).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var th2 = Thread.spawn(
        _p01_foreign_shard_stop_thread,
        Pointer(to=args2)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go2.store[ordering=Ordering.release](UInt8(1))
    var got_stopped2 = False
    try:
        _ = shard.block_on(iv.tick() | with_stop_token(src2.token()))
    except err:
        assert_true("STOPPED" in String(err))
        got_stopped2 = True
    _ = th2.join()
    assert_true(got_stopped2)
    assert_equal(shard.active_timers(), 0)
    assert_equal(ft2.load[ordering=Ordering.acquire](), 0)
    _p01_pin(args2)
    _p01_pin(go2)
    _p01_pin(ft2)
    _p01_pin(src2)

    # 3. WithTimeout cancelled from a foreign CoreShard thread (STOPPED, not TIMED_OUT).
    var src3 = StopSource()
    var go3 = Atomic[UInt8](0)
    var ft3 = Atomic[Int](-1)
    var args3 = _P01DelayedStopArgs(
        Pointer(to=src3).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=go3).unsafe_origin_cast[MutUntrackedOrigin](),
        5,
        Pointer(to=ft3).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var th3 = Thread.spawn(
        _p01_foreign_shard_stop_thread,
        Pointer(to=args3)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go3.store[ordering=Ordering.release](UInt8(1))
    var got_stopped3 = False
    try:
        _ = shard.block_on(
            WithTimeout(SleepSender(Duration.secs(5)), Duration.secs(4))
            | with_stop_token(src3.token())
        )
    except err:
        assert_true("STOPPED" in String(err))
        got_stopped3 = True
    _ = th3.join()
    assert_true(got_stopped3)
    assert_equal(shard.active_timers(), 0)
    assert_equal(ft3.load[ordering=Ordering.acquire](), 0)
    _p01_pin(args3)
    _p01_pin(go3)
    _p01_pin(ft3)
    _p01_pin(src3)

    # 4. TimeoutStopGuard armed on shard 0 cancelled from foreign shard 1 thread.
    var src4 = StopSource()
    var go4 = Atomic[UInt8](0)
    var ft4 = Atomic[Int](-1)
    var args4 = _P01DelayedStopArgs(
        Pointer(to=src4).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=go4).unsafe_origin_cast[MutUntrackedOrigin](),
        5,
        Pointer(to=ft4).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var tg = TimeoutStopGuard()
    var wh_a = shard.worker_handle()
    assert_true(tg.arm(wh_a, Duration.secs(5), src4.token()))
    assert_equal(shard.active_timers(), 1)
    var th4 = Thread.spawn(
        _p01_foreign_shard_stop_thread,
        Pointer(to=args4)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go4.store[ordering=Ordering.release](UInt8(1))
    var got_stopped4 = False
    try:
        _ = shard.block_on(
            SleepSender(Duration.secs(5)) | with_stop_token(tg.token())
        )
    except err:
        assert_true("STOPPED" in String(err))
        got_stopped4 = True
    wh_a = shard.worker_handle()
    tg.disarm(wh_a)
    _ = th4.join()
    assert_true(got_stopped4)
    assert_true(tg.was_outer_stopped())
    assert_false(tg.was_timed_out())
    assert_equal(shard.active_timers(), 0)
    assert_equal(ft4.load[ordering=Ordering.acquire](), 0)
    _p01_pin(tg)
    _p01_pin(args4)
    _p01_pin(go4)
    _p01_pin(ft4)
    _p01_pin(src4)

    # 5. Concurrent timer-expiry vs foreign-stop race (24 rounds) + TimeoutStopGuard
    #    disarm vs foreign-stop race (24 rounds) verifying zero UAF / zero races.
    for _ in range(24):
        var rsrc = StopSource()
        var rgo = Atomic[UInt8](0)
        var rft = Atomic[Int](-1)
        var rargs = _P01DelayedStopArgs(
            Pointer(to=rsrc).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=rgo).unsafe_origin_cast[MutUntrackedOrigin](),
            0,
            Pointer(to=rft).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var rth = Thread.spawn(
            _p01_foreign_shard_stop_thread,
            Pointer(to=rargs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        rgo.store[ordering=Ordering.release](UInt8(1))
        try:
            _ = shard.block_on(
                SleepSender(Duration.us(300)) | with_stop_token(rsrc.token())
            )
        except _:
            pass
        _ = rth.join()
        assert_equal(shard.active_timers(), 0)
        _p01_pin(rargs)
        _p01_pin(rgo)
        _p01_pin(rft)
        _p01_pin(rsrc)

    for _ in range(24):
        var gsrc = StopSource()
        var ggo = Atomic[UInt8](0)
        var gft = Atomic[Int](-1)
        var gargs = _P01DelayedStopArgs(
            Pointer(to=gsrc).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=ggo).unsafe_origin_cast[MutUntrackedOrigin](),
            0,
            Pointer(to=gft).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var rtg = TimeoutStopGuard()
        var gwh = shard.worker_handle()
        assert_true(rtg.arm(gwh, Duration.ms(50), gsrc.token()))
        var gth = Thread.spawn(
            _p01_foreign_shard_stop_thread,
            Pointer(to=gargs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        ggo.store[ordering=Ordering.release](UInt8(1))
        for _ in range(64):
            cpu_relax()
        gwh = shard.worker_handle()
        rtg.disarm(gwh)
        _ = gth.join()
        assert_equal(shard.active_timers(), 0)
        _p01_pin(rtg)
        _p01_pin(gargs)
        _p01_pin(ggo)
        _p01_pin(gft)
        _p01_pin(gsrc)

    _ = shard^


comptime _BurstNextFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], mut WorkerHandle
) thin -> None


def _burst_interval_next_trampoline(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
):
    ctx.unsafe_bitcast[_BurstIntervalState]()[].start_next(worker)


struct _BurstIntervalRecv(Receiver):
    var ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var next_fn: _BurstNextFn

    def __init__(
        out self,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        next_fn: _BurstNextFn,
    ):
        self.ctx = ctx
        self.next_fn = next_fn

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var dl = (
            Pointer(to=value).unsafe_bitcast[UInt64]().unsafe_take_pointee()
        )
        forget_deinit(value^)
        var st = self.ctx.unsafe_bitcast[_BurstIntervalState]()
        var d = Int(worker.inline_depth)
        if d > st[].max_depth:
            st[].max_depth = d
        st[].last_deadline = dl
        st[].ticks += 1
        if st[].ticks < st[].target:
            self.next_fn(self.ctx, worker)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        _ = err^

    def set_stopped(deinit self, mut worker: WorkerHandle):
        pass


struct _BurstIntervalState(Deinitable, not Movable):
    comptime _Op = IntervalTickOp[MutUnsafeUntrackedOrigin, _BurstIntervalRecv]

    var iv: MutPointer[Interval, MutUnsafeUntrackedOrigin]
    var slot0: PinnedSlot[Self._Op]
    var slot1: PinnedSlot[Self._Op]
    var has_slot0: Bool
    var has_slot1: Bool
    var ticks: Int
    var target: Int
    var max_depth: Int
    var last_deadline: UInt64

    def __init__(
        out self,
        iv: MutPointer[Interval, MutUnsafeUntrackedOrigin],
        target: Int,
    ):
        self.iv = iv
        self.slot0 = PinnedSlot[Self._Op]()
        self.slot1 = PinnedSlot[Self._Op]()
        self.has_slot0 = False
        self.has_slot1 = False
        self.ticks = 0
        self.target = target
        self.max_depth = 0
        self.last_deadline = 0

    def __deinit__(deinit self):
        if self.has_slot0:
            self.slot0^.unsafe_deinit()
        else:
            self.slot0^.unsafe_forget()
        if self.has_slot1:
            self.slot1^.unsafe_deinit()
        else:
            self.slot1^.unsafe_forget()

    @inline(.never)
    def start_next(mut self, mut worker: WorkerHandle):
        var st_opaque = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var iv_ptr = self.iv

        def _mk_op() {imm iv_ptr, imm st_opaque} -> Self._Op:
            return Self._Op(
                iv_ptr,
                _BurstIntervalRecv(st_opaque, _burst_interval_next_trampoline),
            )

        if (self.ticks & 1) == 0:
            if self.has_slot0:
                self.slot0.unsafe_ptr().unsafe_deinit_pointee()
                self.has_slot0 = False
            self.slot0.unsafe_write(init_with=_mk_op)
            self.has_slot0 = True
            self.slot0.unsafe_ptr()[].start(worker)
        else:
            if self.has_slot1:
                self.slot1.unsafe_ptr().unsafe_deinit_pointee()
                self.has_slot1 = False
            self.slot1.unsafe_write(init_with=_mk_op)
            self.has_slot1 = True
            self.slot1.unsafe_ptr()[].start(worker)


def test_interval_zero_delay_burst_trampoline_guard() raises:
    """P3-1 regression: `IntervalTickOp.start` defers via `INLINE_DEPTH_LIMIT` trampoline on `delay == 0` bursts.
    """
    # Also verify ParkState lives in perno.core.waker and unbound standalone WorkerHandle has None ptrs.
    assert_equal(size_of[ParkState](), 1)
    assert_equal(
        ParkState.from_raw(ParkState.PARKED.raw_value()), ParkState.PARKED
    )
    var unbound = WorkerHandle.standalone()
    assert_false(Bool(unbound.shard_ptr))
    assert_false(Bool(unbound.now_ns_ptr))
    assert_equal(unbound.now_ns(), UInt64(0))
    assert_true(unbound.is_standalone())

    # 1. Shard-backed worker: 256 zero-delay burst ticks must cap inline_depth at INLINE_DEPTH_LIMIT.
    var env = _LocalWorkerEnv(Duration.ms(0).as_ns())
    var wh = _make_worker(env)
    var iv = Interval.starting_at(
        Duration.ms(1).as_ns(), Duration.ms(1), MissedTickBehavior.BURST
    )
    env.now_ns = Duration.ms(500).as_ns()  # 500 ticks overdue => delay == 0

    var iv_ptr = Pointer(to=iv).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var st = _BurstIntervalState(iv_ptr, 256)

    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)
    if spy_active:
        var reset_fn = dl.get_function[NoneType](
            "perno_alloc_spy_thread_reset"
        ) if thread_spy else dl.get_function[NoneType]("perno_alloc_spy_reset")
        var count_fn = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        ) if thread_spy else dl.get_function[UInt64]("perno_alloc_spy_count")
        reset_fn()
        st.start_next(wh)
        _drain_worker(wh)
        assert_equal(count_fn(), UInt64(0))
    else:
        st.start_next(wh)
        _drain_worker(wh)

    assert_equal(st.ticks, 256)
    assert_equal(st.max_depth, Int(INLINE_DEPTH_LIMIT))
    assert_equal(Int(wh.inline_depth), 0)
    assert_equal(st.last_deadline, Duration.ms(256).as_ns())
    _ = st^
    _ = iv
    _ = env

    # 2. Standalone worker: 256 zero-delay burst ticks must drain iteratively with 0 allocs.
    var now_ns: UInt64 = Duration.ms(500).as_ns()
    var swh = WorkerHandle.standalone(Pointer(to=now_ns))
    var iv2 = Interval.starting_at(
        Duration.ms(1).as_ns(), Duration.ms(1), MissedTickBehavior.BURST
    )
    var iv2_ptr = Pointer(to=iv2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var st2 = _BurstIntervalState(iv2_ptr, 256)
    st2.start_next(swh)
    assert_equal(st2.ticks, 256)
    assert_equal(st2.max_depth, Int(INLINE_DEPTH_LIMIT))
    assert_equal(Int(swh.inline_depth), 0)
    assert_false(swh._has_standalone_queue)
    assert_false(Bool(swh.shard_ptr))
    _ = st2^
    _ = iv2
    _ = now_ns


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
