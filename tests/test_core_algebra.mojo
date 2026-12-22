"""Comprehensive tests for Layer-0 P2300 `|` / `&` / `group(...)` operator algebra."""

from std.benchmark import keep
from std.builtin.rebind import downcast, rebind_var
from std.ffi import OwnedDLHandle
from std.io import IOError, IOErrorKind
from std.memory import (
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
from std.sys.info import size_of
from std.testing import assert_equal, assert_false, assert_true, TestSuite

from perno.core.algebra import (
    ComposableSender,
    GroupSender,
    PipeSender,
    SenderAdaptor,
    group,
    let_value,
    let_value_spread,
    pipe,
    sender_group,
    then,
    then_spread,
    when_all,
    with_stop_token,
    with_timeout,
)
from perno.core.combinators import (
    IoSelect,
    Just,
    JustError,
    LetValue,
    SelectValue,
    SleepSender,
    Then,
    WhenAll,
)
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    IntrusiveOpQueue,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
    verify_header_abi,
)
from perno.core.linear import BufLease
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import (
    BufferRecycler,
    LinearCancelable,
    OperationState,
    Receiver,
    Send,
    SendInt,
    SendStaticString,
    SendValue,
    Sender,
    io_error_kind,
    is_structurally_send,
    to_std_io_error,
)
from perno.core.trampoline import dispatch_deferred
from perno.mem.wheel import TimingWheel
from support.alloc_spy_guard import assert_alloc_spy_required


# ===-----------------------------------------------------------------------===#
# Minimal local worker + timing wheel harness (zero heap allocs)
# ===-----------------------------------------------------------------------===#


struct _LocalEnv(not Movable):
    var lifo_slot: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var fifo_queue: IntrusiveOpQueue
    var wheel: TimingWheel
    var now_ns: UInt64

    def __init__(out self, start_ns: UInt64 = 1_000_000):
        self.lifo_slot = None
        self.fifo_queue = IntrusiveOpQueue()
        self.wheel = TimingWheel(start_ns)
        self.now_ns = start_ns


def _env_push_lifo(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var env = shard.unsafe_bitcast[_LocalEnv]()
    if case .some(prev) = env[].lifo_slot:
        env[].fifo_queue.push_back(prev)
    env[].lifo_slot = op


def _env_push_fifo(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var env = shard.unsafe_bitcast[_LocalEnv]()
    env[].fifo_queue.push_back(op)


def _env_schedule_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
    delay_ns: UInt64,
):
    var env = shard.unsafe_bitcast[_LocalEnv]()
    if case .some(hdr) = node[].header:
        env[].wheel.insert(node, hdr, delay_ns, env[].now_ns)


def _env_cancel_timer(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
):
    var env = shard.unsafe_bitcast[_LocalEnv]()
    env[].wheel.cancel(node)


def _make_worker(mut env: _LocalEnv) -> WorkerHandle:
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


def _drain(mut worker: WorkerHandle):
    guard case .some(sp) = worker.shard_ptr else:
        return
    var env = sp.unsafe_bitcast[_LocalEnv]()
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
# Test Receivers, Senders, and Adaptors
# ===-----------------------------------------------------------------------===#


struct _Outcome(Movable):
    var values: Int
    var errors: Int
    var stopped: Int
    var last_val: Int
    var last_err: Int32

    def __init__(out self):
        self.values = 0
        self.errors = 0
        self.stopped = 0
        self.last_val = -1
        self.last_err = 0


struct _OutcomeRecv(Receiver):
    var out_ptr: MutPointer[_Outcome, MutUntrackedOrigin]

    def __init__(out self, out_ptr: MutPointer[_Outcome, MutUntrackedOrigin]):
        self.out_ptr = out_ptr

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        self.out_ptr[].values += 1
        comptime if T == Int:
            self.out_ptr[].last_val = rebind_var[Int](value^)
        else:
            forget_deinit(value^)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        self.out_ptr[].errors += 1
        comptime if E == IoError:
            self.out_ptr[].last_err = rebind_var[IoError](err^).code

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.out_ptr[].stopped += 1


struct _NoneRecv(Receiver):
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


struct _MockRecycler(BufferRecycler):
    var count: Int
    var last_bgid: UInt16
    var last_bid: UInt16
    var sum_bids: Int

    def __init__(out self):
        self.count = 0
        self.last_bgid = 0
        self.last_bid = 0
        self.sum_bids = 0

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self.count += 1
        self.last_bgid = bgid
        self.last_bid = bid
        self.sum_bids += Int(bid)


struct _LeaseRecv(Receiver):
    var rec: MutPointer[_MockRecycler, MutUntrackedOrigin]
    var observed_len: MutPointer[Int, MutUntrackedOrigin]

    def __init__(
        out self,
        rec: MutPointer[_MockRecycler, MutUntrackedOrigin],
        observed_len: MutPointer[Int, MutUntrackedOrigin],
    ):
        self.rec = rec
        self.observed_len = observed_len

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime assert T == BufLease
        var lease = rebind_var[BufLease](value^)
        self.observed_len[] = lease.len
        lease^.release(self.rec[])

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        pass

    def set_stopped(deinit self, mut worker: WorkerHandle):
        pass


struct _PinnedChildOp[R: Receiver](not Movable, OperationState):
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
        self.receiver^.unsafe_forget()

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
        var sp = op.unsafe_bitcast[Self]()
        sp[].header.state = OpStateCode.DONE
        if sp[].has_recv:
            sp[].has_recv = False
            var r = sp[].receiver.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, Int(res) + 100)


struct _PinnedChildSender(ComposableSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _PinnedChildOp[R]

    var base: Int

    def __init__(out self, base: Int):
        self.base = base

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](receiver^, self.base)


struct _ManualCtrl(Movable):
    var op_ptr: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var finished: Bool

    def __init__(out self):
        self.op_ptr = None
        self.finished = False


struct _ManualOp[R: Receiver](not Movable, OperationState):
    var header: IntrusiveOpHeader
    var receiver: MaybeUninit[Self.R]
    var has_recv: Bool
    var ctrl: MutPointer[_ManualCtrl, MutUntrackedOrigin]
    var result_val: Int

    def __init__(
        out self,
        var receiver: Self.R,
        ctrl: MutPointer[_ManualCtrl, MutUntrackedOrigin],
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
        self.receiver^.unsafe_forget()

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
        var sp = op.unsafe_bitcast[Self]()
        sp[].ctrl[].finished = True
        sp[].header.state = OpStateCode.DONE
        if sp[].has_recv:
            sp[].has_recv = False
            var r = sp[].receiver.unsafe_ptr().unsafe_take_pointee()
            if res < 0:
                r^.set_error(worker, IoError(res))
            else:
                r^.set_value(worker, sp[].result_val)


struct _ManualSender(ComposableSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _ManualOp[R]

    var ctrl: MutPointer[_ManualCtrl, MutUntrackedOrigin]
    var result_val: Int

    def __init__(
        out self,
        ctrl: MutPointer[_ManualCtrl, MutUntrackedOrigin],
        result_val: Int,
    ):
        self.ctrl = ctrl
        self.result_val = result_val

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](receiver^, self.ctrl, self.result_val)


# Stop-aware delayed BufLease sender (models RecvBufferedSender for linear + StopToken tests)
struct _StopAwareLeaseOp[R: Receiver](not Movable, OperationState):
    var _header: IntrusiveOpHeader
    var _recv: MaybeUninit[Self.R]
    var _timer: TimerNode
    var _delay_ns: UInt64
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _raw: MutPointer[UInt8, MutUntrackedOrigin]
    var _bid: UInt16
    var _len: Int
    var _canceled_counter: MutPointer[Int, MutUntrackedOrigin]
    var _has_recv: Bool
    var _done: Bool

    def __init__(
        out self,
        delay_ns: UInt64,
        raw: MutPointer[UInt8, MutUntrackedOrigin],
        bid: UInt16,
        length: Int,
        canceled_counter: MutPointer[Int, MutUntrackedOrigin],
        var recv: Self.R,
    ):
        self._header = IntrusiveOpHeader(OpKind.TIMEOUT, Self._on_timer)
        self._recv = MaybeUninit[Self.R](recv^)
        self._timer = TimerNode()
        self._delay_ns = delay_ns
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._raw = raw
        self._bid = bid
        self._len = length
        self._canceled_counter = canceled_counter
        self._has_recv = True
        self._done = False

    @staticmethod
    def _on_timer(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        if sp[]._done:
            return
        sp[]._done = True
        sp[]._header.state = OpStateCode.DONE
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if sp[]._has_recv:
            sp[]._has_recv = False
            var lease = BufLease(
                UInt16(9), sp[]._bid, sp[]._raw, sp[]._len, UInt32(0)
            )
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, lease^)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if sp[]._done:
            return
        sp[]._done = True
        sp[]._header.state = OpStateCode.DONE
        sp[]._canceled_counter[] += 1
        worker.cancel_timer(
            Pointer(to=sp[]._timer).unsafe_origin_cast[MutUntrackedOrigin]()
        )
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_stopped(worker)

    def start(mut self, mut worker: WorkerHandle):
        var sp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._has_recv:
                var tok = (
                    sp[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        sp[]._done = True
                        sp[]._header.state = OpStateCode.DONE
                        sp[]._canceled_counter[] += 1
                        sp[]._has_recv = False
                        var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    sp[]._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        sp.unsafe_bitcast[NoneType](),
                    )
        sp[]._header.reset(OpKind.TIMEOUT, Self._on_timer)
        sp[]._header.state = OpStateCode.SUBMITTED
        var hdr_ptr = sp.unsafe_bitcast[IntrusiveOpHeader]()
        var t_ptr = Pointer(to=sp[]._timer).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        t_ptr[].header = Optional(hdr_ptr)
        worker.schedule_timer(t_ptr, sp[]._delay_ns)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if not sp[]._done:
                _ = sp[]._stop_slot.register(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct _StopAwareLeaseSender(ComposableSender, StopAwareSender):
    comptime Value = BufLease
    comptime Error = IoError
    comptime OpState[R: Receiver] = _StopAwareLeaseOp[R]

    var delay_ns: UInt64
    var raw: MutPointer[UInt8, MutUntrackedOrigin]
    var bid: UInt16
    var length: Int
    var canceled_counter: MutPointer[Int, MutUntrackedOrigin]

    def __init__(
        out self,
        duration: Duration,
        raw: MutPointer[UInt8, MutUntrackedOrigin],
        bid: UInt16,
        length: Int,
        canceled_counter: MutPointer[Int, MutUntrackedOrigin],
    ):
        self.delay_ns = duration.as_ns()
        self.raw = raw
        self.bid = bid
        self.length = length
        self.canceled_counter = canceled_counter

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.delay_ns,
            self.raw,
            self.bid,
            self.length,
            self.canceled_counter,
            receiver^,
        )


# External plain Sender (does NOT conform to ComposableSender)
struct _ExternalPlainSender(Sender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = Just[Int].OpState[R]

    var v: Int

    def __init__(out self, v: Int):
        self.v = v

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Just(self.v).connect(receiver^)


# External ComposableSender (simulating perno.resilience senders)
struct _ExternalComposableSender[T: Movable](
    ComposableSender, Deinitable where conforms_to(T, Deinitable)
):
    comptime Value = Self.T
    comptime Error = IoError
    comptime OpState[R: Receiver] = Just[Self.T].OpState[R]

    var _inner: Just[Self.T]

    def __init__(out self, var v: Self.T):
        self._inner = Just(v^)

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = self._inner^.connect(receiver^)


# External SenderAdaptor (simulating perno.resilience pipe adaptors)
struct _AddOffsetRecv[R: Receiver](Receiver, StopTokenProvider):
    var _r: Self.R
    var _offset: Int

    def __init__(out self, var r: Self.R, offset: Int):
        self._r = r^
        self._offset = offset

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime assert T == Int
        self._r^.set_value(worker, rebind_var[Int](value^) + self._offset)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        self._r^.set_error(worker, err^)

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self._r^.set_stopped(worker)

    def get_stop_token(self) -> StopToken:
        comptime if conforms_to(Self.R, StopTokenProvider):
            return (
                Pointer(to=self._r)
                .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                .get_stop_token()
            )
        return StopToken()


struct _AddOffsetSender[S: Sender](
    ComposableSender, Deinitable where conforms_to(S, Deinitable)
):
    comptime Value = Int
    comptime Error = Self.S.Error
    comptime OpState[R: Receiver] = Self.S.OpState[_AddOffsetRecv[R]]

    var _sender: Self.S
    var _offset: Int

    def __init__(out self, var sender: Self.S, offset: Int):
        comptime assert Self.S.Value == Int
        self._sender = sender^
        self._offset = offset

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = self._sender^.connect(_AddOffsetRecv[R](receiver^, self._offset))


struct _AddOffsetAdaptor(SenderAdaptor):
    comptime OutSender[S: Sender] = _AddOffsetSender[S]

    var _offset: Int

    def __init__(out self, offset: Int):
        self._offset = offset

    def apply[S: Sender](deinit self, var sender: S) -> Self.OutSender[S]:
        return _AddOffsetSender[S](sender^, self._offset)


# ===-----------------------------------------------------------------------===#
# Pure helper functions
# ===-----------------------------------------------------------------------===#


def _double_var(var x: Int) -> Int:
    return x * 2


def _triple_imm(x: Int) -> Int:
    return x * 3


def _add1(x: Int) -> Int:
    return x + 1


def _make_pinned(var x: Int) -> _PinnedChildSender:
    return _PinnedChildSender(x * 2)


def _make_just_plus10(x: Int) -> Just[Int]:
    return Just(x + 10)


def _sum2(t: Tuple[Int, Int]) -> Int:
    return t[0] + t[1]


def _sum3(t: Tuple[Int, Int, Int]) -> Int:
    return t[0] + t[1] + t[2]


def _sum4(t: Tuple[Int, Int, Int, Int]) -> Int:
    return t[0] + t[1] + t[2] + t[3]


def _encode5(t: Tuple[Int, Int64, Bool, Float64, Int]) -> Int:
    var b = 1 if t[2] else 0
    return t[0] + Int(t[1]) * 10 + b * 100 + Int(t[3]) * 1000 + t[4] * 10000


def _encode_left_group(t: Tuple[Tuple[Int, Int], Int]) -> Int:
    return t[0][0] * 100 + t[0][1] * 10 + t[1]


def _encode_right_group(t: Tuple[Int, Tuple[Int, Int]]) -> Int:
    return t[0] * 100 + t[1][0] * 10 + t[1][1]


def _encode_both_groups(t: Tuple[Tuple[Int, Int], Tuple[Int, Int]]) -> Int:
    return t[0][0] * 1000 + t[0][1] * 100 + t[1][0] * 10 + t[1][1]


def _encode_deep_group(t: Tuple[Tuple[Tuple[Int, Int], Int], Int]) -> Int:
    return t[0][0][0] * 1000 + t[0][0][1] * 100 + t[0][1] * 10 + t[1]


def _unwrap_select_int(var sv: SelectValue[Int, Int]) -> Int:
    if sv.is_first():
        return sv^.take_first()
    return sv^.take_second()


def _pass_lease(var lease: BufLease) -> BufLease:
    return lease^


def _forward_lease_sender(var lease: BufLease) -> Just[BufLease]:
    return Just(lease^)


def _none_to_99(x: NoneType) -> Int:
    _ = x
    return 99


def _none_pair_to_77(t: Tuple[NoneType, NoneType]) -> Int:
    _ = t
    return 77


# ===-----------------------------------------------------------------------===#
# Tests
# ===-----------------------------------------------------------------------===#


def test_pipe_then_let_value_closures_and_errors() raises:
    var env = _LocalEnv()
    var wh = _make_worker(env)

    # 1. var-arg thin function + imm-arg thin function + capturing closure
    var k = 7

    def _add_k(x: Int) {imm k} -> Int:
        return x + k

    var out1 = _Outcome()
    var p1 = Just(Int(5)) | then(_double_var) | then(_triple_imm) | then(_add_k)
    var op1 = p1^.connect(
        _OutcomeRecv(Pointer(to=out1).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op1.start(wh)
    _drain(wh)
    _ = op1
    assert_equal(out1.values, 1)
    assert_equal(out1.last_val, 37)  # 5 * 2 * 3 + 7

    # 2. void / NoneType-returning then callback
    var side = 0
    var side_ptr = Pointer(to=side).unsafe_origin_cast[MutUntrackedOrigin]()

    def _record_side(x: Int) {imm side_ptr}:
        side_ptr[] = x + 1000

    var out_void = _Outcome()
    var p_void = Just(Int(42)) | then(_record_side)
    comptime assert type_of(p_void).Value == NoneType or type_of(
        p_void
    ).Value == type_of(None)
    var op_void = p_void^.connect(
        _OutcomeRecv(
            Pointer(to=out_void).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_void.start(wh)
    _drain(wh)
    _ = op_void
    assert_equal(out_void.values, 1)
    assert_equal(side, 1042)

    # 3. let_value with not-Movable child OpState + chained then + with_timeout + with_stop_token
    var src = StopSource()
    var out2 = _Outcome()
    var p2 = (
        Just(Int(15))
        | let_value(_make_pinned)
        | then(_add1)
        | let_value(_make_just_plus10)
        | with_timeout(Duration.ms(50))
        | with_stop_token(src.token())
    )
    var op2 = p2^.connect(
        _OutcomeRecv(Pointer(to=out2).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op2.start(wh)
    _drain(wh)
    _ = op2
    assert_equal(out2.values, 1)
    assert_equal(out2.last_val, 141)  # (15*2 + 100) + 1 + 10
    assert_true(env.wheel.is_empty())

    # 4. Error short-circuiting across | then(...) | let_value(...)
    var out_err = _Outcome()
    var p_err = (
        JustError[IoError, Int](IoError.NO_BUFS)
        | then(_double_var)
        | let_value(_make_pinned)
    )
    var op_err = p_err^.connect(
        _OutcomeRecv(
            Pointer(to=out_err).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_err.start(wh)
    _drain(wh)
    _ = op_err
    assert_equal(out_err.values, 0)
    assert_equal(out_err.errors, 1)
    assert_equal(out_err.last_err, IoError.NO_BUFS.code)
    _ = src
    _ = env


def test_associative_flat_when_all_and_group() raises:
    var env = _LocalEnv()
    var wh = _make_worker(env)

    # 1. Left-associative `a & b & c` produces FLAT Tuple[Int, Int, Int]
    # Also checks `&` binds tighter than `|` (no parens needed around fan-out).
    var s_left = Just(Int(10)) & Just(Int(20)) & Just(Int(12))
    comptime assert type_of(s_left).Value == Tuple[Int, Int, Int]
    var o1 = _Outcome()
    var p1 = s_left^ | then(_sum3)
    var op1 = p1^.connect(
        _OutcomeRecv(Pointer(to=o1).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op1.start(wh)
    _drain(wh)
    _ = op1
    assert_equal(o1.last_val, 42)

    # Precedence check: `a & b & c | then(_sum3)` without parentheses
    var o1b = _Outcome()
    var p1b = Just(Int(3)) & Just(Int(4)) & Just(Int(5)) | then(_sum3)
    var op1b = p1b^.connect(
        _OutcomeRecv(Pointer(to=o1b).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op1b.start(wh)
    _drain(wh)
    _ = op1b
    assert_equal(o1b.last_val, 12)

    # 2. Right-associative `a & (b & c)` produces FLAT Tuple[Int, Int, Int]
    var s_right = Just(Int(10)) & (Just(Int(20)) & Just(Int(12)))
    comptime assert type_of(s_right).Value == Tuple[Int, Int, Int]
    var o2 = _Outcome()
    var op2 = (s_right^ | then(_sum3)).connect(
        _OutcomeRecv(Pointer(to=o2).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op2.start(wh)
    _drain(wh)
    _ = op2
    assert_equal(o2.last_val, 42)

    # 3. Flat & Flat `(a & b) & (c & d)` produces FLAT Tuple[Int, Int, Int, Int]
    var s_four = (Just(Int(1)) & Just(Int(2))) & (Just(Int(3)) & Just(Int(4)))
    comptime assert type_of(s_four).Value == Tuple[Int, Int, Int, Int]
    var o3 = _Outcome()
    var op3 = (s_four^ | then(_sum4)).connect(
        _OutcomeRecv(Pointer(to=o3).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op3.start(wh)
    _drain(wh)
    _ = op3
    assert_equal(o3.last_val, 10)

    # 4. Heterogeneous 5-tuple flat fan-out
    var s_five = (
        Just(Int(7))
        & Just(Int64(6))
        & Just(Bool(True))
        & Just(Float64(4.0))
        & Just(Int(3))
    )
    comptime assert (
        type_of(s_five).Value == Tuple[Int, Int64, Bool, Float64, Int]
    )
    var o4 = _Outcome()
    var op4 = (s_five^ | then(_encode5)).connect(
        _OutcomeRecv(Pointer(to=o4).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op4.start(wh)
    _drain(wh)
    _ = op4
    assert_equal(o4.last_val, 34167)

    # 5. Variadic `when_all(...)` helper
    var s_wa = when_all(Just(Int(100)), Just(Int(20)), Just(Int(3)))
    comptime assert type_of(s_wa).Value == Tuple[Int, Int, Int]
    var o5 = _Outcome()
    var op5 = (s_wa^ | then(_sum3)).connect(
        _OutcomeRecv(Pointer(to=o5).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op5.start(wh)
    _drain(wh)
    _ = op5
    assert_equal(o5.last_val, 123)

    # 6. Explicit grouping: `group(a & b) & c`, `a & group(b & c)`, `group & group`, deep nesting
    var s_lg = group(Just(Int(1)) & Just(Int(2))) & Just(Int(3))
    comptime assert type_of(s_lg).Value == Tuple[Tuple[Int, Int], Int]
    var o6 = _Outcome()
    var op6 = (s_lg^ | then(_encode_left_group)).connect(
        _OutcomeRecv(Pointer(to=o6).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op6.start(wh)
    _drain(wh)
    _ = op6
    assert_equal(o6.last_val, 123)

    var s_rg = Just(Int(1)) & group(Just(Int(2)) & Just(Int(3)))
    comptime assert type_of(s_rg).Value == Tuple[Int, Tuple[Int, Int]]
    var o7 = _Outcome()
    var op7 = (s_rg^ | then(_encode_right_group)).connect(
        _OutcomeRecv(Pointer(to=o7).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op7.start(wh)
    _drain(wh)
    _ = op7
    assert_equal(o7.last_val, 123)

    var s_bg = group(Just(Int(1)) & Just(Int(2))) & group(
        Just(Int(3)) & Just(Int(4))
    )
    comptime assert (
        type_of(s_bg).Value == Tuple[Tuple[Int, Int], Tuple[Int, Int]]
    )
    var o8 = _Outcome()
    var op8 = (s_bg^ | then(_encode_both_groups)).connect(
        _OutcomeRecv(Pointer(to=o8).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op8.start(wh)
    _drain(wh)
    _ = op8
    assert_equal(o8.last_val, 1234)

    var s_deep = group(
        group(Just(Int(5)) & Just(Int(6))) & Just(Int(7))
    ) & Just(Int(8))
    comptime assert (
        type_of(s_deep).Value == Tuple[Tuple[Tuple[Int, Int], Int], Int]
    )
    var o9 = _Outcome()
    var op9 = (s_deep^ | then(_encode_deep_group)).connect(
        _OutcomeRecv(Pointer(to=o9).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op9.start(wh)
    _drain(wh)
    _ = op9
    assert_equal(o9.last_val, 5678)

    # 7. Out-of-order asynchronous 4-way flat fan-out
    var c1 = _ManualCtrl()
    var c2 = _ManualCtrl()
    var c3 = _ManualCtrl()
    var c4 = _ManualCtrl()
    var o_async = _Outcome()
    var p_async = _ManualSender(
        Pointer(to=c1).unsafe_origin_cast[MutUntrackedOrigin](), 1
    ) & _ManualSender(
        Pointer(to=c2).unsafe_origin_cast[MutUntrackedOrigin](), 20
    ) & _ManualSender(
        Pointer(to=c3).unsafe_origin_cast[MutUntrackedOrigin](), 300
    ) & _ManualSender(
        Pointer(to=c4).unsafe_origin_cast[MutUntrackedOrigin](), 4000
    ) | then(
        _sum4
    )
    var op_async = p_async^.connect(
        _OutcomeRecv(
            Pointer(to=o_async).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_async.start(wh)
    assert_equal(o_async.values, 0)
    if case .some(p) = c3.op_ptr:
        p[].complete(wh, Int32(0), UInt32(0))
    if case .some(p) = c1.op_ptr:
        p[].complete(wh, Int32(0), UInt32(0))
    assert_equal(o_async.values, 0)
    if case .some(p) = c4.op_ptr:
        p[].complete(wh, Int32(0), UInt32(0))
    assert_equal(o_async.values, 0)
    if case .some(p) = c2.op_ptr:
        p[].complete(wh, Int32(0), UInt32(0))
    _drain(wh)
    _ = op_async
    _ = c1
    _ = c2
    _ = c3
    _ = c4
    assert_equal(o_async.values, 1)
    assert_equal(o_async.last_val, 4321)

    # 8. Core combinator interop: legacy WhenAll, IoSelect, SleepSender with | and &
    var o_wa2 = _Outcome()
    var s_wa2 = WhenAll(Just(Int(1)), Just(Int(2))) & Just(Int(3))
    comptime assert type_of(s_wa2).Value == Tuple[Tuple[Int, Int], Int]
    var op_wa2 = (s_wa2^ | then(_encode_left_group)).connect(
        _OutcomeRecv(Pointer(to=o_wa2).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op_wa2.start(wh)
    _drain(wh)
    _ = op_wa2
    assert_equal(o_wa2.last_val, 123)

    var o_sel = _Outcome()
    var p_sel = (
        IoSelect(Just(Int(70)), Just(Int(99))) | then(_unwrap_select_int)
    ) & Just(Int(7)) | then(_sum2)
    var op_sel = p_sel^.connect(
        _OutcomeRecv(Pointer(to=o_sel).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op_sel.start(wh)
    _drain(wh)
    _ = op_sel
    assert_equal(o_sel.last_val, 77)

    var o_slp = _Outcome()
    var p_slp = SleepSender(Duration.ms(1)) & SleepSender(
        Duration.ms(2)
    ) | then(_none_pair_to_77)
    var op_slp = p_slp^.connect(
        _OutcomeRecv(Pointer(to=o_slp).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op_slp.start(wh)
    env.now_ns += Duration.ms(3).as_ns()
    _ = env.wheel.advance(env.now_ns, wh)
    _drain(wh)
    _ = op_slp
    assert_equal(o_slp.last_val, 77)
    assert_true(env.wheel.is_empty())
    _ = env


def test_external_sender_and_adaptor_interop() raises:
    var env = _LocalEnv()
    var wh = _make_worker(env)

    # 1. Plain external Sender on RHS of & (no wrapper needed) and LHS via pipe(...)
    var o1 = _Outcome()
    var p1 = pipe(_ExternalPlainSender(10)) & _ExternalPlainSender(20) & Just(
        Int(12)
    ) | then(_sum3)
    var op1 = p1^.connect(
        _OutcomeRecv(Pointer(to=o1).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op1.start(wh)
    _drain(wh)
    _ = op1
    assert_equal(o1.last_val, 42)

    # 2. External ComposableSender (Option B pattern for perno.resilience)
    var o2 = _Outcome()
    var p2 = (
        _ExternalComposableSender(Int(5))
        & _ExternalComposableSender(Int(6))
        & _ExternalPlainSender(7)
        | then(_sum3)
        | _AddOffsetAdaptor(100)
        | then(_double_var)
    )
    var op2 = p2^.connect(
        _OutcomeRecv(Pointer(to=o2).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op2.start(wh)
    _drain(wh)
    _ = op2
    assert_equal(o2.last_val, 236)  # (5 + 6 + 7 + 100) * 2

    # 3. GroupSender and PipeSender have 0-byte OpState overhead
    comptime assert (
        size_of[GroupSender[Just[Int]].OpState[_OutcomeRecv]]()
        == size_of[Just[Int].OpState[_OutcomeRecv]]()
    )
    comptime assert (
        size_of[PipeSender[_ExternalPlainSender].OpState[_OutcomeRecv]]()
        == size_of[_ExternalPlainSender.OpState[_OutcomeRecv]]()
    )
    _ = env


def test_linear_buf_lease_through_pipe_flat_and_group() raises:
    var env = _LocalEnv()
    var wh = _make_worker(env)

    var backing: Array[UInt8, 4] = [0x11, 0x22, 0x33, 0x44]
    var raw = Pointer(to=backing[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    var rec = _MockRecycler()
    var rec_ptr = Pointer(to=rec).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. Pipe `|` + `let_value` + `group` + `pipe` carrying linear `BufLease`
    var obs_len = 0
    var l0 = BufLease(UInt16(1), UInt16(10), raw, 48, UInt32(0))
    var p_lin1 = (
        pipe(Just(l0^)) | then(_pass_lease) | let_value(_forward_lease_sender)
    )
    var op_lin1 = group(p_lin1^).connect(
        _LeaseRecv(
            rec_ptr,
            Pointer(to=obs_len).unsafe_origin_cast[MutUntrackedOrigin](),
        )
    )
    op_lin1.start(wh)
    _drain(wh)
    _ = op_lin1
    assert_equal(obs_len, 48)
    assert_equal(rec.count, 1)
    assert_equal(rec.last_bid, UInt16(10))

    # 2. Flat 3-tuple `Just(lease1^) & Just(8) & Just(lease2^)`
    var l1 = BufLease(UInt16(2), UInt16(11), raw, 64, UInt32(0))
    var l2 = BufLease(UInt16(2), UInt16(12), raw, 128, UInt32(0))

    def _consume_flat_leases(
        var tup: Tuple[BufLease, Int, BufLease]
    ) {imm rec_ptr} -> Int:
        var total = 0
        var total_ptr = Pointer(to=total).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _elt[idx: Int](var elt: tup.Ts[idx]) {imm rec_ptr, imm total_ptr}:
            comptime if idx == 0:
                var ls = rebind_var[BufLease](elt^)
                total_ptr[] += ls.len
                ls^.release(rec_ptr[])
            elif idx == 1:
                total_ptr[] += rebind_var[Int](elt^)
            else:
                var ls = rebind_var[BufLease](elt^)
                total_ptr[] += ls.len
                ls^.release(rec_ptr[])

        tup^.consume_elements(_elt)
        return total

    var o_flat = _Outcome()
    var p_flat = Just(l1^) & Just(Int(8)) & Just(l2^) | then(
        _consume_flat_leases
    )
    var op_flat = p_flat^.connect(
        _OutcomeRecv(
            Pointer(to=o_flat).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_flat.start(wh)
    _drain(wh)
    _ = op_flat
    assert_equal(o_flat.values, 1)
    assert_equal(o_flat.last_val, 200)
    assert_equal(rec.count, 3)

    # 3. Grouped nested linear `BufLease`: `group(Just(l3^) & Just(5)) & Just(l4^)`
    var l3 = BufLease(UInt16(3), UInt16(13), raw, 32, UInt32(0))
    var l4 = BufLease(UInt16(3), UInt16(14), raw, 96, UInt32(0))

    def _consume_grouped_leases(
        var tup: Tuple[Tuple[BufLease, Int], BufLease]
    ) {imm rec_ptr} -> Int:
        var total = 0
        var total_ptr = Pointer(to=total).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _outer[idx: Int](var elt: tup.Ts[idx]) {imm rec_ptr, imm total_ptr}:
            comptime if idx == 0:
                var inner = rebind_var[Tuple[BufLease, Int]](elt^)

                def _inner_h[
                    j: Int
                ](var ie: inner.Ts[j]) {imm rec_ptr, imm total_ptr}:
                    comptime if j == 0:
                        var ls = rebind_var[BufLease](ie^)
                        total_ptr[] += ls.len
                        ls^.release(rec_ptr[])
                    else:
                        total_ptr[] += rebind_var[Int](ie^)

                inner^.consume_elements(_inner_h)
            else:
                var ls = rebind_var[BufLease](elt^)
                total_ptr[] += ls.len
                ls^.release(rec_ptr[])

        tup^.consume_elements(_outer)
        return total

    var o_grp = _Outcome()
    var p_grp = group(Just(l3^) & Just(Int(5))) & Just(l4^) | then(
        _consume_grouped_leases
    )
    var op_grp = p_grp^.connect(
        _OutcomeRecv(Pointer(to=o_grp).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op_grp.start(wh)
    _drain(wh)
    _ = op_grp
    assert_equal(o_grp.values, 1)
    assert_equal(o_grp.last_val, 133)  # 32 + 5 + 96
    assert_equal(rec.count, 5)
    assert_equal(rec.sum_bids, 10 + 11 + 12 + 13 + 14)

    # 4. StopAware linear BufLease sender + WithTimeout linear safety:
    #    (a) Multi-branch linear WhenAllFlat must NOT conform to StopAwareSender
    #        (prevents partial-completion timeout from leaking an already-ready BufLease!).
    var canceled = 0
    var canceled_ptr = Pointer(to=canceled).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    comptime _LinearFanout = type_of(
        _StopAwareLeaseSender(Duration.ms(1), raw, UInt16(20), 80, canceled_ptr)
        & _StopAwareLeaseSender(
            Duration.secs(10), raw, UInt16(21), 40, canceled_ptr
        )
    )
    comptime assert not conforms_to(_LinearFanout, StopAwareSender)

    #    (b) Single-branch StopAware linear BufLease | with_timeout (happy + timeout cancel)
    var obs_sa_len = 0
    var p_sa_single_ok = _StopAwareLeaseSender(
        Duration.ms(1), raw, UInt16(20), 80, canceled_ptr
    ) | with_timeout(Duration.ms(10))
    comptime assert conforms_to(type_of(p_sa_single_ok), StopAwareSender)
    var op_sa_single_ok = p_sa_single_ok^.connect(
        _LeaseRecv(
            rec_ptr,
            Pointer(to=obs_sa_len).unsafe_origin_cast[MutUntrackedOrigin](),
        )
    )
    op_sa_single_ok.start(wh)
    env.now_ns += Duration.ms(2).as_ns()
    _ = env.wheel.advance(env.now_ns, wh)
    _drain(wh)
    _ = op_sa_single_ok
    assert_equal(obs_sa_len, 80)
    assert_equal(canceled, 0)
    assert_equal(rec.count, 6)
    assert_true(env.wheel.is_empty())

    var o_sa_single_tmo = _Outcome()
    var p_sa_single_tmo = _StopAwareLeaseSender(
        Duration.secs(10), raw, UInt16(21), 80, canceled_ptr
    ) | with_timeout(Duration.ms(2))
    var op_sa_single_tmo = p_sa_single_tmo^.connect(
        _OutcomeRecv(
            Pointer(to=o_sa_single_tmo).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_sa_single_tmo.start(wh)
    env.now_ns += Duration.ms(3).as_ns()
    _ = env.wheel.advance(env.now_ns, wh)
    _drain(wh)
    _ = op_sa_single_tmo
    assert_equal(o_sa_single_tmo.errors, 1)
    assert_equal(o_sa_single_tmo.last_err, IoError.TIMED_OUT.code)
    assert_equal(canceled, 1)
    assert_equal(rec.count, 6)
    assert_true(env.wheel.is_empty())

    #    (c) Per-branch timeout + lease consumption before `&`:
    #        Branch 0 finishes at 1ms and recycles its BufLease into Deinitable Int;
    #        Branch 1 times out at 2ms and cancels cleanly -> 0 leaks even under -D ASSERT=all!
    def _consume_one_lease(var ls: BufLease) {imm rec_ptr} -> Int:
        var n = ls.len
        ls^.release(rec_ptr[])
        return n

    var o_per_branch_ok = _Outcome()
    var p_per_branch_ok = (
        _StopAwareLeaseSender(Duration.ms(1), raw, UInt16(22), 80, canceled_ptr)
        | with_timeout(Duration.ms(10))
        | then(_consume_one_lease)
    ) & (
        _StopAwareLeaseSender(Duration.ms(2), raw, UInt16(23), 40, canceled_ptr)
        | with_timeout(Duration.ms(10))
        | then(_consume_one_lease)
    ) | then(
        _sum2
    )
    comptime assert conforms_to(type_of(p_per_branch_ok), StopAwareSender)
    var op_per_branch_ok = p_per_branch_ok^.connect(
        _OutcomeRecv(
            Pointer(to=o_per_branch_ok).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_per_branch_ok.start(wh)
    env.now_ns += Duration.ms(3).as_ns()
    _ = env.wheel.advance(env.now_ns, wh)
    _drain(wh)
    _ = op_per_branch_ok
    assert_equal(o_per_branch_ok.values, 1)
    assert_equal(o_per_branch_ok.last_val, 120)  # 80 + 40
    assert_equal(rec.count, 8)
    assert_true(env.wheel.is_empty())

    var o_per_branch_partial_tmo = _Outcome()
    var p_per_branch_partial_tmo = (
        _StopAwareLeaseSender(Duration.ms(1), raw, UInt16(24), 80, canceled_ptr)
        | with_timeout(Duration.ms(2))
        | then(_consume_one_lease)
    ) & (
        _StopAwareLeaseSender(
            Duration.secs(10), raw, UInt16(25), 40, canceled_ptr
        )
        | with_timeout(Duration.ms(2))
        | then(_consume_one_lease)
    )
    comptime assert conforms_to(
        type_of(p_per_branch_partial_tmo), StopAwareSender
    )
    var op_per_branch_partial_tmo = p_per_branch_partial_tmo^.connect(
        _OutcomeRecv(
            Pointer(to=o_per_branch_partial_tmo).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
        )
    )
    op_per_branch_partial_tmo.start(wh)
    env.now_ns += Duration.ms(3).as_ns()
    _ = env.wheel.advance(env.now_ns, wh)
    _drain(wh)
    _ = op_per_branch_partial_tmo
    assert_equal(o_per_branch_partial_tmo.errors, 1)
    assert_equal(o_per_branch_partial_tmo.last_err, IoError.TIMED_OUT.code)
    assert_equal(canceled, 2)
    assert_equal(rec.count, 9)  # Branch 0's lease was cleanly recycled at 1ms!
    assert_true(env.wheel.is_empty())
    _ = backing
    _ = env


def test_stop_token_propagation_across_flat_when_all_pipe_and_group() raises:
    var env = _LocalEnv(UInt64(1_000_000))
    var wh = _make_worker(env)

    # 1. Parent StopToken cancels 3-way flat WhenAllFlat of SleepSenders (0 dangling timers!)
    var src1 = StopSource()
    var o1 = _Outcome()
    var p1 = SleepSender(Duration.secs(10)) & SleepSender(
        Duration.secs(10)
    ) & SleepSender(Duration.secs(10)) | with_stop_token(src1.token())
    var op1 = p1^.connect(
        _OutcomeRecv(Pointer(to=o1).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op1.start(wh)
    assert_false(env.wheel.is_empty())
    assert_true(src1.request_stop(wh))
    _drain(wh)
    _ = op1
    assert_equal(o1.stopped, 1)
    assert_equal(o1.values, 0)
    assert_equal(o1.errors, 0)
    assert_true(env.wheel.is_empty())

    # 2. Parent StopToken cancels nested group(Sleep & Sleep) & Sleep | then(...)
    var src2 = StopSource()
    var o2 = _Outcome()
    var p2 = group(
        SleepSender(Duration.secs(10)) & SleepSender(Duration.secs(10))
    ) & (SleepSender(Duration.secs(10)) | then(_none_to_99)) | with_stop_token(
        src2.token()
    )
    var op2 = p2^.connect(
        _OutcomeRecv(Pointer(to=o2).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op2.start(wh)
    assert_true(src2.request_stop(wh))
    _drain(wh)
    _ = op2
    assert_equal(o2.stopped, 1)
    assert_true(env.wheel.is_empty())

    # 3. Pre-stopped StopToken short-circuits flat WhenAllFlat without inserting timers
    var o3 = _Outcome()
    var p3 = SleepSender(Duration.secs(10)) & SleepSender(
        Duration.secs(10)
    ) | with_stop_token(src2.token())
    var op3 = p3^.connect(
        _OutcomeRecv(Pointer(to=o3).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op3.start(wh)
    _drain(wh)
    _ = op3
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=src2).unsafe_bitcast[NoneType]())
    assert_true(src2.stop_requested())
    assert_equal(o3.stopped, 1)
    assert_true(env.wheel.is_empty())

    # 4. WithTimeout over flat WhenAllFlat cancels all 3 SleepSenders at 2ms -> TIMED_OUT
    var o4 = _Outcome()
    var p4 = SleepSender(Duration.secs(10)) & SleepSender(
        Duration.secs(10)
    ) & SleepSender(Duration.secs(10)) | with_timeout(Duration.ms(2))
    comptime assert conforms_to(type_of(p4), StopAwareSender)
    var op4 = p4^.connect(
        _OutcomeRecv(Pointer(to=o4).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op4.start(wh)
    env.now_ns += Duration.ms(3).as_ns()
    _ = env.wheel.advance(env.now_ns, wh)
    _drain(wh)
    _ = op4
    assert_equal(o4.errors, 1)
    assert_equal(o4.last_err, IoError.TIMED_OUT.code)
    assert_true(env.wheel.is_empty())

    # 5. Sibling error in WhenAllFlat cancels all other SleepSender branches immediately
    # 5a. Error in branch 0
    var o5a = _Outcome()
    var p5a = (
        JustError[IoError, NoneType](IoError.CONNRESET)
        & SleepSender(Duration.secs(10))
        & SleepSender(Duration.secs(10))
    )
    var op5a = p5a^.connect(
        _OutcomeRecv(Pointer(to=o5a).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op5a.start(wh)
    _drain(wh)
    _ = op5a
    assert_equal(o5a.errors, 1)
    assert_equal(o5a.last_err, IoError.CONNRESET.code)
    assert_true(env.wheel.is_empty())

    # 5b. Error in middle branch 1 (branch 0 already armed timer, branch 2 not yet started)
    var o5b = _Outcome()
    var p5b = (
        SleepSender(Duration.secs(10))
        & JustError[IoError, NoneType](IoError.AGAIN)
        & SleepSender(Duration.secs(10))
    )
    var op5b = p5b^.connect(
        _OutcomeRecv(Pointer(to=o5b).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op5b.start(wh)
    _drain(wh)
    _ = op5b
    assert_equal(o5b.errors, 1)
    assert_equal(o5b.last_err, IoError.AGAIN.code)
    assert_true(env.wheel.is_empty())

    # 5c. Error in last branch 2 with non-trivial Deinitable String already stored in branch 0
    var o5c = _Outcome()
    var p5c = (
        Just(String("drop-on-sibling-error"))
        & SleepSender(Duration.secs(10))
        & JustError[IoError, Int](IoError.PIPE)
    )
    var op5c = p5c^.connect(
        _OutcomeRecv(Pointer(to=o5c).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op5c.start(wh)
    _drain(wh)
    _ = op5c
    assert_equal(o5c.errors, 1)
    assert_equal(o5c.last_err, IoError.PIPE.code)
    assert_true(env.wheel.is_empty())

    # 6. Parent StopToken cancels WithTimeout (delivers STOPPED, not TIMED_OUT!),
    #    IoSelect, and legacy 2-branch WhenAll
    var src6 = StopSource()
    var o6 = _Outcome()
    var p6 = (
        SleepSender(Duration.secs(10))
        | with_timeout(Duration.secs(5))
        | with_stop_token(src6.token())
    )
    var op6 = p6^.connect(
        _OutcomeRecv(Pointer(to=o6).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op6.start(wh)
    assert_true(src6.request_stop(wh))
    _drain(wh)
    _ = op6
    assert_equal(o6.stopped, 1)
    assert_equal(o6.errors, 0)
    assert_true(env.wheel.is_empty())

    var src7 = StopSource()
    var o7 = _Outcome()
    var p7 = IoSelect(
        SleepSender(Duration.secs(10)), SleepSender(Duration.secs(10))
    ) | with_stop_token(src7.token())
    var op7 = p7^.connect(
        _OutcomeRecv(Pointer(to=o7).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op7.start(wh)
    assert_true(src7.request_stop(wh))
    _drain(wh)
    _ = op7
    assert_equal(o7.stopped, 1)
    assert_true(env.wheel.is_empty())

    var src8 = StopSource()
    var o8 = _Outcome()
    var p8 = WhenAll(
        SleepSender(Duration.secs(10)), SleepSender(Duration.secs(10))
    ) | with_stop_token(src8.token())
    var op8 = p8^.connect(
        _OutcomeRecv(Pointer(to=o8).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op8.start(wh)
    assert_true(src8.request_stop(wh))
    _drain(wh)
    _ = op8
    assert_equal(o8.stopped, 1)
    assert_true(env.wheel.is_empty())
    _ = src1
    _ = src2
    _ = src6
    _ = src7
    _ = src8
    _ = env


def test_opstate_size_parity_and_zero_heap_allocations_alloc_spy() raises:
    # 1. Exact OpState size parity for `|` vs direct `Then` / `LetValue`
    comptime _DirectPipe = type_of(
        LetValue(Then(_PinnedChildSender(0), _double_var), _make_pinned)
    )
    comptime _OpPipe = type_of(
        _PinnedChildSender(0) | then(_double_var) | let_value(_make_pinned)
    )
    comptime assert (
        size_of[_OpPipe.OpState[_OutcomeRecv]]()
        == size_of[_DirectPipe.OpState[_OutcomeRecv]]()
    )
    assert_true(size_of[_OpPipe.OpState[_OutcomeRecv]]() <= 128)

    comptime assert size_of[SleepSender.OpState[_NoneRecv]]() <= 96

    # 2. Zero heap allocations (`alloc_spy == 0`) across ALL Layer-0 algebra pipelines
    var dl = OwnedDLHandle()
    var thread_spy = dl.check_symbol(
        "perno_alloc_spy_thread_count"
    ) and dl.check_symbol("perno_alloc_spy_thread_reset")
    var spy_active = thread_spy or (
        dl.check_symbol("perno_alloc_spy_count")
        and dl.check_symbol("perno_alloc_spy_reset")
    )
    assert_alloc_spy_required(spy_active)

    var env = _LocalEnv(UInt64(1_000_000))
    var wh = _make_worker(env)
    var out = _Outcome()
    var out_ptr = Pointer(to=out).unsafe_origin_cast[MutUntrackedOrigin]()
    var byte_val = UInt8(0xAB)
    var raw = Pointer(to=byte_val).unsafe_origin_cast[MutUntrackedOrigin]()
    var rec = _MockRecycler()
    var rec_ptr = Pointer(to=rec).unsafe_origin_cast[MutUntrackedOrigin]()

    def _consume_pair_lease(
        var tup: Tuple[BufLease, Int, BufLease]
    ) {imm rec_ptr} -> Int:
        var total = 0
        var total_ptr = Pointer(to=total).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _h[idx: Int](var elt: tup.Ts[idx]) {imm rec_ptr, imm total_ptr}:
            comptime if idx == 0:
                var ls = rebind_var[BufLease](elt^)
                total_ptr[] += ls.len
                ls^.release(rec_ptr[])
            elif idx == 1:
                total_ptr[] += rebind_var[Int](elt^)
            else:
                var ls = rebind_var[BufLease](elt^)
                total_ptr[] += ls.len
                ls^.release(rec_ptr[])

        tup^.consume_elements(_h)
        return total

    if spy_active:
        # Sanity-check that alloc_spy is genuinely intercepting heap allocations.
        var reset_fn = dl.get_function[NoneType](
            "perno_alloc_spy_thread_reset"
        ) if thread_spy else dl.get_function[NoneType]("perno_alloc_spy_reset")
        var count_fn = dl.get_function[UInt64](
            "perno_alloc_spy_thread_count"
        ) if thread_spy else dl.get_function[UInt64]("perno_alloc_spy_count")
        reset_fn()
        var probe_alloc = alloc(Layout[UInt64](length=8))
        probe_alloc.unsafe_ptr().unsafe_write(UInt64(0xCAFE))
        keep(probe_alloc.unsafe_ptr())
        dealloc(probe_alloc^)
        var probe_count = count_fn()
        assert_true(
            probe_count >= UInt64(1),
            "alloc_spy probe failed to observe heap allocation",
        )
        reset_fn()

    for _ in range(500):
        # 2a. `|` chain with Then + LetValue
        var op_a = (
            Just(Int(10)) | then(_double_var) | let_value(_make_pinned)
        ).connect(_OutcomeRecv(out_ptr))
        op_a.start(wh)
        _drain(wh)
        _ = op_a

        # 2b. Flat 3-way `&` + `|`
        var op_b = (
            Just(Int(1)) & Just(Int(2)) & Just(Int(3)) | then(_sum3)
        ).connect(_OutcomeRecv(out_ptr))
        op_b.start(wh)
        _drain(wh)
        _ = op_b

        # 2c. Explicit `group(...)` + `&` + `|`
        var op_c = (
            group(Just(Int(1)) & Just(Int(2))) & Just(Int(3))
            | then(_encode_left_group)
        ).connect(_OutcomeRecv(out_ptr))
        op_c.start(wh)
        _drain(wh)
        _ = op_c

        # 2c-2. Method `.grouped()` on `ComposableSender` (`Gap 11.7`, 0 ns / 0 alloc)
        var op_c2 = (
            (Just(Int(1)) & Just(Int(2))).grouped() & Just(Int(3))
            | then(_encode_left_group)
        ).connect(_OutcomeRecv(out_ptr))
        op_c2.start(wh)
        _drain(wh)
        _ = op_c2

        # 2d. Linear `BufLease` flowing through `&` and `|` (`then` + `then_spread`)
        var l1 = BufLease(UInt16(0), UInt16(1), raw, 32, UInt32(0))
        var l2 = BufLease(UInt16(0), UInt16(2), raw, 64, UInt32(0))
        var op_d = (
            Just(l1^) & Just(Int(4)) & Just(l2^) | then(_consume_pair_lease)
        ).connect(_OutcomeRecv(out_ptr))
        op_d.start(wh)
        _drain(wh)
        _ = op_d

        def _consume_spread_alloc(
            var a: BufLease, var n: Int, var b: BufLease
        ) {imm rec_ptr} -> Int:
            var t = a.len + n + b.len
            a^.release(rec_ptr[])
            b^.release(rec_ptr[])
            return t

        var l3 = BufLease(UInt16(0), UInt16(3), raw, 16, UInt32(0))
        var l4 = BufLease(UInt16(0), UInt16(4), raw, 24, UInt32(0))
        var op_d2 = (
            Just(l3^) & Just(Int(5)) & Just(l4^)
            | then_spread(_consume_spread_alloc)
        ).connect(_OutcomeRecv(out_ptr))
        op_d2.start(wh)
        _drain(wh)
        _ = op_d2

        # 2e. `WhenAllFlat` + `with_stop_token` cancellation
        var src = StopSource()
        var op_e = (
            SleepSender(Duration.secs(10)) & SleepSender(Duration.secs(10))
            | with_stop_token(src.token())
        ).connect(_OutcomeRecv(out_ptr))
        op_e.start(wh)
        _ = src.request_stop(wh)
        _drain(wh)
        _ = op_e

        # 2f. `WhenAllFlat` + `with_timeout` expiry
        var op_f = (
            SleepSender(Duration.secs(10)) & SleepSender(Duration.secs(10))
            | with_timeout(Duration.ms(1))
        ).connect(_OutcomeRecv(out_ptr))
        op_f.start(wh)
        env.now_ns += Duration.ms(2).as_ns()
        _ = env.wheel.advance(env.now_ns, wh)
        _drain(wh)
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
            String(
                t"expected 0 heap allocations on Layer-0 algebra, got {allocs}"
            ),
        )

    assert_equal(out.values, 3000)
    assert_equal(out.stopped, 500)
    assert_equal(out.errors, 500)
    assert_equal(rec.count, 2000)
    assert_true(env.wheel.is_empty())
    _ = byte_val
    _ = env


struct _CancelableToken(
    not Deinitable else "must consume or cancel _CancelableToken",
    LinearCancelable,
):
    var released_counter: MutPointer[Int, MutUntrackedOrigin]
    var val: Int

    def __init__(
        out self,
        released_counter: MutPointer[Int, MutUntrackedOrigin],
        val: Int,
    ):
        self.released_counter = released_counter
        self.val = val

    def __init__(out self, *, deinit move: Self):
        self.released_counter = move.released_counter
        self.val = move.val

    def consume(deinit self) -> Int:
        self.released_counter[] += 1
        return self.val

    def release_on_cancel(deinit self):
        self.released_counter[] += 100


def _spread_sum2(var a: Int, var b: Int) -> Int:
    return a + b


def _spread_sum4(a: Int, b: Int, c: Int, d: Int) -> Int:
    return a + b + c + d


def _spread_sum5(a: Int, b: Int, c: Int, d: Int, e: Int) -> Int:
    return a + b + c + d + e


def _spread_let2(var a: Int, var b: Int) -> Just[Int]:
    return Just(a * 10 + b)


def test_then_spread_let_value_spread_select_into_value_and_linear_cancelable() raises:
    """11.6 & 9.9 regressions: `then_spread` / `let_value_spread` with linear `BufLease`,
    `SelectValue.into_value` / `match_with` (including linear `BufLease`), and
    `LinearCancelable` cleanup on `WhenAllFlat` sibling error.
    """
    var env = _LocalEnv()
    var wh = _make_worker(env)
    var backing: Array[UInt8, 4] = [1, 2, 3, 4]
    var raw = Pointer(to=backing[0]).unsafe_origin_cast[MutUntrackedOrigin]()
    var rec = _MockRecycler()
    var rec_ptr = Pointer(to=rec).unsafe_origin_cast[MutUntrackedOrigin]()

    # 1. 4-line safe `then_spread` over linear `Tuple[BufLease, Int, BufLease]` (0 unsafe!)
    def _consume_3(
        var a: BufLease, var n: Int, var b: BufLease
    ) {imm rec_ptr} -> Int:
        var total = a.len + n + b.len
        a^.release(rec_ptr[])
        b^.release(rec_ptr[])
        return total

    var l1 = BufLease(UInt16(1), UInt16(30), raw, 32, UInt32(0))
    var l2 = BufLease(UInt16(1), UInt16(31), raw, 48, UInt32(0))
    var out3 = _Outcome()
    var op3 = (
        Just(l1^) & Just(Int(8)) & Just(l2^) | then_spread(_consume_3)
    ).connect(
        _OutcomeRecv(Pointer(to=out3).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op3.start(wh)
    _drain(wh)
    _ = op3
    assert_equal(out3.values, 1)
    assert_equal(out3.last_val, 88)
    assert_equal(rec.count, 2)

    # 2. Arities 2, 4, 5 for `then_spread` + `let_value_spread` (arities 2 & 3 with linear lease)
    var out2 = _Outcome()
    var op2 = (
        Just(Int(19)) & Just(Int(23)) | then_spread(_spread_sum2)
    ).connect(
        _OutcomeRecv(Pointer(to=out2).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op2.start(wh)
    _drain(wh)
    _ = op2
    assert_equal(out2.last_val, 42)

    var out4 = _Outcome()
    var op4 = (
        Just(Int(1)) & Just(Int(2)) & Just(Int(3)) & Just(Int(4))
        | then_spread(_spread_sum4)
    ).connect(
        _OutcomeRecv(Pointer(to=out4).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op4.start(wh)
    _drain(wh)
    _ = op4
    assert_equal(out4.last_val, 10)

    var out5 = _Outcome()
    var op5 = (
        Just(Int(1)) & Just(Int(2)) & Just(Int(3)) & Just(Int(4)) & Just(Int(5))
        | then_spread(_spread_sum5)
    ).connect(
        _OutcomeRecv(Pointer(to=out5).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op5.start(wh)
    _drain(wh)
    _ = op5
    assert_equal(out5.last_val, 15)

    var out_lv2 = _Outcome()
    var op_lv2 = (
        Just(Int(4)) & Just(Int(7)) | let_value_spread(_spread_let2)
    ).connect(
        _OutcomeRecv(
            Pointer(to=out_lv2).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_lv2.start(wh)
    _drain(wh)
    _ = op_lv2
    assert_equal(out_lv2.last_val, 47)

    def _let_3_lease(
        var a: BufLease, var n: Int, var b: BufLease
    ) {imm rec_ptr} -> Just[Int]:
        var total = a.len + n + b.len
        a^.release(rec_ptr[])
        b^.release(rec_ptr[])
        return Just(total)

    var l3 = BufLease(UInt16(1), UInt16(32), raw, 16, UInt32(0))
    var l4 = BufLease(UInt16(1), UInt16(33), raw, 24, UInt32(0))
    var out_lv3 = _Outcome()
    var op_lv3 = (
        Just(l3^) & Just(Int(5)) & Just(l4^) | let_value_spread(_let_3_lease)
    ).connect(
        _OutcomeRecv(
            Pointer(to=out_lv3).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_lv3.start(wh)
    _drain(wh)
    _ = op_lv3
    assert_equal(out_lv3.last_val, 45)
    assert_equal(rec.count, 4)

    # 3. `SelectValue.into_value()` & `match_with()` for both Deinitable and linear BufLease!
    var sv_i1 = SelectValue[Int, Int].first(11)
    var sv_i2 = SelectValue[Int, Int].second(22)
    assert_equal(sv_i1^.into_value(), 11)
    assert_equal(sv_i2^.into_value(), 22)

    var l5 = BufLease(UInt16(1), UInt16(34), raw, 64, UInt32(0))
    var sv_lin = SelectValue[BufLease, BufLease].second(l5^)
    var got_lin = sv_lin^.into_value()
    var got_lin_len = got_lin.len
    got_lin^.release(rec)
    assert_equal(got_lin_len, 64)
    assert_equal(rec.count, 5)

    def _on_lease_arm(var ls: BufLease) {imm rec_ptr} -> Int:
        var n = ls.len
        ls^.release(rec_ptr[])
        return n + 100

    def _on_int_arm(var x: Int) -> Int:
        return x * 2

    var l6 = BufLease(UInt16(1), UInt16(35), raw, 25, UInt32(0))
    var sv_het1 = SelectValue[BufLease, Int].first(l6^)
    assert_equal(sv_het1^.match_with(_on_lease_arm, _on_int_arm), 125)
    assert_equal(rec.count, 6)

    var sv_het2 = SelectValue[BufLease, Int].second(33)
    assert_equal(sv_het2^.match_with(_on_lease_arm, _on_int_arm), 66)

    # 4. `LinearCancelable` cleans up cleanly on `WhenAllFlat` sibling error (no leak, no abort!)
    var cancel_hits = 0
    var tok_lin = _CancelableToken(
        Pointer(to=cancel_hits).unsafe_origin_cast[MutUntrackedOrigin](), 99
    )
    var out_canc = _Outcome()
    var op_canc = (
        Just(tok_lin^) & JustError[IoError, Int](IoError.CONNRESET)
    ).connect(
        _OutcomeRecv(
            Pointer(to=out_canc).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_canc.start(wh)
    _drain(wh)
    _ = op_canc
    assert_equal(out_canc.errors, 1)
    assert_equal(out_canc.last_err, IoError.CONNRESET.code)
    assert_equal(cancel_hits, 100)

    _ = backing
    _ = env


@fieldwise_init
struct _SafeNestedPod(Copyable, Defaultable, Equatable, Movable, Writable):
    var id: Int
    var score: Float64
    var label: String
    var vec: SIMD[DType.float32, 4]
    var tag: SendInt

    def __init__(out self):
        self.id = 0
        self.score = 0.0
        self.label = String()
        self.vec = SIMD[DType.float32, 4](0.0)
        self.tag = SendInt(0)

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.id, ":", self.label)


struct _UnsafePtrHolder(Copyable, Movable):
    var raw: MutPointer[Int, MutUntrackedOrigin]


def _require_send[T: Send](var x: T) -> T:
    return x^


def test_wave3_reflect_send_value_field_offset_abi_and_std_io_error_11_2_11_3() raises:
    """Wave 3 tests: `reflect[T]` structural `SendValue[T]` & `field_offset` ABI
    assertions (`11.2`), plus `std.io.IOError` interop & `deinit()` (`11.3`).
    """
    # 1. `verify_header_abi()` enforces `reflect[IntrusiveOpHeader].field_offset[name=...]()`
    verify_header_abi()

    # 2. Structural `is_structurally_send[T]()` whitelists safe POD/nested structs
    #    and strictly rejects raw Pointers, Spans, StringSpan, and structs holding them!
    comptime assert is_structurally_send[Int]()
    comptime assert is_structurally_send[String]()
    comptime assert is_structurally_send[SendStaticString]()
    comptime assert is_structurally_send[SIMD[DType.float32, 4]]()
    comptime assert is_structurally_send[_SafeNestedPod]()
    comptime assert not is_structurally_send[
        MutPointer[Int, MutUnsafeUntrackedOrigin]
    ]()
    comptime assert not is_structurally_send[_UnsafePtrHolder]()
    comptime assert not is_structurally_send[Span[UInt8, ImmStaticOrigin]]()
    # StaticString is StringSpan[ImmStaticOrigin]; Mojo 1.3.0 erases origins in
    # generic `T == StaticString`, so StringSpan[any origin] stays rejected and
    # immortal static strings use `SendStaticString`.
    comptime assert not is_structurally_send[StaticString]()
    comptime assert not is_structurally_send[StringSpan[ImmStaticOrigin]]()
    comptime assert not is_structurally_send[
        StringSpan[ImmUnsafeUntrackedOrigin]
    ]()
    comptime assert not is_structurally_send[
        List[MutPointer[Int, MutUnsafeUntrackedOrigin]]
    ]()

    var sv_static = _require_send(
        SendValue(SendStaticString(StaticString("static-send-ok")))
    )
    assert_equal(String(sv_static), "static-send-ok")
    assert_equal(sv_static^.into_inner().value, "static-send-ok")

    var pod = _SafeNestedPod(
        7,
        3.5,
        String("ok"),
        SIMD[DType.float32, 4](1.0, 2.0, 3.0, 4.0),
        SendInt(9),
    )
    var sv = _require_send(SendValue(pod^))
    assert_equal(String(sv), "7:ok")
    var sv_copy = sv.copy()
    assert_equal(sv, sv_copy)
    var unwrapped = sv^.into_inner()
    assert_equal(unwrapped.id, 7)
    assert_equal(unwrapped.tag.value, 9)
    deinit(sv_copy^)

    # 3. `std.io.IOError` / `IOErrorKind` cold-path interop (IoError stays strictly 4B!)
    assert_equal(size_of[IoError](), 4)
    assert_true(io_error_kind(IoError.NOENT) == IOErrorKind.not_found)
    assert_true(io_error_kind(IoError.AGAIN) == IOErrorKind.would_block)
    assert_true(io_error_kind(IoError.TIMED_OUT) == IOErrorKind.timed_out)
    assert_true(
        io_error_kind(IoError.CONNREFUSED) == IOErrorKind.connection_refused
    )
    assert_true(io_error_kind(IoError.PIPE) == IOErrorKind.broken_pipe)
    assert_true(io_error_kind(IoError.STOPPED) == IOErrorKind.uncategorized)

    var std_err = to_std_io_error(
        IoError.CONNRESET, operation="recv", message="peer reset"
    )
    assert_true(std_err.kind() == IOErrorKind.connection_reset)
    assert_true("peer reset" in String(std_err))

    # 4. `sender_group` alias avoids collision with `perno.pipeline.group`
    var env = _LocalEnv()
    var wh = _make_worker(env)
    var out = _Outcome()
    var op = (sender_group(Just(Int(4))) | then(_double_var)).connect(
        _OutcomeRecv(Pointer(to=out).unsafe_origin_cast[MutUntrackedOrigin]())
    )
    op.start(wh)
    _drain(wh)
    _ = op
    assert_equal(out.last_val, 8)

    # 5. `.grouped()` method on `ComposableSender` (`Gap 11.7`): exact OpState parity & linear support
    comptime _ViaFnGroup = type_of(
        group(Just(Int(1)) & Just(Int(2))) & Just(Int(3))
        | then(_encode_left_group)
    )
    comptime _ViaMethodGroup = type_of(
        (Just(Int(1)) & Just(Int(2))).grouped() & Just(Int(3))
        | then(_encode_left_group)
    )
    comptime assert (
        size_of[_ViaMethodGroup.OpState[_OutcomeRecv]]()
        == size_of[_ViaFnGroup.OpState[_OutcomeRecv]]()
    )

    var out_grp = _Outcome()
    var op_grp = (
        (Just(Int(4)) & Just(Int(5))).grouped() & Just(Int(6))
        | then(_encode_left_group)
    ).connect(
        _OutcomeRecv(
            Pointer(to=out_grp).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_grp.start(wh)
    _drain(wh)
    _ = op_grp
    assert_equal(out_grp.last_val, 456)

    var out_grp2 = _Outcome()
    var op_grp2 = (
        (Just(Int(7)).grouped() | then(_double_var))
        .grouped()
        .connect(
            _OutcomeRecv(
                Pointer(to=out_grp2).unsafe_origin_cast[MutUntrackedOrigin]()
            )
        )
    )
    op_grp2.start(wh)
    _drain(wh)
    _ = op_grp2
    assert_equal(out_grp2.last_val, 14)

    var grp_byte = UInt8(0xCD)
    var grp_raw = Pointer(to=grp_byte).unsafe_origin_cast[MutUntrackedOrigin]()
    var grp_rec = _MockRecycler()
    var grp_rec_ptr = Pointer(to=grp_rec).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    def _consume_grouped_lease(
        var tup: Tuple[Tuple[BufLease, Int], BufLease]
    ) {imm grp_rec_ptr} -> Int:
        var total = 0
        var total_ptr = Pointer(to=total).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def _h[idx: Int](var elt: tup.Ts[idx]) {imm grp_rec_ptr, imm total_ptr}:
            comptime if idx == 0:
                var inner = rebind_var[Tuple[BufLease, Int]](elt^)

                def _hi[
                    j: Int
                ](var sub: inner.Ts[j]) {imm grp_rec_ptr, imm total_ptr}:
                    comptime if j == 0:
                        var ls = rebind_var[BufLease](sub^)
                        total_ptr[] += ls.len
                        ls^.release(grp_rec_ptr[])
                    else:
                        total_ptr[] += rebind_var[Int](sub^)

                inner^.consume_elements(_hi)
            else:
                var ls = rebind_var[BufLease](elt^)
                total_ptr[] += ls.len
                ls^.release(grp_rec_ptr[])

        tup^.consume_elements(_h)
        return total

    var gl1 = BufLease(UInt16(0), UInt16(1), grp_raw, 10, UInt32(0))
    var gl2 = BufLease(UInt16(0), UInt16(2), grp_raw, 20, UInt32(0))
    var out_gl = _Outcome()
    var op_gl = (
        (Just(gl1^) & Just(Int(5))).grouped() & Just(gl2^)
        | then(_consume_grouped_lease)
    ).connect(
        _OutcomeRecv(
            Pointer(to=out_gl).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    )
    op_gl.start(wh)
    _drain(wh)
    _ = op_gl
    assert_equal(out_gl.last_val, 35)
    assert_equal(grp_rec.count, 2)
    _ = grp_byte
    _ = env


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
