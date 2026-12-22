from std.atomic import Atomic, Ordering
from std.ffi import OwnedDLHandle
from std.memory import (
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    forget_deinit,
)
from std.os import getenv
from std.sys import CompilationTarget, inlined_assembly, size_of
from std.time import sleep
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_true,
)

from perno.core.combinators import (
    ComposableSender,
    Just,
    JustError,
    SelectValue,
    SleepSender,
    Then,
    WithStopToken,
    group,
    then,
    with_stop_token,
    with_timeout,
)
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    IntrusiveOpQueue,
    TimerNode,
    WorkerHandle,
)
from perno.core.linear import BufLease
from perno.core.stop import StopAwareSender, StopSource, StopToken
from perno.core.traits import BufferRecycler, OperationState, Receiver, Sender
from perno.core.trampoline import dispatch_deferred
from perno.fiber.executor import FiberExecutor, FiberIo
from perno.io.tcp import SockAddr, TcpListener, TcpStream
from perno.io.traits import Io, IoGroup, ProactorIo
from perno.mem.clock import CalibratedClock
from perno.mem.wheel import TimingWheel
from perno.proactor import DefaultProactor
from perno.proactor.sim import (
    SimFaultConfig,
    SimProactor,
    Xoshiro256StarStar,
)
from perno.proactor.traits import ProactorConfig
from perno.resilience import (
    AfterDelay,
    AlwaysRetry,
    Bulkhead,
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerSender,
    CircuitState,
    Fallback,
    GcraRateLimiter,
    HedgedSelect,
    JitterMode,
    JitteredRetryPolicy,
    Race,
    Recover,
    Retry,
    RetryPolicy,
    Timeout,
    TokenBucket,
    after_delay,
    circuit_breaker_call,
    circuit_breaker_sender,
    delay_by,
    fallback,
    fallback_sender,
    fallback_to,
    hedged_race,
    hedged_race_sender,
    hedged_race_senders,
    hedged_select,
    hedged_select_sender,
    hedged_with,
    race,
    race_sender,
    race_senders,
    race_with,
    recover,
    recover_sender,
    recover_with,
    retry,
    retry_sender,
    retryable_io_error,
    sleep_stoppable,
    timeout,
    timeout_after,
    timeout_sender,
    timeout_sender_io,
    with_circuit_breaker,
)
from perno.sched.worker import CoreShard
from perno.sys.arch import cpu_relax
from perno.sys.thread import Thread


# ===-----------------------------------------------------------------------===#
# Minimal Layer-0 Test Harness (TimingWheel + LIFO/FIFO + Virtual Clock)
# ===-----------------------------------------------------------------------===#


struct _LocalWorkerEnv(not Movable):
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
    var env = shard.unsafe_bitcast[_LocalWorkerEnv]()
    if case .some(prev) = env[].lifo_slot:
        env[].fifo_queue.push_back(prev)
    env[].lifo_slot = op


def _env_push_fifo(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    var env = shard.unsafe_bitcast[_LocalWorkerEnv]()
    env[].fifo_queue.push_back(op)


def _env_sched_timer(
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
        schedule_timer_fn=_env_sched_timer,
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


def _advance_ms(mut env: _LocalWorkerEnv, mut worker: WorkerHandle, ms: Int):
    env.now_ns += Duration.ms(ms).as_ns()
    _ = env.wheel.advance(env.now_ns, worker)
    _drain_worker(worker)


struct _StatusBox:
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

    def reset(mut self):
        self.values = 0
        self.errors = 0
        self.stopped = 0
        self.last_val = -1
        self.last_err = 0


struct _StatusReceiver(Receiver):
    var box: MutPointer[_StatusBox, MutUntrackedOrigin]

    def __init__(out self, box: MutPointer[_StatusBox, MutUntrackedOrigin]):
        self.box = box

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        self.box[].values += 1
        comptime if T == Int:
            self.box[].last_val = rebind[Int](value)
        elif T == SelectValue[Int, Int]:
            var sv = (
                Pointer(to=value)
                .unsafe_bitcast[SelectValue[Int, Int]]()
                .unsafe_take_pointee()
            )
            forget_deinit(value^)
            if sv.is_first():
                self.box[].last_val = sv^.take_first()
            else:
                self.box[].last_val = sv^.take_second()
            return
        forget_deinit(value^)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        self.box[].errors += 1
        comptime if E == IoError:
            self.box[].last_err = rebind[IoError](err).code

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.box[].stopped += 1


struct _MockRecycler(BufferRecycler):
    var recycled_count: Int

    def __init__(out self):
        self.recycled_count = 0

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self.recycled_count += 1


struct _LeaseReceiver(Receiver):
    var recycler: MutPointer[_MockRecycler, MutUntrackedOrigin]
    var observed_len: MutPointer[Int, MutUntrackedOrigin]
    var stopped: MutPointer[Int, MutUntrackedOrigin]

    def __init__(
        out self,
        recycler: MutPointer[_MockRecycler, MutUntrackedOrigin],
        observed_len: MutPointer[Int, MutUntrackedOrigin],
        stopped: MutPointer[Int, MutUntrackedOrigin],
    ):
        self.recycler = recycler
        self.observed_len = observed_len
        self.stopped = stopped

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
        self.stopped[] += 1


# Controllable zero-alloc sender that fails or succeeds based on a flag/counter.
struct _CondOutcomeOp[R: Receiver](not Movable, OperationState):
    var _ok: Bool
    var _val: Int
    var _err: IoError
    var _counter: Optional[MutPointer[Int, MutUntrackedOrigin]]
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(
        out self,
        ok: Bool,
        val: Int,
        err: IoError,
        counter: Optional[MutPointer[Int, MutUntrackedOrigin]],
        var recv: Self.R,
    ):
        self._ok = ok
        self._val = val
        self._err = err
        self._counter = counter
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    def start(mut self, mut worker: WorkerHandle):
        if case .some(cp) = self._counter:
            cp[] += 1
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        if self._ok:
            r^.set_value(worker, self._val)
        else:
            r^.set_error(worker, self._err)

    def __deinit__(deinit self):
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct _CondOutcomeSender(ComposableSender):
    comptime Value = Int
    comptime Error = IoError
    comptime OpState[R: Receiver] = _CondOutcomeOp[R]

    var ok: Bool
    var val: Int
    var err: IoError
    var counter: Optional[MutPointer[Int, MutUntrackedOrigin]]

    def __init__(
        out self,
        ok: Bool,
        val: Int,
        err: IoError = IoError.IO,
        counter: Optional[MutPointer[Int, MutUntrackedOrigin]] = None,
    ):
        self.ok = ok
        self.val = val
        self.err = err
        self.counter = counter

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](
            self.ok, self.val, self.err, self.counter, receiver^
        )


def _tag_101(var _done: NoneType) -> Int:
    return 101


def _tag_202(var _done: NoneType) -> Int:
    return 202


def _recover_neg_err(err: IoError) -> Int:
    return Int(err.code)


def _add_one(var x: Int) -> Int:
    return x + 1


def _sum3(var t: Tuple[Int, Int, Int]) -> Int:
    return t[0] + t[1] + t[2]


def _sum_nested(var t: Tuple[Tuple[Int, Int], Int]) -> Int:
    return t[0][0] + t[0][1] + t[1]


def _sleep_factory(attempt: Int) -> SleepSender:
    return SleepSender(Duration.ms(1 + attempt))


def _just_factory(attempt: Int) -> Just[Int]:
    return Just(attempt)


def _recover_none(err: IoError) -> NoneType:
    return NoneType()


# ===-----------------------------------------------------------------------===#
# 1. RetryPolicy Unit Tests
# ===-----------------------------------------------------------------------===#


def test_retry_policy_math_and_sanitization() raises:
    var p_def = RetryPolicy()
    assert_equal(p_def.max_attempts, 3)
    assert_equal(p_def.initial_backoff, Duration.zero())
    assert_equal(p_def.backoff_multiplier, 2.0)

    var p_bad = RetryPolicy(
        max_attempts=0,
        initial_backoff=Duration.ms(10),
        backoff_multiplier=-5.0,
        max_backoff=Duration.ms(25),
    )
    assert_equal(p_bad.max_attempts, 1)
    assert_equal(p_bad.backoff_multiplier, 1.0)
    assert_equal(p_bad.initial_delay(), Duration.ms(10))

    var p_exp = RetryPolicy.exponential(
        max_attempts=5,
        initial_backoff=Duration.ms(10),
        backoff_multiplier=2.0,
        max_backoff=Duration.ms(35),
    )
    var d0 = p_exp.initial_delay()
    var d1 = p_exp.next_delay(d0)
    var d2 = p_exp.next_delay(d1)
    var d3 = p_exp.next_delay(d2)
    assert_equal(d0, Duration.ms(10))
    assert_equal(d1, Duration.ms(20))
    assert_equal(d2, Duration.ms(35))
    assert_equal(d3, Duration.ms(35))

    var p_fix = RetryPolicy.fixed(4, Duration.ms(5))
    assert_equal(p_fix.next_delay(p_fix.initial_delay()), Duration.ms(5))
    assert_equal(RetryPolicy.immediate(2).initial_delay(), Duration.zero())
    assert_true("RetryPolicy(" in String(p_exp))


# ===-----------------------------------------------------------------------===#
# 2. Layer-0 Retry Tests
# ===-----------------------------------------------------------------------===#


def test_layer0_retry_exponential_backoff_and_stop() raises:
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)
    var st = _StatusBox()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    # 2a. Succeeds on 3rd attempt (attempt index 2) with exponential backoff 2ms -> 4ms
    var attempts = 0
    var attempts_ptr = Pointer(to=attempts).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    def _flaky_factory(attempt: Int) {imm attempts_ptr} -> _CondOutcomeSender:
        return _CondOutcomeSender(
            ok=(attempt >= 2),
            val=777,
            err=IoError.CONNREFUSED,
            counter=Optional(attempts_ptr),
        )

    var policy = RetryPolicy.exponential(
        max_attempts=4,
        initial_backoff=Duration.ms(2),
        backoff_multiplier=2.0,
        max_backoff=Duration.ms(10),
    )
    var op1 = retry_sender(_flaky_factory, policy).connect(
        _StatusReceiver(st_ptr)
    )
    op1.start(worker)
    # Attempt 0 failed synchronously -> sleeping 2ms on TimingWheel
    assert_equal(attempts, 1)
    assert_equal(st.values, 0)
    assert_false(env.wheel.is_empty())

    _advance_ms(env, worker, 1)
    assert_equal(attempts, 1)  # 1ms < 2ms

    _advance_ms(env, worker, 2)
    # Attempt 1 ran at ~3ms, failed -> sleeping 4ms on TimingWheel
    assert_equal(attempts, 2)
    assert_equal(st.values, 0)

    _advance_ms(env, worker, 3)
    assert_equal(attempts, 2)  # 3ms < 4ms

    _advance_ms(env, worker, 2)
    # Attempt 2 ran and succeeded!
    assert_equal(attempts, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 777)
    assert_true(env.wheel.is_empty())
    _ = op1

    # 2b. Exhausting max_attempts propagates last error
    st.reset()
    attempts = 0

    def _always_fail(attempt: Int) {imm attempts_ptr} -> _CondOutcomeSender:
        return _CondOutcomeSender(
            ok=False,
            val=0,
            err=IoError.CONNRESET,
            counter=Optional(attempts_ptr),
        )

    var op2 = Retry(_always_fail, RetryPolicy.immediate(3)).connect(
        _StatusReceiver(st_ptr)
    )
    op2.start(worker)
    assert_equal(attempts, 3)
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.CONNRESET.code)
    _ = op2

    # 2c. High-attempt synchronous retry (200 attempts, 0 backoff) never overflows stack
    st.reset()
    attempts = 0

    def _succeed_at_200(attempt: Int) {imm attempts_ptr} -> _CondOutcomeSender:
        return _CondOutcomeSender(
            ok=(attempt == 199),
            val=200,
            err=IoError.AGAIN,
            counter=Optional(attempts_ptr),
        )

    var op3 = Retry(_succeed_at_200, RetryPolicy.immediate(200)).connect(
        _StatusReceiver(st_ptr)
    )
    op3.start(worker)
    assert_equal(attempts, 200)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 200)
    _ = op3

    # 2d. Mid-backoff cancellation via StopToken cancels TimingWheel timer immediately!
    st.reset()
    attempts = 0
    var stop_src = StopSource()
    var op4 = WithStopToken(
        Retry(
            _always_fail,
            RetryPolicy.fixed(max_attempts=5, backoff=Duration.secs(10)),
        ),
        stop_src.token(),
    ).connect(_StatusReceiver(st_ptr))
    op4.start(worker)
    assert_equal(attempts, 1)
    assert_false(env.wheel.is_empty())
    _ = stop_src.request_stop(worker)
    _drain_worker(worker)
    assert_equal(attempts, 1)  # Never attempted #2!
    assert_equal(st.stopped, 1)
    assert_equal(st.errors, 0)
    assert_true(env.wheel.is_empty())
    _ = op4

    # 2e. Pre-stopped StopToken invokes factory 0 times
    st.reset()
    attempts = 0
    var op5 = WithStopToken(
        Retry(_always_fail, RetryPolicy.immediate(5)),
        stop_src.token(),
    ).connect(_StatusReceiver(st_ptr))
    op5.start(worker)
    assert_equal(attempts, 0)
    assert_equal(st.stopped, 1)
    _ = op5

    # 2f. Attempt failing with IoError.STOPPED never retries
    st.reset()
    attempts = 0

    def _stopped_err_factory(
        attempt: Int,
    ) {imm attempts_ptr} -> _CondOutcomeSender:
        return _CondOutcomeSender(
            ok=False,
            val=0,
            err=IoError.STOPPED,
            counter=Optional(attempts_ptr),
        )

    var op6 = Retry(_stopped_err_factory, RetryPolicy.immediate(5)).connect(
        _StatusReceiver(st_ptr)
    )
    op6.start(worker)
    assert_equal(attempts, 1)
    assert_equal(st.stopped, 1)
    assert_equal(st.errors, 0)
    _ = op6
    _ = stop_src
    _ = st
    _ = env


# ===-----------------------------------------------------------------------===#
# 3. Layer-0 Fallback & Recover Tests (Never Mask STOPPED / Cancellation)
# ===-----------------------------------------------------------------------===#


def test_layer0_fallback_and_recover_never_mask_stopped() raises:
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)
    var st = _StatusBox()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    var secondary_calls = 0
    var sec_ptr = Pointer(to=secondary_calls).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    # 3a. Fallback: primary fails with normal error -> secondary runs & succeeds
    var op_fb1 = fallback_sender(
        JustError[IoError, Int](IoError.CONNREFUSED),
        _CondOutcomeSender(ok=True, val=88, counter=Optional(sec_ptr)),
    ).connect(_StatusReceiver(st_ptr))
    op_fb1.start(worker)
    assert_equal(secondary_calls, 1)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 88)
    _ = op_fb1

    # 3b. Fallback MUST NOT mask set_stopped() from cancelled primary!
    st.reset()
    secondary_calls = 0
    var stop_src = StopSource()
    var op_fb2 = WithStopToken(
        Fallback(
            Then(SleepSender(Duration.secs(10)), _tag_101),
            _CondOutcomeSender(ok=True, val=99, counter=Optional(sec_ptr)),
        ),
        stop_src.token(),
    ).connect(_StatusReceiver(st_ptr))
    op_fb2.start(worker)
    _ = stop_src.request_stop(worker)
    _drain_worker(worker)
    assert_equal(secondary_calls, 0)
    assert_equal(st.stopped, 1)
    assert_equal(st.values, 0)
    assert_true(env.wheel.is_empty())
    _ = op_fb2

    # 3c. Fallback MUST NOT mask IoError.STOPPED!
    st.reset()
    secondary_calls = 0
    var op_fb3 = Fallback(
        JustError[IoError, Int](IoError.STOPPED),
        _CondOutcomeSender(ok=True, val=99, counter=Optional(sec_ptr)),
    ).connect(_StatusReceiver(st_ptr))
    op_fb3.start(worker)
    assert_equal(secondary_calls, 0)
    assert_equal(st.stopped, 1)
    assert_equal(st.values, 0)
    _ = op_fb3

    # 3d. Outer Timeout(Fallback(slow, secondary), 5ms) cancels primary & skips secondary!
    st.reset()
    secondary_calls = 0
    var op_fb4 = Timeout(
        Fallback(
            Then(SleepSender(Duration.secs(10)), _tag_101),
            _CondOutcomeSender(ok=True, val=99, counter=Optional(sec_ptr)),
        ),
        Duration.ms(5),
    ).connect(_StatusReceiver(st_ptr))
    op_fb4.start(worker)
    _advance_ms(env, worker, 6)
    assert_equal(secondary_calls, 0)
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.TIMED_OUT.code)
    assert_true(env.wheel.is_empty())
    _ = op_fb4

    # 3e. Inner Fallback(Timeout(slow, 5ms), secondary) DOES fall back because outer is NOT stopped!
    st.reset()
    secondary_calls = 0
    var op_fb5 = Fallback(
        Timeout(Then(SleepSender(Duration.secs(10)), _tag_101), Duration.ms(5)),
        _CondOutcomeSender(ok=True, val=555, counter=Optional(sec_ptr)),
    ).connect(_StatusReceiver(st_ptr))
    op_fb5.start(worker)
    _advance_ms(env, worker, 6)
    assert_equal(secondary_calls, 1)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 555)
    assert_true(env.wheel.is_empty())
    _ = op_fb5

    # 3f. Recover maps non-cancel error to value, but NEVER masks STOPPED/cancellation!
    st.reset()
    var handler_calls = 0
    var h_ptr = Pointer(to=handler_calls).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    def _counting_recover(err: IoError) {var h_ptr} -> Int:
        h_ptr[] += 1
        return Int(err.code)

    var op_rec1 = recover_sender(
        JustError[IoError, Int](IoError.CONNRESET), _counting_recover
    ).connect(_StatusReceiver(st_ptr))
    op_rec1.start(worker)
    assert_equal(handler_calls, 1)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, Int(IoError.CONNRESET.code))
    _ = op_rec1

    st.reset()
    handler_calls = 0

    def _counting_recover2(err: IoError) {var h_ptr} -> Int:
        h_ptr[] += 1
        return Int(err.code)

    var op_rec2 = Recover(
        JustError[IoError, Int](IoError.STOPPED), _counting_recover2
    ).connect(_StatusReceiver(st_ptr))
    op_rec2.start(worker)
    assert_equal(handler_calls, 0)
    assert_equal(st.stopped, 1)
    assert_equal(st.values, 0)
    _ = op_rec2

    st.reset()
    handler_calls = 0

    def _counting_recover3(err: IoError) {var h_ptr} -> Int:
        h_ptr[] += 1
        return Int(err.code)

    var op_rec3 = Timeout(
        Recover(
            Then(SleepSender(Duration.secs(10)), _tag_101), _counting_recover3
        ),
        Duration.ms(5),
    ).connect(_StatusReceiver(st_ptr))
    op_rec3.start(worker)
    _advance_ms(env, worker, 6)
    assert_equal(handler_calls, 0)
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.TIMED_OUT.code)
    assert_true(env.wheel.is_empty())
    _ = op_rec3

    # 3g. Linear not-Deinitable BufLease flows cleanly through Fallback & Recover!
    var recycler = _MockRecycler()
    var rec_ptr = Pointer(to=recycler).unsafe_origin_cast[MutUntrackedOrigin]()
    var obs_len = 0
    var obs_ptr = Pointer(to=obs_len).unsafe_origin_cast[MutUntrackedOrigin]()
    var lease_stopped = 0
    var lstop_ptr = Pointer(to=lease_stopped).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var dummy_byte: UInt8 = 42
    var byte_ptr = Pointer(to=dummy_byte).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var lease1 = BufLease(UInt16(0), UInt16(1), byte_ptr, 64, UInt32(0))
    var op_lin_fb = Fallback(
        JustError[IoError, BufLease](IoError.AGAIN), Just(lease1^)
    ).connect(_LeaseReceiver(rec_ptr, obs_ptr, lstop_ptr))
    op_lin_fb.start(worker)
    assert_equal(obs_len, 64)
    assert_equal(recycler.recycled_count, 1)
    _ = op_lin_fb

    var lease2 = BufLease(UInt16(0), UInt16(2), byte_ptr, 32, UInt32(0))

    def _recover_lease(err: IoError) {var byte_ptr} -> BufLease:
        return BufLease(UInt16(0), UInt16(3), byte_ptr, 16, UInt32(0))

    var op_lin_rec = Recover(Just(lease2^), _recover_lease).connect(
        _LeaseReceiver(rec_ptr, obs_ptr, lstop_ptr)
    )
    op_lin_rec.start(worker)
    assert_equal(obs_len, 32)
    assert_equal(recycler.recycled_count, 2)
    _ = op_lin_rec

    _ = dummy_byte
    _ = stop_src
    _ = st
    _ = env


# ===-----------------------------------------------------------------------===#
# 4. Layer-0 Timeout & Nested Cancellation Tests
# ===-----------------------------------------------------------------------===#


def test_layer0_timeout_and_nested_stop_cancellation() raises:
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)
    var st = _StatusBox()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    # 4a. Fast sender completes before deadline and cancels timer
    var op1 = timeout_sender(
        Then(SleepSender(Duration.ms(2)), _tag_101), Duration.ms(20)
    ).connect(_StatusReceiver(st_ptr))
    op1.start(worker)
    _advance_ms(env, worker, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 101)
    assert_true(env.wheel.is_empty())
    _ = op1

    # 4b. Nested Timeout(Timeout(10s, 5s), 4ms) cancels BOTH inner timer & 10s sleep at 4ms!
    st.reset()
    var op2 = Timeout(
        Timeout(
            Then(SleepSender(Duration.secs(10)), _tag_101), Duration.secs(5)
        ),
        Duration.ms(4),
    ).connect(_StatusReceiver(st_ptr))
    op2.start(worker)
    _advance_ms(env, worker, 5)
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.TIMED_OUT.code)
    assert_true(env.wheel.is_empty())
    _ = op2

    # 4c. WithStopToken(Timeout(10s, 5s), tok) cancels immediately on external stop!
    st.reset()
    var src = StopSource()
    var op3 = WithStopToken(
        Timeout(
            Then(SleepSender(Duration.secs(10)), _tag_101), Duration.secs(5)
        ),
        src.token(),
    ).connect(_StatusReceiver(st_ptr))
    op3.start(worker)
    _ = src.request_stop(worker)
    _drain_worker(worker)
    assert_equal(st.stopped, 1)
    assert_equal(st.errors, 0)
    assert_true(env.wheel.is_empty())
    _ = op3

    # 4d. Timeout wrapping Retry cancels mid-backoff at deadline!
    st.reset()
    var attempts = 0
    var attempts_ptr = Pointer(to=attempts).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    def _fail_factory(attempt: Int) {imm attempts_ptr} -> _CondOutcomeSender:
        return _CondOutcomeSender(
            ok=False, val=0, err=IoError.AGAIN, counter=Optional(attempts_ptr)
        )

    var op4 = Timeout(
        Retry(_fail_factory, RetryPolicy.fixed(10, Duration.ms(20))),
        Duration.ms(30),
    ).connect(_StatusReceiver(st_ptr))
    op4.start(worker)
    assert_equal(attempts, 1)
    _advance_ms(env, worker, 21)
    assert_equal(attempts, 2)
    _advance_ms(env, worker, 15)
    assert_equal(attempts, 2)  # Cancelled at 30ms before 40ms attempt #3!
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.TIMED_OUT.code)
    assert_true(env.wheel.is_empty())
    _ = op4
    _ = src
    _ = st
    _ = env


# ===-----------------------------------------------------------------------===#
# 5. Layer-0 Race, HedgedRace & HedgedSelect Tests
# ===-----------------------------------------------------------------------===#


def test_layer0_race_immediate_and_hedged() raises:
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)
    var st = _StatusBox()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    # 5a. Immediate Race: fast branch (2ms) beats slow branch (10s) and cancels it
    var op1 = race_sender(
        Then(SleepSender(Duration.secs(10)), _tag_101),
        Then(SleepSender(Duration.ms(2)), _tag_202),
    ).connect(_StatusReceiver(st_ptr))
    op1.start(worker)
    _advance_ms(env, worker, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 202)
    assert_true(env.wheel.is_empty())
    _ = op1

    # 5b. Immediate Race: branch 1 errors, branch 2 succeeds!
    st.reset()
    var op2 = Race(
        JustError[IoError, Int](IoError.CONNREFUSED),
        Then(SleepSender(Duration.ms(2)), _tag_202),
    ).connect(_StatusReceiver(st_ptr))
    op2.start(worker)
    _advance_ms(env, worker, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 202)
    assert_true(env.wheel.is_empty())
    _ = op2

    # 5c. Hedged Race: primary wins BEFORE hedge_delay -> backup NEVER starts!
    st.reset()
    var backup_started = 0
    var b_ptr = Pointer(to=backup_started).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var op3 = hedged_race_sender(
        Then(SleepSender(Duration.ms(2)), _tag_101),
        _CondOutcomeSender(ok=True, val=202, counter=Optional(b_ptr)),
        Duration.ms(20),
    ).connect(_StatusReceiver(st_ptr))
    op3.start(worker)
    _advance_ms(env, worker, 3)
    assert_equal(backup_started, 0)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 101)
    assert_true(env.wheel.is_empty())
    _ = op3

    # 5d. Hedged Race: slow primary (10s), hedge fires at 5ms, backup wins at 7ms -> primary cancelled!
    st.reset()
    var op4 = Race.hedged(
        Then(SleepSender(Duration.secs(10)), _tag_101),
        Then(SleepSender(Duration.ms(2)), _tag_202),
        Duration.ms(5),
    ).connect(_StatusReceiver(st_ptr))
    op4.start(worker)
    _advance_ms(env, worker, 4)
    assert_equal(st.values, 0)  # Hedge hasn't fired yet
    _advance_ms(
        env, worker, 2
    )  # t=6ms: hedge fired at 5ms, backup running (2ms)
    assert_equal(st.values, 0)
    _advance_ms(
        env, worker, 3
    )  # t=9ms: backup finished at ~7ms, cancelled 10s primary!
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 202)
    assert_true(env.wheel.is_empty())
    _ = op4

    # 5e. Hedged Race: primary fails at 2ms BEFORE 500ms hedge delay -> backup launches immediately!
    st.reset()
    backup_started = 0
    var op5 = hedged_race_sender(
        AfterDelay(
            JustError[IoError, Int](IoError.CONNREFUSED), Duration.ms(2)
        ),
        _CondOutcomeSender(ok=True, val=303, counter=Optional(b_ptr)),
        Duration.ms(500),
    ).connect(_StatusReceiver(st_ptr))
    op5.start(worker)
    _advance_ms(env, worker, 3)
    assert_equal(backup_started, 1)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 303)
    assert_true(env.wheel.is_empty())
    _ = op5

    # 5f. Timeout wrapping Hedged Race cancels both branches immediately!
    st.reset()
    var op6 = Timeout(
        Race.hedged(
            Then(SleepSender(Duration.secs(10)), _tag_101),
            Then(SleepSender(Duration.secs(10)), _tag_202),
            Duration.ms(3),
        ),
        Duration.ms(8),
    ).connect(_StatusReceiver(st_ptr))
    op6.start(worker)
    _advance_ms(env, worker, 4)  # Hedge fires, both 10s branches active
    _advance_ms(env, worker, 6)  # 8ms timeout fires -> cancels both!
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.TIMED_OUT.code)
    assert_true(env.wheel.is_empty())
    _ = op6

    # 5g. HedgedSelect (directly built on IoSelect + AfterDelay)
    st.reset()
    var op7 = hedged_select_sender(
        Then(SleepSender(Duration.secs(10)), _tag_101),
        Then(SleepSender(Duration.ms(2)), _tag_202),
        Duration.ms(5),
    ).connect(_StatusReceiver(st_ptr))
    op7.start(worker)
    _advance_ms(env, worker, 6)
    _advance_ms(env, worker, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 202)
    assert_true(env.wheel.is_empty())
    _ = op7
    _ = st
    _ = env


# ===-----------------------------------------------------------------------===#
# 6. Layer-0 `|` / `&` / `group` Algebra Composition & Conditional Traits
# ===-----------------------------------------------------------------------===#


def test_layer0_algebra_composition_and_stop_aware_traits() raises:
    # 6a. Comptime conditional StopAwareSender & ComposableSender verification!
    comptime assert conforms_to(
        Retry[SleepSender, type_of(_sleep_factory)], ComposableSender
    )
    comptime assert conforms_to(
        Retry[SleepSender, type_of(_sleep_factory)], StopAwareSender
    )
    comptime assert conforms_to(
        Retry[Just[Int], type_of(_just_factory)], ComposableSender
    )
    comptime assert not conforms_to(
        Retry[Just[Int], type_of(_just_factory)], StopAwareSender
    )
    comptime assert conforms_to(
        Fallback[SleepSender, SleepSender], StopAwareSender
    )
    comptime assert not conforms_to(
        Fallback[SleepSender, Just[NoneType]], StopAwareSender
    )
    comptime assert conforms_to(
        Recover[SleepSender, IoError, NoneType, type_of(_recover_none)],
        StopAwareSender,
    )
    comptime assert not conforms_to(
        Recover[Just[Int], IoError, Int, type_of(_recover_neg_err)],
        StopAwareSender,
    )
    comptime assert conforms_to(Timeout[SleepSender], StopAwareSender)
    comptime assert not conforms_to(Timeout[Just[Int]], StopAwareSender)
    comptime assert conforms_to(AfterDelay[SleepSender], StopAwareSender)
    comptime assert not conforms_to(AfterDelay[Just[Int]], StopAwareSender)
    comptime assert conforms_to(Race[SleepSender, SleepSender], StopAwareSender)
    comptime assert not conforms_to(
        Race[SleepSender, Just[NoneType]], StopAwareSender
    )
    comptime assert conforms_to(
        HedgedSelect[SleepSender, SleepSender], StopAwareSender
    )
    comptime assert not conforms_to(
        HedgedSelect[SleepSender, Just[NoneType]], StopAwareSender
    )

    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)
    var st = _StatusBox()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

    # 6b. Pipe chain: SleepSender | then | timeout_after | fallback_to | then
    var op1 = (
        SleepSender(Duration.secs(5))
        | then(_tag_101)
        | timeout_after(Duration.ms(2))
        | fallback_to(Just(Int(77)))
        | then(_add_one)
    ).connect(_StatusReceiver(st_ptr))
    op1.start(worker)
    _advance_ms(env, worker, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 78)
    assert_true(env.wheel.is_empty())
    _ = op1

    # 6c. Core `with_timeout` coexists cleanly alongside `perno.resilience`!
    st.reset()
    var op2 = (
        SleepSender(Duration.secs(5))
        | then(_tag_101)
        | with_timeout(Duration.ms(2))
        | fallback_to(Just(Int(99)))
    ).connect(_StatusReceiver(st_ptr))
    op2.start(worker)
    _advance_ms(env, worker, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 99)
    assert_true(env.wheel.is_empty())
    _ = op2

    # 6d. Pipe `recover_with` maps normal error, never masks STOPPED!
    st.reset()
    var op3 = (
        JustError[IoError, Int](IoError.CONNREFUSED)
        | recover_with(_recover_neg_err)
        | then(_add_one)
    ).connect(_StatusReceiver(st_ptr))
    op3.start(worker)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, Int(IoError.CONNREFUSED.code) + 1)
    _ = op3

    st.reset()
    var op4 = (
        JustError[IoError, Int](IoError.STOPPED)
        | recover_with(_recover_neg_err)
    ).connect(_StatusReceiver(st_ptr))
    op4.start(worker)
    assert_equal(st.stopped, 1)
    assert_equal(st.values, 0)
    _ = op4

    # 6e. Pipe `race_with`, `hedged_with`, `delay_by` + outer `with_stop_token`
    st.reset()
    var op5 = (
        SleepSender(Duration.secs(5))
        | then(_tag_101)
        | race_with(SleepSender(Duration.ms(2)) | then(_tag_202))
    ).connect(_StatusReceiver(st_ptr))
    op5.start(worker)
    _advance_ms(env, worker, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 202)
    assert_true(env.wheel.is_empty())
    _ = op5

    st.reset()
    var op6 = (
        SleepSender(Duration.secs(5))
        | then(_tag_101)
        | hedged_with(
            SleepSender(Duration.ms(2)) | then(_tag_202), Duration.ms(4)
        )
    ).connect(_StatusReceiver(st_ptr))
    op6.start(worker)
    _advance_ms(env, worker, 5)
    _advance_ms(env, worker, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 202)
    assert_true(env.wheel.is_empty())
    _ = op6

    st.reset()
    var op7 = (
        Just(Int(55))
        | delay_by(Duration.ms(3))
        | timeout_after(Duration.ms(20))
    ).connect(_StatusReceiver(st_ptr))
    op7.start(worker)
    _advance_ms(env, worker, 4)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 55)
    assert_true(env.wheel.is_empty())
    _ = op7

    # 6f. Associative `&` fan-out and `group(...)` mixing resilience + core senders!
    st.reset()

    def _retry_42(attempt: Int) -> _CondOutcomeSender:
        return _CondOutcomeSender(ok=(attempt >= 1), val=42, err=IoError.AGAIN)

    var op8 = (
        Retry(_retry_42, RetryPolicy.fixed(3, Duration.ms(2)))
        & (JustError[IoError, Int](IoError.IO) | fallback_to(Just(Int(20))))
        & (
            SleepSender(Duration.ms(1))
            | then(_tag_101)
            | timeout_after(Duration.ms(50))
        )
    ) | then(_sum3)
    var st8 = op8^.connect(_StatusReceiver(st_ptr))
    st8.start(worker)
    _advance_ms(env, worker, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 163)
    assert_true(env.wheel.is_empty())
    _ = st8

    st.reset()
    var op9 = (
        group(
            (Just(Int(10)) | delay_by(Duration.ms(1)))
            & (JustError[IoError, Int](IoError.IO) | fallback_to(Just(Int(30))))
        )
        & (
            SleepSender(Duration.ms(2))
            | then(_tag_101)
            | race_with(SleepSender(Duration.secs(5)) | then(_tag_202))
        )
    ) | then(_sum_nested)
    var st9 = op9^.connect(_StatusReceiver(st_ptr))
    st9.start(worker)
    _advance_ms(env, worker, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 141)
    assert_true(env.wheel.is_empty())
    _ = st9

    # 6g. Async Retry wrapping Timeout(SleepSender) — attempt 0 times out at 2ms,
    # backs off 3ms, attempt 1 finishes in 1ms!
    st.reset()
    var async_tries = 0
    var at_ptr = Pointer(to=async_tries).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    def _async_timeout_attempt(
        attempt: Int,
    ) {imm at_ptr} -> Timeout[Then[SleepSender, Int, type_of(_tag_101)]]:
        at_ptr[] += 1
        var work_dur = Duration.secs(5) if attempt == 0 else Duration.ms(1)
        return (
            SleepSender(work_dur)
            | then(_tag_101)
            | timeout_after(Duration.ms(2))
        )

    var op10 = Retry(
        _async_timeout_attempt, RetryPolicy.fixed(3, Duration.ms(3))
    ).connect(_StatusReceiver(st_ptr))
    op10.start(worker)
    assert_equal(async_tries, 1)
    _advance_ms(
        env, worker, 3
    )  # Attempt 0 times out at 2ms -> 3ms backoff starts
    assert_equal(async_tries, 1)
    _advance_ms(
        env, worker, 4
    )  # Backoff expires -> attempt 1 starts (1ms sleep)
    assert_equal(async_tries, 2)
    _advance_ms(env, worker, 2)  # Attempt 1 succeeds!
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 101)
    assert_true(env.wheel.is_empty())
    _ = op10

    # 6h. Linear BufLease through `|` + `fallback_to` and `recover_with`!
    var recycler = _MockRecycler()
    var rec_ptr = Pointer(to=recycler).unsafe_origin_cast[MutUntrackedOrigin]()
    var obs_len = 0
    var obs_ptr = Pointer(to=obs_len).unsafe_origin_cast[MutUntrackedOrigin]()
    var lease_stopped = 0
    var lstop_ptr = Pointer(to=lease_stopped).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()
    var dummy_byte: UInt8 = 7
    var byte_ptr = Pointer(to=dummy_byte).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    var lease_fb = BufLease(UInt16(0), UInt16(10), byte_ptr, 48, UInt32(0))
    var op_l1 = (
        JustError[IoError, BufLease](IoError.AGAIN)
        | fallback_to(Just(lease_fb^))
    ).connect(_LeaseReceiver(rec_ptr, obs_ptr, lstop_ptr))
    op_l1.start(worker)
    assert_equal(obs_len, 48)
    assert_equal(recycler.recycled_count, 1)
    _ = op_l1

    def _mk_rec_lease(err: IoError) {imm byte_ptr} -> BufLease:
        return BufLease(UInt16(0), UInt16(11), byte_ptr, 24, UInt32(0))

    var op_l2 = (
        JustError[IoError, BufLease](IoError.CONNRESET)
        | recover_with(_mk_rec_lease)
    ).connect(_LeaseReceiver(rec_ptr, obs_ptr, lstop_ptr))
    op_l2.start(worker)
    assert_equal(obs_len, 24)
    assert_equal(recycler.recycled_count, 2)
    _ = op_l2

    # Outer StopToken cancels pipe chain via `with_stop_token`
    st.reset()
    var stop_src = StopSource()
    var op_stp = (
        SleepSender(Duration.secs(5))
        | then(_tag_101)
        | timeout_after(Duration.secs(2))
        | fallback_to(Just(Int(1)))
        | with_stop_token(stop_src.token())
    ).connect(_StatusReceiver(st_ptr))
    op_stp.start(worker)
    _ = stop_src.request_stop(worker)
    _drain_worker(worker)
    assert_equal(st.stopped, 1)
    assert_equal(st.values, 0)
    assert_true(env.wheel.is_empty())
    _ = op_stp
    _ = stop_src
    _ = dummy_byte
    _ = st
    _ = env


# ===-----------------------------------------------------------------------===#
# 7. Layer-0 Zero Heap Allocation Verification (`alloc_spy == 0`)
# ===-----------------------------------------------------------------------===#


def test_layer0_resilience_zero_alloc_spy() raises:
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)
    var st = _StatusBox()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()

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
        # Prove alloc_spy is genuinely intercepting heap allocations before resetting!
        reset_fn()
        var probe = List[Int](capacity=16)
        probe.append(1)
        # Escape pointer so LLVM -O3 cannot dead-eliminate the probe malloc.
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](probe.unsafe_ptr())
        var probe_allocs = count_fn()
        assert_true(
            probe_allocs > UInt64(0),
            "alloc_spy probe failed to observe heap allocation",
        )
        _ = probe^
        reset_fn()

    def _retry_f(attempt: Int) -> _CondOutcomeSender:
        return _CondOutcomeSender(ok=(attempt >= 2), val=42, err=IoError.AGAIN)

    var cb_spy = CircuitBreaker(
        failure_threshold=2,
        open_duration=Duration.ms(2),
        half_open_max_probes=1,
        success_threshold=1,
    )
    var tb_spy = TokenBucket(refill_rate_per_sec=1000.0, capacity=2.0)
    var gcra_spy = GcraRateLimiter.from_interval(Duration.ms(1), burst=2)
    var bh_spy = Bulkhead(2)
    var rl_hits = 0

    for iter_i in range(200):
        # 1. Retry with exponential backoff on TimingWheel (default no-jitter)
        var op_r = Retry(
            _retry_f,
            RetryPolicy.exponential(4, Duration.ms(1), 2.0, Duration.ms(5)),
        ).connect(_StatusReceiver(st_ptr))
        op_r.start(worker)
        _advance_ms(env, worker, 2)
        _advance_ms(env, worker, 3)
        _ = op_r

        # 1b. Retry with seeded JitterMode.FULL + should_retry predicate (0 heap allocs!)
        var op_rj = retry_sender(
            _retry_f,
            RetryPolicy.exponential(
                4, Duration.ms(1), 2.0, Duration.ms(4)
            ).with_jitter(JitterMode.FULL, UInt64(1000 + iter_i)),
            retryable_io_error,
        ).connect(_StatusReceiver(st_ptr))
        op_rj.start(worker)
        _advance_ms(env, worker, 5)
        _advance_ms(env, worker, 5)
        _ = op_rj

        # 1c. CircuitBreakerSender full CLOSED -> OPEN -> HALF_OPEN -> CLOSED cycle (0 heap allocs!)
        var op_cb1 = (
            JustError[IoError, Int](IoError.CONNRESET)
            | with_circuit_breaker(cb_spy)
        ).connect(_StatusReceiver(st_ptr))
        op_cb1.start(worker)
        _ = op_cb1
        var op_cb2 = (
            JustError[IoError, Int](IoError.CONNRESET)
            | with_circuit_breaker(cb_spy)
        ).connect(_StatusReceiver(st_ptr))
        op_cb2.start(worker)
        _ = op_cb2
        # Now OPEN -> fast-fail with CircuitBreaker.OPEN_ERROR
        var op_cb3 = (Just(Int(7)) | with_circuit_breaker(cb_spy)).connect(
            _StatusReceiver(st_ptr)
        )
        op_cb3.start(worker)
        _ = op_cb3
        # Advance past open_duration -> HALF_OPEN probe succeeds -> CLOSED
        _advance_ms(env, worker, 3)
        var op_cb4 = (Just(Int(8)) | with_circuit_breaker(cb_spy)).connect(
            _StatusReceiver(st_ptr)
        )
        op_cb4.start(worker)
        _ = op_cb4

        # 1d. Rate limiters (`TokenBucket` + `GcraRateLimiter`) & `Bulkhead` (0 heap allocs!)
        if tb_spy.try_acquire(env.now_ns):
            rl_hits += 1
        if gcra_spy.try_acquire(env.now_ns):
            rl_hits += 1
        var op_bh = bh_spy.acquire_raw_sender(1).connect(
            _StatusReceiver(st_ptr)
        )
        op_bh.start(worker)
        _ = op_bh
        bh_spy.release(1)

        # 2. Fallback (both fallback path and stopped-propagation path)
        var op_f = (
            JustError[IoError, Int](IoError.IO) | fallback_to(Just(Int(11)))
        ).connect(_StatusReceiver(st_ptr))
        op_f.start(worker)
        _ = op_f

        var stop_s = StopSource()
        var op_fs = (
            SleepSender(Duration.secs(5))
            | then(_tag_101)
            | fallback_to(Just(Int(11)))
            | with_stop_token(stop_s.token())
        ).connect(_StatusReceiver(st_ptr))
        op_fs.start(worker)
        _ = stop_s.request_stop(worker)
        _drain_worker(worker)
        _ = op_fs

        # 3. Recover pipe
        var op_rec = (
            JustError[IoError, Int](IoError.CONNRESET)
            | recover_with(_recover_neg_err)
        ).connect(_StatusReceiver(st_ptr))
        op_rec.start(worker)
        _ = op_rec

        # 4. Timeout (plain & outer-stoppable via `|`)
        var op_t1 = (
            SleepSender(Duration.secs(5))
            | then(_tag_101)
            | timeout_after(Duration.ms(2))
        ).connect(_StatusReceiver(st_ptr))
        op_t1.start(worker)
        _advance_ms(env, worker, 3)
        _ = op_t1

        var op_t2 = (
            SleepSender(Duration.secs(5))
            | then(_tag_101)
            | timeout_after(Duration.secs(2))
            | with_stop_token(stop_s.token())
        ).connect(_StatusReceiver(st_ptr))
        op_t2.start(worker)
        _ = op_t2

        # 5. Hedged Race & HedgedSelect via `|`
        var op_race = (
            SleepSender(Duration.secs(5))
            | then(_tag_101)
            | hedged_with(
                SleepSender(Duration.ms(1)) | then(_tag_202), Duration.ms(2)
            )
        ).connect(_StatusReceiver(st_ptr))
        op_race.start(worker)
        _advance_ms(env, worker, 3)
        _advance_ms(env, worker, 2)
        _ = op_race

        var op_hs = hedged_select_sender(
            SleepSender(Duration.ms(1)) | then(_tag_101),
            SleepSender(Duration.ms(2)) | then(_tag_202),
            Duration.ms(10),
        ).connect(_StatusReceiver(st_ptr))
        op_hs.start(worker)
        _advance_ms(env, worker, 2)
        _ = op_hs

        # 6. Composed `&` + `|` resilience fan-out
        var op_fan = (
            (
                (
                    JustError[IoError, Int](IoError.IO)
                    | fallback_to(Just(Int(1)))
                )
                & (
                    JustError[IoError, Int](IoError.AGAIN)
                    | recover_with(_recover_neg_err)
                )
                & (Just(Int(3)) | delay_by(Duration.ms(1)))
            )
            | then(_sum3)
        ).connect(_StatusReceiver(st_ptr))
        op_fan.start(worker)
        _advance_ms(env, worker, 2)
        _ = op_fan
        _ = stop_s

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
                t"Layer-0 resilience senders allocated {allocs} times on heap!"
            ),
        )
    assert_equal(st.values, 200 * 9)
    assert_equal(st.errors, 200 * 4)
    assert_equal(st.stopped, 200 * 2)
    assert_equal(bh_spy.available(), 2)
    assert_true(rl_hits > 0)
    assert_true(env.wheel.is_empty())
    _ = bh_spy
    _ = cb_spy
    _ = st
    _ = env


# ===-----------------------------------------------------------------------===#
# 7. Layer-1 SimProactor DST Tests (Virtual Clock Determinism, 0 Wall Sleeps!)
# ===-----------------------------------------------------------------------===#


def _dst_resilience_suite[I: Io](mut io: I) raises -> Tuple[Int, Int, Int, Int]:
    """Generic Layer-1 resilience suite running unmodified on SimProactor DST & live DefaultProactor.
    """
    # 7a. Retry with exponential backoff: 10ms -> 20ms -> 40ms (succeeds on attempt 3)
    var retry_attempts = 0

    def _flaky_op(
        mut sio: I, attempt: Int, tok: StopToken
    ) raises IoError {mut retry_attempts} -> Int:
        retry_attempts += 1
        if attempt < 3:
            raise IoError.CONNREFUSED
        return 42 + attempt

    var retry_val = retry(
        io,
        RetryPolicy.exponential(
            max_attempts=5,
            initial_backoff=Duration.ms(10),
            backoff_multiplier=2.0,
            max_backoff=Duration.ms(50),
        ),
        _flaky_op,
    )
    assert_equal(retry_attempts, 4)
    assert_equal(retry_val, 45)

    # 7b. Timeout cancelling a 30-second sleep_stoppable in 25ms virtual time!
    var saw_timeout = False
    try:

        def _very_slow(mut sio: I, tok: StopToken) raises IoError -> Int:
            sleep_stoppable(sio, Duration.secs(30), tok)
            return 1

        _ = timeout(io, Duration.ms(25), _very_slow)
    except err:
        saw_timeout = err == IoError.TIMED_OUT
    assert_true(saw_timeout, "expected Layer-1 timeout to raise TIMED_OUT")

    # 7c. Fallback MUST NOT mask outer timeout cancellation!
    var fb_secondary_ran = False
    var fb_outer_tmo = False
    try:

        def _outer_work(
            mut sio: I, tok: StopToken
        ) raises IoError {mut fb_secondary_ran} -> Int:
            def _prim(mut pio: I, ptok: StopToken) raises IoError -> Int:
                sleep_stoppable(pio, Duration.secs(30), ptok)
                return 1

            def _sec(
                mut pio: I, ptok: StopToken
            ) raises IoError {mut fb_secondary_ran} -> Int:
                fb_secondary_ran = True
                return 2

            return fallback(sio, _prim, _sec, tok)

        _ = timeout(io, Duration.ms(15), _outer_work)
    except err:
        fb_outer_tmo = err == IoError.TIMED_OUT
    assert_true(fb_outer_tmo, "outer timeout must propagate TIMED_OUT")
    assert_false(
        fb_secondary_ran, "fallback must NEVER mask outer cancellation/timeout"
    )

    # 7d. Fallback DOES catch an inner timeout when outer is NOT cancelled!
    def _inner_tmo_prim(mut sio: I, tok: StopToken) raises IoError -> Int:
        def _slow_inner(mut iio: I, itok: StopToken) raises IoError -> Int:
            sleep_stoppable(iio, Duration.secs(10), itok)
            return 1

        return timeout(sio, Duration.ms(10), _slow_inner, tok)

    def _cache_sec(mut sio: I, tok: StopToken) raises IoError -> Int:
        return 300

    var fb_val = fallback(io, _inner_tmo_prim, _cache_sec)
    assert_equal(fb_val, 300)

    # 7e. Recover maps non-cancel error to value, never masks outer cancellation!
    def _fail_io(mut sio: I) raises IoError -> Int:
        raise IoError.CONNRESET

    var rec_val = recover(io, _fail_io, _recover_neg_err)
    assert_equal(rec_val, Int(IoError.CONNRESET.code))

    var rec_handler_ran = False
    var rec_stopped = False
    var stop_src = StopSource()
    _ = stop_src.request_stop(io.worker())
    try:

        def _rec_h(err: IoError) {mut rec_handler_ran} -> Int:
            rec_handler_ran = True
            return 0

        _ = recover(io, _fail_io, _rec_h, stop_src.token())
    except err:
        rec_stopped = err == IoError.STOPPED
    assert_true(rec_stopped)
    assert_false(rec_handler_ran)
    _ = stop_src

    # 7f. Hedged race: primary takes 30s, hedge fires at 20ms, backup wins in 5ms & cancels primary!
    var primary_cancelled = False

    def _slow_primary(
        mut sio: I, tok: StopToken
    ) raises IoError {mut primary_cancelled} -> Int:
        try:
            sleep_stoppable(sio, Duration.secs(30), tok)
            return 100
        except err:
            if err == IoError.STOPPED:
                primary_cancelled = True
            raise err

    def _fast_backup(mut sio: I, tok: StopToken) raises IoError -> Int:
        sleep_stoppable(sio, Duration.ms(5), tok)
        return 202

    var hedged_val = hedged_race(
        io, _slow_primary, _fast_backup, Duration.ms(20)
    )
    assert_equal(hedged_val, 202)
    assert_true(primary_cancelled, "hedged_race must cancel losing primary")

    # 7g. Hedged race: primary wins in 2ms BEFORE 500ms hedge delay -> backup NEVER runs!
    var backup_ran = False

    def _fast_primary(mut sio: I, tok: StopToken) raises IoError -> Int:
        sleep_stoppable(sio, Duration.ms(2), tok)
        return 111

    def _unused_backup(
        mut sio: I, tok: StopToken
    ) raises IoError {mut backup_ran} -> Int:
        backup_ran = True
        return 222

    var fast_val = hedged_race(
        io, _fast_primary, _unused_backup, Duration.ms(500)
    )
    assert_equal(fast_val, 111)
    assert_false(backup_ran, "backup must not start if primary wins early")

    # 7h. Hedged race: primary fails at 2ms BEFORE 5s hedge delay -> backup launches immediately!
    def _early_fail_primary(mut sio: I, tok: StopToken) raises IoError -> Int:
        sleep_stoppable(sio, Duration.ms(2), tok)
        raise IoError.CONNREFUSED

    def _fast_failover_backup(mut sio: I, tok: StopToken) raises IoError -> Int:
        sleep_stoppable(sio, Duration.ms(3), tok)
        return 404

    var failover_val = hedged_race(
        io, _early_fail_primary, _fast_failover_backup, Duration.secs(5)
    )
    assert_equal(failover_val, 404)

    # 7h2. Hedged race: primary raising STOPPED propagates STOPPED without starting backup!
    var stopped_backup_ran = False
    var saw_stopped_hedge = False
    try:

        def _stopped_primary(mut sio: I, tok: StopToken) raises IoError -> Int:
            sleep_stoppable(sio, Duration.ms(2), tok)
            raise IoError.STOPPED

        def _never_backup(
            mut sio: I, tok: StopToken
        ) raises IoError {mut stopped_backup_ran} -> Int:
            stopped_backup_ran = True
            return 999

        _ = hedged_race(io, _stopped_primary, _never_backup, Duration.secs(5))
    except err:
        saw_stopped_hedge = err == IoError.STOPPED
    assert_true(saw_stopped_hedge, "hedged_race must propagate primary STOPPED")
    assert_false(
        stopped_backup_ran,
        "hedged_race must not launch backup when primary raises STOPPED",
    )

    # 7i. Layer-1 Sender race/timeout/select helpers on `io`
    var sender_race_val = hedged_race_senders(
        io,
        Then(SleepSender(Duration.secs(10)), _tag_101),
        Then(SleepSender(Duration.ms(2)), _tag_202),
        Duration.ms(5),
    )
    assert_equal(sender_race_val, 202)

    var sel_val = hedged_select(
        io,
        Then(SleepSender(Duration.secs(10)), _tag_101),
        Then(SleepSender(Duration.ms(2)), _tag_202),
        Duration.ms(5),
    )
    assert_true(sel_val.is_second())
    assert_equal(sel_val^.take_second(), 202)

    var tmo_s_val = timeout_sender_io(
        io, Duration.ms(50), Then(SleepSender(Duration.ms(1)), _tag_101)
    )
    assert_equal(tmo_s_val, 101)

    return (retry_val, fb_val, hedged_val, failover_val)


def test_layer1_sim_proactor_dst_deterministic_virtual_time() raises:
    """Runs 20 deterministic SimProactor DST seeds exercising seconds of virtual time in < 10 ms wall time!
    """
    var clock = CalibratedClock()
    var t0 = clock.now_ns()

    var faults = SimFaultConfig(
        short_io_pct=UInt8(40),
        reorder_pct=UInt8(20),
        min_delay_ns=UInt64(500),
        max_delay_ns=UInt64(5_000),
    )

    for s in range(20):
        var cfg = ProactorConfig(seed=UInt64(9000 + s), sim_faults=faults)
        var sim_shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
        var sim_exec = FiberExecutor(sim_shard)

        def _run_sim(
            mut io: FiberIo[SimProactor],
        ) raises -> Tuple[Int, Int, Int, Int]:
            return _dst_resilience_suite(io)

        var res = sim_exec.run_fiber(_run_sim)
        assert_equal(res[0], 45)
        assert_equal(res[1], 300)
        assert_equal(res[2], 202)
        assert_equal(res[3], 404)

        var vnow = sim_shard.proactor_ref().virtual_now_ns
        # Virtual time advanced across backoffs (70ms) + timeouts (25+15+10ms) + races (~47ms)
        # while NEVER waiting out any of the 30s / 10s / 5s cancelled timers!
        assert_true(
            vnow >= Duration.ms(140).as_ns(),
            String(t"expected virtual clock >= 140ms, got {vnow} ns"),
        )
        assert_true(
            vnow < Duration.secs(2).as_ns(),
            String(
                t"cancelled 30s/10s/5s timers leaked into virtual clock:"
                t" {vnow} ns"
            ),
        )
        assert_true(sim_shard.proactor_ref().verify_zero_leaks())
        _ = sim_exec^
        _ = sim_shard^

    var wall_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    assert_true(
        wall_ms < 50.0,
        String(
            t"20 SimProactor resilience DST runs took {wall_ms} ms real wall"
            t" time (expected < 50 ms)"
        ),
    )


# ===-----------------------------------------------------------------------===#
# 8. Live DefaultProactor Tests (Loopback TCP + FiberExecutor + ProactorIo)
# ===-----------------------------------------------------------------------===#


def _live_tcp_resilience_demo[I: Io](mut io: I) raises -> Tuple[Int, Int, Bool]:
    """Exercises retry + timeout + hedged_race over real loopback TCP sockets.
    """
    with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as listener:
        var addr = listener[].local_addr()
        var stop_src = StopSource()
        var srv_grp = IoGroup.for_io(io)
        var req_count = 0

        def _server(
            mut sio: I, var tok: StopToken
        ) raises {var listener, mut req_count}:
            var conn_grp = IoGroup.for_io(sio)
            while True:
                var stream: TcpStream
                try:
                    stream = listener[].accept_stoppable(sio, tok)
                except err:
                    if err == IoError.STOPPED or err == IoError.CANCELED:
                        break
                    raise err

                req_count += 1
                var my_req = req_count

                def _handle(
                    mut cio: I,
                    var conn_and_id: Tuple[TcpStream, Int],
                ) raises:
                    var conn, my_req = conn_and_id^
                    with conn^.closing(cio) as c:
                        var buf = List[UInt8](length=4, fill=UInt8(0))
                        try:
                            c[].recv_exact(cio, Span(buf))
                        except:
                            return
                        var cmd = StringSpan(unsafe_from_utf8=Span(buf))
                        if cmd == "FLKY":
                            # Reject first 2 attempts by closing immediately; succeed on 3rd!
                            if my_req < 3:
                                return
                            _ = c[].send_all(cio, "OKAY")
                        elif cmd == "SLOW":
                            cio.sleep(Duration.ms(150))
                            try:
                                _ = c[].send_all(cio, "LATE")
                            except:
                                pass
                        elif cmd == "FAST":
                            _ = c[].send_all(cio, "FAST")

                conn_grp.spawn(
                    sio, Tuple[TcpStream, Int](stream^, my_req), _handle
                )
            conn_grp^.wait_all_raising(sio)

        srv_grp.spawn(io, stop_src.token(), _server)

        # 8a. Retry flaky TCP RPC until 3rd attempt returns "OKAY"
        var rpc_tries = 0

        def _call_flaky(
            mut cio: I, attempt: Int, tok: StopToken
        ) raises IoError {imm addr, mut rpc_tries} -> Int:
            rpc_tries += 1
            with TcpStream.connect(cio, addr).closing(cio) as cli:
                _ = cli[].send_all(cio, "FLKY")
                var rx = List[UInt8](length=4, fill=UInt8(0))
                var n = cli[].recv_timeout(cio, Span(rx), Duration.ms(200))
                if n < 4:
                    raise IoError.CONNRESET
                if StringSpan(unsafe_from_utf8=Span(rx)) != "OKAY":
                    raise IoError.IO
                return 200

        var ok_code = retry(
            io,
            RetryPolicy.exponential(5, Duration.ms(2), 2.0, Duration.ms(20)),
            _call_flaky,
        )
        assert_equal(ok_code, 200)
        assert_equal(rpc_tries, 3)

        # 8b. Hedged TCP race: slow primary (150ms) vs fast backup (immediate) after 5ms hedge!
        def _slow_rpc(
            mut cio: I, tok: StopToken
        ) raises IoError {imm addr} -> Int:
            with TcpStream.connect(cio, addr).closing(cio) as cli:
                _ = cli[].send_all(cio, "SLOW")
                sleep_stoppable(cio, Duration.ms(150), tok)
                return 1

        def _fast_rpc(
            mut cio: I, tok: StopToken
        ) raises IoError {imm addr} -> Int:
            with TcpStream.connect(cio, addr).closing(cio) as cli:
                _ = cli[].send_all(cio, "FAST")
                var rx = List[UInt8](length=4, fill=UInt8(0))
                var n = cli[].recv_timeout(cio, Span(rx), Duration.ms(200))
                if n < 4 or StringSpan(unsafe_from_utf8=Span(rx)) != "FAST":
                    raise IoError.IO
                return 2

        var hedge_winner = hedged_race(io, _slow_rpc, _fast_rpc, Duration.ms(5))
        assert_equal(hedge_winner, 2)

        # 8c. Timeout cancelling an in-flight stoppable wait promptly
        var tmo_fired = False
        try:

            def _hang(mut cio: I, tok: StopToken) raises IoError -> Int:
                sleep_stoppable(cio, Duration.secs(10), tok)
                return 0

            _ = timeout(io, Duration.ms(10), _hang)
        except err:
            tmo_fired = err == IoError.TIMED_OUT
        assert_true(tmo_fired)

        _ = stop_src.request_stop(io.worker())
        srv_grp^.wait_all_raising(io)
        # Keep `req_count` and `stop_src` live across `srv_grp`'s lifetime!
        assert_true(req_count >= 5)
        _ = stop_src
        return (ok_code, hedge_winner, tmo_fired)


def _proactor_io_resilience_helper[
    I: Io
](mut io: I) raises IoError -> Tuple[Int, Int, Int]:
    var p_tries = 0

    def _p_flaky(mut io_ref: I) raises IoError {mut p_tries} -> Int:
        p_tries += 1
        if p_tries < 2:
            raise IoError.AGAIN
        return 99

    var p_res = retry(io, RetryPolicy.fixed(3, Duration.ms(1)), _p_flaky)

    def _p_fail(mut io_ref: I) raises IoError -> Int:
        raise IoError.CONNREFUSED

    def _p_backup(mut io_ref: I) raises IoError -> Int:
        return 77

    var fb_res = fallback(io, _p_fail, _p_backup)
    return (p_res, p_tries, fb_res)


def test_layer1_live_default_proactor_tcp_and_proactor_io() raises:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var clock = CalibratedClock()
        var t0 = clock.now_ns()

        var shard = CoreShard(shard_id=UInt16(0))
        var exec = FiberExecutor(shard)

        def _run_live(mut io: FiberIo[]) raises -> Tuple[Int, Int, Bool]:
            return _live_tcp_resilience_demo(io)

        var res = exec.run_fiber(_run_live)
        assert_equal(res[0], 200)
        assert_equal(res[1], 2)
        assert_true(res[2])

        # Also exercise ProactorIo(shard) directly with Layer-0 & Layer-1 resilience!
        var pio = ProactorIo(shard)
        var r_val = pio.async_op(
            Timeout(
                Race.hedged(
                    Then(SleepSender(Duration.secs(5)), _tag_101),
                    Then(SleepSender(Duration.ms(1)), _tag_202),
                    Duration.ms(2),
                ),
                Duration.ms(500),
            )
        )
        assert_equal(r_val, 202)

        var p_tuple = _proactor_io_resilience_helper(pio)
        assert_equal(p_tuple[0], 99)
        assert_equal(p_tuple[1], 2)
        assert_equal(p_tuple[2], 77)

        var elapsed_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
        assert_true(
            elapsed_ms < 2000.0,
            String(t"live DefaultProactor resilience took {elapsed_ms} ms"),
        )
        _ = pio^
        _ = exec^
        _ = shard^


# ===-----------------------------------------------------------------------===#
# 9. Wave 2 Gap 3.4: Jitter, `should_retry`, `CircuitBreaker`, Rate Limiters
# ===-----------------------------------------------------------------------===#


def test_jitter_modes_deterministic_and_bounds() raises:
    # Compact 1-byte enums & zero-overhead default policy / predicate layout.
    assert_equal(size_of[JitterMode](), 1)
    assert_equal(size_of[CircuitState](), 1)
    assert_equal(size_of[RetryPolicy](), 32)
    assert_equal(size_of[AlwaysRetry[IoError]](), 0)
    assert_true("JitterMode.FULL" in String(JitterMode.FULL))
    assert_true("JitterMode.DECORRELATED" in String(JitterMode.DECORRELATED))

    var base = RetryPolicy.exponential(
        max_attempts=10,
        initial_backoff=Duration.ms(10),
        backoff_multiplier=2.0,
        max_backoff=Duration.ms(80),
    )

    # 9a. JitterMode.NONE matches unjittered delays bit-identically.
    var p_none_a = base.with_jitter(JitterMode.NONE, seed=42)
    var p_none_b = base.with_jitter(JitterMode.NONE, seed=999)
    var cur = base.initial_delay()
    for _ in range(10):
        assert_equal(p_none_a.jitter(cur), cur)
        assert_equal(p_none_b.jitter(cur), cur)
        cur = base.next_delay(cur)

    # 9b. JitterMode.FULL: deterministic for fixed seed, within [0, base], non-degenerate.
    var p_full_a = base.with_jitter(JitterMode.FULL, seed=1337)
    var p_full_b = base.with_jitter(JitterMode.FULL, seed=1337)
    var p_full_c = base.with_jitter(JitterMode.FULL, seed=7331)
    var full_diff = False
    var full_below_base = False
    cur = base.initial_delay()
    for _ in range(60):
        var da = p_full_a.jitter(cur)
        var db = p_full_b.jitter(cur)
        var dc = p_full_c.jitter(cur)
        assert_equal(da, db, "FULL jitter must be deterministic for fixed seed")
        assert_true(da <= cur, "FULL jitter must not exceed base delay")
        if da < cur:
            full_below_base = True
        if da != dc:
            full_diff = True
        cur = base.next_delay(cur)
    assert_true(full_below_base)
    assert_true(full_diff)

    # 9c. JitterMode.EQUAL: deterministic for fixed seed, strictly within [base - base/2, base].
    var p_eq_a = base.with_jitter(JitterMode.EQUAL, seed=2026)
    var p_eq_b = base.with_jitter(JitterMode.EQUAL, seed=2026)
    var p_eq_c = base.with_jitter(JitterMode.EQUAL, seed=2027)
    var eq_diff = False
    var eq_below_base = False
    cur = base.initial_delay()
    for _ in range(60):
        var da = p_eq_a.jitter(cur)
        var db = p_eq_b.jitter(cur)
        var dc = p_eq_c.jitter(cur)
        var half = cur.as_ns() >> 1
        var lo = Duration.ns(cur.as_ns() - half)
        assert_equal(
            da, db, "EQUAL jitter must be deterministic for fixed seed"
        )
        assert_true(da >= lo, "EQUAL jitter must be >= base/2")
        assert_true(da <= cur, "EQUAL jitter must be <= base")
        if da < cur:
            eq_below_base = True
        if da != dc:
            eq_diff = True
        cur = base.next_delay(cur)
    assert_true(eq_below_base)
    assert_true(eq_diff)

    # 9d. JitterMode.DECORRELATED: deterministic, always in [initial, min(cap, 3 * prev)].
    var p_dec_a = base.with_jitter(JitterMode.DECORRELATED, seed=5555)
    var p_dec_b = base.with_jitter(JitterMode.DECORRELATED, seed=5555)
    var p_dec_c = base.with_jitter(JitterMode.DECORRELATED, seed=5556)
    var dec_diff = False
    var init_ns = base.initial_delay().as_ns()
    var cap_ns = base.max_backoff.as_ns()
    var prev_ns = init_ns
    cur = base.initial_delay()
    for _ in range(60):
        var da = p_dec_a.jitter(cur)
        var db = p_dec_b.jitter(cur)
        var dc = p_dec_c.jitter(cur)
        assert_equal(
            da, db, "DECORRELATED jitter must be deterministic for fixed seed"
        )
        var expected_hi = prev_ns * 3 if prev_ns * 3 <= cap_ns else cap_ns
        assert_true(da.as_ns() >= init_ns, "DECORRELATED must be >= initial")
        assert_true(
            da.as_ns() <= expected_hi,
            "DECORRELATED must be <= min(cap, 3 * prev)",
        )
        prev_ns = da.as_ns()
        if da != dc:
            dec_diff = True
        cur = base.next_delay(cur)
    assert_true(dec_diff)

    # 9e. Immediate (0 delay) policy stays 0 across all jitter modes.
    var imm_p = RetryPolicy.immediate(3)
    var rng = Xoshiro256StarStar(123)
    assert_equal(
        imm_p.jitter_delay(Duration.zero(), JitterMode.FULL, rng),
        Duration.zero(),
    )
    assert_equal(
        imm_p.jitter_delay(Duration.zero(), JitterMode.EQUAL, rng),
        Duration.zero(),
    )
    assert_equal(
        imm_p.jitter_delay(Duration.zero(), JitterMode.DECORRELATED, rng),
        Duration.zero(),
    )

    # 9f. Layer-1 SimProactor DST determinism: same jitter seed -> bit-identical virtual_now_ns!
    def _run_jitter_dst(mode: JitterMode, seed: UInt64) raises -> UInt64:
        var cfg = ProactorConfig(seed=UInt64(42))
        var shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
        var exec = FiberExecutor(shard)

        def _fiber(
            mut io: FiberIo[SimProactor],
        ) raises {imm mode, imm seed} -> Int:
            var p = RetryPolicy.exponential(
                max_attempts=5,
                initial_backoff=Duration.ms(10),
                backoff_multiplier=2.0,
                max_backoff=Duration.ms(100),
            ).with_jitter(mode, seed)

            def _op(
                mut sio: FiberIo[SimProactor], attempt: Int, tok: StopToken
            ) raises IoError -> Int:
                if attempt < 4:
                    raise IoError.AGAIN
                return 99

            return retry(io, p^, _op)

        var res = exec.run_fiber(_fiber)
        assert_equal(res, 99)
        var vnow = shard.proactor_ref().virtual_now_ns
        assert_true(shard.proactor_ref().verify_zero_leaks())
        _ = exec^
        _ = shard^
        return vnow

    var t_full_1 = _run_jitter_dst(JitterMode.FULL, UInt64(8888))
    var t_full_2 = _run_jitter_dst(JitterMode.FULL, UInt64(8888))
    assert_equal(t_full_1, t_full_2)
    var t_eq_1 = _run_jitter_dst(JitterMode.EQUAL, UInt64(8888))
    var t_eq_2 = _run_jitter_dst(JitterMode.EQUAL, UInt64(8888))
    assert_equal(t_eq_1, t_eq_2)
    var t_dec_1 = _run_jitter_dst(JitterMode.DECORRELATED, UInt64(8888))
    var t_dec_2 = _run_jitter_dst(JitterMode.DECORRELATED, UInt64(8888))
    assert_equal(t_dec_1, t_dec_2)
    # EQUAL always sleeps >= 5 + 10 + 20 + 40 = 75ms virtual time.
    assert_true(t_eq_1 >= Duration.ms(75).as_ns())


def test_should_retry_predicate_layer0_and_layer1() raises:
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)
    var st = _StatusBox()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()
    var attempts = 0
    var attempts_ptr = Pointer(to=attempts).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    # 9g. Layer-0: non-retryable IoError.INVAL aborts on attempt 1 (no sleep!).
    def _inval_factory(attempt: Int) {imm attempts_ptr} -> _CondOutcomeSender:
        return _CondOutcomeSender(
            ok=False,
            val=0,
            err=IoError.INVAL,
            counter=Optional(attempts_ptr),
        )

    var op_inval = retry_sender(
        _inval_factory,
        RetryPolicy.fixed(5, Duration.secs(10)),
        retryable_io_error,
    ).connect(_StatusReceiver(st_ptr))
    op_inval.start(worker)
    assert_equal(attempts, 1)
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.INVAL.code)
    assert_true(env.wheel.is_empty())
    _ = op_inval

    # 9h. Layer-0: capturing closure predicate retries CONNREFUSED, stops on PERM.
    st.reset()
    attempts = 0
    var seen_errs = 0
    var seen_ptr = Pointer(to=seen_errs).unsafe_origin_cast[
        MutUntrackedOrigin
    ]()

    def _mixed_factory(attempt: Int) {imm attempts_ptr} -> _CondOutcomeSender:
        var err = IoError.CONNREFUSED if attempt < 2 else IoError.PERM
        return _CondOutcomeSender(
            ok=False, val=0, err=err, counter=Optional(attempts_ptr)
        )

    def _cap_pred(err: IoError) {imm seen_ptr} -> Bool:
        seen_ptr[] += 1
        return err == IoError.CONNREFUSED

    var op_cap = retry_sender(
        _mixed_factory,
        RetryPolicy.immediate(6),
        _cap_pred,
    ).connect(_StatusReceiver(st_ptr))
    op_cap.start(worker)
    assert_equal(
        attempts, 3
    )  # attempts 0,1 retry; attempt 2 returns PERM -> stop
    assert_equal(seen_errs, 3)
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, IoError.PERM.code)
    _ = op_cap

    # 9i. Layer-0: predicate returning True NEVER masks IoError.STOPPED!
    st.reset()
    attempts = 0
    seen_errs = 0

    def _stopped_factory(attempt: Int) {imm attempts_ptr} -> _CondOutcomeSender:
        return _CondOutcomeSender(
            ok=False,
            val=0,
            err=IoError.STOPPED,
            counter=Optional(attempts_ptr),
        )

    def _always_yes(err: IoError) {imm seen_ptr} -> Bool:
        seen_ptr[] += 1
        return True

    var op_stp = retry_sender(
        _stopped_factory,
        RetryPolicy.immediate(5),
        _always_yes,
    ).connect(_StatusReceiver(st_ptr))
    op_stp.start(worker)
    assert_equal(attempts, 1)
    assert_equal(seen_errs, 0)  # STOPPED handled BEFORE predicate!
    assert_equal(st.stopped, 1)
    assert_equal(st.errors, 0)
    _ = op_stp
    _ = st
    _ = env

    # 9j. Layer-1 retry with comptime & capturing predicates under SimProactor DST.
    var cfg = ProactorConfig(seed=UInt64(77))
    var shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    var exec = FiberExecutor(shard)

    def _l1_pred_fiber(mut io: FiberIo[SimProactor]) raises -> Int:
        var tries = 0
        var got_err = IoError.OK
        try:

            def _bad_req(
                mut sio: FiberIo[SimProactor], attempt: Int, tok: StopToken
            ) raises IoError {mut tries} -> Int:
                tries += 1
                if attempt == 0:
                    raise IoError.AGAIN
                raise IoError.INVAL

            _ = retry[should_retry=retryable_io_error](
                io,
                RetryPolicy.fixed(5, Duration.ms(5)),
                _bad_req,
            )
        except err:
            got_err = err
        assert_equal(tries, 2)
        assert_equal(got_err, IoError.INVAL)

        # Runtime capturing closure predicate with 1-arg `op(io)` overload.
        var pred_calls = 0
        var target = IoError.CONNRESET

        def _transient_then_ok(
            mut sio: FiberIo[SimProactor],
        ) raises IoError {mut tries} -> Int:
            tries += 1
            if tries < 4:
                raise IoError.CONNRESET
            return 321

        def _only_target(err: IoError) {mut pred_calls, imm target} -> Bool:
            pred_calls += 1
            return err == target

        var v = retry(
            io,
            RetryPolicy.fixed(5, Duration.ms(2)),
            _transient_then_ok,
            _only_target,
        )
        assert_equal(v, 321)
        assert_equal(pred_calls, 1)

        # STOPPED must never invoke predicate or retry.
        var stop_pred_calls = 0
        var saw_stopped = False
        try:

            def _raise_stopped(
                mut sio: FiberIo[SimProactor], tok: StopToken
            ) raises IoError -> Int:
                raise IoError.STOPPED

            def _yes_pred(err: IoError) {mut stop_pred_calls} -> Bool:
                stop_pred_calls += 1
                return True

            _ = retry(
                io,
                RetryPolicy.immediate(5),
                _raise_stopped,
                _yes_pred,
            )
        except err:
            saw_stopped = err == IoError.STOPPED
        assert_true(saw_stopped)
        assert_equal(stop_pred_calls, 0)
        return v

    assert_equal(exec.run_fiber(_l1_pred_fiber), 321)
    assert_true(shard.proactor_ref().verify_zero_leaks())
    _ = exec^
    _ = shard^


def test_circuit_breaker_state_transitions_and_dst() raises:
    # 9k. Pure clock-injected state machine transitions & generation isolation.
    var cb = CircuitBreaker(
        failure_threshold=3,
        open_duration=Duration.ms(50),
        half_open_max_probes=2,
        success_threshold=2,
    )
    var t0 = UInt64(100_000_000)  # 100ms
    assert_equal(cb.state(t0), CircuitState.CLOSED)

    # 2 failures + 1 success resets consecutive failure count.
    assert_true(cb.try_acquire(t0))
    cb.record_failure(t0)
    assert_true(cb.try_acquire(t0))
    cb.record_failure(t0)
    assert_equal(cb.consecutive_failures(), 2)
    assert_equal(cb.state(t0), CircuitState.CLOSED)
    assert_true(cb.try_acquire(t0))
    cb.record_success()
    assert_equal(cb.consecutive_failures(), 0)

    # 3 consecutive failures trip OPEN at t0 + 10ms.
    var t_trip = t0 + Duration.ms(10).as_ns()
    for _ in range(3):
        assert_true(cb.try_acquire(t_trip))
        cb.record_failure(t_trip)
    assert_equal(cb.state(t_trip), CircuitState.OPEN)
    assert_equal(cb.remaining_open_ns(t_trip), Duration.ms(50).as_ns())
    assert_false(cb.try_acquire(t_trip + Duration.ms(49).as_ns()))

    # At cooldown boundary -> transitions OPEN -> HALF_OPEN, admits up to 2 probes.
    var t_ho = t_trip + Duration.ms(50).as_ns()
    assert_equal(cb.state(t_ho), CircuitState.HALF_OPEN)
    var tk1 = cb.try_acquire_ticket(t_ho)
    var tk2 = cb.try_acquire_ticket(t_ho)
    var tk3 = cb.try_acquire_ticket(t_ho)
    assert_true(tk1.allowed and tk1.is_half_open)
    assert_true(tk2.allowed and tk2.is_half_open)
    assert_false(tk3.allowed)  # probe budget saturated!
    assert_equal(cb.half_open_in_flight(), 2)

    # Cancelling probe 2 frees its slot without tripping!
    cb.record_cancelled_ticket(tk2)
    assert_equal(cb.raw_state(), CircuitState.HALF_OPEN)
    assert_equal(cb.half_open_in_flight(), 1)
    var tk2_retry = cb.try_acquire_ticket(t_ho)
    assert_true(tk2_retry.allowed)
    assert_equal(cb.half_open_in_flight(), 2)

    # Probe 1 fails -> immediately trips back to OPEN; stale tk2_retry ignored!
    var t_retrip = t_ho + Duration.ms(5).as_ns()
    cb.record_failure_ticket(tk1, t_retrip)
    assert_equal(cb.raw_state(), CircuitState.OPEN)
    cb.record_success_ticket(tk2_retry)  # stale generation -> no-op!
    assert_equal(cb.raw_state(), CircuitState.OPEN)

    # Second cooldown -> 2 successes close the breaker!
    var t_ho2 = t_retrip + Duration.ms(50).as_ns()
    var p1 = cb.try_acquire_ticket(t_ho2)
    var p2 = cb.try_acquire_ticket(t_ho2)
    assert_true(p1.allowed and p2.allowed)
    cb.record_success_ticket(p1)
    assert_equal(cb.raw_state(), CircuitState.HALF_OPEN)  # needs 2 successes
    cb.record_success_ticket(p2)
    assert_equal(cb.raw_state(), CircuitState.CLOSED)
    assert_true(cb.try_acquire(t_ho2))
    assert_true("CircuitBreaker(" in String(cb))

    # 9l. Layer-0 CircuitBreakerSender + linear BufLease preservation.
    var env = _LocalWorkerEnv(UInt64(1_000_000))
    var worker = _make_worker(env)
    var st = _StatusBox()
    var st_ptr = Pointer(to=st).unsafe_origin_cast[MutUntrackedOrigin]()
    var l0_cb = CircuitBreaker(
        failure_threshold=2,
        open_duration=Duration.ms(20),
        half_open_max_probes=1,
        success_threshold=1,
    )
    var calls = 0
    var calls_ptr = Pointer(to=calls).unsafe_origin_cast[MutUntrackedOrigin]()

    # 2 failures trip OPEN.
    for _ in range(2):
        var op_fail = circuit_breaker_sender(
            l0_cb,
            _CondOutcomeSender(
                ok=False,
                val=0,
                err=IoError.CONNREFUSED,
                counter=Optional(calls_ptr),
            ),
        ).connect(_StatusReceiver(st_ptr))
        op_fail.start(worker)
        _ = op_fail
    assert_equal(calls, 2)
    assert_equal(l0_cb.raw_state(), CircuitState.OPEN)

    # While OPEN: inner sender is NOT executed, receiver gets CircuitBreaker.OPEN_ERROR.
    st.reset()
    var op_rej = (
        _CondOutcomeSender(ok=True, val=77, counter=Optional(calls_ptr))
        | with_circuit_breaker(l0_cb)
    ).connect(_StatusReceiver(st_ptr))
    op_rej.start(worker)
    _ = op_rej
    assert_equal(calls, 2)  # inner sender skipped!
    assert_equal(st.errors, 1)
    assert_equal(st.last_err, CircuitBreaker.OPEN_ERROR.code)

    # Advance virtual clock past open_duration -> HALF_OPEN probe succeeds -> CLOSED!
    _advance_ms(env, worker, 25)
    st.reset()
    var op_ok = (
        _CondOutcomeSender(ok=True, val=88, counter=Optional(calls_ptr))
        | with_circuit_breaker(l0_cb)
    ).connect(_StatusReceiver(st_ptr))
    op_ok.start(worker)
    _ = op_ok
    assert_equal(calls, 3)
    assert_equal(st.values, 1)
    assert_equal(st.last_val, 88)
    assert_equal(l0_cb.raw_state(), CircuitState.CLOSED)

    # Linear BufLease flows cleanly through CircuitBreakerSender when CLOSED!
    var recycler = _MockRecycler()
    var obs_len = 0
    var lease_stopped = 0
    var dummy_byte = UInt8(0x5A)
    var lease = BufLease(
        UInt16(0),
        UInt16(0),
        Pointer(to=dummy_byte).unsafe_origin_cast[MutUntrackedOrigin](),
        1,
        UInt32(0),
    )
    var op_lease = (Just(lease^) | with_circuit_breaker(l0_cb)).connect(
        _LeaseReceiver(
            Pointer(to=recycler).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=obs_len).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=lease_stopped).unsafe_origin_cast[MutUntrackedOrigin](),
        )
    )
    op_lease.start(worker)
    _ = op_lease
    assert_equal(obs_len, 1)
    assert_equal(recycler.recycled_count, 1)
    assert_equal(lease_stopped, 0)
    _ = dummy_byte
    _ = st
    _ = env

    # 9m. Layer-1 circuit_breaker_call under SimProactor virtual time.
    var cfg = ProactorConfig(seed=UInt64(123))
    var shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    var exec = FiberExecutor(shard)

    def _cb_dst_fiber(mut io: FiberIo[SimProactor]) raises -> Int:
        var dst_cb = CircuitBreaker(
            failure_threshold=2,
            open_duration=Duration.ms(50),
            half_open_max_probes=1,
            success_threshold=1,
        )
        var invoked = 0

        def _fail_upstream(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError {mut invoked} -> Int:
            invoked += 1
            raise IoError.CONNREFUSED

        def _client_4xx(
            mut sio: FiberIo[SimProactor],
        ) raises IoError {mut invoked} -> Int:
            invoked += 1
            raise IoError.INVAL

        def _is_5xx(err: IoError) -> Bool:
            return err != IoError.INVAL

        # Non-failure error ignored by `is_failure` does not increment failure count.
        var got_inval = False
        try:
            _ = circuit_breaker_call(io, dst_cb, _client_4xx, _is_5xx)
        except err:
            got_inval = err == IoError.INVAL
        assert_true(got_inval)
        assert_equal(dst_cb.consecutive_failures(), 0)
        assert_equal(invoked, 1)

        # Two real failures trip OPEN.
        for _ in range(2):
            try:
                _ = circuit_breaker_call(io, dst_cb, _fail_upstream)
            except _:
                pass
        assert_equal(dst_cb.raw_state(), CircuitState.OPEN)
        assert_equal(invoked, 3)

        # Immediately rejected with CircuitBreaker.OPEN_ERROR; op NOT invoked.
        var rejected_open = False
        try:
            _ = circuit_breaker_call(io, dst_cb, _fail_upstream)
        except err:
            rejected_open = err == CircuitBreaker.OPEN_ERROR
        assert_true(rejected_open)
        assert_equal(invoked, 3)

        # Advance virtual time past 50ms cooldown.
        sleep_stoppable(io, Duration.ms(55))
        assert_equal(dst_cb.state(io.worker().now_ns()), CircuitState.HALF_OPEN)

        # Cancelled HALF_OPEN probe releases slot and does NOT trip OPEN!
        var cancel_seen = False
        try:

            def _cancel_probe(
                mut sio: FiberIo[SimProactor], tok: StopToken
            ) raises IoError -> Int:
                raise IoError.STOPPED

            _ = circuit_breaker_call(io, dst_cb, _cancel_probe)
        except err:
            cancel_seen = err == IoError.STOPPED
        assert_true(cancel_seen)
        assert_equal(dst_cb.raw_state(), CircuitState.HALF_OPEN)
        assert_equal(dst_cb.half_open_in_flight(), 0)

        # Successful probe closes the circuit!
        def _ok_probe(mut sio: FiberIo[SimProactor]) raises IoError -> Int:
            return 555

        var res = circuit_breaker_call(io, dst_cb, _ok_probe)
        assert_equal(res, 555)
        assert_equal(dst_cb.raw_state(), CircuitState.CLOSED)
        return res

    assert_equal(exec.run_fiber(_cb_dst_fiber), 555)
    assert_true(shard.proactor_ref().verify_zero_leaks())
    _ = exec^
    _ = shard^


def test_rate_limiters_refill_math_and_dst() raises:
    # 9n. TokenBucket clock-injected refill math.
    var t0 = UInt64(1_000_000_000)
    var tb = TokenBucket(
        refill_rate_per_sec=10.0, capacity=3.0, start_ns=Optional(t0)
    )
    assert_true(tb.try_acquire(t0))
    assert_true(tb.try_acquire(t0))
    assert_true(tb.try_acquire(t0))
    assert_false(tb.try_acquire(t0))
    assert_equal(tb.wait_time(t0), Duration.ms(100))

    # After 50ms: 0.5 tokens refilled (cannot take 1.0, CAN take 0.5).
    var t50 = t0 + Duration.ms(50).as_ns()
    assert_false(tb.try_acquire(t50, 1.0))
    assert_true(tb.try_acquire(t50, 0.5))
    assert_false(tb.try_acquire(t50, 0.1))

    # After 10s idle: capped at capacity (3.0), never overflows!
    var t_idle = t50 + Duration.secs(10).as_ns()
    assert_equal(tb.available(t_idle), 3.0)
    assert_false(tb.try_acquire(t_idle, 4.0))  # cost > capacity -> False

    # 9o. GcraRateLimiter exact integer-ns TAT math.
    var gcra = GcraRateLimiter.from_interval(Duration.ms(100), burst=3)
    assert_true(gcra.try_acquire(t0))
    assert_true(gcra.try_acquire(t0))
    assert_true(gcra.try_acquire(t0))
    assert_false(gcra.try_acquire(t0))
    assert_equal(gcra.try_acquire_or_wait_ns(t0), Duration.ms(100).as_ns())
    assert_equal(gcra.wait_time(t0), Duration.ms(100))

    # 99ms later: still needs 1ms.
    var t99 = t0 + Duration.ms(99).as_ns()
    assert_equal(gcra.try_acquire_or_wait_ns(t99), Duration.ms(1).as_ns())

    # 100ms later: admitted!
    var t100 = t0 + Duration.ms(100).as_ns()
    assert_true(gcra.try_acquire(t100))
    assert_false(gcra.try_acquire(t100))

    # After 5s idle: full burst of 3 available again, multi-cell draw works.
    var t5s = t100 + Duration.secs(5).as_ns()
    assert_true(gcra.try_acquire_n(t5s, 2))
    assert_true(gcra.try_acquire_n(t5s, 1))
    assert_false(gcra.try_acquire(t5s))
    assert_equal(gcra.try_acquire_or_wait_ns(t5s, 4), UInt64.max)  # > burst

    # 9p. Async acquire via sleep_stoppable under SimProactor DST virtual time.
    var cfg = ProactorConfig(seed=UInt64(2026))
    var shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    var exec = FiberExecutor(shard)

    def _rl_dst_fiber(mut io: FiberIo[SimProactor]) raises -> UInt64:
        var start_v = io.worker().now_ns()

        # TokenBucket: 2 burst immediate + 2 paced at 50ms each -> >= 100ms virtual.
        var dst_tb = TokenBucket(refill_rate_per_sec=20.0, capacity=2.0)
        dst_tb.acquire(io)
        dst_tb.acquire(io)
        var after_burst = io.worker().now_ns()
        assert_equal(after_burst, start_v)
        dst_tb.acquire(io)
        dst_tb.acquire(io)
        var after_tb = io.worker().now_ns()
        assert_true(after_tb - start_v >= Duration.ms(100).as_ns())

        # GcraRateLimiter: 2 burst immediate + 3 paced at 40ms each -> >= 120ms virtual.
        var dst_gcra = GcraRateLimiter.from_interval(Duration.ms(40), burst=2)
        var g0 = io.worker().now_ns()
        dst_gcra.acquire(io)
        dst_gcra.acquire(io)
        assert_equal(io.worker().now_ns(), g0)
        dst_gcra.acquire(io)
        dst_gcra.acquire(io)
        dst_gcra.acquire(io)
        var g1 = io.worker().now_ns()
        assert_true(g1 - g0 >= Duration.ms(120).as_ns())

        # StopToken cancels a sleeping rate-limiter acquire immediately!
        var stop_src = StopSource()
        var stop_ok = False
        try:
            var slow_gcra = GcraRateLimiter.from_interval(
                Duration.secs(30), burst=1
            )
            slow_gcra.acquire(io)
            _ = stop_src.request_stop(io.worker())
            slow_gcra.acquire(io, stop_src.token())
        except err:
            stop_ok = err == IoError.STOPPED
        assert_true(stop_ok)
        _ = stop_src
        return g1 - start_v

    var elapsed_v = exec.run_fiber(_rl_dst_fiber)
    assert_true(elapsed_v >= Duration.ms(220).as_ns())
    assert_true(elapsed_v < Duration.secs(2).as_ns())
    assert_true(shard.proactor_ref().verify_zero_leaks())
    _ = exec^
    _ = shard^


def test_bulkhead_concurrency_cap_and_cancellation() raises:
    # 9q. Basic try_acquire / RAII release / try_call rejection / error release.
    var bh_unit = Bulkhead(2)
    assert_equal(bh_unit.max_concurrent(), 2)
    assert_equal(bh_unit.available(), 2)
    assert_equal(bh_unit.in_flight(), 0)
    var p1_opt = bh_unit.try_acquire()
    var p2_opt = bh_unit.try_acquire()
    var p3_opt = bh_unit.try_acquire()
    assert_true(Bool(p1_opt))
    assert_true(Bool(p2_opt))
    assert_false(Bool(p3_opt))
    assert_equal(bh_unit.available(), 0)
    assert_equal(bh_unit.in_flight(), 2)
    p1_opt.unsafe_take().release()
    assert_equal(bh_unit.available(), 1)
    assert_equal(bh_unit.in_flight(), 1)
    p2_opt.unsafe_take().release()
    assert_equal(bh_unit.available(), 2)
    assert_equal(bh_unit.in_flight(), 0)
    _ = bh_unit

    # 9r. Concurrent fibers capped strictly to `max_concurrent = 3` under SimProactor DST.
    var cfg = ProactorConfig(seed=UInt64(31415))
    var shard = CoreShard[SimProactor](shard_id=UInt16(0), config=cfg)
    var exec = FiberExecutor(shard)

    def _bh_dst_fiber(
        mut io: FiberIo[SimProactor],
    ) raises -> Tuple[Int, Int, UInt64]:
        var bh = Bulkhead(3)
        var bh_ptr = Pointer(to=bh).unsafe_origin_cast[MutUntrackedOrigin]()
        var active = 0
        var max_active = 0
        var completed = 0
        var active_ptr = Pointer(to=active).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var max_ptr = Pointer(to=max_active).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var done_ptr = Pointer(to=completed).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        # Error inside `call` must still release the permit!
        var saw_err = False
        try:

            def _boom(mut sio: FiberIo[SimProactor]) raises IoError -> Int:
                raise IoError.CONNRESET

            _ = bh.call(io, _boom)
        except err:
            saw_err = err == IoError.CONNRESET
        assert_true(saw_err)
        assert_equal(bh.available(), 3)

        # Spawn 8 concurrent fibers; bulkhead caps overlap at 3!
        var t0 = io.worker().now_ns()
        var grp = IoGroup.for_io(io)
        for task_id in range(8):

            def _worker(
                mut fio: FiberIo[SimProactor], var tid: Int
            ) raises {imm bh_ptr, imm active_ptr, imm max_ptr, imm done_ptr}:
                def _work(
                    mut wio: FiberIo[SimProactor], tok: StopToken
                ) raises IoError {
                    imm active_ptr, imm max_ptr, imm done_ptr, imm tid
                } -> Int:
                    active_ptr[] += 1
                    if active_ptr[] > max_ptr[]:
                        max_ptr[] = active_ptr[]
                    sleep_stoppable(wio, Duration.ms(10), tok)
                    active_ptr[] -= 1
                    done_ptr[] += 1
                    return tid

                var out = bh_ptr[].call(fio, _work)
                assert_equal(out, tid)

            grp.spawn(io, task_id, _worker)

        grp^.wait_all_raising(io)
        var elapsed = io.worker().now_ns() - t0
        assert_equal(active, 0)
        assert_equal(bh.available(), 3)

        # Fill all 3 slots -> `try_call` rejects with Bulkhead.FULL_ERROR,
        # and a queued `call` cancels cleanly via `StopToken`!
        var hold1 = bh.acquire(io)
        var hold2 = bh.acquire(io)
        var hold3 = bh.acquire(io)
        assert_equal(bh.available(), 0)

        var full_rejected = False
        var ran_when_full = False
        try:

            def _never(
                mut sio: FiberIo[SimProactor],
            ) raises IoError {mut ran_when_full} -> Int:
                ran_when_full = True
                return 1

            _ = bh.try_call(io, _never)
        except err:
            full_rejected = err == Bulkhead.FULL_ERROR
        assert_true(full_rejected)
        assert_false(ran_when_full)

        var stop_src = StopSource()
        var cancel_ran = False
        var cancel_stopped = False
        var cancel_ran_ptr = Pointer(to=cancel_ran).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var cancel_stopped_ptr = Pointer(to=cancel_stopped).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var cgrp = IoGroup.for_io(io)

        def _parked_waiter(
            mut fio: FiberIo[SimProactor], var tok: StopToken
        ) raises {imm bh_ptr, imm cancel_ran_ptr, imm cancel_stopped_ptr}:
            try:

                def _never_work(
                    mut wio: FiberIo[SimProactor], wtok: StopToken
                ) raises IoError {imm cancel_ran_ptr} -> Int:
                    cancel_ran_ptr[] = True
                    return 7

                _ = bh_ptr[].call(fio, _never_work, tok)
            except err:
                if err == IoError.STOPPED:
                    cancel_stopped_ptr[] = True

        cgrp.spawn(io, stop_src.token(), _parked_waiter)
        # Let spawned fiber enqueue onto semaphore waiter list.
        sleep_stoppable(io, Duration.ms(1))
        assert_equal(bh.waiter_count(), 1)
        _ = stop_src.request_stop(io.worker())
        cgrp^.wait_all_raising(io)
        assert_true(cancel_stopped)
        assert_false(cancel_ran)
        assert_equal(bh.waiter_count(), 0)

        hold1^.release()
        hold2^.release()
        hold3^.release()
        assert_equal(bh.available(), 3)
        _ = stop_src
        _ = bh
        return (completed, max_active, elapsed)

    var res = exec.run_fiber(_bh_dst_fiber)
    assert_equal(res[0], 8)
    assert_equal(res[1], 3)
    # 8 tasks / 3 max concurrent * 10ms = 3 waves = >= 30ms virtual time!
    assert_true(res[2] >= Duration.ms(30).as_ns())
    assert_true(res[2] < Duration.secs(1).as_ns())
    assert_true(shard.proactor_ref().verify_zero_leaks())
    _ = exec^
    _ = shard^


struct _ResilForeignStopArgs:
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


def _resil_foreign_shard_stop_thread(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    var a = arg.unsafe_bitcast[_ResilForeignStopArgs]()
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


def _resil_pin[T: AnyType](mut val: T):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=val).unsafe_bitcast[NoneType]())


def test_p0_1_cross_thread_stop_timeout_race_and_hedged_race() raises:
    """P0-1 regression: cross-thread `StopSource.request_stop(foreign_shard_wh)`
    safely cancels Layer-0 `Timeout`, Layer-0 hedged `Race`, Layer-1 `timeout`
    (`TimeoutStopGuard`), and Layer-1 `hedged_race` (`_IoRaceShared`) without
    data races or foreign `TimingWheel` corruption.
    """
    var shard = CoreShard(shard_id=UInt16(0))

    # 1. Layer-0 Timeout cancelled from foreign shard 1 thread.
    var src1 = StopSource()
    var go1 = Atomic[UInt8](0)
    var ft1 = Atomic[Int](-1)
    var args1 = _ResilForeignStopArgs(
        Pointer(to=src1).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=go1).unsafe_origin_cast[MutUntrackedOrigin](),
        5,
        Pointer(to=ft1).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var th1 = Thread.spawn(
        _resil_foreign_shard_stop_thread,
        Pointer(to=args1)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go1.store[ordering=Ordering.release](UInt8(1))
    var got_stopped1 = False
    try:
        _ = shard.block_on(
            Timeout(SleepSender(Duration.secs(5)), Duration.secs(4))
            | with_stop_token(src1.token())
        )
    except err:
        assert_true("STOPPED" in String(err))
        got_stopped1 = True
    _ = th1.join()
    assert_true(got_stopped1)
    assert_equal(shard.active_timers(), 0)
    assert_equal(ft1.load[ordering=Ordering.acquire](), 0)
    _resil_pin(args1)
    _resil_pin(go1)
    _resil_pin(ft1)
    _resil_pin(src1)

    # 2. Layer-0 hedged Race cancelled from foreign shard 1 thread.
    var src2 = StopSource()
    var go2 = Atomic[UInt8](0)
    var ft2 = Atomic[Int](-1)
    var args2 = _ResilForeignStopArgs(
        Pointer(to=src2).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=go2).unsafe_origin_cast[MutUntrackedOrigin](),
        5,
        Pointer(to=ft2).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var th2 = Thread.spawn(
        _resil_foreign_shard_stop_thread,
        Pointer(to=args2)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )
    go2.store[ordering=Ordering.release](UInt8(1))
    var got_stopped2 = False
    try:
        _ = shard.block_on(
            Race(
                SleepSender(Duration.secs(5)),
                SleepSender(Duration.secs(5)),
                Duration.ms(500),
            )
            | with_stop_token(src2.token())
        )
    except err:
        assert_true("STOPPED" in String(err))
        got_stopped2 = True
    _ = th2.join()
    assert_true(got_stopped2)
    assert_equal(shard.active_timers(), 0)
    assert_equal(ft2.load[ordering=Ordering.acquire](), 0)
    _resil_pin(args2)
    _resil_pin(go2)
    _resil_pin(ft2)
    _resil_pin(src2)

    # 3. Layer-1 `timeout` (TimeoutStopGuard) & `hedged_race` (_IoRaceShared)
    #    inside FiberExecutor(shard) cancelled from foreign shard 1 thread.
    var exec = FiberExecutor(shard)

    var src3 = StopSource()
    var go3 = Atomic[UInt8](0)
    var ft3 = Atomic[Int](-1)
    var args3 = _ResilForeignStopArgs(
        Pointer(to=src3).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=go3).unsafe_origin_cast[MutUntrackedOrigin](),
        5,
        Pointer(to=ft3).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var tok3 = src3.token()
    var go3_ptr = Pointer(to=go3).unsafe_origin_cast[MutUntrackedOrigin]()
    var th3 = Thread.spawn(
        _resil_foreign_shard_stop_thread,
        Pointer(to=args3)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )

    def _l1_timeout_fiber(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm tok3, imm go3_ptr} -> Int:
        go3_ptr[].store[ordering=Ordering.release](UInt8(1))
        try:

            def _slow_op(
                mut wio: FiberIo[DefaultProactor], wtok: StopToken
            ) raises IoError -> Int:
                sleep_stoppable(wio, Duration.secs(5), wtok)
                return 1

            return timeout(io, Duration.secs(4), _slow_op, tok3)
        except err:
            if err == IoError.STOPPED:
                return 99
            return -1

    var res3 = exec.run_fiber(_l1_timeout_fiber)
    _ = th3.join()
    assert_equal(res3, 99)
    assert_equal(shard.active_timers(), 0)
    assert_equal(ft3.load[ordering=Ordering.acquire](), 0)
    _resil_pin(args3)
    _resil_pin(go3)
    _resil_pin(ft3)
    _resil_pin(src3)

    var src4 = StopSource()
    var go4 = Atomic[UInt8](0)
    var ft4 = Atomic[Int](-1)
    var args4 = _ResilForeignStopArgs(
        Pointer(to=src4).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=go4).unsafe_origin_cast[MutUntrackedOrigin](),
        5,
        Pointer(to=ft4).unsafe_origin_cast[MutUntrackedOrigin](),
    )
    var tok4 = src4.token()
    var go4_ptr = Pointer(to=go4).unsafe_origin_cast[MutUntrackedOrigin]()
    var th4 = Thread.spawn(
        _resil_foreign_shard_stop_thread,
        Pointer(to=args4)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin](),
    )

    def _l1_hedged_race_fiber(
        mut io: FiberIo[DefaultProactor],
    ) raises {imm tok4, imm go4_ptr} -> Int:
        go4_ptr[].store[ordering=Ordering.release](UInt8(1))
        try:

            def _p1(
                mut wio: FiberIo[DefaultProactor], wtok: StopToken
            ) raises IoError -> Int:
                sleep_stoppable(wio, Duration.secs(5), wtok)
                return 1

            def _p2(
                mut wio: FiberIo[DefaultProactor], wtok: StopToken
            ) raises IoError -> Int:
                sleep_stoppable(wio, Duration.secs(5), wtok)
                return 2

            return hedged_race(io, _p1, _p2, Duration.ms(500), tok4)
        except err:
            if err == IoError.STOPPED:
                return 88
            return -1

    var res4 = exec.run_fiber(_l1_hedged_race_fiber)
    _ = th4.join()
    assert_equal(res4, 88)
    assert_equal(shard.active_timers(), 0)
    assert_equal(ft4.load[ordering=Ordering.acquire](), 0)
    _resil_pin(args4)
    _resil_pin(go4)
    _resil_pin(ft4)
    _resil_pin(src4)

    # 4. Stress race between fast primary win and concurrent foreign stop in hedged_race
    #    (exercises stop_marshal_wait drain before stack teardown).
    for _ in range(16):
        var rsrc = StopSource()
        var rgo = Atomic[UInt8](0)
        var rft = Atomic[Int](-1)
        var rargs = _ResilForeignStopArgs(
            Pointer(to=rsrc).unsafe_origin_cast[MutUntrackedOrigin](),
            Pointer(to=rgo).unsafe_origin_cast[MutUntrackedOrigin](),
            0,
            Pointer(to=rft).unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var rtok = rsrc.token()
        var rgo_ptr = Pointer(to=rgo).unsafe_origin_cast[MutUntrackedOrigin]()
        var rth = Thread.spawn(
            _resil_foreign_shard_stop_thread,
            Pointer(to=rargs)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )

        def _race_win_vs_stop(
            mut io: FiberIo[DefaultProactor],
        ) raises {imm rtok, imm rgo_ptr} -> Int:
            rgo_ptr[].store[ordering=Ordering.release](UInt8(1))
            try:

                def _fast_p1(
                    mut wio: FiberIo[DefaultProactor], wtok: StopToken
                ) raises IoError -> Int:
                    sleep_stoppable(wio, Duration.us(200), wtok)
                    return 7

                def _slow_p2(
                    mut wio: FiberIo[DefaultProactor], wtok: StopToken
                ) raises IoError -> Int:
                    sleep_stoppable(wio, Duration.secs(2), wtok)
                    return 8

                return hedged_race(
                    io, _fast_p1, _slow_p2, Duration.ms(50), rtok
                )
            except err:
                if err == IoError.STOPPED:
                    return 0
                return -1

        var rr = exec.run_fiber(_race_win_vs_stop)
        _ = rth.join()
        assert_true(rr == 7 or rr == 0)
        assert_equal(shard.active_timers(), 0)
        _resil_pin(rargs)
        _resil_pin(rgo)
        _resil_pin(rft)
        _resil_pin(rsrc)

    _ = exec^
    _ = shard^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
