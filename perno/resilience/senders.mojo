"""Layer-0 zero-allocation P2300 resilience senders (`Retry`, `Fallback`, `Recover`, `Timeout`, `AfterDelay`, `Race`, `HedgedSelect`).

Locked Decision 5 (LD-5):
  Zero ambient TLS. All cancellation flows explicitly through Perno's
  `StopToken` / `StopSource` / `StopTokenProvider` and `TimingWheel` via
  `WorkerHandle` with zero heap allocations (`alloc_spy == 0`).

All senders conform to `ComposableSender` (`|` / `&` / `group`) and preserve
linear `not Deinitable` values where supported. Pipe stages (`fallback_to`,
`recover_with`, `timeout_after`, `delay_by`, `race_with`, `hedged_with`)
implement `SenderAdaptor` so resilience layers compose directly via `|`.
"""

from std.builtin.rebind import downcast, rebind_var
from std.memory import (
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    forget_deinit,
)

from perno.core.combinators import (
    ComposableSender,
    IoSelect,
    PinnedSlot,
    SelectValue,
    SenderAdaptor,
    SleepOp,
    SleepSender,
)
from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver, Sender


# ===-----------------------------------------------------------------------===#
# Internal Helpers
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _take_typed[Target: Movable, Source: Movable](var src: Source) -> Target:
    comptime if Target == NoneType and Source == type_of(None):
        forget_deinit(src^)
        return rebind_var[Target](NoneType())
    else:
        comptime assert Target == Source, (
            "P2300 resilience type mismatch: sender produced incompatible value"
            " or error type"
        )
        return rebind_var[Target](src^)


@inline(.always)
def _drop_if_deinitable[T: Movable](var val: T):
    comptime if conforms_to(T, Deinitable):
        _ = (
            Pointer(to=val)
            .unsafe_bitcast[downcast[T, Deinitable]]()
            .unsafe_take_pointee()
        )
    forget_deinit(val^)


@inline(.always)
def _is_io_stopped[E: Movable & Deinitable](err: E) -> Bool:
    comptime if E == IoError:
        return rebind[IoError](err) == IoError.STOPPED
    return False


# ===-----------------------------------------------------------------------===#
# RetryPolicy
# ===-----------------------------------------------------------------------===#


comptime _MAX_BACKOFF_NS: UInt64 = UInt64(86_400) * UInt64(1_000_000_000)


struct RetryPolicy(Defaultable, Equatable, TrivialRegisterPassable, Writable):
    """Zero-allocation retry & exponential backoff policy for `Retry` and `Io` retries.

    Parameters are sanitized at construction (`max_attempts >= 1`, finite
    positive `backoff_multiplier`, clamped `max_backoff`) so `next_delay`
    never overflows `UInt64` or produces NaN/Inf.
    """

    var max_attempts: Int
    var initial_backoff: Duration
    var backoff_multiplier: Float64
    var max_backoff: Duration

    @inline(.always)
    def __init__(
        out self,
        max_attempts: Int = 3,
        initial_backoff: Duration = Duration.zero(),
        backoff_multiplier: Float64 = 2.0,
        max_backoff: Duration = Duration.secs(60),
    ):
        self.max_attempts = max_attempts if max_attempts > 0 else 1
        var cap_ns = (
            max_backoff.as_ns() if max_backoff.as_ns()
            <= _MAX_BACKOFF_NS else _MAX_BACKOFF_NS
        )
        self.max_backoff = Duration.ns(cap_ns)
        var init_ns = initial_backoff.as_ns()
        if init_ns > _MAX_BACKOFF_NS:
            init_ns = _MAX_BACKOFF_NS
        self.initial_backoff = Duration.ns(init_ns)
        # Guard against NaN (`m != m`), non-positive, or huge/Inf multipliers.
        if (
            backoff_multiplier != backoff_multiplier
            or backoff_multiplier <= 0.0
            or backoff_multiplier > 1_000_000.0
        ):
            self.backoff_multiplier = 1.0
        else:
            self.backoff_multiplier = backoff_multiplier

    @staticmethod
    @inline(.always)
    def immediate(max_attempts: Int) -> Self:
        """Retries up to `max_attempts` with zero backoff delay."""
        return Self(
            max_attempts=max_attempts,
            initial_backoff=Duration.zero(),
            backoff_multiplier=1.0,
            max_backoff=Duration.zero(),
        )

    @staticmethod
    @inline(.always)
    def fixed(max_attempts: Int, backoff: Duration) -> Self:
        """Retries up to `max_attempts` with a constant `backoff` delay."""
        return Self(
            max_attempts=max_attempts,
            initial_backoff=backoff,
            backoff_multiplier=1.0,
            max_backoff=backoff,
        )

    @staticmethod
    @inline(.always)
    def exponential(
        max_attempts: Int,
        initial_backoff: Duration,
        backoff_multiplier: Float64 = 2.0,
        max_backoff: Duration = Duration.secs(60),
    ) -> Self:
        """Retries up to `max_attempts` with capped exponential backoff."""
        return Self(
            max_attempts=max_attempts,
            initial_backoff=initial_backoff,
            backoff_multiplier=backoff_multiplier,
            max_backoff=max_backoff,
        )

    @inline(.always)
    def initial_delay(self) -> Duration:
        """Returns the first retry backoff delay clamped to `max_backoff`."""
        if (
            not self.max_backoff.is_zero()
            and self.initial_backoff > self.max_backoff
        ):
            return self.max_backoff
        return self.initial_backoff

    @inline(.always)
    def next_delay(self, current: Duration) -> Duration:
        """Computes the next exponential backoff delay without `UInt64` overflow.
        """
        var cur_ns = current.as_ns()
        if cur_ns == 0:
            return Duration.zero()
        var cap_ns = (
            self.max_backoff.as_ns() if not self.max_backoff.is_zero() else _MAX_BACKOFF_NS
        )
        var scaled = Float64(cur_ns) * self.backoff_multiplier
        if scaled != scaled or scaled <= 0.0:
            return Duration.ns(cur_ns if cur_ns <= cap_ns else cap_ns)
        if scaled >= Float64(cap_ns):
            return Duration.ns(cap_ns)
        return Duration.ns(UInt64(scaled))

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return (
            self.max_attempts == other.max_attempts
            and self.initial_backoff == other.initial_backoff
            and self.backoff_multiplier == other.backoff_multiplier
            and self.max_backoff == other.max_backoff
        )

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "RetryPolicy(max_attempts=",
            self.max_attempts,
            ", initial_backoff=",
            self.initial_backoff,
            ", multiplier=",
            self.backoff_multiplier,
            ", max_backoff=",
            self.max_backoff,
            ")",
        )


# ===-----------------------------------------------------------------------===#
# Retry[S, F] (Zero-Allocation TimingWheel Exponential Backoff + StopToken)
# ===-----------------------------------------------------------------------===#


comptime _RETRY_EV_NONE: UInt8 = 0
comptime _RETRY_EV_VALUE: UInt8 = 1
comptime _RETRY_EV_ERROR: UInt8 = 2
comptime _RETRY_EV_STOPPED: UInt8 = 3
comptime _RETRY_EV_SLEEP_DONE: UInt8 = 4


struct _RetryAttemptRecv[S: Sender, F: def(Int) -> S, R: Receiver](
    Receiver, StopTokenProvider
):
    var _state: MutPointer[RetryOp[Self.S, Self.F, Self.R], MutUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        state: MutPointer[RetryOp[Self.S, Self.F, Self.R], MutUntrackedOrigin],
    ):
        self._state = state

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S.Value](value^)
        RetryOp[Self.S, Self.F, Self.R]._on_attempt_value(
            self._state, typed^, worker
        )

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.S.Error](err^)
        RetryOp[Self.S, Self.F, Self.R]._on_attempt_error(
            self._state, typed^, worker
        )

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        RetryOp[Self.S, Self.F, Self.R]._on_attempt_stopped(self._state, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return RetryOp[Self.S, Self.F, Self.R]._get_stop_token(self._state)


struct _RetrySleepRecv[S: Sender, F: def(Int) -> S, R: Receiver](
    Receiver, StopTokenProvider
):
    var _state: MutPointer[RetryOp[Self.S, Self.F, Self.R], MutUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        state: MutPointer[RetryOp[Self.S, Self.F, Self.R], MutUntrackedOrigin],
    ):
        self._state = state

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        _drop_if_deinitable(value^)
        RetryOp[Self.S, Self.F, Self.R]._on_sleep_done(self._state, worker)

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        _ = err^
        RetryOp[Self.S, Self.F, Self.R]._on_sleep_stopped(self._state, worker)

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        RetryOp[Self.S, Self.F, Self.R]._on_sleep_stopped(self._state, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return RetryOp[Self.S, Self.F, Self.R]._get_stop_token(self._state)


def _retry_drive_trampoline[
    S: Sender, F: def(Int) -> S, R: Receiver
](
    state_raw: MutOpaquePointer[MutUntrackedOrigin],
    start_with_sleep: Bool,
    sleep_delay: Duration,
    mut worker: WorkerHandle,
):
    RetryOp[S, F, R]._drive(
        state_raw.unsafe_bitcast[RetryOp[S, F, R]](),
        start_with_sleep,
        sleep_delay,
        worker,
    )


struct RetryOp[S: Sender, F: def(Int) -> S, R: Receiver](
    not Movable, OperationState
):
    """Pinned zero-allocation retry state machine wired to `TimingWheel` + `StopToken`.

    All state transitions execute through raw-pointer static helpers (avoiding
    overlapping `mut self` `noalias` references on synchronous completions) and
    a trampoline loop (`_in_drive`) so inline failures never overwrite an active
    `OperationState` while its `start()` is unwinding or recurse deeply.
    """

    var _factory: Self.F
    var _policy: RetryPolicy
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool
    var _attempt_op: PinnedSlot[
        Self.S.OpState[_RetryAttemptRecv[Self.S, Self.F, Self.R]]
    ]
    var _has_attempt_op: Bool
    var _sleep_op: PinnedSlot[SleepOp[_RetrySleepRecv[Self.S, Self.F, Self.R]]]
    var _has_sleep_op: Bool
    var _attempt: Int
    var _next_backoff: Duration
    var _in_drive: Bool
    var _pending_ev: UInt8
    var _val: MaybeUninit[Self.S.Value]
    var _has_val: Bool
    var _err: MaybeUninit[Self.S.Error]
    var _has_err: Bool
    var _drive_fn: def(
        MutOpaquePointer[MutUntrackedOrigin],
        Bool,
        Duration,
        mut WorkerHandle,
    ) thin -> None

    @inline(.always)
    def __init__(
        out self, var factory: Self.F, policy: RetryPolicy, var recv: Self.R
    ):
        self._factory = factory^
        self._policy = policy
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True
        self._attempt_op = PinnedSlot[
            Self.S.OpState[_RetryAttemptRecv[Self.S, Self.F, Self.R]]
        ]()
        self._has_attempt_op = False
        self._sleep_op = PinnedSlot[
            SleepOp[_RetrySleepRecv[Self.S, Self.F, Self.R]]
        ]()
        self._has_sleep_op = False
        self._attempt = 0
        self._next_backoff = policy.initial_delay()
        self._in_drive = False
        self._pending_ev = _RETRY_EV_NONE
        self._val = MaybeUninit[Self.S.Value]()
        self._has_val = False
        self._err = MaybeUninit[Self.S.Error]()
        self._has_err = False
        self._drive_fn = _retry_drive_trampoline[Self.S, Self.F, Self.R]

    @staticmethod
    @inline(.always)
    def _get_stop_token(sp: MutPointer[Self, MutUntrackedOrigin]) -> StopToken:
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._has_recv:
                return (
                    sp[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
        return StopToken()

    @staticmethod
    @inline(.always)
    def _stop_requested(sp: MutPointer[Self, MutUntrackedOrigin]) -> Bool:
        comptime if conforms_to(Self.R, StopTokenProvider):
            return Self._get_stop_token(sp).stop_requested()
        return False

    @staticmethod
    @inline(.always)
    def _deliver_stopped(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if not sp[]._has_recv:
            return
        sp[]._has_recv = False
        var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_stopped(worker)

    @staticmethod
    @inline(.always)
    def _deliver_value(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var val: Self.S.Value,
        mut worker: WorkerHandle,
    ):
        if not sp[]._has_recv:
            comptime if conforms_to(Self.S.Value, Deinitable):
                _drop_if_deinitable(val^)
            else:
                debug_assert(
                    False,
                    "RetryOp received linear value after receiver was consumed",
                )
                forget_deinit(val^)
            return
        sp[]._has_recv = False
        var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, val^)

    @staticmethod
    @inline(.always)
    def _deliver_error(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var err: Self.S.Error,
        mut worker: WorkerHandle,
    ):
        if not sp[]._has_recv:
            _ = err^
            return
        sp[]._has_recv = False
        var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_error(worker, err^)

    @staticmethod
    def _begin_attempt(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if sp[]._has_attempt_op:
            sp[]._attempt_op.unsafe_deinit_in_place()
            sp[]._has_attempt_op = False
        var sender = sp[]._factory(sp[]._attempt)
        var staged_s = MaybeUninit[Self.S](sender^)
        var staged_r = MaybeUninit[_RetryAttemptRecv[Self.S, Self.F, Self.R]](
            _RetryAttemptRecv[Self.S, Self.F, Self.R](sp)
        )
        var ssp = staged_s.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = staged_r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk_attempt() {
            imm ssp, imm rp
        } -> Self.S.OpState[_RetryAttemptRecv[Self.S, Self.F, Self.R]]:
            return ssp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        sp[]._attempt_op.unsafe_write(init_with=_mk_attempt)
        sp[]._has_attempt_op = True
        staged_s^.unsafe_forget()
        staged_r^.unsafe_forget()

        sp[]._pending_ev = _RETRY_EV_NONE
        sp[]._attempt_op.unsafe_assume_init().start(worker)

    @staticmethod
    def _begin_sleep(
        sp: MutPointer[Self, MutUntrackedOrigin],
        delay: Duration,
        mut worker: WorkerHandle,
    ):
        if sp[]._has_sleep_op:
            sp[]._sleep_op.unsafe_deinit_in_place()
            sp[]._has_sleep_op = False
        var staged_s = MaybeUninit[SleepSender](SleepSender(delay))
        var staged_r = MaybeUninit[_RetrySleepRecv[Self.S, Self.F, Self.R]](
            _RetrySleepRecv[Self.S, Self.F, Self.R](sp)
        )
        var ssp = staged_s.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = staged_r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk_sleep() {
            imm ssp, imm rp
        } -> SleepOp[_RetrySleepRecv[Self.S, Self.F, Self.R]]:
            return ssp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        sp[]._sleep_op.unsafe_write(init_with=_mk_sleep)
        sp[]._has_sleep_op = True
        staged_s^.unsafe_forget()
        staged_r^.unsafe_forget()

        sp[]._pending_ev = _RETRY_EV_NONE
        sp[]._sleep_op.unsafe_assume_init().start(worker)

    @staticmethod
    def _drive(
        sp: MutPointer[Self, MutUntrackedOrigin],
        start_with_sleep: Bool,
        sleep_delay: Duration,
        mut worker: WorkerHandle,
    ):
        sp[]._in_drive = True
        var want_sleep = start_with_sleep
        var cur_delay = sleep_delay

        while True:
            if Self._stop_requested(sp):
                sp[]._in_drive = False
                Self._deliver_stopped(sp, worker)
                return

            if want_sleep:
                want_sleep = False
                Self._begin_sleep(sp, cur_delay, worker)
                var ev = sp[]._pending_ev
                sp[]._pending_ev = _RETRY_EV_NONE
                if ev == _RETRY_EV_NONE:
                    sp[]._in_drive = False
                    return
                if ev == _RETRY_EV_STOPPED:
                    sp[]._in_drive = False
                    Self._deliver_stopped(sp, worker)
                    return
                continue

            Self._begin_attempt(sp, worker)
            var ev = sp[]._pending_ev
            sp[]._pending_ev = _RETRY_EV_NONE
            if ev == _RETRY_EV_NONE:
                sp[]._in_drive = False
                return
            if ev == _RETRY_EV_VALUE:
                sp[]._has_val = False
                var v = sp[]._val.unsafe_ptr().unsafe_take_pointee()
                sp[]._in_drive = False
                Self._deliver_value(sp, v^, worker)
                return
            if ev == _RETRY_EV_STOPPED:
                sp[]._in_drive = False
                Self._deliver_stopped(sp, worker)
                return
            if ev == _RETRY_EV_ERROR:
                sp[]._has_err = False
                var e = sp[]._err.unsafe_ptr().unsafe_take_pointee()
                if Self._stop_requested(sp) or _is_io_stopped(e):
                    sp[]._in_drive = False
                    Self._deliver_stopped(sp, worker)
                    return
                if sp[]._attempt + 1 >= sp[]._policy.max_attempts:
                    sp[]._in_drive = False
                    Self._deliver_error(sp, e^, worker)
                    return
                sp[]._attempt += 1
                var delay = sp[]._next_backoff
                sp[]._next_backoff = sp[]._policy.next_delay(delay)
                if not delay.is_zero():
                    want_sleep = True
                    cur_delay = delay

    def start(mut self, mut worker: WorkerHandle):
        var sp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        if Self._stop_requested(sp):
            Self._deliver_stopped(sp, worker)
            return
        Self._drive(sp, False, Duration.zero(), worker)

    @staticmethod
    def _on_attempt_value(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var v: Self.S.Value,
        mut worker: WorkerHandle,
    ):
        if sp[]._in_drive:
            sp[]._val.unsafe_write(v^)
            sp[]._has_val = True
            sp[]._pending_ev = _RETRY_EV_VALUE
            return
        Self._deliver_value(sp, v^, worker)

    @staticmethod
    def _on_attempt_error(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var e: Self.S.Error,
        mut worker: WorkerHandle,
    ):
        if Self._stop_requested(sp) or _is_io_stopped(e):
            if sp[]._in_drive:
                sp[]._pending_ev = _RETRY_EV_STOPPED
                return
            Self._deliver_stopped(sp, worker)
            return

        if sp[]._in_drive:
            sp[]._err.unsafe_write(e^)
            sp[]._has_err = True
            sp[]._pending_ev = _RETRY_EV_ERROR
            return

        if sp[]._attempt + 1 >= sp[]._policy.max_attempts:
            Self._deliver_error(sp, e^, worker)
            return

        sp[]._attempt += 1
        var delay = sp[]._next_backoff
        sp[]._next_backoff = sp[]._policy.next_delay(delay)
        var drive_fn = sp[]._drive_fn
        var self_opaque = sp.unsafe_bitcast[NoneType]()
        if not delay.is_zero():
            drive_fn(self_opaque, True, delay, worker)
        else:
            drive_fn(self_opaque, False, Duration.zero(), worker)

    @staticmethod
    def _on_attempt_stopped(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if sp[]._in_drive:
            sp[]._pending_ev = _RETRY_EV_STOPPED
            return
        Self._deliver_stopped(sp, worker)

    @staticmethod
    def _on_sleep_done(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if sp[]._in_drive:
            sp[]._pending_ev = _RETRY_EV_SLEEP_DONE
            return
        if Self._stop_requested(sp):
            Self._deliver_stopped(sp, worker)
            return
        var drive_fn = sp[]._drive_fn
        drive_fn(sp.unsafe_bitcast[NoneType](), False, Duration.zero(), worker)

    @staticmethod
    def _on_sleep_stopped(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if sp[]._in_drive:
            sp[]._pending_ev = _RETRY_EV_STOPPED
            return
        Self._deliver_stopped(sp, worker)

    def __deinit__(deinit self):
        # Destroy child OperationStates BEFORE `_recv` so stop unregistration
        # observes a live receiver / StopToken.
        if self._has_sleep_op:
            self._sleep_op^.unsafe_deinit()
        else:
            self._sleep_op^.unsafe_forget()
        if self._has_attempt_op:
            self._attempt_op^.unsafe_deinit()
        else:
            self._attempt_op^.unsafe_forget()
        if self._has_val:
            comptime if conforms_to(Self.S.Value, Deinitable):
                self._val.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.S.Value, Deinitable]
                ]().unsafe_deinit_pointee()
            else:
                debug_assert(
                    False, "RetryOp dropped with undelivered linear value"
                )
        if self._has_err:
            self._err.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._val^.unsafe_forget()
        self._err^.unsafe_forget()
        self._recv^.unsafe_forget()


struct Retry[S: Sender, F: def(Int) -> S](
    ComposableSender,
    StopAwareSender where conforms_to(S, StopAwareSender),
):
    """Zero-allocation retry sender invoking `factory(attempt)` up to `policy.max_attempts`.

    Backoff delays schedule directly on Perno's `TimingWheel` via `SleepSender`
    (never blocking OS threads). Immediately stops retrying when `StopToken` is
    requested or an attempt completes with `set_stopped()` / `IoError.STOPPED`.
    """

    comptime Value = Self.S.Value
    comptime Error = Self.S.Error
    comptime OpState[R: Receiver] = RetryOp[Self.S, Self.F, R]

    var _factory: Self.F
    var _policy: RetryPolicy

    @inline(.always)
    def __init__(
        out self, var factory: Self.F, policy: RetryPolicy = RetryPolicy()
    ):
        self._factory = factory^
        self._policy = policy

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._factory^, self._policy, receiver^)


# ===-----------------------------------------------------------------------===#
# Fallback[S1, S2] (Never Masks STOPPED / Cancellation)
# ===-----------------------------------------------------------------------===#


struct _FallbackPrimaryRecv[S1: Sender, S2: Sender, R: Receiver](
    Receiver, StopTokenProvider
):
    var _state: MutPointer[
        FallbackOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin
    ]

    @inline(.always)
    def __init__(
        out self,
        state: MutPointer[
            FallbackOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin
        ],
    ):
        self._state = state

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S1.Value](value^)
        FallbackOp[Self.S1, Self.S2, Self.R]._on_primary_value(
            self._state, typed^, worker
        )

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.S1.Error](err^)
        FallbackOp[Self.S1, Self.S2, Self.R]._on_primary_error(
            self._state, typed^, worker
        )

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        FallbackOp[Self.S1, Self.S2, Self.R]._on_primary_stopped(
            self._state, worker
        )

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return FallbackOp[Self.S1, Self.S2, Self.R]._get_stop_token(self._state)


struct FallbackOp[S1: Sender, S2: Sender, R: Receiver](
    not Movable, OperationState
):
    """Pinned zero-allocation fallback operation state.

    Refuses to invoke `S2` if `S1` completes with `set_stopped()`,
    `IoError.STOPPED`, or if the downstream `StopToken` has been requested.
    """

    var _op1: PinnedSlot[
        Self.S1.OpState[_FallbackPrimaryRecv[Self.S1, Self.S2, Self.R]]
    ]
    var _has_op1: Bool
    var _op2: PinnedSlot[Self.S2.OpState[Self.R]]
    var _has_op2: Bool
    var _s2: MaybeUninit[Self.S2]
    var _has_s2: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    @inline(.always)
    def __init__(out self, var secondary: Self.S2, var recv: Self.R):
        comptime assert (
            Self.S1.Value == Self.S2.Value
        ), "Fallback requires S1.Value == S2.Value"
        self._op1 = PinnedSlot[
            Self.S1.OpState[_FallbackPrimaryRecv[Self.S1, Self.S2, Self.R]]
        ]()
        self._has_op1 = False
        self._op2 = PinnedSlot[Self.S2.OpState[Self.R]]()
        self._has_op2 = False
        self._s2 = MaybeUninit[Self.S2](secondary^)
        self._has_s2 = True
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    @inline(.always)
    def init_primary(mut self, var primary: Self.S1):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        var st_s = MaybeUninit[Self.S1](primary^)
        var st_r = MaybeUninit[_FallbackPrimaryRecv[Self.S1, Self.S2, Self.R]](
            _FallbackPrimaryRecv[Self.S1, Self.S2, Self.R](self_ptr)
        )
        var sp = st_s.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = st_r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk1() {
            imm sp, imm rp
        } -> Self.S1.OpState[_FallbackPrimaryRecv[Self.S1, Self.S2, Self.R]]:
            return sp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        self_ptr[]._op1.unsafe_write(init_with=_mk1)
        self_ptr[]._has_op1 = True
        st_s^.unsafe_forget()
        st_r^.unsafe_forget()

    @staticmethod
    @inline(.always)
    def _get_stop_token(sp: MutPointer[Self, MutUntrackedOrigin]) -> StopToken:
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._has_recv:
                return (
                    sp[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
        return StopToken()

    @staticmethod
    @inline(.always)
    def _stop_requested(sp: MutPointer[Self, MutUntrackedOrigin]) -> Bool:
        comptime if conforms_to(Self.R, StopTokenProvider):
            return Self._get_stop_token(sp).stop_requested()
        return False

    @inline(.always)
    def start(mut self, mut worker: WorkerHandle):
        var sp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        Self._start_ptr(sp, worker)

    @staticmethod
    @inline(.always)
    def _start_ptr(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if Self._stop_requested(sp):
            if sp[]._has_recv:
                sp[]._has_recv = False
                var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
                r^.set_stopped(worker)
            return
        if sp[]._has_op1:
            sp[]._op1.unsafe_assume_init().start(worker)

    @staticmethod
    @inline(.always)
    def _on_primary_value(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var v: Self.S1.Value,
        mut worker: WorkerHandle,
    ):
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, v^)
        else:
            comptime if conforms_to(Self.S1.Value, Deinitable):
                _drop_if_deinitable(v^)
            else:
                debug_assert(
                    False,
                    (
                        "FallbackOp received linear value after receiver was"
                        " consumed"
                    ),
                )
                forget_deinit(v^)

    @staticmethod
    @inline(.always)
    def _on_primary_stopped(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        # Never mask cancellation / STOPPED with fallback!
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_stopped(worker)

    @staticmethod
    def _on_primary_error(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var e: Self.S1.Error,
        mut worker: WorkerHandle,
    ):
        # Never mask STOPPED or active StopToken cancellation!
        if Self._stop_requested(sp) or _is_io_stopped(e):
            if sp[]._has_recv:
                sp[]._has_recv = False
                var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
                r^.set_stopped(worker)
            return

        if not sp[]._has_s2 or not sp[]._has_recv:
            return
        sp[]._has_s2 = False
        sp[]._has_recv = False
        var s2p = sp[]._s2.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = (
            sp[]._recv.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        )

        def _mk2() {imm s2p, imm rp} -> Self.S2.OpState[Self.R]:
            return s2p.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        sp[]._op2.unsafe_write(init_with=_mk2)
        sp[]._has_op2 = True
        sp[]._op2.unsafe_assume_init().start(worker)

    def __deinit__(deinit self):
        if self._has_op2:
            self._op2^.unsafe_deinit()
        else:
            self._op2^.unsafe_forget()
        if self._has_op1:
            self._op1^.unsafe_deinit()
        else:
            self._op1^.unsafe_forget()
        if self._has_s2:
            self._s2.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._s2^.unsafe_forget()
        self._recv^.unsafe_forget()


struct Fallback[S1: Sender, S2: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S1, StopAwareSender) and conforms_to(
        S2, StopAwareSender
    ),
):
    """Falls back to `S2` when `S1` completes with a non-cancellation error.

    Strictly propagates `set_stopped()` / `IoError.STOPPED` / active `StopToken`
    cancellation directly without starting `S2`.
    """

    comptime Value = Self.S1.Value
    comptime Error = Self.S2.Error
    comptime OpState[R: Receiver] = FallbackOp[Self.S1, Self.S2, R]

    var _primary: Self.S1
    var _secondary: Self.S2

    @inline(.always)
    def __init__(out self, var primary: Self.S1, var secondary: Self.S2):
        comptime assert (
            Self.S1.Value == Self.S2.Value
        ), "Fallback requires S1.Value == S2.Value"
        self._primary = primary^
        self._secondary = secondary^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        comptime assert (
            Self.S1.Value == Self.S2.Value
        ), "Fallback requires S1.Value == S2.Value"
        op = Self.OpState[R](self._secondary^, receiver^)
        op.init_primary(self._primary^)


# ===-----------------------------------------------------------------------===#
# Recover[S, E, V, F] (Maps Error -> Value, Never Masks STOPPED / Cancellation)
# ===-----------------------------------------------------------------------===#


struct _RecoverRecv[
    S: Sender,
    E: Movable & Deinitable,
    V: Movable,
    F: def(E) -> V,
    R: Receiver,
](Receiver, StopTokenProvider):
    var _f: Self.F
    var _r: Self.R

    @inline(.always)
    def __init__(out self, var f: Self.F, var r: Self.R):
        self._f = f^
        self._r = r^

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S.Value](value^)
        self._r^.set_value(worker, typed^)

    @inline(.always)
    def set_error[
        Err: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: Err):
        comptime assert (
            Self.S.Error == Self.E
        ), "Recover handler error type mismatch with S.Error"
        comptime assert (
            Self.S.Value == Self.V
        ), "Recover handler return type mismatch with S.Value"
        var typed = _take_typed[Self.E](err^)
        # Never mask STOPPED or active StopToken cancellation!
        if self.get_stop_token().stop_requested() or _is_io_stopped(typed):
            self._r^.set_stopped(worker)
            return
        var recovered = self._f(typed)
        self._r^.set_value(worker, rebind_var[Self.S.Value](recovered^))

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        self._r^.set_stopped(worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        comptime if conforms_to(Self.R, StopTokenProvider):
            return (
                Pointer(to=self._r)
                .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                .get_stop_token()
            )
        return StopToken()


struct RecoverOp[
    S: Sender,
    E: Movable & Deinitable,
    V: Movable,
    F: def(E) -> V,
    R: Receiver,
](not Movable, OperationState):
    """Pinned zero-allocation recovery operation state."""

    var _inner: PinnedSlot[
        Self.S.OpState[_RecoverRecv[Self.S, Self.E, Self.V, Self.F, Self.R]]
    ]

    @inline(.always)
    def __init__(out self, var sender: Self.S, var f: Self.F, var recv: Self.R):
        comptime assert (
            Self.S.Error == Self.E
        ), "Recover handler error type mismatch with S.Error"
        comptime assert (
            Self.S.Value == Self.V
        ), "Recover handler return type mismatch with S.Value"
        self._inner = PinnedSlot[
            Self.S.OpState[_RecoverRecv[Self.S, Self.E, Self.V, Self.F, Self.R]]
        ]()
        var st_s = MaybeUninit[Self.S](sender^)
        var st_r = MaybeUninit[
            _RecoverRecv[Self.S, Self.E, Self.V, Self.F, Self.R]
        ](_RecoverRecv[Self.S, Self.E, Self.V, Self.F, Self.R](f^, recv^))
        var sp = st_s.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = st_r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk() {
            imm sp, imm rp
        } -> Self.S.OpState[
            _RecoverRecv[Self.S, Self.E, Self.V, Self.F, Self.R]
        ]:
            return sp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        self._inner.unsafe_write(init_with=_mk)
        st_s^.unsafe_forget()
        st_r^.unsafe_forget()

    @inline(.always)
    def start(mut self, mut worker: WorkerHandle):
        self._inner.unsafe_assume_init().start(worker)

    @inline(.always)
    def __deinit__(deinit self):
        self._inner^.unsafe_deinit()


struct Recover[
    S: Sender,
    E: Movable & Deinitable,
    V: Movable,
    F: def(E) -> V,
](
    ComposableSender,
    StopAwareSender where conforms_to(S, StopAwareSender),
):
    """Maps a non-cancellation error `S.Error` into a recovery value `S.Value`.

    Never masks `set_stopped()`, `IoError.STOPPED`, or active `StopToken`
    cancellation. Preserves linear `not Deinitable` `S.Value` flow.
    """

    comptime Value = Self.S.Value
    comptime Error = Self.S.Error
    comptime OpState[R: Receiver] = RecoverOp[Self.S, Self.E, Self.V, Self.F, R]

    var _sender: Self.S
    var _handler: Self.F

    @inline(.always)
    def __init__(out self, var sender: Self.S, var handler: Self.F):
        comptime assert (
            Self.S.Error == Self.E
        ), "Recover handler error type mismatch with S.Error"
        comptime assert (
            Self.S.Value == Self.V
        ), "Recover handler return type mismatch with S.Value"
        self._sender = sender^
        self._handler = handler^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        comptime assert (
            Self.S.Error == Self.E
        ), "Recover handler error type mismatch with S.Error"
        comptime assert (
            Self.S.Value == Self.V
        ), "Recover handler return type mismatch with S.Value"
        op = Self.OpState[R](self._sender^, self._handler^, receiver^)


# ===-----------------------------------------------------------------------===#
# Timeout[S] (Builds on WithTimeout Semantics + Re-Entrancy-Safe Outer Stop)
# ===-----------------------------------------------------------------------===#


def _resil_timer_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var box_ptr = hdr_ptr.unsafe_bitcast[_ResilTimerBox]()
    box_ptr[].on_fire(box_ptr[].owner, worker)


def _noop_resil_fire(
    owner: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
):
    pass


struct _ResilTimerBox(Defaultable, not Movable):
    """Offset-0 `IntrusiveOpHeader` overlay for zero-alloc `TimingWheel` fire.
    """

    var hdr: IntrusiveOpHeader
    var owner: MutOpaquePointer[MutUntrackedOrigin]
    var on_fire: def(
        MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
    ) thin -> None

    @inline(.always)
    def __init__(out self):
        self.hdr = IntrusiveOpHeader(OpKind.TIMEOUT, _resil_timer_cb)
        self.owner = MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8)
        self.on_fire = _noop_resil_fire


struct _TimeoutInnerRecv[S: Sender, R: Receiver](Receiver, StopTokenProvider):
    var _state: MutPointer[TimeoutOp[Self.S, Self.R], MutUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        state: MutPointer[TimeoutOp[Self.S, Self.R], MutUntrackedOrigin],
    ):
        self._state = state

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S.Value](value^)
        TimeoutOp[Self.S, Self.R]._on_inner_value(self._state, typed^, worker)

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.S.Error](err^)
        TimeoutOp[Self.S, Self.R]._on_inner_error(self._state, typed^, worker)

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        TimeoutOp[Self.S, Self.R]._on_inner_stopped(self._state, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self._state[]._stop_src.token()


def _dispatch_timeout_fire[
    S: Sender, R: Receiver
](owner: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle):
    TimeoutOp[S, R]._on_timer_fired(
        owner.unsafe_bitcast[TimeoutOp[S, R]](), worker
    )


struct TimeoutOp[S: Sender, R: Receiver](not Movable, OperationState):
    """Zero-allocation timeout state machine chaining outer `StopToken` -> inner `StopSource`.

    Uses `OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]` so plain
    receivers pay 0 extra bytes and 0 extra stores while nested combinators
    (`WithStopToken`, `Race`, `Retry`, `FiberIo`, nested `Timeout`) cancel
    both the timer and inner op immediately on outer stop.
    """

    var _inner_op: PinnedSlot[Self.S.OpState[_TimeoutInnerRecv[Self.S, Self.R]]]
    var _has_inner: Bool
    var _timer_node: TimerNode
    var _timer_box: _ResilTimerBox
    var _stop_src: StopSource
    var _outer_stop: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _delay_ns: UInt64
    var _val: MaybeUninit[Self.S.Value]
    var _err: MaybeUninit[Self.S.Error]
    var _outcome: UInt8  # 0=pending, 1=val, 2=err, 3=stopped, 4=timed_out
    var _inner_done: Bool
    var _timer_done: Bool
    var _in_cb: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(out self, delay_ns: UInt64, var recv: Self.R):
        comptime assert (
            Self.S.Error == IoError
        ), "Timeout requires S.Error == IoError"
        comptime assert conforms_to(Self.S.Value, Deinitable) or conforms_to(
            Self.S, StopAwareSender
        ), (
            "Timeout requires S.Value to be Deinitable or S to conform to"
            " StopAwareSender"
        )
        self._inner_op = PinnedSlot[
            Self.S.OpState[_TimeoutInnerRecv[Self.S, Self.R]]
        ]()
        self._has_inner = False
        self._timer_node = TimerNode()
        self._timer_box = _ResilTimerBox()
        self._stop_src = StopSource()
        self._outer_stop = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._delay_ns = delay_ns
        self._val = MaybeUninit[Self.S.Value]()
        self._err = MaybeUninit[Self.S.Error]()
        self._outcome = 0
        self._inner_done = False
        self._timer_done = False
        self._in_cb = False
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    def init_inner(mut self, var sender: Self.S):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        self_ptr[]._timer_box.owner = self_ptr.unsafe_bitcast[NoneType]()
        self_ptr[]._timer_box.on_fire = _dispatch_timeout_fire[Self.S, Self.R]
        var st = MaybeUninit[Self.S](sender^)
        var r = MaybeUninit[_TimeoutInnerRecv[Self.S, Self.R]](
            _TimeoutInnerRecv[Self.S, Self.R](self_ptr)
        )
        var sp = st.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk() {
            imm sp, imm rp
        } -> Self.S.OpState[_TimeoutInnerRecv[Self.S, Self.R]]:
            return sp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        self_ptr[]._inner_op.unsafe_write(init_with=_mk)
        self_ptr[]._has_inner = True
        st^.unsafe_forget()
        r^.unsafe_forget()

    @staticmethod
    def _on_outer_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        var prev_in_cb = sp[]._in_cb
        sp[]._in_cb = True
        if sp[]._outcome == 0:
            sp[]._outcome = 3
            if not sp[]._timer_done:
                worker.cancel_timer(
                    Pointer(to=sp[]._timer_node).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
                sp[]._timer_done = True
            _ = sp[]._stop_src.request_stop(worker)
        sp[]._in_cb = prev_in_cb
        Self._try_complete(sp, worker)

    def start(mut self, mut worker: WorkerHandle):
        var sp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        Self._start_ptr(sp, worker)

    @staticmethod
    def _start_ptr(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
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
                        sp[]._inner_done = True
                        sp[]._timer_done = True
                        sp[]._has_recv = False
                        var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    sp[]._outer_stop.arm(
                        tok^,
                        Self._on_outer_stop,
                        sp.unsafe_bitcast[NoneType](),
                    )

        sp[]._timer_box.hdr.reset(OpKind.TIMEOUT, _resil_timer_cb)
        sp[]._timer_box.hdr.state = OpStateCode.SUBMITTED
        var hdr_ptr = (
            Pointer(to=sp[]._timer_box)
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[IntrusiveOpHeader]()
        )
        var tn_ptr = Pointer(to=sp[]._timer_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        tn_ptr[].header = hdr_ptr
        sp[]._in_cb = True
        worker.schedule_timer(tn_ptr, sp[]._delay_ns)
        if sp[]._has_inner:
            sp[]._inner_op.unsafe_assume_init().start(worker)
        sp[]._in_cb = False
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                not (sp[]._inner_done and sp[]._timer_done)
                and sp[]._has_recv
                and sp[]._outer_stop.stop_possible()
            ):
                _ = sp[]._outer_stop.register(worker)
        Self._try_complete(sp, worker)

    @staticmethod
    def _try_complete(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        comptime assert (
            Self.S.Error == IoError
        ), "Timeout requires S.Error == IoError"
        if (
            sp[]._in_cb
            or not sp[]._inner_done
            or not sp[]._timer_done
            or not sp[]._has_recv
        ):
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._outer_stop.unregister_if_registered()
        sp[]._has_recv = False
        var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
        var out_code = sp[]._outcome
        sp[]._outcome = 0
        if out_code == 1:
            var v = sp[]._val.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, v^)
        elif out_code == 2:
            var e = rebind_var[IoError](
                sp[]._err.unsafe_ptr().unsafe_take_pointee()
            )
            r^.set_error(worker, e)
        elif out_code == 3:
            r^.set_stopped(worker)
        else:
            r^.set_error(worker, IoError.TIMED_OUT)

    @staticmethod
    def _on_inner_value(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var v: Self.S.Value,
        mut worker: WorkerHandle,
    ):
        if sp[]._outcome == 0:
            sp[]._outcome = 1
            sp[]._val.unsafe_write(v^)
            if not sp[]._timer_done:
                sp[]._timer_done = True
                worker.cancel_timer(
                    Pointer(to=sp[]._timer_node).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
        else:
            comptime if conforms_to(Self.S.Value, Deinitable):
                _drop_if_deinitable(v^)
            else:
                debug_assert(
                    False,
                    (
                        "StopAwareSender delivered linear value after"
                        " stop_requested()"
                    ),
                )
                forget_deinit(v^)
        sp[]._inner_done = True
        Self._try_complete(sp, worker)

    @staticmethod
    def _on_inner_error(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var e: Self.S.Error,
        mut worker: WorkerHandle,
    ):
        if sp[]._outcome == 0:
            sp[]._outcome = 2
            sp[]._err.unsafe_write(e^)
            if not sp[]._timer_done:
                sp[]._timer_done = True
                worker.cancel_timer(
                    Pointer(to=sp[]._timer_node).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
        sp[]._inner_done = True
        Self._try_complete(sp, worker)

    @staticmethod
    def _on_inner_stopped(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if sp[]._outcome == 0:
            sp[]._outcome = 3
            if not sp[]._timer_done:
                sp[]._timer_done = True
                worker.cancel_timer(
                    Pointer(to=sp[]._timer_node).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
        sp[]._inner_done = True
        Self._try_complete(sp, worker)

    @staticmethod
    def _on_timer_fired(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var prev_in_cb = sp[]._in_cb
        sp[]._in_cb = True
        if sp[]._outcome == 0:
            sp[]._outcome = 4
            _ = sp[]._stop_src.request_stop(worker)
        sp[]._timer_done = True
        sp[]._in_cb = prev_in_cb
        Self._try_complete(sp, worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._outer_stop.unregister_if_registered()
        if self._has_inner:
            self._inner_op^.unsafe_deinit()
        else:
            self._inner_op^.unsafe_forget()
        if self._outcome == 1:
            comptime if conforms_to(Self.S.Value, Deinitable):
                self._val.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.S.Value, Deinitable]
                ]().unsafe_deinit_pointee()
            else:
                debug_assert(
                    False,
                    "TimeoutOp dropped with undelivered linear value",
                )
        elif self._outcome == 2:
            self._err.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._val^.unsafe_forget()
        self._err^.unsafe_forget()
        self._recv^.unsafe_forget()


struct Timeout[S: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S, StopAwareSender),
):
    """Ergonomic deadline wrapper building on `WithTimeout` with short-circuit outer `StopToken`.

    Accepts `Duration` (or `UInt64` ns), cancels in-flight `StopAwareSender`s
    immediately via `StopToken` on expiry, short-circuits already-stopped outer
    tokens without starting `S`, and keeps zero extra bytes/stores for plain
    receivers via `OptionalStopSlot`.
    """

    comptime Value = Self.S.Value
    comptime Error = IoError
    comptime OpState[R: Receiver] = TimeoutOp[Self.S, R]

    var _sender: Self.S
    var _duration: Duration

    @inline(.always)
    def __init__(out self, var sender: Self.S, duration: Duration):
        comptime assert (
            Self.S.Error == IoError
        ), "Timeout requires S.Error == IoError"
        comptime assert conforms_to(Self.S.Value, Deinitable) or conforms_to(
            Self.S, StopAwareSender
        ), (
            "Timeout requires S.Value to be Deinitable or S to conform to"
            " StopAwareSender"
        )
        self._sender = sender^
        self._duration = duration

    @inline(.always)
    def __init__(out self, var sender: Self.S, delay_ns: UInt64):
        comptime assert (
            Self.S.Error == IoError
        ), "Timeout requires S.Error == IoError"
        comptime assert conforms_to(Self.S.Value, Deinitable) or conforms_to(
            Self.S, StopAwareSender
        ), (
            "Timeout requires S.Value to be Deinitable or S to conform to"
            " StopAwareSender"
        )
        self._sender = sender^
        self._duration = Duration.ns(delay_ns)

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        comptime assert (
            Self.S.Error == IoError
        ), "Timeout requires S.Error == IoError"
        comptime assert conforms_to(Self.S.Value, Deinitable) or conforms_to(
            Self.S, StopAwareSender
        ), (
            "Timeout requires S.Value to be Deinitable or S to conform to"
            " StopAwareSender"
        )
        op = Self.OpState[R](self._duration.as_ns(), receiver^)
        op.init_inner(self._sender^)


# ===-----------------------------------------------------------------------===#
# AfterDelay[S] (Zero-Allocation SleepSender -> S Delay Prefix)
# ===-----------------------------------------------------------------------===#


struct _AfterDelaySleepRecv[S: Sender, R: Receiver](
    Receiver, StopTokenProvider
):
    var _state: MutPointer[AfterDelayOp[Self.S, Self.R], MutUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        state: MutPointer[AfterDelayOp[Self.S, Self.R], MutUntrackedOrigin],
    ):
        self._state = state

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        _drop_if_deinitable(value^)
        AfterDelayOp[Self.S, Self.R]._on_delay_done(self._state, worker)

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        _ = err^
        AfterDelayOp[Self.S, Self.R]._on_delay_stopped(self._state, worker)

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        AfterDelayOp[Self.S, Self.R]._on_delay_stopped(self._state, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return AfterDelayOp[Self.S, Self.R]._get_stop_token(self._state)


struct AfterDelayOp[S: Sender, R: Receiver](not Movable, OperationState):
    """Sleeps for `delay` via `SleepSender` on `TimingWheel`, then starts `S`.

    Cancelling via `StopToken` during the delay cancels the timer immediately
    and never connects or starts `S`.
    """

    var _sleep_op: PinnedSlot[SleepOp[_AfterDelaySleepRecv[Self.S, Self.R]]]
    var _has_sleep: Bool
    var _inner_op: PinnedSlot[Self.S.OpState[Self.R]]
    var _has_inner: Bool
    var _sender: MaybeUninit[Self.S]
    var _has_sender: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool
    var _delay: Duration

    @inline(.always)
    def __init__(
        out self, var sender: Self.S, delay: Duration, var recv: Self.R
    ):
        self._sleep_op = PinnedSlot[
            SleepOp[_AfterDelaySleepRecv[Self.S, Self.R]]
        ]()
        self._has_sleep = False
        self._inner_op = PinnedSlot[Self.S.OpState[Self.R]]()
        self._has_inner = False
        self._sender = MaybeUninit[Self.S](sender^)
        self._has_sender = True
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True
        self._delay = delay

    @staticmethod
    @inline(.always)
    def _get_stop_token(sp: MutPointer[Self, MutUntrackedOrigin]) -> StopToken:
        comptime if conforms_to(Self.R, StopTokenProvider):
            if sp[]._has_recv:
                return (
                    sp[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
        return StopToken()

    @staticmethod
    def _start_inner(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if not sp[]._has_sender or not sp[]._has_recv:
            return
        sp[]._has_sender = False
        sp[]._has_recv = False
        var ssp = (
            sp[]._sender.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var rp = (
            sp[]._recv.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        )

        def _mk() {imm ssp, imm rp} -> Self.S.OpState[Self.R]:
            return ssp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        sp[]._inner_op.unsafe_write(init_with=_mk)
        sp[]._has_inner = True
        sp[]._inner_op.unsafe_assume_init().start(worker)

    def start(mut self, mut worker: WorkerHandle):
        var sp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        Self._start_ptr(sp, worker)

    @staticmethod
    def _start_ptr(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if Self._get_stop_token(sp).stop_requested():
            Self._on_delay_stopped(sp, worker)
            return
        if sp[]._delay.is_zero():
            Self._start_inner(sp, worker)
            return
        var st_s = MaybeUninit[SleepSender](SleepSender(sp[]._delay))
        var st_r = MaybeUninit[_AfterDelaySleepRecv[Self.S, Self.R]](
            _AfterDelaySleepRecv[Self.S, Self.R](sp)
        )
        var ssp = st_s.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = st_r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk_sleep() {
            imm ssp, imm rp
        } -> SleepOp[_AfterDelaySleepRecv[Self.S, Self.R]]:
            return ssp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        sp[]._sleep_op.unsafe_write(init_with=_mk_sleep)
        sp[]._has_sleep = True
        st_s^.unsafe_forget()
        st_r^.unsafe_forget()
        sp[]._sleep_op.unsafe_assume_init().start(worker)

    @staticmethod
    def _on_delay_done(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if Self._get_stop_token(sp).stop_requested():
            Self._on_delay_stopped(sp, worker)
            return
        Self._start_inner(sp, worker)

    @staticmethod
    def _on_delay_stopped(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_stopped(worker)

    def __deinit__(deinit self):
        if self._has_inner:
            self._inner_op^.unsafe_deinit()
        else:
            self._inner_op^.unsafe_forget()
        if self._has_sleep:
            self._sleep_op^.unsafe_deinit()
        else:
            self._sleep_op^.unsafe_forget()
        if self._has_sender:
            self._sender.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._sender^.unsafe_forget()
        self._recv^.unsafe_forget()


struct AfterDelay[S: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S, StopAwareSender),
):
    """Delays starting `S` by `delay: Duration` using `SleepSender` on `TimingWheel`.
    """

    comptime Value = Self.S.Value
    comptime Error = Self.S.Error
    comptime OpState[R: Receiver] = AfterDelayOp[Self.S, R]

    var _sender: Self.S
    var _delay: Duration

    @inline(.always)
    def __init__(out self, var sender: Self.S, delay: Duration):
        self._sender = sender^
        self._delay = delay

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._sender^, self._delay, receiver^)


# ===-----------------------------------------------------------------------===#
# Race[S1, S2] (Immediate & Hedged Race with StopToken Cancellation & Drain)
# ===-----------------------------------------------------------------------===#


struct _RaceBranch1Recv[S1: Sender, S2: Sender, R: Receiver](
    Receiver, StopTokenProvider
):
    var _state: MutPointer[RaceOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        state: MutPointer[RaceOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin],
    ):
        self._state = state

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S1.Value](value^)
        RaceOp[Self.S1, Self.S2, Self.R]._on_value1(self._state, typed^, worker)

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.S1.Error](err^)
        RaceOp[Self.S1, Self.S2, Self.R]._on_error1(self._state, typed^, worker)

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        RaceOp[Self.S1, Self.S2, Self.R]._on_stopped1(self._state, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self._state[]._branch_stop.token()


struct _RaceBranch2Recv[S1: Sender, S2: Sender, R: Receiver](
    Receiver, StopTokenProvider
):
    var _state: MutPointer[RaceOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        state: MutPointer[RaceOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin],
    ):
        self._state = state

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S2.Value](value^)
        RaceOp[Self.S1, Self.S2, Self.R]._on_value2(self._state, typed^, worker)

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.S2.Error](err^)
        RaceOp[Self.S1, Self.S2, Self.R]._on_error2(self._state, typed^, worker)

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        RaceOp[Self.S1, Self.S2, Self.R]._on_stopped2(self._state, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self._state[]._branch_stop.token()


struct _RaceHedgeRecv[S1: Sender, S2: Sender, R: Receiver](
    Receiver, StopTokenProvider
):
    var _state: MutPointer[RaceOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        state: MutPointer[RaceOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin],
    ):
        self._state = state

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        _drop_if_deinitable(value^)
        RaceOp[Self.S1, Self.S2, Self.R]._on_hedge_fired(self._state, worker)

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        _ = err^
        RaceOp[Self.S1, Self.S2, Self.R]._on_hedge_stopped(self._state, worker)

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        RaceOp[Self.S1, Self.S2, Self.R]._on_hedge_stopped(self._state, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self._state[]._hedge_stop.token()


struct RaceOp[S1: Sender, S2: Sender, R: Receiver](not Movable, OperationState):
    """Zero-allocation immediate or hedged race state machine with non-blocking drain.

    - When `hedge_delay == Duration.zero()`: starts both branches immediately.
    - When `hedge_delay > Duration.zero()`: starts primary immediately and arms
      a `SleepSender(hedge_delay)` on the `TimingWheel`; backup starts only if
      the hedge timer expires or primary fails early.
    - First branch to produce a value wins and immediately cancels the losing
      branch (and hedge timer if pending) via `StopToken`, draining cleanly
      before delivering to downstream `R`.
    - Outer `StopToken` cancels hedge timer and active branch(es) immediately.
    """

    var _op1: PinnedSlot[
        Self.S1.OpState[_RaceBranch1Recv[Self.S1, Self.S2, Self.R]]
    ]
    var _has_op1: Bool
    var _s2: MaybeUninit[Self.S2]
    var _has_s2: Bool
    var _op2: PinnedSlot[
        Self.S2.OpState[_RaceBranch2Recv[Self.S1, Self.S2, Self.R]]
    ]
    var _has_op2: Bool
    var _hedge_op: PinnedSlot[SleepOp[_RaceHedgeRecv[Self.S1, Self.S2, Self.R]]]
    var _has_hedge: Bool
    var _hedge_delay: Duration
    var _branch_stop: StopSource
    var _hedge_stop: StopSource
    var _outer_stop: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _val: MaybeUninit[Self.S1.Value]
    var _err: MaybeUninit[Self.S1.Error]
    var _outcome: UInt8  # 0=none, 1=val, 2=err, 3=stopped
    var _has_err: Bool
    var _b1_done: Bool
    var _b2_done: Bool
    var _b2_started: Bool
    var _hedge_done: Bool
    var _outer_stopped: Bool
    var _in_cb: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(
        out self,
        var s2: Self.S2,
        hedge_delay: Duration,
        var recv: Self.R,
    ):
        comptime assert (
            Self.S1.Value == Self.S2.Value
        ), "Race requires S1.Value == S2.Value"
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "Race requires S1.Error == S2.Error"
        comptime assert conforms_to(Self.S1.Value, Deinitable) and conforms_to(
            Self.S2.Value, Deinitable
        ), (
            "Race requires Deinitable branch values so losing results can be"
            " dropped"
        )
        self._op1 = PinnedSlot[
            Self.S1.OpState[_RaceBranch1Recv[Self.S1, Self.S2, Self.R]]
        ]()
        self._has_op1 = False
        self._s2 = MaybeUninit[Self.S2](s2^)
        self._has_s2 = True
        self._op2 = PinnedSlot[
            Self.S2.OpState[_RaceBranch2Recv[Self.S1, Self.S2, Self.R]]
        ]()
        self._has_op2 = False
        self._hedge_op = PinnedSlot[
            SleepOp[_RaceHedgeRecv[Self.S1, Self.S2, Self.R]]
        ]()
        self._has_hedge = False
        self._hedge_delay = hedge_delay
        self._branch_stop = StopSource()
        self._hedge_stop = StopSource()
        self._outer_stop = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._val = MaybeUninit[Self.S1.Value]()
        self._err = MaybeUninit[Self.S1.Error]()
        self._outcome = 0
        self._has_err = False
        self._b1_done = False
        self._b2_done = False
        self._b2_started = False
        self._hedge_done = False
        self._outer_stopped = False
        self._in_cb = False
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    def init_primary(mut self, var s1: Self.S1):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        var st1 = MaybeUninit[Self.S1](s1^)
        var r1 = MaybeUninit[_RaceBranch1Recv[Self.S1, Self.S2, Self.R]](
            _RaceBranch1Recv[Self.S1, Self.S2, Self.R](self_ptr)
        )
        var sp1 = st1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp1 = r1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk1() {
            imm sp1, imm rp1
        } -> Self.S1.OpState[_RaceBranch1Recv[Self.S1, Self.S2, Self.R]]:
            return sp1.unsafe_take_pointee().connect(rp1.unsafe_take_pointee())

        self_ptr[]._op1.unsafe_write(init_with=_mk1)
        self_ptr[]._has_op1 = True
        st1^.unsafe_forget()
        r1^.unsafe_forget()

    @staticmethod
    def _launch_branch2(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if sp[]._b2_started or sp[]._b2_done or not sp[]._has_s2:
            return
        sp[]._b2_started = True
        sp[]._has_s2 = False
        var r2 = MaybeUninit[_RaceBranch2Recv[Self.S1, Self.S2, Self.R]](
            _RaceBranch2Recv[Self.S1, Self.S2, Self.R](sp)
        )
        var sp2 = sp[]._s2.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp2 = r2.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk2() {
            imm sp2, imm rp2
        } -> Self.S2.OpState[_RaceBranch2Recv[Self.S1, Self.S2, Self.R]]:
            return sp2.unsafe_take_pointee().connect(rp2.unsafe_take_pointee())

        sp[]._op2.unsafe_write(init_with=_mk2)
        sp[]._has_op2 = True
        r2^.unsafe_forget()
        sp[]._op2.unsafe_assume_init().start(worker)

    @staticmethod
    def _launch_hedge_timer(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var st_s = MaybeUninit[SleepSender](SleepSender(sp[]._hedge_delay))
        var st_r = MaybeUninit[_RaceHedgeRecv[Self.S1, Self.S2, Self.R]](
            _RaceHedgeRecv[Self.S1, Self.S2, Self.R](sp)
        )
        var ssp = st_s.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = st_r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk_h() {
            imm ssp, imm rp
        } -> SleepOp[_RaceHedgeRecv[Self.S1, Self.S2, Self.R]]:
            return ssp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        sp[]._hedge_op.unsafe_write(init_with=_mk_h)
        sp[]._has_hedge = True
        st_s^.unsafe_forget()
        st_r^.unsafe_forget()
        sp[]._hedge_op.unsafe_assume_init().start(worker)

    @staticmethod
    def _on_outer_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        var prev_in_cb = sp[]._in_cb
        sp[]._in_cb = True
        sp[]._outer_stopped = True
        if sp[]._outcome == 0:
            sp[]._outcome = 3
        if not sp[]._b2_started:
            sp[]._b2_done = True
        _ = sp[]._hedge_stop.request_stop(worker)
        _ = sp[]._branch_stop.request_stop(worker)
        sp[]._in_cb = prev_in_cb
        Self._try_complete(sp, worker)

    def start(mut self, mut worker: WorkerHandle):
        var sp = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        Self._start_ptr(sp, worker)

    @staticmethod
    def _start_ptr(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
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
                        sp[]._b1_done = True
                        sp[]._b2_done = True
                        sp[]._hedge_done = True
                        sp[]._has_recv = False
                        var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
                        r^.set_stopped(worker)
                        return
                    sp[]._outer_stop.arm(
                        tok^,
                        Self._on_outer_stop,
                        sp.unsafe_bitcast[NoneType](),
                    )

        sp[]._in_cb = True
        if sp[]._has_op1:
            sp[]._op1.unsafe_assume_init().start(worker)

        if sp[]._outcome == 1:
            # Primary won synchronously: skip hedge timer and backup completely!
            sp[]._hedge_done = True
            sp[]._b2_done = True
        elif sp[]._b1_done:
            # Primary finished synchronously with error or stopped.
            sp[]._hedge_done = True
            if sp[]._outer_stopped or not sp[]._has_err:
                sp[]._b2_done = True
            else:
                Self._launch_branch2(sp, worker)
        else:
            # Primary is in-flight asynchronously.
            if sp[]._hedge_delay.is_zero():
                sp[]._hedge_done = True
                Self._launch_branch2(sp, worker)
            else:
                Self._launch_hedge_timer(sp, worker)

        sp[]._in_cb = False
        comptime if conforms_to(Self.R, StopTokenProvider):
            if (
                not (sp[]._b1_done and sp[]._b2_done and sp[]._hedge_done)
                and sp[]._has_recv
                and sp[]._outer_stop.stop_possible()
            ):
                _ = sp[]._outer_stop.register(worker)
        Self._try_complete(sp, worker)

    @staticmethod
    def _try_complete(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        if (
            sp[]._in_cb
            or not sp[]._b1_done
            or not sp[]._b2_done
            or not sp[]._hedge_done
            or not sp[]._has_recv
        ):
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._outer_stop.unregister_if_registered()
        sp[]._has_recv = False
        var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
        var out_code = sp[]._outcome
        sp[]._outcome = 0
        if out_code == 1:
            if sp[]._has_err:
                sp[]._has_err = False
                sp[]._err.unsafe_ptr().unsafe_deinit_pointee()
            var v = sp[]._val.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, v^)
        elif out_code == 3 or sp[]._outer_stopped:
            if sp[]._has_err:
                sp[]._has_err = False
                sp[]._err.unsafe_ptr().unsafe_deinit_pointee()
            r^.set_stopped(worker)
        elif sp[]._has_err:
            sp[]._has_err = False
            var e = sp[]._err.unsafe_ptr().unsafe_take_pointee()
            r^.set_error(worker, e^)
        else:
            r^.set_stopped(worker)

    @staticmethod
    def _on_value1(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var v: Self.S1.Value,
        mut worker: WorkerHandle,
    ):
        var prev_in_cb = sp[]._in_cb
        sp[]._in_cb = True
        if sp[]._outcome == 0:
            sp[]._outcome = 1
            sp[]._val.unsafe_write(v^)
            if not sp[]._b2_started:
                sp[]._b2_done = True
            _ = sp[]._hedge_stop.request_stop(worker)
            _ = sp[]._branch_stop.request_stop(worker)
        else:
            _drop_if_deinitable(v^)
        sp[]._b1_done = True
        sp[]._in_cb = prev_in_cb
        Self._try_complete(sp, worker)

    @staticmethod
    def _on_value2(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var v: Self.S2.Value,
        mut worker: WorkerHandle,
    ):
        var prev_in_cb = sp[]._in_cb
        sp[]._in_cb = True
        if sp[]._outcome == 0:
            sp[]._outcome = 1
            sp[]._val.unsafe_write(rebind_var[Self.S1.Value](v^))
            _ = sp[]._branch_stop.request_stop(worker)
        else:
            _drop_if_deinitable(v^)
        sp[]._b2_done = True
        sp[]._in_cb = prev_in_cb
        Self._try_complete(sp, worker)

    @staticmethod
    def _on_error1(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var e: Self.S1.Error,
        mut worker: WorkerHandle,
    ):
        var prev_in_cb = sp[]._in_cb
        sp[]._in_cb = True
        if sp[]._outer_stopped or _is_io_stopped(e):
            if not sp[]._b2_started:
                sp[]._b2_done = True
                _ = sp[]._hedge_stop.request_stop(worker)
        elif sp[]._outcome == 0:
            if not sp[]._has_err:
                sp[]._err.unsafe_write(e^)
                sp[]._has_err = True
            if not sp[]._b2_started and sp[]._has_hedge:
                # Primary failed before hedge delay: cancel hedge timer & fire backup immediately!
                _ = sp[]._hedge_stop.request_stop(worker)
                Self._launch_branch2(sp, worker)
        sp[]._b1_done = True
        sp[]._in_cb = prev_in_cb
        Self._try_complete(sp, worker)

    @staticmethod
    def _on_error2(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var e: Self.S2.Error,
        mut worker: WorkerHandle,
    ):
        if (
            not sp[]._outer_stopped
            and not _is_io_stopped(e)
            and sp[]._outcome == 0
            and not sp[]._has_err
        ):
            sp[]._err.unsafe_write(rebind_var[Self.S1.Error](e^))
            sp[]._has_err = True
        sp[]._b2_done = True
        Self._try_complete(sp, worker)

    @staticmethod
    def _on_stopped1(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var prev_in_cb = sp[]._in_cb
        sp[]._in_cb = True
        if not sp[]._b2_started:
            sp[]._b2_done = True
            _ = sp[]._hedge_stop.request_stop(worker)
        sp[]._b1_done = True
        sp[]._in_cb = prev_in_cb
        Self._try_complete(sp, worker)

    @staticmethod
    def _on_stopped2(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        sp[]._b2_done = True
        Self._try_complete(sp, worker)

    @staticmethod
    def _on_hedge_fired(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var prev_in_cb = sp[]._in_cb
        sp[]._in_cb = True
        sp[]._hedge_done = True
        if (
            not sp[]._b2_started
            and sp[]._outcome == 0
            and not sp[]._outer_stopped
        ):
            Self._launch_branch2(sp, worker)
        sp[]._in_cb = prev_in_cb
        Self._try_complete(sp, worker)

    @staticmethod
    def _on_hedge_stopped(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        sp[]._hedge_done = True
        Self._try_complete(sp, worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._outer_stop.unregister_if_registered()
        if self._has_hedge:
            self._hedge_op^.unsafe_deinit()
        else:
            self._hedge_op^.unsafe_forget()
        if self._has_op2:
            self._op2^.unsafe_deinit()
        else:
            self._op2^.unsafe_forget()
        if self._has_op1:
            self._op1^.unsafe_deinit()
        else:
            self._op1^.unsafe_forget()
        if self._has_s2:
            self._s2.unsafe_ptr().unsafe_deinit_pointee()
        if self._outcome == 1:
            comptime if conforms_to(Self.S1.Value, Deinitable):
                self._val.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.S1.Value, Deinitable]
                ]().unsafe_deinit_pointee()
        if self._has_err:
            self._err.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._s2^.unsafe_forget()
        self._val^.unsafe_forget()
        self._err^.unsafe_forget()
        self._recv^.unsafe_forget()


struct Race[S1: Sender, S2: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S1, StopAwareSender) and conforms_to(
        S2, StopAwareSender
    ),
):
    """Zero-allocation immediate or hedged race between two same-typed senders.

    Pass `hedge_delay = Duration.zero()` (default) for an immediate race, or a
    positive `hedge_delay` (or `Race.hedged(primary^, backup^, delay)`) to
    launch `backup` only if `primary` has not finished within `hedge_delay`.
    """

    comptime Value = Self.S1.Value
    comptime Error = Self.S1.Error
    comptime OpState[R: Receiver] = RaceOp[Self.S1, Self.S2, R]

    var _s1: Self.S1
    var _s2: Self.S2
    var _hedge_delay: Duration

    @inline(.always)
    def __init__(
        out self,
        var s1: Self.S1,
        var s2: Self.S2,
        hedge_delay: Duration = Duration.zero(),
    ):
        comptime assert (
            Self.S1.Value == Self.S2.Value
        ), "Race requires S1.Value == S2.Value"
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "Race requires S1.Error == S2.Error"
        comptime assert conforms_to(Self.S1.Value, Deinitable) and conforms_to(
            Self.S2.Value, Deinitable
        ), "Race requires Deinitable branch values"
        self._s1 = s1^
        self._s2 = s2^
        self._hedge_delay = hedge_delay

    @staticmethod
    @inline(.always)
    def hedged(
        var primary: Self.S1, var backup: Self.S2, hedge_delay: Duration
    ) -> Self:
        """Creates a hedged race launching `backup` after `hedge_delay`."""
        return Self(primary^, backup^, hedge_delay)

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        comptime assert (
            Self.S1.Value == Self.S2.Value
        ), "Race requires S1.Value == S2.Value"
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "Race requires S1.Error == S2.Error"
        comptime assert conforms_to(Self.S1.Value, Deinitable) and conforms_to(
            Self.S2.Value, Deinitable
        ), "Race requires Deinitable branch values"
        op = Self.OpState[R](self._s2^, self._hedge_delay, receiver^)
        op.init_primary(self._s1^)


# ===-----------------------------------------------------------------------===#
# HedgedSelect[S1, S2] (Heterogeneous Race Directly Built on IoSelect + AfterDelay)
# ===-----------------------------------------------------------------------===#


struct HedgedSelect[S1: Sender, S2: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S1, StopAwareSender) and conforms_to(
        S2, StopAwareSender
    ),
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    """Heterogeneous hedged race built directly on `IoSelect[S1, AfterDelay[S2]]`.
    """

    comptime Value = SelectValue[
        downcast[Self.S1.Value, Deinitable],
        downcast[Self.S2.Value, Deinitable],
    ]
    comptime Error = Self.S1.Error
    comptime OpState[R: Receiver] = IoSelect[
        Self.S1, AfterDelay[Self.S2]
    ].OpState[R]

    var _primary: Self.S1
    var _backup: Self.S2
    var _hedge_delay: Duration

    @inline(.always)
    def __init__(
        out self,
        var primary: Self.S1,
        var backup: Self.S2,
        hedge_delay: Duration,
    ):
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "HedgedSelect requires S1.Error == S2.Error"
        self._primary = primary^
        self._backup = backup^
        self._hedge_delay = hedge_delay

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = IoSelect[Self.S1, AfterDelay[Self.S2]](
            self._primary^,
            AfterDelay[Self.S2](self._backup^, self._hedge_delay),
        ).connect(receiver^)


# ===-----------------------------------------------------------------------===#
# Pipeable `SenderAdaptor` Stages (`sender | stage`)
# ===-----------------------------------------------------------------------===#


struct FallbackStage[S2: Sender](SenderAdaptor):
    """Pipeable `Fallback` adaptor (`primary | fallback_to(secondary^)`)."""

    comptime OutSender[S: Sender] = Fallback[S, Self.S2]

    var _secondary: Self.S2

    @inline(.always)
    def __init__(out self, var secondary: Self.S2):
        self._secondary = secondary^

    @inline(.always)
    def apply[S: Sender](deinit self, var sender: S) -> Self.OutSender[S]:
        return Fallback[S, Self.S2](sender^, self._secondary^)


@inline(.always)
def fallback_to[S2: Sender](var secondary: S2) -> FallbackStage[S2]:
    """Creates a pipeable fallback stage (`primary | fallback_to(secondary^)`).
    """
    return FallbackStage[S2](secondary^)


struct RecoverStage[
    E: Movable & Deinitable,
    V: Movable,
    F: def(E) -> V,
](SenderAdaptor):
    """Pipeable `Recover` adaptor (`sender | recover_with(handler^)`)."""

    comptime OutSender[S: Sender] = Recover[S, Self.E, Self.V, Self.F]

    var _handler: Self.F

    @inline(.always)
    def __init__(out self, var handler: Self.F):
        self._handler = handler^

    @inline(.always)
    def apply[S: Sender](deinit self, var sender: S) -> Self.OutSender[S]:
        return Recover[S, Self.E, Self.V, Self.F](sender^, self._handler^)


@inline(.always)
def recover_with[
    E: Movable & Deinitable,
    V: Movable,
    F: def(E) -> V,
](var handler: F) -> RecoverStage[E, V, F]:
    """Creates a pipeable recovery stage (`sender | recover_with(handler^)`)."""
    return RecoverStage[E, V, F](handler^)


struct TimeoutStage(SenderAdaptor):
    """Pipeable `Timeout` adaptor (`sender | timeout_after(duration)`)."""

    comptime OutSender[S: Sender] = Timeout[S]

    var _duration: Duration

    @inline(.always)
    def __init__(out self, duration: Duration):
        self._duration = duration

    @inline(.always)
    def __init__(out self, delay_ns: UInt64):
        self._duration = Duration.ns(delay_ns)

    @inline(.always)
    def apply[S: Sender](deinit self, var sender: S) -> Self.OutSender[S]:
        return Timeout[S](sender^, self._duration)


@inline(.always)
def timeout_after(duration: Duration) -> TimeoutStage:
    """Creates a pipeable timeout stage (`sender | timeout_after(duration)`)."""
    return TimeoutStage(duration)


@inline(.always)
def timeout_after(delay_ns: UInt64) -> TimeoutStage:
    """Creates a pipeable timeout stage (`sender | timeout_after(delay_ns)`)."""
    return TimeoutStage(delay_ns)


struct AfterDelayStage(SenderAdaptor):
    """Pipeable `AfterDelay` adaptor (`sender | delay_by(delay)`)."""

    comptime OutSender[S: Sender] = AfterDelay[S]

    var _delay: Duration

    @inline(.always)
    def __init__(out self, delay: Duration):
        self._delay = delay

    @inline(.always)
    def apply[S: Sender](deinit self, var sender: S) -> Self.OutSender[S]:
        return AfterDelay[S](sender^, self._delay)


@inline(.always)
def delay_by(delay: Duration) -> AfterDelayStage:
    """Creates a pipeable delay stage (`sender | delay_by(delay)`)."""
    return AfterDelayStage(delay)


struct RaceStage[S2: Sender](SenderAdaptor):
    """Pipeable `Race` adaptor (`primary | race_with(s2^)` or `hedged_with`)."""

    comptime OutSender[S: Sender] = Race[S, Self.S2]

    var _other: Self.S2
    var _hedge_delay: Duration

    @inline(.always)
    def __init__(
        out self, var other: Self.S2, hedge_delay: Duration = Duration.zero()
    ):
        self._other = other^
        self._hedge_delay = hedge_delay

    @inline(.always)
    def apply[S: Sender](deinit self, var sender: S) -> Self.OutSender[S]:
        return Race[S, Self.S2](sender^, self._other^, self._hedge_delay)


@inline(.always)
def race_with[S2: Sender](var other: S2) -> RaceStage[S2]:
    """Creates a pipeable immediate race stage (`first | race_with(second^)`).
    """
    return RaceStage[S2](other^, Duration.zero())


@inline(.always)
def hedged_with[
    S2: Sender
](var backup: S2, hedge_delay: Duration) -> RaceStage[S2]:
    """Creates a pipeable hedged race stage (`primary | hedged_with(backup^, delay)`).
    """
    return RaceStage[S2](backup^, hedge_delay)


# ===-----------------------------------------------------------------------===#
# Layer-0 Ergonomic Builder Functions
# ===-----------------------------------------------------------------------===#


@inline(.always)
def retry_sender[
    S: Sender, F: def(Int) -> S
](var factory: F, policy: RetryPolicy = RetryPolicy()) -> Retry[S, F]:
    """Creates a Layer-0 zero-allocation `Retry` sender."""
    return Retry[S, F](factory^, policy)


@inline(.always)
def fallback_sender[
    S1: Sender, S2: Sender
](var primary: S1, var secondary: S2) -> Fallback[S1, S2]:
    """Creates a Layer-0 zero-allocation `Fallback` sender."""
    return Fallback[S1, S2](primary^, secondary^)


@inline(.always)
def recover_sender[
    S: Sender,
    E: Movable & Deinitable,
    V: Movable,
    F: def(E) -> V,
](var sender: S, var handler: F) -> Recover[S, E, V, F]:
    """Creates a Layer-0 zero-allocation `Recover` sender."""
    return Recover[S, E, V, F](sender^, handler^)


@inline(.always)
def timeout_sender[S: Sender](var sender: S, duration: Duration) -> Timeout[S]:
    """Creates a Layer-0 zero-allocation `Timeout` sender."""
    return Timeout[S](sender^, duration)


@inline(.always)
def after_delay[S: Sender](var sender: S, delay: Duration) -> AfterDelay[S]:
    """Creates a Layer-0 zero-allocation `AfterDelay` sender."""
    return AfterDelay[S](sender^, delay)


@inline(.always)
def race_sender[
    S1: Sender, S2: Sender
](var first: S1, var second: S2) -> Race[S1, S2]:
    """Creates a Layer-0 zero-allocation immediate `Race` sender."""
    return Race[S1, S2](first^, second^, Duration.zero())


@inline(.always)
def hedged_race_sender[
    S1: Sender, S2: Sender
](var primary: S1, var backup: S2, hedge_delay: Duration) -> Race[S1, S2]:
    """Creates a Layer-0 zero-allocation hedged `Race` sender."""
    return Race[S1, S2](primary^, backup^, hedge_delay)


@inline(.always)
def hedged_select_sender[
    S1: Sender, S2: Sender
](var primary: S1, var backup: S2, hedge_delay: Duration) -> IoSelect[
    S1, AfterDelay[S2]
] where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    """Creates a Layer-0 heterogeneous hedged `IoSelect` sender returning `SelectValue`.
    """
    return IoSelect[S1, AfterDelay[S2]](
        primary^, AfterDelay[S2](backup^, hedge_delay)
    )
