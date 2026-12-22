"""Layer-1 `FiberIo` / `Io` resilience combinators (`retry`, `fallback`, `recover`, `timeout`, `race`, `hedged_race`).

Locked Decision 5 (LD-5):
  Zero ambient TLS. Every helper receives `mut io: I` (`I: Io`) and an
  explicit `StopToken` in registers, scheduling timers directly onto Perno's
  `TimingWheel` (`SimProactor` virtual clock under DST, `CalibratedClock` on
  live `DefaultProactor`) without ever blocking OS threads.
"""

from std.atomic import Atomic, Ordering
from std.builtin.rebind import downcast, rebind_var
from std.memory import (
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    forget_deinit,
)
from std.sys import inlined_assembly

from perno.core.combinators import SelectValue, SleepSender, WithStopToken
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
    StopAwareSender,
    StopCallbackNode,
    StopSource,
    StopToken,
    TimeoutStopGuard,
)
from perno.core.traits import LinearCancelable, Send, Sender, Sync
from perno.core.waker import ShardWaker, WaitNode
from perno.io.traits import Io, io_select
from perno.resilience.senders import (
    AfterDelay,
    BackoffPolicy,
    CircuitBreaker,
    Race,
    RetryPolicy,
    Timeout,
    _MAX_BACKOFF_NS,
    _drop_if_deinitable,
    every_error,
)
from perno.sync.primitives import (
    AsyncSemaphore,
    SemaphoreAcquireSender,
    SemaphorePermit,
    SemaphorePermitSender,
)
from perno.sys.thread import pthread_self


# ===-----------------------------------------------------------------------===#
# Stoppable Sleep Helper
# ===-----------------------------------------------------------------------===#


def sleep_stoppable[
    I: Io
](
    mut io: I, duration: Duration, stop_token: StopToken = StopToken()
) raises IoError:
    """Sleeps for `duration` on `io`, waking immediately with `IoError.STOPPED` on stop.

    Uses `WithStopToken(SleepSender(duration), stop_token)` on the reactor's
    `TimingWheel` whenever `stop_token` is stoppable and `io` is backed by a
    wheel-enabled worker (`FiberIo`, `CoreShard`-backed `ProactorIo`), and
    falls back cleanly to `io.sleep(duration)` otherwise.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    if duration.is_zero():
        return
    if stop_token.stop_possible() and not io.worker().is_standalone():
        _ = io.async_op(WithStopToken(SleepSender(duration), stop_token))
        return
    io.sleep(duration)
    if stop_token.stop_requested():
        raise IoError.STOPPED


# ===-----------------------------------------------------------------------===#
# Layer-1 `retry` (BackoffPolicy + Optional Jitter + `should_retry` Predicate)
# ===-----------------------------------------------------------------------===#


def retry[
    I: Io,
    V: Movable,
    F: def(mut I, Int, StopToken) raises IoError -> V,
    P: BackoffPolicy = RetryPolicy,
    should_retry: def(IoError) thin -> Bool = every_error[IoError],
](
    mut io: I,
    var policy: P,
    var op: F,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Retries `op(io, attempt, stop_token)` up to `policy.attempt_limit()` with backoff.

    Accepts `RetryPolicy` (zero jitter, bit-identical fast path) or
    `JitteredRetryPolicy` (seeded `Xoshiro256StarStar`). Backoff sleeps use
    `sleep_stoppable` on Perno's `TimingWheel` (virtual clock under
    `SimProactor` DST) and abort immediately with `IoError.STOPPED` if
    `stop_token` is triggered or `op` raises `IoError.STOPPED` (never masked by
    `should_retry`).
    """
    var limit = policy.attempt_limit()
    var base_delay = policy.initial_delay()
    var last_err = IoError.IO
    for attempt in range(limit):
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return op(io, attempt, stop_token)
        except err:
            if stop_token.stop_requested() or err == IoError.STOPPED:
                raise IoError.STOPPED
            if not should_retry(err):
                raise err
            last_err = err
            if attempt + 1 < limit:
                var sleep_delay = policy.jitter(base_delay)
                base_delay = policy.next_delay(base_delay)
                if not sleep_delay.is_zero():
                    sleep_stoppable(io, sleep_delay, stop_token)
    raise last_err


def retry[
    I: Io,
    V: Movable,
    F: def(mut I, Int, StopToken) raises IoError -> V,
    Pred: def(IoError) -> Bool,
    P: BackoffPolicy = RetryPolicy,
](
    mut io: I,
    var policy: P,
    var op: F,
    var should_retry: Pred,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Retries `op(io, attempt, stop_token)` while `should_retry(err)` returns `True`.

    Never masks `IoError.STOPPED` or active `stop_token.stop_requested()`.
    """
    var limit = policy.attempt_limit()
    var base_delay = policy.initial_delay()
    var last_err = IoError.IO
    for attempt in range(limit):
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return op(io, attempt, stop_token)
        except err:
            if stop_token.stop_requested() or err == IoError.STOPPED:
                raise IoError.STOPPED
            if not should_retry(err):
                raise err
            last_err = err
            if attempt + 1 < limit:
                var sleep_delay = policy.jitter(base_delay)
                base_delay = policy.next_delay(base_delay)
                if not sleep_delay.is_zero():
                    sleep_stoppable(io, sleep_delay, stop_token)
    raise last_err


def retry[
    I: Io,
    V: Movable,
    F: def(mut I, StopToken) raises IoError -> V,
    P: BackoffPolicy = RetryPolicy,
    should_retry: def(IoError) thin -> Bool = every_error[IoError],
](
    mut io: I,
    var policy: P,
    var op: F,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Retries `op(io, stop_token)` up to `policy.attempt_limit()` with backoff.
    """
    var limit = policy.attempt_limit()
    var base_delay = policy.initial_delay()
    var last_err = IoError.IO
    for attempt in range(limit):
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return op(io, stop_token)
        except err:
            if stop_token.stop_requested() or err == IoError.STOPPED:
                raise IoError.STOPPED
            if not should_retry(err):
                raise err
            last_err = err
            if attempt + 1 < limit:
                var sleep_delay = policy.jitter(base_delay)
                base_delay = policy.next_delay(base_delay)
                if not sleep_delay.is_zero():
                    sleep_stoppable(io, sleep_delay, stop_token)
    raise last_err


def retry[
    I: Io,
    V: Movable,
    F: def(mut I, StopToken) raises IoError -> V,
    Pred: def(IoError) -> Bool,
    P: BackoffPolicy = RetryPolicy,
](
    mut io: I,
    var policy: P,
    var op: F,
    var should_retry: Pred,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Retries `op(io, stop_token)` while `should_retry(err)` returns `True`."""
    var limit = policy.attempt_limit()
    var base_delay = policy.initial_delay()
    var last_err = IoError.IO
    for attempt in range(limit):
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return op(io, stop_token)
        except err:
            if stop_token.stop_requested() or err == IoError.STOPPED:
                raise IoError.STOPPED
            if not should_retry(err):
                raise err
            last_err = err
            if attempt + 1 < limit:
                var sleep_delay = policy.jitter(base_delay)
                base_delay = policy.next_delay(base_delay)
                if not sleep_delay.is_zero():
                    sleep_stoppable(io, sleep_delay, stop_token)
    raise last_err


def retry[
    I: Io,
    V: Movable,
    F: def(mut I) raises IoError -> V,
    P: BackoffPolicy = RetryPolicy,
    should_retry: def(IoError) thin -> Bool = every_error[IoError],
](
    mut io: I,
    var policy: P,
    var op: F,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Retries `op(io)` up to `policy.attempt_limit()` with backoff."""
    var limit = policy.attempt_limit()
    var base_delay = policy.initial_delay()
    var last_err = IoError.IO
    for attempt in range(limit):
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return op(io)
        except err:
            if stop_token.stop_requested() or err == IoError.STOPPED:
                raise IoError.STOPPED
            if not should_retry(err):
                raise err
            last_err = err
            if attempt + 1 < limit:
                var sleep_delay = policy.jitter(base_delay)
                base_delay = policy.next_delay(base_delay)
                if not sleep_delay.is_zero():
                    sleep_stoppable(io, sleep_delay, stop_token)
    raise last_err


def retry[
    I: Io,
    V: Movable,
    F: def(mut I) raises IoError -> V,
    Pred: def(IoError) -> Bool,
    P: BackoffPolicy = RetryPolicy,
](
    mut io: I,
    var policy: P,
    var op: F,
    var should_retry: Pred,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Retries `op(io)` while `should_retry(err)` returns `True`."""
    var limit = policy.attempt_limit()
    var base_delay = policy.initial_delay()
    var last_err = IoError.IO
    for attempt in range(limit):
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return op(io)
        except err:
            if stop_token.stop_requested() or err == IoError.STOPPED:
                raise IoError.STOPPED
            if not should_retry(err):
                raise err
            last_err = err
            if attempt + 1 < limit:
                var sleep_delay = policy.jitter(base_delay)
                base_delay = policy.next_delay(base_delay)
                if not sleep_delay.is_zero():
                    sleep_stoppable(io, sleep_delay, stop_token)
    raise last_err


# ===-----------------------------------------------------------------------===#
# Layer-1 `fallback` (Never Masks STOPPED / Cancellation)
# ===-----------------------------------------------------------------------===#


def fallback[
    I: Io,
    V: Movable,
    F1: def(mut I, StopToken) raises IoError -> V,
    F2: def(mut I, StopToken) raises IoError -> V,
](
    mut io: I,
    var primary: F1,
    var secondary: F2,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Runs `primary(io, stop_token)`, falling back to `secondary` on non-cancel error.

    Never masks `IoError.STOPPED` or active `stop_token.stop_requested()`.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    try:
        return primary(io, stop_token)
    except err:
        if stop_token.stop_requested() or err == IoError.STOPPED:
            raise IoError.STOPPED
        return secondary(io, stop_token)


def fallback[
    I: Io,
    V: Movable,
    F1: def(mut I) raises IoError -> V,
    F2: def(mut I) raises IoError -> V,
](
    mut io: I,
    var primary: F1,
    var secondary: F2,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Runs `primary(io)`, falling back to `secondary(io)` on non-cancel error.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    try:
        return primary(io)
    except err:
        if stop_token.stop_requested() or err == IoError.STOPPED:
            raise IoError.STOPPED
        return secondary(io)


# ===-----------------------------------------------------------------------===#
# Layer-1 `recover` (Never Masks STOPPED / Cancellation)
# ===-----------------------------------------------------------------------===#


def recover[
    I: Io,
    V: Movable,
    F: def(mut I, StopToken) raises IoError -> V,
    H: def(IoError) -> V,
](
    mut io: I,
    var op: F,
    var handler: H,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Maps non-cancellation `IoError` from `op(io, stop_token)` via `handler(err)`.

    Never masks `IoError.STOPPED` or active `stop_token.stop_requested()`.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    try:
        return op(io, stop_token)
    except err:
        if stop_token.stop_requested() or err == IoError.STOPPED:
            raise IoError.STOPPED
        return handler(err)


def recover[
    I: Io,
    V: Movable,
    F: def(mut I) raises IoError -> V,
    H: def(IoError) -> V,
](
    mut io: I,
    var op: F,
    var handler: H,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Maps non-cancellation `IoError` from `op(io)` via `handler(err)`."""
    if stop_token.stop_requested():
        raise IoError.STOPPED
    try:
        return op(io)
    except err:
        if stop_token.stop_requested() or err == IoError.STOPPED:
            raise IoError.STOPPED
        return handler(err)


# ===-----------------------------------------------------------------------===#
# Layer-1 `timeout` (Zero-Alloc Stack Guard on TimingWheel + Child StopToken)
# ===-----------------------------------------------------------------------===#


def timeout[
    I: Io,
    V: Movable,
    F: def(mut I, StopToken) raises IoError -> V,
](
    mut io: I,
    duration: Duration,
    var op: F,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Runs `op(io, deadline_token)` with a `TimingWheel` deadline and real cancellation.

    Schedules a stack-pinned `TimeoutStopGuard` timer (zero heap allocations,
    zero extra fibers) that triggers `deadline_token` immediately on expiration
    so stop-aware in-flight operations cancel without waiting. Chains any outer
    `stop_token` and distinguishes outer cancellation (`IoError.STOPPED`) from
    deadline expiry (`IoError.TIMED_OUT`).
    """

    def _mk_tmo() -> IoError:
        return IoError.TIMED_OUT

    def _mk_stop() -> IoError:
        return IoError.STOPPED

    return timeout_with_error[I, V, IoError](
        io,
        duration,
        op^,
        on_timeout=_mk_tmo,
        on_stopped=_mk_stop,
        stop_token=stop_token,
    )


def timeout_with_error[
    I: Io,
    V: Movable,
    E: Movable & Deinitable,
    F: def(mut I, StopToken) raises E -> V,
    OnTmo: def() -> E,
    OnStop: def() -> E,
](
    mut io: I,
    duration: Duration,
    var op: F,
    *,
    var on_timeout: OnTmo,
    var on_stopped: OnStop,
    stop_token: StopToken = StopToken(),
) raises E -> V:
    """Generic-error Layer-1 `timeout` built on `TimeoutStopGuard`.

    Runs `op(io, deadline_token)` raising any custom error `E` (`IoError`,
    `TlsError`, `HttpError`, `WebError`, etc.) with zero heap allocations.
    Invokes `on_stopped()` on outer `StopToken` cancellation and `on_timeout()`
    on deadline expiry.
    """
    if stop_token.stop_requested():
        raise on_stopped()

    var guard_state = TimeoutStopGuard()
    if not guard_state.arm(io.worker(), duration, stop_token):
        guard_state.disarm(io.worker())
        raise on_stopped()

    var child_tok = guard_state.token()
    try:
        var res = op(io, child_tok)
        guard_state.disarm(io.worker())
        var was_outer = guard_state.was_outer_stopped()
        var was_tmo = guard_state.was_timed_out()
        _ = guard_state
        comptime if conforms_to(V, Deinitable):
            if was_outer:
                _drop_if_deinitable(res^)
                raise on_stopped()
            if was_tmo:
                _drop_if_deinitable(res^)
                raise on_timeout()
        return res^
    except err:
        guard_state.disarm(io.worker())
        var was_outer = guard_state.was_outer_stopped()
        var was_tmo = guard_state.was_timed_out()
        _ = guard_state
        if was_outer:
            raise on_stopped()
        if was_tmo:
            raise on_timeout()
        raise err^


def timeout[
    I: Io,
    V: Movable,
    E: Movable & Deinitable,
    F: def(mut I, StopToken) raises E -> V,
](
    mut io: I,
    duration: Duration,
    var op: F,
    *,
    var timeout_error: E,
    var stopped_error: E,
    stop_token: StopToken = StopToken(),
) raises E -> V:
    """Generic-error Layer-1 `timeout` raising caller-supplied `timeout_error` / `stopped_error`.
    """
    if stop_token.stop_requested():
        raise stopped_error^

    var guard_state = TimeoutStopGuard()
    if not guard_state.arm(io.worker(), duration, stop_token):
        guard_state.disarm(io.worker())
        raise stopped_error^

    var child_tok = guard_state.token()
    var res_box = MaybeUninit[V]()
    try:
        res_box.unsafe_ptr().unsafe_write(op(io, child_tok))
    except err:
        guard_state.disarm(io.worker())
        var was_outer = guard_state.was_outer_stopped()
        var was_tmo = guard_state.was_timed_out()
        _ = guard_state
        forget_deinit(res_box^)
        if was_outer:
            raise stopped_error^
        if was_tmo:
            raise timeout_error^
        raise err^

    guard_state.disarm(io.worker())
    var was_outer = guard_state.was_outer_stopped()
    var was_tmo = guard_state.was_timed_out()
    _ = guard_state
    var res = res_box.unsafe_ptr().unsafe_take_pointee()
    forget_deinit(res_box^)
    comptime if conforms_to(V, Deinitable):
        if was_outer:
            _drop_if_deinitable(res^)
            raise stopped_error^
        if was_tmo:
            _drop_if_deinitable(res^)
            raise timeout_error^
    return res^


def timeout_sender_io[
    I: Io, S: Sender
](
    mut io: I,
    duration: Duration,
    var sender: S,
    stop_token: StopToken = StopToken(),
) raises IoError -> S.Value where conforms_to(
    S.Value, Deinitable
) or conforms_to(S, StopAwareSender):
    """Awaits a Layer-0 `Sender` on `io` bounded by `Timeout` and optional `StopToken`.
    """
    comptime if conforms_to(S, Deinitable):
        if stop_token.stop_requested():
            _drop_if_deinitable(sender^)
            raise IoError.STOPPED
    elif conforms_to(S, LinearCancelable):
        if stop_token.stop_requested():
            rebind_var[downcast[S, LinearCancelable]](
                sender^
            ).release_on_cancel()
            raise IoError.STOPPED
    if stop_token.stop_possible():
        return io.async_op(
            WithStopToken(Timeout[S](sender^, duration), stop_token)
        )
    return io.async_op(Timeout[S](sender^, duration))


# ===-----------------------------------------------------------------------===#
# Layer-1 `race` & `hedged_race` (Structured Concurrency + StopToken Cancel)
# ===-----------------------------------------------------------------------===#


comptime _IO_RACE_MARSHAL_IDLE: UInt8 = 0
comptime _IO_RACE_MARSHAL_IN_FLIGHT: UInt8 = 1
comptime _IO_RACE_MARSHAL_DONE: UInt8 = 2


struct _IoRaceShared[V: Movable & Deinitable](Defaultable, not Movable):
    var stop_marshal_wait: WaitNode  # Offset 0 (`WaitNode.header` at offset 0!)
    var winner_val: MaybeUninit[Self.V]
    var has_winner: Bool
    var first_err: IoError
    var has_err: Bool
    var outer_stopped: Atomic[UInt8]
    var primary_stopped: Bool
    var branch_stop: StopSource
    var hedge_stop: StopSource
    var outer_stop_node: StopCallbackNode
    var owner_tid: UInt
    var owner_worker: WorkerHandle
    var stop_marshal_state: Atomic[UInt8]
    var done1: WaitNode
    var done2: WaitNode

    def __init__(out self):
        var dummy_now: UInt64 = 0
        self.stop_marshal_wait = WaitNode()
        self.winner_val = MaybeUninit[Self.V]()
        self.has_winner = False
        self.first_err = IoError.OK
        self.has_err = False
        self.outer_stopped = Atomic[UInt8](UInt8(0))
        self.primary_stopped = False
        self.branch_stop = StopSource()
        self.hedge_stop = StopSource()
        self.outer_stop_node = StopCallbackNode()
        self.owner_tid = 0
        self.owner_worker = WorkerHandle.standalone(Pointer(to=dummy_now))
        self.stop_marshal_state = Atomic[UInt8](_IO_RACE_MARSHAL_DONE)
        self.done1 = WaitNode()
        self.done2 = WaitNode()

    @inline(.always)
    def is_outer_stopped(self) -> Bool:
        return self.outer_stopped.load[ordering=Ordering.acquire]() != 0

    @staticmethod
    def _on_outer_stop_marshaled(
        hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        _ = res
        _ = flags
        var sp = hdr.unsafe_bitcast[Self]()
        _ = sp[].hedge_stop.request_stop(worker)
        _ = sp[].branch_stop.request_stop(worker)
        sp[].stop_marshal_state.store[ordering=Ordering.release](
            _IO_RACE_MARSHAL_DONE
        )
        sp[].stop_marshal_wait.notify_done(worker)

    @staticmethod
    def _on_outer_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].outer_stopped.store[ordering=Ordering.release](UInt8(1))
        if pthread_self() == sp[].owner_tid:
            _ = sp[].hedge_stop.request_stop(worker)
            _ = sp[].branch_stop.request_stop(worker)
            return
        if sp[].owner_worker.can_wake_remote():
            var expected = _IO_RACE_MARSHAL_IDLE
            if sp[].stop_marshal_state.compare_exchange[
                success_ordering=Ordering.acquire_release,
                failure_ordering=Ordering.acquire,
            ](expected, _IO_RACE_MARSHAL_IN_FLIGHT):
                var hdr_ptr = Pointer(
                    to=sp[].stop_marshal_wait.header
                ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                hdr_ptr[].next = None
                hdr_ptr[].state = OpStateCode.SUBMITTED
                _ = sp[].owner_worker.wake_remote(hdr_ptr)
            return
        _ = sp[].hedge_stop.request_stop(worker)
        _ = sp[].branch_stop.request_stop(worker)

    def __deinit__(deinit self):
        if self.has_winner:
            self.winner_val.unsafe_ptr().unsafe_bitcast[
                downcast[Self.V, Deinitable]
            ]().unsafe_deinit_pointee()
        self.winner_val^.unsafe_forget()


struct _IoRaceBranchBox[
    I: Io,
    V: Movable & Deinitable,
    F: def(mut I, StopToken) raises IoError -> V,
](Deinitable, not Movable):
    var shared: MutPointer[_IoRaceShared[Self.V], MutUnsafeUntrackedOrigin]
    var func: MaybeUninit[Self.F]
    var has_func: Bool
    var is_primary: Bool

    def __init__(
        out self,
        shared: MutPointer[_IoRaceShared[Self.V], MutUnsafeUntrackedOrigin],
        var func: Self.F,
        is_primary: Bool,
    ):
        self.shared = shared
        self.func = MaybeUninit[Self.F](func^)
        self.has_func = True
        self.is_primary = is_primary

    def __deinit__(deinit self):
        if self.has_func:
            self.func.unsafe_ptr().unsafe_deinit_pointee()
        self.func^.unsafe_forget()


def _io_race_branch_entry[
    I: Io,
    V: Movable & Deinitable,
    F: def(mut I, StopToken) raises IoError -> V,
](
    io_opaque: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    var bp = arg.unsafe_bitcast[_IoRaceBranchBox[I, V, F]]()
    var io_ptr = io_opaque.unsafe_bitcast[I]()
    var sp = bp[].shared
    if not bp[].has_func:
        return
    bp[].has_func = False
    var f = bp[].func.unsafe_ptr().unsafe_take_pointee()
    var tok = sp[].branch_stop.token()
    try:
        var v = f(io_ptr[], tok)
        if not sp[].has_winner and not sp[].is_outer_stopped():
            sp[].winner_val.unsafe_write(v^)
            sp[].has_winner = True
            _ = sp[].hedge_stop.request_stop(io_ptr[].worker())
            _ = sp[].branch_stop.request_stop(io_ptr[].worker())
        else:
            _drop_if_deinitable(v^)
    except err:
        if err == IoError.STOPPED:
            if (
                bp[].is_primary
                and not sp[].has_winner
                and not sp[].branch_stop.stop_requested()
            ):
                sp[].primary_stopped = True
        elif not sp[].is_outer_stopped():
            if not sp[].has_err:
                sp[].first_err = err
                sp[].has_err = True
        if bp[].is_primary:
            # Wake parent out of hedge delay immediately so backup launches
            # (or cancellation propagates) without waiting for the hedge timer.
            _ = sp[].hedge_stop.request_stop(io_ptr[].worker())


def hedged_race[
    I: Io,
    V: Movable & Deinitable,
    F1: def(mut I, StopToken) raises IoError -> V,
    F2: def(mut I, StopToken) raises IoError -> V,
](
    mut io: I,
    var primary: F1,
    var backup: F2,
    hedge_delay: Duration,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Runs `primary` and launches `backup` after `hedge_delay` (or early primary failure).

    - If `primary` succeeds before `hedge_delay`, the hedge timer is cancelled
      and `backup` is never started.
    - If `primary` fails before `hedge_delay`, the hedge timer is cancelled and
      `backup` launches immediately.
    - Once either branch produces a value, the slower branch is cancelled
      immediately via its explicit `StopToken` and joined cleanly before return.
    - Outer `stop_token` cancels both branches and the hedge timer immediately.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    if not io.supports_concurrency():
        raise IoError.CONCURRENCY_UNAVAILABLE

    var shared = _IoRaceShared[V]()
    var sp = Pointer(to=shared).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var box1 = _IoRaceBranchBox[I, V, F1](sp, primary^, is_primary=True)
    var box2 = _IoRaceBranchBox[I, V, F2](sp, backup^, is_primary=False)
    var b1p = Pointer(to=box1).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var b2p = Pointer(to=box2).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var dn1 = Pointer(to=shared.done1).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var dn2 = Pointer(to=shared.done2).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](sp)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](b1p)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](b2p)

    var outer_reg = False
    if stop_token.stop_possible():
        sp[].owner_tid = pthread_self()
        sp[].owner_worker = io.worker()
        sp[].stop_marshal_wait.reset()
        sp[].stop_marshal_wait.header.reset(
            OpKind.TASK, _IoRaceShared[V]._on_outer_stop_marshaled
        )
        sp[].stop_marshal_state.store[ordering=Ordering.release](
            _IO_RACE_MARSHAL_IDLE
        )
        var onode = Pointer(to=sp[].outer_stop_node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        onode[].reset(
            _IoRaceShared[V]._on_outer_stop,
            sp.unsafe_bitcast[NoneType](),
        )
        if not stop_token.register_callback(onode, io.worker()):
            sp[].stop_marshal_state.store[ordering=Ordering.release](
                _IO_RACE_MARSHAL_DONE
            )
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](sp)
            _ = box2
            _ = box1
            _ = shared
            raise IoError.STOPPED
        outer_reg = True

    var spawn1_ok = False
    var spawn2_ok = False
    var spawn_err = IoError.OK

    try:
        io.io_spawn_raw(
            _io_race_branch_entry[I, V, F1],
            b1p.unsafe_bitcast[NoneType](),
            dn1,
        )
        spawn1_ok = True
    except err:
        spawn_err = err

    if spawn1_ok:
        if (
            not hedge_delay.is_zero()
            and not sp[].has_winner
            and not sp[].is_outer_stopped()
            and not dn1[].is_done()
        ):
            try:
                sleep_stoppable(io, hedge_delay, sp[].hedge_stop.token())
            except _:
                # `hedge_stop` fired because primary finished or outer stopped.
                pass

        if (
            not sp[].has_winner
            and not sp[].is_outer_stopped()
            and not sp[].primary_stopped
            and not stop_token.stop_requested()
        ):
            try:
                io.io_spawn_raw(
                    _io_race_branch_entry[I, V, F2],
                    b2p.unsafe_bitcast[NoneType](),
                    dn2,
                )
                spawn2_ok = True
            except err:
                spawn_err = err
                _ = sp[].branch_stop.request_stop(io.worker())
        elif sp[].is_outer_stopped() or stop_token.stop_requested():
            _ = sp[].branch_stop.request_stop(io.worker())

    # Always join every spawned fiber before stack-pinned boxes go out of scope!
    if spawn1_ok:
        try:
            io.io_await_wait_node(dn1)
        except _:
            pass
    if spawn2_ok:
        try:
            io.io_await_wait_node(dn2)
        except _:
            pass

    if outer_reg:
        var expected = _IO_RACE_MARSHAL_IDLE
        _ = sp[].stop_marshal_state.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.acquire,
        ](expected, _IO_RACE_MARSHAL_DONE)
        stop_token.unregister_callback(
            Pointer(to=sp[].outer_stop_node).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        if (
            sp[].stop_marshal_state.load[ordering=Ordering.acquire]()
            == _IO_RACE_MARSHAL_IN_FLIGHT
        ):
            try:
                io.io_await_wait_node(
                    Pointer(to=sp[].stop_marshal_wait).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )
            except _:
                pass

    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](sp)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](b1p)
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](b2p)

    if sp[].has_winner:
        sp[].has_winner = False
        var out = sp[].winner_val.unsafe_ptr().unsafe_take_pointee()
        _ = box2
        _ = box1
        _ = shared
        return out^

    var was_outer = sp[].is_outer_stopped() or stop_token.stop_requested()
    var had_err = sp[].has_err
    var first_err = sp[].first_err
    _ = box2
    _ = box1
    _ = shared

    if was_outer:
        raise IoError.STOPPED
    if spawn_err != IoError.OK:
        raise spawn_err
    if had_err:
        raise first_err
    raise IoError.STOPPED


def race[
    I: Io,
    V: Movable & Deinitable,
    F1: def(mut I, StopToken) raises IoError -> V,
    F2: def(mut I, StopToken) raises IoError -> V,
](
    mut io: I,
    var first: F1,
    var second: F2,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Immediately races two fiber operations on `io`, cancelling the loser on first success.
    """
    return hedged_race(io, first^, second^, Duration.zero(), stop_token)


def race_senders[
    I: Io, S1: Sender, S2: Sender
](
    mut io: I,
    var first: S1,
    var second: S2,
    stop_token: StopToken = StopToken(),
) raises IoError -> S1.Value where conforms_to(
    S1.Value, Deinitable
) and conforms_to(S2.Value, Deinitable):
    """Races two same-typed Layer-0 senders on `io` with immediate `StopToken` cancellation.
    """
    comptime if conforms_to(S1, Deinitable) and conforms_to(S2, Deinitable):
        if stop_token.stop_requested():
            _drop_if_deinitable(first^)
            _drop_if_deinitable(second^)
            raise IoError.STOPPED
    if stop_token.stop_possible():
        return io.async_op(
            WithStopToken(
                Race[S1, S2](first^, second^, Duration.zero()), stop_token
            )
        )
    return io.async_op(Race[S1, S2](first^, second^, Duration.zero()))


def hedged_race_senders[
    I: Io, S1: Sender, S2: Sender
](
    mut io: I,
    var primary: S1,
    var backup: S2,
    hedge_delay: Duration,
    stop_token: StopToken = StopToken(),
) raises IoError -> S1.Value where conforms_to(
    S1.Value, Deinitable
) and conforms_to(S2.Value, Deinitable):
    """Runs a hedged race between two Layer-0 senders on `io` via `Race` + `TimingWheel`.
    """
    comptime if conforms_to(S1, Deinitable) and conforms_to(S2, Deinitable):
        if stop_token.stop_requested():
            _drop_if_deinitable(primary^)
            _drop_if_deinitable(backup^)
            raise IoError.STOPPED
    if stop_token.stop_possible():
        return io.async_op(
            WithStopToken(
                Race[S1, S2](primary^, backup^, hedge_delay), stop_token
            )
        )
    return io.async_op(Race[S1, S2](primary^, backup^, hedge_delay))


def hedged_select[
    I: Io, S1: Sender, S2: Sender
](
    mut io: I, var primary: S1, var backup: S2, hedge_delay: Duration
) raises IoError -> SelectValue[
    downcast[S1.Value, Deinitable], downcast[S2.Value, Deinitable]
] where conforms_to(
    S1.Value, Deinitable
) and conforms_to(
    S2.Value, Deinitable
):
    """Heterogeneous hedged race built directly on `io_select` + `AfterDelay`.
    """
    return io_select(io, primary^, AfterDelay[S2](backup^, hedge_delay))


# ===-----------------------------------------------------------------------===#
# Layer-1 `circuit_breaker_call` (Clock-Injected via `io.io_now_ns()`)
# ===-----------------------------------------------------------------------===#


def circuit_breaker_call[
    I: Io,
    V: Movable,
    F: def(mut I, StopToken) raises IoError -> V,
    is_failure: def(IoError) thin -> Bool = every_error[IoError],
](
    mut io: I,
    mut breaker: CircuitBreaker,
    var op: F,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Invokes `op(io, stop_token)` guarded by `breaker` using `io.io_now_ns()`.

    Raises `CircuitBreaker.OPEN_ERROR` (`IoError.AGAIN`) immediately when the
    circuit is `OPEN` (or `HALF_OPEN` probe slots are full) without invoking
    `op`. Cancellation (`IoError.STOPPED` or active `stop_token`) never trips
    the breaker and always releases any `HALF_OPEN` probe slot.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    var ticket = breaker.try_acquire_ticket(io.io_now_ns())
    if not ticket.allowed:
        raise CircuitBreaker.OPEN_ERROR
    try:
        var res = op(io, stop_token)
        breaker.record_success_ticket(ticket)
        return res^
    except err:
        if stop_token.stop_requested() or err == IoError.STOPPED:
            breaker.record_cancelled_ticket(ticket)
            raise IoError.STOPPED
        if is_failure(err):
            breaker.record_failure_ticket(ticket, io.io_now_ns())
        else:
            breaker.record_cancelled_ticket(ticket)
        raise err


def circuit_breaker_call[
    I: Io,
    V: Movable,
    F: def(mut I, StopToken) raises IoError -> V,
    Pred: def(IoError) -> Bool,
](
    mut io: I,
    mut breaker: CircuitBreaker,
    var op: F,
    var is_failure: Pred,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Invokes `op(io, stop_token)` guarded by `breaker` with a closure `is_failure` predicate.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    var ticket = breaker.try_acquire_ticket(io.io_now_ns())
    if not ticket.allowed:
        raise CircuitBreaker.OPEN_ERROR
    try:
        var res = op(io, stop_token)
        breaker.record_success_ticket(ticket)
        return res^
    except err:
        if stop_token.stop_requested() or err == IoError.STOPPED:
            breaker.record_cancelled_ticket(ticket)
            raise IoError.STOPPED
        if is_failure(err):
            breaker.record_failure_ticket(ticket, io.io_now_ns())
        else:
            breaker.record_cancelled_ticket(ticket)
        raise err


def circuit_breaker_call[
    I: Io,
    V: Movable,
    F: def(mut I) raises IoError -> V,
    is_failure: def(IoError) thin -> Bool = every_error[IoError],
](
    mut io: I,
    mut breaker: CircuitBreaker,
    var op: F,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Invokes `op(io)` guarded by `breaker` using `io.io_now_ns()`."""
    if stop_token.stop_requested():
        raise IoError.STOPPED
    var ticket = breaker.try_acquire_ticket(io.io_now_ns())
    if not ticket.allowed:
        raise CircuitBreaker.OPEN_ERROR
    try:
        var res = op(io)
        breaker.record_success_ticket(ticket)
        return res^
    except err:
        if stop_token.stop_requested() or err == IoError.STOPPED:
            breaker.record_cancelled_ticket(ticket)
            raise IoError.STOPPED
        if is_failure(err):
            breaker.record_failure_ticket(ticket, io.io_now_ns())
        else:
            breaker.record_cancelled_ticket(ticket)
        raise err


def circuit_breaker_call[
    I: Io,
    V: Movable,
    F: def(mut I) raises IoError -> V,
    Pred: def(IoError) -> Bool,
](
    mut io: I,
    mut breaker: CircuitBreaker,
    var op: F,
    var is_failure: Pred,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Invokes `op(io)` guarded by `breaker` with a closure `is_failure` predicate.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    var ticket = breaker.try_acquire_ticket(io.io_now_ns())
    if not ticket.allowed:
        raise CircuitBreaker.OPEN_ERROR
    try:
        var res = op(io)
        breaker.record_success_ticket(ticket)
        return res^
    except err:
        if stop_token.stop_requested() or err == IoError.STOPPED:
            breaker.record_cancelled_ticket(ticket)
            raise IoError.STOPPED
        if is_failure(err):
            breaker.record_failure_ticket(ticket, io.io_now_ns())
        else:
            breaker.record_cancelled_ticket(ticket)
        raise err


# ===-----------------------------------------------------------------------===#
# Rate Limiters: `TokenBucket` and `GcraRateLimiter` (Clock-Injected, Zero-Alloc)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _sat_add_u64(a: UInt64, b: UInt64) -> UInt64:
    if a > UInt64.max - b:
        return UInt64.max
    return a + b


@inline(.always)
def _sat_mul_u64(a: UInt64, b: UInt64) -> UInt64:
    if a == 0 or b == 0:
        return 0
    if a > UInt64.max // b:
        return UInt64.max
    return a * b


@fieldwise_init
struct RateLimitDecision(
    Copyable, Equatable, Movable, Send, Sync, TrivialRegisterPassable, Writable
):
    """Zero-allocation rate-limit admission decision with quota/retry metadata.

    Returned by `GcraRateLimiter.check` and `TokenBucket.check` so HTTP
    middleware can populate `RateLimit-*` / `Retry-After` headers in a single
    refill/check pass without double-refilling or inspecting private fields.
    """

    var allowed: Bool
    var limit: Int
    var remaining: Int
    var retry_after_ns: UInt64
    var reset_after_ns: UInt64

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return (
            self.allowed == other.allowed
            and self.limit == other.limit
            and self.remaining == other.remaining
            and self.retry_after_ns == other.retry_after_ns
            and self.reset_after_ns == other.reset_after_ns
        )

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "RateLimitDecision(allowed=",
            self.allowed,
            ", limit=",
            self.limit,
            ", remaining=",
            self.remaining,
            ", retry_after_ns=",
            self.retry_after_ns,
            ", reset_after_ns=",
            self.reset_after_ns,
            ")",
        )


@inline(.always)
def _ceil_wait_ns(deficit: Float64, rate_per_sec: Float64) -> UInt64:
    if deficit <= 0.0:
        return UInt64(0)
    if rate_per_sec != rate_per_sec or rate_per_sec <= 0.0:
        return _MAX_BACKOFF_NS
    var wait_ns_f = (deficit * 1_000_000_000.0) / rate_per_sec
    if wait_ns_f != wait_ns_f or wait_ns_f >= Float64(_MAX_BACKOFF_NS):
        return _MAX_BACKOFF_NS
    if wait_ns_f <= 0.0:
        return UInt64(0)
    var whole = UInt64(wait_ns_f)
    if Float64(whole) < wait_ns_f:
        whole += 1
    return whole if whole > 0 else UInt64(1)


struct TokenBucket(Copyable, Movable, Send, Sync, Writable):
    """Zero-allocation, clock-injected continuous-refill token bucket limiter.

    Supports both pure non-blocking `try_acquire(now_ns)` (driven by any clock
    including `SimProactor` virtual time) and cooperative fiber-awaitable
    `acquire(io, stop_token)` backed by `sleep_stoppable` on `TimingWheel`.
    """

    var capacity: Float64
    var refill_rate_per_sec: Float64
    var _tokens: Float64
    var _last_refill_ns: UInt64
    var _initialized: Bool

    @inline(.always)
    def __init__(
        out self,
        refill_rate_per_sec: Float64,
        capacity: Float64 = 1.0,
        start_ns: Optional[UInt64] = None,
    ):
        var cap = capacity if (capacity == capacity and capacity > 0.0) else 1.0
        var rate = refill_rate_per_sec if (
            refill_rate_per_sec == refill_rate_per_sec
            and refill_rate_per_sec >= 0.0
        ) else 0.0
        self.capacity = cap
        self.refill_rate_per_sec = rate
        self._tokens = cap
        if case .some(t0) = start_ns:
            self._last_refill_ns = t0
            self._initialized = True
        else:
            self._last_refill_ns = 0
            self._initialized = False

    @staticmethod
    @inline(.always)
    def with_initial_tokens(
        refill_rate_per_sec: Float64,
        capacity: Float64,
        initial_tokens: Float64,
        start_ns: Optional[UInt64] = None,
    ) -> Self:
        """Creates a `TokenBucket` starting with `initial_tokens` (clamped to `[0, capacity]`).
        """
        var tb = Self(refill_rate_per_sec, capacity, start_ns)
        if initial_tokens != initial_tokens or initial_tokens <= 0.0:
            tb._tokens = 0.0
        elif initial_tokens >= tb.capacity:
            tb._tokens = tb.capacity
        else:
            tb._tokens = initial_tokens
        return tb^

    @inline(.always)
    def _refill(mut self, now_ns: UInt64):
        if not self._initialized:
            self._last_refill_ns = now_ns
            self._initialized = True
            return
        if now_ns <= self._last_refill_ns:
            return
        var elapsed_ns = now_ns - self._last_refill_ns
        self._last_refill_ns = now_ns
        if (
            self.refill_rate_per_sec != self.refill_rate_per_sec
            or self.refill_rate_per_sec <= 0.0
        ):
            return
        var added = (
            Float64(elapsed_ns) * self.refill_rate_per_sec
        ) / 1_000_000_000.0
        var next_tokens = self._tokens + added
        self._tokens = (
            self.capacity if next_tokens >= self.capacity else next_tokens
        )

    @inline(.always)
    def available(mut self, now_ns: UInt64) -> Float64:
        """Refills up to `now_ns` and returns currently available tokens."""
        self._refill(now_ns)
        return self._tokens

    @inline(.always)
    def try_acquire(mut self, now_ns: UInt64, cost: Float64 = 1.0) -> Bool:
        """Attempts to consume `cost` tokens at `now_ns` without blocking."""
        if cost != cost or cost <= 0.0:
            return True
        if cost > self.capacity:
            return False
        self._refill(now_ns)
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False

    @inline(.always)
    def check(
        mut self, now_ns: UInt64, cost: Float64 = 1.0
    ) -> RateLimitDecision:
        """Single-pass refill + admission check returning full quota/retry metadata.
        """
        self._refill(now_ns)
        var lim: Int
        if self.capacity != self.capacity or self.capacity <= 0.0:
            lim = 0
        elif self.capacity >= Float64(Int.max):
            lim = Int.max
        else:
            lim = Int(self.capacity)
        var allowed: Bool
        var retry_ns: UInt64
        if cost != cost or cost <= 0.0:
            allowed = True
            retry_ns = UInt64(0)
        elif cost > self.capacity:
            allowed = False
            retry_ns = _MAX_BACKOFF_NS
        elif self._tokens >= cost:
            self._tokens -= cost
            allowed = True
            retry_ns = UInt64(0)
        else:
            allowed = False
            retry_ns = _ceil_wait_ns(
                cost - self._tokens, self.refill_rate_per_sec
            )
        var rem: Int
        if self._tokens != self._tokens or self._tokens <= 0.0:
            rem = 0
        elif self._tokens >= Float64(Int.max):
            rem = lim
        else:
            rem = Int(self._tokens)
        if rem > lim:
            rem = lim
        var reset_ns = _ceil_wait_ns(
            self.capacity - self._tokens, self.refill_rate_per_sec
        )
        return RateLimitDecision(
            allowed=allowed,
            limit=lim,
            remaining=rem,
            retry_after_ns=retry_ns,
            reset_after_ns=reset_ns,
        )

    @inline(.always)
    def wait_time(mut self, now_ns: UInt64, cost: Float64 = 1.0) -> Duration:
        """Returns the delay required at `now_ns` until `cost` tokens are available.
        """
        if cost != cost or cost <= 0.0:
            return Duration.zero()
        self._refill(now_ns)
        if self._tokens >= cost:
            return Duration.zero()
        if self.refill_rate_per_sec <= 0.0 or cost > self.capacity:
            return Duration.ns(_MAX_BACKOFF_NS)
        return Duration.ns(
            _ceil_wait_ns(cost - self._tokens, self.refill_rate_per_sec)
        )

    def acquire[
        I: Io
    ](
        mut self,
        mut io: I,
        cost: Float64 = 1.0,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        """Cooperatively waits via `sleep_stoppable` until `cost` tokens are acquired.

        Raises `IoError.STOPPED` on cancellation and `IoError.INVAL` if `cost`
        exceeds `capacity` or cannot be satisfied with `refill_rate_per_sec == 0`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if cost != cost or cost <= 0.0:
            return
        if cost > self.capacity:
            raise IoError.INVAL
        while True:
            if stop_token.stop_requested():
                raise IoError.STOPPED
            var now = io.io_now_ns()
            if self.try_acquire(now, cost):
                return
            if self.refill_rate_per_sec <= 0.0:
                raise IoError.INVAL
            var delay = self.wait_time(now, cost)
            if delay.is_zero():
                delay = Duration.ns(1)
            sleep_stoppable(io, delay, stop_token)

    @inline(.always)
    def reset(mut self, start_ns: Optional[UInt64] = None):
        """Refills the bucket to full `capacity` and resets its clock anchor."""
        self._tokens = self.capacity
        if case .some(t0) = start_ns:
            self._last_refill_ns = t0
            self._initialized = True
        else:
            self._last_refill_ns = 0
            self._initialized = False

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "TokenBucket(rate_per_sec=",
            self.refill_rate_per_sec,
            ", capacity=",
            self.capacity,
            ", tokens=",
            self._tokens,
            ")",
        )


struct GcraRateLimiter(
    Copyable, Movable, Send, Sync, TrivialRegisterPassable, Writable
):
    """Zero-allocation, exact-integer-ns GCRA (Generic Cell Rate Algorithm) limiter.

    Uses pure `UInt64` nanosecond Theoretical Arrival Time (TAT) arithmetic
    with saturating bounds (zero floating-point drift on the hot path, zero
    heap allocations, 100% deterministic under `SimProactor` virtual time).
    """

    var _emission_interval_ns: UInt64
    var _burst: Int
    var _tat_ns: UInt64

    @inline(.always)
    def __init__(out self, rate_per_sec: Float64, burst: Int = 1):
        var b = burst if burst > 0 else 1
        var interval_ns: UInt64
        if rate_per_sec != rate_per_sec or rate_per_sec <= 0.0:
            interval_ns = UInt64(1_000_000_000)
        else:
            var raw = 1_000_000_000.0 / rate_per_sec
            if raw != raw or raw >= Float64(_MAX_BACKOFF_NS):
                interval_ns = _MAX_BACKOFF_NS
            elif raw <= 1.0:
                interval_ns = 1
            else:
                interval_ns = UInt64(raw)
        self._emission_interval_ns = interval_ns
        self._burst = b
        self._tat_ns = 0

    @staticmethod
    @inline(.always)
    def from_interval(emission_interval: Duration, burst: Int = 1) -> Self:
        """Creates a `GcraRateLimiter` from an exact per-cell `emission_interval` and `burst`.
        """
        var out = Self(1.0, burst)
        var ns = emission_interval.as_ns()
        if ns == 0:
            ns = 1
        elif ns > _MAX_BACKOFF_NS:
            ns = _MAX_BACKOFF_NS
        out._emission_interval_ns = ns
        return out

    @inline(.always)
    def emission_interval(self) -> Duration:
        return Duration.ns(self._emission_interval_ns)

    @inline(.always)
    def burst(self) -> Int:
        return self._burst

    @inline(.always)
    def tat_ns(self) -> UInt64:
        return self._tat_ns

    @inline(.always)
    def try_acquire_or_wait_ns(
        mut self, now_ns: UInt64, count: Int = 1
    ) -> UInt64:
        """Admits `count` cells at `now_ns` returning `0`, or returns exact wait ns without mutating TAT.

        Returns `UInt64.max` when `count > burst` (impossible to satisfy).
        """
        if count <= 0:
            return 0
        if count > self._burst:
            return UInt64.max
        var base = self._tat_ns if self._tat_ns > now_ns else now_ns
        var ahead = base - now_ns
        var max_ahead = _sat_mul_u64(
            UInt64(self._burst - count), self._emission_interval_ns
        )
        if ahead <= max_ahead:
            self._tat_ns = _sat_add_u64(
                base, _sat_mul_u64(UInt64(count), self._emission_interval_ns)
            )
            return 0
        return ahead - max_ahead

    @inline(.always)
    def remaining(self, now_ns: UInt64) -> Int:
        """Pure query returning how many cells are immediately admissible at `now_ns`.
        """
        if self._tat_ns <= now_ns:
            return self._burst
        var ahead = self._tat_ns - now_ns
        var q = ahead // self._emission_interval_ns
        var r = ahead % self._emission_interval_ns
        var used = q + (UInt64(1) if r != 0 else UInt64(0))
        if used >= UInt64(self._burst):
            return 0
        return self._burst - Int(used)

    @inline(.always)
    def reset_after_ns(self, now_ns: UInt64) -> UInt64:
        """Pure query returning ns until full burst capacity is restored at `now_ns`.
        """
        if self._tat_ns <= now_ns:
            return UInt64(0)
        return self._tat_ns - now_ns

    @inline(.always)
    def check(mut self, now_ns: UInt64, count: Int = 1) -> RateLimitDecision:
        """Attempts to admit `count` cells at `now_ns` and returns quota/retry metadata.
        """
        var wait_ns = self.try_acquire_or_wait_ns(now_ns, count)
        var allowed = wait_ns == 0
        return RateLimitDecision(
            allowed=allowed,
            limit=self._burst,
            remaining=self.remaining(now_ns),
            retry_after_ns=UInt64(0) if allowed else wait_ns,
            reset_after_ns=self.reset_after_ns(now_ns),
        )

    @inline(.always)
    def try_acquire(mut self, now_ns: UInt64) -> Bool:
        """Attempts to acquire 1 cell at `now_ns` without blocking."""
        return self.try_acquire_or_wait_ns(now_ns, 1) == 0

    @inline(.always)
    def try_acquire_n(mut self, now_ns: UInt64, count: Int) -> Bool:
        """Attempts to acquire `count` cells at `now_ns` without blocking."""
        return self.try_acquire_or_wait_ns(now_ns, count) == 0

    @inline(.always)
    def wait_time(self, now_ns: UInt64, count: Int = 1) -> Duration:
        """Pure query returning how long to wait at `now_ns` for `count` cells (does not consume).
        """
        if count <= 0:
            return Duration.zero()
        if count > self._burst:
            return Duration.ns(_MAX_BACKOFF_NS)
        var base = self._tat_ns if self._tat_ns > now_ns else now_ns
        var ahead = base - now_ns
        var max_ahead = _sat_mul_u64(
            UInt64(self._burst - count), self._emission_interval_ns
        )
        if ahead <= max_ahead:
            return Duration.zero()
        return Duration.ns(ahead - max_ahead)

    def acquire_n[
        I: Io
    ](
        mut self,
        mut io: I,
        count: Int,
        stop_token: StopToken = StopToken(),
    ) raises IoError:
        """Cooperatively waits via `sleep_stoppable` until `count` cells are admitted.

        Raises `IoError.STOPPED` on cancellation and `IoError.INVAL` if `count > burst`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if count <= 0:
            return
        if count > self._burst:
            raise IoError.INVAL
        while True:
            if stop_token.stop_requested():
                raise IoError.STOPPED
            var wait_ns = self.try_acquire_or_wait_ns(io.io_now_ns(), count)
            if wait_ns == 0:
                return
            sleep_stoppable(io, Duration.ns(wait_ns), stop_token)

    def acquire[
        I: Io
    ](mut self, mut io: I, stop_token: StopToken = StopToken()) raises IoError:
        """Cooperatively waits via `sleep_stoppable` until 1 cell is admitted.
        """
        self.acquire_n(io, 1, stop_token)

    @inline(.always)
    def reset(mut self):
        """Resets the limiter to idle (full burst immediately available)."""
        self._tat_ns = 0

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "GcraRateLimiter(emission_interval_ns=",
            self._emission_interval_ns,
            ", burst=",
            self._burst,
            ", tat_ns=",
            self._tat_ns,
            ")",
        )


# ===-----------------------------------------------------------------------===#
# `Bulkhead` (Max Concurrent Calls over `AsyncSemaphore`, Zero-Alloc)
# ===-----------------------------------------------------------------------===#


struct Bulkhead(Deinitable, not Movable, Sync):
    """Zero-allocation concurrency bulkhead (`max_concurrent` calls) over `AsyncSemaphore`.

    Caps in-flight execution to at most `max_concurrent` concurrent calls:
    - `call(io, op, stop_token)` waits cooperatively in FIFO order via
      `AsyncSemaphore` (zero heap allocations, `StopToken`-cancellable) and
      always releases the permit via RAII `SemaphorePermit` on both normal
      return and raised error.
    - `try_call(io, op, stop_token)` rejects immediately with `Bulkhead.FULL_ERROR`
      (`IoError.AGAIN`) when all slots are busy.
    - `acquire(io, stop_token)` / `try_acquire()` return an RAII `SemaphorePermit`.
    - `acquire_sender()` exposes the Layer-0 `SemaphorePermitSender` directly.
    """

    comptime FULL_ERROR: IoError = IoError.AGAIN

    var _max_concurrent: Int
    var _sem: AsyncSemaphore

    @inline(.always)
    def __init__(out self, max_concurrent: Int):
        var cap = max_concurrent if max_concurrent > 0 else 1
        self._max_concurrent = cap
        self._sem = AsyncSemaphore(cap)

    @inline(.always)
    def max_concurrent(self) -> Int:
        """Returns the configured maximum concurrency limit (`>= 1`)."""
        return self._max_concurrent

    @inline(.always)
    def available(self) -> Int:
        """Returns currently available concurrency slots."""
        return self._sem.permits()

    @inline(.always)
    def in_flight(self) -> Int:
        """Returns the approximate number of currently occupied slots."""
        var avail = self._sem.permits()
        if avail >= self._max_concurrent:
            return 0
        return self._max_concurrent - avail

    @inline(.always)
    def waiter_count(mut self) -> Int:
        """Returns the number of queued callers waiting for a slot."""
        return self._sem.waiter_count()

    @inline(.always)
    def is_closed(self) -> Bool:
        """Returns `True` if `close()` has been called."""
        return self._sem.is_closed()

    @inline(.always)
    def close(mut self):
        """Closes the bulkhead, failing pending and future acquires with `IoError.CANCELED`.
        """
        self._sem.close()

    @inline(.always)
    def try_acquire(mut self, n: Int = 1) -> Optional[SemaphorePermit]:
        """Non-blocking acquisition returning an RAII `SemaphorePermit` if available.
        """
        return self._sem.try_acquire_permit(n)

    @inline(.always)
    def acquire_sender(
        mut self, n: Int = 1, var waker: Optional[ShardWaker] = None
    ) -> SemaphorePermitSender:
        """Returns a Layer-0 P2300 `Sender` yielding an RAII `SemaphorePermit`.
        """
        return self._sem.acquire_permit(n, waker^)

    @inline(.always)
    def acquire_raw_sender(
        mut self, n: Int = 1, var waker: Optional[ShardWaker] = None
    ) -> SemaphoreAcquireSender:
        """Returns a Layer-0 P2300 `Sender` acquiring `n` raw permits (`release(n)` manually).
        """
        return self._sem.acquire(n, waker^)

    @inline(.always)
    def release(mut self, n: Int = 1):
        """Releases `n` permits manually (paired with `acquire_raw_sender`)."""
        self._sem.release(n)

    def acquire[
        I: Io
    ](
        mut self,
        mut io: I,
        stop_token: StopToken = StopToken(),
        var waker: Optional[ShardWaker] = None,
    ) raises IoError -> SemaphorePermit:
        """Cooperatively acquires 1 bulkhead slot as an RAII `SemaphorePermit`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if self._sem.is_closed():
            raise IoError.CANCELED
        var fast = self._sem.try_acquire_permit(1)
        if fast:
            return fast.unsafe_take()
        if stop_token.stop_possible():
            return io.async_op(
                WithStopToken(self._sem.acquire_permit(1, waker^), stop_token)
            )
        return io.async_op(self._sem.acquire_permit(1, waker^))

    def call[
        I: Io,
        V: Movable,
        F: def(mut I, StopToken) raises IoError -> V,
    ](
        mut self,
        mut io: I,
        var op: F,
        stop_token: StopToken = StopToken(),
        var waker: Optional[ShardWaker] = None,
    ) raises IoError -> V:
        """Acquires a bulkhead slot, invokes `op(io, stop_token)`, and releases on exit.
        """
        var permit = self.acquire(io, stop_token, waker^)
        try:
            var res = op(io, stop_token)
            permit^.release()
            return res^
        except err:
            permit^.release()
            raise err

    def call[
        I: Io,
        V: Movable,
        F: def(mut I) raises IoError -> V,
    ](
        mut self,
        mut io: I,
        var op: F,
        stop_token: StopToken = StopToken(),
        var waker: Optional[ShardWaker] = None,
    ) raises IoError -> V:
        """Acquires a bulkhead slot, invokes `op(io)`, and releases on exit."""
        var permit = self.acquire(io, stop_token, waker^)
        try:
            var res = op(io)
            permit^.release()
            return res^
        except err:
            permit^.release()
            raise err

    def try_call[
        I: Io,
        V: Movable,
        F: def(mut I, StopToken) raises IoError -> V,
    ](
        mut self,
        mut io: I,
        var op: F,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> V:
        """Runs `op(io, stop_token)` immediately if a slot is free, else raises `Bulkhead.FULL_ERROR`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if self._sem.is_closed():
            raise IoError.CANCELED
        var opt = self._sem.try_acquire_permit(1)
        if not opt:
            raise Self.FULL_ERROR
        var permit = opt.unsafe_take()
        try:
            var res = op(io, stop_token)
            permit^.release()
            return res^
        except err:
            permit^.release()
            raise err

    def try_call[
        I: Io,
        V: Movable,
        F: def(mut I) raises IoError -> V,
    ](
        mut self,
        mut io: I,
        var op: F,
        stop_token: StopToken = StopToken(),
    ) raises IoError -> V:
        """Runs `op(io)` immediately if a slot is free, else raises `Bulkhead.FULL_ERROR`.
        """
        if stop_token.stop_requested():
            raise IoError.STOPPED
        if self._sem.is_closed():
            raise IoError.CANCELED
        var opt = self._sem.try_acquire_permit(1)
        if not opt:
            raise Self.FULL_ERROR
        var permit = opt.unsafe_take()
        try:
            var res = op(io)
            permit^.release()
            return res^
        except err:
            permit^.release()
            raise err
