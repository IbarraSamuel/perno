"""Layer-1 `FiberIo` / `Io` resilience combinators (`retry`, `fallback`, `recover`, `timeout`, `race`, `hedged_race`).

Locked Decision 5 (LD-5):
  Zero ambient TLS. Every helper receives `mut io: I` (`I: Io`) and an
  explicit `StopToken` in registers, scheduling timers directly onto Perno's
  `TimingWheel` (`SimProactor` virtual clock under DST, `CalibratedClock` on
  live `DefaultProactor`) without ever blocking OS threads.
"""

from std.builtin.rebind import downcast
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
)
from perno.core.traits import Sender
from perno.core.waker import WaitNode
from perno.io.traits import Io, io_select
from perno.resilience.senders import (
    AfterDelay,
    Race,
    RetryPolicy,
    Timeout,
    _drop_if_deinitable,
)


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
# Layer-1 `retry`
# ===-----------------------------------------------------------------------===#


def retry[
    I: Io,
    V: Movable,
    F: def(mut I, Int, StopToken) raises IoError -> V,
](
    mut io: I,
    policy: RetryPolicy,
    var op: F,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Retries `op(io, attempt, stop_token)` up to `policy.max_attempts` with backoff.

    Backoff sleeps use `sleep_stoppable` on Perno's `TimingWheel` (virtual clock
    under `SimProactor` DST) and abort immediately with `IoError.STOPPED` if
    `stop_token` is triggered or `op` raises `IoError.STOPPED`.
    """
    var delay = policy.initial_delay()
    var last_err = IoError.IO
    for attempt in range(policy.max_attempts):
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return op(io, attempt, stop_token)
        except err:
            if stop_token.stop_requested() or err == IoError.STOPPED:
                raise IoError.STOPPED
            last_err = err
            if attempt + 1 < policy.max_attempts and not delay.is_zero():
                sleep_stoppable(io, delay, stop_token)
                delay = policy.next_delay(delay)
    raise last_err


def retry[
    I: Io,
    V: Movable,
    F: def(mut I, StopToken) raises IoError -> V,
](
    mut io: I,
    policy: RetryPolicy,
    var op: F,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Retries `op(io, stop_token)` up to `policy.max_attempts` with backoff."""
    var delay = policy.initial_delay()
    var last_err = IoError.IO
    for attempt in range(policy.max_attempts):
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return op(io, stop_token)
        except err:
            if stop_token.stop_requested() or err == IoError.STOPPED:
                raise IoError.STOPPED
            last_err = err
            if attempt + 1 < policy.max_attempts and not delay.is_zero():
                sleep_stoppable(io, delay, stop_token)
                delay = policy.next_delay(delay)
    raise last_err


def retry[
    I: Io,
    V: Movable,
    F: def(mut I) raises IoError -> V,
](
    mut io: I,
    policy: RetryPolicy,
    var op: F,
    stop_token: StopToken = StopToken(),
) raises IoError -> V:
    """Retries `op(io)` up to `policy.max_attempts` with backoff."""
    var delay = policy.initial_delay()
    var last_err = IoError.IO
    for attempt in range(policy.max_attempts):
        if stop_token.stop_requested():
            raise IoError.STOPPED
        try:
            return op(io)
        except err:
            if stop_token.stop_requested() or err == IoError.STOPPED:
                raise IoError.STOPPED
            last_err = err
            if attempt + 1 < policy.max_attempts and not delay.is_zero():
                sleep_stoppable(io, delay, stop_token)
                delay = policy.next_delay(delay)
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


struct _IoTimeoutGuard(Defaultable, not Movable):
    """Stack-pinned `TimingWheel` + `StopSource` guard for Layer-1 `timeout`."""

    var timer_hdr: IntrusiveOpHeader  # Offset 0 ABI overlay!
    var timer_node: TimerNode
    var child_stop: StopSource
    var outer_stop_node: StopCallbackNode
    var timed_out: Bool
    var outer_stopped: Bool
    var done: Bool
    var timer_scheduled: Bool

    def __init__(out self):
        self.timer_hdr = IntrusiveOpHeader(OpKind.TIMEOUT, Self._on_timer)
        self.timer_node = TimerNode()
        self.child_stop = StopSource()
        self.outer_stop_node = StopCallbackNode()
        self.timed_out = False
        self.outer_stopped = False
        self.done = False
        self.timer_scheduled = False

    @staticmethod
    def _on_timer(
        hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var gp = hdr_ptr.unsafe_bitcast[Self]()
        gp[].timer_hdr.state = OpStateCode.DONE
        gp[].timer_scheduled = False
        if gp[].done or gp[].outer_stopped:
            return
        gp[].timed_out = True
        _ = gp[].child_stop.request_stop(worker)

    @staticmethod
    def _on_outer_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var gp = ctx.unsafe_bitcast[Self]()
        if gp[].done:
            return
        gp[].outer_stopped = True
        if gp[].timer_scheduled:
            gp[].timer_scheduled = False
            worker.cancel_timer(
                Pointer(to=gp[].timer_node).unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
            )
        _ = gp[].child_stop.request_stop(worker)


@inline(.always)
def _disarm_timeout_guard[
    I: Io
](
    gp: MutPointer[_IoTimeoutGuard, MutUntrackedOrigin],
    mut io: I,
    stop_token: StopToken,
):
    gp[].done = True
    if gp[].timer_scheduled:
        gp[].timer_scheduled = False
        io.worker().cancel_timer(
            Pointer(to=gp[].timer_node).unsafe_origin_cast[MutUntrackedOrigin]()
        )
    if stop_token.stop_possible():
        stop_token.unregister_callback(
            Pointer(to=gp[].outer_stop_node).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
        )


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

    Schedules a stack-pinned timer (zero heap allocations, zero extra fibers)
    that triggers `deadline_token` immediately on expiration so stop-aware
    in-flight operations (`sleep_stoppable`, `accept_stoppable`, nested `retry`,
    `race`, etc.) cancel without waiting. Chains any outer `stop_token` and
    distinguishes outer cancellation (`IoError.STOPPED`) from deadline expiry
    (`IoError.TIMED_OUT`).
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED

    var guard_state = _IoTimeoutGuard()
    var gp = Pointer(to=guard_state).unsafe_origin_cast[MutUntrackedOrigin]()
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](gp)

    if stop_token.stop_possible():
        var node_ptr = Pointer(to=gp[].outer_stop_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        node_ptr[].reset(
            _IoTimeoutGuard._on_outer_stop,
            gp.unsafe_bitcast[NoneType](),
        )
        if not stop_token.register_callback(node_ptr, io.worker()):
            inlined_assembly[
                "", NoneType, constraints="r,~{memory}", has_side_effect=True
            ](gp)
            _ = guard_state
            raise IoError.STOPPED

    if not io.worker().is_standalone():
        gp[].timer_hdr.reset(OpKind.TIMEOUT, _IoTimeoutGuard._on_timer)
        gp[].timer_hdr.state = OpStateCode.SUBMITTED
        var tn_ptr = Pointer(to=gp[].timer_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        tn_ptr[].header = Optional(gp.unsafe_bitcast[IntrusiveOpHeader]())
        gp[].timer_scheduled = True
        io.worker().schedule_timer(tn_ptr, duration.as_ns())

    var child_tok = gp[].child_stop.token()
    try:
        var res = op(io, child_tok)
        _disarm_timeout_guard(gp, io, stop_token)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](gp)
        var was_outer = gp[].outer_stopped or stop_token.stop_requested()
        var was_tmo = gp[].timed_out
        _ = guard_state
        comptime if conforms_to(V, Deinitable):
            if was_outer:
                _drop_if_deinitable(res^)
                raise IoError.STOPPED
            if was_tmo:
                _drop_if_deinitable(res^)
                raise IoError.TIMED_OUT
        return res^
    except err:
        _disarm_timeout_guard(gp, io, stop_token)
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](gp)
        var was_outer = gp[].outer_stopped or stop_token.stop_requested()
        var was_tmo = gp[].timed_out
        _ = guard_state
        if was_outer:
            raise IoError.STOPPED
        if was_tmo:
            raise IoError.TIMED_OUT
        raise err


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
    if stop_token.stop_requested():
        raise IoError.STOPPED
    if stop_token.stop_possible():
        return io.async_op(
            WithStopToken(Timeout[S](sender^, duration), stop_token)
        )
    return io.async_op(Timeout[S](sender^, duration))


# ===-----------------------------------------------------------------------===#
# Layer-1 `race` & `hedged_race` (Structured Concurrency + StopToken Cancel)
# ===-----------------------------------------------------------------------===#


struct _IoRaceShared[V: Movable & Deinitable](Defaultable, not Movable):
    var winner_val: MaybeUninit[Self.V]
    var has_winner: Bool
    var first_err: IoError
    var has_err: Bool
    var outer_stopped: Bool
    var primary_stopped: Bool
    var branch_stop: StopSource
    var hedge_stop: StopSource
    var outer_stop_node: StopCallbackNode
    var done1: WaitNode
    var done2: WaitNode

    def __init__(out self):
        self.winner_val = MaybeUninit[Self.V]()
        self.has_winner = False
        self.first_err = IoError.OK
        self.has_err = False
        self.outer_stopped = False
        self.primary_stopped = False
        self.branch_stop = StopSource()
        self.hedge_stop = StopSource()
        self.outer_stop_node = StopCallbackNode()
        self.done1 = WaitNode()
        self.done2 = WaitNode()

    @staticmethod
    def _on_outer_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        sp[].outer_stopped = True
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
    var shared: MutPointer[_IoRaceShared[Self.V], MutUntrackedOrigin]
    var func: MaybeUninit[Self.F]
    var has_func: Bool
    var is_primary: Bool

    def __init__(
        out self,
        shared: MutPointer[_IoRaceShared[Self.V], MutUntrackedOrigin],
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
    io_opaque: MutOpaquePointer[MutUntrackedOrigin],
    arg: MutOpaquePointer[MutUntrackedOrigin],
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
        if not sp[].has_winner and not sp[].outer_stopped:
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
        elif not sp[].outer_stopped:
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
    var sp = Pointer(to=shared).unsafe_origin_cast[MutUntrackedOrigin]()
    var box1 = _IoRaceBranchBox[I, V, F1](sp, primary^, is_primary=True)
    var box2 = _IoRaceBranchBox[I, V, F2](sp, backup^, is_primary=False)
    var b1p = Pointer(to=box1).unsafe_origin_cast[MutUntrackedOrigin]()
    var b2p = Pointer(to=box2).unsafe_origin_cast[MutUntrackedOrigin]()
    var dn1 = Pointer(to=shared.done1).unsafe_origin_cast[MutUntrackedOrigin]()
    var dn2 = Pointer(to=shared.done2).unsafe_origin_cast[MutUntrackedOrigin]()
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
        var onode = Pointer(to=sp[].outer_stop_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        onode[].reset(
            _IoRaceShared[V]._on_outer_stop,
            sp.unsafe_bitcast[NoneType](),
        )
        if not stop_token.register_callback(onode, io.worker()):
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
            and not sp[].outer_stopped
            and not dn1[].is_done()
        ):
            try:
                sleep_stoppable(io, hedge_delay, sp[].hedge_stop.token())
            except _:
                # `hedge_stop` fired because primary finished or outer stopped.
                pass

        if (
            not sp[].has_winner
            and not sp[].outer_stopped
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
        elif sp[].outer_stopped or stop_token.stop_requested():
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
        stop_token.unregister_callback(
            Pointer(to=sp[].outer_stop_node).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
        )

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

    var was_outer = sp[].outer_stopped or stop_token.stop_requested()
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
    if stop_token.stop_requested():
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
    if stop_token.stop_requested():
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
