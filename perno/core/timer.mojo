"""Intrusive `TimerNode` and drift-free periodic `Interval` timer (`MissedTickBehavior`).

`Interval` tracks an **absolute** schedule (`next_deadline_ns += period_ns`)
against `WorkerHandle.now_ns()`, so the `TimingWheel`'s `TICK_NS` round-up
never accumulates drift across ticks (each tick fires at most one wheel tick
late, and the next deadline is still computed from the original schedule).

Works identically on live proactors (`CalibratedClock`) and under
`SimProactor` virtual time (DST-deterministic), with zero heap allocations:

```mojo
var iv = Interval(Duration.ms(100))
while True:
    var deadline = io.async_op(iv.tick() | with_stop_token(tok))
    sweep_idle_connections()
```
"""

from std.builtin.rebind import downcast
from std.memory import MaybeUninit, MutOpaquePointer, MutPointer, Pointer

from perno.core.combinators import ComposableSender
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
    StopMarshalSlot,
    StopTokenProvider,
)
from perno.core.trampoline import run_or_defer
from perno.core.traits import OperationState, Receiver


enum MissedTickBehavior(Equatable, TrivialRegisterPassable, Writable):
    """Policy applied when a tick is observed a full period (or more) late.

    - `BURST` (`Burst`): fire all missed ticks back-to-back to catch up to the
      original schedule (`next = deadline + period`).
    - `DELAY` (`Delay`): restart the schedule from the late observation
      (`next = now + period`).
    - `SKIP` (`Skip`): drop missed ticks and fire on the next deadline still
      aligned with the original schedule.
    """

    case BURST
    case DELAY
    case SKIP

    comptime Burst = Self.BURST
    comptime Delay = Self.DELAY
    comptime Skip = Self.SKIP

    def write_to(self, mut writer: Some[Writer]):
        if self == Self.BURST:
            writer.write("MissedTickBehavior.BURST")
        elif self == Self.DELAY:
            writer.write("MissedTickBehavior.DELAY")
        else:
            writer.write("MissedTickBehavior.SKIP")


struct Interval(Copyable, Movable):
    """Zero-allocation, drift-free periodic timer (`tick()` sender).

    The first tick completes immediately (at the first `tick()` start, or at
    `start_ns` when constructed via `Interval.starting_at`). Subsequent ticks
    complete at `first + k * period` subject to `MissedTickBehavior`.

    The `Interval` must outlive any in-flight `tick()` operation (the sender
    holds a pinned pointer to it, mirroring other zero-allocation Layer-0 ops).
    """

    var period_ns: UInt64
    """Tick period in nanoseconds (clamped to `>= 1`)."""
    var next_deadline_ns: UInt64
    """Absolute deadline (worker clock) of the next tick."""
    var behavior: MissedTickBehavior
    """Policy applied when ticks are missed."""
    var ticks: UInt64
    """Number of ticks completed so far."""
    var _started: Bool

    @inline(.always)
    def __init__(
        out self,
        period: Duration,
        behavior: MissedTickBehavior = MissedTickBehavior.BURST,
    ):
        self.period_ns = period.as_ns() if period.as_ns() > 0 else UInt64(1)
        self.next_deadline_ns = 0
        self.behavior = behavior
        self.ticks = 0
        self._started = False

    @staticmethod
    @inline(.always)
    def every(
        period: Duration,
        behavior: MissedTickBehavior = MissedTickBehavior.BURST,
    ) -> Self:
        """Creates an interval firing every `period`."""
        return Self(period, behavior)

    @staticmethod
    @inline(.always)
    def starting_at(
        start_ns: UInt64,
        period: Duration,
        behavior: MissedTickBehavior = MissedTickBehavior.BURST,
    ) -> Self:
        """Creates an interval whose first tick is due at absolute `start_ns`.
        """
        var iv = Self(period, behavior)
        iv.next_deadline_ns = start_ns
        iv._started = True
        return iv^

    @inline(.always)
    def period(self) -> Duration:
        return Duration(self.period_ns)

    @inline(.always)
    def reset(mut self, now_ns: UInt64):
        """Restarts the schedule so the next tick is due at `now_ns + period`.
        """
        self.next_deadline_ns = now_ns + self.period_ns
        self._started = True

    @inline(.always)
    def reset_immediately(mut self):
        """Resets so the next `tick()` fires immediately and anchors the schedule.
        """
        self.next_deadline_ns = 0
        self._started = False

    @inline(.always)
    def delay_until_next_ns(mut self, now_ns: UInt64) -> UInt64:
        """Returns ns until the next tick is due (`0` if already due)."""
        if not self._started:
            self._started = True
            self.next_deadline_ns = now_ns
        if now_ns >= self.next_deadline_ns:
            return 0
        return self.next_deadline_ns - now_ns

    @inline(.always)
    def on_tick(mut self, now_ns: UInt64) -> UInt64:
        """Consumes the due tick observed at `now_ns`; returns its scheduled deadline.

        Advances `next_deadline_ns` from the absolute schedule (never from
        `now_ns`) unless the tick is a full period late and the policy is
        `DELAY` or `SKIP`.
        """
        var deadline = self.next_deadline_ns
        var p = self.period_ns
        self.ticks += 1
        var late = now_ns - deadline if now_ns > deadline else UInt64(0)
        if late < p or self.behavior == MissedTickBehavior.BURST:
            self.next_deadline_ns = deadline + p
        elif self.behavior == MissedTickBehavior.DELAY:
            self.next_deadline_ns = now_ns + p
        else:
            self.next_deadline_ns = deadline + p * (late // p + 1)
        return deadline

    @inline(.always)
    def tick(mut self) -> IntervalTickSender[origin_of(self)]:
        """Returns a zero-allocation, origin-tracked sender completing with the tick's deadline (ns).
        """
        return IntervalTickSender[origin_of(self)](Pointer(to=self))


struct IntervalTickOp[origin: MutOrigin, R: Receiver](
    not Movable, OperationState
):
    """Pinned zero-allocation `Interval.tick()` operation state (stop-token aware).
    """

    var _header: IntrusiveOpHeader
    var _recv: MaybeUninit[Self.R]
    var _timer: TimerNode
    var _iv: Pointer[Interval, Self.origin]
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _stop_marshal: StopMarshalSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _done: Bool

    @inline(.always)
    def __init__(
        out self,
        iv: Pointer[Interval, Self.origin],
        var recv: Self.R,
    ):
        self._header = IntrusiveOpHeader(OpKind.TIMEOUT, Self._on_timer)
        self._recv = MaybeUninit[Self.R](recv^)
        self._timer = TimerNode()
        self._iv = iv
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._stop_marshal = StopMarshalSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._done = False

    @staticmethod
    @inline(.always)
    def _complete(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        var deadline = sp[]._iv[].on_tick(worker.now_ns())
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, deadline)

    @staticmethod
    def _on_immediate(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        _ = res
        _ = flags
        var sp = op.unsafe_bitcast[Self]()
        if sp[]._done:
            return
        sp[]._done = True
        sp[]._header.state = OpStateCode.DONE
        Self._complete(sp, worker)

    @staticmethod
    def _on_timer(
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        if sp[]._done:
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            if not sp[]._stop_marshal.claim_complete_on_owner():
                sp[]._header.state = OpStateCode.DONE
                return
        sp[]._done = True
        sp[]._header.state = OpStateCode.DONE
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        Self._complete(sp, worker)

    @staticmethod
    def _complete_stopped_on_owner(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        if sp[]._done:
            return
        sp[]._done = True
        sp[]._header.state = OpStateCode.DONE
        worker.cancel_timer(
            Pointer(to=sp[]._timer).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_stopped(worker)

    @staticmethod
    def _on_stop_marshaled(
        owner: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = owner.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        Self._complete_stopped_on_owner(sp, worker)

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if not sp[]._stop_marshal.is_on_owner_thread():
                _ = sp[]._stop_marshal.try_marshal_from_foreign()
                return
            _ = sp[]._stop_marshal.claim_complete_on_owner()
        Self._complete_stopped_on_owner(sp, worker)

    @inline(.always)
    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._has_recv:
                var tok = (
                    self_ptr[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self_ptr[]._done = True
                        self_ptr[]._header.state = OpStateCode.DONE
                        self_ptr[]._has_recv = False
                        var r = (
                            self_ptr[]._recv.unsafe_ptr().unsafe_take_pointee()
                        )
                        r^.set_stopped(worker)
                        return
                    self_ptr[]._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        var delay = self_ptr[]._iv[].delay_until_next_ns(worker.now_ns())
        if delay == 0:
            # Tick already due (first tick or catching up): complete through
            # `run_or_defer` (`INLINE_DEPTH_LIMIT` trampoline) so zero-delay
            # burst loops defer instead of overflowing the stack.
            self_ptr[]._header.reset(OpKind.TIMEOUT, Self._on_immediate)
            self_ptr[]._header.state = OpStateCode.SUBMITTED
            var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
            run_or_defer(worker, hdr_ptr, Int32(0), UInt32(0))
            return
        self_ptr[]._header.reset(OpKind.TIMEOUT, Self._on_timer)
        self_ptr[]._header.state = OpStateCode.SUBMITTED
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        var t_ptr = Pointer(to=self_ptr[]._timer).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        t_ptr[].header = Optional(hdr_ptr)
        worker.schedule_timer(t_ptr, delay)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if not self_ptr[]._done and self_ptr[]._stop_slot.stop_possible():
                self_ptr[]._stop_marshal.arm(
                    worker,
                    self_ptr.unsafe_bitcast[NoneType](),
                    Self._on_stop_marshaled,
                )
                _ = self_ptr[]._stop_slot.register(worker)

    @inline(.always)
    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct IntervalTickSender[origin: MutOrigin](
    ComposableSender, Deinitable, StopAwareSender
):
    """Zero-allocation sender completing with the tick's scheduled deadline (ns).
    """

    comptime Value = UInt64
    comptime Error = IoError
    comptime OpState[R: Receiver] = IntervalTickOp[Self.origin, R]

    var _iv: Pointer[Interval, Self.origin]

    @inline(.always)
    def __init__(out self, iv: Pointer[Interval, Self.origin]):
        self._iv = iv

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._iv, receiver^)
