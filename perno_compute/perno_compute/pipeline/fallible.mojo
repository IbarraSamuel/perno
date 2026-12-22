"""Fallible & `StopToken`-cancellable compute pipelines (`4.1`) and unified async I/O + compute bridge (`4.2`).

Provides:
  - **4.1 Fallible & Cancellable Compute Pipelines**:
    - `TryStage` & `ComposableTryStage` (`|` -> `TrySequence`, `&` -> `TryParallel`)
      with zero-cost compile-time cancellation gating via `Exec.IS_CANCELLABLE`
      (100% DCE on default `InlineExecutor` / `HeartbeatExecutor`!).
    - `TryFn` (`try_stage(f)`), `TryLiftStage` (`as_try(s)`), `TryMapStage`
      (`try_map_stage(f, min_chunk=64)`), `TryReduce` (`try_reduce_stage`),
      `TryMapReduce` (`try_map_reduce_stage`), `rt_try_run`, `run_cancellable`.
  - **4.2 Unified Async I/O + Parallel Compute Bridge**:
    - `ComputeStageSender` / `pipeline_sender(stage^, arg^, shard)`: Layer-0
      zero-alloc `ComposableSender` + `StopAwareSender` executing a `Stage` on
      Perno's Heartbeat compute pool via `AsyncComputePureSender` and resuming
      on the caller's home `CoreShard` via `ShardWaker`.
    - `ComputeStageAdaptor` / `on_compute(stage^, shard)`: `SenderAdaptor`
      enabling direct `io_sender | on_compute(stage^, shard) | then(...)`
      composition with zero heap allocations.
    - `TryComputeStageSender` / `try_pipeline_sender(try_stage^, arg^, shard)`:
      Layer-0 `ComposableSender` + `StopAwareSender` for fallible `TryStage`s
      with `StopToken` cancellation.
"""

from std.atomic import Atomic, Ordering
from std.builtin.rebind import downcast, rebind_var
from std.collections import List
from std.memory import (
    ImmOpaquePointer,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
)
from std.reflection import reflect

from perno.core.combinators import (
    ComposableSender,
    PinnedSlot,
    SenderAdaptor,
)
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.stop import (
    StopAwareSender,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver, Sender
from perno.core.waker import ShardWaker
from perno.proactor.traits import Proactor
from perno.sched.heartbeat import ComputeCtx
from perno.sched.runtime import Runtime
from perno.sched.worker import CoreShard

from perno_compute.pipeline._util import _pin_keep_alive
from perno_compute.pipeline.executors import (
    CancellableExecutor,
    HeartbeatExecutor,
    InlineExecutor,
    PipelineExecutor,
    cancellable,
)
from perno_compute.pipeline.stages import Stage


# ===-----------------------------------------------------------------------===#
# 4.1 Fallible (`TryStage`) & `StopToken`-Cancellable Compute Pipelines
# ===-----------------------------------------------------------------------===#


trait TryStage(Deinitable, Movable):
    """Fallible compute pipeline stage supporting typed raises and cooperative `StopToken` cancellation.

    Under default executors (`Exec.IS_CANCELLABLE == False`), all cancellation
    checks are 100% dead-code eliminated at compile time.
    """

    comptime I: AnyType
    comptime O: Movable & Deinitable
    comptime E: Movable & Deinitable = IoError

    def __call__(self, arg: Self.I) raises Self.E -> Self.O:
        ...

    @inline(.always)
    def try_run_with[
        Exec: PipelineExecutor
    ](self, mut exec: Exec, arg: Self.I) raises Self.E -> Self.O:
        comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
            if exec.is_cancelled():
                raise rebind_var[Self.E](IoError.STOPPED)
        comptime if Exec.IS_TRACING:
            var t0 = exec.on_stage_start(reflect[Self].name())
            var res = self(arg)
            exec.on_stage_end(reflect[Self].name(), t0)
            return res^
        else:
            return self(arg)

    @inline(.always)
    def try_run_inline(self, arg: Self.I) raises Self.E -> Self.O:
        var exec = InlineExecutor()
        return self.try_run_with(exec, arg)

    @inline(.always)
    def try_run(self, mut ctx: ComputeCtx, arg: Self.I) raises Self.E -> Self.O:
        var exec = HeartbeatExecutor(ctx)
        return self.try_run_with(exec, arg)

    @inline(.always)
    def try_run_cancellable(
        self, mut ctx: ComputeCtx, arg: Self.I, stop_token: StopToken
    ) raises Self.E -> Self.O:
        var exec = cancellable(HeartbeatExecutor(ctx), stop_token)
        return self.try_run_with(exec, arg)


trait ComposableTryStage(TryStage):
    """Mixin trait providing `|` (`TrySequence`) and `&` (`TryParallel`) on fallible stages.
    """

    @inline(.always)
    def __or__[
        _Next: TryStage
    ](deinit self, var other: _Next) -> TrySequence[Self, _Next]:
        comptime assert Self.O == _Next.I, (
            "TryPipeline `|` type mismatch: "
            + reflect[Self].name()
            + " outputs "
            + reflect[Self.O].name()
            + ", but "
            + reflect[_Next].name()
            + " expects "
            + reflect[_Next.I].name()
        )
        comptime assert Self.E == _Next.E, (
            "TryPipeline `|` error type mismatch between "
            + reflect[Self].name()
            + " ("
            + reflect[Self.E].name()
            + ") and "
            + reflect[_Next].name()
            + " ("
            + reflect[_Next.E].name()
            + ")"
        )
        return TrySequence[Self, _Next](self^, other^)

    @inline(.always)
    def __and__[
        _Other: TryStage
    ](deinit self, var other: _Other) -> TryParallel[Self, _Other]:
        comptime assert Self.I == _Other.I, (
            "TryPipeline `&` input mismatch: "
            + reflect[Self].name()
            + " takes "
            + reflect[Self.I].name()
            + ", while "
            + reflect[_Other].name()
            + " takes "
            + reflect[_Other.I].name()
        )
        comptime assert Self.E == _Other.E, (
            "TryPipeline `&` error mismatch between "
            + reflect[Self].name()
            + " ("
            + reflect[Self.E].name()
            + ") and "
            + reflect[_Other].name()
            + " ("
            + reflect[_Other.E].name()
            + ")"
        )
        return TryParallel[Self, _Other](self^, other^)


struct TryFn[
    In: AnyType,
    Out: Movable & Deinitable,
    Err: Movable & Deinitable,
    F: def(In) raises Err -> Out,
](ComposableTryStage):
    """Lifts any raising function/closure into a `ComposableTryStage`."""

    comptime I = Self.In
    comptime O = Self.Out
    comptime E = Self.Err

    var func: Self.F

    @inline(.always)
    def __init__(out self, var func: Self.F):
        self.func = func^

    @inline(.always)
    def __call__(self, arg: Self.I) raises Self.E -> Self.O:
        return self.func(arg)


@inline(.always)
def try_stage[
    In: AnyType,
    Out: Movable & Deinitable,
    Err: Movable & Deinitable,
    F: def(In) raises Err -> Out,
](var func: F) -> TryFn[In, Out, Err, F]:
    """Lifts a raising function or closure into a fallible `ComposableTryStage`.
    """
    return TryFn[In, Out, Err, F](func^)


struct TryLiftStage[S: Stage & Movable & Deinitable](ComposableTryStage):
    """Zero-overhead adapter lifting any infallible `Stage` into a `ComposableTryStage`.
    """

    comptime I = Self.S.I
    comptime O = Self.S.O
    comptime E = IoError

    var inner: Self.S

    @inline(.always)
    def __init__(out self, var inner: Self.S):
        self.inner = inner^

    @inline(.always)
    def __call__(self, arg: Self.I) raises IoError -> Self.O:
        return self.inner(arg)

    @inline(.always)
    def try_run_with[
        Exec: PipelineExecutor
    ](self, mut exec: Exec, arg: Self.I) raises IoError -> Self.O:
        comptime if Exec.IS_CANCELLABLE:
            if exec.is_cancelled():
                raise IoError.STOPPED
        return self.inner.run_with(exec, arg)


@inline(.always)
def as_try[S: Stage & Movable & Deinitable](var s: S) -> TryLiftStage[S]:
    """Lifts an infallible `Stage` into a cancellable `ComposableTryStage`."""
    return TryLiftStage[S](s^)


struct TrySequence[S1: TryStage, S2: TryStage](ComposableTryStage):
    """Sequential fallible pipeline composition (`s1 | s2`)."""

    comptime I = Self.S1.I
    comptime O = Self.S2.O
    comptime E = Self.S1.E

    var first: Self.S1
    var second: Self.S2

    @inline(.always)
    def __init__(out self, var first: Self.S1, var second: Self.S2):
        comptime assert Self.S1.O == Self.S2.I, (
            "TrySequence type mismatch: "
            + reflect[Self.S1].name()
            + " outputs "
            + reflect[Self.S1.O].name()
            + ", but "
            + reflect[Self.S2].name()
            + " expects "
            + reflect[Self.S2.I].name()
        )
        comptime assert Self.S1.E == Self.S2.E, (
            "TrySequence error mismatch between "
            + reflect[Self.S1].name()
            + " and "
            + reflect[Self.S2].name()
        )
        self.first = first^
        self.second = second^

    @inline(.always)
    def __call__(self, arg: Self.I) raises Self.E -> Self.O:
        var mid = self.first(arg)
        try:
            return self.second(rebind[Self.S2.I](mid))
        except err:
            raise rebind_var[Self.E](err^)

    @inline(.always)
    def try_run_with[
        Exec: PipelineExecutor
    ](self, mut exec: Exec, arg: Self.I) raises Self.E -> Self.O:
        comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
            if exec.is_cancelled():
                raise rebind_var[Self.E](IoError.STOPPED)
        var mid = self.first.try_run_with(exec, arg)
        comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
            if exec.is_cancelled():
                raise rebind_var[Self.E](IoError.STOPPED)
        try:
            return self.second.try_run_with(exec, rebind[Self.S2.I](mid))
        except err:
            raise rebind_var[Self.E](err^)


struct _TryParallelCtx[S1: TryStage, S2: TryStage, Exec: PipelineExecutor](
    not Movable
):
    var s1: Pointer[Self.S1, ImmUnsafeUntrackedOrigin]
    var s2: Pointer[Self.S2, ImmUnsafeUntrackedOrigin]
    var arg: Pointer[Self.S1.I, ImmUnsafeUntrackedOrigin]
    var out1: MaybeUninit[Self.S1.O]
    var out2: MaybeUninit[Self.S2.O]
    var has1: Bool
    var has2: Bool
    var err1: MaybeUninit[Self.S1.E]
    var err2: MaybeUninit[Self.S2.E]
    var has_err1: Bool
    var has_err2: Bool
    var failed: Atomic[UInt8]
    var stop_token: StopToken

    def __init__(
        out self,
        s1: Pointer[Self.S1, ImmUnsafeUntrackedOrigin],
        s2: Pointer[Self.S2, ImmUnsafeUntrackedOrigin],
        arg: Pointer[Self.S1.I, ImmUnsafeUntrackedOrigin],
        stop_token: StopToken,
    ):
        self.s1 = s1
        self.s2 = s2
        self.arg = arg
        self.out1 = MaybeUninit[Self.S1.O]()
        self.out2 = MaybeUninit[Self.S2.O]()
        self.has1 = False
        self.has2 = False
        self.err1 = MaybeUninit[Self.S1.E]()
        self.err2 = MaybeUninit[Self.S2.E]()
        self.has_err1 = False
        self.has_err2 = False
        self.failed = Atomic[UInt8](0)
        self.stop_token = stop_token.copy()

    def __deinit__(deinit self):
        if self.has1:
            self.out1.unsafe_ptr().unsafe_deinit_pointee()
        if self.has2:
            self.out2.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_err1:
            self.err1.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_err2:
            self.err2.unsafe_ptr().unsafe_deinit_pointee()
        self.out1^.unsafe_forget()
        self.out2^.unsafe_forget()
        self.err1^.unsafe_forget()
        self.err2^.unsafe_forget()


def _try_parallel_branch[
    S1: TryStage, S2: TryStage, Exec: PipelineExecutor
](
    branch_idx: Int,
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut ctx: ComputeCtx,
) raises:
    var p = raw_ctx.unsafe_bitcast[_TryParallelCtx[S1, S2, Exec]]()
    if branch_idx == 0:
        try:
            comptime if Exec.IS_CANCELLABLE:
                var be = cancellable(HeartbeatExecutor(ctx), p[].stop_token)
                p[].out1.unsafe_write(p[].s1[].try_run_with(be, p[].arg[]))
            else:
                var be = HeartbeatExecutor(ctx)
                p[].out1.unsafe_write(p[].s1[].try_run_with(be, p[].arg[]))
            p[].has1 = True
        except e:
            p[].err1.unsafe_write(e^)
            p[].has_err1 = True
            p[].failed.store[ordering=Ordering.release](UInt8(1))
    else:
        try:
            comptime if Exec.IS_CANCELLABLE:
                var be = cancellable(HeartbeatExecutor(ctx), p[].stop_token)
                p[].out2.unsafe_write(
                    p[].s2[].try_run_with(be, rebind[S2.I](p[].arg[]))
                )
            else:
                var be = HeartbeatExecutor(ctx)
                p[].out2.unsafe_write(
                    p[].s2[].try_run_with(be, rebind[S2.I](p[].arg[]))
                )
            p[].has2 = True
        except e:
            p[].err2.unsafe_write(e^)
            p[].has_err2 = True
            p[].failed.store[ordering=Ordering.release](UInt8(1))


struct TryParallel[S1: TryStage, S2: TryStage](ComposableTryStage):
    """Parallel fallible fan-out (`s1 & s2`) with safe unwind drain on Heartbeat.
    """

    comptime I = Self.S1.I
    comptime O = Tuple[Self.S1.O, Self.S2.O]
    comptime E = Self.S1.E

    var left: Self.S1
    var right: Self.S2

    @inline(.always)
    def __init__(out self, var left: Self.S1, var right: Self.S2):
        comptime assert Self.S1.I == Self.S2.I, (
            "TryParallel input mismatch between "
            + reflect[Self.S1].name()
            + " and "
            + reflect[Self.S2].name()
        )
        comptime assert Self.S1.E == Self.S2.E, (
            "TryParallel error mismatch between "
            + reflect[Self.S1].name()
            + " and "
            + reflect[Self.S2].name()
        )
        self.left = left^
        self.right = right^

    def __call__(self, arg: Self.I) raises Self.E -> Self.O:
        var v1 = self.left(arg)
        try:
            var v2 = self.right(rebind[Self.S2.I](arg))
            return (v1^, v2^)
        except e:
            raise rebind_var[Self.E](e^)

    def try_run_with[
        Exec: PipelineExecutor
    ](self, mut exec: Exec, arg: Self.I) raises Self.E -> Self.O:
        comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
            if exec.is_cancelled():
                raise rebind_var[Self.E](IoError.STOPPED)
        comptime if not Exec.IS_PARALLEL:
            var v1 = self.left.try_run_with(exec, arg)
            comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
                if exec.is_cancelled():
                    raise rebind_var[Self.E](IoError.STOPPED)
            try:
                var v2 = self.right.try_run_with(exec, rebind[Self.S2.I](arg))
                return (v1^, v2^)
            except e:
                raise rebind_var[Self.E](e^)
        else:
            var tok = StopToken()
            comptime if Exec.IS_CANCELLABLE:
                tok = exec.get_stop_token()
            var state = _TryParallelCtx[Self.S1, Self.S2, Exec](
                Pointer(to=self.left).unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                Pointer(to=self.right).unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                Pointer(to=arg).unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                tok,
            )
            var sp = (
                Pointer(to=state)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(sp)
            try:
                exec.fork_join_raises[
                    _try_parallel_branch[Self.S1, Self.S2, Exec]
                ](sp)
            except _:
                pass
            _pin_keep_alive(sp)
            if state.has_err1:
                state.has_err1 = False
                var e1 = state.err1.unsafe_ptr().unsafe_take_pointee()
                _ = state
                raise e1^
            if state.has_err2:
                state.has_err2 = False
                var e2 = state.err2.unsafe_ptr().unsafe_take_pointee()
                _ = state
                raise rebind_var[Self.E](e2^)
            state.has1 = False
            state.has2 = False
            var o1 = state.out1.unsafe_ptr().unsafe_take_pointee()
            var o2 = state.out2.unsafe_ptr().unsafe_take_pointee()
            _ = state
            return (o1^, o2^)


struct _TryMapCtx[
    T: Copyable & Deinitable,
    Out: Copyable & Deinitable,
    Err: Movable & Deinitable,
    F: def(T) raises Err -> Out,
    IsCancel: Bool,
](not Movable):
    var func_ptr: Pointer[Self.F, ImmUnsafeUntrackedOrigin]
    var in_ptr: Pointer[Self.T, ImmUnsafeUntrackedOrigin]
    var out_ptr: MutPointer[Self.Out, MutUnsafeUntrackedOrigin]
    var init_flags: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var failed: Atomic[UInt8]
    var err_lock: Atomic[UInt8]
    var first_err: MaybeUninit[Self.Err]
    var has_err: Bool
    var stop_token: StopToken

    def __init__(
        out self,
        func_ptr: Pointer[Self.F, ImmUnsafeUntrackedOrigin],
        in_ptr: Pointer[Self.T, ImmUnsafeUntrackedOrigin],
        out_ptr: MutPointer[Self.Out, MutUnsafeUntrackedOrigin],
        init_flags: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        stop_token: StopToken,
    ):
        self.func_ptr = func_ptr
        self.in_ptr = in_ptr
        self.out_ptr = out_ptr
        self.init_flags = init_flags
        self.failed = Atomic[UInt8](0)
        self.err_lock = Atomic[UInt8](0)
        self.first_err = MaybeUninit[Self.Err]()
        self.has_err = False
        self.stop_token = stop_token.copy()

    def record_error(mut self, var err: Self.Err):
        self.failed.store[ordering=Ordering.release](UInt8(1))
        var expected = UInt8(0)
        if self.err_lock.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](expected, UInt8(1)):
            self.first_err.unsafe_write(err^)
            self.has_err = True

    def __deinit__(deinit self):
        if self.has_err:
            self.first_err.unsafe_ptr().unsafe_deinit_pointee()
        self.first_err^.unsafe_forget()


def _try_map_chunk_fn[
    T: Copyable & Deinitable,
    Out: Copyable & Deinitable,
    Err: Movable & Deinitable,
    F: def(T) raises Err -> Out,
    IsCancel: Bool,
](
    lo: Int,
    hi: Int,
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut ctx: ComputeCtx,
) raises:
    var p = raw_ctx.unsafe_bitcast[_TryMapCtx[T, Out, Err, F, IsCancel]]()
    if p[].failed.load[ordering=Ordering.acquire]() != 0:
        return
    comptime if IsCancel and Err == IoError:
        if p[].stop_token.stop_requested():
            p[].record_error(rebind_var[Err](IoError.STOPPED))
            return
    for i in range(lo, hi):
        if p[].failed.load[ordering=Ordering.relaxed]() != 0:
            return
        comptime if IsCancel and Err == IoError:
            if p[].stop_token.stop_requested():
                p[].record_error(rebind_var[Err](IoError.STOPPED))
                return
        try:
            var val = p[].func_ptr[](p[].in_ptr[unsafe_offset=i])
            p[].out_ptr.unsafe_offset(i).unsafe_write(val^)
            p[].init_flags[unsafe_offset=i] = UInt8(1)
        except e:
            p[].record_error(e^)
            return


struct TryMapStage[
    T: Copyable & Deinitable,
    Out: Copyable & Deinitable,
    Err: Movable & Deinitable,
    F: def(T) raises Err -> Out,
](ComposableTryStage):
    """Fallible, cancellable parallel `List[T] -> List[Out]` map stage (`4.1`).

    Runs chunks in parallel via `HeartbeatExecutor` (`parallel_for_chunks`),
    short-circuiting remaining chunks on the first error or `StopToken`
    cancellation and cleaning up partially written elements safely on unwind.
    """

    comptime I = List[Self.T]
    comptime O = List[Self.Out]
    comptime E = Self.Err

    var func: Self.F
    var min_chunk: Int

    @inline(.always)
    def __init__(out self, var func: Self.F, min_chunk: Int = 64):
        self.func = func^
        self.min_chunk = min_chunk if min_chunk > 0 else 1

    def __call__(self, arg: List[Self.T]) raises Self.Err -> List[Self.Out]:
        var n = len(arg)
        var out = List[Self.Out](capacity=n)
        for i in range(n):
            out.append(self.func(arg[i]))
        return out^

    def try_run_with[
        Exec: PipelineExecutor
    ](self, mut exec: Exec, arg: List[Self.T]) raises Self.Err -> List[
        Self.Out
    ]:
        comptime if Exec.IS_CANCELLABLE and Self.Err == IoError:
            if exec.is_cancelled():
                raise rebind_var[Self.Err](IoError.STOPPED)
        var n = len(arg)
        if n == 0:
            return List[Self.Out]()
        comptime if not Exec.IS_PARALLEL:
            var out = List[Self.Out](capacity=n)
            for i in range(n):
                comptime if Exec.IS_CANCELLABLE and Self.Err == IoError:
                    if exec.is_cancelled():
                        raise rebind_var[Self.Err](IoError.STOPPED)
                out.append(self.func(arg[i]))
            return out^
        else:
            var out = List[Self.Out](unsafe_uninit_length=n)
            var flags = List[UInt8](length=n, fill=UInt8(0))
            var tok = StopToken()
            comptime if Exec.IS_CANCELLABLE:
                tok = exec.get_stop_token()
            var state = _TryMapCtx[
                Self.T, Self.Out, Self.Err, Self.F, Exec.IS_CANCELLABLE
            ](
                Pointer(to=self.func).unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                arg.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                out.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                flags.unsafe_ptr().unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ](),
                tok,
            )
            var sp = (
                Pointer(to=state)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(sp)
            try:
                exec.parallel_for_raises[
                    _try_map_chunk_fn[
                        Self.T, Self.Out, Self.Err, Self.F, Exec.IS_CANCELLABLE
                    ]
                ](n, self.min_chunk, sp)
            except _:
                pass
            _pin_keep_alive(sp)
            if state.has_err:
                # Destroy only initialized slots before forgetting `out` to avoid UB on uninit slots.
                for i in range(n):
                    if flags[i] != 0:
                        out.unsafe_ptr().unsafe_offset(
                            i
                        ).unsafe_deinit_pointee()
                out._len = 0
                state.has_err = False
                var err = state.first_err.unsafe_ptr().unsafe_take_pointee()
                _ = state
                raise err^
            _ = state
            return out^


@inline(.always)
def try_map_stage[
    T: Copyable & Deinitable,
    Out: Copyable & Deinitable,
    Err: Movable & Deinitable,
    F: def(T) raises Err -> Out,
](var func: F, min_chunk: Int = 64) -> TryMapStage[T, Out, Err, F]:
    """Creates a fallible, parallel, cancellable `TryMapStage` (`List[T] -> List[Out]`).
    """
    return TryMapStage[T, Out, Err, F](func^, min_chunk)


# ===-----------------------------------------------------------------------===#
# TryReduce & TryMapReduce (Fallible, Cancellable Parallel Reductions)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _exec_is_cancelled[
    Exec: PipelineExecutor
](p: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]) -> Bool:
    return p.unsafe_bitcast[Exec]()[].is_cancelled()


@inline(.always)
def _never_cancelled(p: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]) -> Bool:
    _ = p
    return False


@fieldwise_init
struct _TryReduceRange(Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int
    var min_chunk: Int
    var raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]


struct _TryReduceCtx[
    T: Copyable & Deinitable,
    Err: Movable & Deinitable,
    CombineFn: def(T, T) raises Err -> T,
    IsCancel: Bool,
](not Movable):
    var base: Pointer[Self.T, ImmUnsafeUntrackedOrigin]
    var id_ptr: Pointer[Self.T, ImmUnsafeUntrackedOrigin]
    var comb_ptr: Pointer[Self.CombineFn, ImmUnsafeUntrackedOrigin]
    var n: Int
    var min_chunk: Int
    var cancel_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
    var cancel_fn: def(ImmOpaquePointer[ImmUnsafeUntrackedOrigin]) thin -> Bool
    var result: MaybeUninit[Self.T]
    var has_result: Bool
    var failed: Atomic[UInt8]
    var err_lock: Atomic[UInt8]
    var first_err: MaybeUninit[Self.Err]
    var has_err: Bool

    def __init__(
        out self,
        base: Pointer[Self.T, ImmUnsafeUntrackedOrigin],
        id_ptr: Pointer[Self.T, ImmUnsafeUntrackedOrigin],
        comb_ptr: Pointer[Self.CombineFn, ImmUnsafeUntrackedOrigin],
        n: Int,
        min_chunk: Int,
        cancel_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        cancel_fn: def(ImmOpaquePointer[ImmUnsafeUntrackedOrigin]) thin -> Bool,
    ):
        self.base = base
        self.id_ptr = id_ptr
        self.comb_ptr = comb_ptr
        self.n = n
        self.min_chunk = min_chunk
        self.cancel_ptr = cancel_ptr
        self.cancel_fn = cancel_fn
        self.result = MaybeUninit[Self.T]()
        self.has_result = False
        self.failed = Atomic[UInt8](0)
        self.err_lock = Atomic[UInt8](0)
        self.first_err = MaybeUninit[Self.Err]()
        self.has_err = False

    def record_error(mut self, var err: Self.Err):
        var expected = UInt8(0)
        if self.err_lock.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](expected, UInt8(1)):
            self.first_err.unsafe_write(err^)
            self.has_err = True
        self.failed.store[ordering=Ordering.release](UInt8(1))

    def __deinit__(deinit self):
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_err:
            self.first_err.unsafe_ptr().unsafe_deinit_pointee()
        self.result^.unsafe_forget()
        self.first_err^.unsafe_forget()


def _try_reduce_step[
    T: Copyable & Deinitable,
    Err: Movable & Deinitable,
    CombineFn: def(T, T) raises Err -> T,
    IsCancel: Bool,
](mut ctx: ComputeCtx, r: _TryReduceRange) raises -> T:
    var p = r.raw_ctx.unsafe_bitcast[
        _TryReduceCtx[T, Err, CombineFn, IsCancel]
    ]()
    if p[].failed.load[ordering=Ordering.acquire]() != 0:
        raise Error(String(), depth=-1)
    comptime if IsCancel and Err == IoError:
        if p[].cancel_fn(p[].cancel_ptr):
            p[].record_error(rebind_var[Err](IoError.STOPPED))
            raise Error(String(), depth=-1)
    if r.hi - r.lo <= r.min_chunk:
        if r.hi <= r.lo:
            return p[].id_ptr[].copy()
        var acc = p[].base[unsafe_offset=r.lo].copy()
        for i in range(r.lo + 1, r.hi):
            if p[].failed.load[ordering=Ordering.relaxed]() != 0:
                raise Error(String(), depth=-1)
            comptime if IsCancel and Err == IoError:
                if p[].cancel_fn(p[].cancel_ptr):
                    p[].record_error(rebind_var[Err](IoError.STOPPED))
                    raise Error(String(), depth=-1)
            try:
                acc = p[].comb_ptr[](acc, p[].base[unsafe_offset=i])
            except e:
                p[].record_error(e^)
                raise Error(String(), depth=-1)
        return acc^
    var mid = r.lo + (r.hi - r.lo) // 2
    var pair = ctx.join_recurse_raises(
        _try_reduce_step[T, Err, CombineFn, IsCancel],
        _TryReduceRange(r.lo, mid, r.min_chunk, r.raw_ctx),
        _TryReduceRange(mid, r.hi, r.min_chunk, r.raw_ctx),
    )
    if p[].failed.load[ordering=Ordering.acquire]() != 0:
        raise Error(String(), depth=-1)
    comptime if IsCancel and Err == IoError:
        if p[].cancel_fn(p[].cancel_ptr):
            p[].record_error(rebind_var[Err](IoError.STOPPED))
            raise Error(String(), depth=-1)
    try:
        return p[].comb_ptr[](pair[0], pair[1])
    except e:
        p[].record_error(e^)
        raise Error(String(), depth=-1)


def _try_reduce_entry[
    T: Copyable & Deinitable,
    Err: Movable & Deinitable,
    CombineFn: def(T, T) raises Err -> T,
    IsCancel: Bool,
](
    lo: Int,
    hi: Int,
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut ctx: ComputeCtx,
) raises:
    _ = lo
    _ = hi
    var p = raw_ctx.unsafe_bitcast[_TryReduceCtx[T, Err, CombineFn, IsCancel]]()
    var res = _try_reduce_step[T, Err, CombineFn, IsCancel](
        ctx, _TryReduceRange(0, p[].n, p[].min_chunk, raw_ctx)
    )
    p[].result.unsafe_ptr().unsafe_write(res^)
    p[].has_result = True


struct TryReduce[
    T: Copyable & Deinitable,
    Err: Movable & Deinitable,
    CombineFn: def(T, T) raises Err -> T,
](ComposableTryStage):
    """Fallible, cancellable parallel reduction stage (`List[T] -> T`) on Heartbeat.

    Executes chunks in parallel via `ComputeCtx.join_recurse_raises`,
    short-circuiting remaining chunks on the first error or `StopToken`
    cancellation with zero heap allocations (`alloc_spy == 0`).
    """

    comptime I = List[Self.T]
    comptime O = Self.T
    comptime E = Self.Err

    var identity_val: Self.T
    var combine: Self.CombineFn
    var min_chunk: Int

    @inline(.always)
    def __init__(
        out self,
        identity: Self.T,
        var combine: Self.CombineFn,
        min_chunk: Int = 1,
    ):
        self.identity_val = identity.copy()
        self.combine = combine^
        self.min_chunk = min_chunk if min_chunk > 0 else 1

    def _run_sequential(self, arg: List[Self.T]) raises Self.E -> Self.T:
        var n = len(arg)
        if n == 0:
            return self.identity_val.copy()
        var acc = arg[0].copy()
        for i in range(1, n):
            acc = self.combine(acc, arg[i])
        return acc^

    def __call__(self, arg: List[Self.T]) raises Self.E -> Self.T:
        return self._run_sequential(arg)

    def _try_run_with_exec[
        Exec: PipelineExecutor
    ](self, mut exec: Exec, arg: List[Self.T]) raises Self.E -> Self.T:
        comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
            if exec.is_cancelled():
                raise rebind_var[Self.E](IoError.STOPPED)
        var n = len(arg)
        if n == 0:
            return self.identity_val.copy()
        comptime if not Exec.IS_PARALLEL:
            var acc = arg[0].copy()
            for i in range(1, n):
                comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
                    if exec.is_cancelled():
                        raise rebind_var[Self.E](IoError.STOPPED)
                acc = self.combine(acc, arg[i])
            return acc^
        else:
            if n <= self.min_chunk:
                var acc = arg[0].copy()
                for i in range(1, n):
                    comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
                        if exec.is_cancelled():
                            raise rebind_var[Self.E](IoError.STOPPED)
                    acc = self.combine(acc, arg[i])
                return acc^

            var dummy_cancel = UInt8(0)
            var cancel_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
            var cancel_fn: def(
                ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
            ) thin -> Bool
            comptime if Exec.IS_CANCELLABLE:
                cancel_ptr = (
                    Pointer(to=exec)
                    .as_imm()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )
                cancel_fn = _exec_is_cancelled[Exec]
            else:
                cancel_ptr = (
                    Pointer(to=dummy_cancel)
                    .as_imm()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )
                cancel_fn = _never_cancelled

            var state = _TryReduceCtx[
                Self.T, Self.Err, Self.CombineFn, Exec.IS_CANCELLABLE
            ](
                arg.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                Pointer(to=self.identity_val).unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                Pointer(to=self.combine).unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                n,
                self.min_chunk,
                cancel_ptr,
                cancel_fn,
            )
            var sp = (
                Pointer(to=state)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(sp)
            try:
                exec.parallel_for_raises[
                    _try_reduce_entry[
                        Self.T, Self.Err, Self.CombineFn, Exec.IS_CANCELLABLE
                    ]
                ](1, 1, sp)
            except _:
                pass
            _pin_keep_alive(sp)
            _ = dummy_cancel
            if state.has_err:
                state.has_err = False
                var err = state.first_err.unsafe_ptr().unsafe_take_pointee()
                _ = state
                raise err^
            state.has_result = False
            var res = state.result.unsafe_ptr().unsafe_take_pointee()
            _ = state
            return res^

    def try_run_with[
        Exec: PipelineExecutor
    ](self, mut exec: Exec, arg: List[Self.T]) raises Self.E -> Self.T:
        comptime if Exec.IS_TRACING:
            var t0 = exec.on_stage_start("TryReduce")
            var res = self._try_run_with_exec(exec, arg)
            exec.on_stage_end("TryReduce", t0)
            return res^
        else:
            return self._try_run_with_exec(exec, arg)


@inline(.always)
def try_reduce_stage[
    T: Copyable & Deinitable,
    Err: Movable & Deinitable,
    CombineFn: def(T, T) raises Err -> T,
](identity: T, var combine: CombineFn, min_chunk: Int = 1) -> TryReduce[
    T, Err, CombineFn
]:
    """Creates a fallible, parallel, cancellable `TryReduce` stage (`List[T] -> T`).
    """
    return TryReduce[T, Err, CombineFn](identity, combine^, min_chunk)


struct _TryMapReduceCtx[
    S: TryStage,
    Out: Copyable & Deinitable,
    CombineFn: def(Out, Out) raises S.E -> Out,
    IsCancel: Bool,
](not Movable) where (
    S.O == Out
    and conforms_to(S.I, Copyable)
    and conforms_to(S.I, Movable)
    and conforms_to(S.I, Deinitable)
):
    comptime _ElemIn = downcast[Self.S.I, Copyable & Deinitable]

    var inner_ptr: Pointer[Self.S, ImmUnsafeUntrackedOrigin]
    var base: Pointer[Self._ElemIn, ImmUnsafeUntrackedOrigin]
    var id_ptr: Pointer[Self.Out, ImmUnsafeUntrackedOrigin]
    var comb_ptr: Pointer[Self.CombineFn, ImmUnsafeUntrackedOrigin]
    var n: Int
    var min_chunk: Int
    var cancel_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
    var cancel_fn: def(ImmOpaquePointer[ImmUnsafeUntrackedOrigin]) thin -> Bool
    var stop_token: StopToken
    var result: MaybeUninit[Self.Out]
    var has_result: Bool
    var failed: Atomic[UInt8]
    var err_lock: Atomic[UInt8]
    var first_err: MaybeUninit[Self.S.E]
    var has_err: Bool

    def __init__(
        out self,
        inner_ptr: Pointer[Self.S, ImmUnsafeUntrackedOrigin],
        base: Pointer[Self._ElemIn, ImmUnsafeUntrackedOrigin],
        id_ptr: Pointer[Self.Out, ImmUnsafeUntrackedOrigin],
        comb_ptr: Pointer[Self.CombineFn, ImmUnsafeUntrackedOrigin],
        n: Int,
        min_chunk: Int,
        cancel_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        cancel_fn: def(ImmOpaquePointer[ImmUnsafeUntrackedOrigin]) thin -> Bool,
        stop_token: StopToken,
    ):
        self.inner_ptr = inner_ptr
        self.base = base
        self.id_ptr = id_ptr
        self.comb_ptr = comb_ptr
        self.n = n
        self.min_chunk = min_chunk
        self.cancel_ptr = cancel_ptr
        self.cancel_fn = cancel_fn
        self.stop_token = stop_token.copy()
        self.result = MaybeUninit[Self.Out]()
        self.has_result = False
        self.failed = Atomic[UInt8](0)
        self.err_lock = Atomic[UInt8](0)
        self.first_err = MaybeUninit[Self.S.E]()
        self.has_err = False

    def record_error(mut self, var err: Self.S.E):
        var expected = UInt8(0)
        if self.err_lock.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](expected, UInt8(1)):
            self.first_err.unsafe_write(err^)
            self.has_err = True
        self.failed.store[ordering=Ordering.release](UInt8(1))

    def __deinit__(deinit self):
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_err:
            self.first_err.unsafe_ptr().unsafe_deinit_pointee()
        self.result^.unsafe_forget()
        self.first_err^.unsafe_forget()


@inline(.always)
def _try_map_reduce_eval_inner[
    S: TryStage, Out: Copyable & Deinitable, IsCancel: Bool
](
    inner: Pointer[S, ImmUnsafeUntrackedOrigin],
    mut ctx: ComputeCtx,
    stop_token: StopToken,
    arg: S.I,
) raises S.E -> Out where (S.O == Out):
    comptime if IsCancel:
        var child_exec = cancellable(HeartbeatExecutor(ctx), stop_token)
        return rebind_var[Out](inner[].try_run_with(child_exec, arg))
    else:
        var child_exec = HeartbeatExecutor(ctx)
        return rebind_var[Out](inner[].try_run_with(child_exec, arg))


def _try_map_reduce_step[
    S: TryStage,
    Out: Copyable & Deinitable,
    CombineFn: def(Out, Out) raises S.E -> Out,
    IsCancel: Bool,
](mut ctx: ComputeCtx, r: _TryReduceRange) raises -> Out where (
    S.O == Out
    and conforms_to(S.I, Copyable)
    and conforms_to(S.I, Movable)
    and conforms_to(S.I, Deinitable)
):
    var p = r.raw_ctx.unsafe_bitcast[
        _TryMapReduceCtx[S, Out, CombineFn, IsCancel]
    ]()
    if p[].failed.load[ordering=Ordering.acquire]() != 0:
        raise Error(String(), depth=-1)
    comptime if IsCancel and S.E == IoError:
        if p[].cancel_fn(p[].cancel_ptr):
            p[].record_error(rebind_var[S.E](IoError.STOPPED))
            raise Error(String(), depth=-1)
    if r.hi - r.lo <= r.min_chunk:
        if r.hi <= r.lo:
            return p[].id_ptr[].copy()
        var acc: Out
        try:
            acc = _try_map_reduce_eval_inner[S, Out, IsCancel](
                p[].inner_ptr,
                ctx,
                p[].stop_token,
                rebind[S.I](p[].base[unsafe_offset=r.lo]),
            )
        except e:
            p[].record_error(e^)
            raise Error(String(), depth=-1)
        for i in range(r.lo + 1, r.hi):
            if p[].failed.load[ordering=Ordering.relaxed]() != 0:
                raise Error(String(), depth=-1)
            comptime if IsCancel and S.E == IoError:
                if p[].cancel_fn(p[].cancel_ptr):
                    p[].record_error(rebind_var[S.E](IoError.STOPPED))
                    raise Error(String(), depth=-1)
            try:
                var v = _try_map_reduce_eval_inner[S, Out, IsCancel](
                    p[].inner_ptr,
                    ctx,
                    p[].stop_token,
                    rebind[S.I](p[].base[unsafe_offset=i]),
                )
                acc = p[].comb_ptr[](acc, v)
            except e:
                p[].record_error(e^)
                raise Error(String(), depth=-1)
        return acc^
    var mid = r.lo + (r.hi - r.lo) // 2
    var pair = ctx.join_recurse_raises(
        _try_map_reduce_step[S, Out, CombineFn, IsCancel],
        _TryReduceRange(r.lo, mid, r.min_chunk, r.raw_ctx),
        _TryReduceRange(mid, r.hi, r.min_chunk, r.raw_ctx),
    )
    if p[].failed.load[ordering=Ordering.acquire]() != 0:
        raise Error(String(), depth=-1)
    comptime if IsCancel and S.E == IoError:
        if p[].cancel_fn(p[].cancel_ptr):
            p[].record_error(rebind_var[S.E](IoError.STOPPED))
            raise Error(String(), depth=-1)
    try:
        return p[].comb_ptr[](pair[0], pair[1])
    except e:
        p[].record_error(e^)
        raise Error(String(), depth=-1)


def _try_map_reduce_entry[
    S: TryStage,
    Out: Copyable & Deinitable,
    CombineFn: def(Out, Out) raises S.E -> Out,
    IsCancel: Bool,
](
    lo: Int,
    hi: Int,
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut ctx: ComputeCtx,
) raises where (
    S.O == Out
    and conforms_to(S.I, Copyable)
    and conforms_to(S.I, Movable)
    and conforms_to(S.I, Deinitable)
):
    _ = lo
    _ = hi
    var p = raw_ctx.unsafe_bitcast[
        _TryMapReduceCtx[S, Out, CombineFn, IsCancel]
    ]()
    var res = _try_map_reduce_step[S, Out, CombineFn, IsCancel](
        ctx, _TryReduceRange(0, p[].n, p[].min_chunk, raw_ctx)
    )
    p[].result.unsafe_ptr().unsafe_write(res^)
    p[].has_result = True


struct TryMapReduce[
    S: TryStage,
    Out: Copyable & Deinitable,
    CombineFn: def(Out, Out) raises S.E -> Out,
](ComposableTryStage) where (
    S.O == Out
    and conforms_to(S.I, Copyable)
    and conforms_to(S.I, Movable)
    and conforms_to(S.I, Deinitable)
):
    """Fused fallible, cancellable parallel map-reduce (`List[S.I] -> S.O`) on Heartbeat.

    Avoids allocating an intermediate `List[S.O]` by folding mapped chunks
    directly inside `ComputeCtx.join_recurse_raises`, short-circuiting on the
    first map or combine error or `StopToken` cancellation (`alloc_spy == 0`).
    """

    comptime _ElemIn = downcast[Self.S.I, Copyable & Deinitable]
    comptime I = List[Self._ElemIn]
    comptime O = Self.Out
    comptime E = Self.S.E

    var inner: Self.S
    var identity_val: Self.Out
    var combine: Self.CombineFn
    var min_chunk: Int

    @inline(.always)
    def __init__(
        out self,
        var inner: Self.S,
        identity: Self.Out,
        var combine: Self.CombineFn,
        min_chunk: Int = 1,
    ):
        self.inner = inner^
        self.identity_val = identity.copy()
        self.combine = combine^
        self.min_chunk = min_chunk if min_chunk > 0 else 1

    def _run_sequential(self, arg: Self.I) raises Self.E -> Self.O:
        var n = len(arg)
        if n == 0:
            return self.identity_val.copy()
        var acc = rebind_var[Self.Out](self.inner(rebind[Self.S.I](arg[0])))
        for i in range(1, n):
            var v = rebind_var[Self.Out](self.inner(rebind[Self.S.I](arg[i])))
            acc = self.combine(acc, v)
        return acc^

    def __call__(self, arg: Self.I) raises Self.E -> Self.O:
        return self._run_sequential(arg)

    def _try_run_with_exec[
        Exec: PipelineExecutor
    ](self, mut exec: Exec, arg: Self.I) raises Self.E -> Self.O:
        comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
            if exec.is_cancelled():
                raise rebind_var[Self.E](IoError.STOPPED)
        var n = len(arg)
        if n == 0:
            return self.identity_val.copy()
        comptime if not Exec.IS_PARALLEL:
            var acc = rebind_var[Self.Out](
                self.inner.try_run_with(exec, rebind[Self.S.I](arg[0]))
            )
            for i in range(1, n):
                comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
                    if exec.is_cancelled():
                        raise rebind_var[Self.E](IoError.STOPPED)
                var v = rebind_var[Self.Out](
                    self.inner.try_run_with(exec, rebind[Self.S.I](arg[i]))
                )
                acc = self.combine(acc, v)
            return acc^
        else:
            if n <= self.min_chunk:
                var acc = rebind_var[Self.Out](
                    self.inner.try_run_with(exec, rebind[Self.S.I](arg[0]))
                )
                for i in range(1, n):
                    comptime if Exec.IS_CANCELLABLE and Self.E == IoError:
                        if exec.is_cancelled():
                            raise rebind_var[Self.E](IoError.STOPPED)
                    var v = rebind_var[Self.Out](
                        self.inner.try_run_with(exec, rebind[Self.S.I](arg[i]))
                    )
                    acc = self.combine(acc, v)
                return acc^

            var dummy_cancel = UInt8(0)
            var cancel_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
            var cancel_fn: def(
                ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
            ) thin -> Bool
            comptime if Exec.IS_CANCELLABLE:
                cancel_ptr = (
                    Pointer(to=exec)
                    .as_imm()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )
                cancel_fn = _exec_is_cancelled[Exec]
            else:
                cancel_ptr = (
                    Pointer(to=dummy_cancel)
                    .as_imm()
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )
                cancel_fn = _never_cancelled

            var tok = StopToken()
            comptime if Exec.IS_CANCELLABLE:
                tok = exec.get_stop_token()

            var state = _TryMapReduceCtx[
                Self.S, Self.Out, Self.CombineFn, Exec.IS_CANCELLABLE
            ](
                Pointer(to=self.inner).unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                arg.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
                Pointer(to=self.identity_val).unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                Pointer(to=self.combine).unsafe_origin_cast[
                    ImmUnsafeUntrackedOrigin
                ](),
                n,
                self.min_chunk,
                cancel_ptr,
                cancel_fn,
                tok,
            )
            var sp = (
                Pointer(to=state)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(sp)
            try:
                exec.parallel_for_raises[
                    _try_map_reduce_entry[
                        Self.S, Self.Out, Self.CombineFn, Exec.IS_CANCELLABLE
                    ]
                ](1, 1, sp)
            except _:
                pass
            _pin_keep_alive(sp)
            _ = dummy_cancel
            if state.has_err:
                state.has_err = False
                var err = state.first_err.unsafe_ptr().unsafe_take_pointee()
                _ = state
                raise err^
            state.has_result = False
            var res = state.result.unsafe_ptr().unsafe_take_pointee()
            _ = state
            return res^

    def try_run_with[
        Exec: PipelineExecutor
    ](self, mut exec: Exec, arg: Self.I) raises Self.E -> Self.O:
        comptime if Exec.IS_TRACING:
            var t0 = exec.on_stage_start("TryMapReduce")
            var res = self._try_run_with_exec(exec, arg)
            exec.on_stage_end("TryMapReduce", t0)
            return res^
        else:
            return self._try_run_with_exec(exec, arg)


@inline(.always)
def try_map_reduce_stage[
    S: TryStage,
    Out: Copyable & Deinitable,
    CombineFn: def(Out, Out) raises S.E -> Out,
](
    var inner: S,
    identity: Out,
    var combine: CombineFn,
    min_chunk: Int = 1,
) -> TryMapReduce[S, Out, CombineFn] where (
    S.O == Out
    and conforms_to(S.I, Copyable)
    and conforms_to(S.I, Movable)
    and conforms_to(S.I, Deinitable)
):
    """Creates a fused fallible, parallel, cancellable `TryMapReduce` stage (`List[S.I] -> S.O`).
    """
    return TryMapReduce[S, Out, CombineFn](
        inner^, identity, combine^, min_chunk
    )


@inline(.always)
def try_map_reduce_stage[
    T: Copyable & Deinitable,
    Out: Copyable & Deinitable,
    Err: Movable & Deinitable,
    MapFn: def(T) raises Err -> Out,
    CombineFn: def(Out, Out) raises Err -> Out,
](
    var map_fn: MapFn,
    identity: Out,
    var combine: CombineFn,
    min_chunk: Int = 1,
) -> TryMapReduce[TryFn[T, Out, Err, MapFn], Out, CombineFn]:
    """Creates a fused fallible, parallel, cancellable `TryMapReduce` from a raising function.
    """
    return TryMapReduce[TryFn[T, Out, Err, MapFn], Out, CombineFn](
        TryFn[T, Out, Err, MapFn](map_fn^), identity, combine^, min_chunk
    )


def try_map_cancellable[
    T: Copyable & Deinitable,
    Out: Copyable & Deinitable,
    F: def(T) raises IoError -> Out,
](
    mut ctx: ComputeCtx,
    stage: TryMapStage[T, Out, IoError, F],
    arg: List[T],
    stop_token: StopToken,
) raises IoError -> List[Out]:
    """Executes `TryMapStage` in parallel on `ctx` with chunk-level `StopToken` cancellation.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    var n = len(arg)
    if n == 0:
        return List[Out]()
    var out = List[Out](unsafe_uninit_length=n)
    var flags = List[UInt8](length=n, fill=UInt8(0))
    var state = _TryMapCtx[T, Out, IoError, F, True](
        Pointer(to=stage.func).unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        arg.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        out.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        flags.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        stop_token,
    )
    var sp = (
        Pointer(to=state)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(sp)
    var exec = HeartbeatExecutor(ctx)
    try:
        exec.parallel_for_raises[_try_map_chunk_fn[T, Out, IoError, F, True]](
            n, stage.min_chunk, sp
        )
    except _:
        pass
    _pin_keep_alive(sp)
    if state.has_err:
        for i in range(n):
            if flags[i] != 0:
                out.unsafe_ptr().unsafe_offset(i).unsafe_deinit_pointee()
        out._len = 0
        state.has_err = False
        var err = state.first_err.unsafe_ptr().unsafe_take_pointee()
        _ = state
        raise err
    _ = state
    return out^


def rt_try_run[
    P: Proactor,
    S: TryStage,
](
    mut rt: Runtime[P],
    stage: S,
    arg: S.I,
    stop_token: StopToken = StopToken(),
    shard_idx: Int = 0,
) raises S.E -> S.O:
    """Executes a fallible/cancellable `TryStage` on `rt` via a single `rt.compute` entry.
    """
    var stage_ptr = Pointer(to=stage).unsafe_origin_cast[
        ImmUnsafeUntrackedOrigin
    ]()
    var arg_ptr = Pointer(to=arg).unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var out_slot = MaybeUninit[S.O]()
    var err_slot = MaybeUninit[S.E]()
    var out_p = out_slot.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var err_p = err_slot.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var tok = stop_token.copy()

    def _entry(
        mut ctx: ComputeCtx,
    ) {imm stage_ptr, imm arg_ptr, imm out_p, imm err_p, imm tok} -> Bool:
        try:
            if tok.stop_possible():
                var exec = cancellable(HeartbeatExecutor(ctx), tok)
                out_p.unsafe_write(stage_ptr[].try_run_with(exec, arg_ptr[]))
            else:
                var exec = HeartbeatExecutor(ctx)
                out_p.unsafe_write(stage_ptr[].try_run_with(exec, arg_ptr[]))
            return True
        except e:
            err_p.unsafe_write(e^)
            return False

    var ok = rt.compute(_entry, shard_idx)
    if ok:
        var res = out_slot.unsafe_ptr().unsafe_take_pointee()
        out_slot^.unsafe_forget()
        err_slot^.unsafe_forget()
        return res^
    var err = err_slot.unsafe_ptr().unsafe_take_pointee()
    out_slot^.unsafe_forget()
    err_slot^.unsafe_forget()
    raise err^


def run_cancellable[
    S: Stage
](
    mut ctx: ComputeCtx, stage: S, arg: S.I, stop_token: StopToken
) raises IoError -> S.O:
    """Runs any infallible `Stage` on `ctx` with pre-execution `StopToken` cancellation check.
    """
    if stop_token.stop_requested():
        raise IoError.STOPPED
    var exec = cancellable(HeartbeatExecutor(ctx), stop_token)
    return stage.run_with(exec, arg)


# ===-----------------------------------------------------------------------===#
# 4.2 Unified Async I/O + Parallel Compute Stage Bridge (Zero-Alloc P2300)
# ===-----------------------------------------------------------------------===#


def _compute_stage_resume_cb[
    P: Proactor,
    S: Stage & Movable & Deinitable,
    Out: Movable & Deinitable,
    R: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
) where conforms_to(S.I, Movable & Deinitable):
    var op = hdr.unsafe_bitcast[ComputeStageOp[P, S, Out, R]]()
    op[]._complete_on_home(worker)


def _compute_stage_exec_cb[
    P: Proactor,
    S: Stage & Movable & Deinitable,
    Out: Movable & Deinitable,
    R: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
) where conforms_to(S.I, Movable & Deinitable):
    var op = hdr.unsafe_bitcast[ComputeStageOp[P, S, Out, R]]()
    if op[]._stop_tok.stop_requested():
        op[]._stopped = True
    elif op[]._has_input:
        op[]._has_input = False
        var stg = op[]._stage.unsafe_ptr().unsafe_take_pointee()
        var arg = op[]._arg.unsafe_ptr().unsafe_take_pointee()
        var exec_shard = op[]._home_shard
        if not worker._is_standalone:
            if case .some(sp) = worker.shard_ptr:
                exec_shard = sp.unsafe_bitcast[CoreShard[P]]()
        var ctx = exec_shard[].make_compute_ctx()
        var out_val = rebind_var[Out](stg.run(ctx, arg))
        op[]._result.unsafe_ptr().unsafe_write(out_val^)
        op[]._has_result = True

    if not worker._is_standalone and worker.shard_id == op[]._home_shard_id:
        op[]._complete_on_home(worker)
        return

    op[].header.complete_fn = _compute_stage_resume_cb[P, S, Out, R]
    op[].header.next = None
    op[].header.state = OpStateCode.SUBMITTED
    op[]._home_waker.wake_header(hdr)


struct ComputeStageOp[
    P: Proactor,
    S: Stage & Movable & Deinitable,
    Out: Movable & Deinitable,
    R: Receiver,
](not Movable, OperationState) where conforms_to(S.I, Movable & Deinitable):
    """Stack-pinned zero-alloc `OperationState` offloading a `Stage` onto Heartbeat.
    """

    var header: IntrusiveOpHeader
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _stop_tok: StopToken
    var _stage: MaybeUninit[Self.S]
    var _arg: MaybeUninit[Self.S.I]
    var _has_input: Bool
    var _result: MaybeUninit[Self.Out]
    var _has_result: Bool
    var _stopped: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(
        out self,
        var stage: Self.S,
        var arg: Self.S.I,
        home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        home_waker: ShardWaker,
        home_shard_id: UInt16,
        var recv: Self.R,
    ):
        comptime assert Self.S.O == Self.Out, "ComputeStageOp output mismatch"
        self.header = IntrusiveOpHeader(
            OpKind.TASK,
            _compute_stage_exec_cb[Self.P, Self.S, Self.Out, Self.R],
            UInt32(0),
        )
        self._home_shard = home_shard
        self._home_waker = home_waker.copy()
        self._home_shard_id = home_shard_id
        self._stop_tok = StopToken()
        self._stage = MaybeUninit[Self.S](stage^)
        self._arg = MaybeUninit[Self.S.I](arg^)
        self._has_input = True
        self._result = MaybeUninit[Self.Out]()
        self._has_result = False
        self._stopped = False
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    def _complete_on_home(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        self.header.state = OpStateCode.DONE
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        if self._stopped:
            r^.set_stopped(worker)
        else:
            self._has_result = False
            var val = self._result.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, val^)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _pin_keep_alive(self_ptr.unsafe_bitcast[NoneType]())
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._has_recv:
                self_ptr[]._stop_tok = (
                    self_ptr[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
        if self_ptr[]._stop_tok.stop_requested():
            self_ptr[]._stopped = True
            self_ptr[]._complete_on_home(worker)
            return
        var hdr_ptr = Pointer(to=self_ptr[].header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self_ptr[].header.state = OpStateCode.SUBMITTED
        self_ptr[]._home_shard[].push_send(hdr_ptr, wake_sibling=True)

    def __deinit__(deinit self):
        if self._has_input:
            self._stage.unsafe_ptr().unsafe_deinit_pointee()
            self._arg.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_result:
            self._result.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._stage^.unsafe_forget()
        self._arg^.unsafe_forget()
        self._result^.unsafe_forget()
        self._recv^.unsafe_forget()


struct ComputeStageSender[
    P: Proactor,
    S: Stage & Movable & Deinitable,
    Out: Movable & Deinitable = S.O,
](ComposableSender, Deinitable, StopAwareSender) where conforms_to(
    S.I, Movable & Deinitable
):
    """Zero-alloc Layer-0 `Sender` offloading a `Stage` onto Perno's Heartbeat pool (`4.2`).

    Never blocks the calling fiber's reactor thread: executes the entire nested
    `|`/`&` compute DAG on the work-stealing pool and resumes on the caller's
    home `CoreShard` via `ShardWaker`.
    """

    comptime Value = Self.Out
    comptime Error = IoError
    comptime OpState[R: Receiver] = ComputeStageOp[Self.P, Self.S, Self.Out, R]

    var _stage: Self.S
    var _arg: Self.S.I
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16

    @inline(.always)
    def __init__(
        out self,
        var stage: Self.S,
        var arg: Self.S.I,
        mut shard: CoreShard[Self.P],
    ):
        comptime assert (
            Self.S.O == Self.Out
        ), "ComputeStageSender output mismatch"
        self._stage = stage^
        self._arg = arg^
        self._home_shard = Pointer(to=shard).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._home_waker = shard.waker()
        self._home_shard_id = shard.shard_id

    @inline(.always)
    def __init__(
        out self,
        var stage: Self.S,
        var arg: Self.S.I,
        shard_ptr: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
    ):
        comptime assert (
            Self.S.O == Self.Out
        ), "ComputeStageSender output mismatch"
        self._stage = stage^
        self._arg = arg^
        self._home_shard = shard_ptr
        self._home_waker = shard_ptr[].waker()
        self._home_shard_id = shard_ptr[].shard_id

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = ComputeStageOp[Self.P, Self.S, Self.Out, R](
            self._stage^,
            self._arg^,
            self._home_shard,
            self._home_waker,
            self._home_shard_id,
            receiver^,
        )


@inline(.always)
def pipeline_sender[
    P: Proactor,
    S: Stage & Movable & Deinitable,
](var stage: S, var arg: S.I, mut shard: CoreShard[P]) -> ComputeStageSender[
    P, S, S.O
] where conforms_to(S.I, Movable & Deinitable):
    """Creates a zero-alloc Layer-0 `ComputeStageSender` offloading `stage(arg)` onto `shard`.
    """
    return ComputeStageSender[P, S, S.O](stage^, arg^, shard)


def _try_compute_stage_resume_cb[
    P: Proactor,
    S: TryStage,
    Out: Movable & Deinitable,
    R: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
) where conforms_to(S.I, Movable & Deinitable):
    var op = hdr.unsafe_bitcast[TryComputeStageOp[P, S, Out, R]]()
    op[]._complete_on_home(worker)


def _try_compute_stage_exec_cb[
    P: Proactor,
    S: TryStage,
    Out: Movable & Deinitable,
    R: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
) where conforms_to(S.I, Movable & Deinitable):
    var op = hdr.unsafe_bitcast[TryComputeStageOp[P, S, Out, R]]()
    if op[]._stop_tok.stop_requested():
        op[]._stopped = True
    elif op[]._has_input:
        op[]._has_input = False
        var stg = op[]._stage.unsafe_ptr().unsafe_take_pointee()
        var arg = op[]._arg.unsafe_ptr().unsafe_take_pointee()
        var exec_shard = op[]._home_shard
        if not worker._is_standalone:
            if case .some(sp) = worker.shard_ptr:
                exec_shard = sp.unsafe_bitcast[CoreShard[P]]()
        var ctx = exec_shard[].make_compute_ctx()
        try:
            var out_val: Out
            if op[]._stop_tok.stop_possible():
                out_val = rebind_var[Out](
                    stg.try_run_cancellable(ctx, arg, op[]._stop_tok)
                )
            else:
                out_val = rebind_var[Out](stg.try_run(ctx, arg))
            op[]._result.unsafe_ptr().unsafe_write(out_val^)
            op[]._has_result = True
        except e:
            comptime if S.E == IoError:
                var ioe = rebind_var[IoError](e^)
                if ioe == IoError.STOPPED:
                    op[]._stopped = True
                else:
                    op[]._err = ioe
                    op[]._has_err = True
            else:
                op[]._err = IoError.IO
                op[]._has_err = True

    if not worker._is_standalone and worker.shard_id == op[]._home_shard_id:
        op[]._complete_on_home(worker)
        return

    op[].header.complete_fn = _try_compute_stage_resume_cb[P, S, Out, R]
    op[].header.next = None
    op[].header.state = OpStateCode.SUBMITTED
    op[]._home_waker.wake_header(hdr)


struct TryComputeStageOp[
    P: Proactor,
    S: TryStage,
    Out: Movable & Deinitable,
    R: Receiver,
](not Movable, OperationState) where conforms_to(S.I, Movable & Deinitable):
    """Stack-pinned zero-alloc `OperationState` offloading a fallible `TryStage`.
    """

    var header: IntrusiveOpHeader
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _stop_tok: StopToken
    var _stage: MaybeUninit[Self.S]
    var _arg: MaybeUninit[Self.S.I]
    var _has_input: Bool
    var _result: MaybeUninit[Self.Out]
    var _has_result: Bool
    var _err: IoError
    var _has_err: Bool
    var _stopped: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(
        out self,
        var stage: Self.S,
        var arg: Self.S.I,
        home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        home_waker: ShardWaker,
        home_shard_id: UInt16,
        var recv: Self.R,
    ):
        comptime assert (
            Self.S.O == Self.Out
        ), "TryComputeStageOp output mismatch"
        self.header = IntrusiveOpHeader(
            OpKind.TASK,
            _try_compute_stage_exec_cb[Self.P, Self.S, Self.Out, Self.R],
            UInt32(0),
        )
        self._home_shard = home_shard
        self._home_waker = home_waker.copy()
        self._home_shard_id = home_shard_id
        self._stop_tok = StopToken()
        self._stage = MaybeUninit[Self.S](stage^)
        self._arg = MaybeUninit[Self.S.I](arg^)
        self._has_input = True
        self._result = MaybeUninit[Self.Out]()
        self._has_result = False
        self._err = IoError.OK
        self._has_err = False
        self._stopped = False
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    def _complete_on_home(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        self.header.state = OpStateCode.DONE
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        if self._stopped:
            r^.set_stopped(worker)
        elif self._has_err:
            r^.set_error(worker, self._err)
        else:
            self._has_result = False
            var val = self._result.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, val^)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _pin_keep_alive(self_ptr.unsafe_bitcast[NoneType]())
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._has_recv:
                self_ptr[]._stop_tok = (
                    self_ptr[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
        if self_ptr[]._stop_tok.stop_requested():
            self_ptr[]._stopped = True
            self_ptr[]._complete_on_home(worker)
            return
        var hdr_ptr = Pointer(to=self_ptr[].header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self_ptr[].header.state = OpStateCode.SUBMITTED
        self_ptr[]._home_shard[].push_send(hdr_ptr, wake_sibling=True)

    def __deinit__(deinit self):
        if self._has_input:
            self._stage.unsafe_ptr().unsafe_deinit_pointee()
            self._arg.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_result:
            self._result.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._stage^.unsafe_forget()
        self._arg^.unsafe_forget()
        self._result^.unsafe_forget()
        self._recv^.unsafe_forget()


struct TryComputeStageSender[
    P: Proactor,
    S: TryStage,
    Out: Movable & Deinitable = S.O,
](ComposableSender, Deinitable, StopAwareSender) where conforms_to(
    S.I, Movable & Deinitable
):
    """Zero-alloc Layer-0 `Sender` offloading a fallible `TryStage` onto Heartbeat.
    """

    comptime Value = Self.Out
    comptime Error = IoError
    comptime OpState[R: Receiver] = TryComputeStageOp[
        Self.P, Self.S, Self.Out, R
    ]

    var _stage: Self.S
    var _arg: Self.S.I
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16

    @inline(.always)
    def __init__(
        out self,
        var stage: Self.S,
        var arg: Self.S.I,
        mut shard: CoreShard[Self.P],
    ):
        comptime assert (
            Self.S.O == Self.Out
        ), "TryComputeStageSender output mismatch"
        self._stage = stage^
        self._arg = arg^
        self._home_shard = Pointer(to=shard).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._home_waker = shard.waker()
        self._home_shard_id = shard.shard_id

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = TryComputeStageOp[Self.P, Self.S, Self.Out, R](
            self._stage^,
            self._arg^,
            self._home_shard,
            self._home_waker,
            self._home_shard_id,
            receiver^,
        )


@inline(.always)
def try_pipeline_sender[
    P: Proactor,
    S: TryStage,
](var stage: S, var arg: S.I, mut shard: CoreShard[P]) -> TryComputeStageSender[
    P, S, S.O
] where conforms_to(S.I, Movable & Deinitable):
    """Creates a zero-alloc Layer-0 `TryComputeStageSender` offloading a fallible `TryStage`.
    """
    return TryComputeStageSender[P, S, S.O](stage^, arg^, shard)


struct _PipeComputeRecv[
    P: Proactor,
    InS: Sender,
    S: Stage & Movable & Deinitable,
    Out: Movable & Deinitable,
    R: Receiver,
](Receiver, StopTokenProvider) where conforms_to(S.I, Movable & Deinitable):
    var _op: MutPointer[
        PipeComputeOp[Self.P, Self.InS, Self.S, Self.Out, Self.R],
        MutUnsafeUntrackedOrigin,
    ]

    @inline(.always)
    def __init__(
        out self,
        op: MutPointer[
            PipeComputeOp[Self.P, Self.InS, Self.S, Self.Out, Self.R],
            MutUnsafeUntrackedOrigin,
        ],
    ):
        self._op = op

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime assert (
            T == Self.S.I
        ), "on_compute input mismatch: upstream Sender.Value must equal Stage.I"
        var typed = rebind_var[Self.S.I](value^)
        PipeComputeOp[
            Self.P, Self.InS, Self.S, Self.Out, Self.R
        ]._on_upstream_value(self._op, typed^, worker)

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        comptime assert (
            E == IoError
        ), "on_compute requires upstream Sender.Error == IoError"
        PipeComputeOp[
            Self.P, Self.InS, Self.S, Self.Out, Self.R
        ]._on_upstream_error(self._op, rebind_var[IoError](err^), worker)

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        PipeComputeOp[
            Self.P, Self.InS, Self.S, Self.Out, Self.R
        ]._on_upstream_stopped(self._op, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return PipeComputeOp[
            Self.P, Self.InS, Self.S, Self.Out, Self.R
        ]._get_stop_token(self._op)


struct PipeComputeOp[
    P: Proactor,
    InS: Sender,
    S: Stage & Movable & Deinitable,
    Out: Movable & Deinitable,
    R: Receiver,
](not Movable, OperationState) where conforms_to(S.I, Movable & Deinitable):
    """Pinned zero-allocation op chaining an async `Sender` into a parallel Heartbeat `Stage`.
    """

    comptime _UpOp = Self.InS.OpState[
        _PipeComputeRecv[Self.P, Self.InS, Self.S, Self.Out, Self.R]
    ]
    comptime _CompOp = ComputeStageOp[Self.P, Self.S, Self.Out, Self.R]

    var _up_op: PinnedSlot[Self._UpOp]
    var _has_up: Bool
    var _comp_op: PinnedSlot[Self._CompOp]
    var _has_comp: Bool
    var _stage: MaybeUninit[Self.S]
    var _has_stage: Bool
    var _shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(
        out self,
        var stage: Self.S,
        shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        var recv: Self.R,
    ):
        self._up_op = PinnedSlot[Self._UpOp]()
        self._has_up = False
        self._comp_op = PinnedSlot[Self._CompOp]()
        self._has_comp = False
        self._stage = MaybeUninit[Self.S](stage^)
        self._has_stage = True
        self._shard = shard
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    def init_upstream(mut self, var upstream: Self.InS):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var st_u = MaybeUninit[Self.InS](upstream^)
        var st_r = MaybeUninit[
            _PipeComputeRecv[Self.P, Self.InS, Self.S, Self.Out, Self.R]
        ](
            _PipeComputeRecv[Self.P, Self.InS, Self.S, Self.Out, Self.R](
                self_ptr
            )
        )
        var up = st_u.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var rp = st_r.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def _mk() {imm up, imm rp} -> Self._UpOp:
            return up.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        self_ptr[]._up_op.unsafe_write(init_with=_mk)
        self_ptr[]._has_up = True
        st_u^.unsafe_forget()
        st_r^.unsafe_forget()

    @inline(.always)
    def start(mut self, mut worker: WorkerHandle):
        if self._has_up:
            self._up_op.unsafe_assume_init().start(worker)

    @staticmethod
    @inline(.always)
    def _get_stop_token(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin]
    ) -> StopToken:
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
    def _on_upstream_value(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin],
        var val: Self.S.I,
        mut worker: WorkerHandle,
    ):
        if not sp[]._has_stage or not sp[]._has_recv:
            return
        sp[]._has_stage = False
        sp[]._has_recv = False
        var stg = sp[]._stage.unsafe_ptr().unsafe_take_pointee()
        var snd = MaybeUninit[ComputeStageSender[Self.P, Self.S, Self.Out]](
            ComputeStageSender[Self.P, Self.S, Self.Out](
                stg^, val^, sp[]._shard
            )
        )
        var s_p = snd.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var r_p = (
            sp[]
            ._recv.unsafe_ptr()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

        def _mk_comp() {imm s_p, imm r_p} -> Self._CompOp:
            return s_p.unsafe_take_pointee().connect(r_p.unsafe_take_pointee())

        sp[]._comp_op.unsafe_write(init_with=_mk_comp)
        sp[]._has_comp = True
        snd^.unsafe_forget()
        sp[]._comp_op.unsafe_assume_init().start(worker)

    @staticmethod
    def _on_upstream_error(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin],
        err: IoError,
        mut worker: WorkerHandle,
    ):
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_error(worker, err)

    @staticmethod
    def _on_upstream_stopped(
        sp: MutPointer[Self, MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
    ):
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_stopped(worker)

    def __deinit__(deinit self):
        if self._has_comp:
            self._comp_op^.unsafe_deinit()
        else:
            self._comp_op^.unsafe_forget()
        if self._has_up:
            self._up_op^.unsafe_deinit()
        else:
            self._up_op^.unsafe_forget()
        if self._has_stage:
            self._stage.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._stage^.unsafe_forget()
        self._recv^.unsafe_forget()


struct PipeComputeSender[
    P: Proactor,
    InS: Sender,
    S: Stage & Movable & Deinitable,
    Out: Movable & Deinitable = S.O,
](
    ComposableSender,
    Deinitable where conforms_to(InS, Deinitable),
    StopAwareSender where conforms_to(InS, StopAwareSender),
) where conforms_to(
    S.I, Movable & Deinitable
):
    """Unified async I/O -> Heartbeat parallel compute `Sender` (`io_sender | on_compute(stage^, shard)`).
    """

    comptime Value = Self.Out
    comptime Error = IoError
    comptime OpState[R: Receiver] = PipeComputeOp[
        Self.P, Self.InS, Self.S, Self.Out, R
    ]

    var _upstream: Self.InS
    var _stage: Self.S
    var _shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        var upstream: Self.InS,
        var stage: Self.S,
        shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
    ):
        comptime assert Self.InS.Value == Self.S.I, (
            "on_compute pipe mismatch: upstream Sender "
            + reflect[Self.InS].name()
            + " yields "
            + reflect[Self.InS.Value].name()
            + ", but Stage "
            + reflect[Self.S].name()
            + " expects "
            + reflect[Self.S.I].name()
        )
        comptime assert (
            Self.InS.Error == IoError
        ), "on_compute requires upstream Sender.Error == IoError"
        comptime assert (
            Self.S.O == Self.Out
        ), "PipeComputeSender output mismatch"
        self._upstream = upstream^
        self._stage = stage^
        self._shard = shard

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._stage^, self._shard, receiver^)
        op.init_upstream(self._upstream^)


struct ComputeStageAdaptor[
    P: Proactor,
    S: Stage & Movable & Deinitable,
    Out: Movable & Deinitable = S.O,
](Deinitable, SenderAdaptor) where conforms_to(S.I, Movable & Deinitable):
    """Pipeable `SenderAdaptor` bridging Layer-0 I/O senders directly into parallel compute stages.
    """

    comptime OutSender[InS: Sender] = PipeComputeSender[
        Self.P, InS, Self.S, Self.Out
    ]

    var _stage: Self.S
    var _shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(out self, var stage: Self.S, mut shard: CoreShard[Self.P]):
        comptime assert (
            Self.S.O == Self.Out
        ), "ComputeStageAdaptor output mismatch"
        self._stage = stage^
        self._shard = Pointer(to=shard).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

    @inline(.always)
    def apply[InS: Sender](deinit self, var sender: InS) -> Self.OutSender[InS]:
        return PipeComputeSender[Self.P, InS, Self.S, Self.Out](
            sender^, self._stage^, self._shard
        )


@inline(.always)
def on_compute[
    P: Proactor,
    S: Stage & Movable & Deinitable,
](var stage: S, mut shard: CoreShard[P]) -> ComputeStageAdaptor[
    P, S, S.O
] where conforms_to(S.I, Movable & Deinitable):
    """Creates a pipeable Layer-0 adaptor running `stage` on Perno's Heartbeat compute pool (`4.2`).
    """
    return ComputeStageAdaptor[P, S, S.O](stage^, shard)
