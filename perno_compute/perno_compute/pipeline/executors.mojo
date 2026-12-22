"""Zero-cost pluggable execution strategies for Perno compute pipelines.

All execution handles are passed explicitly in registers (zero ambient TLS, `LD-5`):
  - `InlineExecutor`: Sequential zero-overhead execution (`IS_PARALLEL=False`, `IS_TRACING=False`).
  - `HeartbeatExecutor`: Parallel fork-join / parallel-for / parallel-reduce directly on
    Perno's Heartbeat `ComputeCtx` (`IS_PARALLEL=True`, `IS_TRACING=False`).
  - `TracingExecutor` (`Tracing`): Wraps any `PipelineExecutor` with `IS_TRACING=True`,
    recording monotonic nanosecond spans via `CalibratedClock.now_ns()` and lock-free
    per-branch `BranchTraceBuffer` stack capture during parallel `&` / `Zip` fan-outs.
  - `BranchTracingExecutor`: Internal branch-local tracing executor owned exclusively by
    one parallel branch during `fork_join` (zero mutexes, zero atomics).
"""

from std.atomic import Atomic
from std.builtin.rebind import rebind_var
from std.collections import List
from std.memory import MutOpaquePointer, MutPointer, Pointer

from perno.core.stop import StopToken
from perno.mem.clock import CalibratedClock
from perno.sched.heartbeat import (
    ComputeCtx,
    parallel_for_chunks as _hb_parallel_for_chunks,
    parallel_for_pure as _hb_parallel_for_pure,
    parallel_reduce as _hb_parallel_reduce,
)
from perno_compute.pipeline._util import _pin_keep_alive
from perno_compute.pipeline.tracing import (
    BranchTraceBuffer,
    TraceReport,
    TraceSpan,
)


# ===-----------------------------------------------------------------------===#
# Heartbeat N-Way Fork-Join Helper
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _ForkRange(Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int
    var raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]


def _hb_fork_range_step[
    branch_fn: def(
        Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
    ) thin -> None
](mut ctx: ComputeCtx, r: _ForkRange) -> Int:
    if r.hi - r.lo <= 1:
        branch_fn(r.lo, r.raw_ctx, ctx)
        return 0
    var mid = r.lo + (r.hi - r.lo) // 2
    _ = ctx.join_recurse(
        _hb_fork_range_step[branch_fn],
        _ForkRange(r.lo, mid, r.raw_ctx),
        _ForkRange(mid, r.hi, r.raw_ctx),
    )
    return 0


@inline(.always)
def _hb_fork_join[
    N: Int,
    branch_fn: def(
        Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
    ) thin -> None,
](mut ctx: ComputeCtx, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    """Executes `N` branches via Perno Heartbeat `join_pure` / `join_recurse`.
    """
    comptime if N <= 0:
        return
    elif N == 1:
        branch_fn(0, raw_ctx, ctx)
    elif N == 2:

        def _left(mut c: ComputeCtx) {imm raw_ctx} -> Int:
            branch_fn(0, raw_ctx, c)
            return 0

        def _right(mut c: ComputeCtx) {imm raw_ctx} -> Int:
            branch_fn(1, raw_ctx, c)
            return 0

        _ = ctx.join_pure(_left, _right)
    else:
        _ = _hb_fork_range_step[branch_fn](ctx, _ForkRange(0, N, raw_ctx))


@inline(.always)
def _hb_pfor[
    range_fn: def(
        Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
    ) thin -> None
](
    mut ctx: ComputeCtx,
    total: Int,
    min_chunk: Int,
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
):
    if total <= 0:
        return
    var eff = min_chunk if min_chunk > 0 else 1

    def _chunk(mut c: ComputeCtx, lo: Int, hi: Int) {imm raw_ctx}:
        range_fn(lo, hi, raw_ctx, c)

    _hb_parallel_for_pure(ctx, 0, total, eff, _chunk)


# ===-----------------------------------------------------------------------===#
# PipelineExecutor Trait
# ===-----------------------------------------------------------------------===#


trait PipelineExecutor:
    """Zero-cost compile-time execution and tracing policy for Perno pipelines.

    Default `IS_TRACING = False` guarantees that `comptime if E.IS_TRACING:`
    dead-code-eliminates 100% of `CalibratedClock` and span-capture logic on
    untraced executions.
    """

    comptime IS_PARALLEL: Bool
    """Whether parallel `&`, `Zip`, `Map`, and `Reduce` dispatch concurrently."""
    comptime IS_TRACING: Bool = False
    """Whether per-stage `CalibratedClock` spans are captured (100% DCE when `False`)."""
    comptime IS_CANCELLABLE: Bool = False
    """Whether cooperative `StopToken` cancellation checks are emitted (100% DCE when `False`)."""
    comptime UntracedExec: PipelineExecutor & Movable & Deinitable
    """Underlying untraced executor type (used by `Named` on executor-backed 1-node stages)."""

    @inline(.always)
    def is_cancelled(self) -> Bool:
        """Returns `True` if cancellation has been requested (`False` when `not IS_CANCELLABLE`).
        """
        return False

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        """Returns this executor's `StopToken` (empty when `not IS_CANCELLABLE`).
        """
        return StopToken()

    def as_untraced(mut self) -> Self.UntracedExec:
        """Returns an untraced executor sharing this executor's compute backend.
        """
        ...

    def fork_join[
        N: Int,
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
        """Execute `N` parallel branches `0 .. N-1` and join before returning.
        """
        ...

    def parallel_for[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        """Execute `[0, total)` across workers in chunks of at least `min_chunk`.
        """
        ...

    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
    ) -> T:
        """Execute a parallel map-reduce over `[start, end)`."""
        ...

    def clock(self) -> CalibratedClock:
        """Returns the `CalibratedClock` used for tracing (only called when `IS_TRACING`).
        """
        ...

    def worker_id(self) -> UInt16:
        """Returns the current worker shard ID (`0` for inline execution)."""
        ...

    def trace_depth(self) -> UInt16:
        """Returns current parallel nesting depth for span reporting."""
        ...

    def on_stage_start(mut self, name: StaticString) -> UInt64:
        """Hook invoked before stage execution (only called when `IS_TRACING`).
        """
        ...

    def on_stage_end(mut self, name: StaticString, start_ns: UInt64):
        """Hook invoked after stage execution (only called when `IS_TRACING`).
        """
        ...

    def record_span(mut self, span: TraceSpan):
        """Records a pre-measured span (only called when `IS_TRACING`)."""
        ...

    def merge_branch_spans(mut self, ref buf: BranchTraceBuffer):
        """Flushes a completed parallel branch buffer after join (`IS_TRACING`).
        """
        ...

    def fork_join_raises[
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]) raises:
        """Executes 2 raising parallel branches `0` and `1` with safe unwind drain.
        """
        ...

    def parallel_for_raises[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises:
        """Executes raising chunks over `[0, total)` with safe unwind drain."""
        ...


# ===-----------------------------------------------------------------------===#
# InlineExecutor (Sequential, Zero-Alloc, Zero-Overhead)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct InlineExecutor(
    Copyable, Defaultable, Movable, PipelineExecutor, TrivialRegisterPassable
):
    """Deterministic single-threaded zero-overhead executor (`IS_PARALLEL=False`, `IS_TRACING=False`).
    """

    comptime IS_PARALLEL: Bool = False
    comptime IS_TRACING: Bool = False
    comptime UntracedExec = InlineExecutor

    @inline(.always)
    def as_untraced(mut self) -> InlineExecutor:
        return InlineExecutor()

    def fork_join[
        N: Int,
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
        var hb = Atomic[UInt8](0)
        var ss = Atomic[UInt](0)
        var hb_p = Pointer(to=hb).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var ss_p = Pointer(to=ss).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        _pin_keep_alive(hb_p.unsafe_bitcast[NoneType]())
        _pin_keep_alive(ss_p.unsafe_bitcast[NoneType]())
        var ctx = ComputeCtx(hb_p, ss_p)
        comptime for i in range(N):
            branch_fn(i, raw_ctx, ctx)
        _ = hb
        _ = ss

    def parallel_for[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        if total <= 0:
            return
        var hb = Atomic[UInt8](0)
        var ss = Atomic[UInt](0)
        var hb_p = Pointer(to=hb).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var ss_p = Pointer(to=ss).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        _pin_keep_alive(hb_p.unsafe_bitcast[NoneType]())
        _pin_keep_alive(ss_p.unsafe_bitcast[NoneType]())
        var ctx = ComputeCtx(hb_p, ss_p)
        range_fn(0, total, raw_ctx, ctx)
        _ = hb
        _ = ss

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
    ) -> T:
        if end <= start:
            return identity.copy()
        return map_chunk(start, end)

    @inline(.always)
    def clock(self) -> CalibratedClock:
        return CalibratedClock()

    @inline(.always)
    def worker_id(self) -> UInt16:
        return UInt16(0)

    @inline(.always)
    def trace_depth(self) -> UInt16:
        return UInt16(0)

    @inline(.always)
    def on_stage_start(mut self, name: StaticString) -> UInt64:
        return UInt64(0)

    @inline(.always)
    def on_stage_end(mut self, name: StaticString, start_ns: UInt64):
        pass

    @inline(.always)
    def record_span(mut self, span: TraceSpan):
        pass

    @inline(.always)
    def merge_branch_spans(mut self, ref buf: BranchTraceBuffer):
        pass

    def fork_join_raises[
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]) raises:
        var hb = Atomic[UInt8](0)
        var ss = Atomic[UInt](0)
        var hb_p = Pointer(to=hb).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var ss_p = Pointer(to=ss).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        _pin_keep_alive(hb_p.unsafe_bitcast[NoneType]())
        _pin_keep_alive(ss_p.unsafe_bitcast[NoneType]())
        var ctx = ComputeCtx(hb_p, ss_p)
        branch_fn(0, raw_ctx, ctx)
        branch_fn(1, raw_ctx, ctx)
        _ = hb
        _ = ss

    def parallel_for_raises[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises:
        if total <= 0:
            return
        var hb = Atomic[UInt8](0)
        var ss = Atomic[UInt](0)
        var hb_p = Pointer(to=hb).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var ss_p = Pointer(to=ss).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        _pin_keep_alive(hb_p.unsafe_bitcast[NoneType]())
        _pin_keep_alive(ss_p.unsafe_bitcast[NoneType]())
        var ctx = ComputeCtx(hb_p, ss_p)
        range_fn(0, total, raw_ctx, ctx)
        _ = hb
        _ = ss


# ===-----------------------------------------------------------------------===#
# HeartbeatExecutor (Parallel on ComputeCtx, Zero-Alloc, Zero-Tracing Overhead)
# ===-----------------------------------------------------------------------===#


struct HeartbeatExecutor[origin: MutOrigin](
    Copyable, Movable, PipelineExecutor, TrivialRegisterPassable
):
    """Parallel compute executor backed directly by a borrowed Perno `ComputeCtx`.

    Incurs zero heap allocations and 100% compile-time DCE of all tracing logic
    (`IS_TRACING = False`).
    """

    comptime IS_PARALLEL: Bool = True
    comptime IS_TRACING: Bool = False
    comptime UntracedExec = HeartbeatExecutor[Self.origin]

    var ctx: MutPointer[ComputeCtx, Self.origin]

    @inline(.always)
    def __init__(out self, ref[Self.origin] ctx: ComputeCtx):
        self.ctx = Pointer(to=ctx)

    @inline(.always)
    def as_untraced(mut self) -> HeartbeatExecutor[Self.origin]:
        return HeartbeatExecutor[Self.origin](self.ctx[])

    @inline(.always)
    def fork_join[
        N: Int,
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
        _hb_fork_join[N, branch_fn](self.ctx[], raw_ctx)

    @inline(.always)
    def parallel_for[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        _hb_pfor[range_fn](self.ctx[], total, min_chunk, raw_ctx)

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
    ) -> T:
        return _hb_parallel_reduce(
            self.ctx[], start, end, min_chunk, identity, map_chunk, combine
        )

    @inline(.always)
    def clock(self) -> CalibratedClock:
        return CalibratedClock()

    @inline(.always)
    def worker_id(self) -> UInt16:
        return self.ctx[].worker_id

    @inline(.always)
    def trace_depth(self) -> UInt16:
        return UInt16(0)

    @inline(.always)
    def on_stage_start(mut self, name: StaticString) -> UInt64:
        return UInt64(0)

    @inline(.always)
    def on_stage_end(mut self, name: StaticString, start_ns: UInt64):
        pass

    @inline(.always)
    def record_span(mut self, span: TraceSpan):
        pass

    @inline(.always)
    def merge_branch_spans(mut self, ref buf: BranchTraceBuffer):
        pass

    def fork_join_raises[
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]) raises:
        def _left(mut c: ComputeCtx) raises {imm raw_ctx} -> Int:
            branch_fn(0, raw_ctx, c)
            return 0

        def _right(mut c: ComputeCtx) raises {imm raw_ctx} -> Int:
            branch_fn(1, raw_ctx, c)
            return 0

        _ = self.ctx[].join(_left, _right)

    def parallel_for_raises[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises:
        if total <= 0:
            return
        var eff = min_chunk if min_chunk > 0 else 1

        def _chunk(mut c: ComputeCtx, lo: Int, hi: Int) raises {imm raw_ctx}:
            range_fn(lo, hi, raw_ctx, c)

        _hb_parallel_for_chunks(self.ctx[], 0, total, eff, _chunk)


# ===-----------------------------------------------------------------------===#
# BranchTracingExecutor (Lock-Free Per-Branch Stack Capture During Parallel &)
# ===-----------------------------------------------------------------------===#


struct BranchTracingExecutor[ctx_origin: MutOrigin, buf_origin: MutOrigin](
    Copyable, Movable, PipelineExecutor, TrivialRegisterPassable
):
    """Lock-free branch-local tracing executor for a single parallel `&` / `Zip` branch.

    Records all leaf and nested sub-stage spans directly into the branch's
    private stack-resident `BranchTraceBuffer` using `CalibratedClock.now_ns()`,
    eliminating all mutex contention on Heartbeat worker threads.
    """

    comptime IS_PARALLEL: Bool = True
    comptime IS_TRACING: Bool = True
    comptime UntracedExec = HeartbeatExecutor[Self.ctx_origin]

    var ctx: MutPointer[ComputeCtx, Self.ctx_origin]
    var _clock: CalibratedClock
    var _buf: MutPointer[BranchTraceBuffer, Self.buf_origin]
    var _depth: UInt16

    @inline(.always)
    def __init__(
        out self,
        ref[Self.ctx_origin] ctx: ComputeCtx,
        clock: CalibratedClock,
        buf: MutPointer[BranchTraceBuffer, Self.buf_origin],
        depth: UInt16,
    ):
        self.ctx = Pointer(to=ctx)
        self._clock = clock
        self._buf = buf
        self._depth = depth

    @inline(.always)
    def as_untraced(mut self) -> HeartbeatExecutor[Self.ctx_origin]:
        return HeartbeatExecutor[Self.ctx_origin](self.ctx[])

    @inline(.always)
    def fork_join[
        N: Int,
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
        _hb_fork_join[N, branch_fn](self.ctx[], raw_ctx)

    @inline(.always)
    def parallel_for[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        _hb_pfor[range_fn](self.ctx[], total, min_chunk, raw_ctx)

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
    ) -> T:
        return _hb_parallel_reduce(
            self.ctx[], start, end, min_chunk, identity, map_chunk, combine
        )

    @inline(.always)
    def clock(self) -> CalibratedClock:
        return self._clock

    @inline(.always)
    def worker_id(self) -> UInt16:
        return self.ctx[].worker_id

    @inline(.always)
    def trace_depth(self) -> UInt16:
        return self._depth

    @inline(.always)
    def on_stage_start(mut self, name: StaticString) -> UInt64:
        return self._clock.now_ns()

    @inline(.always)
    def on_stage_end(mut self, name: StaticString, start_ns: UInt64):
        var end_ns = self._clock.now_ns()
        self._buf[].push(
            TraceSpan(name, start_ns, end_ns, self.ctx[].worker_id, self._depth)
        )

    @inline(.always)
    def record_span(mut self, span: TraceSpan):
        self._buf[].push(span)

    @inline(.always)
    def merge_branch_spans(mut self, ref buf: BranchTraceBuffer):
        buf.flush_into_buffer(self._buf[])

    def fork_join_raises[
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]) raises:
        def _left(mut c: ComputeCtx) raises {imm raw_ctx} -> Int:
            branch_fn(0, raw_ctx, c)
            return 0

        def _right(mut c: ComputeCtx) raises {imm raw_ctx} -> Int:
            branch_fn(1, raw_ctx, c)
            return 0

        _ = self.ctx[].join(_left, _right)

    def parallel_for_raises[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises:
        if total <= 0:
            return
        var eff = min_chunk if min_chunk > 0 else 1

        def _chunk(mut c: ComputeCtx, lo: Int, hi: Int) raises {imm raw_ctx}:
            range_fn(lo, hi, raw_ctx, c)

        _hb_parallel_for_chunks(self.ctx[], 0, total, eff, _chunk)


# ===-----------------------------------------------------------------------===#
# TracingExecutor (`Tracing` Policy Wrapper, `IS_TRACING = True`)
# ===-----------------------------------------------------------------------===#


struct TracingExecutor[
    Inner: PipelineExecutor & Movable & Deinitable = InlineExecutor
](Movable, PipelineExecutor, Writable):
    """Opt-in tracing policy wrapping any `PipelineExecutor` (`IS_TRACING = True`).

    Captures per-stage monotonic nanosecond spans via Perno's `CalibratedClock`
    and merges lock-free per-branch stack buffers after parallel `&` / `Zip`
    joins in deterministic branch order.
    """

    comptime IS_PARALLEL: Bool = Self.Inner.IS_PARALLEL
    comptime IS_TRACING: Bool = True
    comptime IS_CANCELLABLE: Bool = Self.Inner.IS_CANCELLABLE
    comptime UntracedExec = Self.Inner.UntracedExec

    var inner: Self.Inner
    var _clock: CalibratedClock
    var spans: List[TraceSpan]

    def __init__(out self, var inner: Self.Inner, capacity: Int = 0):
        self.inner = inner^
        self._clock = CalibratedClock()
        self.spans = List[TraceSpan](capacity=capacity)

    def __init__(
        out self,
        var inner: Self.Inner,
        clock: CalibratedClock,
        capacity: Int = 0,
    ):
        self.inner = inner^
        self._clock = clock
        self.spans = List[TraceSpan](capacity=capacity)

    def __init__(
        out self, capacity: Int = 0
    ) where Self.Inner == InlineExecutor:
        self.inner = rebind_var[Self.Inner](InlineExecutor())
        self._clock = CalibratedClock()
        self.spans = List[TraceSpan](capacity=capacity)

    @inline(.always)
    def is_cancelled(self) -> Bool:
        return self.inner.is_cancelled()

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self.inner.get_stop_token()

    @inline(.always)
    def as_untraced(mut self) -> Self.Inner.UntracedExec:
        return self.inner.as_untraced()

    @inline(.always)
    def fork_join[
        N: Int,
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
        self.inner.fork_join[N, branch_fn](raw_ctx)

    @inline(.always)
    def parallel_for[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        self.inner.parallel_for[range_fn](total, min_chunk, raw_ctx)

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
    ) -> T:
        return self.inner.parallel_reduce(
            start, end, min_chunk, identity, map_chunk, combine
        )

    @inline(.always)
    def clock(self) -> CalibratedClock:
        return self._clock

    @inline(.always)
    def worker_id(self) -> UInt16:
        return self.inner.worker_id()

    @inline(.always)
    def trace_depth(self) -> UInt16:
        return UInt16(0)

    @inline(.always)
    def on_stage_start(mut self, name: StaticString) -> UInt64:
        return self._clock.now_ns()

    @inline(.always)
    def on_stage_end(mut self, name: StaticString, start_ns: UInt64):
        var end_ns = self._clock.now_ns()
        self.spans.append(
            TraceSpan(name, start_ns, end_ns, self.inner.worker_id(), UInt16(0))
        )

    @inline(.always)
    def record_span(mut self, span: TraceSpan):
        self.spans.append(span)

    @inline(.always)
    def merge_branch_spans(mut self, ref buf: BranchTraceBuffer):
        buf.flush_into(self.spans)

    def fork_join_raises[
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]) raises:
        self.inner.fork_join_raises[branch_fn](raw_ctx)

    def parallel_for_raises[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises:
        self.inner.parallel_for_raises[range_fn](total, min_chunk, raw_ctx)

    def clear(mut self):
        """Clears all previously recorded spans."""
        self.spans.clear()

    @inline(.always)
    def span_count(self) -> Int:
        return len(self.spans)

    def total_duration_ns(self) -> UInt64:
        var total = UInt64(0)
        for i in range(len(self.spans)):
            total += self.spans[i].duration_ns()
        return total

    def wall_duration_ns(self) -> UInt64:
        var n = len(self.spans)
        if n == 0:
            return UInt64(0)
        var min_s = self.spans[0].start_ns
        var max_e = self.spans[0].end_ns
        for i in range(1, n):
            var s = self.spans[i].start_ns
            var e = self.spans[i].end_ns
            if s < min_s:
                min_s = s
            if e > max_e:
                max_e = e
        if max_e >= min_s:
            return max_e - min_s
        return UInt64(0)

    def to_report(self) -> TraceReport:
        """Returns a copied `TraceReport` snapshot of collected spans."""
        return TraceReport(self.spans.copy())

    def take_report(deinit self) -> TraceReport:
        """Consumes this executor and returns the collected `TraceReport`."""
        return TraceReport(self.spans^)

    def format_trace(self) -> String:
        """Formats all recorded spans as a human-readable multi-line report."""
        return String(self)

    def format_report(self) -> String:
        """Alias for `format_trace()`."""
        return String(self)

    def write_to(self, mut writer: Some[Writer]):
        var n = len(self.spans)
        writer.write(
            "PipelineTrace(spans=",
            n,
            ", total=",
            self.total_duration_ns(),
            "ns, wall=",
            self.wall_duration_ns(),
            "ns)",
        )
        for i in range(n):
            writer.write("\n  ")
            self.spans[i].write_to(writer)


comptime Tracing = TracingExecutor
"""Shorthand policy alias for `TracingExecutor`."""


def tracing[
    Inner: PipelineExecutor & Movable & Deinitable
](var inner: Inner, capacity: Int = 0) -> TracingExecutor[Inner]:
    """Wraps any `PipelineExecutor` in a `TracingExecutor` (`IS_TRACING = True`).
    """
    return TracingExecutor[Inner](inner^, capacity=capacity)


# ===-----------------------------------------------------------------------===#
# CancellableExecutor (Comptime-Gated `IS_CANCELLABLE = True`, 0-Cost Default)
# ===-----------------------------------------------------------------------===#


struct CancellableExecutor[Inner: PipelineExecutor & Movable & Deinitable](
    Movable, PipelineExecutor
):
    """Wraps any `PipelineExecutor` with cooperative `StopToken` cancellation (`4.1`).

    Sets `IS_CANCELLABLE = True` while preserving `Inner.IS_PARALLEL` and
    `Inner.IS_TRACING`. Non-cancellable executors keep `IS_CANCELLABLE = False`,
    so cancellation checks are 100% dead-code eliminated on hot paths.
    """

    comptime IS_PARALLEL: Bool = Self.Inner.IS_PARALLEL
    comptime IS_TRACING: Bool = Self.Inner.IS_TRACING
    comptime IS_CANCELLABLE: Bool = True
    comptime UntracedExec = CancellableExecutor[Self.Inner.UntracedExec]

    var inner: Self.Inner
    var stop_token: StopToken

    @inline(.always)
    def __init__(out self, var inner: Self.Inner, stop_token: StopToken):
        self.inner = inner^
        self.stop_token = stop_token.copy()

    @inline(.always)
    def is_cancelled(self) -> Bool:
        return self.stop_token.stop_requested()

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self.stop_token.copy()

    @inline(.always)
    def as_untraced(mut self) -> Self.UntracedExec:
        return CancellableExecutor[Self.Inner.UntracedExec](
            self.inner.as_untraced(), self.stop_token
        )

    @inline(.always)
    def fork_join[
        N: Int,
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
        self.inner.fork_join[N, branch_fn](raw_ctx)

    @inline(.always)
    def parallel_for[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        self.inner.parallel_for[range_fn](total, min_chunk, raw_ctx)

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
    ) -> T:
        return self.inner.parallel_reduce(
            start, end, min_chunk, identity, map_chunk, combine
        )

    @inline(.always)
    def clock(self) -> CalibratedClock:
        return self.inner.clock()

    @inline(.always)
    def worker_id(self) -> UInt16:
        return self.inner.worker_id()

    @inline(.always)
    def trace_depth(self) -> UInt16:
        return self.inner.trace_depth()

    @inline(.always)
    def on_stage_start(mut self, name: StaticString) -> UInt64:
        return self.inner.on_stage_start(name)

    @inline(.always)
    def on_stage_end(mut self, name: StaticString, start_ns: UInt64):
        self.inner.on_stage_end(name, start_ns)

    @inline(.always)
    def record_span(mut self, span: TraceSpan):
        self.inner.record_span(span)

    @inline(.always)
    def merge_branch_spans(mut self, ref buf: BranchTraceBuffer):
        self.inner.merge_branch_spans(buf)

    @inline(.always)
    def fork_join_raises[
        branch_fn: def(
            Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](mut self, raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]) raises:
        self.inner.fork_join_raises[branch_fn](raw_ctx)

    @inline(.always)
    def parallel_for_raises[
        range_fn: def(
            Int, Int, MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
        ) thin raises -> None,
    ](
        mut self,
        total: Int,
        min_chunk: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises:
        self.inner.parallel_for_raises[range_fn](total, min_chunk, raw_ctx)


@inline(.always)
def cancellable[
    Inner: PipelineExecutor & Movable & Deinitable
](var inner: Inner, stop_token: StopToken) -> CancellableExecutor[Inner]:
    """Wraps any `PipelineExecutor` in a `CancellableExecutor` (`IS_CANCELLABLE = True`).
    """
    return CancellableExecutor[Inner](inner^, stop_token)
