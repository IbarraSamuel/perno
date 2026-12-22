"""Dataflow combinators for Perno compute pipelines (`Id`, `Select`, `Spread`, `Zip`, `Branch`, `Map`, `Reduce`, `MapReduce`).

All parallel combinators (`Zip`, `Map`, `Reduce`, `MapReduce`) execute directly
on Perno's Heartbeat compute pool (`ComputeCtx` / `join_pure` / `parallel_for_pure`
/ `parallel_reduce`) with zero ambient TLS (`LD-5`) and 100% compile-time tracing
DCE when `E.IS_TRACING == False`.
"""

from std.builtin.rebind import downcast, rebind_var
from std.collections import List
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.reflection import reflect

from perno.mem.clock import CalibratedClock
from perno.sched.heartbeat import ComputeCtx

from perno_compute.pipeline._util import _pin_keep_alive, _uninit
from perno_compute.pipeline.executors import (
    BranchTracingExecutor,
    HeartbeatExecutor,
    InlineExecutor,
    PipelineExecutor,
)
from perno_compute.pipeline.introspect import GraphBuilder
from perno_compute.pipeline.stages import (
    ComposableStage,
    Stage,
    StageToOut,
    StageToPtr,
    _MaxDepth,
    _SumGroupCount,
    _SumMaxFanout,
    _SumNodeCount,
    _init_branch_bufs,
)
from perno_compute.pipeline.tracing import BranchTraceBuffer


comptime _CopyMovVal = Copyable & Deinitable


# ===-----------------------------------------------------------------------===#
# Id (Identity Stage)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct Id[T: _CopyMovVal](ComposableStage, Copyable, Defaultable, Movable):
    """Identity stage returning a copy of its input unchanged (`T -> T`)."""

    comptime I = Self.T
    comptime O = Self.T

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return arg.copy()


def identity[T: _CopyMovVal]() -> Id[T]:
    """Creates an identity stage for type `T`."""
    return Id[T]()


# ===-----------------------------------------------------------------------===#
# Select (Tuple Element Projection)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct Select[Idx: Int, *Ts: _CopyMovVal](
    ComposableStage, Copyable, Defaultable, Movable
) where (Idx >= 0 and Idx < Ts.length):
    """Extracts element `Idx` from a `Tuple[*Ts]` (`Tuple[*Ts] -> Ts[Idx]`)."""

    comptime I = Tuple[*Self.Ts]
    comptime O = Self.Ts[Self.Idx]

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return arg[Self.Idx].copy()


def select[
    Idx: Int, *Ts: _CopyMovVal
]() -> Select[Idx, *Ts] where Idx >= 0 and Idx < Ts.length:
    """Creates a tuple projection stage extracting element `Idx`."""
    return Select[Idx, *Ts]()


# ===-----------------------------------------------------------------------===#
# Spread (Origin-Safe Tuple Unpacking Adapter — Zero MutUnsafeAnyOrigin!)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _call_unpacked_tuple[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
](func: def(*args: *ArgTypes) thin -> Out, arg: Tuple[*ArgTypes],) -> Out:
    """Unpacks `arg` into `func(*args)` using an origin-tracked `VariadicPack`.
    """
    comptime Orig = origin_of(arg)
    comptime ToPtr[T: Movable & Deinitable]: ImplicitlyCopyable & Deinitable = (
        Pointer[T, Orig]
    )
    var pointers = _uninit[Tuple[*ArgTypes.Map[ToPtr]()]]()
    comptime for i in range(ArgTypes.length):
        pointers[i] = rebind[type_of(pointers[i])](Pointer(to=arg[i]))

    comptime BorrowedPack = VariadicPack[
        origin=Orig,
        element_trait=Movable & Deinitable,
        False,
        *ArgTypes,
    ]
    var pack = BorrowedPack(
        __mlir_op.`lit.ref.pack.from_pointer_pack`[
            _type=BorrowedPack._mlir_type
        ](pointers._mlir_value)
    )
    return func(*pack)


@fieldwise_init("implicit")
struct Spread[
    Out: Movable & Deinitable,
    *ArgTypes: Movable & Deinitable,
](ComposableStage, Copyable, Movable):
    """Unpacks a `Tuple[*ArgTypes]` into a multi-argument thin function."""

    comptime I = Tuple[*Self.ArgTypes]
    comptime O = Self.Out

    var func: def(*args: *Self.ArgTypes) thin -> Self.Out

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return _call_unpacked_tuple(self.func, arg)


def spread[
    Out: Movable & Deinitable,
    *ArgTypes: Movable & Deinitable,
](func: def(*args: *ArgTypes) thin -> Out) -> Spread[Out, *ArgTypes]:
    """Lifts a multi-argument function into a `ComposableStage` taking a `Tuple`.
    """
    return Spread(func)


# ===-----------------------------------------------------------------------===#
# Zip (Parallel Product: (I0, I1, ...) -> (O0, O1, ...))
# ===-----------------------------------------------------------------------===#


comptime _StageInIsMovableDeinit[s: Stage] = conforms_to(
    s.I, Movable
) and conforms_to(s.I, Deinitable)

comptime _AllStageInputsMovableDeinit[
    elems: TypeList[Trait=Stage, _]
] = elems.all[_StageInIsMovableDeinit]()

comptime _StageIn[t: Stage]: Movable & Deinitable = downcast[
    t.I, Movable & Deinitable
]


@fieldwise_init
struct _ZipUntracedCtx[
    TasksType: AnyType,
    InType: AnyType,
    OutType: AnyType,
    tasks_orig: ImmOrigin,
    in_orig: ImmOrigin,
    out_orig: MutOrigin,
](TrivialRegisterPassable):
    var tasks_ptr: Pointer[Self.TasksType, Self.tasks_orig]
    var in_ptr: Pointer[Self.InType, Self.in_orig]
    var out_ptr: Pointer[Self.OutType, Self.out_orig]


@fieldwise_init
struct _ZipTracedCtx[
    TasksType: AnyType,
    InType: AnyType,
    OutType: AnyType,
    tasks_orig: ImmOrigin,
    in_orig: ImmOrigin,
    out_orig: MutOrigin,
    bufs_orig: MutOrigin,
](TrivialRegisterPassable):
    var tasks_ptr: Pointer[Self.TasksType, Self.tasks_orig]
    var in_ptr: Pointer[Self.InType, Self.in_orig]
    var out_ptr: Pointer[Self.OutType, Self.out_orig]
    var clock: CalibratedClock
    var bufs_ptr: Pointer[BranchTraceBuffer, Self.bufs_orig]
    var depth: UInt16


struct Zip[origin: ImmOrigin, //, *stages: Stage](ComposableStage) where (
    stages.length >= 2 and _AllStageInputsMovableDeinit[stages]
):
    """Parallel product executing `stages[i](arg[i])` concurrently on Heartbeat.
    """

    comptime InElems = Self.stages.Map[_StageIn]()
    comptime ResElems = Self.stages.Map[StageToOut]()
    comptime PtrElems = Self.stages.Map[StageToPtr[Self.origin, _]]()
    comptime I = Tuple[*Self.InElems]
    comptime O = Tuple[*Self.ResElems]
    comptime Tasks = Tuple[*Self.PtrElems]
    comptime _USES_EXECUTOR: Bool = True

    comptime NODE_COUNT: Int = Self.stages.reduce_idx[0, _SumNodeCount]
    comptime DEPTH: Int = Self.stages.reduce_idx[0, _MaxDepth]
    comptime MAX_FANOUT: Int = Self.stages.reduce_idx[0, _SumMaxFanout]
    comptime GROUP_COUNT: Int = Self.stages.reduce_idx[0, _SumGroupCount]

    var tasks: Self.Tasks

    def __init__(
        out self: Zip[origin=callables.origin, *Self.stages],
        *callables: *Self.stages,
    ) where (
        Self.stages.length >= 2 and _AllStageInputsMovableDeinit[Self.stages]
    ):
        self.tasks = _uninit[type_of(self.tasks)]()
        comptime for i in range(Self.stages.length):
            comptime ti = type_of(self.tasks[i])
            Pointer(to=self.tasks[i]).unsafe_write(
                rebind_var[ti](Pointer(to=callables[i]))
            )

    @staticmethod
    def _untraced_branch[
        tasks_orig: ImmOrigin,
        in_orig: ImmOrigin,
        out_orig: MutOrigin,
    ](
        idx: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut child_ctx: ComputeCtx,
    ):
        var cptr = raw_ctx.unsafe_bitcast[
            _ZipUntracedCtx[
                Self.Tasks,
                Self.I,
                Self.O,
                tasks_orig,
                in_orig,
                out_orig,
            ]
        ]()
        comptime N = Self.stages.length
        comptime for i in range(N):
            if idx == i:
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref task_i = rebind[
                    Pointer[Self.stages[i], origin=Self.origin]
                ](cptr[].tasks_ptr[][i])
                ref in_val = rebind[Self.stages[i].I](cptr[].in_ptr[][i])
                var child_exec = HeartbeatExecutor(child_ctx)
                var out_elem_ptr = Pointer(to=cptr[].out_ptr[][i])
                out_elem_ptr.unsafe_bitcast[to]().unsafe_write(
                    rebind_var[to](task_i[].run_with(child_exec, in_val))
                )
                return

    @staticmethod
    def _traced_branch[
        tasks_orig: ImmOrigin,
        in_orig: ImmOrigin,
        out_orig: MutOrigin,
        bufs_orig: MutOrigin,
    ](
        idx: Int,
        raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut child_ctx: ComputeCtx,
    ):
        var cptr = raw_ctx.unsafe_bitcast[
            _ZipTracedCtx[
                Self.Tasks,
                Self.I,
                Self.O,
                tasks_orig,
                in_orig,
                out_orig,
                bufs_orig,
            ]
        ]()
        comptime N = Self.stages.length
        comptime for i in range(N):
            if idx == i:
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref task_i = rebind[
                    Pointer[Self.stages[i], origin=Self.origin]
                ](cptr[].tasks_ptr[][i])
                ref in_val = rebind[Self.stages[i].I](cptr[].in_ptr[][i])
                var b_exec = BranchTracingExecutor(
                    child_ctx,
                    cptr[].clock,
                    cptr[].bufs_ptr.unsafe_offset(i),
                    cptr[].depth,
                )
                var out_elem_ptr = Pointer(to=cptr[].out_ptr[][i])
                out_elem_ptr.unsafe_bitcast[to]().unsafe_write(
                    rebind_var[to](task_i[].run_with(b_exec, in_val))
                )
                return

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        var exec = InlineExecutor()
        return self.run_with(exec, arg)

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        var out = _uninit[Self.O]()
        comptime N = Self.stages.length
        comptime if not E.IS_PARALLEL:
            comptime for i in range(N):
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref task_i = rebind[
                    Pointer[Self.stages[i], origin=Self.origin]
                ](self.tasks[i])
                ref in_val = rebind[Self.stages[i].I](arg[i])
                Pointer(to=out[i]).unsafe_bitcast[to]().unsafe_write(
                    rebind_var[to](task_i[].run_with(exec, in_val))
                )
            return out^
        else:
            var tasks_ptr = Pointer(to=self.tasks)
            var in_ptr = Pointer(to=arg)
            var out_ptr = Pointer(to=out)
            comptime if E.IS_TRACING:
                var branch_bufs = _init_branch_bufs[N]()
                var bufs_ptr = branch_bufs.unsafe_ptr()
                var ctx = _ZipTracedCtx(
                    tasks_ptr,
                    in_ptr,
                    out_ptr,
                    exec.clock(),
                    bufs_ptr,
                    exec.trace_depth() + UInt16(1),
                )
                var raw = (
                    Pointer(to=ctx)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(raw)
                exec.fork_join[
                    N,
                    Self._traced_branch[
                        type_of(tasks_ptr).origin,
                        type_of(in_ptr).origin,
                        type_of(out_ptr).origin,
                        type_of(bufs_ptr).origin,
                    ],
                ](raw)
                _pin_keep_alive(raw)
                _ = ctx
                comptime for i in range(N):
                    exec.merge_branch_spans(branch_bufs[i])
                return out^
            else:
                var ctx = _ZipUntracedCtx(tasks_ptr, in_ptr, out_ptr)
                var raw = (
                    Pointer(to=ctx)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(raw)
                exec.fork_join[
                    N,
                    Self._untraced_branch[
                        type_of(tasks_ptr).origin,
                        type_of(in_ptr).origin,
                        type_of(out_ptr).origin,
                    ],
                ](raw)
                _pin_keep_alive(raw)
                _ = ctx
                return out^

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        var exits = List[Int]()
        comptime for i in range(Self.stages.length):
            ref task_i = rebind[Pointer[Self.stages[i], origin=Self.origin]](
                self.tasks[i]
            )
            var branch_exits = task_i[]._emit_graph(builder, entries)
            for ex in branch_exits:
                exits.append(ex)
        return exits^


def zip_stages[
    *stages: Stage,
](
    *callables: *stages,
    out final: Zip[origin=callables.origin, *stages],
) where (stages.length >= 2 and _AllStageInputsMovableDeinit[stages]):
    """Creates a variadic parallel product stage `(I0, I1, ...) -> (O0, O1, ...)`.
    """
    final = _uninit[type_of(final)]()
    comptime for i in range(stages.length):
        comptime ti = type_of(final.tasks[i])
        Pointer(to=final.tasks[i]).unsafe_write(
            rebind_var[ti](Pointer(to=callables[i]))
        )


# ===-----------------------------------------------------------------------===#
# Branch (Conditional Routing)
# ===-----------------------------------------------------------------------===#


struct Branch[
    O1: ImmOrigin,
    O2: ImmOrigin,
    //,
    TrueStage: Stage,
    FalseStage: Stage,
](ComposableStage) where (
    TrueStage.I == FalseStage.I and TrueStage.O == FalseStage.O
):
    """Conditional router dispatching `arg` to `on_true` or `on_false` via `predicate`.
    """

    comptime I = Self.TrueStage.I
    comptime O = Self.TrueStage.O
    comptime _USES_EXECUTOR: Bool = True
    comptime NODE_COUNT: Int = (
        1 + Self.TrueStage.NODE_COUNT + Self.FalseStage.NODE_COUNT
    )
    comptime DEPTH: Int = 1 + (
        Self.TrueStage.DEPTH if Self.TrueStage.DEPTH
        > Self.FalseStage.DEPTH else Self.FalseStage.DEPTH
    )
    comptime MAX_FANOUT: Int = (
        Self.TrueStage.MAX_FANOUT if Self.TrueStage.MAX_FANOUT
        > Self.FalseStage.MAX_FANOUT else Self.FalseStage.MAX_FANOUT
    )
    comptime GROUP_COUNT: Int = (
        Self.TrueStage.GROUP_COUNT + Self.FalseStage.GROUP_COUNT
    )

    var predicate: def(Self.I) thin -> Bool
    var on_true: Pointer[Self.TrueStage, Self.O1]
    var on_false: Pointer[Self.FalseStage, Self.O2]

    def __init__(
        out self,
        predicate: def(Self.I) thin -> Bool,
        ref[Self.O1] on_true: Self.TrueStage,
        ref[Self.O2] on_false: Self.FalseStage,
    ):
        self.predicate = predicate
        self.on_true = Pointer(to=on_true)
        self.on_false = Pointer(to=on_false)

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        if self.predicate(arg):
            return self.on_true[](arg)
        return rebind_var[Self.O](
            self.on_false[](rebind[Self.FalseStage.I](arg))
        )

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        if self.predicate(arg):
            return self.on_true[].run_with(exec, arg)
        return rebind_var[Self.O](
            self.on_false[].run_with(exec, rebind[Self.FalseStage.I](arg))
        )

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        var dec_id = builder.add_decision_node(
            String("Branch (", reflect[Self.I].name(), ")"), entries
        )
        var t_exits = self.on_true[]._emit_graph(builder, [dec_id])
        var f_exits = self.on_false[]._emit_graph(builder, [dec_id])
        var exits = List[Int](capacity=len(t_exits) + len(f_exits))
        for e in t_exits:
            exits.append(e)
        for e in f_exits:
            exits.append(e)
        return exits^


def branch[
    In: AnyType,
    O1: ImmOrigin,
    O2: ImmOrigin,
    //,
    TrueStage: Stage,
    FalseStage: Stage,
](
    predicate: def(In) thin -> Bool,
    ref[O1] on_true: TrueStage,
    ref[O2] on_false: FalseStage,
) -> Branch[O1=O1, O2=O2, TrueStage, FalseStage] where (
    In == TrueStage.I
    and TrueStage.I == FalseStage.I
    and TrueStage.O == FalseStage.O
):
    """Creates a conditional `Branch` routing stage."""
    return Branch(
        rebind[def(TrueStage.I) thin -> Bool](predicate), on_true, on_false
    )


# ===-----------------------------------------------------------------------===#
# Map (Dynamic Parallel Map over `List[I] -> List[O]` on Heartbeat)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _MapCtx[
    origin: ImmOrigin,
    Inner: Stage,
    InElem: _CopyMovVal,
    OutElem: _CopyMovVal,
](TrivialRegisterPassable):
    var stage_ptr: Pointer[Self.Inner, Self.origin]
    var in_base: Pointer[Self.InElem, ImmUnsafeUntrackedOrigin]
    var out_base: Pointer[Self.OutElem, MutUnsafeUntrackedOrigin]


def _map_range_fn[
    origin: ImmOrigin,
    Inner: Stage,
    InElem: _CopyMovVal,
    OutElem: _CopyMovVal,
](
    start: Int,
    end: Int,
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut child_ctx: ComputeCtx,
):
    var c = raw_ctx.unsafe_bitcast[_MapCtx[origin, Inner, InElem, OutElem]]()[]
    var child_exec = HeartbeatExecutor(child_ctx)
    for idx in range(start, end):
        var res = c.stage_ptr[].run_with(
            child_exec, rebind[Inner.I](c.in_base[unsafe_offset=idx])
        )
        c.out_base.unsafe_offset(idx).unsafe_write(rebind_var[OutElem](res^))


struct Map[origin: ImmOrigin, //, Inner: Stage](ComposableStage) where (
    conforms_to(Inner.I, Copyable)
    and conforms_to(Inner.I, Movable)
    and conforms_to(Inner.I, Deinitable)
    and conforms_to(Inner.O, Copyable)
    and conforms_to(Inner.O, Movable)
    and conforms_to(Inner.O, Deinitable)
):
    """Dynamic parallel map applying `Inner` over `List[Inner.I] -> List[Inner.O]`.

    Executes chunks in parallel on Perno's Heartbeat compute pool via
    `parallel_for_pure`, forwarding each worker's `ComputeCtx` into `Inner`.
    """

    comptime _ElemIn = downcast[Self.Inner.I, _CopyMovVal]
    comptime _ElemOut = downcast[Self.Inner.O, _CopyMovVal]
    comptime I = List[Self._ElemIn]
    comptime O = List[Self._ElemOut]
    comptime _USES_EXECUTOR: Bool = True
    comptime NODE_COUNT: Int = Self.Inner.NODE_COUNT
    comptime DEPTH: Int = Self.Inner.DEPTH
    comptime MAX_FANOUT: Int = Self.Inner.MAX_FANOUT
    comptime GROUP_COUNT: Int = Self.Inner.GROUP_COUNT

    var inner: Pointer[Self.Inner, Self.origin]
    var min_chunk: Int

    def __init__(
        out self,
        ref[Self.origin] inner: Self.Inner,
        min_chunk: Int = 1,
    ):
        self.inner = Pointer(to=inner)
        self.min_chunk = min_chunk if min_chunk > 0 else 1

    def _run_sequential(self, arg: Self.I) -> Self.O:
        var n = len(arg)
        var out = Self.O(capacity=n)
        for i in range(n):
            var r = self.inner[](rebind[Self.Inner.I](arg[i]))
            out.append(rebind_var[Self._ElemOut](r^))
        return out^

    def _run_parallel[
        E: PipelineExecutor
    ](self, mut exec: E, arg: Self.I) -> Self.O:
        var n = len(arg)
        if n == 0:
            return Self.O()
        if n == 1:
            return self._run_sequential(arg)

        var results = Self.O(unsafe_uninit_length=n)
        var in_base = (
            arg.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var out_base = results.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var ctx = _MapCtx[Self.origin, Self.Inner, Self._ElemIn, Self._ElemOut](
            self.inner, in_base, out_base
        )
        var raw_ctx = (
            Pointer(to=ctx)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _pin_keep_alive(raw_ctx)
        exec.parallel_for[
            _map_range_fn[Self.origin, Self.Inner, Self._ElemIn, Self._ElemOut]
        ](n, self.min_chunk, raw_ctx)
        _pin_keep_alive(raw_ctx)
        _ = ctx
        return results^

    def __call__(self, arg: Self.I) -> Self.O:
        return self._run_sequential(arg)

    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        comptime if E.IS_TRACING:
            var t0 = exec.on_stage_start("Map")
            var res: Self.O
            comptime if not E.IS_PARALLEL:
                res = self._run_sequential(arg)
            else:
                res = self._run_parallel(exec, arg)
            exec.on_stage_end("Map", t0)
            return res^
        else:
            comptime if not E.IS_PARALLEL:
                return self._run_sequential(arg)
            else:
                return self._run_parallel(exec, arg)

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        builder.begin_group("Map")
        var exits = self.inner[]._emit_graph(builder, entries)
        builder.end_group()
        return exits^


def map_stage[
    origin: ImmOrigin, //, Inner: Stage
](ref[origin] inner: Inner, min_chunk: Int = 1) -> Map[
    origin=origin, Inner
] where (
    conforms_to(Inner.I, Copyable)
    and conforms_to(Inner.I, Movable)
    and conforms_to(Inner.I, Deinitable)
    and conforms_to(Inner.O, Copyable)
    and conforms_to(Inner.O, Movable)
    and conforms_to(Inner.O, Deinitable)
):
    """Lifts a stage `I -> O` into a parallel `Map` stage `List[I] -> List[O]`.
    """
    return Map(inner, min_chunk)


# ===-----------------------------------------------------------------------===#
# Reduce & MapReduce (Zero-Alloc Parallel Reduction on Heartbeat `parallel_reduce`)
# ===-----------------------------------------------------------------------===#


struct Reduce[T: _CopyMovVal](ComposableStage, Copyable, Movable):
    """Zero-allocation parallel reduction stage (`List[T] -> T`) on Heartbeat.

    Executes directly via Perno's `parallel_reduce` on `ComputeCtx`, performing
    0 heap allocations during execution.
    """

    comptime I = List[Self.T]
    comptime O = Self.T
    comptime _USES_EXECUTOR: Bool = True

    var identity_val: Self.T
    var combine: def(Self.T, Self.T) thin -> Self.T
    var min_chunk: Int

    def __init__(
        out self,
        identity: Self.T,
        combine: def(Self.T, Self.T) thin -> Self.T,
        min_chunk: Int = 1,
    ):
        self.identity_val = identity.copy()
        self.combine = combine
        self.min_chunk = min_chunk if min_chunk > 0 else 1

    def _run_sequential(self, arg: Self.I) -> Self.O:
        var n = len(arg)
        if n == 0:
            return self.identity_val.copy()
        var acc = arg[0].copy()
        for i in range(1, n):
            acc = self.combine(acc, arg[i])
        return acc^

    def _run_sequential_cancellable[
        E: PipelineExecutor
    ](self, mut exec: E, arg: Self.I) -> Self.O:
        var n = len(arg)
        if n == 0 or exec.is_cancelled():
            return self.identity_val.copy()
        var acc = arg[0].copy()
        for i in range(1, n):
            if exec.is_cancelled():
                return self.identity_val.copy()
            acc = self.combine(acc, arg[i])
        return acc^

    def _run_with_exec[
        E: PipelineExecutor
    ](self, mut exec: E, arg: Self.I) -> Self.O:
        var n = len(arg)
        if n == 0:
            return self.identity_val.copy()
        comptime if E.IS_CANCELLABLE:
            if exec.is_cancelled():
                return self.identity_val.copy()
        comptime if not E.IS_PARALLEL:
            comptime if E.IS_CANCELLABLE:
                return self._run_sequential_cancellable(exec, arg)
            else:
                return self._run_sequential(arg)
        else:
            if n <= self.min_chunk:
                comptime if E.IS_CANCELLABLE:
                    return self._run_sequential_cancellable(exec, arg)
                else:
                    return self._run_sequential(arg)
            var base = (
                arg.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            var id_ptr = Pointer(to=self.identity_val).unsafe_origin_cast[
                ImmUnsafeUntrackedOrigin
            ]()
            var comb = self.combine
            var res: Self.T

            comptime if E.IS_CANCELLABLE:
                var exec_ptr = (
                    Pointer(to=exec)
                    .as_imm()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )

                def _map_chunk_cancel(
                    lo: Int, hi: Int
                ) {imm base, imm id_ptr, imm comb, imm exec_ptr} -> Self.T:
                    if hi <= lo or exec_ptr[].is_cancelled():
                        return id_ptr[].copy()
                    var acc = base[unsafe_offset=lo].copy()
                    for i in range(lo + 1, hi):
                        if exec_ptr[].is_cancelled():
                            return id_ptr[].copy()
                        acc = comb(acc, base[unsafe_offset=i])
                    return acc^

                def _comb_cancel(
                    a: Self.T, b: Self.T
                ) {imm comb, imm id_ptr, imm exec_ptr} -> Self.T:
                    if exec_ptr[].is_cancelled():
                        return id_ptr[].copy()
                    return comb(a, b)

                res = exec.parallel_reduce(
                    0,
                    n,
                    self.min_chunk,
                    self.identity_val,
                    _map_chunk_cancel,
                    _comb_cancel,
                )
                _pin_keep_alive(
                    exec_ptr.unsafe_bitcast[NoneType]()
                    .unsafe_mut_cast[True]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
            else:

                def _map_chunk(
                    lo: Int, hi: Int
                ) {imm base, imm id_ptr, imm comb} -> Self.T:
                    if hi <= lo:
                        return id_ptr[].copy()
                    var acc = base[unsafe_offset=lo].copy()
                    for i in range(lo + 1, hi):
                        acc = comb(acc, base[unsafe_offset=i])
                    return acc^

                def _comb(a: Self.T, b: Self.T) {imm comb} -> Self.T:
                    return comb(a, b)

                res = exec.parallel_reduce(
                    0, n, self.min_chunk, self.identity_val, _map_chunk, _comb
                )

            _pin_keep_alive(
                base.unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                id_ptr.unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return res^

    def __call__(self, arg: Self.I) -> Self.O:
        return self._run_sequential(arg)

    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        comptime if E.IS_TRACING:
            var t0 = exec.on_stage_start("Reduce")
            var res = self._run_with_exec(exec, arg)
            exec.on_stage_end("Reduce", t0)
            return res^
        else:
            return self._run_with_exec(exec, arg)

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        var label = String(
            "Reduce (List[",
            reflect[Self.T].name(),
            "] -> ",
            reflect[Self.T].name(),
            ")",
        )
        var nid = builder.add_node(label, entries)
        return [nid]


def reduce_stage[
    T: _CopyMovVal
](identity: T, combine: def(T, T) thin -> T, min_chunk: Int = 1,) -> Reduce[T]:
    """Creates a zero-alloc parallel `Reduce` stage (`List[T] -> T`) on Heartbeat.
    """
    return Reduce[T](identity, combine, min_chunk)


struct MapReduce[origin: ImmOrigin, //, Inner: Stage](ComposableStage) where (
    conforms_to(Inner.I, Copyable)
    and conforms_to(Inner.I, Movable)
    and conforms_to(Inner.I, Deinitable)
    and conforms_to(Inner.O, Copyable)
    and conforms_to(Inner.O, Movable)
    and conforms_to(Inner.O, Deinitable)
):
    """Fused zero-allocation parallel map-reduce (`List[Inner.I] -> Inner.O`) on Heartbeat.

    Avoids allocating an intermediate `List[Inner.O]` by folding mapped chunks
    directly inside `perno.sched.heartbeat.parallel_reduce`.
    """

    comptime _ElemIn = downcast[Self.Inner.I, _CopyMovVal]
    comptime _ElemOut = downcast[Self.Inner.O, _CopyMovVal]
    comptime I = List[Self._ElemIn]
    comptime O = Self._ElemOut
    comptime _USES_EXECUTOR: Bool = True
    comptime NODE_COUNT: Int = Self.Inner.NODE_COUNT + 1
    comptime DEPTH: Int = Self.Inner.DEPTH + 1
    comptime MAX_FANOUT: Int = Self.Inner.MAX_FANOUT
    comptime GROUP_COUNT: Int = Self.Inner.GROUP_COUNT

    var inner: Pointer[Self.Inner, Self.origin]
    var identity_val: Self._ElemOut
    var combine: def(Self._ElemOut, Self._ElemOut) thin -> Self._ElemOut
    var min_chunk: Int

    def __init__(
        out self,
        ref[Self.origin] inner: Self.Inner,
        identity: Self._ElemOut,
        combine: def(Self._ElemOut, Self._ElemOut) thin -> Self._ElemOut,
        min_chunk: Int = 1,
    ):
        self.inner = Pointer(to=inner)
        self.identity_val = identity.copy()
        self.combine = combine
        self.min_chunk = min_chunk if min_chunk > 0 else 1

    def _run_sequential(self, arg: Self.I) -> Self.O:
        var n = len(arg)
        if n == 0:
            return self.identity_val.copy()
        var first = self.inner[](rebind[Self.Inner.I](arg[0]))
        var acc = rebind_var[Self._ElemOut](first^)
        for i in range(1, n):
            var v = self.inner[](rebind[Self.Inner.I](arg[i]))
            acc = self.combine(acc, rebind_var[Self._ElemOut](v^))
        return acc^

    def _run_sequential_cancellable[
        E: PipelineExecutor
    ](self, mut exec: E, arg: Self.I) -> Self.O:
        var n = len(arg)
        if n == 0 or exec.is_cancelled():
            return self.identity_val.copy()
        var first = self.inner[](rebind[Self.Inner.I](arg[0]))
        var acc = rebind_var[Self._ElemOut](first^)
        for i in range(1, n):
            if exec.is_cancelled():
                return self.identity_val.copy()
            var v = self.inner[](rebind[Self.Inner.I](arg[i]))
            acc = self.combine(acc, rebind_var[Self._ElemOut](v^))
        return acc^

    def _run_with_exec[
        E: PipelineExecutor
    ](self, mut exec: E, arg: Self.I) -> Self.O:
        var n = len(arg)
        if n == 0:
            return self.identity_val.copy()
        comptime if E.IS_CANCELLABLE:
            if exec.is_cancelled():
                return self.identity_val.copy()
        comptime if not E.IS_PARALLEL:
            comptime if E.IS_CANCELLABLE:
                return self._run_sequential_cancellable(exec, arg)
            else:
                return self._run_sequential(arg)
        else:
            if n <= self.min_chunk:
                comptime if E.IS_CANCELLABLE:
                    return self._run_sequential_cancellable(exec, arg)
                else:
                    return self._run_sequential(arg)
            var base = (
                arg.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
            )
            var stage_ptr = self.inner.unsafe_origin_cast[
                ImmUnsafeUntrackedOrigin
            ]()
            var id_ptr = Pointer(to=self.identity_val).unsafe_origin_cast[
                ImmUnsafeUntrackedOrigin
            ]()
            var comb = self.combine
            var res: Self._ElemOut

            comptime if E.IS_CANCELLABLE:
                var exec_ptr = (
                    Pointer(to=exec)
                    .as_imm()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                )

                def _map_chunk_cancel(
                    lo: Int, hi: Int
                ) {
                    imm base,
                    imm stage_ptr,
                    imm id_ptr,
                    imm comb,
                    imm exec_ptr,
                } -> Self._ElemOut:
                    if hi <= lo or exec_ptr[].is_cancelled():
                        return id_ptr[].copy()
                    var first = stage_ptr[](
                        rebind[Self.Inner.I](base[unsafe_offset=lo])
                    )
                    var acc = rebind_var[Self._ElemOut](first^)
                    for i in range(lo + 1, hi):
                        if exec_ptr[].is_cancelled():
                            return id_ptr[].copy()
                        var v = stage_ptr[](
                            rebind[Self.Inner.I](base[unsafe_offset=i])
                        )
                        acc = comb(acc, rebind_var[Self._ElemOut](v^))
                    return acc^

                def _comb_cancel(
                    a: Self._ElemOut, b: Self._ElemOut
                ) {imm comb, imm id_ptr, imm exec_ptr} -> Self._ElemOut:
                    if exec_ptr[].is_cancelled():
                        return id_ptr[].copy()
                    return comb(a, b)

                res = exec.parallel_reduce(
                    0,
                    n,
                    self.min_chunk,
                    self.identity_val,
                    _map_chunk_cancel,
                    _comb_cancel,
                )
                _pin_keep_alive(
                    exec_ptr.unsafe_bitcast[NoneType]()
                    .unsafe_mut_cast[True]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
            else:

                def _map_chunk(
                    lo: Int, hi: Int
                ) {
                    imm base,
                    imm stage_ptr,
                    imm id_ptr,
                    imm comb,
                } -> Self._ElemOut:
                    if hi <= lo:
                        return id_ptr[].copy()
                    var first = stage_ptr[](
                        rebind[Self.Inner.I](base[unsafe_offset=lo])
                    )
                    var acc = rebind_var[Self._ElemOut](first^)
                    for i in range(lo + 1, hi):
                        var v = stage_ptr[](
                            rebind[Self.Inner.I](base[unsafe_offset=i])
                        )
                        acc = comb(acc, rebind_var[Self._ElemOut](v^))
                    return acc^

                def _comb(
                    a: Self._ElemOut, b: Self._ElemOut
                ) {imm comb} -> Self._ElemOut:
                    return comb(a, b)

                res = exec.parallel_reduce(
                    0, n, self.min_chunk, self.identity_val, _map_chunk, _comb
                )

            _pin_keep_alive(
                base.unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                stage_ptr.unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                id_ptr.unsafe_bitcast[NoneType]()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return res^

    def __call__(self, arg: Self.I) -> Self.O:
        return self._run_sequential(arg)

    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        comptime if E.IS_TRACING:
            var t0 = exec.on_stage_start("MapReduce")
            var res = self._run_with_exec(exec, arg)
            exec.on_stage_end("MapReduce", t0)
            return res^
        else:
            return self._run_with_exec(exec, arg)

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        var mapped = self.inner[]._emit_graph(builder, entries)
        var label = String(
            "Reduce (",
            reflect[Self._ElemOut].name(),
            ")",
        )
        var nid = builder.add_node(label, mapped)
        return [nid]


def map_reduce_stage[
    origin: ImmOrigin, //, Inner: Stage
](
    ref[origin] inner: Inner,
    identity: downcast[Inner.O, _CopyMovVal],
    combine: def(
        downcast[Inner.O, _CopyMovVal], downcast[Inner.O, _CopyMovVal]
    ) thin -> downcast[Inner.O, _CopyMovVal],
    min_chunk: Int = 1,
) -> MapReduce[origin=origin, Inner] where (
    conforms_to(Inner.I, Copyable)
    and conforms_to(Inner.I, Movable)
    and conforms_to(Inner.I, Deinitable)
    and conforms_to(Inner.O, Copyable)
    and conforms_to(Inner.O, Movable)
    and conforms_to(Inner.O, Deinitable)
):
    """Creates a fused zero-alloc parallel `MapReduce` stage (`List[I] -> O`).
    """
    return MapReduce(inner, identity, combine, min_chunk)
