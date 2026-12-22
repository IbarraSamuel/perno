"""Zero-sized compile-time pipeline composition, `comptime_run`, Heartbeat execution, and introspection.

Pipelines built with `F[fn]`, `Unit[fn]`, `Id[T]`, `Spread[fn]`, `group`, `|`,
and `&` encode their entire DAG topology in the type system:
  - Compile-time evaluation via `pipe.comptime_run[value]` (`comptime RESULT = ...`
    + `comptime assert`).
  - Parallel runtime execution on Perno's Heartbeat compute pool (`pipe.run(ctx, x)`
    and `pipe.run(rt, x)` with a SINGLE `rt.compute(...)` front-door entry).
  - Static DAG metadata (`NODE_COUNT`, `DEPTH`, `MAX_FANOUT`, `GROUP_COUNT`,
    `graph_stats()`, `to_mermaid()`, `to_dot()`) with zero runtime cost unless called.
  - Zero-cost tracing (`IS_TRACING = False` 100% DCE; `IS_TRACING = True` lock-free
    per-branch stack capture flushed after Heartbeat join).
"""

from std.builtin.rebind import downcast, rebind_var
from std.collections import List
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.os import abort
from std.reflection import get_function_name, reflect

from perno.mem.clock import CalibratedClock
from perno.proactor.traits import Proactor
from perno.sched.heartbeat import ComputeCtx
from perno.sched.runtime import Runtime

from perno_compute.pipeline._util import _pin_keep_alive, _uninit
from perno_compute.pipeline.combinators import _call_unpacked_tuple
from perno_compute.pipeline.executors import (
    BranchTracingExecutor,
    HeartbeatExecutor,
    InlineExecutor,
    PipelineExecutor,
    TracingExecutor,
)
from perno_compute.pipeline.introspect import GraphBuilder, GraphStats
from perno_compute.pipeline.stages import _init_branch_bufs
from perno_compute.pipeline.tracing import BranchTraceBuffer, TraceReport


# ===-----------------------------------------------------------------------===#
# Compile-Time TypeList Helpers
# ===-----------------------------------------------------------------------===#

comptime FnToOut[Fn: ComptStage] = Fn.O

comptime FnInputMatch[In: AnyType, Fn: ComptStage] = In == Fn.I

comptime FnsArePipeable[
    fns: TypeList[Trait=ComptStage, _], Prev: Bool, Elem: ComptStage, Idx: Int
] = Prev and (Elem.O == fns[Idx + 1].I)

comptime _PickFn[fns: TypeList[Trait=ComptStage, _], Idx: Int]: ComptStage = (
    fns[Idx]
)

comptime AllPipeable[fns: TypeList[Trait=ComptStage, _]] = TypeList.Tabulate[
    fns.length - 1, _PickFn[fns, _]
].reduce_idx[True, FnsArePipeable[fns, ...]]

comptime AllSameInput[fns: TypeList[Trait=ComptStage, _]] = fns.all[
    FnInputMatch[fns[0].I, _]
]()

comptime _concat_one[
    v1: TypeList[Trait=ComptStage, _], v2: ComptStage
] = TypeList._Concat[v1.values, TypeList.Of[Trait=ComptStage, v2].values]

comptime _concat_many[
    v1: TypeList[Trait=ComptStage, _], v2: TypeList[Trait=ComptStage, _]
] = TypeList._Concat[v1.values, v2.values]

comptime _SumNodeCount[
    Prev: Int, Elem: ComptStage, Idx: Int
] = Prev + Elem.NODE_COUNT

comptime _SumMaxFanout[
    Prev: Int, Elem: ComptStage, Idx: Int
] = Prev + Elem.MAX_FANOUT

comptime _MaxFanout[
    Prev: Int, Elem: ComptStage, Idx: Int
] = Elem.MAX_FANOUT if Elem.MAX_FANOUT > Prev else Prev

comptime _SumDepth[Prev: Int, Elem: ComptStage, Idx: Int] = Prev + Elem.DEPTH

comptime _MaxDepth[
    Prev: Int, Elem: ComptStage, Idx: Int
] = Elem.DEPTH if Elem.DEPTH > Prev else Prev

comptime _SumGroupCount[
    Prev: Int, Elem: ComptStage, Idx: Int
] = Prev + Elem.GROUP_COUNT


# ===-----------------------------------------------------------------------===#
# ComptStage Trait
# ===-----------------------------------------------------------------------===#


trait ComptStage:
    """Stateless zero-sized compile-time pipeline stage trait."""

    comptime I: AnyType
    """Input type."""
    comptime O: Movable & Deinitable
    """Output type."""
    comptime _IS_PARALLEL: Bool = False
    """Internal marker distinguishing flat `Parallel` stages."""
    comptime NODE_COUNT: Int = 1
    """Total leaf stages in this graph."""
    comptime DEPTH: Int = 1
    """Critical path length (longest sequential path in leaf stages)."""
    comptime MAX_FANOUT: Int = 1
    """Maximum simultaneous parallel branch width in this graph."""
    comptime GROUP_COUNT: Int = 0
    """Number of explicit `group(...)` wrappers in this graph."""

    @staticmethod
    def run_sequential(inp: Self.I) -> Self.O:
        """Executes purely sequentially (safe for compile-time `comptime_run`).
        """
        ...

    @staticmethod
    def run_with[E: PipelineExecutor](mut exec: E, inp: Self.I) -> Self.O:
        """Executes under `exec` (Heartbeat parallel, Inline, or Tracing)."""
        ...

    @staticmethod
    def _emit_graph(mut builder: GraphBuilder, entries: List[Int]) -> List[Int]:
        """Emits DAG nodes and edges into `builder`."""
        ...

    @staticmethod
    def graph_stats() -> GraphStats:
        """Returns compile-time structural `GraphStats` for this pipeline."""
        return GraphStats(
            Self.NODE_COUNT,
            Self.DEPTH,
            Self.MAX_FANOUT,
            Self.GROUP_COUNT,
        )

    def stats(self) -> GraphStats:
        """Instance convenience wrapper returning `Self.graph_stats()`."""
        return Self.graph_stats()

    @staticmethod
    def to_mermaid() -> String:
        """Renders this compile-time pipeline DAG as a Mermaid `flowchart LR`.
        """
        var b = GraphBuilder(is_dot=False)
        _ = Self._emit_graph(b, List[Int]())
        return b.finish()

    @staticmethod
    def to_dot() -> String:
        """Renders this compile-time pipeline DAG as a Graphviz DOT `digraph`.
        """
        var b = GraphBuilder(is_dot=True)
        _ = Self._emit_graph(b, List[Int]())
        return b.finish()

    @staticmethod
    @inline(.always)
    def run(mut ctx: ComputeCtx, inp: Self.I) -> Self.O:
        """Executes this pipeline in parallel directly on Perno's `ComputeCtx`.
        """
        var exec = HeartbeatExecutor(ctx)
        return Self.run_with(exec, inp)

    @staticmethod
    @inline(.always)
    def run[
        P: Proactor
    ](mut rt: Runtime[P], inp: Self.I, shard_idx: Int = 0) -> Self.O:
        """Executes this entire pipeline on `rt` via a SINGLE `rt.compute(...)` entry.
        """
        return compt_rt_run[Self, P](rt, inp, shard_idx)

    @staticmethod
    def run_traced(
        mut ctx: ComputeCtx, inp: Self.I
    ) -> Tuple[Self.O, TraceReport]:
        """Executes this pipeline in parallel on `ctx` with lock-free per-branch tracing.
        """
        var exec = TracingExecutor(
            HeartbeatExecutor(ctx), capacity=Self.NODE_COUNT
        )
        var out = Self.run_with(exec, inp)
        return (out^, exec^.take_report())

    @staticmethod
    def run_traced[
        P: Proactor
    ](mut rt: Runtime[P], inp: Self.I, shard_idx: Int = 0) -> Tuple[
        Self.O, TraceReport
    ]:
        """Executes this entire pipeline on `rt` (SINGLE `rt.compute(...)` entry) with tracing.
        """
        return compt_rt_run_traced[Self, P](rt, inp, shard_idx)


# ===-----------------------------------------------------------------------===#
# Parallel & Sequential Execution Engines
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _ComptUntracedCtx[
    InType: AnyType,
    OutType: AnyType,
    in_orig: ImmOrigin,
    out_orig: MutOrigin,
](TrivialRegisterPassable):
    var in_ptr: Pointer[Self.InType, Self.in_orig]
    var out_ptr: Pointer[Self.OutType, Self.out_orig]


@fieldwise_init
struct _ComptTracedCtx[
    InType: AnyType,
    OutType: AnyType,
    in_orig: ImmOrigin,
    out_orig: MutOrigin,
    bufs_orig: MutOrigin,
](TrivialRegisterPassable):
    var in_ptr: Pointer[Self.InType, Self.in_orig]
    var out_ptr: Pointer[Self.OutType, Self.out_orig]
    var clock: CalibratedClock
    var bufs_ptr: Pointer[BranchTraceBuffer, Self.bufs_orig]
    var depth: UInt16


def _compt_untraced_branch[
    in_orig: ImmOrigin,
    out_orig: MutOrigin,
    *fns: ComptStage,
](
    idx: Int,
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut child_ctx: ComputeCtx,
):
    comptime ResTuple = Tuple[*fns.Map[FnToOut]()]
    var cptr = raw_ctx.unsafe_bitcast[
        _ComptUntracedCtx[fns[0].I, ResTuple, in_orig, out_orig]
    ]()
    comptime N = fns.length
    comptime for ci in range(N):
        if idx == ci:
            comptime to = downcast[ResTuple.Ts[ci], Movable]
            ref inp = rebind[fns[ci].I](cptr[].in_ptr[])
            var child_exec = HeartbeatExecutor(child_ctx)
            var out_elem_ptr = Pointer(to=cptr[].out_ptr[][ci])
            out_elem_ptr.unsafe_bitcast[to]().unsafe_write(
                rebind_var[to](fns[ci].run_with(child_exec, inp))
            )
            return


def _compt_traced_branch[
    in_orig: ImmOrigin,
    out_orig: MutOrigin,
    bufs_orig: MutOrigin,
    *fns: ComptStage,
](
    idx: Int,
    raw_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut child_ctx: ComputeCtx,
):
    comptime ResTuple = Tuple[*fns.Map[FnToOut]()]
    var cptr = raw_ctx.unsafe_bitcast[
        _ComptTracedCtx[fns[0].I, ResTuple, in_orig, out_orig, bufs_orig]
    ]()
    comptime N = fns.length
    comptime for ci in range(N):
        if idx == ci:
            comptime to = downcast[ResTuple.Ts[ci], Movable]
            ref inp = rebind[fns[ci].I](cptr[].in_ptr[])
            var b_exec = BranchTracingExecutor(
                child_ctx,
                cptr[].clock,
                cptr[].bufs_ptr.unsafe_offset(ci),
                cptr[].depth,
            )
            var out_elem_ptr = Pointer(to=cptr[].out_ptr[][ci])
            out_elem_ptr.unsafe_bitcast[to]().unsafe_write(
                rebind_var[to](fns[ci].run_with(b_exec, inp))
            )
            return


@inline(.always)
def par_exec_sequential[
    *fns: ComptStage
](val: fns[0].I) -> Tuple[*fns.Map[FnToOut]()] where AllSameInput[fns]:
    """Executes all compile-time branches sequentially (safe for `comptime_run`).
    """
    var o = _uninit[Tuple[*fns.Map[FnToOut]()]]()
    comptime for ci in range(fns.length):
        comptime to = downcast[Tuple[*fns.Map[FnToOut]()].Ts[ci], Movable]
        ref inp = rebind[fns[ci].I](val)
        Pointer(to=o[ci]).unsafe_bitcast[to]().unsafe_write(
            rebind_var[to](fns[ci].run_sequential(inp))
        )
    return o^


@inline(.always)
def par_exec_with[
    E: PipelineExecutor, *fns: ComptStage
](mut exec: E, val: fns[0].I) -> Tuple[*fns.Map[FnToOut]()] where AllSameInput[
    fns
]:
    """Executes all compile-time branches under `exec` with 100% tracing DCE when off.
    """
    var o = _uninit[Tuple[*fns.Map[FnToOut]()]]()
    comptime N = fns.length
    comptime if not E.IS_PARALLEL:
        comptime for ci in range(N):
            comptime to = downcast[Tuple[*fns.Map[FnToOut]()].Ts[ci], Movable]
            ref inp = rebind[fns[ci].I](val)
            Pointer(to=o[ci]).unsafe_bitcast[to]().unsafe_write(
                rebind_var[to](fns[ci].run_with(exec, inp))
            )
        return o^
    else:
        var in_ptr = Pointer(to=val)
        var out_ptr = Pointer(to=o)
        comptime if E.IS_TRACING:
            var branch_bufs = _init_branch_bufs[N]()
            var bufs_ptr = branch_bufs.unsafe_ptr()
            var ctx = _ComptTracedCtx(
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
                _compt_traced_branch[
                    type_of(in_ptr).origin,
                    type_of(out_ptr).origin,
                    type_of(bufs_ptr).origin,
                    *fns,
                ],
            ](raw)
            _pin_keep_alive(raw)
            _ = ctx
            comptime for ci in range(N):
                exec.merge_branch_spans(branch_bufs[ci])
            return o^
        else:
            var ctx = _ComptUntracedCtx(in_ptr, out_ptr)
            var raw = (
                Pointer(to=ctx)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(raw)
            exec.fork_join[
                N,
                _compt_untraced_branch[
                    type_of(in_ptr).origin,
                    type_of(out_ptr).origin,
                    *fns,
                ],
            ](raw)
            _pin_keep_alive(raw)
            _ = ctx
            return o^


@inline(.always)
def _seq_exec_sequential_tail[
    ci: Int,
    *fns: ComptStage,
](var inp: fns[ci - 1].O) -> fns[fns.length - 1].O where AllPipeable[fns]:
    var out = fns[ci].run_sequential(rebind[fns[ci].I](inp))
    deinit(inp^)
    comptime if ci + 1 == fns.length:
        return rebind_var[fns[fns.length - 1].O](out^)
    else:
        return _seq_exec_sequential_tail[ci + 1, *fns](out^)


@inline(.always)
def seq_exec_sequential[
    *fns: ComptStage
](val: fns[0].I) -> fns[fns.length - 1].O where AllPipeable[fns]:
    """Executes all compile-time stages sequentially (safe for `comptime_run`).
    """
    var first = fns[0].run_sequential(val)
    comptime if fns.length == 1:
        return rebind_var[fns[fns.length - 1].O](first^)
    else:
        return _seq_exec_sequential_tail[1, *fns](first^)


@inline(.always)
def _seq_exec_with_tail[
    E: PipelineExecutor,
    ci: Int,
    *fns: ComptStage,
](mut exec: E, var inp: fns[ci - 1].O) -> fns[
    fns.length - 1
].O where AllPipeable[fns]:
    var out = fns[ci].run_with(exec, rebind[fns[ci].I](inp))
    deinit(inp^)
    comptime if ci + 1 == fns.length:
        return rebind_var[fns[fns.length - 1].O](out^)
    else:
        return _seq_exec_with_tail[E, ci + 1, *fns](exec, out^)


@inline(.always)
def seq_exec_with[
    E: PipelineExecutor, *fns: ComptStage
](mut exec: E, val: fns[0].I) -> fns[fns.length - 1].O where AllPipeable[fns]:
    """Executes all compile-time stages sequentially under `exec`."""
    var first = fns[0].run_with(exec, val)
    comptime if fns.length == 1:
        return rebind_var[fns[fns.length - 1].O](first^)
    else:
        return _seq_exec_with_tail[E, 1, *fns](exec, first^)


# ===-----------------------------------------------------------------------===#
# Built-In Comptime Leaf Helpers (`Unit`, `Id`, `Spread`)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _call_unit[Func: def() thin](val: NoneType) -> NoneType:
    Func()
    return None


@inline(.always)
def _identity_fn[T: Copyable & Deinitable](val: T) -> T:
    return val.copy()


@inline(.always)
def _call_pack1[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
    Func: def(*args: *ArgTypes) thin -> Out,
](val: Tuple[*ArgTypes]) -> Out where ArgTypes.length == 1:
    comptime F1 = def(
        *args: *TypeList.Of[Trait=Movable & Deinitable, ArgTypes[0]]()
    ) thin -> Out
    return rebind[F1](Func)(val[0])


@inline(.always)
def _call_pack2[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
    Func: def(*args: *ArgTypes) thin -> Out,
](val: Tuple[*ArgTypes]) -> Out where ArgTypes.length == 2:
    comptime F2 = def(
        *args: *TypeList.Of[
            Trait=Movable & Deinitable, ArgTypes[0], ArgTypes[1]
        ]()
    ) thin -> Out
    return rebind[F2](Func)(val[0], val[1])


@inline(.always)
def _call_pack3[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
    Func: def(*args: *ArgTypes) thin -> Out,
](val: Tuple[*ArgTypes]) -> Out where ArgTypes.length == 3:
    comptime F3 = def(
        *args: *TypeList.Of[
            Trait=Movable & Deinitable, ArgTypes[0], ArgTypes[1], ArgTypes[2]
        ]()
    ) thin -> Out
    return rebind[F3](Func)(val[0], val[1], val[2])


@inline(.always)
def _call_pack4[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
    Func: def(*args: *ArgTypes) thin -> Out,
](val: Tuple[*ArgTypes]) -> Out where ArgTypes.length == 4:
    comptime F4 = def(
        *args: *TypeList.Of[
            Trait=Movable & Deinitable,
            ArgTypes[0],
            ArgTypes[1],
            ArgTypes[2],
            ArgTypes[3],
        ]()
    ) thin -> Out
    return rebind[F4](Func)(val[0], val[1], val[2], val[3])


@inline(.always)
def _call_pack5[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
    Func: def(*args: *ArgTypes) thin -> Out,
](val: Tuple[*ArgTypes]) -> Out where ArgTypes.length == 5:
    comptime F5 = def(
        *args: *TypeList.Of[
            Trait=Movable & Deinitable,
            ArgTypes[0],
            ArgTypes[1],
            ArgTypes[2],
            ArgTypes[3],
            ArgTypes[4],
        ]()
    ) thin -> Out
    return rebind[F5](Func)(val[0], val[1], val[2], val[3], val[4])


@inline(.always)
def _call_pack6[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
    Func: def(*args: *ArgTypes) thin -> Out,
](val: Tuple[*ArgTypes]) -> Out where ArgTypes.length == 6:
    comptime F6 = def(
        *args: *TypeList.Of[
            Trait=Movable & Deinitable,
            ArgTypes[0],
            ArgTypes[1],
            ArgTypes[2],
            ArgTypes[3],
            ArgTypes[4],
            ArgTypes[5],
        ]()
    ) thin -> Out
    return rebind[F6](Func)(val[0], val[1], val[2], val[3], val[4], val[5])


@inline(.always)
def _call_pack7[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
    Func: def(*args: *ArgTypes) thin -> Out,
](val: Tuple[*ArgTypes]) -> Out where ArgTypes.length == 7:
    comptime F7 = def(
        *args: *TypeList.Of[
            Trait=Movable & Deinitable,
            ArgTypes[0],
            ArgTypes[1],
            ArgTypes[2],
            ArgTypes[3],
            ArgTypes[4],
            ArgTypes[5],
            ArgTypes[6],
        ]()
    ) thin -> Out
    return rebind[F7](Func)(
        val[0], val[1], val[2], val[3], val[4], val[5], val[6]
    )


@inline(.always)
def _call_pack8[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
    Func: def(*args: *ArgTypes) thin -> Out,
](val: Tuple[*ArgTypes]) -> Out where ArgTypes.length == 8:
    comptime F8 = def(
        *args: *TypeList.Of[
            Trait=Movable & Deinitable,
            ArgTypes[0],
            ArgTypes[1],
            ArgTypes[2],
            ArgTypes[3],
            ArgTypes[4],
            ArgTypes[5],
            ArgTypes[6],
            ArgTypes[7],
        ]()
    ) thin -> Out
    return rebind[F8](Func)(
        val[0], val[1], val[2], val[3], val[4], val[5], val[6], val[7]
    )


@inline(.always)
def _spread_fn[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
    Func: def(*args: *ArgTypes) thin -> Out,
](val: Tuple[*ArgTypes]) -> Out:
    if __is_run_in_comptime_interpreter:
        comptime N = ArgTypes.length
        comptime if N == 1:
            return _call_pack1[Func](val)
        elif N == 2:
            return _call_pack2[Func](val)
        elif N == 3:
            return _call_pack3[Func](val)
        elif N == 4:
            return _call_pack4[Func](val)
        elif N == 5:
            return _call_pack5[Func](val)
        elif N == 6:
            return _call_pack6[Func](val)
        elif N == 7:
            return _call_pack7[Func](val)
        elif N == 8:
            return _call_pack8[Func](val)
        else:
            abort("comptime Spread supports 1 to 8 arguments")
    else:
        return _call_unpacked_tuple(Func, val)


comptime F[
    In: AnyType, Out: Movable & Deinitable, //, Func: def(In) thin -> Out
] = Function[Func]()
"""Shorthand alias instantiating a zero-sized compile-time `Function` stage."""

comptime Unit[Func: def() thin] = Function[_call_unit[Func]]()
"""Zero-sized compile-time unit stage (`NoneType -> NoneType`)."""

comptime Id[T: Copyable & Deinitable] = Function[_identity_fn[T]]()
"""Zero-sized compile-time identity stage (`T -> T`)."""

comptime Spread[
    Out: Movable & Deinitable,
    ArgTypes: TypeList[Trait=Movable & Deinitable, ...],
    //,
    Func: def(*args: *ArgTypes) thin -> Out,
] = Function[_spread_fn[Func]]()
"""Zero-sized compile-time tuple-unpacking stage (`Tuple[*ArgTypes] -> Out`)."""


def group[Inner: ComptStage](inner: Inner) -> Group[Inner]:
    """Wraps a comptime stage as an opaque `Group` so `&` preserves nested tuples.
    """
    return {}


# ===-----------------------------------------------------------------------===#
# Concrete Zero-Sized Comptime Stages (`Function`, `Group`, `Parallel`, `Sequence`)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct Function[
    In: AnyType, Out: Movable & Deinitable, //, Func: def(In) thin -> Out
](ComptStage, Copyable, Movable, TrivialRegisterPassable):
    """Wraps a thin function as a zero-sized compile-time pipeline stage."""

    comptime I = Self.In
    comptime O = Self.Out
    comptime NODE_COUNT: Int = 1
    comptime DEPTH: Int = 1
    comptime MAX_FANOUT: Int = 1
    comptime GROUP_COUNT: Int = 0

    comptime comptime_run[value: Self.I]: Self.O = Self.run_sequential(value)
    """Evaluates this stage at compile time."""

    @staticmethod
    @inline(.always)
    def run_sequential(inp: Self.I) -> Self.O:
        return Self.Func(inp)

    @staticmethod
    @inline(.always)
    def run_with[E: PipelineExecutor](mut exec: E, inp: Self.I) -> Self.O:
        comptime if E.IS_TRACING:
            var t0 = exec.on_stage_start(get_function_name[Self.Func]())
            var res = Self.Func(inp)
            exec.on_stage_end(get_function_name[Self.Func](), t0)
            return res^
        else:
            return Self.Func(inp)

    @staticmethod
    def _emit_graph(mut builder: GraphBuilder, entries: List[Int]) -> List[Int]:
        var label = String(
            get_function_name[Self.Func](),
            " (",
            reflect[Self.In].name(),
            " -> ",
            reflect[Self.Out].name(),
            ")",
        )
        var nid = builder.add_node(label, entries)
        return [nid]

    @inline(.always)
    def __call__(self, inp: Self.I) -> Self.O:
        return Self.run_sequential(inp)

    @inline(.nodebug)
    def __and__[
        Other: ComptStage, //
    ](self, other: Other) -> Parallel[Self, Other] where (
        not Other._IS_PARALLEL
    ) and (Self.In == Other.I):
        return {}

    @inline(.nodebug)
    def __and__[
        *other_fns: ComptStage
    ](self, other: Parallel[*other_fns]) -> Parallel[
        *_concat_many[TypeList.Of[Trait=ComptStage, Self](), other_fns]()
    ] where (
        AllSameInput[other_fns]
        and AllSameInput[
            _concat_many[TypeList.Of[Trait=ComptStage, Self](), other_fns]()
        ]
    ):
        return {}

    @inline(.nodebug)
    def __or__[
        Other: ComptStage, //
    ](self, other: Other) -> Sequence[Self, Other] where Self.Out == Other.I:
        return {}


@fieldwise_init
struct Group[Inner: ComptStage](
    ComptStage, Copyable, Movable, TrivialRegisterPassable
):
    """Opaque comptime wrapper preventing `&` from flattening `Inner`."""

    comptime I = Self.Inner.I
    comptime O = Self.Inner.O
    comptime NODE_COUNT: Int = Self.Inner.NODE_COUNT
    comptime DEPTH: Int = Self.Inner.DEPTH
    comptime MAX_FANOUT: Int = Self.Inner.MAX_FANOUT
    comptime GROUP_COUNT: Int = Self.Inner.GROUP_COUNT + 1

    comptime comptime_run[value: Self.I]: Self.O = Self.run_sequential(value)
    """Evaluates this grouped pipeline at compile time."""

    @staticmethod
    @inline(.always)
    def run_sequential(inp: Self.I) -> Self.O:
        return Self.Inner.run_sequential(inp)

    @staticmethod
    @inline(.always)
    def run_with[E: PipelineExecutor](mut exec: E, inp: Self.I) -> Self.O:
        return Self.Inner.run_with(exec, inp)

    @staticmethod
    def _emit_graph(mut builder: GraphBuilder, entries: List[Int]) -> List[Int]:
        builder.begin_group()
        var exits = Self.Inner._emit_graph(builder, entries)
        builder.end_group()
        return exits^

    @inline(.always)
    def __call__(self, inp: Self.I) -> Self.O:
        return Self.run_sequential(inp)

    @inline(.nodebug)
    def __and__[
        Other: ComptStage, //
    ](self, other: Other) -> Parallel[Self, Other] where (
        not Other._IS_PARALLEL
    ) and (Self.I == Other.I):
        return {}

    @inline(.nodebug)
    def __and__[
        *other_fns: ComptStage
    ](self, other: Parallel[*other_fns]) -> Parallel[
        *_concat_many[TypeList.Of[Trait=ComptStage, Self](), other_fns]()
    ] where (
        AllSameInput[other_fns]
        and AllSameInput[
            _concat_many[TypeList.Of[Trait=ComptStage, Self](), other_fns]()
        ]
    ):
        return {}

    @inline(.nodebug)
    def __or__[
        Other: ComptStage, //
    ](self, other: Other) -> Sequence[Self, Other] where Self.O == Other.I:
        return {}


@fieldwise_init
struct Parallel[*fns: ComptStage](
    ComptStage, Copyable, Movable, TrivialRegisterPassable
) where AllSameInput[fns]:
    """Associatively flattened comptime parallel fan-out (`a & b & c`).

    Evaluates sequentially during `comptime_run[x]` and concurrently on Perno's
    Heartbeat compute pool at runtime via `run(ctx, x)` / `run(rt, x)`.
    """

    comptime I = Self.fns[0].I
    comptime _IS_PARALLEL: Bool = True
    comptime O = Tuple[*Self.fns.Map[FnToOut]()]
    comptime NODE_COUNT: Int = Self.fns.reduce_idx[0, _SumNodeCount]
    comptime DEPTH: Int = Self.fns.reduce_idx[0, _MaxDepth]
    comptime MAX_FANOUT: Int = Self.fns.reduce_idx[0, _SumMaxFanout]
    comptime GROUP_COUNT: Int = Self.fns.reduce_idx[0, _SumGroupCount]

    comptime comptime_run[value: Self.I]: Self.O = Self.run_sequential(value)
    """Evaluates all branches sequentially at compile time."""

    @staticmethod
    @inline(.always)
    def run_sequential(val: Self.I) -> Self.O:
        return par_exec_sequential[*Self.fns](val)

    @staticmethod
    @inline(.always)
    def run_with[E: PipelineExecutor](mut exec: E, val: Self.I) -> Self.O:
        return par_exec_with[E, *Self.fns](exec, val)

    @staticmethod
    def _emit_graph(mut builder: GraphBuilder, entries: List[Int]) -> List[Int]:
        var exits = List[Int]()
        comptime for ci in range(Self.fns.length):
            var branch_exits = Self.fns[ci]._emit_graph(builder, entries)
            for ex in branch_exits:
                exits.append(ex)
        return exits^

    @inline(.always)
    def __call__(self, val: Self.I) -> Self.O:
        return Self.run_sequential(val)

    @inline(.nodebug)
    def __and__[
        Other: ComptStage, //
    ](self, other: Other) -> Parallel[*_concat_one[Self.fns, Other]()] where (
        not Other._IS_PARALLEL
    ) and AllSameInput[_concat_one[Self.fns, Other]()]:
        return {}

    @inline(.nodebug)
    def __and__[
        *other_fns: ComptStage
    ](self, other: Parallel[*other_fns]) -> Parallel[
        *_concat_many[Self.fns, other_fns]()
    ] where (
        AllSameInput[other_fns]
        and AllSameInput[_concat_many[Self.fns, other_fns]()]
    ):
        return {}

    @inline(.nodebug)
    def __or__[
        Other: ComptStage, //
    ](self, other: Other) -> Sequence[Self, Other] where Self.O == Other.I:
        return {}


@fieldwise_init
struct Sequence[*fns: ComptStage](
    ComptStage, Copyable, Movable, TrivialRegisterPassable
) where AllPipeable[fns]:
    """Sequential composition of zero-sized compile-time stages (`a | b | c`).
    """

    comptime I = Self.fns[0].I
    comptime O = Self.fns[Self.fns.length - 1].O
    comptime NODE_COUNT: Int = Self.fns.reduce_idx[0, _SumNodeCount]
    comptime DEPTH: Int = Self.fns.reduce_idx[0, _SumDepth]
    comptime MAX_FANOUT: Int = Self.fns.reduce_idx[0, _MaxFanout]
    comptime GROUP_COUNT: Int = Self.fns.reduce_idx[0, _SumGroupCount]

    comptime comptime_run[value: Self.I]: Self.O = Self.run_sequential(value)
    """Evaluates this entire sequential pipeline at compile time."""

    @staticmethod
    @inline(.always)
    def run_sequential(val: Self.I) -> Self.O:
        return seq_exec_sequential[*Self.fns](val)

    @staticmethod
    @inline(.always)
    def run_with[E: PipelineExecutor](mut exec: E, val: Self.I) -> Self.O:
        return seq_exec_with[E, *Self.fns](exec, val)

    @staticmethod
    def _emit_graph(mut builder: GraphBuilder, entries: List[Int]) -> List[Int]:
        var current = entries.copy()
        comptime for ci in range(Self.fns.length):
            current = Self.fns[ci]._emit_graph(builder, current)
        return current^

    @inline(.always)
    def __call__(self, val: Self.I) -> Self.O:
        return Self.run_sequential(val)

    @inline(.nodebug)
    def __and__[
        Other: ComptStage, //
    ](self, other: Other) -> Parallel[Self, Other] where (
        not Other._IS_PARALLEL
    ) and (Self.I == Other.I):
        return {}

    @inline(.nodebug)
    def __and__[
        *other_fns: ComptStage
    ](self, other: Parallel[*other_fns]) -> Parallel[
        *_concat_many[TypeList.Of[Trait=ComptStage, Self](), other_fns]()
    ] where (
        AllSameInput[other_fns]
        and AllSameInput[
            _concat_many[TypeList.Of[Trait=ComptStage, Self](), other_fns]()
        ]
    ):
        return {}

    @inline(.nodebug)
    def __or__[
        Other: ComptStage, //
    ](self, other: Other) -> Sequence[
        *_concat_one[Self.fns, Other]()
    ] where AllPipeable[_concat_one[Self.fns, Other]()]:
        return {}


# ===-----------------------------------------------------------------------===#
# Single Front-Door `Runtime` Runners for Comptime Pipelines
# ===-----------------------------------------------------------------------===#


def compt_rt_run[
    S: ComptStage,
    P: Proactor,
](mut rt: Runtime[P], arg: S.I, shard_idx: Int = 0) -> S.O:
    """Executes an entire `ComptStage` DAG on `rt` via a SINGLE `rt.compute(...)` entry.
    """
    var arg_ptr = Pointer(to=arg).unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var ap_raw = (
        arg_ptr.unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(ap_raw)

    def _entry(mut ctx: ComputeCtx) {imm arg_ptr} -> S.O:
        var exec = HeartbeatExecutor(ctx)
        return S.run_with(exec, arg_ptr[])

    var out = rt.compute(_entry, shard_idx)
    _pin_keep_alive(ap_raw)
    return out^


def compt_rt_run_traced[
    S: ComptStage,
    P: Proactor,
](mut rt: Runtime[P], arg: S.I, shard_idx: Int = 0) -> Tuple[S.O, TraceReport]:
    """Executes an entire `ComptStage` DAG on `rt` (SINGLE `rt.compute(...)` entry) with tracing.
    """
    var arg_ptr = Pointer(to=arg).unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var ap_raw = (
        arg_ptr.unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(ap_raw)
    var clock = CalibratedClock()

    def _entry(
        mut ctx: ComputeCtx,
    ) {imm arg_ptr, imm clock} -> Tuple[S.O, TraceReport]:
        var exec = TracingExecutor(
            HeartbeatExecutor(ctx), clock, capacity=S.NODE_COUNT
        )
        var out = S.run_with(exec, arg_ptr[])
        return (out^, exec^.take_report())

    var pair = rt.compute(_entry, shard_idx)
    _pin_keep_alive(ap_raw)
    return pair^
