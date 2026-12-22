"""Core Perno compute pipeline stages, `|`/`&`/`group(...)` algebra, and runners.

Provides:
  - `Stage` and `ComposableStage` traits with compile-time DAG metrics
    (`NODE_COUNT`, `DEPTH`, `MAX_FANOUT`, `GROUP_COUNT`, `graph_stats()`),
    `to_mermaid()`, `to_dot()`, and pluggable `run_with[E: PipelineExecutor]`.
  - Borrowed zero-allocation composition (`Sequence`, `Parallel`, `Group`,
    `group(...)`, `Fn`, `fn_stage(...)`, `UnitFn`, `Named`, `named[...]`).
  - Value-owning composition (`Owned`, `OwnedSequence`, `OwnedParallel`,
    `OwnedGroup`, `owned(...)`, `owned_group(...)`).
  - Single front-door `Runtime` execution (`rt_run`, `rt_run_traced`,
    `stage.run(rt, x)`): enters `rt.compute(...)` **EXACTLY ONCE** for the
    entire DAG so every nested `|` and `&` stage runs on Perno's Heartbeat
    compute pool with ~1 ns splits and zero per-stage submission RTT.
"""

from std.builtin.rebind import downcast, rebind_var
from std.collections import Array, List
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.reflection import reflect

from perno.mem.clock import CalibratedClock
from perno.proactor.traits import Proactor
from perno.sched.heartbeat import ComputeCtx
from perno.sched.runtime import Runtime

from perno_compute.pipeline._util import _pin_keep_alive, _uninit
from perno_compute.pipeline.executors import (
    BranchTracingExecutor,
    HeartbeatExecutor,
    InlineExecutor,
    PipelineExecutor,
    TracingExecutor,
)
from perno_compute.pipeline.introspect import GraphBuilder, GraphStats
from perno_compute.pipeline.tracing import BranchTraceBuffer, TraceReport


# ===-----------------------------------------------------------------------===#
# Compile-Time Stage TypeList Helpers
# ===-----------------------------------------------------------------------===#

comptime StageToOut[t: Stage] = t.O

comptime StageToPtr[o: ImmOrigin, t: Stage]: Movable & Deinitable = Pointer[
    t, origin=o
]

comptime StageInIs[T: AnyType, S: Stage] = T == S.I

comptime AllSameStageInput[elems: TypeList[Trait=Stage, _]] = elems.all[
    StageInIs[elems[0].I, _]
]()

comptime _concat_stage_one[
    v1: TypeList[Trait=Stage, _], v2: Stage
] = TypeList._Concat[v1.values, TypeList.Of[Trait=Stage, v2].values]

comptime _concat_stage_many[
    v1: TypeList[Trait=Stage, _], v2: TypeList[Trait=Stage, _]
] = TypeList._Concat[v1.values, v2.values]

comptime _SumNodeCount[
    Prev: Int, Elem: Stage, Idx: Int
] = Prev + Elem.NODE_COUNT

comptime _SumMaxFanout[
    Prev: Int, Elem: Stage, Idx: Int
] = Prev + Elem.MAX_FANOUT

comptime _MaxDepth[
    Prev: Int, Elem: Stage, Idx: Int
] = Elem.DEPTH if Elem.DEPTH > Prev else Prev

comptime _SumGroupCount[
    Prev: Int, Elem: Stage, Idx: Int
] = Prev + Elem.GROUP_COUNT

comptime _MovableStage = Stage & Movable & Deinitable

comptime _OwnedStageInIs[T: AnyType, S: _MovableStage] = T == S.I

comptime _AllSameOwnedInput[
    elems: TypeList[Trait=_MovableStage, _]
] = elems.all[_OwnedStageInIs[elems[0].I, _]]()

comptime _OwnedStageToOut[t: _MovableStage] = t.O

comptime _concat_owned_one[
    v1: TypeList[Trait=_MovableStage, _], v2: _MovableStage
] = TypeList._Concat[v1.values, TypeList.Of[Trait=_MovableStage, v2].values]

comptime _concat_owned_many[
    v1: TypeList[Trait=_MovableStage, _],
    v2: TypeList[Trait=_MovableStage, _],
] = TypeList._Concat[v1.values, v2.values]

comptime _OwnedSumNodeCount[
    Prev: Int, Elem: _MovableStage, Idx: Int
] = Prev + Elem.NODE_COUNT

comptime _OwnedSumMaxFanout[
    Prev: Int, Elem: _MovableStage, Idx: Int
] = Prev + Elem.MAX_FANOUT

comptime _OwnedMaxDepth[
    Prev: Int, Elem: _MovableStage, Idx: Int
] = Elem.DEPTH if Elem.DEPTH > Prev else Prev

comptime _OwnedSumGroupCount[
    Prev: Int, Elem: _MovableStage, Idx: Int
] = Prev + Elem.GROUP_COUNT


@inline(.always)
def _init_branch_bufs[N: Int](out bufs: Array[BranchTraceBuffer, N]):
    bufs = Array[BranchTraceBuffer, N](
        fill_with=lambda (_i: Int) -> BranchTraceBuffer: BranchTraceBuffer()
    )


# ===-----------------------------------------------------------------------===#
# Stage & ComposableStage Traits
# ===-----------------------------------------------------------------------===#


trait Stage:
    """Base trait for Perno compute pipeline stages.

    Every stage carries static compile-time topology metrics (`NODE_COUNT`,
    `DEPTH`, `MAX_FANOUT`, `GROUP_COUNT`) with zero runtime overhead unless
    `graph_stats()`, `to_mermaid()`, or `to_dot()` is explicitly called.
    """

    comptime I: AnyType
    """Input type."""
    comptime O: Movable & Deinitable
    """Output type."""
    comptime _IS_PARALLEL: Bool = False
    """Internal marker distinguishing flat `Parallel` stages for associative `&`."""
    comptime _USES_EXECUTOR: Bool = False
    """Whether `run_with` dispatches parallel or nested work through `PipelineExecutor`."""
    comptime NODE_COUNT: Int = 1
    """Total leaf/operation nodes in this stage's DAG."""
    comptime DEPTH: Int = 1
    """Critical path length through this stage's DAG."""
    comptime MAX_FANOUT: Int = 1
    """Maximum simultaneous parallel branch width in this stage's DAG."""
    comptime GROUP_COUNT: Int = 0
    """Number of explicit `group(...)` subgraph wrappers in this stage's DAG."""

    def __call__(self, arg: Self.I) -> Self.O:
        """Executes this stage inline on the current thread (zero TLS, zero alloc).
        """
        ...

    @staticmethod
    def stage_name() -> StaticString:
        """Human-readable compile-time label for this stage."""
        return reflect[Self].name()

    @staticmethod
    def graph_stats() -> GraphStats:
        """Returns pure compile-time structural metrics for this stage's DAG."""
        return GraphStats(
            Self.NODE_COUNT,
            Self.DEPTH,
            Self.MAX_FANOUT,
            Self.GROUP_COUNT,
        )

    def stats(self) -> GraphStats:
        """Instance convenience wrapper returning `Self.graph_stats()`."""
        return Self.graph_stats()

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        """Emits DAG nodes and edges for this stage into `builder`."""
        var label = String(
            Self.stage_name(),
            " (",
            reflect[Self.I].name(),
            " -> ",
            reflect[Self.O].name(),
            ")",
        )
        var nid = builder.add_node(label, entries)
        return [nid]

    def to_mermaid(self) -> String:
        """Renders this pipeline DAG as a Mermaid `flowchart LR` diagram."""
        var b = GraphBuilder(is_dot=False)
        _ = self._emit_graph(b, List[Int]())
        return b.finish()

    def to_dot(self) -> String:
        """Renders this pipeline DAG as a Graphviz DOT `digraph`."""
        var b = GraphBuilder(is_dot=True)
        _ = self._emit_graph(b, List[Int]())
        return b.finish()

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        """Executes this stage under `exec` with 100% compile-time tracing DCE.
        """
        comptime if E.IS_TRACING:
            var t0 = exec.on_stage_start(Self.stage_name())
            var res = self(arg)
            exec.on_stage_end(Self.stage_name(), t0)
            return res^
        else:
            return self(arg)

    @inline(.always)
    def run_inline(self, arg: Self.I) -> Self.O:
        """Executes this pipeline sequentially on `InlineExecutor`."""
        var exec = InlineExecutor()
        return self.run_with(exec, arg)

    @inline(.always)
    def run(self, mut ctx: ComputeCtx, arg: Self.I) -> Self.O:
        """Executes this pipeline in parallel directly on Perno's `ComputeCtx`.
        """
        var exec = HeartbeatExecutor(ctx)
        return self.run_with(exec, arg)

    @inline(.always)
    def run[
        P: Proactor
    ](self, mut rt: Runtime[P], arg: Self.I, shard_idx: Int = 0) -> Self.O:
        """Executes this entire pipeline on `rt` via a SINGLE `rt.compute(...)` entry.
        """
        return rt_run(rt, self, arg, shard_idx)

    def run_traced(
        self, mut ctx: ComputeCtx, arg: Self.I
    ) -> Tuple[Self.O, TraceReport]:
        """Executes this pipeline in parallel on `ctx` with lock-free per-branch tracing.
        """
        var exec = TracingExecutor(
            HeartbeatExecutor(ctx), capacity=Self.NODE_COUNT
        )
        var out = self.run_with(exec, arg)
        return (out^, exec^.take_report())

    def run_traced[
        P: Proactor
    ](self, mut rt: Runtime[P], arg: Self.I, shard_idx: Int = 0) -> Tuple[
        Self.O, TraceReport
    ]:
        """Executes this entire pipeline on `rt` (SINGLE `rt.compute(...)` entry) with tracing.
        """
        return rt_run_traced(rt, self, arg, shard_idx)


trait ComposableStage(Stage):
    """Mixin trait providing `|` (sequential pipe) and associatively flattened `&` (fan-out).
    """

    def __or__[
        so: ImmOrigin,
        oo: ImmOrigin,
        Other: Stage,
    ](ref[so] self, ref[oo] other: Other) -> Sequence[
        O1=so, O2=oo, T1=Self, T2=Other
    ]:
        comptime assert Self.O == Other.I, (
            "Pipeline `|` type mismatch: stage "
            + reflect[Self].name()
            + " outputs "
            + reflect[Self.O].name()
            + ", but "
            + reflect[Other].name()
            + " expects "
            + reflect[Other.I].name()
        )
        return {self, other}

    def __and__[
        so: ImmOrigin,
        oo: ImmOrigin,
        Other: ComposableStage,
    ](ref[so] self, ref[oo] other: Other) -> Parallel[
        origin=origin_of(so, oo), Self, Other
    ]:
        comptime assert AllSameStageInput[
            TypeList.Of[Trait=Stage, Self, Other]()
        ], (
            "Pipeline `&` input type mismatch: "
            + reflect[Self].name()
            + " takes "
            + reflect[Self.I].name()
            + ", while "
            + reflect[Other].name()
            + " takes "
            + reflect[Other.I].name()
        )
        return {self, other}

    def __and__[
        so: ImmOrigin,
        po: ImmOrigin,
        *other_elems: Stage,
    ](
        ref[so] self,
        other: Parallel[origin=po, *other_elems],
        out final: Parallel[
            origin=origin_of(so, po),
            *_concat_stage_many[
                TypeList.Of[Trait=Stage, Self](), other_elems
            ](),
        ],
    ):
        comptime assert AllSameStageInput[
            _concat_stage_many[TypeList.Of[Trait=Stage, Self](), other_elems]()
        ], (
            "Pipeline `&` flattened input type mismatch: "
            + reflect[Self].name()
            + " takes "
            + reflect[Self.I].name()
            + ", incompatible with RHS Parallel branch input "
            + reflect[other_elems[0].I].name()
        )
        final = _uninit[type_of(final)]()
        comptime t0 = type_of(final.tasks[0])
        Pointer(to=final.tasks[0]).unsafe_write(
            rebind_var[t0](Pointer(to=self))
        )
        comptime for i in range(other_elems.length):
            var ptr = rebind[Pointer[other_elems[i], po]](other.tasks[i])
            comptime ti = type_of(final.tasks[i + 1])
            Pointer(to=final.tasks[i + 1]).unsafe_write(rebind_var[ti](ptr))

    @inline(.always)
    def grouped[so: ImmOrigin](ref[so] self) -> Group[origin=so, Self]:
        """Wraps `self` as an opaque `Group` (`s.grouped()`, avoiding `group` name collision, `11.7`).
        """
        return Group[origin=so, Self](self)


# ===-----------------------------------------------------------------------===#
# Borrowed Zero-Allocation Structural Combinators (Sequence, Parallel, Group)
# ===-----------------------------------------------------------------------===#


struct Sequence[
    O1: ImmOrigin,
    O2: ImmOrigin,
    T1: Stage,
    T2: Stage,
](ComposableStage):
    """Sequential composition of two borrowed stages (`t1 | t2`)."""

    comptime I = Self.T1.I
    comptime O = Self.T2.O
    comptime _USES_EXECUTOR: Bool = True
    comptime NODE_COUNT: Int = Self.T1.NODE_COUNT + Self.T2.NODE_COUNT
    comptime DEPTH: Int = Self.T1.DEPTH + Self.T2.DEPTH
    comptime MAX_FANOUT: Int = (
        Self.T1.MAX_FANOUT if Self.T1.MAX_FANOUT
        > Self.T2.MAX_FANOUT else Self.T2.MAX_FANOUT
    )
    comptime GROUP_COUNT: Int = Self.T1.GROUP_COUNT + Self.T2.GROUP_COUNT

    var t1: Pointer[Self.T1, Self.O1]
    var t2: Pointer[Self.T2, Self.O2]

    def __init__(
        out self, ref[Self.O1] t1: Self.T1, ref[Self.O2] t2: Self.T2
    ) where Self.T1.O == Self.T2.I:
        self.t1 = Pointer(to=t1)
        self.t2 = Pointer(to=t2)

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return self.t2[](rebind[Self.T2.I](self.t1[](arg)))

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        var mid = self.t1[].run_with(exec, arg)
        return self.t2[].run_with(exec, rebind[Self.T2.I](mid))

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        var mid = self.t1[]._emit_graph(builder, entries)
        return self.t2[]._emit_graph(builder, mid)


struct Group[origin: ImmOrigin, //, Inner: Stage](ComposableStage):
    """Opaque wrapper preventing `&` from flattening an inner `Parallel` stage.
    """

    comptime I = Self.Inner.I
    comptime O = Self.Inner.O
    comptime _USES_EXECUTOR: Bool = Self.Inner._USES_EXECUTOR
    comptime NODE_COUNT: Int = Self.Inner.NODE_COUNT
    comptime DEPTH: Int = Self.Inner.DEPTH
    comptime MAX_FANOUT: Int = Self.Inner.MAX_FANOUT
    comptime GROUP_COUNT: Int = Self.Inner.GROUP_COUNT + 1

    var inner: Pointer[Self.Inner, Self.origin]

    def __init__(out self, ref[Self.origin] inner: Self.Inner):
        self.inner = Pointer(to=inner)

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return self.inner[](arg)

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        return self.inner[].run_with(exec, arg)

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        builder.begin_group()
        var exits = self.inner[]._emit_graph(builder, entries)
        builder.end_group()
        return exits^


def group[
    origin: ImmOrigin, //, Inner: Stage
](ref[origin] inner: Inner) -> Group[origin=origin, Inner]:
    """Wraps a stage as an opaque `Group` so `&` preserves nested tuple output.
    """
    return {inner}


@fieldwise_init
struct _ParUntracedCtx[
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
struct _ParTracedCtx[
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


struct Parallel[
    origin: ImmOrigin,
    //,
    *elements: Stage,
](Stage):
    """Associatively flattened parallel fan-out (`a & b & c -> Tuple[A, B, C]`).

    Dispatches all branches across Perno's Heartbeat compute pool when executed
    with `HeartbeatExecutor` / `ComputeCtx` / `Runtime`, passing each executing
    worker's own `ComputeCtx` down into nested sub-stages (zero ambient TLS,
    zero mutex contention, zero heap allocations).
    """

    comptime I = Self.elements[0].I
    comptime _IS_PARALLEL: Bool = True
    comptime _USES_EXECUTOR: Bool = True
    comptime ResElems = Self.elements.Map[StageToOut]()
    comptime PtrElems = Self.elements.Map[StageToPtr[Self.origin, _]]()
    comptime O = Tuple[*Self.ResElems]
    comptime Tasks = Tuple[*Self.PtrElems]

    comptime NODE_COUNT: Int = Self.elements.reduce_idx[0, _SumNodeCount]
    comptime DEPTH: Int = Self.elements.reduce_idx[0, _MaxDepth]
    comptime MAX_FANOUT: Int = Self.elements.reduce_idx[0, _SumMaxFanout]
    comptime GROUP_COUNT: Int = Self.elements.reduce_idx[0, _SumGroupCount]

    var tasks: Self.Tasks

    def __init__(
        out self: Parallel[origin=callables.origin, *Self.elements],
        *callables: *Self.elements,
    ) where AllSameStageInput[Self.elements]:
        self.tasks = _uninit[type_of(self.tasks)]()
        comptime for i in range(Self.elements.length):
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
            _ParUntracedCtx[
                Self.Tasks,
                Self.I,
                Self.O,
                tasks_orig,
                in_orig,
                out_orig,
            ]
        ]()
        comptime N = Self.elements.length
        comptime for i in range(N):
            if idx == i:
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref task_i = rebind[
                    Pointer[Self.elements[i], origin=Self.origin]
                ](cptr[].tasks_ptr[][i])
                ref in_val = rebind[Self.elements[i].I](cptr[].in_ptr[])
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
            _ParTracedCtx[
                Self.Tasks,
                Self.I,
                Self.O,
                tasks_orig,
                in_orig,
                out_orig,
                bufs_orig,
            ]
        ]()
        comptime N = Self.elements.length
        comptime for i in range(N):
            if idx == i:
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref task_i = rebind[
                    Pointer[Self.elements[i], origin=Self.origin]
                ](cptr[].tasks_ptr[][i])
                ref in_val = rebind[Self.elements[i].I](cptr[].in_ptr[])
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
    def __call__(self, v: Self.I) -> Self.O:
        var exec = InlineExecutor()
        return self.run_with(exec, v)

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, v: Self.I) -> Self.O:
        var _out_tp = _uninit[Self.O]()
        comptime N = Self.elements.length
        comptime if not E.IS_PARALLEL:
            comptime for i in range(N):
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref task_i = rebind[
                    Pointer[Self.elements[i], origin=Self.origin]
                ](self.tasks[i])
                ref in_value = rebind[Self.elements[i].I](v)
                Pointer(to=_out_tp[i]).unsafe_bitcast[to]().unsafe_write(
                    rebind_var[to](task_i[].run_with(exec, in_value))
                )
            return _out_tp^
        else:
            var tasks_ptr = Pointer(to=self.tasks)
            var in_ptr = Pointer(to=v)
            var out_ptr = Pointer(to=_out_tp)
            comptime if E.IS_TRACING:
                var branch_bufs = _init_branch_bufs[N]()
                var bufs_ptr = branch_bufs.unsafe_ptr()
                var ctx = _ParTracedCtx(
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
                return _out_tp^
            else:
                var ctx = _ParUntracedCtx(tasks_ptr, in_ptr, out_ptr)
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
                return _out_tp^

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        var exits = List[Int]()
        comptime for i in range(Self.elements.length):
            ref task_i = rebind[Pointer[Self.elements[i], origin=Self.origin]](
                self.tasks[i]
            )
            var branch_exits = task_i[]._emit_graph(builder, entries)
            for ex in branch_exits:
                exits.append(ex)
        return exits^

    def __or__[
        so: ImmOrigin,
        oo: ImmOrigin,
        Other: Stage,
    ](ref[so] self, ref[oo] other: Other) -> Sequence[
        O1=so, O2=oo, T1=Self, T2=Other
    ] where (Self.O == Other.I):
        return {self, other}

    def __and__[
        oo: ImmOrigin, Other: Stage
    ](
        self,
        ref[oo] other: Other,
        out final: Parallel[
            origin=origin_of(Self.origin, oo),
            *_concat_stage_one[Self.elements, Other](),
        ],
    ) where (not Other._IS_PARALLEL) and AllSameStageInput[
        _concat_stage_one[Self.elements, Other]()
    ]:
        final = _uninit[type_of(final)]()
        comptime for i in range(Self.elements.length):
            var ptr = rebind[Pointer[Self.elements[i], Self.origin]](
                self.tasks[i]
            )
            comptime ti = type_of(final.tasks[i])
            Pointer(to=final.tasks[i]).unsafe_write(rebind_var[ti](ptr))
        comptime last_t = type_of(final.tasks[Self.elements.length])
        Pointer(to=final.tasks[Self.elements.length]).unsafe_write(
            rebind_var[last_t](Pointer(to=other))
        )

    def __and__[
        po: ImmOrigin, *other_elems: Stage
    ](
        self,
        other: Parallel[origin=po, *other_elems],
        out final: Parallel[
            origin=origin_of(Self.origin, po),
            *_concat_stage_many[Self.elements, other_elems](),
        ],
    ) where AllSameStageInput[_concat_stage_many[Self.elements, other_elems]()]:
        final = _uninit[type_of(final)]()
        comptime for i in range(Self.elements.length):
            var ptr = rebind[Pointer[Self.elements[i], Self.origin]](
                self.tasks[i]
            )
            comptime ti = type_of(final.tasks[i])
            Pointer(to=final.tasks[i]).unsafe_write(rebind_var[ti](ptr))
        comptime for j in range(other_elems.length):
            var ptr = rebind[Pointer[other_elems[j], po]](other.tasks[j])
            comptime tj = type_of(final.tasks[Self.elements.length + j])
            Pointer(to=final.tasks[Self.elements.length + j]).unsafe_write(
                rebind_var[tj](ptr)
            )

    @inline(.always)
    def grouped[so: ImmOrigin](ref[so] self) -> Group[origin=so, Self]:
        """Wraps this `Parallel` fan-out as an opaque `Group` (`(a & b).grouped()`, `11.7`).
        """
        return Group[origin=so, Self](self)


# ===-----------------------------------------------------------------------===#
# Leaf Function Stages & Zero-Cost `Named` Wrapper
# ===-----------------------------------------------------------------------===#


@fieldwise_init("implicit")
struct Fn[In: AnyType, Out: Movable & Deinitable](
    ComposableStage, Copyable, Movable
):
    """Wraps a thin function pointer as a zero-overhead `ComposableStage`."""

    comptime I = Self.In
    comptime O = Self.Out

    var func: def(Self.In) thin -> Self.Out

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return self.func(arg)


def fn_stage[
    In: AnyType, Out: Movable & Deinitable
](func: def(In) thin -> Out) -> Fn[In, Out]:
    """Lifts a thin function into a `ComposableStage`."""
    return Fn[In, Out](func)


@fieldwise_init("implicit")
struct UnitFn(ComposableStage, Copyable, Movable):
    """Wraps a zero-argument void function (`NoneType -> NoneType`) as a `ComposableStage`.
    """

    comptime I = NoneType
    comptime O = NoneType

    var func: def() thin

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        self.func()
        return None


struct Named[origin: ImmOrigin, //, label: StaticString, Inner: Stage](
    ComposableStage
):
    """Zero-byte compile-time label wrapper for clear Mermaid/DOT diagrams & traces.
    """

    comptime I = Self.Inner.I
    comptime O = Self.Inner.O
    comptime _USES_EXECUTOR: Bool = Self.Inner._USES_EXECUTOR
    comptime NODE_COUNT: Int = Self.Inner.NODE_COUNT
    comptime DEPTH: Int = Self.Inner.DEPTH
    comptime MAX_FANOUT: Int = Self.Inner.MAX_FANOUT
    comptime GROUP_COUNT: Int = Self.Inner.GROUP_COUNT

    var inner: Pointer[Self.Inner, Self.origin]

    def __init__(out self, ref[Self.origin] inner: Self.Inner):
        self.inner = Pointer(to=inner)

    @staticmethod
    def stage_name() -> StaticString:
        return Self.label

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return self.inner[](arg)

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        comptime if E.IS_TRACING:
            comptime if Self.Inner.NODE_COUNT == 1:
                var t0 = exec.on_stage_start(Self.label)
                var res: Self.O
                comptime if Self.Inner._USES_EXECUTOR and (
                    E.IS_PARALLEL or E.IS_CANCELLABLE
                ):
                    var uexec = exec.as_untraced()
                    res = self.inner[].run_with(uexec, arg)
                else:
                    res = self.inner[](arg)
                exec.on_stage_end(Self.label, t0)
                return res^
            else:
                return self.inner[].run_with(exec, arg)
        else:
            return self.inner[].run_with(exec, arg)

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        comptime if Self.Inner.NODE_COUNT == 1:
            var text = String(
                Self.label,
                " (",
                reflect[Self.I].name(),
                " -> ",
                reflect[Self.O].name(),
                ")",
            )
            var nid = builder.add_node(text, entries)
            return [nid]
        else:
            builder.begin_group(String(Self.label))
            var exits = self.inner[]._emit_graph(builder, entries)
            builder.end_group()
            return exits^


def named[
    origin: ImmOrigin, //, label: StaticString, Inner: Stage
](ref[origin] inner: Inner) -> Named[origin=origin, label, Inner]:
    """Attaches a zero-cost compile-time label to a stage for diagrams & traces.
    """
    return {inner}


# ===-----------------------------------------------------------------------===#
# Value-Owning Pipelines (Factory-Returnable, Zero Dangling Origins)
# ===-----------------------------------------------------------------------===#


struct OwnedSequence[T1: _MovableStage, T2: _MovableStage](Movable, Stage):
    """Value-owning sequential composition of two stages."""

    comptime I = Self.T1.I
    comptime O = Self.T2.O
    comptime _USES_EXECUTOR: Bool = True
    comptime NODE_COUNT: Int = Self.T1.NODE_COUNT + Self.T2.NODE_COUNT
    comptime DEPTH: Int = Self.T1.DEPTH + Self.T2.DEPTH
    comptime MAX_FANOUT: Int = (
        Self.T1.MAX_FANOUT if Self.T1.MAX_FANOUT
        > Self.T2.MAX_FANOUT else Self.T2.MAX_FANOUT
    )
    comptime GROUP_COUNT: Int = Self.T1.GROUP_COUNT + Self.T2.GROUP_COUNT

    var t1: Self.T1
    var t2: Self.T2

    def __init__(
        out self, var t1: Self.T1, var t2: Self.T2
    ) where Self.T1.O == Self.T2.I:
        self.t1 = t1^
        self.t2 = t2^

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return self.t2(rebind[Self.T2.I](self.t1(arg)))

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        var mid = self.t1.run_with(exec, arg)
        return self.t2.run_with(exec, rebind[Self.T2.I](mid))

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        var mid = self.t1._emit_graph(builder, entries)
        return self.t2._emit_graph(builder, mid)

    def __or__[
        Other: _MovableStage
    ](deinit self, var other: Other) -> OwnedSequence[Self, Other] where (
        Self.O == Other.I
    ):
        return OwnedSequence(self^, other^)

    @inline(.always)
    def grouped(deinit self) -> OwnedGroup[Self]:
        """Wraps this stage as an opaque `OwnedGroup` (`11.7`)."""
        return OwnedGroup[Self](self^)

    def __and__[
        Other: _MovableStage
    ](deinit self, var other: Other) -> OwnedParallel[Self, Other] where (
        not Other._IS_PARALLEL
    ) and (Self.I == Other.I):
        return OwnedParallel[Self, Other]((self^, other^))

    def __and__[
        *other_elems: _MovableStage
    ](deinit self, var other: OwnedParallel[*other_elems]) -> OwnedParallel[
        *_concat_owned_many[
            TypeList.Of[Trait=_MovableStage, Self](), other_elems
        ]()
    ] where _AllSameOwnedInput[
        _concat_owned_many[
            TypeList.Of[Trait=_MovableStage, Self](), other_elems
        ]()
    ]:
        comptime Res = OwnedParallel[
            *_concat_owned_many[
                TypeList.Of[Trait=_MovableStage, Self](), other_elems
            ]()
        ]
        return Res(
            rebind_var[Res.Tasks](Tuple(self^).concat(other^._into_tasks()))
        )


struct OwnedParallel[*elements: _MovableStage](Movable, Stage):
    """Value-owning flat parallel fan-out executing on Perno's Heartbeat pool.
    """

    comptime I = Self.elements[0].I
    comptime _IS_PARALLEL: Bool = True
    comptime _USES_EXECUTOR: Bool = True
    comptime ResElems = Self.elements.Map[_OwnedStageToOut]()
    comptime O = Tuple[*Self.ResElems]
    comptime Tasks = Tuple[*Self.elements]

    comptime NODE_COUNT: Int = Self.elements.reduce_idx[0, _OwnedSumNodeCount]
    comptime DEPTH: Int = Self.elements.reduce_idx[0, _OwnedMaxDepth]
    comptime MAX_FANOUT: Int = Self.elements.reduce_idx[0, _OwnedSumMaxFanout]
    comptime GROUP_COUNT: Int = Self.elements.reduce_idx[0, _OwnedSumGroupCount]

    var tasks: Self.Tasks

    def __init__(
        out self, var tasks: Self.Tasks
    ) where _AllSameOwnedInput[Self.elements]:
        self.tasks = tasks^

    def _into_tasks(deinit self) -> Self.Tasks:
        return self.tasks^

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
            _ParUntracedCtx[
                Self.Tasks,
                Self.I,
                Self.O,
                tasks_orig,
                in_orig,
                out_orig,
            ]
        ]()
        comptime N = Self.elements.length
        comptime for i in range(N):
            if idx == i:
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref in_val = rebind[Self.elements[i].I](cptr[].in_ptr[])
                var child_exec = HeartbeatExecutor(child_ctx)
                var out_elem_ptr = Pointer(to=cptr[].out_ptr[][i])
                out_elem_ptr.unsafe_bitcast[to]().unsafe_write(
                    rebind_var[to](
                        cptr[].tasks_ptr[][i].run_with(child_exec, in_val)
                    )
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
            _ParTracedCtx[
                Self.Tasks,
                Self.I,
                Self.O,
                tasks_orig,
                in_orig,
                out_orig,
                bufs_orig,
            ]
        ]()
        comptime N = Self.elements.length
        comptime for i in range(N):
            if idx == i:
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref in_val = rebind[Self.elements[i].I](cptr[].in_ptr[])
                var b_exec = BranchTracingExecutor(
                    child_ctx,
                    cptr[].clock,
                    cptr[].bufs_ptr.unsafe_offset(i),
                    cptr[].depth,
                )
                var out_elem_ptr = Pointer(to=cptr[].out_ptr[][i])
                out_elem_ptr.unsafe_bitcast[to]().unsafe_write(
                    rebind_var[to](
                        cptr[].tasks_ptr[][i].run_with(b_exec, in_val)
                    )
                )
                return

    @inline(.always)
    def __call__(self, v: Self.I) -> Self.O:
        var exec = InlineExecutor()
        return self.run_with(exec, v)

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, v: Self.I) -> Self.O:
        var _out_tp = _uninit[Self.O]()
        comptime N = Self.elements.length
        comptime if not E.IS_PARALLEL:
            comptime for i in range(N):
                comptime to = downcast[Self.O.Ts[i], Movable]
                ref in_value = rebind[Self.elements[i].I](v)
                Pointer(to=_out_tp[i]).unsafe_bitcast[to]().unsafe_write(
                    rebind_var[to](self.tasks[i].run_with(exec, in_value))
                )
            return _out_tp^
        else:
            var tasks_ptr = Pointer(to=self.tasks)
            var in_ptr = Pointer(to=v)
            var out_ptr = Pointer(to=_out_tp)
            comptime if E.IS_TRACING:
                var branch_bufs = _init_branch_bufs[N]()
                var bufs_ptr = branch_bufs.unsafe_ptr()
                var ctx = _ParTracedCtx(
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
                return _out_tp^
            else:
                var ctx = _ParUntracedCtx(tasks_ptr, in_ptr, out_ptr)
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
                return _out_tp^

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        var exits = List[Int]()
        comptime for i in range(Self.elements.length):
            var branch_exits = self.tasks[i]._emit_graph(builder, entries)
            for ex in branch_exits:
                exits.append(ex)
        return exits^

    def __or__[
        Other: _MovableStage
    ](deinit self, var other: Other) -> OwnedSequence[Self, Other] where (
        Self.O == Other.I
    ):
        return OwnedSequence(self^, other^)

    @inline(.always)
    def grouped(deinit self) -> OwnedGroup[Self]:
        """Wraps this stage as an opaque `OwnedGroup` (`11.7`)."""
        return OwnedGroup[Self](self^)

    def __and__[
        Other: _MovableStage
    ](deinit self, var other: Other) -> OwnedParallel[
        *_concat_owned_one[Self.elements, Other]()
    ] where (not Other._IS_PARALLEL) and _AllSameOwnedInput[
        _concat_owned_one[Self.elements, Other]()
    ]:
        comptime Res = OwnedParallel[*_concat_owned_one[Self.elements, Other]()]
        return Res(rebind_var[Res.Tasks](self.tasks^.concat(Tuple(other^))))

    def __and__[
        *other_elems: _MovableStage
    ](deinit self, var other: OwnedParallel[*other_elems]) -> OwnedParallel[
        *_concat_owned_many[Self.elements, other_elems]()
    ] where _AllSameOwnedInput[
        _concat_owned_many[Self.elements, other_elems]()
    ]:
        comptime Res = OwnedParallel[
            *_concat_owned_many[Self.elements, other_elems]()
        ]
        return Res(
            rebind_var[Res.Tasks](self.tasks^.concat(other^._into_tasks()))
        )


struct OwnedGroup[Inner: _MovableStage](Movable, Stage):
    """Value-owning opaque group preventing `&` from flattening `Inner`."""

    comptime I = Self.Inner.I
    comptime O = Self.Inner.O
    comptime _USES_EXECUTOR: Bool = Self.Inner._USES_EXECUTOR
    comptime NODE_COUNT: Int = Self.Inner.NODE_COUNT
    comptime DEPTH: Int = Self.Inner.DEPTH
    comptime MAX_FANOUT: Int = Self.Inner.MAX_FANOUT
    comptime GROUP_COUNT: Int = Self.Inner.GROUP_COUNT + 1

    var inner: Self.Inner

    def __init__(out self, var inner: Self.Inner):
        self.inner = inner^

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return self.inner(arg)

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        return self.inner.run_with(exec, arg)

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        builder.begin_group()
        var exits = self.inner._emit_graph(builder, entries)
        builder.end_group()
        return exits^

    def __or__[
        Other: _MovableStage
    ](deinit self, var other: Other) -> OwnedSequence[Self, Other] where (
        Self.O == Other.I
    ):
        return OwnedSequence(self^, other^)

    @inline(.always)
    def grouped(deinit self) -> OwnedGroup[Self]:
        """Wraps this stage as an opaque `OwnedGroup` (`11.7`)."""
        return OwnedGroup[Self](self^)

    def __and__[
        Other: _MovableStage
    ](deinit self, var other: Other) -> OwnedParallel[Self, Other] where (
        not Other._IS_PARALLEL
    ) and (Self.I == Other.I):
        return OwnedParallel[Self, Other]((self^, other^))

    def __and__[
        *other_elems: _MovableStage
    ](deinit self, var other: OwnedParallel[*other_elems]) -> OwnedParallel[
        *_concat_owned_many[
            TypeList.Of[Trait=_MovableStage, Self](), other_elems
        ]()
    ] where _AllSameOwnedInput[
        _concat_owned_many[
            TypeList.Of[Trait=_MovableStage, Self](), other_elems
        ]()
    ]:
        comptime Res = OwnedParallel[
            *_concat_owned_many[
                TypeList.Of[Trait=_MovableStage, Self](), other_elems
            ]()
        ]
        return Res(
            rebind_var[Res.Tasks](Tuple(self^).concat(other^._into_tasks()))
        )


struct Owned[Inner: _MovableStage](Movable, Stage):
    """Value-owning pipeline handle whose `|` and `&` move stages by value."""

    comptime I = Self.Inner.I
    comptime O = Self.Inner.O
    comptime _USES_EXECUTOR: Bool = Self.Inner._USES_EXECUTOR
    comptime NODE_COUNT: Int = Self.Inner.NODE_COUNT
    comptime DEPTH: Int = Self.Inner.DEPTH
    comptime MAX_FANOUT: Int = Self.Inner.MAX_FANOUT
    comptime GROUP_COUNT: Int = Self.Inner.GROUP_COUNT

    var inner: Self.Inner

    def __init__(out self, var inner: Self.Inner):
        self.inner = inner^

    @inline(.always)
    def __call__(self, arg: Self.I) -> Self.O:
        return self.inner(arg)

    @inline(.always)
    def run_with[E: PipelineExecutor](self, mut exec: E, arg: Self.I) -> Self.O:
        return self.inner.run_with(exec, arg)

    def _emit_graph(
        self, mut builder: GraphBuilder, entries: List[Int]
    ) -> List[Int]:
        return self.inner._emit_graph(builder, entries)

    def __or__[
        Other: _MovableStage
    ](deinit self, var other: Other) -> OwnedSequence[Self.Inner, Other] where (
        Self.O == Other.I
    ):
        return OwnedSequence(self.inner^, other^)

    def __and__[
        Other: _MovableStage
    ](deinit self, var other: Other) -> OwnedParallel[Self.Inner, Other] where (
        not Other._IS_PARALLEL
    ) and (Self.I == Other.I):
        return OwnedParallel[Self.Inner, Other]((self.inner^, other^))

    def __and__[
        *other_elems: _MovableStage
    ](deinit self, var other: OwnedParallel[*other_elems]) -> OwnedParallel[
        *_concat_owned_many[
            TypeList.Of[Trait=_MovableStage, Self.Inner](), other_elems
        ]()
    ] where _AllSameOwnedInput[
        _concat_owned_many[
            TypeList.Of[Trait=_MovableStage, Self.Inner](), other_elems
        ]()
    ]:
        comptime Res = OwnedParallel[
            *_concat_owned_many[
                TypeList.Of[Trait=_MovableStage, Self.Inner](), other_elems
            ]()
        ]
        return Res(
            rebind_var[Res.Tasks](
                Tuple(self.inner^).concat(other^._into_tasks())
            )
        )

    @inline(.always)
    def grouped(deinit self) -> OwnedGroup[Self.Inner]:
        """Wraps this owned stage as an opaque `OwnedGroup` (`owned(s).grouped()`, `11.7`).
        """
        return OwnedGroup[Self.Inner](self.inner^)


def owned[T: _MovableStage](var stage: T) -> Owned[T]:
    """Lifts a movable stage into a value-owning `Owned` pipeline handle."""
    return Owned(stage^)


def owned_group[T: _MovableStage](var stage: T) -> OwnedGroup[T]:
    """Wraps an owned stage as an opaque `OwnedGroup` to preserve nested tuples.
    """
    return OwnedGroup(stage^)


# ===-----------------------------------------------------------------------===#
# Free-Function Execution & Introspection Entry Points
# ===-----------------------------------------------------------------------===#


@inline(.always)
def run_with[
    E: PipelineExecutor, S: Stage
](mut exec: E, stage: S, arg: S.I) -> S.O:
    """Executes any `Stage` pipeline under a pluggable `PipelineExecutor`."""
    return stage.run_with(exec, arg)


@inline(.always)
def run_inline[S: Stage](stage: S, arg: S.I) -> S.O:
    """Executes any `Stage` pipeline sequentially on `InlineExecutor`."""
    return stage.run_inline(arg)


@inline(.always)
def run[S: Stage](mut ctx: ComputeCtx, stage: S, arg: S.I) -> S.O:
    """Executes any `Stage` pipeline in parallel directly on `ComputeCtx`."""
    return stage.run(ctx, arg)


def rt_run[
    P: Proactor,
    S: Stage,
](mut rt: Runtime[P], stage: S, arg: S.I, shard_idx: Int = 0) -> S.O:
    """Executes an entire `Stage` DAG on `rt` via a SINGLE `rt.compute(...)` entry.

    Never submits per-stage tasks to the runtime front door; every `|` and `&`
    stage runs inside one `ComputeCtx` with ~1 ns Heartbeat fork-join splits.
    """
    var stage_ptr = Pointer(to=stage).unsafe_origin_cast[
        ImmUnsafeUntrackedOrigin
    ]()
    var arg_ptr = Pointer(to=arg).unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var sp_raw = (
        stage_ptr.unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var ap_raw = (
        arg_ptr.unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(sp_raw)
    _pin_keep_alive(ap_raw)

    def _entry(mut ctx: ComputeCtx) {imm stage_ptr, imm arg_ptr} -> S.O:
        var exec = HeartbeatExecutor(ctx)
        return stage_ptr[].run_with(exec, arg_ptr[])

    var out = rt.compute(_entry, shard_idx)
    _pin_keep_alive(sp_raw)
    _pin_keep_alive(ap_raw)
    return out^


def rt_run_traced[
    P: Proactor,
    S: Stage,
](mut rt: Runtime[P], stage: S, arg: S.I, shard_idx: Int = 0) -> Tuple[
    S.O, TraceReport
]:
    """Executes an entire `Stage` DAG on `rt` (SINGLE `rt.compute(...)` entry) with tracing.
    """
    var stage_ptr = Pointer(to=stage).unsafe_origin_cast[
        ImmUnsafeUntrackedOrigin
    ]()
    var arg_ptr = Pointer(to=arg).unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
    var sp_raw = (
        stage_ptr.unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var ap_raw = (
        arg_ptr.unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(sp_raw)
    _pin_keep_alive(ap_raw)
    var clock = CalibratedClock()

    def _entry(
        mut ctx: ComputeCtx,
    ) {imm stage_ptr, imm arg_ptr, imm clock} -> Tuple[S.O, TraceReport]:
        var exec = TracingExecutor(
            HeartbeatExecutor(ctx), clock, capacity=S.NODE_COUNT
        )
        var out = stage_ptr[].run_with(exec, arg_ptr[])
        return (out^, exec^.take_report())

    var pair = rt.compute(_entry, shard_idx)
    _pin_keep_alive(sp_raw)
    _pin_keep_alive(ap_raw)
    return pair^


def graph_stats[S: Stage](stage: S) -> GraphStats:
    """Returns compile-time structural `GraphStats` for `stage`."""
    return S.graph_stats()


def to_mermaid[S: Stage](stage: S) -> String:
    """Renders `stage` as a Mermaid `flowchart LR` diagram."""
    return stage.to_mermaid()


def to_dot[S: Stage](stage: S) -> String:
    """Renders `stage` as a Graphviz DOT `digraph`."""
    return stage.to_dot()
