"""Perno Option B Compute Pipelines, `comptime_run`, DAG Introspection, and Zero-Cost Tracing.

Strictly acyclic Level 6b submodule importing only `perno.sched.*`,
`perno.mem.clock`, and `perno.proactor.traits` (zero ambient TLS `LD-5`,
zero `max` imports `LD-6`, zero `std.runtime._asyncrt`).
"""

from perno.pipeline.closures import (
    ClosureStage,
    OwnedClosureStage,
    owned_stage,
    stage,
)
from perno.pipeline.combinators import (
    Branch,
    Id,
    Map,
    MapReduce,
    Reduce,
    Select,
    Spread,
    Zip,
    branch,
    identity,
    map_reduce_stage,
    map_stage,
    reduce_stage,
    select,
    spread,
    zip_stages,
)
from perno.pipeline.compt import (
    ComptStage,
    F,
    Function as ComptFunction,
    Group as ComptGroup,
    Id as ComptId,
    Parallel as ComptParallel,
    Sequence as ComptSequence,
    Spread as ComptSpread,
    Unit as ComptUnit,
    compt_rt_run,
    compt_rt_run_traced,
    group as compt_group,
)
from perno.pipeline.executors import (
    BranchTracingExecutor,
    HeartbeatExecutor,
    InlineExecutor,
    PipelineExecutor,
    Tracing,
    TracingExecutor,
    tracing,
)
from perno.pipeline.introspect import GraphBuilder, GraphStats
from perno.pipeline.stages import (
    ComposableStage,
    Fn,
    Group,
    Named,
    Owned,
    OwnedGroup,
    OwnedParallel,
    OwnedSequence,
    Parallel,
    Sequence,
    Stage,
    UnitFn,
    fn_stage,
    graph_stats,
    group,
    named,
    owned,
    owned_group,
    rt_run,
    rt_run_traced,
    run,
    run_inline,
    run_with,
    to_dot,
    to_mermaid,
)
from perno.pipeline.tracing import (
    INLINE_BRANCH_SPANS,
    BranchTraceBuffer,
    TraceReport,
    TraceSpan,
)
