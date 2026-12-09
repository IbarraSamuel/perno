"""Pipeline DAG Introspection & Zero-Cost Tracing Re-Exports (`perno_compute.introspect`).

Thin acyclic facade re-exporting static pipeline DAG introspection and
zero-cost tracing types and helpers from `perno_compute.pipeline`:
- `GraphStats`, `GraphBuilder`, `graph_stats`, `to_mermaid`, `to_dot`
- `INLINE_BRANCH_SPANS`, `TraceSpan`, `TraceReport`, `BranchTraceBuffer`
- `BranchTracingExecutor`, `Tracing`, `TracingExecutor`, `tracing`,
  `rt_run_traced`
"""

from perno_compute.pipeline.executors import (
    BranchTracingExecutor,
    Tracing,
    TracingExecutor,
    tracing,
)
from perno_compute.pipeline.introspect import GraphBuilder, GraphStats
from perno_compute.pipeline.stages import (
    graph_stats,
    rt_run_traced,
    to_dot,
    to_mermaid,
)
from perno_compute.pipeline.tracing import (
    INLINE_BRANCH_SPANS,
    BranchTraceBuffer,
    TraceReport,
    TraceSpan,
)
