"""Perno Option B Graph Introspection & Zero-Cost Tracing Re-Exports.

Thin acyclic Level 7a facade re-exporting `GraphStats`, `GraphBuilder`,
`to_mermaid`, `to_dot`, `TraceSpan`, `TraceReport`, `BranchTraceBuffer`, and
`TracingExecutor` / `Tracing` from `perno.pipeline`.
"""

from perno.pipeline.executors import (
    BranchTracingExecutor,
    Tracing,
    TracingExecutor,
    tracing,
)
from perno.pipeline.introspect import GraphBuilder, GraphStats
from perno.pipeline.stages import (
    graph_stats,
    rt_run_traced,
    to_dot,
    to_mermaid,
)
from perno.pipeline.tracing import (
    INLINE_BRANCH_SPANS,
    BranchTraceBuffer,
    TraceReport,
    TraceSpan,
)
