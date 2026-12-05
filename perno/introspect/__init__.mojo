"""Perno Option B Graph & Live Fiber Introspection + Zero-Cost Tracing Re-Exports.

Thin acyclic Level 7a facade re-exporting:
- Static pipeline DAG introspection & zero-cost tracing from `perno.pipeline`
  (`GraphStats`, `GraphBuilder`, `to_mermaid`, `to_dot`, `TraceSpan`,
  `TraceReport`, `BranchTraceBuffer`, `TracingExecutor`, `Tracing`).
- Live Layer 1 fiber introspection from `perno.fiber` (Gap 12.7:
  `FiberSnapshot`, `fiber_state_name`, `op_kind_name`, `dump_executor_fibers`).
"""

from perno.fiber.executor import (
    FIBER_DONE,
    FIBER_READY,
    FIBER_RUNNING,
    FIBER_SUSPENDED,
    NO_WAIT_FD,
    FiberExecutor,
    FiberSnapshot,
    fiber_state_name,
    op_kind_name,
)
from perno.introspect.metrics import (
    HdrLatencyHistogram,
    ProactorStatsSnapshot,
    RuntimeMetricsSnapshot,
    ShardMetricsSnapshot,
    snapshot_proactor,
    snapshot_runtime,
    snapshot_shard,
)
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
from perno.proactor.traits import Proactor


def dump_executor_fibers[
    origin: MutOrigin, //, P: Proactor, W: Writer
](exec: FiberExecutor[origin=origin, P=P], mut writer: W):
    """Writes a live fiber table for `exec` to `writer` (Gap 12.7)."""
    exec.dump_fibers(writer)
