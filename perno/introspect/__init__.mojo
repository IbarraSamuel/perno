"""Perno Live Fiber Introspection & Runtime Metrics Re-Exports.

Thin acyclic Level 7a facade re-exporting:
- Live Layer 1 fiber introspection from `perno.fiber` (Gap 12.7:
  `FiberSnapshot`, `fiber_state_name`, `op_kind_name`, `dump_executor_fibers`).
- Zero-allocation latency histograms and shard/proactor snapshots from
  `perno.introspect.metrics` (`HdrLatencyHistogram`, `RuntimeMetricsSnapshot`).

Pipeline DAG introspection (`GraphStats`, `to_mermaid`, `to_dot`, `Tracing`)
lives in the standalone Option-A `perno_compute.introspect` package.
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
from perno.proactor.traits import Proactor


def dump_executor_fibers[
    origin: MutOrigin, //, P: Proactor, W: Writer
](exec: FiberExecutor[origin=origin, P=P], mut writer: W):
    """Writes a live fiber table for `exec` to `writer` (Gap 12.7)."""
    exec.dump_fibers(writer)
