"""Pull-only runtime telemetry snapshots (`7.1`) and open-loop HDR latency histogram (`10.9`).

Zero hot-path overhead:
  - `snapshot_proactor` / `snapshot_shard` / `snapshot_runtime` read existing
    counters on demand using compile-time proactor dispatch (`comptime if`).
  - `HdrLatencyHistogram` is fixed-size, stack-resident (`0` heap allocs),
    and supports open-loop `(t_done - t_scheduled)` recording plus multi-shard merge.
"""

from std.collections import Array, List
from std.memory import Pointer

from perno.core.markers import Send, Sync
from perno.proactor.linux_epoll import EpollProactor
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.noop import NoopProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor
from perno.sched.runtime import Runtime, RuntimePhase
from perno.sched.worker import CoreShard
from perno.sys.arch import clz64


# ===-----------------------------------------------------------------------===#
# Gap 7.1: Pull-Only Telemetry Snapshots
# ===-----------------------------------------------------------------------===#


struct ProactorStatsSnapshot(
    Copyable, Defaultable, Movable, Send, Sync, Writable
):
    """Zero-alloc snapshot of backend proactor telemetry counters (`7.1`)."""

    var backend: StaticString
    var poll_syscalls: UInt64
    var ctl_syscalls: UInt64
    var read_arms: UInt64
    var write_arms: UInt64
    var inline_completions: UInt64
    var doorbell_wakes: UInt64
    var inflight_ops: UInt64
    var send_zc_count: UInt64
    var send_copy_count: UInt64

    def __init__(out self):
        self.backend = "unknown"
        self.poll_syscalls = UInt64(0)
        self.ctl_syscalls = UInt64(0)
        self.read_arms = UInt64(0)
        self.write_arms = UInt64(0)
        self.inline_completions = UInt64(0)
        self.doorbell_wakes = UInt64(0)
        self.inflight_ops = UInt64(0)
        self.send_zc_count = UInt64(0)
        self.send_copy_count = UInt64(0)

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "ProactorStatsSnapshot(backend=",
            self.backend,
            ", polls=",
            self.poll_syscalls,
            ", wakes=",
            self.doorbell_wakes,
            ", inflight=",
            self.inflight_ops,
            ")",
        )


struct ShardMetricsSnapshot(
    Copyable, Defaultable, Movable, Send, Sync, Writable
):
    """Zero-alloc pull-only snapshot of a single `CoreShard` (`7.1`)."""

    var shard_id: UInt16
    var numa_node: UInt16
    var is_parked: Bool
    var tick_seq: UInt64
    var last_progress_ns: UInt64
    var stall_warnings: UInt64
    var active_timers: Int
    var quarantine_depth: Int
    var slab_segments: Int
    var slab_bytes: Int
    var send_queue_depth: UInt64
    var active_connections: Int
    var proactor: ProactorStatsSnapshot

    def __init__(out self):
        self.shard_id = UInt16(0)
        self.numa_node = UInt16(0)
        self.is_parked = False
        self.tick_seq = UInt64(0)
        self.last_progress_ns = UInt64(0)
        self.stall_warnings = UInt64(0)
        self.active_timers = 0
        self.quarantine_depth = 0
        self.slab_segments = 0
        self.slab_bytes = 0
        self.send_queue_depth = UInt64(0)
        self.active_connections = 0
        self.proactor = ProactorStatsSnapshot()

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "ShardMetricsSnapshot(id=",
            self.shard_id,
            ", numa=",
            self.numa_node,
            ", parked=",
            self.is_parked,
            ", ticks=",
            self.tick_seq,
            ", stalls=",
            self.stall_warnings,
            ", timers=",
            self.active_timers,
            ", slab_bytes=",
            self.slab_bytes,
            ", ",
            self.proactor,
            ")",
        )


struct RuntimeMetricsSnapshot(Copyable, Movable, Writable):
    """Aggregated pull-only telemetry snapshot across all shards of a `Runtime` (`7.1`).
    """

    var phase: RuntimePhase
    var num_p_shards: Int
    var num_e_workers: Int
    var global_idle_workers: Int
    var blocking_pool_pending: Int
    var total_stall_warnings: UInt64
    var total_active_timers: Int
    var total_slab_bytes: Int
    var total_send_queue_depth: UInt64
    var total_poll_syscalls: UInt64
    var total_doorbell_wakes: UInt64
    var shards: List[ShardMetricsSnapshot]

    def __init__(out self):
        self.phase = RuntimePhase.STARTING
        self.num_p_shards = 0
        self.num_e_workers = 0
        self.global_idle_workers = 0
        self.blocking_pool_pending = 0
        self.total_stall_warnings = UInt64(0)
        self.total_active_timers = 0
        self.total_slab_bytes = 0
        self.total_send_queue_depth = UInt64(0)
        self.total_poll_syscalls = UInt64(0)
        self.total_doorbell_wakes = UInt64(0)
        self.shards = List[ShardMetricsSnapshot]()

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "RuntimeMetricsSnapshot(phase=",
            self.phase,
            ", p_shards=",
            self.num_p_shards,
            ", e_workers=",
            self.num_e_workers,
            ", idle=",
            self.global_idle_workers,
            ", stalls=",
            self.total_stall_warnings,
            ", polls=",
            self.total_poll_syscalls,
            ", wakes=",
            self.total_doorbell_wakes,
            ")",
        )


def snapshot_proactor[P: Proactor](ref p: P) -> ProactorStatsSnapshot:
    """Pulls backend telemetry counters from `p` with zero hot-path overhead (`7.1`).
    """
    var snap = ProactorStatsSnapshot()
    comptime if P == KqueueProactor:
        var kp = Pointer(to=p).unsafe_bitcast[KqueueProactor]()
        snap.backend = "kqueue"
        snap.poll_syscalls = UInt64(kp[].kqueue_syscalls)
        snap.read_arms = UInt64(kp[].kqueue_read_arm_count)
        snap.write_arms = UInt64(kp[].kqueue_write_arm_count)
        snap.inline_completions = UInt64(
            kp[].inline_read_completions
            + kp[].inline_write_completions
            + kp[].inline_accept_completions
        )
        snap.doorbell_wakes = UInt64(kp[].doorbell_wake_events)
    elif P == EpollProactor:
        var ep = Pointer(to=p).unsafe_bitcast[EpollProactor]()
        snap.backend = "epoll"
        snap.poll_syscalls = UInt64(
            ep[].epoll_wait_syscalls + ep[].epoll_pwait2_syscalls
        )
        snap.ctl_syscalls = UInt64(ep[].epoll_ctl_syscalls)
        snap.read_arms = UInt64(ep[].epoll_read_arm_count)
        snap.write_arms = UInt64(ep[].epoll_write_arm_count)
        snap.inline_completions = UInt64(
            ep[].inline_read_completions
            + ep[].inline_write_completions
            + ep[].inline_accept_completions
        )
        snap.doorbell_wakes = UInt64(ep[].doorbell_wake_events)
    elif P == IoUringProactor:
        var up = Pointer(to=p).unsafe_bitcast[IoUringProactor]()
        snap.backend = "io_uring"
        snap.poll_syscalls = UInt64(up[].io_uring_enter_syscalls)
        snap.doorbell_wakes = UInt64(up[].doorbell_wake_events)
        snap.inflight_ops = UInt64(
            up[]._inflight_ops if up[]._inflight_ops > 0 else 0
        )
        snap.send_zc_count = UInt64(up[]._send_zc_count)
        snap.send_copy_count = UInt64(up[]._send_copy_count)
    elif P == SimProactor:
        var sp = Pointer(to=p).unsafe_bitcast[SimProactor]()
        snap.backend = "sim"
        snap.inflight_ops = UInt64(sp[].pending_count())
    elif P == NoopProactor:
        var np = Pointer(to=p).unsafe_bitcast[NoopProactor]()
        snap.backend = "noop"
        snap.poll_syscalls = np[].poll_calls()
        snap.doorbell_wakes = np[].doorbell_wakes()
    else:
        snap.backend = "custom"
    return snap^


def snapshot_shard[
    P: Proactor
](ref shard: CoreShard[P]) -> ShardMetricsSnapshot:
    """Pulls a zero-alloc telemetry snapshot from a `CoreShard` (`7.1`)."""
    var s = ShardMetricsSnapshot()
    s.shard_id = shard.shard_id
    s.numa_node = shard.numa_node
    s.is_parked = shard.is_parked()
    s.tick_seq = shard.last_tick_seq()
    s.last_progress_ns = shard.last_progress_ns()
    s.stall_warnings = shard.stall_warnings
    s.active_timers = shard.active_timers()
    s.quarantine_depth = shard.quarantine_depth()
    s.slab_segments = shard.slab.segment_count()
    s.slab_bytes = shard.slab_bytes()
    s.send_queue_depth = shard.send_queue_depth()
    s.active_connections = shard.active_connections()
    s.proactor = snapshot_proactor(shard.proactor_ref())
    return s^


def snapshot_runtime[P: Proactor](mut rt: Runtime[P]) -> RuntimeMetricsSnapshot:
    """Pulls a unified telemetry snapshot across all shards of `rt` (`7.1`)."""
    var r = RuntimeMetricsSnapshot()
    r.phase = rt.phase()
    r.num_p_shards = rt.num_p_shards()
    r.num_e_workers = rt.num_e_workers()
    r.global_idle_workers = rt.global_idle_workers()
    r.blocking_pool_pending = rt.blocking_pool_handle().pending()
    r.shards = List[ShardMetricsSnapshot](capacity=r.num_p_shards)
    for i in range(r.num_p_shards):
        var sh_snap = snapshot_shard(rt.shard_ref(i))
        r.total_stall_warnings += sh_snap.stall_warnings
        r.total_active_timers += sh_snap.active_timers
        r.total_slab_bytes += sh_snap.slab_bytes
        r.total_send_queue_depth += sh_snap.send_queue_depth
        r.total_poll_syscalls += sh_snap.proactor.poll_syscalls
        r.total_doorbell_wakes += sh_snap.proactor.doorbell_wakes
        r.shards.append(sh_snap^)
    return r^


# ===-----------------------------------------------------------------------===#
# Gap 10.9: Zero-Alloc Open-Loop HDR Latency Histogram
# ===-----------------------------------------------------------------------===#


comptime _HDR_SUB_BITS: Int = 4
comptime _HDR_SUB_BUCKETS: Int = 1 << _HDR_SUB_BITS  # 16 linear sub-buckets per power-of-2
comptime _HDR_EXP_BUCKETS: Int = 32  # covers [0, 2^36 ns) (~68.7 seconds)
comptime _HDR_TOTAL_BINS: Int = _HDR_EXP_BUCKETS * _HDR_SUB_BUCKETS


@inline(.always)
def _hdr_bucket_index(ns: UInt64) -> Int:
    if ns < UInt64(_HDR_SUB_BUCKETS):
        return Int(ns)
    var msb = 63 - clz64(ns)
    var exp = msb - _HDR_SUB_BITS + 1
    if exp >= _HDR_EXP_BUCKETS:
        return _HDR_TOTAL_BINS - 1
    var shift = UInt64(exp - 1)
    var sub = Int((ns >> shift) & UInt64(_HDR_SUB_BUCKETS - 1))
    return exp * _HDR_SUB_BUCKETS + sub


@inline(.always)
def _hdr_bucket_upper_ns(idx: Int) -> UInt64:
    if idx < _HDR_SUB_BUCKETS:
        return UInt64(idx)
    var exp = idx // _HDR_SUB_BUCKETS
    var sub = idx % _HDR_SUB_BUCKETS
    var shift = UInt64(exp - 1)
    return (UInt64(_HDR_SUB_BUCKETS + sub + 1) << shift) - UInt64(1)


struct HdrLatencyHistogram(
    Copyable, Defaultable, Movable, Send, Sync, Writable
):
    """Fixed-size, zero-allocation log-linear HDR latency histogram (`10.9`).

    Supports open-loop `record_open_loop(scheduled_ns, completed_ns)` so
    benchmark generators measure true service + queueing latency (`t_done -
    t_scheduled`) without coordinated omission, and lock-free `merge()` across
    per-shard histograms.
    """

    var _bins: Array[UInt64, _HDR_TOTAL_BINS]
    var _count: UInt64
    var _sum_ns: UInt64
    var _min_ns: UInt64
    var _max_ns: UInt64

    def __init__(out self):
        self._bins = Array[UInt64, _HDR_TOTAL_BINS](fill=UInt64(0))
        self._count = UInt64(0)
        self._sum_ns = UInt64(0)
        self._min_ns = UInt64.max
        self._max_ns = UInt64(0)

    def reset(mut self):
        for i in range(_HDR_TOTAL_BINS):
            self._bins[i] = UInt64(0)
        self._count = UInt64(0)
        self._sum_ns = UInt64(0)
        self._min_ns = UInt64.max
        self._max_ns = UInt64(0)

    @inline(.always)
    def record_ns(mut self, latency_ns: UInt64):
        var idx = _hdr_bucket_index(latency_ns)
        self._bins[idx] += UInt64(1)
        self._count += UInt64(1)
        self._sum_ns += latency_ns
        if latency_ns < self._min_ns:
            self._min_ns = latency_ns
        if latency_ns > self._max_ns:
            self._max_ns = latency_ns

    @inline(.always)
    def record_open_loop(mut self, scheduled_ns: UInt64, completed_ns: UInt64):
        """Records open-loop latency `max(0, completed_ns - scheduled_ns)` (`10.9`).
        """
        var lat = (
            completed_ns - scheduled_ns
        ) if completed_ns > scheduled_ns else UInt64(0)
        self.record_ns(lat)

    @inline(.always)
    def count(self) -> UInt64:
        return self._count

    @inline(.always)
    def min_ns(self) -> UInt64:
        return self._min_ns if self._count > 0 else UInt64(0)

    @inline(.always)
    def max_ns(self) -> UInt64:
        return self._max_ns

    @inline(.always)
    def sum_ns(self) -> UInt64:
        """Returns the cumulative sum of recorded latency samples in nanoseconds.
        """
        return self._sum_ns

    @inline(.always)
    def count_le_ns(self, upper_ns: UInt64) -> UInt64:
        """Returns cumulative count of recorded samples `<= upper_ns` (Prometheus `le` bucket).
        """
        if self._count == 0 or upper_ns < self._min_ns:
            return UInt64(0)
        if upper_ns >= self._max_ns:
            return self._count
        var end_idx = _hdr_bucket_index(upper_ns)
        var acc = UInt64(0)
        for i in range(end_idx + 1):
            acc += self._bins[i]
        return acc

    @inline(.always)
    def mean_ns(self) -> UInt64:
        return self._sum_ns // self._count if self._count > 0 else UInt64(0)

    def percentile_ns(self, pct: Float64) -> UInt64:
        """Returns the upper-bound latency (ns) at percentile `pct` in `[0.0, 100.0]`.
        """
        if self._count == 0:
            return UInt64(0)
        var p = pct
        if p <= 0.0:
            return self._min_ns
        if p >= 100.0:
            return self._max_ns
        var target = UInt64(Float64(self._count) * (p / 100.0))
        if target == 0:
            target = UInt64(1)
        var acc = UInt64(0)
        for i in range(_HDR_TOTAL_BINS):
            acc += self._bins[i]
            if acc >= target:
                var upper = _hdr_bucket_upper_ns(i)
                return upper if upper < self._max_ns else self._max_ns
        return self._max_ns

    def merge(mut self, other: Self):
        """Merges `other` into `self` (for lock-free per-shard histogram reduction).
        """
        if other._count == 0:
            return
        for i in range(_HDR_TOTAL_BINS):
            self._bins[i] += other._bins[i]
        self._count += other._count
        self._sum_ns += other._sum_ns
        if other._min_ns < self._min_ns:
            self._min_ns = other._min_ns
        if other._max_ns > self._max_ns:
            self._max_ns = other._max_ns

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "HdrLatencyHistogram(n=",
            self._count,
            ", min_ns=",
            self.min_ns(),
            ", p50_ns=",
            self.percentile_ns(50.0),
            ", p95_ns=",
            self.percentile_ns(95.0),
            ", p99_ns=",
            self.percentile_ns(99.0),
            ", p999_ns=",
            self.percentile_ns(99.9),
            ", max_ns=",
            self.max_ns(),
            ")",
        )
