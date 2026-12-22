"""Single-threaded full `CoreShard[SimProactor]` DST coordinator (`Gap 12.1`).

Hosts `N` full `CoreShard[SimProactor]` instances (each with its own `SimProactor`,
`TimingWheel`, `SlabAllocator`, `CancelQuarantine`, `ComputeWorkerSlot`,
`RigtorpSpsc` mesh, and `VyukovMpscQueue`) stepped deterministically on **1 OS thread**
with zero OS worker threads and zero wall-clock timers:

  - Configurable virtual SPSC/MPSC transit latency via a deterministic envelope
    delay queue delivering cross-shard messages at virtual timestamps.
  - Deterministic virtual `HeartbeatMonitor` ticks injected at controlled
    virtual intervals or explicitly per step.
  - Seeded shard step-order shuffling (`FAULT_SCHED_SHUFFLE`) + `CoreShard`
    ready-queue wake-order shuffling (`comptime if Self.P == SimProactor:`).
  - Bit-identical trace digests across identical seeds and divergent
    interleavings across distinct seeds.
"""

from std.atomic import Atomic, Ordering
from std.collections import List
from std.memory import MutOpaquePointer, MutPointer, OwnedPointer, Pointer

from perno.core.header import IntrusiveOpHeader
from perno.proactor.sim import SimProactor, Xoshiro256StarStar
from perno.proactor.traits import (
    FAULT_SCHED_SHUFFLE,
    FAULT_TAIL_SPIKE,
    ProactorConfig,
    SimFaultConfig,
)
from perno.sched.worker import CoreShard, RuntimeLimits, ShardSpscRing


comptime _ENV_SPSC: UInt8 = 0
comptime _ENV_MPSC: UInt8 = 1
comptime DEFAULT_SIM_HEARTBEAT_INTERVAL_NS: UInt64 = 150_000


@inline(.always)
def _mix_world_digest(acc: UInt64, val: UInt64) -> UInt64:
    var x = acc ^ (val + UInt64(0x9E3779B97F4A7C15))
    x = (x ^ (x >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * UInt64(0x94D049BB133111EB)
    return x ^ (x >> 31)


@fieldwise_init
struct _SimShardEnvelope(Copyable, Movable):
    var kind: UInt8
    var src_shard: Int
    var dst_shard: Int
    var op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var deliver_at_ns: UInt64
    var seq: UInt64


struct SimShardWorldConfig(Copyable, Movable):
    """Configuration for `SimShardWorld` (`Gap 12.1`)."""

    var num_shards: Int
    var seed: UInt64
    var faults: SimFaultConfig
    var proactor_config: ProactorConfig
    var spsc_min_delay_ns: UInt64
    var spsc_max_delay_ns: UInt64
    var mpsc_min_delay_ns: UInt64
    var mpsc_max_delay_ns: UInt64
    var heartbeat_interval_ns: UInt64
    var heartbeat_partial_idle_only: Bool
    var limits: RuntimeLimits

    def __init__(
        out self,
        num_shards: Int = 2,
        seed: UInt64 = 0x9E3779B97F4A7C15,
        faults: SimFaultConfig = SimFaultConfig(),
        proactor_config: ProactorConfig = ProactorConfig(),
        spsc_min_delay_ns: UInt64 = 0,
        spsc_max_delay_ns: UInt64 = 0,
        mpsc_min_delay_ns: UInt64 = 0,
        mpsc_max_delay_ns: UInt64 = 0,
        heartbeat_interval_ns: UInt64 = DEFAULT_SIM_HEARTBEAT_INTERVAL_NS,
        heartbeat_partial_idle_only: Bool = False,
        limits: RuntimeLimits = RuntimeLimits(),
    ):
        self.num_shards = num_shards if num_shards > 0 else 1
        self.seed = seed
        self.faults = faults.copy()
        self.proactor_config = proactor_config.copy()
        self.spsc_min_delay_ns = spsc_min_delay_ns
        self.spsc_max_delay_ns = (
            spsc_max_delay_ns if spsc_max_delay_ns
            >= spsc_min_delay_ns else spsc_min_delay_ns
        )
        self.mpsc_min_delay_ns = mpsc_min_delay_ns
        self.mpsc_max_delay_ns = (
            mpsc_max_delay_ns if mpsc_max_delay_ns
            >= mpsc_min_delay_ns else mpsc_min_delay_ns
        )
        self.heartbeat_interval_ns = heartbeat_interval_ns
        self.heartbeat_partial_idle_only = heartbeat_partial_idle_only
        self.limits = limits.copy()


struct _SimWorldTransitState(not Movable):
    """Heap-pinned virtual SPSC/MPSC transit state referenced by `CoreShard` hooks.
    """

    var rng: Xoshiro256StarStar
    var faults: SimFaultConfig
    var global_now_ns: UInt64
    var spsc_min_delay_ns: UInt64
    var spsc_max_delay_ns: UInt64
    var mpsc_min_delay_ns: UInt64
    var mpsc_max_delay_ns: UInt64
    var shard_ptrs: List[
        MutPointer[CoreShard[SimProactor], MutUnsafeUntrackedOrigin]
    ]
    var envelopes: List[_SimShardEnvelope]
    var next_seq: UInt64
    var spsc_sent: Int
    var spsc_delivered: Int
    var mpsc_sent: Int
    var mpsc_delivered: Int
    var trace_digest: UInt64

    def __init__(
        out self,
        seed: UInt64,
        faults: SimFaultConfig,
        spsc_min_delay_ns: UInt64,
        spsc_max_delay_ns: UInt64,
        mpsc_min_delay_ns: UInt64,
        mpsc_max_delay_ns: UInt64,
    ):
        self.rng = Xoshiro256StarStar(seed)
        self.faults = faults.copy()
        self.global_now_ns = 0
        self.spsc_min_delay_ns = spsc_min_delay_ns
        self.spsc_max_delay_ns = spsc_max_delay_ns
        self.mpsc_min_delay_ns = mpsc_min_delay_ns
        self.mpsc_max_delay_ns = mpsc_max_delay_ns
        self.shard_ptrs = List[
            MutPointer[CoreShard[SimProactor], MutUnsafeUntrackedOrigin]
        ]()
        self.envelopes = List[_SimShardEnvelope]()
        self.next_seq = 1
        self.spsc_sent = 0
        self.spsc_delivered = 0
        self.mpsc_sent = 0
        self.mpsc_delivered = 0
        self.trace_digest = UInt64(0x517CC1B727220A95) ^ seed

    def sample_delay(mut self, min_ns: UInt64, max_ns: UInt64) -> UInt64:
        var span = max_ns - min_ns if max_ns > min_ns else UInt64(0)
        var d = min_ns + (
            self.rng.next_bound(span + 1) if span > 0 else UInt64(0)
        )
        if (
            max_ns > 0
            and self.faults.has_fault(FAULT_TAIL_SPIKE)
            and self.faults.tail_spike_pct > 0
            and self.faults.tail_spike_max_ns > 0
            and self.rng.chance_pct(self.faults.tail_spike_pct)
        ):
            d += UInt64(1) + self.rng.next_bound(self.faults.tail_spike_max_ns)
        return d

    def enqueue_spsc(
        mut self,
        src_shard: Int,
        dst_shard: Int,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        delay_override: Optional[UInt64] = None,
    ) -> Bool:
        var n = len(self.shard_ptrs)
        if (
            src_shard < 0
            or src_shard >= n
            or dst_shard < 0
            or dst_shard >= n
            or src_shard == dst_shard
        ):
            return False
        var delay: UInt64
        if case .some(d) = delay_override:
            delay = d
        else:
            delay = self.sample_delay(
                self.spsc_min_delay_ns, self.spsc_max_delay_ns
            )
        self.spsc_sent += 1
        var seq = self.next_seq
        self.next_seq += 1
        self.trace_digest = _mix_world_digest(
            self.trace_digest,
            (UInt64(src_shard) << 32) ^ UInt64(dst_shard) ^ delay,
        )
        if delay == 0:
            var peer_idx = dst_shard if dst_shard < src_shard else dst_shard - 1
            if self.shard_ptrs[src_shard][].deliver_spsc_direct(peer_idx, op):
                self.spsc_delivered += 1
                return True
            return False
        self.envelopes.append(
            _SimShardEnvelope(
                kind=_ENV_SPSC,
                src_shard=src_shard,
                dst_shard=dst_shard,
                op=op,
                deliver_at_ns=self.global_now_ns + delay,
                seq=seq,
            )
        )
        return True

    def enqueue_mpsc(
        mut self,
        dst_shard: Int,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        delay_override: Optional[UInt64] = None,
    ) -> Bool:
        var n = len(self.shard_ptrs)
        if dst_shard < 0 or dst_shard >= n:
            return False
        var delay: UInt64
        if case .some(d) = delay_override:
            delay = d
        else:
            delay = self.sample_delay(
                self.mpsc_min_delay_ns, self.mpsc_max_delay_ns
            )
        self.mpsc_sent += 1
        var seq = self.next_seq
        self.next_seq += 1
        self.trace_digest = _mix_world_digest(
            self.trace_digest,
            UInt64(0x1_0000_0000) ^ UInt64(dst_shard) ^ delay,
        )
        if delay == 0:
            self.shard_ptrs[dst_shard][].waker().wake_header(op)
            self.mpsc_delivered += 1
            return True
        self.envelopes.append(
            _SimShardEnvelope(
                kind=_ENV_MPSC,
                src_shard=-1,
                dst_shard=dst_shard,
                op=op,
                deliver_at_ns=self.global_now_ns + delay,
                seq=seq,
            )
        )
        return True

    def deliver_due(mut self) -> Int:
        var delivered = 0
        while True:
            var best_idx = -1
            var best_time: UInt64 = 0
            var best_seq: UInt64 = 0
            for i in range(len(self.envelopes)):
                var ev = self.envelopes[i].copy()
                if ev.deliver_at_ns <= self.global_now_ns:
                    if (
                        best_idx < 0
                        or ev.deliver_at_ns < best_time
                        or (ev.deliver_at_ns == best_time and ev.seq < best_seq)
                    ):
                        best_idx = i
                        best_time = ev.deliver_at_ns
                        best_seq = ev.seq
            if best_idx < 0:
                break
            var env = self.envelopes[best_idx].copy()
            var ok = True
            if env.kind == _ENV_SPSC:
                var peer_idx = (
                    env.dst_shard if env.dst_shard
                    < env.src_shard else env.dst_shard - 1
                )
                ok = self.shard_ptrs[env.src_shard][].deliver_spsc_direct(
                    peer_idx, env.op
                )
                if ok:
                    self.spsc_delivered += 1
            else:
                self.shard_ptrs[env.dst_shard][].waker().wake_header(env.op)
                self.mpsc_delivered += 1
            if not ok:
                break
            var last = len(self.envelopes) - 1
            if best_idx != last:
                self.envelopes[best_idx] = self.envelopes[last].copy()
            _ = self.envelopes.pop()
            self.trace_digest = _mix_world_digest(
                self.trace_digest,
                (UInt64(env.kind) << 48)
                ^ (UInt64(env.dst_shard) << 16)
                ^ env.seq,
            )
            delivered += 1
        return delivered


def _sim_world_spsc_transit_hook(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    src_shard_id: Int,
    peer_idx: Int,
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
) -> Bool:
    var transit = ctx.unsafe_bitcast[_SimWorldTransitState]()
    var n = len(transit[].shard_ptrs)
    if (
        src_shard_id < 0
        or src_shard_id >= n
        or peer_idx < 0
        or peer_idx >= n - 1
    ):
        return False
    var dst_shard_id = peer_idx if peer_idx < src_shard_id else peer_idx + 1
    return transit[].enqueue_spsc(src_shard_id, dst_shard_id, op, None)


struct SimShardWorld(Deinitable, not Movable):
    """Single-threaded deterministic multi-shard `CoreShard[SimProactor]` DST world (`12.1`).

    Wires `N` full `CoreShard[SimProactor]` reactors (with `N * (N - 1)` off-diagonal
    `RigtorpSpsc` rings, `VyukovMpscQueue` inboxes, `ComputeWorkerSlot`s, and
    `TimingWheel`s) on **1 OS thread**, stepping them deterministically with:
      - Virtual SPSC and MPSC transit latency (`spsc_min/max_delay_ns`,
        `mpsc_min/max_delay_ns`).
      - Deterministic virtual `HeartbeatMonitor` ticks (`heartbeat_interval_ns`
        or explicit `inject_heartbeat_tick()`).
      - Deterministic shard step-order and `CoreShard` ready-queue wake-order
        shuffling (`SimFaultConfig.sched_shuffle_pct`).
    """

    var seed: UInt64
    var rng: Xoshiro256StarStar
    var global_now_ns: UInt64
    var faults: SimFaultConfig
    var heartbeat_interval_ns: UInt64
    var heartbeat_partial_idle_only: Bool
    var _global_idle: OwnedPointer[Atomic[Int]]
    var _shards: List[OwnedPointer[CoreShard[SimProactor]]]
    var _spsc_mesh: List[OwnedPointer[ShardSpscRing]]
    var _transit: OwnedPointer[_SimWorldTransitState]
    var _step_order: List[Int]
    var _shard_idle: List[Bool]
    var _next_heartbeat_ns: UInt64
    var total_steps: Int
    var total_ticks_executed: Int
    var virtual_heartbeat_ticks: Int
    var trace_digest: UInt64

    def __init__(
        out self,
        num_shards: Int = 2,
        seed: UInt64 = 0x9E3779B97F4A7C15,
        faults: SimFaultConfig = SimFaultConfig(),
        spsc_min_delay_ns: UInt64 = 0,
        spsc_max_delay_ns: UInt64 = 0,
        mpsc_min_delay_ns: UInt64 = 0,
        mpsc_max_delay_ns: UInt64 = 0,
        heartbeat_interval_ns: UInt64 = DEFAULT_SIM_HEARTBEAT_INTERVAL_NS,
        heartbeat_partial_idle_only: Bool = False,
        limits: RuntimeLimits = RuntimeLimits(),
        proactor_config: ProactorConfig = ProactorConfig(),
    ):
        var cfg = SimShardWorldConfig(
            num_shards=num_shards,
            seed=seed,
            faults=faults,
            proactor_config=proactor_config,
            spsc_min_delay_ns=spsc_min_delay_ns,
            spsc_max_delay_ns=spsc_max_delay_ns,
            mpsc_min_delay_ns=mpsc_min_delay_ns,
            mpsc_max_delay_ns=mpsc_max_delay_ns,
            heartbeat_interval_ns=heartbeat_interval_ns,
            heartbeat_partial_idle_only=heartbeat_partial_idle_only,
            limits=limits,
        )
        self = Self(cfg^)

    def __init__(out self, var config: SimShardWorldConfig):
        var count = config.num_shards if config.num_shards > 0 else 1
        self.seed = config.seed
        self.rng = Xoshiro256StarStar(config.seed)
        self.global_now_ns = 0
        self.faults = config.faults.copy()
        self.heartbeat_interval_ns = config.heartbeat_interval_ns
        self.heartbeat_partial_idle_only = config.heartbeat_partial_idle_only
        self._global_idle = OwnedPointer[Atomic[Int]](
            init_with=lambda () -> Atomic[Int]: Atomic[Int](0)
        )
        self._shards = List[OwnedPointer[CoreShard[SimProactor]]](
            capacity=count
        )
        var off_diag_rings = count * (count - 1) if count > 1 else 0
        self._spsc_mesh = List[OwnedPointer[ShardSpscRing]](
            capacity=off_diag_rings
        )

        var transit_seed = self.rng.next_u64()
        var faults_ptr = Pointer(to=config.faults).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var smin = config.spsc_min_delay_ns
        var smax = config.spsc_max_delay_ns
        var mmin = config.mpsc_min_delay_ns
        var mmax = config.mpsc_max_delay_ns

        def _mk_transit() {
            imm transit_seed,
            imm faults_ptr,
            imm smin,
            imm smax,
            imm mmin,
            imm mmax,
        } -> _SimWorldTransitState:
            return _SimWorldTransitState(
                transit_seed,
                faults_ptr[],
                smin,
                smax,
                mmin,
                mmax,
            )

        self._transit = OwnedPointer[_SimWorldTransitState](
            init_with=_mk_transit
        )
        self._step_order = List[Int](capacity=count)
        self._shard_idle = List[Bool](capacity=count)
        self._next_heartbeat_ns = (
            config.heartbeat_interval_ns if config.heartbeat_interval_ns
            > 0 else UInt64.max
        )
        self.total_steps = 0
        self.total_ticks_executed = 0
        self.virtual_heartbeat_ticks = 0
        self.trace_digest = UInt64(0x9E3779B97F4A7C15) ^ config.seed

        var gi_ptr = Pointer(to=self._global_idle[]).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var limits_ptr = Pointer(to=config.limits).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        for i in range(count):
            var sid = UInt16(i)
            var shard_seed = self.rng.next_u64()
            var pcfg = config.proactor_config.copy()
            pcfg.seed = shard_seed
            pcfg.sim_faults = config.faults.copy()
            var pcfg_ptr = Pointer(to=pcfg).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()

            def _mk_shard() {
                imm sid, imm pcfg_ptr, imm gi_ptr, imm limits_ptr
            } -> CoreShard[SimProactor]:
                return CoreShard[SimProactor](
                    shard_id=sid,
                    config=pcfg_ptr[].copy(),
                    global_idle_workers=Optional(gi_ptr),
                    limits=limits_ptr[].copy(),
                )

            var sh = OwnedPointer[CoreShard[SimProactor]](init_with=_mk_shard)
            _ = sh[].doorbell()
            var sh_ptr = Pointer(to=sh[]).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            self._transit[].shard_ptrs.append(sh_ptr)
            self._shards.append(sh^)
            self._step_order.append(i)
            self._shard_idle.append(False)
            _ = pcfg

        for _ in range(off_diag_rings):
            self._spsc_mesh.append(
                OwnedPointer[ShardSpscRing](
                    init_with=lambda () -> ShardSpscRing: ShardSpscRing()
                )
            )

        for dst in range(count):
            for src in range(count):
                if src == dst:
                    self._shards[dst][].register_spsc_in_opt(None)
                else:
                    var m_idx = src * (count - 1) + (
                        dst if dst < src else dst - 1
                    )
                    var ring = Pointer(
                        to=self._spsc_mesh[m_idx][]
                    ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    self._shards[dst][].register_spsc_in_opt(Optional(ring))

        var transit_ctx = (
            Pointer(to=self._transit[])
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        for src in range(count):
            self._shards[src][].set_sim_spsc_transit_hook(
                transit_ctx, _sim_world_spsc_transit_hook
            )
            for dst in range(count):
                if src == dst:
                    continue
                var m_idx = src * (count - 1) + (dst if dst < src else dst - 1)
                var ring = Pointer(
                    to=self._spsc_mesh[m_idx][]
                ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                var dst_sh = Pointer(to=self._shards[dst][]).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                self._shards[src][].register_peer(
                    dst_sh,
                    Optional(ring),
                    Optional(dst_sh[].non_empty_senders_word_ptr(src >> 6)),
                    dst_sh[].doorbell(),
                    dst_sh[].numa_node,
                    dst_sh[].steal_slot_ptr(),
                    Optional(dst_sh[].compute_slot_ptr()),
                )

    def __deinit__(deinit self):
        for i in range(len(self._shards)):
            self._shards[i][].clear_sim_spsc_transit_hook()
        self._shards.clear()
        self._spsc_mesh.clear()

    @inline(.always)
    def shard_count(self) -> Int:
        return len(self._shards)

    @inline(.always)
    def shard_ptr(
        mut self, idx: Int
    ) -> MutPointer[CoreShard[SimProactor], MutUnsafeUntrackedOrigin]:
        return Pointer(to=self._shards[idx][]).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

    comptime _ShardOrigin[origin: Origin] = OwnedPointer[
        CoreShard[SimProactor]
    ]._InteriorOrigin[
        List[OwnedPointer[CoreShard[SimProactor]]]._InteriorOrigin[origin]
    ]

    @inline(.always)
    def shard_ref(
        ref self, idx: Int
    ) -> ref[Self._ShardOrigin[origin_of(self._shards)]] CoreShard[SimProactor]:
        return self._shards[idx][]

    @inline(.always)
    def spsc_sent_count(self) -> Int:
        return self._transit[].spsc_sent

    @inline(.always)
    def spsc_delivered_count(self) -> Int:
        return self._transit[].spsc_delivered

    @inline(.always)
    def mpsc_sent_count(self) -> Int:
        return self._transit[].mpsc_sent

    @inline(.always)
    def mpsc_delivered_count(self) -> Int:
        return self._transit[].mpsc_delivered

    @inline(.always)
    def pending_envelope_count(self) -> Int:
        return len(self._transit[].envelopes)

    def send_spsc(
        mut self,
        src_shard: Int,
        dst_shard: Int,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        delay_ns: Optional[UInt64] = None,
    ) -> Bool:
        """Queues a virtual SPSC message from `src_shard` to `dst_shard` with configured or explicit delay.
        """
        self._transit[].global_now_ns = self.global_now_ns
        return self._transit[].enqueue_spsc(src_shard, dst_shard, op, delay_ns)

    def send_mpsc(
        mut self,
        dst_shard: Int,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        delay_ns: Optional[UInt64] = None,
    ) -> Bool:
        """Queues a virtual MPSC message to `dst_shard` with configured or explicit delay.
        """
        self._transit[].global_now_ns = self.global_now_ns
        return self._transit[].enqueue_mpsc(dst_shard, op, delay_ns)

    def _set_shard_idle(mut self, idx: Int, idle: Bool):
        if self._shard_idle[idx] == idle:
            return
        self._shard_idle[idx] = idle
        if idle:
            _ = self._global_idle[].fetch_add[ordering=Ordering.relaxed](1)
        else:
            _ = self._global_idle[].fetch_sub[ordering=Ordering.relaxed](1)

    def inject_heartbeat_tick(
        mut self, shard_idx: Int = -1, force: Bool = False
    ) -> Int:
        """Deterministically injects a virtual `HeartbeatMonitor` tick (`12.1`).

        Sets `ComputeWorkerSlot.heartbeat = 1` on target shard(s) without spawning
        an OS thread or wall-clock timer.
        """
        var n = len(self._shards)
        if shard_idx >= 0 and shard_idx < n:
            self._shards[shard_idx][].heartbeat_ptr()[].store[
                ordering=Ordering.release
            ](UInt8(1))
            self.virtual_heartbeat_ticks += 1
            self.trace_digest = _mix_world_digest(
                self.trace_digest,
                UInt64(0x4842_0000) ^ UInt64(shard_idx) ^ self.global_now_ns,
            )
            return 1

        if self.heartbeat_partial_idle_only and not force:
            var idle = self._global_idle[].load[ordering=Ordering.relaxed]()
            if not (idle > 0 and idle < n):
                return 0

        for i in range(n):
            self._shards[i][].heartbeat_ptr()[].store[
                ordering=Ordering.release
            ](UInt8(1))
        self.virtual_heartbeat_ticks += 1
        self.trace_digest = _mix_world_digest(
            self.trace_digest, UInt64(0x4842_FFFF) ^ self.global_now_ns
        )
        return n

    def _shuffle_step_order(mut self):
        var n = len(self._step_order)
        for i in range(n):
            self._step_order[i] = i
        if (
            n > 1
            and self.faults.has_fault(FAULT_SCHED_SHUFFLE)
            and self.faults.sched_shuffle_pct > 0
            and self.rng.chance_pct(self.faults.sched_shuffle_pct)
        ):
            for i in range(n - 1, 0, -1):
                var j = Int(self.rng.next_bound(UInt64(i + 1)))
                var tmp = self._step_order[i]
                self._step_order[i] = self._step_order[j]
                self._step_order[j] = tmp

    def _sync_virtual_clocks(mut self):
        for i in range(len(self._shards)):
            self._shards[i][].proactor_ref().virtual_now_ns = self.global_now_ns
            self._shards[i][].now_ns = self.global_now_ns

    def _earliest_event_ns(self) -> Optional[UInt64]:
        var found = False
        var best: UInt64 = 0
        for i in range(len(self._transit[].envelopes)):
            var t = self._transit[].envelopes[i].deliver_at_ns
            if not found or t < best:
                found = True
                best = t
        for i in range(len(self._shards)):
            if case .some(t) = (
                self._shards[i][].proactor_ref().earliest_pending_time()
            ):
                if not found or t < best:
                    found = True
                    best = t
            if self._shards[i][].wheel.active_count() > 0:
                if case .some(wt) = (
                    self._shards[i][].wheel.next_deadline_ns(self.global_now_ns)
                ):
                    if not found or wt < best:
                        found = True
                        best = wt
        if found:
            return Optional(best)
        return None

    def _any_shard_has_runnable(self) -> Bool:
        for i in range(len(self._shards)):
            if self._shards[i][]._has_runnable_work():
                return True
        return False

    def step(mut self, delta_ns: UInt64 = 0) -> Int:
        """Advances shared virtual clock by `delta_ns`, delivers due envelopes,
        injects due virtual heartbeats, and steps all `CoreShard[SimProactor]`s.
        """
        self.global_now_ns += delta_ns
        self.total_steps += 1
        self._transit[].global_now_ns = self.global_now_ns
        self._sync_virtual_clocks()

        var progressed = self._transit[].deliver_due()

        if (
            self.heartbeat_interval_ns > 0
            and self.global_now_ns >= self._next_heartbeat_ns
        ):
            while self.global_now_ns >= self._next_heartbeat_ns:
                _ = self.inject_heartbeat_tick()
                self._next_heartbeat_ns += self.heartbeat_interval_ns

        self._shuffle_step_order()
        for k in range(len(self._step_order)):
            var idx = self._step_order[k]
            self._shards[
                idx
            ][].proactor_ref().virtual_now_ns = self.global_now_ns
            self._shards[idx][].now_ns = self.global_now_ns
            if self._shards[idx][]._has_runnable_work():
                self._set_shard_idle(idx, False)
            var d = self._shards[idx][].run_one_tick()
            self.total_ticks_executed += 1
            progressed += d

            if not self._shards[idx][]._has_runnable_work():
                var wh = self._shards[idx][].worker_handle()
                if self._shards[idx][]._try_steal_from_peers(wh):
                    progressed += 1
                    self._set_shard_idle(idx, False)
                else:
                    self._set_shard_idle(idx, True)
            else:
                self._set_shard_idle(idx, False)

            var post_vnow = self._shards[idx][].proactor_ref().virtual_now_ns
            if post_vnow > self.global_now_ns:
                self.global_now_ns = post_vnow
                self._transit[].global_now_ns = post_vnow

            self.trace_digest = _mix_world_digest(
                self.trace_digest,
                (UInt64(idx) << 32) ^ UInt64(d) ^ self.global_now_ns,
            )

        self.trace_digest = _mix_world_digest(
            self.trace_digest, self._transit[].trace_digest
        )
        return progressed

    def run_until_idle(mut self, max_steps: Int = 10_000) -> Int:
        """Deterministically drives all `CoreShard[SimProactor]`s and delayed envelopes until quiescent.
        """
        var total = 0
        for _ in range(max_steps):
            var n = self.step(UInt64(0))
            if n > 0:
                total += n
                continue
            if self._any_shard_has_runnable():
                continue
            if case .some(next_t) = self._earliest_event_ns():
                if next_t > self.global_now_ns:
                    self.global_now_ns = next_t
                var m = self.step(UInt64(0))
                total += m
                if (
                    m == 0
                    and len(self._transit[].envelopes) == 0
                    and not self._any_shard_has_runnable()
                ):
                    if case .some(still_next) = self._earliest_event_ns():
                        _ = still_next
                        continue
                    break
            else:
                break
        return total

    def verify_all_invariants(self, strict_fds: Bool = True) -> Bool:
        if len(self._transit[].envelopes) != 0:
            return False
        for i in range(len(self._shards)):
            if not self._shards[i][].quarantine.is_empty():
                return False
            if (
                not self._shards[i][]
                .proactor_ref()
                .verify_invariants(strict_fds)
            ):
                return False
        return True

    def assert_all_invariants(self, strict_fds: Bool = True) raises:
        if len(self._transit[].envelopes) != 0:
            raise Error(
                String(
                    t"SimShardWorld stranded envelopes (seed={self.seed}):"
                    t" pending={len(self._transit[].envelopes)}"
                )
            )
        for i in range(len(self._shards)):
            if not self._shards[i][].quarantine.is_empty():
                raise Error(
                    String(
                        t"SimShardWorld non-empty CancelQuarantine on shard"
                        t" {i} (seed={self.seed})"
                    )
                )
            self._shards[i][].proactor_ref().assert_invariants(strict_fds)
