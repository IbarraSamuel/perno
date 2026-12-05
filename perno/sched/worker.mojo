"""Thread-per-core `CoreShard[P: Proactor]` implementing the 9-step reactor loop.

Loop phases:
  - Step A: `proactor.harvest_completions(256, worker)`
  - Step B: drain 1-slot LIFO `runnext` (streak cap `32`) + `!Send` FIFO + `Send` queue (`coop_budget = 64`)
  - Step C: drain `RigtorpSpsc` mesh via `non_empty_senders` (`ctz64`, CAS clear before drain)
            + `VyukovMpscQueue` inbox (`RetryLater`-safe) + optional `TickPollHook`
  - Step D: refresh `CalibratedClock.now_ns()`, advance `TimingWheel`, reap `CancelQuarantine`
  - Step E: `SlabAllocator.reclaim_remote_frees()`
  - Step F: flush SQEs if `should_flush_sq()`, check stall watchdog, continue if runnable work remains
  - Step G: balanced `global_idle_workers` increment + bounded randomized steal (NUMA-local first)
  - Step H: adaptive micro-spin (`cpu_relax()`)
  - Step I: Dekker park protocol (`PARK_PARKED` -> `fence(sequential)` -> re-check -> `poll_and_wait`)
"""

from std.atomic import Atomic, fence
from std.builtin.enum_like import EnumLike
from std.builtin.rebind import downcast, rebind_var
from std.builtin.variadics import ParameterList, TypeList
from std.collections import Array, List
from std.memory import (
    ImmPointer,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
    forget_deinit,
)
from std.sys import align_of, size_of

from perno.core.combinators import PinnedSlot
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    IntrusiveOpQueue,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.traits import OperationState, Receiver, Send, Sender
from perno.core.trampoline import dispatch_deferred
from perno.core.waker import (
    DoorbellHandle,
    PARK_PARKED,
    PARK_RUNNING,
    PARK_WAKING,
    ShardWaker,
    TickPollHook,
    WaitNode,
)
from perno.mem.arena import CancelQuarantine
from perno.mem.clock import CalibratedClock
from perno.mem.slab import SlabAllocator
from perno.mem.wheel import TimingWheel
from perno.proactor import DefaultProactor
from perno.proactor.linux_epoll import EpollProactor
from perno.proactor.linux_uring import IoUringProactor
from perno.proactor.macos_kqueue import KqueueProactor
from perno.proactor.sim import SimProactor
from perno.proactor.traits import Proactor, ProactorConfig
from perno.sched.heartbeat import ComputeCtx, ComputeWorkerSlot
from perno.sync.channels import (
    CoreSpscChannel,
    OneshotReceiver,
    OneshotSender,
    oneshot_channel,
)
from perno.sync.mpsc import VyukovMpscQueue
from perno.sync.spsc import RigtorpSpsc
from perno.sys.arch import cpu_relax, ctz64


comptime COOP_BUDGET: Int = 64
comptime LIFO_STREAK_CAP: UInt8 = 32
comptime DEFAULT_STALL_WATCHDOG_NS: UInt64 = 50_000_000

comptime ShardSpscRing = RigtorpSpsc[
    MutPointer[IntrusiveOpHeader, MutUntrackedOrigin], 256
]


@fieldwise_init
struct ParkState(EnumLike, Equatable, TrivialRegisterPassable):
    """Exhaustive Dekker park state enum matching `PARK_*` atomic values."""

    var value: UInt8

    comptime RUNNING = Self(PARK_RUNNING)
    comptime PARKED = Self(PARK_PARKED)
    comptime WAKING = Self(PARK_WAKING)

    comptime _enum_case_names = ParameterList.of[
        "RUNNING".value, "PARKED".value, "WAKING".value
    ].values
    comptime _enum_case_types = TypeList.splat[3, Tuple[]].values

    @inline(.always)
    def _get_enum_discriminant(self) -> Int:
        return Int(self.value)

    def _unsafe_get_enum_payload[
        id: Int
    ](ref self) -> ref[origin_of(self)._subtree] TypeList[
        Trait=AnyType, Self._enum_case_types
    ]()[id]:
        comptime assert False, "ParkState has no payload"


# ===-----------------------------------------------------------------------===#
# 128B Cache-Line-Aligned Atomics
# ===-----------------------------------------------------------------------===#


@align(128)
struct _AlignedAtomicU8(Defaultable, not Movable):
    var value: Atomic[UInt8]

    def __init__(out self):
        self.value = Atomic[UInt8](0)

    def __init__(out self, init_val: UInt8):
        self.value = Atomic[UInt8](init_val)


@align(128)
struct _AlignedAtomicU64(Defaultable, not Movable):
    var value: Atomic[UInt64]

    def __init__(out self):
        self.value = Atomic[UInt64](0)


@align(128)
struct _AlignedAtomicUInt(Defaultable, not Movable):
    var value: Atomic[UInt]

    def __init__(out self):
        self.value = Atomic[UInt](0)


# ===-----------------------------------------------------------------------===#
# WorkerHandle Thin Trampolines
# ===-----------------------------------------------------------------------===#


def _shard_push_lifo[
    P: Proactor
](
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    shard.unsafe_bitcast[CoreShard[P]]()[].push_lifo(op)


def _shard_push_fifo[
    P: Proactor
](
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    shard.unsafe_bitcast[CoreShard[P]]()[].push_fifo(op)


def _shard_schedule_timer[
    P: Proactor
](
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
    delay_ns: UInt64,
):
    var s = shard.unsafe_bitcast[CoreShard[P]]()
    if case .some(hdr) = node[].header:
        s[].wheel.insert(node, hdr, delay_ns, s[].now_ns)


def _shard_cancel_timer[
    P: Proactor
](
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
):
    shard.unsafe_bitcast[CoreShard[P]]()[].wheel.cancel(node)


# ===-----------------------------------------------------------------------===#
# CoreShard.block_on Receiver
# ===-----------------------------------------------------------------------===#


struct _ShardBlockOnState[V: Movable, E: Movable & Deinitable](not Movable):
    var wait_node: WaitNode
    var value: MaybeUninit[Self.V]
    var err: MaybeUninit[Self.E]
    var has_value: Bool
    var has_err: Bool
    var stopped: Bool

    def __init__(out self):
        self.wait_node = WaitNode()
        self.value = MaybeUninit[Self.V]()
        self.err = MaybeUninit[Self.E]()
        self.has_value = False
        self.has_err = False
        self.stopped = False

    def __deinit__(deinit self):
        if self.has_value:
            comptime if conforms_to(Self.V, Deinitable):
                self.value.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.V, Deinitable]
                ]().unsafe_deinit_pointee()
        if self.has_err:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        self.value^.unsafe_forget()
        self.err^.unsafe_forget()


struct _ShardBlockOnReceiver[V: Movable, E: Movable & Deinitable](Receiver):
    var state: MutPointer[
        _ShardBlockOnState[Self.V, Self.E], MutUntrackedOrigin
    ]

    def __init__(
        out self,
        state: MutPointer[
            _ShardBlockOnState[Self.V, Self.E], MutUntrackedOrigin
        ],
    ):
        self.state = state

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        comptime if Self.V == NoneType and T == type_of(None):
            forget_deinit(value^)
            self.state[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](NoneType())
            )
        else:
            comptime assert (
                T == Self.V
            ), "ShardBlockOnReceiver value type mismatch"
            self.state[].value.unsafe_ptr().unsafe_write(
                rebind_var[Self.V](value^)
            )
        self.state[].has_value = True
        self.state[].wait_node.mark_done()

    def set_error[
        ErrT: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: ErrT):
        comptime assert (
            ErrT == Self.E
        ), "ShardBlockOnReceiver error type mismatch"
        self.state[].err.unsafe_ptr().unsafe_write(rebind_var[Self.E](err^))
        self.state[].has_err = True
        self.state[].wait_node.mark_done()

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.state[].stopped = True
        self.state[].wait_node.mark_done()


# ===-----------------------------------------------------------------------===#
# CoreShard[P: Proactor]
# ===-----------------------------------------------------------------------===#


@align(128)
struct CoreShard[P: Proactor = DefaultProactor](Deinitable, not Movable):
    """Per-core thread-per-core reactor shard executing the 9-step loop."""

    var shard_id: UInt16
    var numa_node: UInt16
    var is_e_core: Bool
    var minimal_spin: Bool

    var _proactor: PinnedSlot[Self.P]
    var cal_clock: CalibratedClock
    var now_ns: UInt64
    var wheel: TimingWheel
    var slab: SlabAllocator[]
    var quarantine: CancelQuarantine

    var runnext: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var lifo_streak: UInt8
    var fifo_queue: IntrusiveOpQueue
    var send_queue: IntrusiveOpQueue
    var tick_poll_hook: TickPollHook

    var _park_state: _AlignedAtomicU8
    var _non_empty_senders: _AlignedAtomicU64
    var _compute_slot: ComputeWorkerSlot
    var _send_lock: _AlignedAtomicU64
    var _send_count: _AlignedAtomicU64
    var _wake_cursor: _AlignedAtomicU64
    var mpsc_inbox: VyukovMpscQueue

    var global_idle_workers: Optional[
        MutPointer[Atomic[Int], MutUntrackedOrigin]
    ]
    var in_block_on: Bool
    var stall_watchdog_ns: UInt64
    var stall_warnings: UInt64
    var _rng_state: UInt64
    var _doorbell_bound: Bool
    var _doorbell: Optional[DoorbellHandle]

    var _spsc_in: List[MutPointer[ShardSpscRing, MutUntrackedOrigin]]
    var _spsc_out: List[Optional[MutPointer[ShardSpscRing, MutUntrackedOrigin]]]
    var _peer_non_empty: List[
        Optional[MutPointer[Atomic[UInt64], MutUntrackedOrigin]]
    ]
    var _peer_doorbells: List[Optional[DoorbellHandle]]
    var _peer_shards: List[MutPointer[CoreShard[Self.P], MutUntrackedOrigin]]
    var _peer_numa: List[UInt16]
    var _peer_steal_slots: List[MutPointer[Atomic[UInt], MutUntrackedOrigin]]
    var _peer_compute_slots: List[
        MutPointer[ComputeWorkerSlot, MutUntrackedOrigin]
    ]
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var _wh: WorkerHandle

    def __init__(
        out self,
        shard_id: UInt16 = 0,
        config: ProactorConfig = ProactorConfig(),
        global_idle_workers: Optional[
            MutPointer[Atomic[Int], MutUntrackedOrigin]
        ] = None,
        numa_node: UInt16 = 0,
        is_e_core: Bool = False,
        minimal_spin: Bool = False,
        stall_watchdog_ns: UInt64 = DEFAULT_STALL_WATCHDOG_NS,
    ):
        self.shard_id = shard_id
        self.numa_node = numa_node
        self.is_e_core = is_e_core
        self.minimal_spin = minimal_spin

        self._proactor = PinnedSlot[Self.P]()
        var cfg_copy = config.copy()
        var cfg_ptr = Pointer(to=cfg_copy).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        comptime match Self.P:
            case == SimProactor:

                def _mk_sim() {imm cfg_ptr} -> SimProactor:
                    return SimProactor(
                        seed=cfg_ptr[].seed,
                        faults=cfg_ptr[].sim_faults,
                        config=cfg_ptr[].copy(),
                    )

                self._proactor.unsafe_ptr().unsafe_bitcast[
                    SimProactor
                ]().unsafe_write(init_with=_mk_sim)
            case == KqueueProactor:

                def _mk_kq() {imm cfg_ptr} -> KqueueProactor:
                    return KqueueProactor(config=cfg_ptr[].copy())

                self._proactor.unsafe_ptr().unsafe_bitcast[
                    KqueueProactor
                ]().unsafe_write(init_with=_mk_kq)
            case == IoUringProactor:

                def _mk_ur() {imm cfg_ptr} -> IoUringProactor:
                    return IoUringProactor(config=cfg_ptr[].copy())

                var ur_ptr = self._proactor.unsafe_ptr().unsafe_bitcast[
                    IoUringProactor
                ]()
                ur_ptr.unsafe_write(init_with=_mk_ur)
                ur_ptr[].prepare_for_shard(Int(shard_id))
            case == EpollProactor:

                def _mk_ep() {imm cfg_ptr} -> EpollProactor:
                    return EpollProactor(config=cfg_ptr[].copy())

                self._proactor.unsafe_ptr().unsafe_bitcast[
                    EpollProactor
                ]().unsafe_write(init_with=_mk_ep)
            case _:
                comptime if conforms_to(Self.P, Defaultable):

                    def _mk_def() -> downcast[Self.P, Defaultable]:
                        return downcast[Self.P, Defaultable]()

                    self._proactor.unsafe_ptr().unsafe_bitcast[
                        downcast[Self.P, Defaultable]
                    ]().unsafe_write(init_with=_mk_def)
        _ = cfg_copy^

        self.cal_clock = CalibratedClock()
        comptime if Self.P == SimProactor:
            self.now_ns = (
                self._proactor.unsafe_ptr()
                .unsafe_bitcast[SimProactor]()[]
                .virtual_now_ns
            )
        else:
            self.now_ns = self.cal_clock.now_ns()
        self.wheel = TimingWheel(self.now_ns)
        self.slab = SlabAllocator(shard_id)
        self.quarantine = CancelQuarantine()

        self.runnext = None
        self.lifo_streak = 0
        self.fifo_queue = IntrusiveOpQueue()
        self.send_queue = IntrusiveOpQueue()
        self.tick_poll_hook = TickPollHook()

        self._park_state = _AlignedAtomicU8(ParkState.RUNNING.value)
        self._non_empty_senders = _AlignedAtomicU64()
        self._compute_slot = ComputeWorkerSlot()
        self._send_lock = _AlignedAtomicU64()
        self._send_count = _AlignedAtomicU64()
        self._wake_cursor = _AlignedAtomicU64()
        self.mpsc_inbox = VyukovMpscQueue()

        self.global_idle_workers = global_idle_workers
        self.in_block_on = False
        self.stall_watchdog_ns = stall_watchdog_ns
        self.stall_warnings = 0
        self._rng_state = UInt64(shard_id) * UInt64(
            0x9E3779B97F4A7C15
        ) + UInt64(0xBF58476D1CE4E5B9)
        self._doorbell_bound = False
        self._doorbell = None

        self._spsc_in = List[MutPointer[ShardSpscRing, MutUntrackedOrigin]]()
        self._spsc_out = List[
            Optional[MutPointer[ShardSpscRing, MutUntrackedOrigin]]
        ]()
        self._peer_non_empty = List[
            Optional[MutPointer[Atomic[UInt64], MutUntrackedOrigin]]
        ]()
        self._peer_doorbells = List[Optional[DoorbellHandle]]()
        self._peer_shards = List[
            MutPointer[CoreShard[Self.P], MutUntrackedOrigin]
        ]()
        self._peer_numa = List[UInt16]()
        self._peer_steal_slots = List[
            MutPointer[Atomic[UInt], MutUntrackedOrigin]
        ]()
        self._peer_compute_slots = List[
            MutPointer[ComputeWorkerSlot, MutUntrackedOrigin]
        ]()
        self._pin = None
        self._wh = WorkerHandle(
            shard_ptr=Pointer(to=self.now_ns)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
            now_ns_ptr=Pointer(to=self.now_ns).unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            shard_id=shard_id,
            inline_depth=UInt8(0),
            in_block_on=False,
            push_lifo_fn=_shard_push_lifo[Self.P],
            push_fifo_fn=_shard_push_fifo[Self.P],
            schedule_timer_fn=_shard_schedule_timer[Self.P],
            cancel_timer_fn=_shard_cancel_timer[Self.P],
        )

    @inline(.always)
    def _ensure_pinned(mut self):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    @inline(.always)
    def _refresh_wh(mut self):
        self._ensure_pinned()
        self._wh.shard_ptr = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self._wh.now_ns_ptr = Pointer(to=self.now_ns).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self._wh.shard_id = self.shard_id
        self._wh.inline_depth = UInt8(0)
        self._wh.in_block_on = self.in_block_on

    @inline(.always)
    def _now_ns(self) -> UInt64:
        comptime if Self.P == SimProactor:
            return (
                self._proactor.unsafe_ptr()
                .unsafe_bitcast[SimProactor]()[]
                .virtual_now_ns
            )
        else:
            return self.cal_clock.now_ns()

    @inline(.always)
    def proactor_ref(ref self) -> ref[self] Self.P:
        return self._proactor.unsafe_assume_init()

    @inline(.always)
    def proactor_ptr(mut self) -> MutPointer[Self.P, MutUntrackedOrigin]:
        self._ensure_pinned()
        return self._proactor.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    @inline(.always)
    def park_state_ptr(
        mut self,
    ) -> MutPointer[Atomic[UInt8], MutUntrackedOrigin]:
        self._ensure_pinned()
        return Pointer(to=self._park_state.value).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    @inline(.always)
    def non_empty_senders_ptr(
        mut self,
    ) -> MutPointer[Atomic[UInt64], MutUntrackedOrigin]:
        self._ensure_pinned()
        return Pointer(to=self._non_empty_senders.value).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    @inline(.always)
    def heartbeat_ptr(
        mut self,
    ) -> MutPointer[Atomic[UInt8], MutUntrackedOrigin]:
        self._ensure_pinned()
        return Pointer(to=self._compute_slot.heartbeat).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    @inline(.always)
    def steal_slot_ptr(
        mut self,
    ) -> MutPointer[Atomic[UInt], MutUntrackedOrigin]:
        self._ensure_pinned()
        return Pointer(to=self._compute_slot.steal_slot).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    @inline(.always)
    def compute_slot_ptr(
        mut self,
    ) -> MutPointer[ComputeWorkerSlot, MutUntrackedOrigin]:
        self._ensure_pinned()
        return Pointer(to=self._compute_slot).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    def make_compute_ctx(mut self) -> ComputeCtx:
        self._ensure_pinned()
        var n_peers = len(self._peer_compute_slots)
        if n_peers > 0:
            var my_slot = self.compute_slot_ptr()
            var peers_ptr = (
                self._peer_compute_slots.unsafe_ptr().unsafe_origin_cast[
                    MutUntrackedOrigin
                ]()
            )
            return ComputeCtx(
                my_slot,
                peers_ptr,
                n_peers,
                self.global_idle_workers,
                self.shard_id,
            )
        var hb = self.heartbeat_ptr()
        var ss = self.steal_slot_ptr()
        var gi_opt = self.global_idle_workers
        if case .some(gi) = gi_opt:
            return ComputeCtx(hb, ss, gi, self.shard_id)
        return ComputeCtx(hb, ss, self.shard_id)

    def doorbell(mut self) -> DoorbellHandle:
        self._ensure_pinned()
        guard case .some(ref db) = self._doorbell else:
            self._doorbell_bound = True
            var pk = self.park_state_ptr()
            var created = self.proactor_ref().make_doorbell(pk)
            self._doorbell = Optional(created.copy())
            return created^
        return db.copy()

    def waker(mut self) -> ShardWaker:
        self._ensure_pinned()
        var db = self.doorbell()
        var q_ptr = Pointer(to=self.mpsc_inbox).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        return ShardWaker(q_ptr, db^)

    def oneshot[
        T: Send & Deinitable
    ](mut self) -> Tuple[OneshotSender[T], OneshotReceiver[T]]:
        """Creates a cross-shard-safe oneshot channel pre-bound to this shard's `ShardWaker`.
        """
        return oneshot_channel[T](self.waker())

    def bind_spsc[
        T: Send, CAP: Int
    ](mut self, mut ch: CoreSpscChannel[T, CAP], sender_id: UInt8 = 0):
        """Binds `ch` to this shard's doorbell and `non_empty_senders` bitmask without raw pointers.
        """
        ch.bind(self.doorbell(), self.non_empty_senders_ptr(), sender_id)

    @inline(.always)
    def worker_handle(mut self) -> WorkerHandle:
        self._refresh_wh()
        return self._wh

    @inline(.always)
    def as_worker_handle(mut self) -> WorkerHandle:
        return self.worker_handle()

    def set_tick_poll_hook(mut self, hook: TickPollHook):
        self.tick_poll_hook = hook.copy()

    def register_spsc_in(
        mut self, ring: MutPointer[ShardSpscRing, MutUntrackedOrigin]
    ):
        self._spsc_in.append(ring)

    def register_peer(
        mut self,
        peer_shard: MutPointer[CoreShard[Self.P], MutUntrackedOrigin],
        spsc_out: Optional[MutPointer[ShardSpscRing, MutUntrackedOrigin]],
        peer_non_empty: Optional[
            MutPointer[Atomic[UInt64], MutUntrackedOrigin]
        ],
        peer_doorbell: DoorbellHandle,
        peer_numa: UInt16,
        peer_steal_slot: MutPointer[Atomic[UInt], MutUntrackedOrigin],
        peer_compute_slot: Optional[
            MutPointer[ComputeWorkerSlot, MutUntrackedOrigin]
        ] = None,
    ):
        self._peer_shards.append(peer_shard)
        self._spsc_out.append(spsc_out)
        self._peer_non_empty.append(peer_non_empty)
        self._peer_doorbells.append(Optional(peer_doorbell.copy()))
        self._peer_numa.append(peer_numa)
        self._peer_steal_slots.append(peer_steal_slot)
        if case .some(pcs) = peer_compute_slot:
            self._peer_compute_slots.append(pcs)

    # ===-------------------------------------------------------------------===#
    # Task Enqueue & Cross-Shard SPSC / Stealable Send Queue
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def push_lifo(
        mut self, op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        if case .some(prev) = self.runnext:
            self.fifo_queue.push_back(prev)
        self.runnext = Optional(op)

    @inline(.always)
    def push_fifo(
        mut self, op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        self.fifo_queue.push_back(op)

    @inline(.always)
    def _acquire_send_lock(mut self):
        while True:
            var expected: UInt64 = 0
            if self._send_lock.value.compare_exchange[
                success_ordering=.acquire_release,
                failure_ordering=.relaxed,
            ](expected, UInt64(1)):
                return
            cpu_relax()

    @inline(.always)
    def _try_acquire_send_lock(mut self) -> Bool:
        var expected: UInt64 = 0
        return self._send_lock.value.compare_exchange[
            success_ordering=.acquire_release,
            failure_ordering=.relaxed,
        ](expected, UInt64(1))

    @inline(.always)
    def _release_send_lock(mut self):
        self._send_lock.value.store[ordering=.release](UInt64(0))

    def push_send(
        mut self, op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        """Enqueues a `Send` task into this shard's stealable work queue and wakes it.
        """
        self._acquire_send_lock()
        self.send_queue.push_back(op)
        var qlen = self.send_queue.len()
        self._send_count.value.store[ordering=.release](UInt64(qlen))
        self._release_send_lock()
        self.doorbell().ring_if_parked()
        if qlen > 1:
            self._wake_one_idle_sibling()

    def _pop_send_local(
        mut self,
    ) -> Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]:
        if self._send_count.value.load[ordering=.acquire]() == 0:
            return None
        self._acquire_send_lock()
        var op = self.send_queue.pop_front()
        var remaining = self.send_queue.len()
        self._send_count.value.store[ordering=.release](UInt64(remaining))
        self._release_send_lock()
        if remaining > 0:
            self._wake_one_idle_sibling()
        return op

    def _try_steal_send(
        mut self,
    ) -> Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]:
        if self._send_count.value.load[ordering=.acquire]() == 0:
            return None
        if not self._try_acquire_send_lock():
            return None
        var op = self.send_queue.pop_front()
        self._send_count.value.store[ordering=.release](
            UInt64(self.send_queue.len())
        )
        self._release_send_lock()
        return op

    def send_to_peer_spsc(
        mut self,
        dst_idx: Int,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ) -> Bool:
        """Sends `op` to peer shard `dst_idx` via SPSC ring, setting `non_empty_senders`.
        """
        if dst_idx < 0 or dst_idx >= len(self._spsc_out):
            return False
        if case .some(ring) = self._spsc_out[dst_idx]:
            if not ring[].try_push(op):
                return False
            if case .some(bits_ptr) = self._peer_non_empty[dst_idx]:
                var bit = UInt64(1) << UInt64(self.shard_id & 63)
                while True:
                    var cur = bits_ptr[].load[ordering=.acquire]()
                    var desired = cur | bit
                    if bits_ptr[].compare_exchange[
                        success_ordering=.acquire_release,
                        failure_ordering=.acquire,
                    ](cur, desired):
                        break
            if case .some(db) = self._peer_doorbells[dst_idx]:
                db.ring_if_parked()
            return True
        return False

    @inline(.always)
    def _next_rand(mut self) -> UInt64:
        var x = self._rng_state
        x ^= x << 13
        x ^= x >> 7
        x ^= x << 17
        self._rng_state = x
        return x

    def _wake_one_idle_sibling(mut self):
        var n_peers = len(self._peer_doorbells)
        if n_peers == 0:
            return
        if case .some(gi) = self.global_idle_workers:
            if gi[].load[ordering=.relaxed]() <= 0:
                return
        var seq = self._wake_cursor.value.fetch_add[ordering=.relaxed](
            UInt64(1)
        )
        var start = Int((seq + UInt64(self.shard_id)) % UInt64(n_peers))
        for off in range(n_peers):
            var idx = (start + off) % n_peers
            if case .some(db) = self._peer_doorbells[idx]:
                match ParkState(db.park_state[].load[ordering=.relaxed]()):
                    case .PARKED:
                        db.ring_if_parked()
                        return
                    case .RUNNING:
                        pass
                    case .WAKING:
                        pass

    @inline(.always)
    def _has_local_work(self) -> Bool:
        return (
            Bool(self.runnext)
            or not self.fifo_queue.is_empty()
            or self._send_count.value.load[ordering=.acquire]() != 0
        )

    @inline(.always)
    def _has_runnable_work(self) -> Bool:
        return (
            self._has_local_work()
            or self._non_empty_senders.value.load[ordering=.acquire]() != 0
            or self.mpsc_inbox.has_pending_nonblocking()
        )

    # ===-------------------------------------------------------------------===#
    # 9-Step Reactor Loop (Steps A-F in `run_one_tick`, Steps G-I in `run_loop`)
    # ===-------------------------------------------------------------------===#

    def _drain_spsc_mesh(mut self, mut wh: WorkerHandle) -> Int:
        var dispatched = 0
        var n_in = len(self._spsc_in)
        if n_in == 0:
            return 0
        var mask = self._non_empty_senders.value.load[ordering=.acquire]()
        if mask == 0:
            return 0
        var batch = Array[
            MaybeUninit[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]],
            COOP_BUDGET,
        ](uninitialized=True)
        var batch_ptr = batch.unsafe_ptr().unsafe_bitcast[
            MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
        ]()
        while mask != 0:
            var src = ctz64(mask)
            if src >= 64:
                break
            var bit = UInt64(1) << UInt64(src)
            # Clear bit `src` BEFORE draining ring `src` (Dekker-safe with producer set)
            while True:
                var cur = self._non_empty_senders.value.load[
                    ordering=.acquire
                ]()
                if (cur & bit) == 0:
                    break
                var desired = cur & ~bit
                if self._non_empty_senders.value.compare_exchange[
                    success_ordering=.acquire_release,
                    failure_ordering=.acquire,
                ](cur, desired):
                    break
            if src < n_in:
                var ring = self._spsc_in[src]
                var got = ring[].try_pop_batch(batch_ptr, COOP_BUDGET)
                for i in range(got):
                    wh.inline_depth = UInt8(0)
                    dispatch_deferred(wh, batch_ptr[unsafe_offset=i])
                dispatched += got
                # If budget hit and ring still has items, re-arm bit so next tick drains
                if got == COOP_BUDGET and not ring[].is_empty():
                    while True:
                        var cur = self._non_empty_senders.value.load[
                            ordering=.acquire
                        ]()
                        if self._non_empty_senders.value.compare_exchange[
                            success_ordering=.acquire_release,
                            failure_ordering=.acquire,
                        ](cur, cur | bit):
                            break
            mask &= ~bit
        forget_deinit(batch^)
        return dispatched

    def _drain_mpsc_inbox(mut self, mut wh: WorkerHandle) -> Int:
        var dispatched = 0
        var budget = COOP_BUDGET
        while budget > 0:
            var pop_res = self.mpsc_inbox.try_pop()
            if pop_res.is_item():
                var node_ptr = pop_res.take_item()
                var op_ptr = IntrusiveOpHeader.from_mpsc_node_ptr(node_ptr)
                wh.inline_depth = UInt8(0)
                dispatch_deferred(wh, op_ptr)
                dispatched += 1
                budget -= 1
            else:
                break
        return dispatched

    def run_one_tick(mut self) -> Int:
        """Executes Steps A-F of the `CoreShard` 9-step reactor loop."""
        comptime if Self.P == IoUringProactor:
            self._proactor.unsafe_ptr().unsafe_bitcast[
                IoUringProactor
            ]()[].ensure_shard_initialized()
        var tick_start: UInt64
        comptime if Self.P == SimProactor:
            self.now_ns = (
                self._proactor.unsafe_ptr()
                .unsafe_bitcast[SimProactor]()[]
                .virtual_now_ns
            )
            tick_start = 0
        else:
            tick_start = self.cal_clock.now_ns()
            self.now_ns = tick_start
        self._refresh_wh()
        var wh_ptr = Pointer(to=self._wh).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var dispatched = 0

        # Step A: Harvest OS I/O completions (bounded batch = 256)
        dispatched += self.proactor_ref().harvest_completions(256, wh_ptr[])

        # Step B: Drain 1-slot LIFO runnext (streak cap 32) + !Send FIFO + Send queue (coop = 64)
        var dispatched_b = 0
        while dispatched_b < COOP_BUDGET:
            var ran = False
            if self.lifo_streak < LIFO_STREAK_CAP:
                var rn_opt = self.runnext
                if case .some(op_ptr) = rn_opt:
                    self.runnext = None
                    self.lifo_streak += 1
                    wh_ptr[].inline_depth = UInt8(0)
                    dispatch_deferred(wh_ptr[], op_ptr)
                    dispatched_b += 1
                    dispatched += 1
                    ran = True
            if not ran:
                if case .some(op) = self.fifo_queue.pop_front():
                    self.lifo_streak = 0
                    wh_ptr[].inline_depth = UInt8(0)
                    dispatch_deferred(wh_ptr[], op)
                    dispatched_b += 1
                    dispatched += 1
                    ran = True
                elif case .some(op) = self._pop_send_local():
                    self.lifo_streak = 0
                    wh_ptr[].inline_depth = UInt8(0)
                    dispatch_deferred(wh_ptr[], op)
                    dispatched_b += 1
                    dispatched += 1
                    ran = True
                else:
                    var rn_opt2 = self.runnext
                    if case .some(op_ptr) = rn_opt2:
                        self.runnext = None
                        self.lifo_streak = 1
                        wh_ptr[].inline_depth = UInt8(0)
                        dispatch_deferred(wh_ptr[], op_ptr)
                        dispatched_b += 1
                        dispatched += 1
                        ran = True
            if not ran:
                break

        # Step C: Drain SPSC mesh + Vyukov MPSC inbox + optional TickPollHook
        dispatched += self._drain_spsc_mesh(wh_ptr[])
        dispatched += self._drain_mpsc_inbox(wh_ptr[])
        if self.tick_poll_hook.is_active():
            dispatched += self.tick_poll_hook.poll(wh_ptr[])

        # Step D: Refresh clock (virtual clock on SimProactor), advance TimingWheel, reap CancelQuarantine
        self.now_ns = self._now_ns()
        dispatched += self.wheel.advance(self.now_ns, wh_ptr[])
        _ = self.quarantine.reap()

        # Step E: Reclaim cross-shard slab remote frees
        _ = self.slab.reclaim_remote_frees()

        # Step F: Flush SQEs + stall watchdog
        if self.proactor_ref().should_flush_sq():
            _ = self.proactor_ref().flush_sq()
        comptime if Self.P != SimProactor:
            var tick_end = self.cal_clock.now_ns()
            if (
                tick_end > tick_start
                and (tick_end - tick_start) > self.stall_watchdog_ns
            ):
                self.stall_warnings += 1

        return dispatched

    def _try_steal_from_peers(mut self, mut wh: WorkerHandle) -> Bool:
        """Bounded randomized steal from NUMA-local siblings first, then remote siblings.
        """
        var n_peers = len(self._peer_shards)
        if n_peers == 0:
            return False

        var compute = self.make_compute_ctx()
        var seq = self._wake_cursor.value.fetch_add[ordering=.relaxed](
            UInt64(1)
        )
        var start = Int((seq + UInt64(self.shard_id)) % UInt64(n_peers))
        var max_probes = n_peers if n_peers < 8 else 8

        var use_deque_slots = len(self._peer_compute_slots) == n_peers

        # Pass 1: NUMA-local siblings
        for off in range(max_probes):
            var idx = (start + off) % n_peers
            if self._peer_numa[idx] == self.numa_node:
                if use_deque_slots:
                    if compute.try_steal_from_slot(
                        self._peer_compute_slots[idx], adjust_idle=True
                    ):
                        return True
                elif compute.try_steal_from(self._peer_steal_slots[idx]):
                    return True
                if case .some(op) = self._peer_shards[idx][]._try_steal_send():
                    wh.inline_depth = UInt8(0)
                    dispatch_deferred(wh, op)
                    return True

        # Pass 2: Remote-NUMA siblings
        for off in range(max_probes):
            var idx = (start + off) % n_peers
            if self._peer_numa[idx] != self.numa_node:
                if use_deque_slots:
                    if compute.try_steal_from_slot(
                        self._peer_compute_slots[idx], adjust_idle=True
                    ):
                        return True
                elif compute.try_steal_from(self._peer_steal_slots[idx]):
                    return True
                if case .some(op) = self._peer_shards[idx][]._try_steal_send():
                    wh.inline_depth = UInt8(0)
                    dispatch_deferred(wh, op)
                    return True

        return False

    def _any_peer_has_stealable(self) -> Bool:
        for i in range(len(self._peer_shards)):
            if (
                self._peer_shards[i][]._send_count.value.load[
                    ordering=.acquire
                ]()
                != 0
            ):
                return True
            if self._peer_steal_slots[i][].load[ordering=.acquire]() != 0:
                return True
        return False

    @inline(.always)
    def _register_idle(mut self, mut idle_registered: Bool):
        if not idle_registered:
            if case .some(gi) = self.global_idle_workers:
                _ = gi[].fetch_add[ordering=.relaxed](1)
            idle_registered = True

    @inline(.always)
    def _unregister_idle(mut self, mut idle_registered: Bool):
        if idle_registered:
            if case .some(gi) = self.global_idle_workers:
                _ = gi[].fetch_sub[ordering=.relaxed](1)
            idle_registered = False

    def run_loop(mut self, mut stop_flag: Atomic[UInt8]):
        """Runs the full 9-step `CoreShard` loop until `stop_flag != 0` and queues drain.
        """
        self._ensure_pinned()
        comptime if Self.P == IoUringProactor:
            self._proactor.unsafe_ptr().unsafe_bitcast[
                IoUringProactor
            ]()[].ensure_shard_initialized()
        _ = self.doorbell()
        var idle_registered = False

        while True:
            _ = self.run_one_tick()

            # Step F continuation: stay active while runnable work remains
            if self._has_runnable_work():
                self._unregister_idle(idle_registered)
                continue

            self._refresh_wh()
            var wh_ptr = Pointer(to=self._wh).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()

            # Step G: Register idle & attempt bounded randomized steal (NUMA-local first)
            self._register_idle(idle_registered)
            if self._try_steal_from_peers(wh_ptr[]):
                self._unregister_idle(idle_registered)
                continue

            # Shutdown exit guard: only exit once local, incoming, and peer stealables drain
            if stop_flag.load[ordering=.acquire]() != 0:
                if (
                    not self._has_runnable_work()
                    and not self._any_peer_has_stealable()
                ):
                    self._unregister_idle(idle_registered)
                    break

            # Step H: Adaptive micro-spin
            var spin_budget = 4 if self.minimal_spin else 48
            var woke_in_spin = False
            for sp in range(spin_budget):
                if (
                    self._has_runnable_work()
                    or stop_flag.load[ordering=.acquire]() != 0
                ):
                    woke_in_spin = True
                    break
                if (sp & 7) == 7 and self._try_steal_from_peers(wh_ptr[]):
                    woke_in_spin = True
                    break
                cpu_relax()
            if woke_in_spin:
                self._unregister_idle(idle_registered)
                continue

            # Step I: Dekker park protocol
            self._park_state.value.store[ordering=.release](
                ParkState.PARKED.value
            )
            fence[ordering=.sequential]()

            var has_pending = (
                self._non_empty_senders.value.load[ordering=.acquire]() != 0
                or self.mpsc_inbox.has_pending_nonblocking()
                or self._has_local_work()
                or (
                    self.tick_poll_hook.is_active()
                    and self.tick_poll_hook.poll(wh_ptr[]) > 0
                )
                or stop_flag.load[ordering=.acquire]() != 0
            )
            if has_pending:
                self._park_state.value.store[ordering=.relaxed](
                    ParkState.RUNNING.value
                )
                self._unregister_idle(idle_registered)
                continue

            var next_deadline = self.wheel.next_deadline_ns(self.now_ns)
            var t_before = self.cal_clock.now_ns()
            var waited = self.proactor_ref().poll_and_wait(
                next_deadline, wh_ptr[]
            )
            var t_after = self.cal_clock.now_ns()

            self._park_state.value.store[ordering=.relaxed](
                ParkState.RUNNING.value
            )
            self._unregister_idle(idle_registered)

            # Avoid tight 100% spin on non-blocking SimProactor when truly idle
            if (
                waited == 0
                and next_deadline is None
                and t_after >= t_before
                and (t_after - t_before) < UInt64(200)
            ):
                cpu_relax()

        self._unregister_idle(idle_registered)
        self._park_state.value.store[ordering=.relaxed](ParkState.RUNNING.value)
        comptime if Self.P == IoUringProactor:
            self._proactor.unsafe_ptr().unsafe_bitcast[
                IoUringProactor
            ]()[].unregister_ring_fd_for_thread()

    # ===-------------------------------------------------------------------===#
    # Non-Reentrant block_on Pump Loop
    # ===-------------------------------------------------------------------===#

    def block_on[S: Sender](mut self, var sender: S) raises -> S.Value:
        """Runs `sender` to completion on this shard, rejecting reentrant calls.
        """
        if self.in_block_on:
            raise Error("reentrant block_on on active CoreShard is forbidden")
        self._ensure_pinned()
        comptime if Self.P == IoUringProactor:
            self._proactor.unsafe_ptr().unsafe_bitcast[
                IoUringProactor
            ]()[].ensure_shard_initialized()
        self.in_block_on = True
        var state = _ShardBlockOnState[S.Value, S.Error]()
        var state_ptr = Pointer(to=state).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        var op = sender^.connect(
            _ShardBlockOnReceiver[S.Value, S.Error](state_ptr)
        )

        try:
            self.now_ns = self._now_ns()
            self._refresh_wh()
            var wh_ptr = Pointer(to=self._wh).unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            op.start(wh_ptr[])

            while not state.wait_node.is_done():
                _ = self.run_one_tick()
                if state.wait_node.is_done():
                    break
                if self._has_runnable_work():
                    continue

                # Dekker park handshake so external DoorbellHandle.ring_if_parked()
                # observes ParkState.PARKED and triggers the proactor wakeup.
                self._park_state.value.store[ordering=.release](
                    ParkState.PARKED.value
                )
                fence[ordering=.sequential]()

                self._refresh_wh()
                var has_pending = (
                    state.wait_node.is_done()
                    or self._non_empty_senders.value.load[ordering=.acquire]()
                    != 0
                    or self.mpsc_inbox.has_pending_nonblocking()
                    or self._has_local_work()
                    or (
                        self.tick_poll_hook.is_active()
                        and self.tick_poll_hook.poll(wh_ptr[]) > 0
                    )
                )
                if has_pending:
                    self._park_state.value.store[ordering=.relaxed](
                        ParkState.RUNNING.value
                    )
                    continue

                var next_deadline = self.wheel.next_deadline_ns(self.now_ns)
                self._refresh_wh()
                _ = self.proactor_ref().poll_and_wait(next_deadline, wh_ptr[])
                self._park_state.value.store[ordering=.relaxed](
                    ParkState.RUNNING.value
                )

            self._park_state.value.store[ordering=.relaxed](
                ParkState.RUNNING.value
            )
            self.in_block_on = False
            if state.has_err:
                state.has_err = False
                var err_val = state.err.unsafe_ptr().unsafe_take_pointee()
                comptime if S.Error == IoError:
                    var io_err = (
                        Pointer(to=err_val)
                        .unsafe_bitcast[IoError]()
                        .unsafe_take_pointee()
                    )
                    forget_deinit(err_val^)
                    raise io_err.to_error()
                elif conforms_to(S.Error, Writable):
                    var s = String(
                        Pointer(to=err_val).unsafe_bitcast[
                            downcast[S.Error, Writable]
                        ]()[]
                    )
                    raise Error(s^)
                else:
                    raise Error("block_on sender completed with error")
            if state.stopped:
                raise IoError.STOPPED.to_error()
            state.has_value = False
            var out_val = state.value.unsafe_ptr().unsafe_take_pointee()
            _ = op
            _ = state
            return out_val^
        except e:
            self._park_state.value.store[ordering=.relaxed](
                ParkState.RUNNING.value
            )
            self.in_block_on = False
            _ = op
            _ = state
            raise e^

    def __deinit__(deinit self):
        comptime if conforms_to(Self.P, Deinitable):
            self._proactor^.unsafe_deinit()
        else:
            self._proactor^.unsafe_forget()
