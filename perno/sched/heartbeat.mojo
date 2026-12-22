"""Register-passed Heartbeat Compute (`ComputeWorkerSlot`, `ComputeCtx`, `ForkFrame`, `HeartbeatMonitor`, `join`, `join_pure`, `join_recurse`, `parallel_for_chunks`, `parallel_for_pure`, `parallel_reduce`, `split_disjoint_mut`).

Implements zero-TLS Heartbeat / Oldest-First Work-Stealing Scheduling:
  - 128B cache-line-isolated per-worker 32-slot FIFO-steal / LIFO-local deque (`ComputeWorkerSlot`)
  - Oldest-first top-of-tree promotion (`depth < 8`) + demand-driven promotion (`idle_workers > 0`)
    so deep leaves execute with zero atomics while top-of-tree splits keep all cores saturated
  - Work-conserving wait (`try_steal_any`) while awaiting a stolen right branch
  - Frameless non-raising `join_pure` and compiler-hang-free runtime-recursive `join_recurse`
  - Background `HeartbeatMonitor` elevated to `QOS_CLASS_USER_INITIATED` (eliminating macOS
    `QOS_CLASS_UTILITY` 662-730 us timer coalescing)
  - Raise-unwind drain invariant: if `left_fn` raises while `right_fn` was stolen, `join`
    spins until `right_frame.done.load[ordering=Ordering.acquire]() == 1` before unwinding
"""

from std.atomic import Atomic, Ordering, fence
from std.benchmark import keep
from std.collections import Array, List
from std.ffi import c_int, external_call
from std.memory import (
    ImmOpaquePointer,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    forget_deinit,
)
from std.sys import CompilationTarget, align_of, inlined_assembly, size_of
from std.sys.intrinsics import likely
from std.time import sleep

from perno.sys.arch import cpu_relax
from perno.sys.posix import CLOCK_REALTIME, clock_gettime, timespec_t
from perno.sys.thread import (
    QOS_CLASS_USER_INITIATED,
    Thread,
    set_current_thread_qos,
)


# ===-----------------------------------------------------------------------===#
# Constants & ForkFrame
# ===-----------------------------------------------------------------------===#

comptime FRAME_LOCAL: UInt8 = 0
comptime FRAME_PROMOTED: UInt8 = 1
comptime FRAME_STOLEN: UInt8 = 2
comptime FRAME_COMPLETED_LOCAL: UInt8 = 3

comptime COMPUTE_DEQUE_CAP: Int = 32
comptime COMPUTE_DEQUE_MASK: Int = COMPUTE_DEQUE_CAP - 1
comptime COMPUTE_PUBLISH_DEPTH: Int = 8

comptime ForkWorkFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ComputeCtx
) thin -> None
comptime WakeSiblingsFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> None
comptime HeartbeatIoPollFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> Int


def _noop_fork_work(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut compute: ComputeCtx
):
    pass


def _noop_wake_siblings(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    pass


def _noop_heartbeat_io_poll(
    ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Int:
    return 0


# ===-----------------------------------------------------------------------===#
# ComputeWorkerSlot (128B Cache-Line-Isolated 32-Slot Oldest-First Deque)
# ===-----------------------------------------------------------------------===#


struct _AtomicUIntSlot(Defaultable, not Movable):
    var v: Atomic[UInt]

    def __init__(out self):
        self.v = Atomic[UInt](UInt(0))


@align(128)
struct ComputeWorkerSlot(Defaultable, not Movable):
    """128B cache-line-split lock-free Chase-Lev 32-slot work-stealing deque (`10.6`).

    - Cache line 0 (`@align(128)`): thief-contended `top` + `HeartbeatMonitor`
      `heartbeat` + backward-compat `steal_slot` (padded to 128B).
    - Cache line 1 (`@align(128)`): owner-private `bottom` + TSAN-clean atomic
      ring `q_buf`.
    Owner `push_tail` uses zero locks and zero CAS; owner `try_pop_tail` only
    uses a CAS on the last remaining item (`t == b`).
    """

    # Line 0 (128B): thief/monitor line
    var top: Atomic[Int64]
    var heartbeat: Atomic[UInt8]
    var steal_slot: Atomic[UInt]
    var _pad0: Array[UInt64, 13]

    # Line 1+ (128B-aligned): owner-written bottom + ring
    var bottom: Atomic[Int64]
    var q_buf: Array[_AtomicUIntSlot, COMPUTE_DEQUE_CAP]
    var _wake_fn: WakeSiblingsFn
    var _wake_ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var _pad1: Array[UInt64, 13]

    def __init__(out self):
        self.top = Atomic[Int64](Int64(0))
        self.heartbeat = Atomic[UInt8](0)
        self.steal_slot = Atomic[UInt](0)
        self._pad0 = Array[UInt64, 13](fill=UInt64(0))
        self.bottom = Atomic[Int64](Int64(0))
        self.q_buf = Array[_AtomicUIntSlot, COMPUTE_DEQUE_CAP]()
        self._wake_fn = _noop_wake_siblings
        self._wake_ctx = None
        self._pad1 = Array[UInt64, 13](fill=UInt64(0))

    @inline(.always)
    def set_wake_siblings_hook(
        mut self,
        wake_fn: WakeSiblingsFn,
        wake_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        """Registers an on-demand sibling wake callback for `push_tail` (`10.7`).
        """
        self._wake_fn = wake_fn
        self._wake_ctx = Optional(wake_ctx)

    @inline(.always)
    def clear_wake_siblings_hook(mut self):
        self._wake_fn = _noop_wake_siblings
        self._wake_ctx = None

    @inline(.always)
    def has_work(self) -> Bool:
        var t = self.top.load[ordering=Ordering.acquire]()
        var b = self.bottom.load[ordering=Ordering.acquire]()
        return b > t

    @inline(.always)
    def push_tail(mut self, faddr: UInt) -> Bool:
        """Lock-free, CAS-free owner push onto the bottom of the Chase-Lev deque.
        """
        var b = self.bottom.load[ordering=Ordering.relaxed]()
        var t = self.top.load[ordering=Ordering.acquire]()
        if b - t >= Int64(COMPUTE_DEQUE_CAP):
            return False
        self.q_buf[Int(b) & COMPUTE_DEQUE_MASK].v.store[
            ordering=Ordering.relaxed
        ](faddr)
        self.bottom.store[ordering=Ordering.release](b + Int64(1))
        if b == t:
            if case .some(wctx) = self._wake_ctx:
                self._wake_fn(wctx)
        return True

    @inline(.always)
    def try_pop_tail(mut self, faddr: UInt) -> Bool:
        """Lock-free owner LIFO pop (zero CAS when `size > 1`, seq_cst CAS on last item).
        """
        var b = self.bottom.load[ordering=Ordering.relaxed]() - Int64(1)
        self.bottom.store[ordering=Ordering.relaxed](b)
        fence[ordering=Ordering.sequential]()
        var t = self.top.load[ordering=Ordering.relaxed]()
        if t <= b:
            var item = self.q_buf[Int(b) & COMPUTE_DEQUE_MASK].v.load[
                ordering=Ordering.relaxed
            ]()
            if t == b:
                var exp = t
                if not self.top.compare_exchange[
                    success_ordering=Ordering.sequential,
                    failure_ordering=Ordering.relaxed,
                ](exp, t + Int64(1)):
                    self.bottom.store[ordering=Ordering.relaxed](b + Int64(1))
                    return False
                self.bottom.store[ordering=Ordering.relaxed](b + Int64(1))
            return item == faddr
        self.bottom.store[ordering=Ordering.relaxed](b + Int64(1))
        return False

    @inline(.always)
    def try_steal_head(mut self) -> UInt:
        """Lock-free oldest-first FIFO steal by an idle sibling worker."""
        var t = self.top.load[ordering=Ordering.acquire]()
        fence[ordering=Ordering.sequential]()
        var b = self.bottom.load[ordering=Ordering.acquire]()
        if t < b:
            var faddr = self.q_buf[Int(t) & COMPUTE_DEQUE_MASK].v.load[
                ordering=Ordering.relaxed
            ]()
            var exp = t
            if not self.top.compare_exchange[
                success_ordering=Ordering.sequential,
                failure_ordering=Ordering.relaxed,
            ](exp, t + Int64(1)):
                return UInt(0)
            return faddr
        return UInt(0)


def verify_heartbeat_abi():
    """Compile-time assertions verifying 128-byte cache-line isolation for `ComputeWorkerSlot`.
    """
    comptime assert align_of[ComputeWorkerSlot]() == 128
    comptime assert size_of[ComputeWorkerSlot]() % 128 == 0


# ===-----------------------------------------------------------------------===#
# ForkFrame & Result Boxes
# ===-----------------------------------------------------------------------===#


struct ForkFrame(Defaultable, not Movable):
    """Stack-allocated intrusive fork-join frame promoted oldest-first."""

    var prev: Optional[MutPointer[ForkFrame, MutUnsafeUntrackedOrigin]]
    var next: Optional[MutPointer[ForkFrame, MutUnsafeUntrackedOrigin]]
    var work_fn: ForkWorkFn
    var work_ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var state: Atomic[UInt8]
    var done: Atomic[UInt8]

    def __init__(out self):
        self.prev = None
        self.next = None
        self.work_fn = _noop_fork_work
        self.work_ctx = None
        self.state = Atomic[UInt8](FRAME_LOCAL)
        self.done = Atomic[UInt8](0)

    def __init__(
        out self,
        work_fn: ForkWorkFn,
        work_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        self.prev = None
        self.next = None
        self.work_fn = work_fn
        self.work_ctx = Optional(work_ctx)
        self.state = Atomic[UInt8](FRAME_LOCAL)
        self.done = Atomic[UInt8](0)


struct _RightResultBox[R: Movable & Deinitable](not Movable):
    """Stack-pinned container holding erased right-branch pointer, result, and error.
    """

    var fn_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var has_error: Bool
    var err: MaybeUninit[Error]

    def __init__(out self, fn_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
        self.fn_ptr = fn_ptr
        self.result = MaybeUninit[Self.R]()
        self.has_result = False
        self.has_error = False
        self.err = MaybeUninit[Error]()

    def __deinit__(deinit self):
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_error:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.result^)
        forget_deinit(self.err^)


def _run_right_thunk[
    R: Movable & Deinitable,
    RightFn: def(mut ComputeCtx) raises -> R,
](box_raw: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ctx: ComputeCtx):
    var box = box_raw.unsafe_bitcast[_RightResultBox[R]]()
    try:
        var fn_p = box[].fn_ptr.unsafe_bitcast[RightFn]()
        var res = fn_p[](ctx)
        box[].result.unsafe_ptr().unsafe_write(res^)
        box[].has_result = True
    except e:
        box[].err.unsafe_ptr().unsafe_write(e^)
        box[].has_error = True


struct _PureRightBox[R: Movable & Deinitable](not Movable):
    """Stack-pinned container for non-raising right-branch result (`join_pure`).
    """

    var fn_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var result: MaybeUninit[Self.R]
    var has_result: Bool

    def __init__(out self, fn_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
        self.fn_ptr = fn_ptr
        self.result = MaybeUninit[Self.R]()
        self.has_result = False

    def __deinit__(deinit self):
        if self.has_result:
            self.result.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.result^)


def _run_right_pure_thunk[
    R: Movable & Deinitable,
    RightFn: def(mut ComputeCtx) -> R,
](box_raw: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ctx: ComputeCtx):
    var box = box_raw.unsafe_bitcast[_PureRightBox[R]]()
    var fn_p = box[].fn_ptr.unsafe_bitcast[RightFn]()
    var res = fn_p[](ctx)
    box[].result.unsafe_ptr().unsafe_write(res^)
    box[].has_result = True


struct _RecBox[Arg: Copyable & Deinitable, R: Movable & Deinitable](
    not Movable
):
    """Stack-pinned container for runtime-recursive `join_recurse` right branch.
    """

    var func: def(mut ComputeCtx, Self.Arg) thin -> Self.R
    var arg: Self.Arg
    var res: MaybeUninit[Self.R]
    var has_res: Bool

    def __init__(
        out self,
        func: def(mut ComputeCtx, Self.Arg) thin -> Self.R,
        var arg: Self.Arg,
    ):
        self.func = func
        self.arg = arg^
        self.res = MaybeUninit[Self.R]()
        self.has_res = False

    def __deinit__(deinit self):
        if self.has_res:
            self.res.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.res^)


def _rec_thunk[
    Arg: Copyable & Deinitable, R: Movable & Deinitable
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ctx: ComputeCtx):
    var box = raw.unsafe_bitcast[_RecBox[Arg, R]]()
    var v = box[].func(ctx, box[].arg)
    box[].res.unsafe_ptr().unsafe_write(v^)
    box[].has_res = True


struct _RecRaisesBox[Arg: Copyable & Deinitable, R: Movable & Deinitable](
    not Movable
):
    """Stack-pinned container for raising runtime-recursive `join_recurse_raises`.
    """

    var func: def(mut ComputeCtx, Self.Arg) raises thin -> Self.R
    var arg: Self.Arg
    var res: MaybeUninit[Self.R]
    var has_res: Bool
    var has_error: Bool
    var err: MaybeUninit[Error]

    def __init__(
        out self,
        func: def(mut ComputeCtx, Self.Arg) raises thin -> Self.R,
        var arg: Self.Arg,
    ):
        self.func = func
        self.arg = arg^
        self.res = MaybeUninit[Self.R]()
        self.has_res = False
        self.has_error = False
        self.err = MaybeUninit[Error]()

    def __deinit__(deinit self):
        if self.has_res:
            self.res.unsafe_ptr().unsafe_deinit_pointee()
        if self.has_error:
            self.err.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self.res^)
        forget_deinit(self.err^)


def _rec_raises_thunk[
    Arg: Copyable & Deinitable, R: Movable & Deinitable
](raw: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut ctx: ComputeCtx):
    var box = raw.unsafe_bitcast[_RecRaisesBox[Arg, R]]()
    try:
        var v = box[].func(ctx, box[].arg)
        box[].res.unsafe_ptr().unsafe_write(v^)
        box[].has_res = True
    except e:
        box[].err.unsafe_ptr().unsafe_write(e^)
        box[].has_error = True


comptime _STEAL_SLOT_CLAIMED: UInt = 1


@inline(.always)
def _pin_keep_alive(p: ImmOpaquePointer[MutUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


# ===-----------------------------------------------------------------------===#
# ComputeCtx (Explicit Register-Passed Fork-Join Context, Zero Ambient TLS)
# ===-----------------------------------------------------------------------===#


struct ComputeCtx(Copyable, Movable):
    """Register-passed compute context for Heartbeat & oldest-first deque fork-join.

    Supports two backing modes seamlessly:
      1. **128B-padded 32-slot deque mode** (`ComputeWorkerSlot`): oldest-first
         publication for `depth < 8` or `idle_workers > 0`, LIFO local reclaim,
         FIFO peer stealing, and work-conserving wait (`try_steal_any`).
      2. **Legacy 1-slot mode** (`heartbeat`, `steal_slot`): backward-compatible
         constructor with demand-driven promotion when `idle_workers > 0`.
    """

    var heartbeat: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]
    var steal_slot: MutPointer[Atomic[UInt], MutUnsafeUntrackedOrigin]
    var global_idle_workers: Optional[
        MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin]
    ]
    var _depth_to_fast: Int
    var worker_slot: Optional[
        MutPointer[ComputeWorkerSlot, MutUnsafeUntrackedOrigin]
    ]
    var all_slots: Optional[
        MutPointer[ComputeWorkerSlot, MutUnsafeUntrackedOrigin]
    ]
    var peer_slots: Optional[
        MutPointer[
            MutPointer[ComputeWorkerSlot, MutUnsafeUntrackedOrigin],
            MutUnsafeUntrackedOrigin,
        ]
    ]
    var num_workers: Int
    var oldest_frame: Optional[MutPointer[ForkFrame, MutUnsafeUntrackedOrigin]]
    var youngest_frame: Optional[
        MutPointer[ForkFrame, MutUnsafeUntrackedOrigin]
    ]
    var worker_id: UInt16
    var _promoted_count: Int
    var _stolen_count: Int
    var _rng_state: UInt64
    var _io_poll_fn: HeartbeatIoPollFn
    var _io_poll_ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        heartbeat: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
        steal_slot: MutPointer[Atomic[UInt], MutUnsafeUntrackedOrigin],
        global_idle_workers: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin],
        worker_id: UInt16 = 0,
    ):
        self.heartbeat = heartbeat
        self.steal_slot = steal_slot
        self.global_idle_workers = Optional(global_idle_workers)
        self._depth_to_fast = 0
        self.worker_slot = None
        self.all_slots = None
        self.peer_slots = None
        self.num_workers = 1
        self.oldest_frame = None
        self.youngest_frame = None
        self.worker_id = worker_id
        self._promoted_count = 0
        self._stolen_count = 0
        self._rng_state = (UInt64(worker_id) + UInt64(1)) * UInt64(
            0x9E3779B97F4A7C15
        ) ^ UInt64(0xBF58476D1CE4E5B9)
        if self._rng_state == 0:
            self._rng_state = UInt64(0x9E3779B97F4A7C15)
        self._io_poll_fn = _noop_heartbeat_io_poll
        self._io_poll_ctx = None

    def __init__(
        out self,
        heartbeat: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
        steal_slot: MutPointer[Atomic[UInt], MutUnsafeUntrackedOrigin],
        worker_id: UInt16 = 0,
    ):
        self.heartbeat = heartbeat
        self.steal_slot = steal_slot
        self.global_idle_workers = None
        self._depth_to_fast = 0
        self.worker_slot = None
        self.all_slots = None
        self.peer_slots = None
        self.num_workers = 1
        self.oldest_frame = None
        self.youngest_frame = None
        self.worker_id = worker_id
        self._promoted_count = 0
        self._stolen_count = 0
        self._rng_state = (UInt64(worker_id) + UInt64(1)) * UInt64(
            0x9E3779B97F4A7C15
        ) ^ UInt64(0xBF58476D1CE4E5B9)
        if self._rng_state == 0:
            self._rng_state = UInt64(0x9E3779B97F4A7C15)
        self._io_poll_fn = _noop_heartbeat_io_poll
        self._io_poll_ctx = None

    def __init__(
        out self,
        slot: MutPointer[ComputeWorkerSlot, MutUnsafeUntrackedOrigin],
        all_slots: MutPointer[ComputeWorkerSlot, MutUnsafeUntrackedOrigin],
        num_workers: Int,
        global_idle_workers: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin],
        worker_id: UInt16 = 0,
    ):
        """Constructs a deque-backed `ComputeCtx` over a contiguous `ComputeWorkerSlot` pool.
        """
        self.heartbeat = Pointer(to=slot[].heartbeat).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.steal_slot = Pointer(to=slot[].steal_slot).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.global_idle_workers = Optional(global_idle_workers)
        self._depth_to_fast = COMPUTE_PUBLISH_DEPTH if num_workers > 1 else 0
        self.worker_slot = Optional(slot)
        self.all_slots = Optional(all_slots)
        self.peer_slots = None
        self.num_workers = num_workers if num_workers > 0 else 1
        self.oldest_frame = None
        self.youngest_frame = None
        self.worker_id = worker_id
        self._promoted_count = 0
        self._stolen_count = 0
        self._rng_state = (UInt64(worker_id) + UInt64(1)) * UInt64(
            0x9E3779B97F4A7C15
        ) ^ UInt64(0xBF58476D1CE4E5B9)
        if self._rng_state == 0:
            self._rng_state = UInt64(0x9E3779B97F4A7C15)
        self._io_poll_fn = _noop_heartbeat_io_poll
        self._io_poll_ctx = None

    def __init__(
        out self,
        slot: MutPointer[ComputeWorkerSlot, MutUnsafeUntrackedOrigin],
        peer_slots: MutPointer[
            MutPointer[ComputeWorkerSlot, MutUnsafeUntrackedOrigin],
            MutUnsafeUntrackedOrigin,
        ],
        num_peers: Int,
        global_idle_workers: Optional[
            MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin]
        ],
        worker_id: UInt16 = 0,
    ):
        """Constructs a deque-backed `ComputeCtx` wired to `CoreShard` peer slots.
        """
        self.heartbeat = Pointer(to=slot[].heartbeat).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.steal_slot = Pointer(to=slot[].steal_slot).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.global_idle_workers = global_idle_workers
        self._depth_to_fast = COMPUTE_PUBLISH_DEPTH if num_peers > 0 else 0
        self.worker_slot = Optional(slot)
        self.all_slots = None
        self.peer_slots = Optional(peer_slots)
        self.num_workers = num_peers
        self.oldest_frame = None
        self.youngest_frame = None
        self.worker_id = worker_id
        self._promoted_count = 0
        self._stolen_count = 0
        self._rng_state = (UInt64(worker_id) + UInt64(1)) * UInt64(
            0x9E3779B97F4A7C15
        ) ^ UInt64(0xBF58476D1CE4E5B9)
        if self._rng_state == 0:
            self._rng_state = UInt64(0x9E3779B97F4A7C15)
        self._io_poll_fn = _noop_heartbeat_io_poll
        self._io_poll_ctx = None

    @inline(.always)
    def promoted_count(self) -> Int:
        return self._promoted_count

    @inline(.always)
    def stolen_count(self) -> Int:
        return self._stolen_count

    @inline(.always)
    def _next_rand(mut self) -> UInt64:
        var x = self._rng_state
        x ^= x << 13
        x ^= x >> 7
        x ^= x << 17
        self._rng_state = x
        return x

    @inline(.always)
    def next_steal_start(mut self, n: Int) -> Int:
        """Returns a shard-local `xorshift64`-randomized start index in `[0, n)`.
        """
        if n <= 1:
            return 0
        return Int(self._next_rand() % UInt64(n))

    @inline(.always)
    def set_io_poll_hook(
        mut self,
        poll_fn: HeartbeatIoPollFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        """Registers an opt-in heartbeat-boundary I/O `harvest_completions` callback (`10.7`).
        """
        self._io_poll_fn = poll_fn
        self._io_poll_ctx = Optional(ctx)

    @inline(.always)
    def clear_io_poll_hook(mut self):
        self._io_poll_fn = _noop_heartbeat_io_poll
        self._io_poll_ctx = None

    @inline(.always)
    def has_io_poll_hook(self) -> Bool:
        return Bool(self._io_poll_ctx)

    @inline(.always)
    def _maybe_poll_io_on_heartbeat(mut self):
        if case .some(ctx) = self._io_poll_ctx:
            _ = self._io_poll_fn(ctx)

    @inline(.always)
    def poll_io_on_heartbeat(mut self) -> Int:
        """Polls the opt-in I/O hook if a heartbeat tick fired; `0 ns` when unset.
        """
        if self.heartbeat[].load[ordering=Ordering.relaxed]() != UInt8(0):
            self.heartbeat[].store[ordering=Ordering.relaxed](UInt8(0))
            if case .some(ctx) = self._io_poll_ctx:
                return self._io_poll_fn(ctx)
        return 0

    @inline(.always)
    def _should_publish(self) -> Bool:
        """Fast-path guard: returns `False` (0B frameless) on unpromoted deep leaves.
        """
        if self._depth_to_fast > 0:
            return True
        if self.heartbeat[].load[ordering=Ordering.relaxed]() != UInt8(0):
            return True
        if case .some(gi) = self.global_idle_workers:
            if gi[].load[ordering=Ordering.relaxed]() > 0:
                if Bool(self.worker_slot):
                    return True
                if self.steal_slot[].load[ordering=Ordering.relaxed]() == UInt(
                    0
                ):
                    return True
        return False

    @inline(.always)
    def _push_frame(
        mut self, frame: MutPointer[ForkFrame, MutUnsafeUntrackedOrigin]
    ):
        var prev_opt = self.youngest_frame
        frame[].prev = prev_opt
        frame[].next = None
        if case .some(y) = prev_opt:
            y[].next = Optional(frame)
        if not self.oldest_frame:
            self.oldest_frame = Optional(frame)
        self.youngest_frame = Optional(frame)

    @inline(.always)
    def _pop_frame(
        mut self, frame: MutPointer[ForkFrame, MutUnsafeUntrackedOrigin]
    ):
        var prev_opt = frame[].prev
        var next_opt = frame[].next
        if case .some(p) = prev_opt:
            p[].next = next_opt
        if case .some(n) = next_opt:
            n[].prev = prev_opt
        if case .some(y) = self.youngest_frame:
            if UInt(Int(y)) == UInt(Int(frame)):
                self.youngest_frame = prev_opt
        if case .some(o) = self.oldest_frame:
            if UInt(Int(o)) == UInt(Int(frame)):
                self.oldest_frame = next_opt
        frame[].prev = None
        frame[].next = None

    @inline(.never)
    def _promote_oldest(mut self):
        self.heartbeat[].store[ordering=Ordering.relaxed](UInt8(0))
        self._maybe_poll_io_on_heartbeat()
        if case .some(oldest) = self.oldest_frame:
            if (
                oldest[].state.load[ordering=Ordering.relaxed]() == FRAME_LOCAL
                and self.steal_slot[].load[ordering=Ordering.relaxed]() == 0
            ):
                oldest[].state.store[ordering=Ordering.release](FRAME_PROMOTED)
                self.steal_slot[].store[ordering=Ordering.release](
                    UInt(Int(oldest))
                )
                self._promoted_count += 1
                self.oldest_frame = oldest[].next

    def try_steal_from_slot(
        mut self,
        peer: MutPointer[ComputeWorkerSlot, MutUnsafeUntrackedOrigin],
        adjust_idle: Bool = True,
    ) -> Bool:
        """Steals the oldest `ForkFrame` (FIFO at `q_head`) from `peer`'s 32-slot deque.
        """
        var addr = peer[].try_steal_head()
        if addr == UInt(0):
            return False
        if adjust_idle:
            if case .some(gi) = self.global_idle_workers:
                _ = gi[].fetch_sub[ordering=Ordering.relaxed](1)
        self._stolen_count += 1
        var frame = MutPointer[ForkFrame, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(addr)
        )
        var wfn = frame[].work_fn
        var wctx_opt = frame[].work_ctx
        var saved_dtf = self._depth_to_fast
        self._depth_to_fast = COMPUTE_PUBLISH_DEPTH if (
            (Bool(self.all_slots) and self.num_workers > 1)
            or (Bool(self.peer_slots) and self.num_workers > 0)
        ) else 0
        if case .some(wctx) = wctx_opt:
            wfn(wctx, self)
        self._depth_to_fast = saved_dtf
        frame[].done.store[ordering=Ordering.release](UInt8(1))
        if adjust_idle:
            if case .some(gi) = self.global_idle_workers:
                _ = gi[].fetch_add[ordering=Ordering.relaxed](1)
        return True

    def try_steal_any(mut self, adjust_idle: Bool = True) -> Bool:
        """Attempts to steal an oldest-first `ForkFrame` from any worker in the pool.
        """
        var n = self.num_workers
        if n <= 0:
            return False
        var start = self.next_steal_start(n)
        if n > 1 and Bool(self.all_slots) and start == Int(self.worker_id):
            start = (start + 1) % n
        var all_opt = self.all_slots
        if case .some(base) = all_opt:
            for off in range(n):
                var idx = (start + off) % n
                if self.try_steal_from_slot(
                    base.unsafe_offset(idx), adjust_idle
                ):
                    return True
            return False
        var peers_opt = self.peer_slots
        if case .some(peers) = peers_opt:
            for off in range(n):
                var idx = (start + off) % n
                if self.try_steal_from_slot(
                    peers[unsafe_offset=idx], adjust_idle
                ):
                    return True
            return False
        return False

    def try_steal_from(
        mut self,
        peer_steal_slot: MutPointer[Atomic[UInt], MutUnsafeUntrackedOrigin],
    ) -> Bool:
        """Legacy 1-slot steal from `peer_steal_slot` (backward-compatible)."""
        var addr = peer_steal_slot[].load[ordering=Ordering.acquire]()
        if addr <= _STEAL_SLOT_CLAIMED:
            return False
        if not peer_steal_slot[].compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](addr, _STEAL_SLOT_CLAIMED):
            return False

        var frame = MutPointer[ForkFrame, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(addr)
        )
        var expected = FRAME_PROMOTED
        var claimed = frame[].state.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.acquire,
        ](expected, FRAME_STOLEN)
        if claimed:
            if case .some(gi) = self.global_idle_workers:
                _ = gi[].fetch_sub[ordering=Ordering.relaxed](1)
            self._stolen_count += 1
            var wfn = frame[].work_fn
            var wctx_opt = frame[].work_ctx
            peer_steal_slot[].store[ordering=Ordering.release](UInt(0))
            if case .some(wctx) = wctx_opt:
                wfn(wctx, self)
            frame[].done.store[ordering=Ordering.release](UInt8(1))
            if case .some(gi) = self.global_idle_workers:
                _ = gi[].fetch_add[ordering=Ordering.relaxed](1)
            return True

        peer_steal_slot[].store[ordering=Ordering.release](UInt(0))
        return False

    def _drain_promoted_on_unwind(
        mut self, frame: MutPointer[ForkFrame, MutUnsafeUntrackedOrigin]
    ):
        """Reclaims promoted `frame` (legacy 1-slot) or waits until thief sets `frame.done == 1`.
        """
        var addr = UInt(Int(frame))
        if self.steal_slot[].compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](addr, UInt(0)):
            var expected = FRAME_PROMOTED
            if frame[].state.compare_exchange[
                success_ordering=Ordering.acquire_release,
                failure_ordering=Ordering.acquire,
            ](expected, FRAME_COMPLETED_LOCAL):
                return

        while frame[].done.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()

    # ===-------------------------------------------------------------------===#
    # 1. Raising `join`
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def join[
        L: Movable & Deinitable,
        R: Movable & Deinitable,
        LeftFn: def(mut ComputeCtx) raises -> L,
        RightFn: def(mut ComputeCtx) raises -> R,
    ](mut self, left: LeftFn, right: RightFn) raises -> Tuple[L, R]:
        """Executes `left` and `right` with zero-atomic unpromoted fast path and safe unwind drain.
        """
        if likely(not self._should_publish()):
            var lval = left(self)
            var rval = right(self)
            return (lval^, rval^)
        return self._join_promoted[L, R, LeftFn, RightFn](left, right)

    @inline(.never)
    def _join_promoted[
        L: Movable & Deinitable,
        R: Movable & Deinitable,
        LeftFn: def(mut ComputeCtx) raises -> L,
        RightFn: def(mut ComputeCtx) raises -> R,
    ](mut self, left: LeftFn, right: RightFn) raises -> Tuple[L, R]:
        """Cold promoted path for `join` supporting both 32-slot deque and legacy 1-slot modes.
        """
        var rbox = _RightResultBox[R](
            Pointer(to=right)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var frame = ForkFrame(
            _run_right_thunk[R, RightFn],
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        var frame_ptr = Pointer(to=frame).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        var slot_opt = self.worker_slot
        if case .some(slot) = slot_opt:
            if self.heartbeat[].load[ordering=Ordering.relaxed]() != UInt8(0):
                self.heartbeat[].store[ordering=Ordering.relaxed](UInt8(0))
                self._maybe_poll_io_on_heartbeat()
            var faddr = UInt(Int(frame_ptr))
            if not slot[].push_tail(faddr):
                var saved_full = self._depth_to_fast
                self._depth_to_fast = 0
                try:
                    var lval = left(self)
                    var rval = right(self)
                    self._depth_to_fast = saved_full
                    return (lval^, rval^)
                except e:
                    self._depth_to_fast = saved_full
                    raise e^
            self._promoted_count += 1
            var saved_dtf = self._depth_to_fast
            if self._depth_to_fast > 0:
                self._depth_to_fast -= 1

            var lval: L
            try:
                lval = left(self)
            except left_err:
                self._depth_to_fast = saved_dtf
                if not slot[].try_pop_tail(faddr):
                    while frame.done.load[ordering=Ordering.acquire]() == 0:
                        cpu_relax()
                _pin_keep_alive(
                    Pointer(to=right)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                raise left_err^

            if slot[].try_pop_tail(faddr):
                try:
                    var rval = right(self)
                    self._depth_to_fast = saved_dtf
                    _pin_keep_alive(
                        Pointer(to=frame)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    _pin_keep_alive(
                        Pointer(to=rbox)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    return (lval^, rval^)
                except r_err:
                    self._depth_to_fast = saved_dtf
                    raise r_err^

            self._depth_to_fast = saved_dtf
            while frame.done.load[ordering=Ordering.acquire]() == 0:
                if not self.try_steal_any(adjust_idle=False):
                    cpu_relax()

            if rbox.has_error:
                rbox.has_error = False
                var rerr = rbox.err.unsafe_ptr().unsafe_take_pointee()
                _pin_keep_alive(
                    Pointer(to=right)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                raise rerr^

            rbox.has_result = False
            var rval = rbox.result.unsafe_ptr().unsafe_take_pointee()
            _pin_keep_alive(
                Pointer(to=right)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return (lval^, rval^)

        # Legacy 1-slot path
        self._push_frame(frame_ptr)
        self._promote_oldest()

        var lval: L
        try:
            lval = left(self)
        except left_err:
            self._pop_frame(frame_ptr)
            if frame.state.load[ordering=Ordering.relaxed]() != FRAME_LOCAL:
                self._drain_promoted_on_unwind(frame_ptr)
            _pin_keep_alive(
                Pointer(to=right)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            raise left_err^

        self._pop_frame(frame_ptr)

        if frame.state.load[ordering=Ordering.relaxed]() == FRAME_LOCAL:
            var rval = right(self)
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return (lval^, rval^)

        var addr = UInt(Int(frame_ptr))
        if self.steal_slot[].compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](addr, UInt(0)):
            var expected = FRAME_PROMOTED
            if frame.state.compare_exchange[
                success_ordering=Ordering.acquire_release,
                failure_ordering=Ordering.acquire,
            ](expected, FRAME_COMPLETED_LOCAL):
                var rval = right(self)
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                return (lval^, rval^)

        while frame.done.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()

        if rbox.has_error:
            rbox.has_error = False
            var rerr = rbox.err.unsafe_ptr().unsafe_take_pointee()
            _pin_keep_alive(
                Pointer(to=right)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            raise rerr^

        rbox.has_result = False
        var rval = rbox.result.unsafe_ptr().unsafe_take_pointee()
        _pin_keep_alive(
            Pointer(to=right)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=frame)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        return (lval^, rval^)

    # ===-------------------------------------------------------------------===#
    # 2. Frameless Non-Raising `join_pure`
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def join_pure[
        L: Movable & Deinitable,
        R: Movable & Deinitable,
        LeftFn: def(mut ComputeCtx) -> L,
        RightFn: def(mut ComputeCtx) -> R,
    ](mut self, left: LeftFn, right: RightFn) -> Tuple[L, R]:
        """Non-raising fork-join with a 0B frameless unpromoted fast path (`~1.4 ns/op`).
        """
        if likely(not self._should_publish()):
            var lval = left(self)
            var rval = right(self)
            return (lval^, rval^)
        return self._join_pure_promoted[L, R, LeftFn, RightFn](left, right)

    @inline(.never)
    def _join_pure_promoted[
        L: Movable & Deinitable,
        R: Movable & Deinitable,
        LeftFn: def(mut ComputeCtx) -> L,
        RightFn: def(mut ComputeCtx) -> R,
    ](mut self, left: LeftFn, right: RightFn) -> Tuple[L, R]:
        var rbox = _PureRightBox[R](
            Pointer(to=right)
            .unsafe_bitcast[NoneType]()
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var frame = ForkFrame(
            _run_right_pure_thunk[R, RightFn],
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        var frame_ptr = Pointer(to=frame).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        var slot_opt = self.worker_slot
        if case .some(slot) = slot_opt:
            if self.heartbeat[].load[ordering=Ordering.relaxed]() != UInt8(0):
                self.heartbeat[].store[ordering=Ordering.relaxed](UInt8(0))
                self._maybe_poll_io_on_heartbeat()
            var faddr = UInt(Int(frame_ptr))
            if not slot[].push_tail(faddr):
                var saved_full = self._depth_to_fast
                self._depth_to_fast = 0
                var lval = left(self)
                var rval = right(self)
                self._depth_to_fast = saved_full
                return (lval^, rval^)
            self._promoted_count += 1
            var saved_dtf = self._depth_to_fast
            if self._depth_to_fast > 0:
                self._depth_to_fast -= 1

            var lval = left(self)
            if slot[].try_pop_tail(faddr):
                var rval = right(self)
                self._depth_to_fast = saved_dtf
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                return (lval^, rval^)

            self._depth_to_fast = saved_dtf
            while frame.done.load[ordering=Ordering.acquire]() == 0:
                if not self.try_steal_any(adjust_idle=False):
                    cpu_relax()

            rbox.has_result = False
            var rval = rbox.result.unsafe_ptr().unsafe_take_pointee()
            _pin_keep_alive(
                Pointer(to=right)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return (lval^, rval^)

        # Legacy 1-slot path
        self._push_frame(frame_ptr)
        self._promote_oldest()
        var lval = left(self)
        self._pop_frame(frame_ptr)
        if frame.state.load[ordering=Ordering.relaxed]() == FRAME_LOCAL:
            var rval = right(self)
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return (lval^, rval^)

        var addr = UInt(Int(frame_ptr))
        if self.steal_slot[].compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](addr, UInt(0)):
            var expected = FRAME_PROMOTED
            if frame.state.compare_exchange[
                success_ordering=Ordering.acquire_release,
                failure_ordering=Ordering.acquire,
            ](expected, FRAME_COMPLETED_LOCAL):
                var rval = right(self)
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                return (lval^, rval^)

        while frame.done.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()
        rbox.has_result = False
        var rval = rbox.result.unsafe_ptr().unsafe_take_pointee()
        _pin_keep_alive(
            Pointer(to=right)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=frame)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        return (lval^, rval^)

    # ===-------------------------------------------------------------------===#
    # 3. Runtime-Recursive `join_recurse` (Breaks Parametric Closure Cycle!)
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def join_recurse[
        Arg: Copyable & Deinitable,
        R: Movable & Deinitable,
    ](
        mut self,
        func: def(mut ComputeCtx, Arg) thin -> R,
        arg_l: Arg,
        arg_r: Arg,
    ) -> Tuple[R, R]:
        """Runtime-recursive fork-join requiring ZERO comptime `[depth: Int]` hacks.

        Passing `func` as a runtime thin function breaks Mojo's parametric closure
        elaboration cycle while `@inline(.always)` lets LLVM `-O2` constant-propagate
        `func` into a direct `bl` call (zero indirect `blr`).
        """
        if likely(not self._should_publish()):
            var lv = func(self, arg_l)
            var rv = func(self, arg_r)
            return (lv^, rv^)
        return self._join_recurse_promoted(func, arg_l, arg_r)

    @inline(.never)
    def _join_recurse_promoted[
        Arg: Copyable & Deinitable,
        R: Movable & Deinitable,
    ](
        mut self,
        func: def(mut ComputeCtx, Arg) thin -> R,
        arg_l: Arg,
        arg_r: Arg,
    ) -> Tuple[R, R]:
        var rbox = _RecBox[Arg, R](func, arg_r.copy())
        var frame = ForkFrame(
            _rec_thunk[Arg, R],
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        var fp = Pointer(to=frame).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        var slot_opt = self.worker_slot
        if case .some(slot) = slot_opt:
            if self.heartbeat[].load[ordering=Ordering.relaxed]() != UInt8(0):
                self.heartbeat[].store[ordering=Ordering.relaxed](UInt8(0))
                self._maybe_poll_io_on_heartbeat()
            var faddr = UInt(Int(fp))
            if not slot[].push_tail(faddr):
                var saved_full = self._depth_to_fast
                self._depth_to_fast = 0
                var lv = func(self, arg_l)
                var rv = func(self, arg_r)
                self._depth_to_fast = saved_full
                return (lv^, rv^)
            self._promoted_count += 1
            var saved_dtf = self._depth_to_fast
            if self._depth_to_fast > 0:
                self._depth_to_fast -= 1

            var lv = func(self, arg_l)
            if slot[].try_pop_tail(faddr):
                var rv = func(self, arg_r)
                self._depth_to_fast = saved_dtf
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                return (lv^, rv^)

            self._depth_to_fast = saved_dtf
            while frame.done.load[ordering=Ordering.acquire]() == 0:
                if not self.try_steal_any(adjust_idle=False):
                    cpu_relax()

            rbox.has_res = False
            var rv = rbox.res.unsafe_ptr().unsafe_take_pointee()
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return (lv^, rv^)

        # Legacy 1-slot path
        self._push_frame(fp)
        self._promote_oldest()
        var lv = func(self, arg_l)
        self._pop_frame(fp)
        if frame.state.load[ordering=Ordering.relaxed]() == FRAME_LOCAL:
            var rv = func(self, arg_r)
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return (lv^, rv^)

        var addr = UInt(Int(fp))
        if self.steal_slot[].compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](addr, UInt(0)):
            var expected = FRAME_PROMOTED
            if frame.state.compare_exchange[
                success_ordering=Ordering.acquire_release,
                failure_ordering=Ordering.acquire,
            ](expected, FRAME_COMPLETED_LOCAL):
                var rv = func(self, arg_r)
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                return (lv^, rv^)

        while frame.done.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()
        rbox.has_res = False
        var rv = rbox.res.unsafe_ptr().unsafe_take_pointee()
        _pin_keep_alive(
            Pointer(to=frame)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        return (lv^, rv^)

    @inline(.always)
    def join_recurse_raises[
        Arg: Copyable & Deinitable,
        R: Movable & Deinitable,
    ](
        mut self,
        func: def(mut ComputeCtx, Arg) raises thin -> R,
        arg_l: Arg,
        arg_r: Arg,
    ) raises -> Tuple[R, R]:
        """Raising variant of `join_recurse` with full unwind drain safety."""
        if likely(not self._should_publish()):
            var lv = func(self, arg_l)
            var rv = func(self, arg_r)
            return (lv^, rv^)
        return self._join_recurse_raises_promoted(func, arg_l, arg_r)

    @inline(.never)
    def _join_recurse_raises_promoted[
        Arg: Copyable & Deinitable,
        R: Movable & Deinitable,
    ](
        mut self,
        func: def(mut ComputeCtx, Arg) raises thin -> R,
        arg_l: Arg,
        arg_r: Arg,
    ) raises -> Tuple[R, R]:
        var rbox = _RecRaisesBox[Arg, R](func, arg_r.copy())
        var frame = ForkFrame(
            _rec_raises_thunk[Arg, R],
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        var fp = Pointer(to=frame).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        var slot_opt = self.worker_slot
        if case .some(slot) = slot_opt:
            if self.heartbeat[].load[ordering=Ordering.relaxed]() != UInt8(0):
                self.heartbeat[].store[ordering=Ordering.relaxed](UInt8(0))
                self._maybe_poll_io_on_heartbeat()
            var faddr = UInt(Int(fp))
            if not slot[].push_tail(faddr):
                var saved_full = self._depth_to_fast
                self._depth_to_fast = 0
                try:
                    var lv = func(self, arg_l)
                    var rv = func(self, arg_r)
                    self._depth_to_fast = saved_full
                    return (lv^, rv^)
                except e:
                    self._depth_to_fast = saved_full
                    raise e^
            self._promoted_count += 1
            var saved_dtf = self._depth_to_fast
            if self._depth_to_fast > 0:
                self._depth_to_fast -= 1

            var lv: R
            try:
                lv = func(self, arg_l)
            except left_err:
                self._depth_to_fast = saved_dtf
                if not slot[].try_pop_tail(faddr):
                    while frame.done.load[ordering=Ordering.acquire]() == 0:
                        cpu_relax()
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                raise left_err^

            if slot[].try_pop_tail(faddr):
                try:
                    var rv = func(self, arg_r)
                    self._depth_to_fast = saved_dtf
                    _pin_keep_alive(
                        Pointer(to=frame)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    _pin_keep_alive(
                        Pointer(to=rbox)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    return (lv^, rv^)
                except r_err:
                    self._depth_to_fast = saved_dtf
                    raise r_err^

            self._depth_to_fast = saved_dtf
            while frame.done.load[ordering=Ordering.acquire]() == 0:
                if not self.try_steal_any(adjust_idle=False):
                    cpu_relax()

            if rbox.has_error:
                rbox.has_error = False
                var rerr = rbox.err.unsafe_ptr().unsafe_take_pointee()
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                raise rerr^

            rbox.has_res = False
            var rv = rbox.res.unsafe_ptr().unsafe_take_pointee()
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return (lv^, rv^)

        # Legacy 1-slot path
        self._push_frame(fp)
        self._promote_oldest()
        var lv: R
        try:
            lv = func(self, arg_l)
        except left_err:
            self._pop_frame(fp)
            if frame.state.load[ordering=Ordering.relaxed]() != FRAME_LOCAL:
                self._drain_promoted_on_unwind(fp)
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            raise left_err^

        self._pop_frame(fp)
        if frame.state.load[ordering=Ordering.relaxed]() == FRAME_LOCAL:
            var rv = func(self, arg_r)
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            return (lv^, rv^)

        var addr = UInt(Int(fp))
        if self.steal_slot[].compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](addr, UInt(0)):
            var expected = FRAME_PROMOTED
            if frame.state.compare_exchange[
                success_ordering=Ordering.acquire_release,
                failure_ordering=Ordering.acquire,
            ](expected, FRAME_COMPLETED_LOCAL):
                var rv = func(self, arg_r)
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                )
                return (lv^, rv^)

        while frame.done.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()
        if rbox.has_error:
            rbox.has_error = False
            var rerr = rbox.err.unsafe_ptr().unsafe_take_pointee()
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            raise rerr^
        rbox.has_res = False
        var rv = rbox.res.unsafe_ptr().unsafe_take_pointee()
        _pin_keep_alive(
            Pointer(to=frame)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        return (lv^, rv^)

    @inline(.always)
    def parallel_for[
        BodyFn: def(mut ComputeCtx, Int, Int) -> None
    ](mut self, start: Int, end: Int, min_chunk: Int, body: BodyFn):
        """Convenience method forwarding to `parallel_for_pure(self, ...)`."""
        parallel_for_pure(self, start, end, min_chunk, body)

    @inline(.always)
    def parallel_for[
        BodyFn: def(mut ComputeCtx, Int, Int) raises -> None
    ](mut self, start: Int, end: Int, min_chunk: Int, body: BodyFn) raises:
        """Convenience method forwarding to `parallel_for_chunks(self, ...)`."""
        parallel_for_chunks(self, start, end, min_chunk, body)

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        mut self,
        start: Int,
        end: Int,
        min_chunk: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
    ) -> T:
        """Convenience method forwarding to `parallel_reduce(self, ...)`."""
        return parallel_reduce(
            self, start, end, min_chunk, identity, map_chunk, combine
        )

    @inline(.always)
    def parallel_reduce[
        T: Copyable & Deinitable,
        MapFn: def(Int, Int) -> T,
        CombFn: def(T, T) -> T,
    ](
        mut self,
        start: Int,
        end: Int,
        identity: T,
        map_chunk: MapFn,
        combine: CombFn,
        min_chunk: Int = 1,
    ) -> T:
        """Convenience `parallel_reduce` overload with defaulted `min_chunk`."""
        return parallel_reduce(
            self, start, end, min_chunk, identity, map_chunk, combine
        )


# ===-----------------------------------------------------------------------===#
# Free-Function Fork-Join & Span Utilities
# ===-----------------------------------------------------------------------===#


@inline(.always)
def join[
    L: Movable & Deinitable,
    R: Movable & Deinitable,
    LeftFn: def(mut ComputeCtx) raises -> L,
    RightFn: def(mut ComputeCtx) raises -> R,
](mut ctx: ComputeCtx, left: LeftFn, right: RightFn) raises -> Tuple[L, R]:
    """Free-function wrapper for `ctx.join(left, right)`."""
    return ctx.join(left, right)


@inline(.always)
def join_pure[
    L: Movable & Deinitable,
    R: Movable & Deinitable,
    LeftFn: def(mut ComputeCtx) -> L,
    RightFn: def(mut ComputeCtx) -> R,
](mut ctx: ComputeCtx, left: LeftFn, right: RightFn) -> Tuple[L, R]:
    """Free-function wrapper for frameless non-raising `ctx.join_pure(left, right)`.
    """
    return ctx.join_pure(left, right)


@inline(.always)
def join_recurse[
    Arg: Copyable & Deinitable,
    R: Movable & Deinitable,
](
    mut ctx: ComputeCtx,
    func: def(mut ComputeCtx, Arg) thin -> R,
    arg_l: Arg,
    arg_r: Arg,
) -> Tuple[R, R]:
    """Free-function wrapper for runtime-recursive `ctx.join_recurse(func, arg_l, arg_r)`.
    """
    return ctx.join_recurse(func, arg_l, arg_r)


@inline(.always)
def join_recurse_raises[
    Arg: Copyable & Deinitable,
    R: Movable & Deinitable,
](
    mut ctx: ComputeCtx,
    func: def(mut ComputeCtx, Arg) thin raises -> R,
    arg_l: Arg,
    arg_r: Arg,
) raises -> Tuple[R, R]:
    """Free-function wrapper for raising `ctx.join_recurse_raises(func, arg_l, arg_r)`.
    """
    return ctx.join_recurse_raises(func, arg_l, arg_r)


struct DisjointSpan[T: AnyType](ImplicitlyCopyable, Sized):
    """Zero-cost mutable slice handle for fork-join divide-and-conquer (`join_recurse`).

    Encapsulates the mutable origin boundary once at construction from a
    `Span[mut=True, T, _]` and enforces non-overlapping splits via clamped
    `split_disjoint(left_len, right_start)` / `split_at(mid)`, eliminating
    `MutUnsafeUntrackedOrigin` and `.unsafe_origin_cast` from user parallel code
    with identical `-O3` machine code.
    """

    var _span: Span[Self.T, MutUnsafeUntrackedOrigin]

    @inline(.always)
    def __init__(out self, span: Span[mut=True, Self.T, _]):
        self._span = Span[Self.T, MutUnsafeUntrackedOrigin](
            unsafe_ptr=span.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            length=len(span),
        )

    @staticmethod
    @inline(.always)
    def _from_raw(
        ptr: MutPointer[Self.T, MutUnsafeUntrackedOrigin], length: Int
    ) -> Self:
        return Self(
            Span[Self.T, MutUnsafeUntrackedOrigin](
                unsafe_ptr=ptr, length=length
            )
        )

    @inline(.always)
    def __len__(self) -> Int:
        return len(self._span)

    @inline(.always)
    def is_empty(self) -> Bool:
        return len(self._span) == 0

    @inline(.always)
    def __getitem__(self, idx: Int) -> ref[MutUnsafeUntrackedOrigin] Self.T:
        return self._span[idx]

    @inline(.always)
    def unsafe_ptr(self) -> MutPointer[Self.T, MutUnsafeUntrackedOrigin]:
        return self._span.unsafe_ptr()

    @inline(.always)
    def slice(self, start: Int, end: Int) -> Self:
        """Returns a clamped sub-slice `[lo, hi)` of this `DisjointSpan`."""
        var n = len(self._span)
        var lo = start if start >= 0 else 0
        if lo > n:
            lo = n
        var hi = end if end >= lo else lo
        if hi > n:
            hi = n
        return Self._from_raw(
            self._span.unsafe_ptr().unsafe_offset(lo), hi - lo
        )

    @inline(.always)
    def split_disjoint(
        self, left_len: Int, right_start: Int
    ) -> Tuple[Self, Self]:
        """Splits into clamped non-overlapping `[0, l_len)` and `[r_start, n)`.
        """
        var base = self._span.unsafe_ptr()
        var n = len(self._span)
        var l_len = left_len if left_len >= 0 else 0
        if l_len > n:
            l_len = n
        var r_start = right_start if right_start >= l_len else l_len
        if r_start > n:
            r_start = n
        return (
            Self._from_raw(base, l_len),
            Self._from_raw(base.unsafe_offset(r_start), n - r_start),
        )

    @inline(.always)
    def split_at(self, mid: Int) -> Tuple[Self, Self]:
        """Splits into clamped non-overlapping `[0, mid)` and `[mid, n)`."""
        return self.split_disjoint(mid, mid)


@inline(.always)
def split_disjoint_mut[
    T: AnyType, origin: MutOrigin
](data: Span[T, origin], left_len: Int, right_start: Int) -> Tuple[
    Span[T, MutUnsafeUntrackedOrigin], Span[T, MutUnsafeUntrackedOrigin]
]:
    """Splits a mutable `Span` into two clamped non-overlapping mutable spans.

    Returned spans satisfy `[0, clamped_left_len)` and `[clamped_right_start, len(data))`
    with `clamped_left_len <= clamped_right_start`, enabling disjoint parallel mutation
    inside `join_recurse` / `join_pure` without violating Mojo exclusivity.
    """
    var base = data.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var n = len(data)
    var l_len = left_len if left_len >= 0 else 0
    if l_len > n:
        l_len = n
    var r_start = right_start if right_start >= l_len else l_len
    if r_start > n:
        r_start = n
    return (
        Span[T, MutUnsafeUntrackedOrigin](unsafe_ptr=base, length=l_len),
        Span[T, MutUnsafeUntrackedOrigin](
            unsafe_ptr=base.unsafe_offset(r_start), length=n - r_start
        ),
    )


# ===-----------------------------------------------------------------------===#
# Parallel Range Loops & Map-Reduce
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _PforRange(Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int
    var min_chunk: Int
    var body_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]


def _pfor_raises_step[
    BodyFn: def(mut ComputeCtx, Int, Int) raises -> None
](mut ctx: ComputeCtx, r: _PforRange) raises -> Int:
    if r.hi - r.lo <= r.min_chunk:
        r.body_ptr.unsafe_bitcast[BodyFn]()[](ctx, r.lo, r.hi)
        return 0
    var mid = r.lo + (r.hi - r.lo) // 2
    _ = ctx.join_recurse_raises(
        _pfor_raises_step[BodyFn],
        _PforRange(r.lo, mid, r.min_chunk, r.body_ptr),
        _PforRange(mid, r.hi, r.min_chunk, r.body_ptr),
    )
    return 0


def parallel_for_chunks[
    BodyFn: def(mut ComputeCtx, Int, Int) raises -> None
](
    mut ctx: ComputeCtx,
    start: Int,
    end: Int,
    min_chunk: Int,
    body: BodyFn,
) raises:
    """Heartbeat/deque-scheduled parallel chunked range loop over `[start, end)` (raising).
    """
    if end <= start:
        return
    var eff_min = min_chunk if min_chunk > 0 else 1
    var body_ptr = (
        Pointer(to=body)
        .unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=body)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    try:
        _ = _pfor_raises_step[BodyFn](
            ctx, _PforRange(start, end, eff_min, body_ptr)
        )
    except e:
        _pin_keep_alive(
            Pointer(to=body)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        raise e^
    _pin_keep_alive(
        Pointer(to=body)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )


def _pfor_pure_step[
    BodyFn: def(mut ComputeCtx, Int, Int) -> None
](mut ctx: ComputeCtx, r: _PforRange) -> Int:
    if r.hi - r.lo <= r.min_chunk:
        r.body_ptr.unsafe_bitcast[BodyFn]()[](ctx, r.lo, r.hi)
        return 0
    var mid = r.lo + (r.hi - r.lo) // 2
    _ = ctx.join_recurse(
        _pfor_pure_step[BodyFn],
        _PforRange(r.lo, mid, r.min_chunk, r.body_ptr),
        _PforRange(mid, r.hi, r.min_chunk, r.body_ptr),
    )
    return 0


def parallel_for_pure[
    BodyFn: def(mut ComputeCtx, Int, Int) -> None
](mut ctx: ComputeCtx, start: Int, end: Int, min_chunk: Int, body: BodyFn,):
    """Non-raising parallel chunked range loop over `[start, end)`."""
    if end <= start:
        return
    var eff_min = min_chunk if min_chunk > 0 else 1
    var body_ptr = (
        Pointer(to=body)
        .unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=body)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _ = _pfor_pure_step[BodyFn](ctx, _PforRange(start, end, eff_min, body_ptr))
    _pin_keep_alive(
        Pointer(to=body)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )


@fieldwise_init
struct _ReduceRange(Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int
    var min_chunk: Int
    var map_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var comb_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]


def _reduce_step[
    T: Copyable & Deinitable,
    MapFn: def(Int, Int) -> T,
    CombFn: def(T, T) -> T,
](mut ctx: ComputeCtx, r: _ReduceRange) -> T:
    if r.hi - r.lo <= r.min_chunk:
        return r.map_ptr.unsafe_bitcast[MapFn]()[](r.lo, r.hi)
    var mid = r.lo + (r.hi - r.lo) // 2
    var pair = ctx.join_recurse(
        _reduce_step[T, MapFn, CombFn],
        _ReduceRange(r.lo, mid, r.min_chunk, r.map_ptr, r.comb_ptr),
        _ReduceRange(mid, r.hi, r.min_chunk, r.map_ptr, r.comb_ptr),
    )
    return r.comb_ptr.unsafe_bitcast[CombFn]()[](pair[0], pair[1])


def parallel_reduce[
    T: Copyable & Deinitable,
    MapFn: def(Int, Int) -> T,
    CombFn: def(T, T) -> T,
](
    mut ctx: ComputeCtx,
    start: Int,
    end: Int,
    min_chunk: Int,
    identity: T,
    map_chunk: MapFn,
    combine: CombFn,
) -> T:
    """Non-raising parallel map-reduce over `[start, end)` using `join_recurse`.
    """
    if end <= start:
        return identity.copy()
    var eff_min = min_chunk if min_chunk > 0 else 1
    var mp = (
        Pointer(to=map_chunk)
        .unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var cp = (
        Pointer(to=combine)
        .unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=map_chunk)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=combine)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    var out = _reduce_step[T, MapFn, CombFn](
        ctx, _ReduceRange(start, end, eff_min, mp, cp)
    )
    _pin_keep_alive(
        Pointer(to=map_chunk)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=combine)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )
    return out^


# ===-----------------------------------------------------------------------===#
# Shared POSIX Mutex/Condvar OS-Parking Helper (`_PosixCondPark`)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _sched_pt_mutex_init(
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        return external_call["pthread_mutex_init", c_int](m, null_attr)
    else:
        return -1


@inline(.always)
def _sched_pt_mutex_destroy(
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_destroy", c_int](m)
    else:
        return 0


@inline(.always)
def _sched_pt_mutex_lock(
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_lock", c_int](m)
    else:
        return -1


@inline(.always)
def _sched_pt_mutex_unlock(
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_unlock", c_int](m)
    else:
        return -1


@inline(.always)
def _sched_pt_cond_init(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        return external_call["pthread_cond_init", c_int](c, null_attr)
    else:
        return -1


@inline(.always)
def _sched_pt_cond_destroy(
    c: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_destroy", c_int](c)
    else:
        return 0


@inline(.always)
def _sched_pt_cond_wait(
    c: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_wait", c_int](c, m)
    else:
        return -1


@inline(.always)
def _sched_pt_cond_timedwait(
    c: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    abstime: MutPointer[timespec_t, MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_timedwait", c_int](c, m, abstime)
    else:
        return -1


@inline(.always)
def _sched_pt_cond_signal(
    c: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_signal", c_int](c)
    else:
        return -1


@inline(.always)
def _sched_pt_cond_broadcast(
    c: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_broadcast", c_int](c)
    else:
        return -1


struct _PosixCondPark(Defaultable, Deinitable, not Movable):
    """Pinned POSIX `pthread_mutex_t` + `pthread_cond_t` sleeper for idle threads.
    """

    var _mutex: Array[UInt64, 8]
    var _cond: Array[UInt64, 8]
    var _initialized: Bool

    def __init__(out self):
        self._mutex = Array[UInt64, 8](fill=UInt64(0))
        self._cond = Array[UInt64, 8](fill=UInt64(0))
        self._initialized = False

    @inline(.always)
    def is_initialized(self) -> Bool:
        return self._initialized

    @inline(.always)
    def _mutex_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self._mutex.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def _cond_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self._cond.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    def init(mut self) -> Bool:
        """Initializes OS mutex/condvar once pinned in place (idempotent)."""
        if self._initialized:
            return True
        if _sched_pt_mutex_init(self._mutex_ptr()) != 0:
            return False
        if _sched_pt_cond_init(self._cond_ptr()) != 0:
            _ = _sched_pt_mutex_destroy(self._mutex_ptr())
            return False
        self._initialized = True
        return True

    @inline(.always)
    def lock(mut self):
        _ = _sched_pt_mutex_lock(self._mutex_ptr())

    @inline(.always)
    def unlock(mut self):
        _ = _sched_pt_mutex_unlock(self._mutex_ptr())

    @inline(.always)
    def wait(mut self):
        _ = _sched_pt_cond_wait(self._cond_ptr(), self._mutex_ptr())

    def timedwait_us(mut self, wait_us: Int) -> Int32:
        """Waits on condvar for up to `wait_us` microseconds (caller holds lock).
        """
        var ts = timespec_t()
        if clock_gettime(CLOCK_REALTIME, Pointer(to=ts)) != 0:
            return Int32(-1)
        var add_ns = Int64(wait_us if wait_us > 0 else 1) * Int64(1_000)
        var total_ns = ts.tv_nsec + add_ns
        ts.tv_sec += total_ns // Int64(1_000_000_000)
        ts.tv_nsec = total_ns % Int64(1_000_000_000)
        var rc = _sched_pt_cond_timedwait(
            self._cond_ptr(),
            self._mutex_ptr(),
            Pointer(to=ts).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        _ = ts
        return Int32(rc)

    @inline(.always)
    def signal(mut self):
        _ = _sched_pt_cond_signal(self._cond_ptr())

    @inline(.always)
    def broadcast(mut self):
        _ = _sched_pt_cond_broadcast(self._cond_ptr())

    def __deinit__(deinit self):
        if self._initialized:
            _ = _sched_pt_cond_destroy(self._cond_ptr())
            _ = _sched_pt_mutex_destroy(self._mutex_ptr())


@align(128)
struct _HbAlignedAtomicU8(Defaultable, not Movable):
    var value: Atomic[UInt8]

    def __init__(out self):
        self.value = Atomic[UInt8](0)


# ===-----------------------------------------------------------------------===#
# HeartbeatMonitor (QOS_CLASS_USER_INITIATED, 150 us tick, partial-idle gated)
# ===-----------------------------------------------------------------------===#


def _heartbeat_monitor_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
    _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    var mon = arg.unsafe_bitcast[HeartbeatMonitor]()
    mon[]._thread_ready.store[ordering=Ordering.release](UInt8(1))
    var base_us = mon[]._interval_us
    var sleep_sec = Float64(base_us) / 1_000_000.0
    var idle_streak = 0
    while mon[]._stop_flag.load[ordering=Ordering.acquire]() == UInt8(0):
        var idle = (
            mon[]._global_idle_workers[].load[ordering=Ordering.relaxed]()
        )
        var total = mon[]._total_workers
        # Gate heartbeats strictly on `0 < idle < total` (when total > 0) so
        # neither all-busy (`idle == 0`) nor all-idle (`idle >= total`) states
        # dirty shard cache lines or cause a 6,667/s idle wakeup storm.
        var partially_idle = idle > 0 and (total <= 0 or idle < total)
        if partially_idle:
            idle_streak = 0
            var count = len(mon[]._hb_ptrs)
            for i in range(count):
                mon[]._hb_ptrs[i][].store[ordering=Ordering.release](UInt8(1))
            _ = mon[]._emitted_ticks.fetch_add[ordering=Ordering.relaxed](
                UInt64(1)
            )
            sleep(sleep_sec)
            _ = mon[]._loop_wakeups.fetch_add[ordering=Ordering.relaxed](
                UInt64(1)
            )
            continue

        idle_streak += 1
        var all_idle = total > 0 and idle >= total
        if (
            mon[]._park_when_idle
            and all_idle
            and idle_streak >= 8
            and mon[]._sync.is_initialized()
        ):
            mon[]._sync.lock()
            mon[]._parked.value.store[ordering=Ordering.release](UInt8(1))
            fence[ordering=Ordering.sequential]()
            while (
                mon[]._parked.value.load[ordering=Ordering.acquire]()
                == UInt8(1)
                and mon[]._stop_flag.load[ordering=Ordering.acquire]()
                == UInt8(0)
                and mon[]
                ._global_idle_workers[]
                .load[ordering=Ordering.relaxed]()
                >= total
            ):
                mon[]._sync.wait()
                _ = mon[]._loop_wakeups.fetch_add[ordering=Ordering.relaxed](
                    UInt64(1)
                )
            mon[]._parked.value.store[ordering=Ordering.release](UInt8(0))
            mon[]._sync.unlock()
            idle_streak = 0
        else:
            # Adaptive exponential backoff (150 us -> 300 -> ... -> 10 ms) via
            # cond_timedwait so `stop()` / `notify_activity()` wakes immediately.
            var shift = idle_streak if idle_streak < 6 else 6
            var wait_us = base_us << shift
            if wait_us > 10_000:
                wait_us = 10_000
            if mon[]._sync.is_initialized():
                mon[]._sync.lock()
                if mon[]._stop_flag.load[ordering=Ordering.acquire]() == UInt8(
                    0
                ):
                    mon[]._parked.value.store[ordering=Ordering.release](
                        UInt8(1)
                    )
                    _ = mon[]._sync.timedwait_us(wait_us)
                    mon[]._parked.value.store[ordering=Ordering.release](
                        UInt8(0)
                    )
                mon[]._sync.unlock()
            else:
                sleep(Float64(wait_us) / 1_000_000.0)
            _ = mon[]._loop_wakeups.fetch_add[ordering=Ordering.relaxed](
                UInt64(1)
            )
    return arg


struct HeartbeatMonitor(Deinitable, not Movable):
    """Periodic 150 us background heartbeat ticker (`QOS_CLASS_USER_INITIATED`).

    Elevated from `QOS_CLASS_UTILITY` to `QOS_CLASS_USER_INITIATED` to avoid
    macOS XNU timer coalescing (662-730 us jitter). Sets shard `heartbeat`
    flags ONLY when `0 < global_idle_workers < total_workers` (when
    `total_workers > 0`), and backs off / OS-parks via POSIX condvar when all
    shards are idle so idle runtimes burn ~0% CPU with zero cache-line thrash.
    """

    var _hb_ptrs: List[MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]]
    var _global_idle_workers: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin]
    var _interval_us: Int
    var _total_workers: Int
    var _park_when_idle: Bool
    var _stop_flag: Atomic[UInt8]
    var _thread_ready: Atomic[UInt8]
    var _parked: _HbAlignedAtomicU8
    var _emitted_ticks: Atomic[UInt64]
    var _loop_wakeups: Atomic[UInt64]
    var _sync: _PosixCondPark
    var _started: Bool
    var _thread: Thread
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        hb_flags: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
        num_shards: Int,
        global_idle_workers: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin],
        interval_us: Int = 150,
        total_workers: Int = 0,
        park_when_idle: Bool = False,
    ):
        self._hb_ptrs = List[
            MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]
        ](capacity=num_shards)
        for i in range(num_shards):
            self._hb_ptrs.append(hb_flags.unsafe_offset(i))
        self._global_idle_workers = global_idle_workers
        self._interval_us = interval_us if interval_us > 0 else 150
        self._total_workers = total_workers if total_workers > 0 else 0
        self._park_when_idle = park_when_idle
        self._stop_flag = Atomic[UInt8](0)
        self._thread_ready = Atomic[UInt8](0)
        self._parked = _HbAlignedAtomicU8()
        self._emitted_ticks = Atomic[UInt64](0)
        self._loop_wakeups = Atomic[UInt64](0)
        self._sync = _PosixCondPark()
        self._started = False
        self._thread = Thread()
        self._pin = None

    def __init__(
        out self,
        global_idle_workers: MutPointer[Atomic[Int], MutUnsafeUntrackedOrigin],
        interval_us: Int = 150,
        total_workers: Int = 0,
        park_when_idle: Bool = False,
    ):
        self._hb_ptrs = List[
            MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]
        ]()
        self._global_idle_workers = global_idle_workers
        self._interval_us = interval_us if interval_us > 0 else 150
        self._total_workers = total_workers if total_workers > 0 else 0
        self._park_when_idle = park_when_idle
        self._stop_flag = Atomic[UInt8](0)
        self._thread_ready = Atomic[UInt8](0)
        self._parked = _HbAlignedAtomicU8()
        self._emitted_ticks = Atomic[UInt64](0)
        self._loop_wakeups = Atomic[UInt64](0)
        self._sync = _PosixCondPark()
        self._started = False
        self._thread = Thread()
        self._pin = None

    def register_shard(
        mut self, hb_ptr: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin]
    ):
        self._hb_ptrs.append(hb_ptr)

    @inline(.always)
    def is_parked(self) -> Bool:
        """Fast read-only check whether the monitor thread is OS-parked."""
        return self._parked.value.load[ordering=Ordering.relaxed]() != UInt8(0)

    @inline(.always)
    def emitted_ticks(self) -> UInt64:
        """Number of intervals where shard heartbeat flags were written."""
        return self._emitted_ticks.load[ordering=Ordering.acquire]()

    @inline(.always)
    def loop_wakeups(self) -> UInt64:
        """Total monitor loop wakeups (sleep/condvar returns)."""
        return self._loop_wakeups.load[ordering=Ordering.acquire]()

    @inline(.never)
    def _wake_parked_slow(mut self):
        if self._sync.is_initialized():
            self._sync.lock()
            if self._parked.value.load[ordering=Ordering.relaxed]() != UInt8(0):
                self._parked.value.store[ordering=Ordering.release](UInt8(0))
                self._sync.signal()
            self._sync.unlock()

    @inline(.always)
    def notify_activity(mut self):
        """Wakes a parked monitor when work arrives (1 relaxed load when active).
        """
        if self._parked.value.load[ordering=Ordering.relaxed]() != UInt8(0):
            self._wake_parked_slow()

    def start(mut self) raises:
        if self._started:
            return
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        _ = self._sync.init()
        self._stop_flag.store[ordering=Ordering.release](UInt8(0))
        self._thread_ready.store[ordering=Ordering.release](UInt8(0))
        self._parked.value.store[ordering=Ordering.release](UInt8(0))
        self._thread = Thread.spawn(
            _heartbeat_monitor_entry,
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        self._started = True
        # Cold-path startup fence: wait for the monitor pthread to finish OS/QoS
        # entry before returning so callers see deterministic post-start state.
        var ready_spins = 0
        while (
            self._thread_ready.load[ordering=Ordering.acquire]() == UInt8(0)
            and ready_spins < 40_000
        ):
            if ready_spins < 256:
                cpu_relax()
            else:
                sleep(0.00005)
            ready_spins += 1

    def stop(mut self):
        if not self._started:
            return
        self._stop_flag.store[ordering=Ordering.release](UInt8(1))
        if self._sync.is_initialized():
            self._sync.lock()
            self._parked.value.store[ordering=Ordering.release](UInt8(0))
            self._sync.broadcast()
            self._sync.unlock()
        _ = self._thread.join()
        self._started = False

    def __deinit__(deinit self):
        if self._started:
            self._stop_flag.store[ordering=Ordering.release](UInt8(1))
            if self._sync.is_initialized():
                self._sync.lock()
                self._parked.value.store[ordering=Ordering.release](UInt8(0))
                self._sync.broadcast()
                self._sync.unlock()
            _ = self._thread.join()
        # Keep worker-observed fields alive until after `_thread.join()` returns
        # so Mojo's ASAP field destruction cannot destroy `_sync` while the
        # monitor thread is still exiting `pthread_cond_wait`.
        keep(self._sync)
        keep(self._stop_flag)
        keep(self._parked)
