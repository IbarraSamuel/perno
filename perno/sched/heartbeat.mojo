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

from std.atomic import Atomic, Ordering
from std.collections import Array, List
from std.memory import (
    ImmOpaquePointer,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    forget_deinit,
)
from std.sys import align_of, inlined_assembly, size_of
from std.sys.intrinsics import likely
from std.time import sleep

from perno.sys.arch import cpu_relax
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
    MutOpaquePointer[MutUntrackedOrigin], mut ComputeCtx
) thin -> None


def _noop_fork_work(
    ctx: MutOpaquePointer[MutUntrackedOrigin], mut compute: ComputeCtx
):
    pass


# ===-----------------------------------------------------------------------===#
# ComputeWorkerSlot (128B Cache-Line-Isolated 32-Slot Oldest-First Deque)
# ===-----------------------------------------------------------------------===#


@align(128)
struct ComputeWorkerSlot(Defaultable, not Movable):
    """128B-padded per-worker 32-slot fork-join deque (FIFO steal / LIFO local).

    Owner pushes and pops LIFO at `q_tail`; thieves steal oldest-first (FIFO) at
    `q_head`. `steal_slot` publishes the current count of stealable frames so
    idle peers perform a single acquire load without locking empty deques.
    """

    var steal_slot: Atomic[UInt]
    var heartbeat: Atomic[UInt8]
    var lock: Atomic[UInt8]
    var q_head: Int
    var q_tail: Int
    var q_buf: Array[UInt, COMPUTE_DEQUE_CAP]

    def __init__(out self):
        self.steal_slot = Atomic[UInt](0)
        self.heartbeat = Atomic[UInt8](0)
        self.lock = Atomic[UInt8](0)
        self.q_head = 0
        self.q_tail = 0
        self.q_buf = Array[UInt, COMPUTE_DEQUE_CAP](fill=UInt(0))

    @inline(.always)
    def has_work(self) -> Bool:
        return self.steal_slot.load[ordering=Ordering.relaxed]() != UInt(0)

    @inline(.always)
    def _lock(mut self):
        var exp: UInt8 = 0
        while not self.lock.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.relaxed,
        ](exp, UInt8(1)):
            exp = 0
            cpu_relax()

    @inline(.always)
    def _unlock(mut self):
        self.lock.store[ordering=Ordering.release](UInt8(0))

    @inline(.always)
    def push_tail(mut self, faddr: UInt) -> Bool:
        self._lock()
        var cnt = self.q_tail - self.q_head
        if cnt >= COMPUTE_DEQUE_CAP:
            self._unlock()
            return False
        self.q_buf[self.q_tail & COMPUTE_DEQUE_MASK] = faddr
        self.q_tail += 1
        self.steal_slot.store[ordering=Ordering.release](UInt(cnt + 1))
        self._unlock()
        return True

    @inline(.always)
    def try_pop_tail(mut self, faddr: UInt) -> Bool:
        self._lock()
        var cnt = self.q_tail - self.q_head
        if (
            cnt > 0
            and self.q_buf[(self.q_tail - 1) & COMPUTE_DEQUE_MASK] == faddr
        ):
            self.q_tail -= 1
            self.steal_slot.store[ordering=Ordering.release](UInt(cnt - 1))
            self._unlock()
            return True
        self._unlock()
        return False

    @inline(.always)
    def try_steal_head(mut self) -> UInt:
        if self.steal_slot.load[ordering=Ordering.acquire]() == UInt(0):
            return UInt(0)
        self._lock()
        var cnt = self.q_tail - self.q_head
        if cnt == 0:
            self._unlock()
            return UInt(0)
        var faddr = self.q_buf[self.q_head & COMPUTE_DEQUE_MASK]
        self.q_head += 1
        self.steal_slot.store[ordering=Ordering.release](UInt(cnt - 1))
        self._unlock()
        return faddr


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

    var prev: Optional[MutPointer[ForkFrame, MutUntrackedOrigin]]
    var next: Optional[MutPointer[ForkFrame, MutUntrackedOrigin]]
    var work_fn: ForkWorkFn
    var work_ctx: MutOpaquePointer[MutUntrackedOrigin]
    var state: Atomic[UInt8]
    var done: Atomic[UInt8]

    def __init__(out self):
        self.prev = None
        self.next = None
        self.work_fn = _noop_fork_work
        self.work_ctx = MutOpaquePointer[MutUntrackedOrigin](
            unsafe_from_address=8
        )
        self.state = Atomic[UInt8](FRAME_LOCAL)
        self.done = Atomic[UInt8](0)

    def __init__(
        out self,
        work_fn: ForkWorkFn,
        work_ctx: MutOpaquePointer[MutUntrackedOrigin],
    ):
        self.prev = None
        self.next = None
        self.work_fn = work_fn
        self.work_ctx = work_ctx
        self.state = Atomic[UInt8](FRAME_LOCAL)
        self.done = Atomic[UInt8](0)


struct _RightResultBox[R: Movable & Deinitable](not Movable):
    """Stack-pinned container holding erased right-branch pointer, result, and error.
    """

    var fn_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var result: MaybeUninit[Self.R]
    var has_result: Bool
    var has_error: Bool
    var err: MaybeUninit[Error]

    def __init__(out self, fn_ptr: MutOpaquePointer[MutUntrackedOrigin]):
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
](box_raw: MutOpaquePointer[MutUntrackedOrigin], mut ctx: ComputeCtx):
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

    var fn_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var result: MaybeUninit[Self.R]
    var has_result: Bool

    def __init__(out self, fn_ptr: MutOpaquePointer[MutUntrackedOrigin]):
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
](box_raw: MutOpaquePointer[MutUntrackedOrigin], mut ctx: ComputeCtx):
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
](raw: MutOpaquePointer[MutUntrackedOrigin], mut ctx: ComputeCtx):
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
](raw: MutOpaquePointer[MutUntrackedOrigin], mut ctx: ComputeCtx):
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
def _pin_keep_alive(p: ImmOpaquePointer[MutUntrackedOrigin]):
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

    var heartbeat: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    var steal_slot: MutPointer[Atomic[UInt], MutUntrackedOrigin]
    var global_idle_workers: Optional[
        MutPointer[Atomic[Int], MutUntrackedOrigin]
    ]
    var _depth_to_fast: Int
    var worker_slot: Optional[MutPointer[ComputeWorkerSlot, MutUntrackedOrigin]]
    var all_slots: Optional[MutPointer[ComputeWorkerSlot, MutUntrackedOrigin]]
    var peer_slots: Optional[
        MutPointer[
            MutPointer[ComputeWorkerSlot, MutUntrackedOrigin],
            MutUntrackedOrigin,
        ]
    ]
    var num_workers: Int
    var oldest_frame: Optional[MutPointer[ForkFrame, MutUntrackedOrigin]]
    var youngest_frame: Optional[MutPointer[ForkFrame, MutUntrackedOrigin]]
    var worker_id: UInt16
    var _promoted_count: Int
    var _stolen_count: Int

    def __init__(
        out self,
        heartbeat: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
        steal_slot: MutPointer[Atomic[UInt], MutUntrackedOrigin],
        global_idle_workers: MutPointer[Atomic[Int], MutUntrackedOrigin],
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

    def __init__(
        out self,
        heartbeat: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
        steal_slot: MutPointer[Atomic[UInt], MutUntrackedOrigin],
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

    def __init__(
        out self,
        slot: MutPointer[ComputeWorkerSlot, MutUntrackedOrigin],
        all_slots: MutPointer[ComputeWorkerSlot, MutUntrackedOrigin],
        num_workers: Int,
        global_idle_workers: MutPointer[Atomic[Int], MutUntrackedOrigin],
        worker_id: UInt16 = 0,
    ):
        """Constructs a deque-backed `ComputeCtx` over a contiguous `ComputeWorkerSlot` pool.
        """
        self.heartbeat = Pointer(to=slot[].heartbeat).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.steal_slot = Pointer(to=slot[].steal_slot).unsafe_origin_cast[
            MutUntrackedOrigin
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

    def __init__(
        out self,
        slot: MutPointer[ComputeWorkerSlot, MutUntrackedOrigin],
        peer_slots: MutPointer[
            MutPointer[ComputeWorkerSlot, MutUntrackedOrigin],
            MutUntrackedOrigin,
        ],
        num_peers: Int,
        global_idle_workers: Optional[
            MutPointer[Atomic[Int], MutUntrackedOrigin]
        ],
        worker_id: UInt16 = 0,
    ):
        """Constructs a deque-backed `ComputeCtx` wired to `CoreShard` peer slots.
        """
        self.heartbeat = Pointer(to=slot[].heartbeat).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.steal_slot = Pointer(to=slot[].steal_slot).unsafe_origin_cast[
            MutUntrackedOrigin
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

    @inline(.always)
    def promoted_count(self) -> Int:
        return self._promoted_count

    @inline(.always)
    def stolen_count(self) -> Int:
        return self._stolen_count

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
    def _push_frame(mut self, frame: MutPointer[ForkFrame, MutUntrackedOrigin]):
        var prev_opt = self.youngest_frame
        frame[].prev = prev_opt
        frame[].next = None
        if case .some(y) = prev_opt:
            y[].next = Optional(frame)
        if not self.oldest_frame:
            self.oldest_frame = Optional(frame)
        self.youngest_frame = Optional(frame)

    @inline(.always)
    def _pop_frame(mut self, frame: MutPointer[ForkFrame, MutUntrackedOrigin]):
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
        peer: MutPointer[ComputeWorkerSlot, MutUntrackedOrigin],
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
        var frame = MutPointer[ForkFrame, MutUntrackedOrigin](
            unsafe_from_address=Int(addr)
        )
        var wfn = frame[].work_fn
        var wctx = frame[].work_ctx
        var saved_dtf = self._depth_to_fast
        self._depth_to_fast = COMPUTE_PUBLISH_DEPTH if (
            (Bool(self.all_slots) and self.num_workers > 1)
            or (Bool(self.peer_slots) and self.num_workers > 0)
        ) else 0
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
        var start = (Int(self.worker_id) + 1) % n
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
        peer_steal_slot: MutPointer[Atomic[UInt], MutUntrackedOrigin],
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

        var frame = MutPointer[ForkFrame, MutUntrackedOrigin](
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
            var wctx = frame[].work_ctx
            peer_steal_slot[].store[ordering=Ordering.release](UInt(0))
            wfn(wctx, self)
            frame[].done.store[ordering=Ordering.release](UInt8(1))
            if case .some(gi) = self.global_idle_workers:
                _ = gi[].fetch_add[ordering=Ordering.relaxed](1)
            return True

        peer_steal_slot[].store[ordering=Ordering.release](UInt(0))
        return False

    def _drain_promoted_on_unwind(
        mut self, frame: MutPointer[ForkFrame, MutUntrackedOrigin]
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
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var frame = ForkFrame(
            _run_right_thunk[R, RightFn],
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var frame_ptr = Pointer(to=frame).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        var slot_opt = self.worker_slot
        if case .some(slot) = slot_opt:
            if self.heartbeat[].load[ordering=Ordering.relaxed]() != UInt8(0):
                self.heartbeat[].store[ordering=Ordering.relaxed](UInt8(0))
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                raise left_err^

            if slot[].try_pop_tail(faddr):
                try:
                    var rval = right(self)
                    self._depth_to_fast = saved_dtf
                    _pin_keep_alive(
                        Pointer(to=frame)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUntrackedOrigin]()
                    )
                    _pin_keep_alive(
                        Pointer(to=rbox)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUntrackedOrigin]()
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=frame)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                raise rerr^

            rbox.has_result = False
            var rval = rbox.result.unsafe_ptr().unsafe_take_pointee()
            _pin_keep_alive(
                Pointer(to=right)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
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
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            raise left_err^

        self._pop_frame(frame_ptr)

        if frame.state.load[ordering=Ordering.relaxed]() == FRAME_LOCAL:
            var rval = right(self)
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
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
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            raise rerr^

        rbox.has_result = False
        var rval = rbox.result.unsafe_ptr().unsafe_take_pointee()
        _pin_keep_alive(
            Pointer(to=right)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=frame)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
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
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var frame = ForkFrame(
            _run_right_pure_thunk[R, RightFn],
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var frame_ptr = Pointer(to=frame).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        var slot_opt = self.worker_slot
        if case .some(slot) = slot_opt:
            if self.heartbeat[].load[ordering=Ordering.relaxed]() != UInt8(0):
                self.heartbeat[].store[ordering=Ordering.relaxed](UInt8(0))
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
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
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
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
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                return (lval^, rval^)

        while frame.done.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()
        rbox.has_result = False
        var rval = rbox.result.unsafe_ptr().unsafe_take_pointee()
        _pin_keep_alive(
            Pointer(to=right)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=frame)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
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
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var fp = Pointer(to=frame).unsafe_origin_cast[MutUntrackedOrigin]()

        var slot_opt = self.worker_slot
        if case .some(slot) = slot_opt:
            if self.heartbeat[].load[ordering=Ordering.relaxed]() != UInt8(0):
                self.heartbeat[].store[ordering=Ordering.relaxed](UInt8(0))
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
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
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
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
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                return (lv^, rv^)

        while frame.done.load[ordering=Ordering.acquire]() == 0:
            cpu_relax()
        rbox.has_res = False
        var rv = rbox.res.unsafe_ptr().unsafe_take_pointee()
        _pin_keep_alive(
            Pointer(to=frame)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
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
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        var fp = Pointer(to=frame).unsafe_origin_cast[MutUntrackedOrigin]()

        var slot_opt = self.worker_slot
        if case .some(slot) = slot_opt:
            if self.heartbeat[].load[ordering=Ordering.relaxed]() != UInt8(0):
                self.heartbeat[].store[ordering=Ordering.relaxed](UInt8(0))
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                raise left_err^

            if slot[].try_pop_tail(faddr):
                try:
                    var rv = func(self, arg_r)
                    self._depth_to_fast = saved_dtf
                    _pin_keep_alive(
                        Pointer(to=frame)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUntrackedOrigin]()
                    )
                    _pin_keep_alive(
                        Pointer(to=rbox)
                        .unsafe_bitcast[NoneType]()
                        .unsafe_origin_cast[MutUntrackedOrigin]()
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                raise rerr^

            rbox.has_res = False
            var rv = rbox.res.unsafe_ptr().unsafe_take_pointee()
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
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
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            raise left_err^

        self._pop_frame(fp)
        if frame.state.load[ordering=Ordering.relaxed]() == FRAME_LOCAL:
            var rv = func(self, arg_r)
            _pin_keep_alive(
                Pointer(to=frame)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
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
                    .unsafe_origin_cast[MutUntrackedOrigin]()
                )
                _pin_keep_alive(
                    Pointer(to=rbox)
                    .unsafe_bitcast[NoneType]()
                    .unsafe_origin_cast[MutUntrackedOrigin]()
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
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            _pin_keep_alive(
                Pointer(to=rbox)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            raise rerr^
        rbox.has_res = False
        var rv = rbox.res.unsafe_ptr().unsafe_take_pointee()
        _pin_keep_alive(
            Pointer(to=frame)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        _pin_keep_alive(
            Pointer(to=rbox)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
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
    `MutUntrackedOrigin` and `.unsafe_origin_cast` from user parallel code
    with identical `-O3` machine code.
    """

    var _span: Span[Self.T, MutUntrackedOrigin]

    @inline(.always)
    def __init__(out self, span: Span[mut=True, Self.T, _]):
        self._span = Span[Self.T, MutUntrackedOrigin](
            unsafe_ptr=span.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ](),
            length=len(span),
        )

    @staticmethod
    @inline(.always)
    def _from_raw(
        ptr: MutPointer[Self.T, MutUntrackedOrigin], length: Int
    ) -> Self:
        return Self(
            Span[Self.T, MutUntrackedOrigin](unsafe_ptr=ptr, length=length)
        )

    @inline(.always)
    def __len__(self) -> Int:
        return len(self._span)

    @inline(.always)
    def is_empty(self) -> Bool:
        return len(self._span) == 0

    @inline(.always)
    def __getitem__(self, idx: Int) -> ref[MutUntrackedOrigin] Self.T:
        return self._span[idx]

    @inline(.always)
    def unsafe_ptr(self) -> MutPointer[Self.T, MutUntrackedOrigin]:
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
    Span[T, MutUntrackedOrigin], Span[T, MutUntrackedOrigin]
]:
    """Splits a mutable `Span` into two clamped non-overlapping mutable spans.

    Returned spans satisfy `[0, clamped_left_len)` and `[clamped_right_start, len(data))`
    with `clamped_left_len <= clamped_right_start`, enabling disjoint parallel mutation
    inside `join_recurse` / `join_pure` without violating Mojo exclusivity.
    """
    var base = data.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var n = len(data)
    var l_len = left_len if left_len >= 0 else 0
    if l_len > n:
        l_len = n
    var r_start = right_start if right_start >= l_len else l_len
    if r_start > n:
        r_start = n
    return (
        Span[T, MutUntrackedOrigin](unsafe_ptr=base, length=l_len),
        Span[T, MutUntrackedOrigin](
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
    var body_ptr: MutOpaquePointer[MutUntrackedOrigin]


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
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=body)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    try:
        _ = _pfor_raises_step[BodyFn](
            ctx, _PforRange(start, end, eff_min, body_ptr)
        )
    except e:
        _pin_keep_alive(
            Pointer(to=body)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        raise e^
    _pin_keep_alive(
        Pointer(to=body)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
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
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=body)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _ = _pfor_pure_step[BodyFn](ctx, _PforRange(start, end, eff_min, body_ptr))
    _pin_keep_alive(
        Pointer(to=body)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )


@fieldwise_init
struct _ReduceRange(Copyable, Deinitable, Movable):
    var lo: Int
    var hi: Int
    var min_chunk: Int
    var map_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var comb_ptr: MutOpaquePointer[MutUntrackedOrigin]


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
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var cp = (
        Pointer(to=combine)
        .unsafe_bitcast[NoneType]()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=map_chunk)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=combine)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    var out = _reduce_step[T, MapFn, CombFn](
        ctx, _ReduceRange(start, end, eff_min, mp, cp)
    )
    _pin_keep_alive(
        Pointer(to=map_chunk)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    _pin_keep_alive(
        Pointer(to=combine)
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUntrackedOrigin]()
    )
    return out^


# ===-----------------------------------------------------------------------===#
# HeartbeatMonitor (QOS_CLASS_USER_INITIATED, 150 us tick, idle-gated)
# ===-----------------------------------------------------------------------===#


def _heartbeat_monitor_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    var mon = arg.unsafe_bitcast[HeartbeatMonitor]()
    var sleep_sec = Float64(mon[]._interval_us) / 1_000_000.0
    while mon[]._stop_flag.load[ordering=Ordering.acquire]() == 0:
        sleep(sleep_sec)
        if mon[]._stop_flag.load[ordering=Ordering.acquire]() != 0:
            break
        if mon[]._global_idle_workers[].load[ordering=Ordering.relaxed]() > 0:
            var count = len(mon[]._hb_ptrs)
            for i in range(count):
                mon[]._hb_ptrs[i][].store[ordering=Ordering.release](UInt8(1))
    return arg


struct HeartbeatMonitor(Deinitable, not Movable):
    """Periodic 150 us background heartbeat ticker (`QOS_CLASS_USER_INITIATED`).

    Elevated from `QOS_CLASS_UTILITY` to `QOS_CLASS_USER_INITIATED` to avoid
    macOS XNU timer coalescing (662-730 us jitter). Sets shard `heartbeat`
    flags ONLY when `global_idle_workers > 0` so fully saturated workloads
    incur zero promotion overhead.
    """

    var _hb_ptrs: List[MutPointer[Atomic[UInt8], MutUntrackedOrigin]]
    var _global_idle_workers: MutPointer[Atomic[Int], MutUntrackedOrigin]
    var _interval_us: Int
    var _stop_flag: Atomic[UInt8]
    var _started: Bool
    var _thread: Thread
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

    def __init__(
        out self,
        hb_flags: MutPointer[Atomic[UInt8], MutUntrackedOrigin],
        num_shards: Int,
        global_idle_workers: MutPointer[Atomic[Int], MutUntrackedOrigin],
        interval_us: Int = 150,
    ):
        self._hb_ptrs = List[MutPointer[Atomic[UInt8], MutUntrackedOrigin]](
            capacity=num_shards
        )
        for i in range(num_shards):
            self._hb_ptrs.append(hb_flags.unsafe_offset(i))
        self._global_idle_workers = global_idle_workers
        self._interval_us = interval_us if interval_us > 0 else 150
        self._stop_flag = Atomic[UInt8](0)
        self._started = False
        self._thread = Thread()
        self._pin = None

    def __init__(
        out self,
        global_idle_workers: MutPointer[Atomic[Int], MutUntrackedOrigin],
        interval_us: Int = 150,
    ):
        self._hb_ptrs = List[MutPointer[Atomic[UInt8], MutUntrackedOrigin]]()
        self._global_idle_workers = global_idle_workers
        self._interval_us = interval_us if interval_us > 0 else 150
        self._stop_flag = Atomic[UInt8](0)
        self._started = False
        self._thread = Thread()
        self._pin = None

    def register_shard(
        mut self, hb_ptr: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    ):
        self._hb_ptrs.append(hb_ptr)

    def start(mut self) raises:
        if self._started:
            return
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        self._stop_flag.store[ordering=Ordering.release](UInt8(0))
        self._thread = Thread.spawn(
            _heartbeat_monitor_entry,
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin](),
        )
        self._started = True

    def stop(mut self):
        if not self._started:
            return
        self._stop_flag.store[ordering=Ordering.release](UInt8(1))
        _ = self._thread.join()
        self._started = False

    def __deinit__(deinit self):
        if self._started:
            self._stop_flag.store[ordering=Ordering.release](UInt8(1))
            _ = self._thread.join()
