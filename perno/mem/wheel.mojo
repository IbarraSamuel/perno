"""4-level hierarchical hashed `TimingWheel` (`TICK_SHIFT = 18` = `262,144 ns`)."""

from std.collections import Array
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.sys import inlined_assembly

from perno.core.error import IoError
from perno.core.header import IntrusiveOpHeader, WorkerHandle
from perno.core.timer import TimerNode
from perno.sys.arch import ctz64


comptime TICK_SHIFT: UInt64 = 18  # 262,144 ns (~262 us) per tick
comptime TICK_NS: UInt64 = UInt64(1) << TICK_SHIFT
comptime WHEEL_SLOTS: Int = 64
comptime WHEEL_SLOT_MASK: UInt64 = 63
comptime WHEEL_LEVELS: Int = 4
comptime TOTAL_WHEEL_BUCKETS: Int = WHEEL_LEVELS * WHEEL_SLOTS
comptime LEVEL0_SHIFT: UInt64 = 0
comptime LEVEL1_SHIFT: UInt64 = 6
comptime LEVEL2_SHIFT: UInt64 = 12
comptime LEVEL3_SHIFT: UInt64 = 18
comptime OVERFLOW_SPAN_TICKS: UInt64 = UInt64(1) << 24  # 64^4 ticks (~4398s)
comptime OVERFLOW_LEVEL: UInt8 = 4
comptime FIRING_LEVEL: UInt8 = 5
comptime DEFERRED_LEVEL: UInt8 = 6
comptime MAX_WHEEL_TICK: UInt64 = UInt64.max >> TICK_SHIFT


struct TimingWheel(Defaultable, not Movable):
    """4-level x 64-slot O(1) hierarchical timing wheel with overflow list."""

    var current_tick: UInt64
    var _bitmaps: Array[UInt64, WHEEL_LEVELS]
    var _buckets: Array[
        Optional[MutPointer[TimerNode, MutUnsafeUntrackedOrigin]],
        TOTAL_WHEEL_BUCKETS,
    ]
    var _overflow: Optional[MutPointer[TimerNode, MutUnsafeUntrackedOrigin]]
    var _overflow_min_tick: UInt64
    var _firing_head: Optional[MutPointer[TimerNode, MutUnsafeUntrackedOrigin]]
    var _deferred_head: Optional[
        MutPointer[TimerNode, MutUnsafeUntrackedOrigin]
    ]
    var _active_count: Int

    def __init__(out self):
        self.current_tick = 0
        self._bitmaps = Array[UInt64, WHEEL_LEVELS](fill=UInt64(0))
        self._buckets = Array[
            Optional[MutPointer[TimerNode, MutUnsafeUntrackedOrigin]],
            TOTAL_WHEEL_BUCKETS,
        ](fill=None)
        self._overflow = None
        self._overflow_min_tick = UInt64.max
        self._firing_head = None
        self._deferred_head = None
        self._active_count = 0

    def __init__(out self, start_ns: UInt64):
        self.current_tick = start_ns >> TICK_SHIFT
        self._bitmaps = Array[UInt64, WHEEL_LEVELS](fill=UInt64(0))
        self._buckets = Array[
            Optional[MutPointer[TimerNode, MutUnsafeUntrackedOrigin]],
            TOTAL_WHEEL_BUCKETS,
        ](fill=None)
        self._overflow = None
        self._overflow_min_tick = UInt64.max
        self._firing_head = None
        self._deferred_head = None
        self._active_count = 0

    @inline(.always)
    def active_count(self) -> Int:
        return self._active_count

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._active_count == 0

    @inline(.always)
    def _link_bucket(
        mut self,
        node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
        level: UInt8,
        slot: UInt8,
    ):
        var bidx = (Int(level) << 6) | Int(slot)
        var bptr = self._buckets.unsafe_ptr().unsafe_offset(bidx)
        var old_head = bptr[]
        node[].prev = None
        node[].next = old_head
        if case .some(h) = old_head:
            h[].prev = node
        bptr[] = node
        var bm_ptr = self._bitmaps.unsafe_ptr().unsafe_offset(Int(level))
        bm_ptr[] = bm_ptr[] | (UInt64(1) << UInt64(slot))
        node[].level = level
        node[].slot = slot
        node[].active = True

    @inline(.never)
    def _recompute_overflow_min(mut self):
        var min_t = UInt64.max
        var cur = self._overflow
        while case .some(n) = cur:
            if n[].deadline_tick < min_t:
                min_t = n[].deadline_tick
            cur = n[].next
        self._overflow_min_tick = min_t

    @inline(.never)
    def _link_overflow(
        mut self, node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin]
    ):
        var old_head = self._overflow
        node[].prev = None
        node[].next = old_head
        if case .some(h) = old_head:
            h[].prev = node
        self._overflow = node
        if node[].deadline_tick < self._overflow_min_tick:
            self._overflow_min_tick = node[].deadline_tick
        node[].level = OVERFLOW_LEVEL
        node[].slot = 0
        node[].active = True

    @inline(.never)
    def _cancel_reinsert(
        mut self, node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin]
    ):
        self.cancel(node)

    @inline(.never)
    def _cancel_special(
        mut self, node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin]
    ):
        var prev_opt = node[].prev
        var next_opt = node[].next
        var lvl = Int(node[].level)
        if case .some(p) = prev_opt:
            p[].next = next_opt
        elif lvl == Int(OVERFLOW_LEVEL):
            self._overflow = next_opt
        elif lvl == Int(FIRING_LEVEL):
            self._firing_head = next_opt
        else:
            self._deferred_head = next_opt
        if case .some(n) = next_opt:
            n[].prev = prev_opt
        node[].prev = None
        node[].next = None
        node[].active = False
        self._active_count -= 1
        if lvl == Int(OVERFLOW_LEVEL):
            if not Bool(self._overflow):
                self._overflow_min_tick = UInt64.max
            elif node[].deadline_tick <= self._overflow_min_tick:
                self._recompute_overflow_min()

    @inline(.always)
    def _place_node(
        mut self, node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin]
    ):
        var deadline = node[].deadline_tick
        var delta: UInt64 = (
            deadline - self.current_tick if deadline
            > self.current_tick else UInt64(0)
        )

        if delta < OVERFLOW_SPAN_TICKS:
            # 2-cycle parallel branchless level selection across all 4 levels [0..3].
            var lvl = (
                Int(delta >= UInt64(64))
                + Int(delta >= UInt64(4096))
                + Int(delta >= UInt64(262144))
            )
            var slot = Int((deadline >> UInt64(lvl * 6)) & WHEEL_SLOT_MASK)
            self._link_bucket(node, UInt8(lvl), UInt8(slot))
        else:
            self._link_overflow(node)

    @inline(.always)
    def insert(
        mut self,
        node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
        header: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        delay_ns: UInt64,
        now_ns: UInt64,
    ):
        """Inserts `node` to fire after `delay_ns` from `now_ns` in O(1)."""
        if node[].active:
            self._cancel_reinsert(node)

        var deadline_tick: UInt64
        if delay_ns == 0:
            var now_tick = now_ns >> TICK_SHIFT
            deadline_tick = (
                now_tick if now_tick > self.current_tick else self.current_tick
            )
        else:
            # Overflow-safe UInt128 rounding up so timers never fire early or wrap.
            var rounded = (
                UInt128(now_ns) + UInt128(delay_ns) + UInt128(TICK_NS - 1)
            )
            var tick128 = rounded >> UInt128(TICK_SHIFT)
            deadline_tick = MAX_WHEEL_TICK if tick128 > UInt128(
                MAX_WHEEL_TICK
            ) else UInt64(tick128)
            if deadline_tick <= self.current_tick:
                deadline_tick = (
                    self.current_tick + 1 if self.current_tick
                    < MAX_WHEEL_TICK else MAX_WHEEL_TICK
                )

        node[].header = header
        node[].deadline_tick = deadline_tick
        self._place_node(node)
        self._active_count += 1

    @inline(.always)
    def cancel(mut self, node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin]):
        """Unlinks `node` in O(1)."""
        if not node[].active:
            return
        var lvl = Int(node[].level)
        if lvl >= WHEEL_LEVELS:
            self._cancel_special(node)
            return
        var prev_opt = node[].prev
        var next_opt = node[].next
        var sl = Int(node[].slot)
        if case .some(p) = prev_opt:
            p[].next = next_opt
        else:
            self._buckets.unsafe_ptr().unsafe_offset(
                (lvl << 6) | sl
            )[] = next_opt
            if not Bool(next_opt):
                var bm_ptr = self._bitmaps.unsafe_ptr().unsafe_offset(lvl)
                bm_ptr[] = bm_ptr[] & ~(UInt64(1) << UInt64(sl))
        if case .some(n) = next_opt:
            n[].prev = prev_opt

        node[].prev = None
        node[].next = None
        node[].active = False
        self._active_count -= 1

    @inline(.always)
    @staticmethod
    def _first_set_from(bitmap: UInt64, start_slot: Int) -> Int:
        if bitmap == 0:
            return -1
        var rotated = (bitmap >> UInt64(start_slot)) | (
            bitmap << UInt64((64 - start_slot) & 63)
        )
        var tz = ctz64(rotated)
        if tz >= 64:
            return -1
        return tz

    def next_deadline_ns(self, now_ns: UInt64) -> Optional[UInt64]:
        """Returns remaining nanoseconds until the earliest pending timer in O(1).

        Uses active-slot bitmaps (`ctz64`) and cached `_overflow_min_tick` with
        zero linked-list traversal:
          - Level 0 returns the exact earliest tick (`current_tick + rel0`).
          - Levels 1..3 return the exact deadline when the earliest non-empty
            bucket holds a single timer, or its O(1) cascade boundary tick
            `((current_tick >> shift) + 1 + rel) << shift` (`<=` every timer in
            that bucket) when multiple timers share the bucket.
          - Overflow uses O(1) cached `_overflow_min_tick`.
        """
        if self._active_count == 0:
            return None
        if Bool(self._deferred_head) or Bool(self._firing_head):
            return UInt64(0)

        var has_best = False
        var best_tick: UInt64 = UInt64.max

        # Level 0: 1 tick per slot -> exact tick directly from bitmap.
        var bm0 = self._bitmaps.unsafe_ptr()[]
        if bm0 != 0:
            var cur_slot0 = Int(self.current_tick & WHEEL_SLOT_MASK)
            var rel0 = Self._first_set_from(bm0, cur_slot0)
            if rel0 >= 0:
                best_tick = self.current_tick + UInt64(rel0)
                has_best = True
                if rel0 == 0:
                    var due0 = best_tick << TICK_SHIFT
                    return UInt64(0) if due0 <= now_ns else (due0 - now_ns)

        # Levels 1..3: O(1) bitmap scan (exact on singleton bucket, cascade
        # boundary on multi-timer bucket; never walks the linked list).
        comptime for lvl in range(1, WHEEL_LEVELS):
            var bm = self._bitmaps.unsafe_ptr().unsafe_offset(lvl)[]
            if bm != 0:
                comptime shift = UInt64(lvl * 6)
                var base = (self.current_tick >> shift) + UInt64(1)
                var start_slot = Int(base & WHEEL_SLOT_MASK)
                var rel = Self._first_set_from(bm, start_slot)
                if rel >= 0:
                    var slot = (start_slot + rel) & 63
                    var bidx = (lvl << 6) | slot
                    var head_opt = self._buckets.unsafe_ptr().unsafe_offset(
                        bidx
                    )[]
                    var cand: UInt64
                    if case .some(h) = head_opt:
                        if h[].next is None:
                            cand = h[].deadline_tick
                        else:
                            cand = (base + UInt64(rel)) << shift
                    else:
                        cand = (base + UInt64(rel)) << shift
                    if cand > MAX_WHEEL_TICK:
                        cand = MAX_WHEEL_TICK
                    if not has_best or cand < best_tick:
                        has_best = True
                        best_tick = cand

        # Overflow: O(1) cached minimum deadline tick.
        if Bool(self._overflow):
            var cand_ov = self._overflow_min_tick
            if not has_best or cand_ov < best_tick:
                has_best = True
                best_tick = cand_ov

        if not has_best:
            return None
        var due_ns = best_tick << TICK_SHIFT
        if due_ns <= now_ns:
            return UInt64(0)
        return due_ns - now_ns

    def _cascade_bucket(mut self, level: Int, slot: Int):
        var bidx = (level << 6) | slot
        var bptr = self._buckets.unsafe_ptr().unsafe_offset(bidx)
        var head = bptr[]
        bptr[] = None
        var bm_ptr = self._bitmaps.unsafe_ptr().unsafe_offset(level)
        bm_ptr[] = bm_ptr[] & ~(UInt64(1) << UInt64(slot))
        var cur = head
        while case .some(n) = cur:
            var nxt = n[].next
            n[].prev = None
            n[].next = None
            n[].active = False
            self._place_node(n)
            cur = nxt

    def _cascade_overflow(mut self):
        var head = self._overflow
        self._overflow = None
        self._overflow_min_tick = UInt64.max
        var cur = head
        while case .some(n) = cur:
            var nxt = n[].next
            n[].prev = None
            n[].next = None
            n[].active = False
            self._place_node(n)
            cur = nxt

    @staticmethod
    @inline(.always)
    def _drain_firing_list(
        wheel: MutPointer[Self, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ) -> Int:
        var fired = 0
        while True:
            var fh = wheel[]._firing_head
            guard case .some(n) = fh else:
                break
            var nxt = n[].next
            wheel[]._firing_head = nxt
            if case .some(nxt_ptr) = nxt:
                nxt_ptr[].prev = None
            n[].prev = None
            n[].next = None
            n[].active = False
            wheel[]._active_count -= 1
            fired += 1
            var hdr_opt = n[].header
            if case .some(hdr) = hdr_opt:
                var hdr_ptr = hdr
                hdr_ptr[].complete(worker, IoError.TIMED_OUT.code, 0)
        return fired

    @staticmethod
    def _advance_ptr(
        wheel: MutPointer[Self, MutUnsafeUntrackedOrigin],
        now_ns: UInt64,
        mut worker: WorkerHandle,
    ) -> Int:
        """Pointer-dispatched `advance` preventing `-O2`/`-O3` `mut self` aliasing bugs
        when timer callbacks re-entrantly invoke `wheel.cancel()` or `wheel.insert()`.
        """
        var target_tick = now_ns >> TICK_SHIFT
        var fired = 0

        if target_tick < wheel[].current_tick:
            return 0

        if wheel[]._active_count == 0:
            wheel[].current_tick = target_tick
            return 0

        # On re-entrant advance(), drain already-due siblings from `_firing_head`
        # before advancing `current_tick` so they fire in chronological order and
        # are never overwritten or orphaned.
        if Bool(wheel[]._firing_head):
            fired += Self._drain_firing_list(wheel, worker)

        while wheel[].current_tick <= target_tick:
            if wheel[]._active_count == 0:
                wheel[].current_tick = target_tick
                break

            var slot0 = Int(wheel[].current_tick & WHEEL_SLOT_MASK)
            if slot0 == 0 and wheel[].current_tick > 0:
                var slot1 = Int(
                    (wheel[].current_tick >> LEVEL1_SHIFT) & WHEEL_SLOT_MASK
                )
                if (
                    wheel[]._bitmaps.unsafe_ptr().unsafe_offset(1)[]
                    & (UInt64(1) << UInt64(slot1))
                ) != UInt64(0):
                    wheel[]._cascade_bucket(1, slot1)
                if slot1 == 0:
                    var slot2 = Int(
                        (wheel[].current_tick >> LEVEL2_SHIFT) & WHEEL_SLOT_MASK
                    )
                    if (
                        wheel[]._bitmaps.unsafe_ptr().unsafe_offset(2)[]
                        & (UInt64(1) << UInt64(slot2))
                    ) != UInt64(0):
                        wheel[]._cascade_bucket(2, slot2)
                    if slot2 == 0:
                        var slot3 = Int(
                            (wheel[].current_tick >> LEVEL3_SHIFT)
                            & WHEEL_SLOT_MASK
                        )
                        if (
                            wheel[]._bitmaps.unsafe_ptr().unsafe_offset(3)[]
                            & (UInt64(1) << UInt64(slot3))
                        ) != UInt64(0):
                            wheel[]._cascade_bucket(3, slot3)
                        if slot3 == 0 and Bool(wheel[]._overflow):
                            wheel[]._cascade_overflow()

            # Snapshot-detach slot0 before firing callbacks so delay_ns=0
            # re-insertions cannot loop unboundedly within a single advance(),
            # while still supporting O(1) sibling cancellation via _firing_head.
            var bptr = wheel[]._buckets.unsafe_ptr().unsafe_offset(slot0)
            var snap_head = bptr[]
            if Bool(snap_head):
                bptr[] = None
                var bm0_ptr = wheel[]._bitmaps.unsafe_ptr()
                bm0_ptr[] = bm0_ptr[] & ~(UInt64(1) << UInt64(slot0))
                var mark = snap_head
                var snap_tail = snap_head
                while case .some(m) = mark:
                    m[].level = FIRING_LEVEL
                    snap_tail = m
                    mark = m[].next
                if case .some(old_fh) = wheel[]._firing_head:
                    if case .some(tail_ptr) = snap_tail:
                        tail_ptr[].next = old_fh
                        old_fh[].prev = tail_ptr
                wheel[]._firing_head = snap_head

                fired += Self._drain_firing_list(wheel, worker)

                # If a callback re-inserted a delay_ns=0 timer into this slot0
                # while more ticks remain, stash it in _deferred_head until
                # current_tick reaches target_tick (still cancellable in O(1)).
                if wheel[].current_tick < target_tick and Bool(bptr[]):
                    var re_head = bptr[]
                    bptr[] = None
                    bm0_ptr[] = bm0_ptr[] & ~(UInt64(1) << UInt64(slot0))
                    while case .some(rn) = re_head:
                        var rn_next = rn[].next
                        rn[].prev = None
                        rn[].next = wheel[]._deferred_head
                        if case .some(dh) = wheel[]._deferred_head:
                            dh[].prev = rn
                        rn[].level = DEFERRED_LEVEL
                        rn[].slot = 0
                        wheel[]._deferred_head = rn
                        re_head = rn_next

            if wheel[].current_tick >= target_tick:
                break

            if wheel[]._active_count == 0:
                wheel[].current_tick = target_tick
                break

            var bm0 = wheel[]._bitmaps.unsafe_ptr()[]
            if bm0 != 0:
                var next_s0 = Int((wheel[].current_tick + 1) & WHEEL_SLOT_MASK)
                var rel0 = Self._first_set_from(bm0, next_s0)
                var next_l0 = wheel[].current_tick + UInt64(1 + rel0)
                var next_l1_boundary = (
                    wheel[].current_tick & ~WHEEL_SLOT_MASK
                ) + UInt64(WHEEL_SLOTS)
                var step_tick = (
                    next_l0 if next_l0 < next_l1_boundary else next_l1_boundary
                )
                if step_tick <= target_tick:
                    wheel[].current_tick = step_tick
                else:
                    wheel[].current_tick = target_tick
                    break
            else:
                # L0 is empty: jump empty revolutions via higher-level bitmaps.
                var bm1 = wheel[]._bitmaps.unsafe_ptr().unsafe_offset(1)[]
                var bm2 = wheel[]._bitmaps.unsafe_ptr().unsafe_offset(2)[]
                var bm3 = wheel[]._bitmaps.unsafe_ptr().unsafe_offset(3)[]
                if bm1 == 0 and bm2 == 0 and bm3 == 0:
                    if Bool(wheel[]._overflow):
                        var min_ov = wheel[]._overflow_min_tick
                        if min_ov > target_tick:
                            wheel[].current_tick = target_tick
                            if (
                                min_ov - wheel[].current_tick
                                < OVERFLOW_SPAN_TICKS
                            ):
                                wheel[]._cascade_overflow()
                            break
                        wheel[].current_tick = (
                            min_ov if min_ov
                            >= wheel[].current_tick else wheel[].current_tick
                        )
                        wheel[]._cascade_overflow()
                    else:
                        wheel[].current_tick = target_tick
                        break
                else:
                    var has_next = False
                    var next_tick: UInt64 = 0
                    if bm1 != 0:
                        var base1 = (wheel[].current_tick >> LEVEL1_SHIFT) + 1
                        var rel1 = Self._first_set_from(
                            bm1, Int(base1 & WHEEL_SLOT_MASK)
                        )
                        next_tick = (base1 + UInt64(rel1)) << LEVEL1_SHIFT
                        has_next = True
                    if bm2 != 0:
                        var base2 = (wheel[].current_tick >> LEVEL2_SHIFT) + 1
                        var rel2 = Self._first_set_from(
                            bm2, Int(base2 & WHEEL_SLOT_MASK)
                        )
                        var cand2 = (base2 + UInt64(rel2)) << LEVEL2_SHIFT
                        if not has_next or cand2 < next_tick:
                            next_tick = cand2
                            has_next = True
                    if bm3 != 0:
                        var base3 = (wheel[].current_tick >> LEVEL3_SHIFT) + 1
                        var rel3 = Self._first_set_from(
                            bm3, Int(base3 & WHEEL_SLOT_MASK)
                        )
                        var cand3 = (base3 + UInt64(rel3)) << LEVEL3_SHIFT
                        if not has_next or cand3 < next_tick:
                            next_tick = cand3
                            has_next = True
                    if Bool(wheel[]._overflow):
                        var cand_ov = (
                            (wheel[].current_tick >> UInt64(24)) + 1
                        ) << UInt64(24)
                        if not has_next or cand_ov < next_tick:
                            next_tick = cand_ov
                            has_next = True

                    if has_next and next_tick <= target_tick:
                        wheel[].current_tick = next_tick
                    else:
                        wheel[].current_tick = target_tick
                        break

        # Re-link any delay_ns=0 timers stashed mid-advance onto current_tick.
        while True:
            var dh = wheel[]._deferred_head
            guard case .some(dn) = dh else:
                break
            var dn_next = dn[].next
            wheel[]._deferred_head = dn_next
            if case .some(nxt_ptr) = dn_next:
                nxt_ptr[].prev = None
            dn[].prev = None
            dn[].next = None
            dn[].deadline_tick = wheel[].current_tick
            wheel[]._link_bucket(
                dn, 0, UInt8(wheel[].current_tick & WHEEL_SLOT_MASK)
            )

        return fired

    def advance(mut self, now_ns: UInt64, mut worker: WorkerHandle) -> Int:
        """Advances wheel to `now_ns >> TICK_SHIFT` and fires all expired timers.
        """
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](self_ptr.unsafe_bitcast[NoneType]())
        return Self._advance_ptr(self_ptr, now_ns, worker)
