"""128-byte cache-line-isolated Rigtorp wait-free SPSC ring buffer."""

from std.atomic import Atomic, Ordering
from std.builtin.rebind import downcast
from std.collections import Array
from std.memory import MaybeUninit, forget_deinit
from std.sys import align_of, size_of


@inline(.always)
def _spsc_copy_elem[
    T: Movable, src_mut: Bool, src_origin: Origin[mut=src_mut], //
](
    dst_slot: MutPointer[T, _],
    src_elem: Pointer[T, src_origin],
) where conforms_to(T, Copyable):
    var item_copy = src_elem.unsafe_bitcast[downcast[T, Copyable]]()[].copy()
    dst_slot.unsafe_write(
        Pointer(to=item_copy).unsafe_bitcast[T]().unsafe_take_pointee()
    )
    forget_deinit(item_copy^)


@inline(.always)
def _spsc_pop_elem[
    T: Movable,
](
    src_slot: MutPointer[T, _],
    dst_elem: MutPointer[T, _],
) where conforms_to(
    T, Deinitable
):
    var val = src_slot.unsafe_take_pointee()
    dst_elem.unsafe_bitcast[downcast[T, Deinitable]]().unsafe_deinit_pointee()
    dst_elem.unsafe_write(val^)


@align(128)
struct _SpscProducerLine(Defaultable, Movable):
    """Producer-owned cache line (128B aligned & sized)."""

    var tail: Atomic[UInt64]
    var cached_head: UInt64

    def __init__(out self):
        self.tail = Atomic[UInt64](0)
        self.cached_head = 0

    def __init__(out self, *, deinit move: Self):
        self.tail = Atomic[UInt64](move.tail.load[ordering=Ordering.relaxed]())
        self.cached_head = move.cached_head


@align(128)
struct _SpscConsumerLine(Defaultable, Movable):
    """Consumer-owned cache line (128B aligned & sized)."""

    var head: Atomic[UInt64]
    var cached_tail: UInt64

    def __init__(out self):
        self.head = Atomic[UInt64](0)
        self.cached_tail = 0

    def __init__(out self, *, deinit move: Self):
        self.head = Atomic[UInt64](move.head.load[ordering=Ordering.relaxed]())
        self.cached_tail = move.cached_tail


@align(128)
struct _SpscSlotStorage[T: Movable, CAP: Int](Defaultable, Movable):
    """128B-aligned uninitialized ring storage for `RigtorpSpsc`."""

    var slots: Array[MaybeUninit[Self.T], Self.CAP]

    def __init__(out self):
        self.slots = Array[MaybeUninit[Self.T], Self.CAP](uninitialized=True)

    def __init__(out self, *, deinit move: Self):
        self.slots = Array[MaybeUninit[Self.T], Self.CAP](uninitialized=True)
        forget_deinit(move.slots^)

    def __deinit__(deinit self):
        forget_deinit(self.slots^)

    @inline(.always)
    def slot_ptr(mut self, idx: Int) -> MutPointer[Self.T, origin_of(self)]:
        return (
            self.slots.unsafe_ptr().unsafe_offset(idx).unsafe_bitcast[Self.T]()
        )


struct RigtorpSpsc[T: Movable, CAP: Int = 256](
    Defaultable,
    Deinitable where conforms_to(T, Deinitable),
    Movable,
):
    """Wait-free single-producer single-consumer bounded ring buffer.

    Uses 128-byte cache-line isolation between producer (`tail`, `cached_head`),
    consumer (`head`, `cached_tail`), and element storage, with pure
    `Ordering.acquire` / `Ordering.release` synchronization (zero RMWs).

    Parameters:
        T: Element type (`Movable`).
        CAP: Power-of-two capacity (`>= 2`, default `256`).
    """

    var _prod: _SpscProducerLine
    var _cons: _SpscConsumerLine
    var _storage: _SpscSlotStorage[Self.T, Self.CAP]

    def __init__(out self):
        comptime assert (
            Self.CAP >= 2 and (Self.CAP & (Self.CAP - 1)) == 0
        ), "RigtorpSpsc CAP must be a power of 2 >= 2"
        self._prod = _SpscProducerLine()
        self._cons = _SpscConsumerLine()
        self._storage = _SpscSlotStorage[Self.T, Self.CAP]()

    def __init__(out self, *, deinit move: Self):
        var h = move._cons.head.load[ordering=Ordering.relaxed]()
        var t = move._prod.tail.load[ordering=Ordering.relaxed]()
        self._prod = move._prod^
        self._cons = move._cons^
        self._storage = _SpscSlotStorage[Self.T, Self.CAP]()
        var cur = h
        while cur != t:
            var idx = Int(cur & UInt64(Self.CAP - 1))
            self._storage.slot_ptr(idx).unsafe_write(
                move._storage.slot_ptr(idx).unsafe_take_pointee()
            )
            cur += 1
        _ = move._storage^

    @inline(.always)
    def capacity(self) -> Int:
        """Returns the ring buffer capacity."""
        return Self.CAP

    @inline(.always)
    def is_empty(self) -> Bool:
        """Returns `True` if the ring currently appears empty."""
        var h = self._cons.head.load[ordering=Ordering.acquire]()
        var t = self._prod.tail.load[ordering=Ordering.acquire]()
        return h == t

    @inline(.always)
    def len(self) -> Int:
        """Returns the approximate number of queued elements (wraparound-safe).
        """
        var t = self._prod.tail.load[ordering=Ordering.acquire]()
        var h = self._cons.head.load[ordering=Ordering.acquire]()
        var diff = t - h
        if diff > UInt64(Self.CAP):
            return 0
        return Int(diff)

    @inline(.always)
    def try_push_or_return(mut self, var item: Self.T) -> Optional[Self.T]:
        """Attempts to enqueue `item`; returns `Optional(item^)` if full, `None` on success.
        """
        var t = self._prod.tail.load[ordering=Ordering.relaxed]()
        var next_t = t + 1
        if next_t - self._prod.cached_head > UInt64(Self.CAP):
            var h = self._cons.head.load[ordering=Ordering.acquire]()
            if next_t - h > UInt64(Self.CAP):
                return Optional(item^)
            self._prod.cached_head = h
        var idx = Int(t & UInt64(Self.CAP - 1))
        self._storage.slot_ptr(idx).unsafe_write(item^)
        self._prod.tail.store[ordering=Ordering.release](next_t)
        return None

    @inline(.always)
    def try_push(
        mut self, var item: Self.T
    ) -> Bool where conforms_to(Self.T, Deinitable):
        """Enqueues `item` if space is available; returns `False` (and drops `item`) if full.
        """
        var t = self._prod.tail.load[ordering=Ordering.relaxed]()
        var next_t = t + 1
        if next_t - self._prod.cached_head > UInt64(Self.CAP):
            var h = self._cons.head.load[ordering=Ordering.acquire]()
            if next_t - h > UInt64(Self.CAP):
                _ = (
                    Pointer(to=item)
                    .unsafe_bitcast[downcast[Self.T, Deinitable]]()
                    .unsafe_take_pointee()
                )
                forget_deinit(item^)
                return False
            self._prod.cached_head = h
        var idx = Int(t & UInt64(Self.CAP - 1))
        self._storage.slot_ptr(idx).unsafe_write(item^)
        self._prod.tail.store[ordering=Ordering.release](next_t)
        return True

    @inline(.always)
    def try_pop(mut self) -> Optional[Self.T]:
        """Dequeues and returns the next element, or `None` if empty."""
        var h = self._cons.head.load[ordering=Ordering.relaxed]()
        if h == self._cons.cached_tail:
            var t = self._prod.tail.load[ordering=Ordering.acquire]()
            if h == t:
                return None
            self._cons.cached_tail = t
        var idx = Int(h & UInt64(Self.CAP - 1))
        var val = self._storage.slot_ptr(idx).unsafe_take_pointee()
        self._cons.head.store[ordering=Ordering.release](h + 1)
        return val^

    @inline(.always)
    def try_pop_into(
        mut self, mut out_val: Self.T
    ) -> Bool where conforms_to(Self.T, Deinitable):
        """Dequeues directly into `out_val` (zero `Optional` tag overhead); returns `False` if empty.
        """
        var h = self._cons.head.load[ordering=Ordering.relaxed]()
        if h == self._cons.cached_tail:
            var t = self._prod.tail.load[ordering=Ordering.acquire]()
            if h == t:
                return False
            self._cons.cached_tail = t
        var idx = Int(h & UInt64(Self.CAP - 1))
        var val = self._storage.slot_ptr(idx).unsafe_take_pointee()
        self._cons.head.store[ordering=Ordering.release](h + 1)
        var dst_ptr = Pointer(to=out_val)
        dst_ptr.unsafe_bitcast[
            downcast[Self.T, Deinitable]
        ]().unsafe_deinit_pointee()
        dst_ptr.unsafe_write(val^)
        return True

    @inline(.always)
    def try_push_batch[
        mut: Bool, origin: Origin[mut=mut], //
    ](mut self, src: Pointer[Self.T, origin], n: Int) -> Int where conforms_to(
        Self.T, Copyable
    ):
        """Enqueues up to `n` copied items from `src` with a single amortized release store.
        """
        if n <= 0:
            return 0
        var t = self._prod.tail.load[ordering=Ordering.relaxed]()
        var avail = Int(UInt64(Self.CAP) - (t - self._prod.cached_head))
        if avail < n:
            var h = self._cons.head.load[ordering=Ordering.acquire]()
            var new_avail = Int(UInt64(Self.CAP) - (t - h))
            if new_avail <= 0:
                return 0
            self._prod.cached_head = h
            avail = new_avail
        var count = n if n < avail else avail
        comptime MASK = UInt64(Self.CAP - 1)
        var base = self._storage.slot_ptr(0)
        var i = 0
        while i + 4 <= count:
            var idx0 = Int((t + UInt64(i)) & MASK)
            var idx1 = Int((t + UInt64(i + 1)) & MASK)
            var idx2 = Int((t + UInt64(i + 2)) & MASK)
            var idx3 = Int((t + UInt64(i + 3)) & MASK)
            _spsc_copy_elem(base.unsafe_offset(idx0), src.unsafe_offset(i))
            _spsc_copy_elem(base.unsafe_offset(idx1), src.unsafe_offset(i + 1))
            _spsc_copy_elem(base.unsafe_offset(idx2), src.unsafe_offset(i + 2))
            _spsc_copy_elem(base.unsafe_offset(idx3), src.unsafe_offset(i + 3))
            i += 4
        while i < count:
            _spsc_copy_elem(
                base.unsafe_offset(Int((t + UInt64(i)) & MASK)),
                src.unsafe_offset(i),
            )
            i += 1
        self._prod.tail.store[ordering=Ordering.release](t + UInt64(count))
        return count

    @inline(.always)
    def try_pop_batch(
        mut self, dst: MutPointer[Self.T, _], max_n: Int
    ) -> Int where conforms_to(Self.T, Deinitable):
        """Dequeues up to `max_n` items into `dst` with a single amortized release store.
        """
        if max_n <= 0:
            return 0
        var h = self._cons.head.load[ordering=Ordering.relaxed]()
        var avail = Int(self._cons.cached_tail - h)
        if avail < max_n:
            var t = self._prod.tail.load[ordering=Ordering.acquire]()
            var new_avail = Int(t - h)
            if new_avail <= 0:
                return 0
            self._cons.cached_tail = t
            avail = new_avail
        var count = max_n if max_n < avail else avail
        comptime MASK = UInt64(Self.CAP - 1)
        var base = self._storage.slot_ptr(0)
        var i = 0
        while i + 4 <= count:
            var idx0 = Int((h + UInt64(i)) & MASK)
            var idx1 = Int((h + UInt64(i + 1)) & MASK)
            var idx2 = Int((h + UInt64(i + 2)) & MASK)
            var idx3 = Int((h + UInt64(i + 3)) & MASK)
            _spsc_pop_elem(base.unsafe_offset(idx0), dst.unsafe_offset(i))
            _spsc_pop_elem(base.unsafe_offset(idx1), dst.unsafe_offset(i + 1))
            _spsc_pop_elem(base.unsafe_offset(idx2), dst.unsafe_offset(i + 2))
            _spsc_pop_elem(base.unsafe_offset(idx3), dst.unsafe_offset(i + 3))
            i += 4
        while i < count:
            _spsc_pop_elem(
                base.unsafe_offset(Int((h + UInt64(i)) & MASK)),
                dst.unsafe_offset(i),
            )
            i += 1
        self._cons.head.store[ordering=Ordering.release](h + UInt64(count))
        return count

    def __deinit__(deinit self):
        comptime if conforms_to(Self.T, Deinitable):
            var h = self._cons.head.load[ordering=Ordering.relaxed]()
            var t = self._prod.tail.load[ordering=Ordering.relaxed]()
            while h != t:
                var idx = Int(h & UInt64(Self.CAP - 1))
                _ = (
                    self._storage.slot_ptr(idx)
                    .unsafe_bitcast[downcast[Self.T, Deinitable]]()
                    .unsafe_take_pointee()
                )
                h += 1


def verify_spsc_abi():
    """Compile-time assertions verifying 128-byte cache-line isolation in `RigtorpSpsc`.
    """
    comptime assert size_of[_SpscProducerLine]() == 128
    comptime assert align_of[_SpscProducerLine]() == 128
    comptime assert size_of[_SpscConsumerLine]() == 128
    comptime assert align_of[_SpscConsumerLine]() == 128
    comptime assert align_of[RigtorpSpsc[UInt64, 256]]() == 128
