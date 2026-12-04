"""Intrusive Vyukov wait-free MPSC queue with 8-byte `VyukovMpscNode` ABI overlay."""

from std.atomic import Atomic
from std.memory import MutPointer
from std.sys import align_of, size_of


struct VyukovMpscNode(Defaultable):
    """8-byte intrusive MPSC link node (`next: Atomic[UInt]`, 0 = null).

    ABI-locked to match offset 0 of `IntrusiveOpHeader` (8 bytes, align 8) so
    any `MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]` overlays directly.
    """

    var next: Atomic[UInt]

    @inline(.always)
    def __init__(out self):
        self.next = Atomic[UInt](0)

    @inline(.always)
    def reset(mut self):
        """Resets `next` link to null (`0`)."""
        self.next.store[ordering=.relaxed](0)


__union PopResult(Equatable, ImplicitlyCopyable, Movable):
    """Non-blocking pop outcome from `VyukovMpscQueue.try_pop()`."""

    case empty()
    case retry_later()
    case item(MutPointer[VyukovMpscNode, MutUntrackedOrigin])

    @inline(.always)
    def is_empty(self) -> Bool:
        match self:
            case .empty():
                return True
            case _:
                return False

    @inline(.always)
    def is_retry_later(self) -> Bool:
        match self:
            case .retry_later():
                return True
            case _:
                return False

    @inline(.always)
    def is_item(self) -> Bool:
        match self:
            case .item(_):
                return True
            case _:
                return False

    @inline(.always)
    def node(self) -> MutPointer[VyukovMpscNode, MutUntrackedOrigin]:
        """Returns the popped node pointer (caller must ensure `is_item()`)."""
        match self:
            case .item(ptr):
                return ptr
            case _:
                return MutPointer[VyukovMpscNode, MutUntrackedOrigin](
                    unsafe_from_address=8
                )

    @inline(.always)
    def take_item(self) -> MutPointer[VyukovMpscNode, MutUntrackedOrigin]:
        """Alias for `node()` returning the popped node pointer."""
        return self.node()

    @inline(.always)
    def node_opt(
        self,
    ) -> Optional[MutPointer[VyukovMpscNode, MutUntrackedOrigin]]:
        match self:
            case .item(ptr):
                return ptr
            case _:
                return None


@align(128)
struct _MpscTailLine(Defaultable):
    var value: Atomic[UInt]

    def __init__(out self):
        self.value = Atomic[UInt](0)


@align(128)
struct _MpscHeadLine(Defaultable, Movable):
    var value: UInt

    def __init__(out self):
        self.value = 0

    def __init__(out self, *, deinit move: Self):
        self.value = move.value


struct VyukovMpscQueue(Defaultable):
    """Intrusive wait-free multi-producer single-consumer queue.

    Uses `0` as the sentinel for `&self.stub` until first use so `__init__`
    stores no self-referential pointer. Producer `push()` is strictly wait-free
    (one `_xchg` + one `release` store); consumer `try_pop()` is non-blocking
    and returns `PopResult.retry_later()` if a producer is mid-publication.
    """

    var stub: VyukovMpscNode
    var _tail: _MpscTailLine
    var _head: _MpscHeadLine

    def __init__(out self):
        self.stub = VyukovMpscNode()
        self._tail = _MpscTailLine()
        self._head = _MpscHeadLine()

    @inline(.always)
    def _stub_addr(self) -> UInt:
        return UInt(Int(Pointer(to=self.stub)))

    @inline(.always)
    def push(mut self, node: MutPointer[VyukovMpscNode, MutUntrackedOrigin]):
        """Wait-free MPSC enqueue; safe from any producer thread."""
        node[].next.store[ordering=.relaxed](0)
        var node_addr = UInt(Int(node))
        var prev_addr = Atomic[UInt]._xchg[ordering=.acquire_release](
            Pointer(to=self._tail.value).unsafe_bitcast[UInt](),
            node_addr,
        )
        var target_addr = self._stub_addr() if prev_addr == 0 else prev_addr
        var prev_ptr = MutPointer[VyukovMpscNode, MutUntrackedOrigin](
            unsafe_from_address=Int(target_addr)
        )
        prev_ptr[].next.store[ordering=.release](node_addr)

    @inline(.always)
    def try_pop(mut self) -> PopResult:
        """Non-blocking consumer pop; returns `.empty()`, `.retry_later()`, or `.item(ptr)`.
        """
        var stub_addr = self._stub_addr()
        var head_addr = self._head.value
        if head_addr == 0:
            head_addr = stub_addr
        var head_ptr = MutPointer[VyukovMpscNode, MutUntrackedOrigin](
            unsafe_from_address=Int(head_addr)
        )
        var next_addr = head_ptr[].next.load[ordering=.acquire]()

        if head_addr == stub_addr:
            if next_addr == 0:
                var tail_addr = self._tail.value.load[ordering=.acquire]()
                if tail_addr == 0 or tail_addr == stub_addr:
                    return .empty()
                return .retry_later()
            self._head.value = next_addr
            head_addr = next_addr
            head_ptr = MutPointer[VyukovMpscNode, MutUntrackedOrigin](
                unsafe_from_address=Int(head_addr)
            )
            next_addr = head_ptr[].next.load[ordering=.acquire]()

        if next_addr != 0:
            self._head.value = next_addr
            return .item(head_ptr)

        var tail_addr = self._tail.value.load[ordering=.acquire]()
        var effective_tail = stub_addr if tail_addr == 0 else tail_addr
        if head_addr != effective_tail:
            return .retry_later()

        self.push(
            MutPointer[VyukovMpscNode, MutUntrackedOrigin](
                unsafe_from_address=Int(stub_addr)
            )
        )
        next_addr = head_ptr[].next.load[ordering=.acquire]()
        if next_addr != 0:
            self._head.value = next_addr
            return .item(head_ptr)

        return .retry_later()

    @inline(.always)
    def has_pending_nonblocking(self) -> Bool:
        """Returns `True` if any item OR an in-flight producer push exists.

        Used before parking in Step I.3 so `RETRY_LATER` is treated as non-empty
        and the shard never parks over an in-flight `next` publication gap or a
        single remaining real node (`head == tail != stub`).
        """
        var stub_addr = self._stub_addr()
        var head_addr = self._head.value
        var effective_head = stub_addr if head_addr == 0 else head_addr
        if effective_head != stub_addr:
            return True
        var tail_addr = self._tail.value.load[ordering=.acquire]()
        var effective_tail = stub_addr if tail_addr == 0 else tail_addr
        if effective_head != effective_tail:
            return True
        var head_ptr = MutPointer[VyukovMpscNode, MutUntrackedOrigin](
            unsafe_from_address=Int(effective_head)
        )
        return head_ptr[].next.load[ordering=.acquire]() != 0


def verify_mpsc_abi():
    """Compile-time assertions verifying `VyukovMpscNode`, `PopResult`, & cache-line ABI.
    """
    comptime assert size_of[VyukovMpscNode]() == 8
    comptime assert align_of[VyukovMpscNode]() == 8
    comptime assert size_of[PopResult]() == 16
    comptime assert size_of[_MpscTailLine]() == 128
    comptime assert align_of[_MpscTailLine]() == 128
    comptime assert size_of[_MpscHeadLine]() == 128
    comptime assert align_of[_MpscHeadLine]() == 128
