"""32-byte ABI-locked `IntrusiveOpHeader`, `TimerNode`, and `WorkerHandle`."""

from std.memory import (
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
    Pointer,
)
from std.reflection import reflect
from std.sys import align_of, size_of

from perno.sync.mpsc import VyukovMpscNode


comptime CANCEL_TAG_BIT: UInt64 = 1


struct OpKind:
    """Operation kind discriminant stored in `IntrusiveOpHeader.op_kind`."""

    comptime NOP: UInt8 = 0
    comptime ACCEPT: UInt8 = 1
    comptime RECV: UInt8 = 2
    comptime RECV_BUFFERED: UInt8 = 3
    comptime SEND: UInt8 = 4
    comptime SEND_ZC: UInt8 = 5
    comptime CONNECT: UInt8 = 6
    comptime READ_AT: UInt8 = 7
    comptime WRITE_AT: UInt8 = 8
    comptime FSYNC: UInt8 = 9
    comptime TIMEOUT: UInt8 = 10
    comptime CANCEL: UInt8 = 11
    comptime TASK: UInt8 = 12
    comptime CLOSE: UInt8 = 13
    comptime RECV_FROM: UInt8 = 14
    comptime SEND_TO: UInt8 = 15
    comptime POLL: UInt8 = 16


struct OpStateCode:
    """State-machine discriminant stored in `IntrusiveOpHeader.state`."""

    comptime INIT: UInt8 = 0
    comptime SUBMITTED: UInt8 = 1
    comptime CANCEL_PENDING: UInt8 = 2
    comptime DONE: UInt8 = 3
    comptime WAIT_NOTIF: UInt8 = 4
    comptime DRAINING: UInt8 = 5


comptime CompleteFn = def(
    MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut WorkerHandle,
    Int32,
    UInt32,
) thin -> None


def _noop_complete_fn(
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    op[].res = res
    op[].flags = flags
    op[].state = OpStateCode.DONE


def _noop_push_fn(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
):
    pass


def _noop_schedule_timer_fn(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
    delay_ns: UInt64,
):
    pass


def _noop_cancel_timer_fn(
    shard: MutOpaquePointer[MutUntrackedOrigin],
    node: MutPointer[TimerNode, MutUntrackedOrigin],
):
    pass


struct IntrusiveOpHeader(Defaultable, not Movable):
    """Pinned 32-byte intrusive operation header (align 8, `not Movable`).

    Offset 0 is ABI-locked to `next: Optional[MutPointer[IntrusiveOpHeader, ...]]`
    (8 bytes, null niche) matching `VyukovMpscNode.next` (8 bytes, align 8) so
    any operation can be pushed onto a `VyukovMpscQueue` with zero wrappers.
    """

    var next: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var complete_fn: CompleteFn
    var res: Int32
    var flags: UInt32
    var op_kind: UInt8
    var state: UInt8
    var _pad: UInt16
    var user_tag: UInt32

    def __init__(out self):
        self.next = None
        self.complete_fn = _noop_complete_fn
        self.res = 0
        self.flags = 0
        self.op_kind = OpKind.NOP
        self.state = OpStateCode.INIT
        self._pad = 0
        self.user_tag = 0

    def __init__(
        out self,
        op_kind: UInt8,
        complete_fn: CompleteFn = _noop_complete_fn,
        user_tag: UInt32 = 0,
    ):
        self.next = None
        self.complete_fn = complete_fn
        self.res = 0
        self.flags = 0
        self.op_kind = op_kind
        self.state = OpStateCode.INIT
        self._pad = 0
        self.user_tag = user_tag

    @inline(.always)
    def reset(
        mut self,
        op_kind: UInt8 = OpKind.NOP,
        complete_fn: CompleteFn = _noop_complete_fn,
        user_tag: UInt32 = 0,
    ):
        self.next = None
        self.complete_fn = complete_fn
        self.res = 0
        self.flags = 0
        self.op_kind = op_kind
        self.state = OpStateCode.INIT
        self._pad = 0
        self.user_tag = user_tag

    @inline(.always)
    def complete(
        mut self, mut worker: WorkerHandle, res: Int32, flags: UInt32 = 0
    ):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        self.complete_fn(self_ptr, worker, res, flags)

    @inline(.always)
    def is_done(self) -> Bool:
        return self.state == OpStateCode.DONE

    @inline(.always)
    def as_mpsc_node_ptr(
        mut self,
    ) -> MutPointer[VyukovMpscNode, MutUntrackedOrigin]:
        """Casts offset-0 `next` field directly to `VyukovMpscNode`."""
        return (
            Pointer(to=self)
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[VyukovMpscNode]()
        )

    @inline(.always)
    @staticmethod
    def from_mpsc_node_ptr(
        node: MutPointer[VyukovMpscNode, MutUntrackedOrigin],
    ) -> MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]:
        """Recovers `IntrusiveOpHeader` pointer from an intrusive MPSC node."""
        return node.unsafe_bitcast[IntrusiveOpHeader]()


struct IntrusiveOpQueue(Defaultable, not Movable):
    """O(1) intrusive singly-linked FIFO queue of `IntrusiveOpHeader` nodes."""

    var _head: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var _tail: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var _len: Int

    def __init__(out self):
        self._head = None
        self._tail = None
        self._len = 0

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._len == 0

    @inline(.always)
    def len(self) -> Int:
        return self._len

    @inline(.always)
    def push_back(
        mut self, op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        op[].next = None
        if case .some(tail_ptr) = self._tail:
            tail_ptr[].next = op
        else:
            self._head = op
        self._tail = op
        self._len += 1

    @inline(.always)
    def pop_front(
        mut self,
    ) -> Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]:
        var head_opt = self._head
        if case .some(head_ptr) = head_opt:
            var next_ptr = head_ptr[].next
            head_ptr[].next = None
            self._head = next_ptr
            if not Bool(next_ptr):
                self._tail = None
            self._len -= 1
            return head_ptr
        return None


struct TimerNode(Defaultable, not Movable):
    """Pinned intrusive doubly-linked timer node for `TimingWheel` and `WithTimeout`.
    """

    var prev: Optional[MutPointer[TimerNode, MutUntrackedOrigin]]
    var next: Optional[MutPointer[TimerNode, MutUntrackedOrigin]]
    var header: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var deadline_tick: UInt64
    var level: UInt8
    var slot: UInt8
    var active: Bool

    def __init__(out self):
        self.prev = None
        self.next = None
        self.header = None
        self.deadline_tick = 0
        self.level = 0
        self.slot = 0
        self.active = False

    @inline(.always)
    def reset(mut self):
        self.prev = None
        self.next = None
        self.header = None
        self.deadline_tick = 0
        self.level = 0
        self.slot = 0
        self.active = False


struct WorkerHandle(TrivialRegisterPassable):
    """Explicit register-passed worker execution context (zero ambient TLS)."""

    var shard_ptr: MutOpaquePointer[MutUntrackedOrigin]
    var now_ns_ptr: ImmPointer[UInt64, ImmUntrackedOrigin]
    var shard_id: UInt16
    var inline_depth: UInt8
    var in_block_on: Bool
    var _is_standalone: Bool
    var push_lifo_fn: def(
        MutOpaquePointer[MutUntrackedOrigin],
        MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ) thin -> None
    var push_fifo_fn: def(
        MutOpaquePointer[MutUntrackedOrigin],
        MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    ) thin -> None
    var schedule_timer_fn: def(
        MutOpaquePointer[MutUntrackedOrigin],
        MutPointer[TimerNode, MutUntrackedOrigin],
        UInt64,
    ) thin -> None
    var cancel_timer_fn: def(
        MutOpaquePointer[MutUntrackedOrigin],
        MutPointer[TimerNode, MutUntrackedOrigin],
    ) thin -> None
    var _standalone_queue_addr: UInt

    @inline(.always)
    def __init__(
        out self,
        shard_ptr: MutOpaquePointer[MutUntrackedOrigin],
        now_ns_ptr: ImmPointer[UInt64, _],
        shard_id: UInt16,
        inline_depth: UInt8,
        in_block_on: Bool,
        push_lifo_fn: def(
            MutOpaquePointer[MutUntrackedOrigin],
            MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        ) thin -> None,
        push_fifo_fn: def(
            MutOpaquePointer[MutUntrackedOrigin],
            MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        ) thin -> None,
        schedule_timer_fn: def(
            MutOpaquePointer[MutUntrackedOrigin],
            MutPointer[TimerNode, MutUntrackedOrigin],
            UInt64,
        ) thin -> None,
        cancel_timer_fn: def(
            MutOpaquePointer[MutUntrackedOrigin],
            MutPointer[TimerNode, MutUntrackedOrigin],
        ) thin -> None,
        _is_standalone: Bool = False,
        _standalone_queue_addr: UInt = 0,
    ):
        self.shard_ptr = shard_ptr
        self.now_ns_ptr = now_ns_ptr.unsafe_origin_cast[ImmUntrackedOrigin]()
        self.shard_id = shard_id
        self.inline_depth = inline_depth
        self.in_block_on = in_block_on
        self._is_standalone = _is_standalone
        self.push_lifo_fn = push_lifo_fn
        self.push_fifo_fn = push_fifo_fn
        self.schedule_timer_fn = schedule_timer_fn
        self.cancel_timer_fn = cancel_timer_fn
        self._standalone_queue_addr = _standalone_queue_addr

    @staticmethod
    def standalone(
        now_ns_ptr: ImmPointer[UInt64, _],
        shard_id: UInt16 = 0,
    ) -> Self:
        """Creates a standalone `WorkerHandle` with local deferred trampoline support.
        """
        var imm_now = now_ns_ptr.unsafe_origin_cast[ImmUntrackedOrigin]()
        var dummy_shard = MutOpaquePointer[MutUntrackedOrigin](
            unsafe_from_address=Int(imm_now)
        )
        return Self(
            shard_ptr=dummy_shard,
            now_ns_ptr=imm_now,
            shard_id=shard_id,
            inline_depth=0,
            in_block_on=False,
            push_lifo_fn=_noop_push_fn,
            push_fifo_fn=_noop_push_fn,
            schedule_timer_fn=_noop_schedule_timer_fn,
            cancel_timer_fn=_noop_cancel_timer_fn,
            _is_standalone=True,
            _standalone_queue_addr=0,
        )

    @inline(.always)
    def now_ns(self) -> UInt64:
        return self.now_ns_ptr[]

    @inline(.always)
    def is_standalone(self) -> Bool:
        return self._is_standalone

    @inline(.always)
    def push_lifo(self, op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]):
        if self._is_standalone and self._standalone_queue_addr != 0:
            var q_ptr = MutPointer[IntrusiveOpQueue, MutUntrackedOrigin](
                unsafe_from_address=Int(self._standalone_queue_addr)
            )
            q_ptr[].push_back(op)
            return
        self.push_lifo_fn(self.shard_ptr, op)

    @inline(.always)
    def push_fifo(self, op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]):
        if self._is_standalone and self._standalone_queue_addr != 0:
            var q_ptr = MutPointer[IntrusiveOpQueue, MutUntrackedOrigin](
                unsafe_from_address=Int(self._standalone_queue_addr)
            )
            q_ptr[].push_back(op)
            return
        self.push_fifo_fn(self.shard_ptr, op)

    @inline(.always)
    def schedule_timer(
        self,
        node: MutPointer[TimerNode, MutUntrackedOrigin],
        delay_ns: UInt64,
    ):
        self.schedule_timer_fn(self.shard_ptr, node, delay_ns)

    @inline(.always)
    def cancel_timer(self, node: MutPointer[TimerNode, MutUntrackedOrigin]):
        self.cancel_timer_fn(self.shard_ptr, node)


def verify_header_abi():
    """Compile-time assertions verifying 32B `IntrusiveOpHeader` & MPSC overlay ABI.
    """
    comptime assert size_of[IntrusiveOpHeader]() == 32
    comptime assert align_of[IntrusiveOpHeader]() == 8
    comptime assert size_of[VyukovMpscNode]() == 8
    comptime assert align_of[VyukovMpscNode]() == 8
    comptime assert (
        size_of[Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]]()
        == 8
    )
    comptime assert size_of[CompleteFn]() == 8
    comptime assert (
        reflect[IntrusiveOpHeader].field_offset[name="next"]() == 0
    ), "IntrusiveOpHeader.next must sit at offset 0 for VyukovMpscNode overlay"
    comptime assert (
        reflect[VyukovMpscNode].field_offset[name="next"]() == 0
    ), "VyukovMpscNode.next must sit at offset 0"
    comptime assert (
        reflect[IntrusiveOpHeader].field_offset[name="complete_fn"]() == 8
    )
    comptime assert reflect[IntrusiveOpHeader].field_offset[name="res"]() == 16
    comptime assert (
        reflect[IntrusiveOpHeader].field_offset[name="flags"]() == 20
    )
    comptime assert (
        reflect[IntrusiveOpHeader].field_offset[name="op_kind"]() == 24
    )
    comptime assert (
        reflect[IntrusiveOpHeader].field_offset[name="state"]() == 25
    )
    comptime assert (
        reflect[IntrusiveOpHeader].field_offset[name="user_tag"]() == 28
    )
