"""32-byte ABI-locked `IntrusiveOpHeader`, `TimerNode`, and `WorkerHandle`."""

from std.collections import OptionalReg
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


enum OpKind(Equatable, TrivialRegisterPassable, Writable):
    """Operation kind discriminant stored in `IntrusiveOpHeader.op_kind`."""

    case NOP
    case ACCEPT
    case RECV
    case RECV_BUFFERED
    case SEND
    case SEND_ZC
    case CONNECT
    case READ_AT
    case WRITE_AT
    case FSYNC
    case TIMEOUT
    case CANCEL
    case TASK
    case CLOSE
    case RECV_FROM
    case SEND_TO
    case POLL

    @inline(.always)
    def raw_value(self) -> UInt8:
        return UInt8(self._get_enum_discriminant())

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .NOP:
                writer.write("OpKind.NOP")
            case .ACCEPT:
                writer.write("OpKind.ACCEPT")
            case .RECV:
                writer.write("OpKind.RECV")
            case .RECV_BUFFERED:
                writer.write("OpKind.RECV_BUFFERED")
            case .SEND:
                writer.write("OpKind.SEND")
            case .SEND_ZC:
                writer.write("OpKind.SEND_ZC")
            case .CONNECT:
                writer.write("OpKind.CONNECT")
            case .READ_AT:
                writer.write("OpKind.READ_AT")
            case .WRITE_AT:
                writer.write("OpKind.WRITE_AT")
            case .FSYNC:
                writer.write("OpKind.FSYNC")
            case .TIMEOUT:
                writer.write("OpKind.TIMEOUT")
            case .CANCEL:
                writer.write("OpKind.CANCEL")
            case .TASK:
                writer.write("OpKind.TASK")
            case .CLOSE:
                writer.write("OpKind.CLOSE")
            case .RECV_FROM:
                writer.write("OpKind.RECV_FROM")
            case .SEND_TO:
                writer.write("OpKind.SEND_TO")
            case .POLL:
                writer.write("OpKind.POLL")


enum OpStateCode(Equatable, TrivialRegisterPassable, Writable):
    """State-machine discriminant stored in `IntrusiveOpHeader.state`."""

    case INIT
    case SUBMITTED
    case CANCEL_PENDING
    case DONE
    case WAIT_NOTIF
    case DRAINING

    @inline(.always)
    def raw_value(self) -> UInt8:
        return UInt8(self._get_enum_discriminant())

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .INIT:
                writer.write("OpStateCode.INIT")
            case .SUBMITTED:
                writer.write("OpStateCode.SUBMITTED")
            case .CANCEL_PENDING:
                writer.write("OpStateCode.CANCEL_PENDING")
            case .DONE:
                writer.write("OpStateCode.DONE")
            case .WAIT_NOTIF:
                writer.write("OpStateCode.WAIT_NOTIF")
            case .DRAINING:
                writer.write("OpStateCode.DRAINING")


comptime CompleteFn = def(
    MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut WorkerHandle,
    Int32,
    UInt32,
) thin -> None


def _noop_complete_fn(
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    op[].res = res
    op[].flags = flags
    op[].state = OpStateCode.DONE


def _noop_push_fn(
    shard: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
):
    pass


def _noop_schedule_timer_fn(
    shard: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
    delay_ns: UInt64,
):
    pass


comptime WakeRemoteFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin],
    MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
) thin -> None


def _noop_cancel_timer_fn(
    shard: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
):
    pass


def _noop_wake_remote_fn(
    shard: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
):
    pass


struct IntrusiveOpHeader(Defaultable, not Movable):
    """Pinned 32-byte intrusive operation header (align 8, `not Movable`).

    Offset 0 is ABI-locked to `next: Optional[MutPointer[IntrusiveOpHeader, ...]]`
    (8 bytes, null niche) matching `VyukovMpscNode.next` (8 bytes, align 8) so
    any operation can be pushed onto a `VyukovMpscQueue` with zero wrappers.
    """

    var next: Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]]
    var complete_fn: CompleteFn
    var res: Int32
    var flags: UInt32
    var op_kind: OpKind
    var state: OpStateCode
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
        op_kind: OpKind,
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
        op_kind: OpKind = OpKind.NOP,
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
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.complete_fn(self_ptr, worker, res, flags)

    @inline(.always)
    def is_done(self) -> Bool:
        return self.state == OpStateCode.DONE

    @inline(.always)
    def as_mpsc_node_ptr(
        mut self,
    ) -> MutPointer[VyukovMpscNode, MutUnsafeUntrackedOrigin]:
        """Casts offset-0 `next` field directly to `VyukovMpscNode`."""
        return (
            Pointer(to=self)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            .unsafe_bitcast[VyukovMpscNode]()
        )

    @inline(.always)
    @staticmethod
    def from_mpsc_node_ptr(
        node: MutPointer[VyukovMpscNode, MutUnsafeUntrackedOrigin],
    ) -> MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]:
        """Recovers `IntrusiveOpHeader` pointer from an intrusive MPSC node."""
        return node.unsafe_bitcast[IntrusiveOpHeader]()


struct IntrusiveOpQueue(Defaultable, not Movable):
    """O(1) intrusive singly-linked FIFO queue of `IntrusiveOpHeader` nodes."""

    var _head: Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]]
    var _tail: Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]]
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
        mut self, op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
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
    ) -> Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]]:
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

    var prev: Optional[MutPointer[TimerNode, MutUnsafeUntrackedOrigin]]
    var next: Optional[MutPointer[TimerNode, MutUnsafeUntrackedOrigin]]
    var header: Optional[
        MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ]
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

    var shard_ptr: OptionalReg[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var now_ns_ptr: OptionalReg[ImmPointer[UInt64, ImmUnsafeUntrackedOrigin]]
    var shard_id: UInt16
    var inline_depth: UInt8
    var in_block_on: Bool
    var _is_standalone: Bool
    var _has_wake_remote: Bool
    var _has_standalone_queue: Bool
    var push_lifo_fn: def(
        MutOpaquePointer[MutUnsafeUntrackedOrigin],
        MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ) thin -> None
    var push_fifo_fn: def(
        MutOpaquePointer[MutUnsafeUntrackedOrigin],
        MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ) thin -> None
    var schedule_timer_fn: def(
        MutOpaquePointer[MutUnsafeUntrackedOrigin],
        MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
        UInt64,
    ) thin -> None
    var cancel_timer_fn: def(
        MutOpaquePointer[MutUnsafeUntrackedOrigin],
        MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
    ) thin -> None
    var wake_remote_fn: WakeRemoteFn

    @inline(.always)
    def __init__(
        out self,
        shard_ptr: OptionalReg[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
        now_ns_ptr: ImmPointer[UInt64, _],
        shard_id: UInt16,
        inline_depth: UInt8,
        in_block_on: Bool,
        push_lifo_fn: def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        ) thin -> None,
        push_fifo_fn: def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        ) thin -> None,
        schedule_timer_fn: def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
            UInt64,
        ) thin -> None,
        cancel_timer_fn: def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
        ) thin -> None,
        _is_standalone: Bool = False,
        wake_remote_fn: Optional[WakeRemoteFn] = None,
    ):
        self.shard_ptr = shard_ptr
        self.now_ns_ptr = OptionalReg(
            now_ns_ptr.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        self.shard_id = shard_id
        self.inline_depth = inline_depth
        self.in_block_on = in_block_on
        self._is_standalone = _is_standalone
        self._has_standalone_queue = False
        self.push_lifo_fn = push_lifo_fn
        self.push_fifo_fn = push_fifo_fn
        self.schedule_timer_fn = schedule_timer_fn
        self.cancel_timer_fn = cancel_timer_fn
        if case .some(wfn) = wake_remote_fn:
            self.wake_remote_fn = wfn
            self._has_wake_remote = True
        else:
            self.wake_remote_fn = _noop_wake_remote_fn
            self._has_wake_remote = False

    @inline(.always)
    def __init__(
        out self,
        shard_ptr: OptionalReg[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
        now_ns_ptr: OptionalReg[ImmPointer[UInt64, ImmUnsafeUntrackedOrigin]],
        shard_id: UInt16,
        inline_depth: UInt8,
        in_block_on: Bool,
        push_lifo_fn: def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        ) thin -> None,
        push_fifo_fn: def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        ) thin -> None,
        schedule_timer_fn: def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
            UInt64,
        ) thin -> None,
        cancel_timer_fn: def(
            MutOpaquePointer[MutUnsafeUntrackedOrigin],
            MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
        ) thin -> None,
        _is_standalone: Bool = False,
        wake_remote_fn: Optional[WakeRemoteFn] = None,
    ):
        self.shard_ptr = shard_ptr
        self.now_ns_ptr = now_ns_ptr
        self.shard_id = shard_id
        self.inline_depth = inline_depth
        self.in_block_on = in_block_on
        self._is_standalone = _is_standalone
        self._has_standalone_queue = False
        self.push_lifo_fn = push_lifo_fn
        self.push_fifo_fn = push_fifo_fn
        self.schedule_timer_fn = schedule_timer_fn
        self.cancel_timer_fn = cancel_timer_fn
        if case .some(wfn) = wake_remote_fn:
            self.wake_remote_fn = wfn
            self._has_wake_remote = True
        else:
            self.wake_remote_fn = _noop_wake_remote_fn
            self._has_wake_remote = False

    @staticmethod
    def standalone(
        now_ns_ptr: ImmPointer[UInt64, _],
        shard_id: UInt16 = 0,
    ) -> Self:
        """Creates a standalone `WorkerHandle` with local deferred trampoline support.
        """
        var imm_now = now_ns_ptr.unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        return Self(
            shard_ptr=None,
            now_ns_ptr=OptionalReg(imm_now),
            shard_id=shard_id,
            inline_depth=0,
            in_block_on=False,
            push_lifo_fn=_noop_push_fn,
            push_fifo_fn=_noop_push_fn,
            schedule_timer_fn=_noop_schedule_timer_fn,
            cancel_timer_fn=_noop_cancel_timer_fn,
            _is_standalone=True,
        )

    @staticmethod
    def standalone(
        shard_id: UInt16 = 0,
    ) -> Self:
        """Creates an unbound standalone `WorkerHandle` with no clock or shard pointer.
        """
        return Self(
            shard_ptr=None,
            now_ns_ptr=OptionalReg[
                ImmPointer[UInt64, ImmUnsafeUntrackedOrigin]
            ](None),
            shard_id=shard_id,
            inline_depth=0,
            in_block_on=False,
            push_lifo_fn=_noop_push_fn,
            push_fifo_fn=_noop_push_fn,
            schedule_timer_fn=_noop_schedule_timer_fn,
            cancel_timer_fn=_noop_cancel_timer_fn,
            _is_standalone=True,
        )

    @inline(.always)
    def now_ns(self) -> UInt64:
        if case .some(p) = self.now_ns_ptr:
            return p[]
        return UInt64(0)

    @inline(.always)
    def is_standalone(self) -> Bool:
        return self._is_standalone

    @inline(.always)
    def push_lifo(
        self, op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ):
        if case .some(sp) = self.shard_ptr:
            self.push_lifo_fn(sp, op)

    @inline(.always)
    def push_fifo(
        self, op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ):
        if case .some(sp) = self.shard_ptr:
            self.push_fifo_fn(sp, op)

    @inline(.always)
    def schedule_timer(
        self,
        node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin],
        delay_ns: UInt64,
    ):
        if case .some(sp) = self.shard_ptr:
            self.schedule_timer_fn(sp, node, delay_ns)

    @inline(.always)
    def cancel_timer(
        self, node: MutPointer[TimerNode, MutUnsafeUntrackedOrigin]
    ):
        if case .some(sp) = self.shard_ptr:
            self.cancel_timer_fn(sp, node)

    @inline(.always)
    def can_wake_remote(self) -> Bool:
        """Returns `True` if this handle supports thread-safe cross-shard MPSC marshaling.
        """
        return self._has_wake_remote

    @inline(.always)
    def wake_remote(
        self, op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ) -> Bool:
        """Enqueues `op` onto the owning shard's MPSC inbox + rings doorbell if parked.

        Thread-safe (`Send`-callable from foreign threads); returns `False` on
        standalone/test handles without an MPSC inbox.
        """
        if self._has_wake_remote:
            if case .some(sp) = self.shard_ptr:
                self.wake_remote_fn(sp, op)
                return True
        return False


def verify_header_abi():
    """Compile-time assertions verifying 32B `IntrusiveOpHeader` & MPSC overlay ABI.
    """
    comptime assert size_of[OpKind]() == 1
    comptime assert size_of[OpStateCode]() == 1
    comptime assert size_of[IntrusiveOpHeader]() == 32
    comptime assert align_of[IntrusiveOpHeader]() == 8
    comptime assert size_of[WorkerHandle]() == 64
    comptime assert align_of[WorkerHandle]() == 8
    comptime assert (
        size_of[OptionalReg[MutOpaquePointer[MutUnsafeUntrackedOrigin]]]() == 8
    )
    comptime assert (
        size_of[OptionalReg[ImmPointer[UInt64, ImmUnsafeUntrackedOrigin]]]()
        == 8
    )
    comptime assert size_of[VyukovMpscNode]() == 8
    comptime assert align_of[VyukovMpscNode]() == 8
    comptime assert (
        size_of[
            Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]]
        ]()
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
