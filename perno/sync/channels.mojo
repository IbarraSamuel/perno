"""Typed cross-shard channels built atop `RigtorpSpsc`, `VyukovMpscQueue`, and `DoorbellHandle`.

Exports:
  - `CoreSpscChannel[T, CAP]`: wait-free bounded SPSC channel with non-empty bitmask + doorbell wake
  - `OneshotSender[T]` / `OneshotReceiver[T]` / `OneshotChannel[T]` / `oneshot_channel`:
      single-shot channel supporting non-blocking polling, `WaitNode` / `block_on`, and P2300 `Sender`
  - `CoreMpscChannel[T]`: multi-producer single-consumer channel (slab-backed or heap-allocated)
"""

from std.atomic import Atomic
from std.memory import (
    Allocation,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import size_of

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.traits import (
    OperationState,
    Receiver,
    Send,
    SendBytes,
    Sender,
    SendInt,
    SendScalar,
    SendString,
)
from perno.core.waker import DoorbellHandle, ShardWaker, WaitNode
from perno.mem.slab import SlabAllocator
from perno.sync.mpsc import VyukovMpscNode, VyukovMpscQueue
from perno.sync.spsc import RigtorpSpsc
from perno.sys.arch import cpu_relax
from perno.sys.thread import pthread_self


# ===-----------------------------------------------------------------------===#
# Atomic Bitmask / Exchange Helpers
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _atomic_set_bit(
    target: MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin],
    bit_mask: UInt64,
):
    while True:
        var cur = target[].load[ordering=.acquire]()
        var desired = cur | bit_mask
        if target[].compare_exchange[
            success_ordering=.acquire_release,
            failure_ordering=.acquire,
        ](cur, desired):
            return


@inline(.always)
def _atomic_xchg_u8(
    target: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin], val: UInt8
) -> UInt8:
    return Atomic[UInt8]._xchg[ordering=.acquire_release](
        target.unsafe_bitcast[UInt8](), val
    )


# ===-----------------------------------------------------------------------===#
# CoreSpscChannel[T: Send, CAP: Int = 256]
# ===-----------------------------------------------------------------------===#


struct CoreSpscChannel[T: Send, CAP: Int = 256](
    Defaultable,
    Deinitable where conforms_to(T, Deinitable),
    Movable,
):
    """Wait-free bounded SPSC channel with `non_empty_senders` bitmask & `DoorbellHandle`.
    """

    var _ring: RigtorpSpsc[Self.T, Self.CAP]
    var _doorbell: Optional[DoorbellHandle]
    var _sender_bits: Optional[
        MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin]
    ]
    var _sender_bit_mask: UInt64

    def __init__(out self):
        self._ring = RigtorpSpsc[Self.T, Self.CAP]()
        self._doorbell = None
        self._sender_bits = None
        self._sender_bit_mask = 0

    def __init__(
        out self,
        doorbell: DoorbellHandle,
        sender_bits: MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin],
        sender_id: UInt8,
    ):
        self._ring = RigtorpSpsc[Self.T, Self.CAP]()
        self._doorbell = doorbell.copy()
        self._sender_bits = sender_bits
        self._sender_bit_mask = UInt64(1) << UInt64(sender_id & 63)

    def __init__(out self, *, deinit move: Self):
        self._ring = move._ring^
        self._doorbell = move._doorbell^
        self._sender_bits = move._sender_bits
        self._sender_bit_mask = move._sender_bit_mask

    def bind(
        mut self,
        doorbell: DoorbellHandle,
        sender_bits: MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin],
        sender_id: UInt8,
    ):
        """Binds consumer doorbell and `non_empty_senders` bit after construction.
        """
        self._doorbell = doorbell.copy()
        self._sender_bits = sender_bits
        self._sender_bit_mask = UInt64(1) << UInt64(sender_id & 63)

    @inline(.always)
    def bind(
        mut self,
        doorbell: DoorbellHandle,
        mut sender_bits: Atomic[UInt64],
        sender_id: UInt8,
    ):
        """Safe overload binding consumer doorbell and `sender_bits` without raw pointers.
        """
        self.bind(
            doorbell,
            Pointer(to=sender_bits).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            sender_id,
        )

    @inline(.always)
    def capacity(self) -> Int:
        return self._ring.capacity()

    @inline(.always)
    def is_empty(self) -> Bool:
        return self._ring.is_empty()

    @inline(.always)
    def len(self) -> Int:
        return self._ring.len()

    @inline(.always)
    def try_send_or_return(mut self, var item: Self.T) -> Optional[Self.T]:
        return self._ring.try_push_or_return(item^)

    @inline(.always)
    def try_send(
        mut self, var item: Self.T
    ) -> Bool where conforms_to(Self.T, Deinitable):
        return self._ring.try_push(item^)

    @inline(.always)
    def try_send_batch(
        mut self, src: Span[Self.T, _]
    ) -> Int where conforms_to(Self.T, Copyable):
        """Enqueues up to `len(src)` items with a single amortized release store.
        """
        if len(src) == 0:
            return 0
        return self._ring.try_push_batch(src.unsafe_ptr(), len(src))

    @inline(.always)
    def try_send_batch[
        mut: Bool, origin: Origin[mut=mut], //
    ](mut self, src: Pointer[Self.T, origin], n: Int) -> Int where conforms_to(
        Self.T, Copyable
    ):
        """Pointer overload forwarding directly to `RigtorpSpsc.try_push_batch`.
        """
        return self._ring.try_push_batch(src, n)

    @inline(.always)
    def send_and_wake(
        mut self, var item: Self.T
    ) -> Bool where conforms_to(Self.T, Deinitable):
        """Pushes `item`, sets sender bit in `non_empty_senders`, and wakes parked target.
        """
        if not self._ring.try_push(item^):
            return False
        if case .some(bits_ptr) = self._sender_bits:
            _atomic_set_bit(bits_ptr, self._sender_bit_mask)
        if case .some(db) = self._doorbell:
            db.ring_if_parked()
        return True

    @inline(.always)
    def send_batch_and_wake(
        mut self, src: Span[Self.T, _]
    ) -> Int where conforms_to(Self.T, Copyable):
        """Enqueues up to `len(src)` items and rings consumer doorbell once if any were sent.
        """
        if len(src) == 0:
            return 0
        var sent = self._ring.try_push_batch(src.unsafe_ptr(), len(src))
        if sent > 0:
            if case .some(bits_ptr) = self._sender_bits:
                _atomic_set_bit(bits_ptr, self._sender_bit_mask)
            if case .some(db) = self._doorbell:
                db.ring_if_parked()
        return sent

    @inline(.always)
    def try_recv(mut self) -> Optional[Self.T]:
        return self._ring.try_pop()

    @inline(.always)
    def try_recv_into(
        mut self, mut out_val: Self.T
    ) -> Bool where conforms_to(Self.T, Deinitable):
        return self._ring.try_pop_into(out_val)

    @inline(.always)
    def try_recv_batch(
        mut self, dst: Span[mut=True, Self.T, _]
    ) -> Int where conforms_to(Self.T, Deinitable):
        """Dequeues up to `len(dst)` items into `dst` with a single amortized release store.
        """
        if len(dst) == 0:
            return 0
        return self._ring.try_pop_batch(dst.unsafe_ptr(), len(dst))

    @inline(.always)
    def try_recv_batch(
        mut self, dst: MutPointer[Self.T, _], max_n: Int
    ) -> Int where conforms_to(Self.T, Deinitable):
        """Pointer overload forwarding directly to `RigtorpSpsc.try_pop_batch`.
        """
        return self._ring.try_pop_batch(dst, max_n)


# ===-----------------------------------------------------------------------===#
# Oneshot Channel (States: 0=INIT, 1=VALUE_READY, 2=WAITER_PARKED, 3=CLOSED, 4=NOTIFYING)
# ===-----------------------------------------------------------------------===#

comptime ONESHOT_INIT: UInt8 = 0
comptime ONESHOT_VALUE_READY: UInt8 = 1
comptime ONESHOT_WAITER_PARKED: UInt8 = 2
comptime ONESHOT_CLOSED: UInt8 = 3
comptime ONESHOT_NOTIFYING: UInt8 = 4

comptime _WAITER_NONE: UInt8 = 0
comptime _WAITER_WAIT_NODE: UInt8 = 1
comptime _WAITER_OP_HEADER: UInt8 = 2


comptime _OneshotOpCompleteFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin], mut WorkerHandle
) thin -> None


def _noop_oneshot_op_complete(
    op_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin], mut worker: WorkerHandle
):
    pass


def _oneshot_slot_wake_cb[
    T: Send & Deinitable
](
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """MPSC/FIFO wake trampoline embedded at offset 0 of `OneshotSlot[T]`.

    If `OneshotOpState` was already dropped before this wake node was popped,
    `op_state_ptr == 0` turns this into a safe no-op and releases the slot's
    in-flight wake refcount without touching any freed stack frame.
    """
    var slot_ptr = op.unsafe_bitcast[OneshotSlot[T]]()
    var owns_alloc = slot_ptr[].owns_alloc
    var op_addr = slot_ptr[].op_state_ptr.load[ordering=.acquire]()
    if op_addr != 0:
        var complete_fn = slot_ptr[].op_complete_fn
        complete_fn(
            MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(op_addr)
            ),
            worker,
        )
    if owns_alloc:
        _release_oneshot_slot(slot_ptr)


@align(128)
struct OneshotSlot[T: Send & Deinitable](Defaultable, Deinitable, not Movable):
    """128-byte-aligned pinned single-slot synchronization state for oneshot channels.

    `wake_hdr` sits at offset 0 so `OneshotSlot` serves directly as the intrusive
    MPSC/FIFO wake node kept alive by `refcount` even if `OneshotOpState` is dropped
    before the receiver's inbox is drained.
    """

    var wake_hdr: IntrusiveOpHeader
    var state: Atomic[UInt8]
    var refcount: Atomic[UInt8]
    var owns_alloc: Bool
    var has_val: Bool
    var waiter_kind: UInt8
    var owner_tid: UInt
    var op_state_ptr: Atomic[UInt]
    var op_complete_fn: _OneshotOpCompleteFn
    var waiter_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin]
    var waker: Optional[ShardWaker]
    var doorbell: Optional[DoorbellHandle]
    var local_worker: Optional[WorkerHandle]
    var value: MaybeUninit[Self.T]

    def __init__(out self):
        self.wake_hdr = IntrusiveOpHeader(
            OpKind.TASK, _oneshot_slot_wake_cb[Self.T], UInt32(0)
        )
        self.state = Atomic[UInt8](ONESHOT_INIT)
        self.refcount = Atomic[UInt8](0)
        self.owns_alloc = False
        self.has_val = False
        self.waiter_kind = _WAITER_NONE
        self.owner_tid = 0
        self.op_state_ptr = Atomic[UInt](0)
        self.op_complete_fn = _noop_oneshot_op_complete
        self.waiter_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=8
        )
        self.waker = None
        self.doorbell = None
        self.local_worker = None
        self.value = MaybeUninit[Self.T]()

    def __init__(
        out self,
        var waker: Optional[ShardWaker],
        owns_alloc: Bool,
        initial_refs: UInt8,
    ):
        self.wake_hdr = IntrusiveOpHeader(
            OpKind.TASK, _oneshot_slot_wake_cb[Self.T], UInt32(0)
        )
        self.state = Atomic[UInt8](ONESHOT_INIT)
        self.refcount = Atomic[UInt8](initial_refs)
        self.owns_alloc = owns_alloc
        self.has_val = False
        self.waiter_kind = _WAITER_NONE
        self.owner_tid = 0
        self.op_state_ptr = Atomic[UInt](0)
        self.op_complete_fn = _noop_oneshot_op_complete
        self.waiter_ptr = MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=8
        )
        if case .some(wk) = waker:
            self.doorbell = Optional(wk.doorbell.copy())
        else:
            self.doorbell = None
        self.waker = waker^
        self.local_worker = None
        self.value = MaybeUninit[Self.T]()

    def __deinit__(deinit self):
        if self.has_val:
            self.value.unsafe_ptr().unsafe_deinit_pointee()
        self.value^.unsafe_forget()


@inline(.always)
def _release_oneshot_slot[
    T: Send & Deinitable
](slot_ptr: MutPointer[OneshotSlot[T], MutUnsafeUntrackedOrigin]):
    if not slot_ptr[].owns_alloc:
        return
    var prev = slot_ptr[].refcount.fetch_sub[ordering=.acquire_release](
        UInt8(1)
    )
    if prev == UInt8(1):
        slot_ptr.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=slot_ptr,
                layout=Layout[OneshotSlot[T]](length=1),
            )
        )


@inline(.always)
def _load_oneshot_settled_state[
    T: Send & Deinitable
](slot_ptr: MutPointer[OneshotSlot[T], MutUnsafeUntrackedOrigin]) -> UInt8:
    """Loads `slot_ptr[].state`, waiting out the transient `ONESHOT_NOTIFYING` state.

    Guarantees that any receiver observing `ONESHOT_VALUE_READY` or `ONESHOT_CLOSED`
    (or closing/dropping the channel) cannot destroy or reuse its `WaitNode`
    until the sender has finished notifying the waiter.
    """
    var st = slot_ptr[].state.load[ordering=.acquire]()
    while st == ONESHOT_NOTIFYING:
        cpu_relax()
        st = slot_ptr[].state.load[ordering=.acquire]()
    return st


@inline(.always)
def _notify_parked_oneshot[
    T: Send & Deinitable
](
    slot_ptr: MutPointer[OneshotSlot[T], MutUnsafeUntrackedOrigin],
    final_state: UInt8,
    has_value: Bool,
) -> Bool:
    """Atomically claims `WAITER_PARKED -> NOTIFYING`, notifies waiter, then publishes `final_state`.
    """
    var expected = ONESHOT_WAITER_PARKED
    if not slot_ptr[].state.compare_exchange[
        success_ordering=.acquire_release,
        failure_ordering=.acquire,
    ](expected, ONESHOT_NOTIFYING):
        return False

    var owns_alloc = slot_ptr[].owns_alloc
    var w_kind = slot_ptr[].waiter_kind
    var w_ptr = slot_ptr[].waiter_ptr
    var wk_opt = slot_ptr[].waker.copy()
    var db_opt = slot_ptr[].doorbell.copy()
    var lw_opt = slot_ptr[].local_worker
    var owner_tid = slot_ptr[].owner_tid

    # Complete all writes to WaitNode / slot-embedded wake_hdr and doorbell BEFORE
    # publishing VALUE_READY / CLOSED so the receiver cannot UAF WaitNode or slot.
    if w_kind == _WAITER_OP_HEADER:
        var hdr_ptr = Pointer(to=slot_ptr[].wake_hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        hdr_ptr[].res = Int32(0) if has_value else IoError.CANCELED.code
        hdr_ptr[].state = OpStateCode.SUBMITTED
        if case .some(wk) = wk_opt:
            if owns_alloc:
                _ = slot_ptr[].refcount.fetch_add[ordering=.acquire_release](
                    UInt8(1)
                )
            wk.wake_header(hdr_ptr)
        elif case .some(var lw) = lw_opt:
            # Never mutate another shard's thread-confined `fifo_queue` from a
            # foreign thread; only push_fifo when provably on the receiver's thread.
            if owner_tid == pthread_self():
                if owns_alloc:
                    _ = slot_ptr[].refcount.fetch_add[
                        ordering=.acquire_release
                    ](UInt8(1))
                lw.push_fifo(hdr_ptr)
            if case .some(db) = db_opt:
                db.ring_if_parked()
        elif case .some(db) = db_opt:
            db.ring_if_parked()
    elif w_kind == _WAITER_WAIT_NODE:
        var wn_ptr = w_ptr.unsafe_bitcast[WaitNode]()
        wn_ptr[].err_code = Int32(0) if has_value else IoError.CANCELED.code
        wn_ptr[].mark_done()
        if case .some(db) = db_opt:
            db.ring_if_parked()
        elif case .some(wk) = wk_opt:
            wk.doorbell.ring_if_parked()

    slot_ptr[].state.store[ordering=.release](final_state)
    if owns_alloc:
        _release_oneshot_slot(slot_ptr)
    return True


@inline(.always)
def _send_oneshot_slot[
    T: Send & Deinitable
](slot: MutPointer[OneshotSlot[T], MutUnsafeUntrackedOrigin], var val: T):
    var owns_alloc = slot[].owns_alloc
    if slot[].state.load[ordering=.acquire]() == ONESHOT_CLOSED:
        if owns_alloc:
            _release_oneshot_slot(slot)
        return

    slot[].value.unsafe_write(val^)
    slot[].has_val = True

    var expected = ONESHOT_INIT
    if slot[].state.compare_exchange[
        success_ordering=.acquire_release,
        failure_ordering=.acquire,
    ](expected, ONESHOT_VALUE_READY):
        if owns_alloc:
            _release_oneshot_slot(slot)
        return

    if expected == ONESHOT_WAITER_PARKED:
        if _notify_parked_oneshot(slot, ONESHOT_VALUE_READY, True):
            return

    if slot[].has_val:
        slot[].has_val = False
        slot[].value.unsafe_ptr().unsafe_deinit_pointee()
    if owns_alloc:
        _release_oneshot_slot(slot)


@inline(.always)
def _close_oneshot_sender_slot[
    T: Send & Deinitable
](slot_ptr: MutPointer[OneshotSlot[T], MutUnsafeUntrackedOrigin]):
    var owns_alloc = slot_ptr[].owns_alloc
    var expected = ONESHOT_INIT
    if slot_ptr[].state.compare_exchange[
        success_ordering=.acquire_release,
        failure_ordering=.acquire,
    ](expected, ONESHOT_CLOSED):
        if owns_alloc:
            _release_oneshot_slot(slot_ptr)
        return

    if expected == ONESHOT_WAITER_PARKED:
        if _notify_parked_oneshot(slot_ptr, ONESHOT_CLOSED, False):
            return

    if owns_alloc:
        _release_oneshot_slot(slot_ptr)


@inline(.always)
def _close_oneshot_receiver_slot[
    T: Send & Deinitable
](slot_ptr: MutPointer[OneshotSlot[T], MutUnsafeUntrackedOrigin]):
    var owns_alloc = slot_ptr[].owns_alloc
    while True:
        var cur = _load_oneshot_settled_state(slot_ptr)
        if cur == ONESHOT_CLOSED:
            break
        if slot_ptr[].state.compare_exchange[
            success_ordering=.acquire_release,
            failure_ordering=.acquire,
        ](cur, ONESHOT_CLOSED):
            if cur == ONESHOT_VALUE_READY and slot_ptr[].has_val:
                slot_ptr[].has_val = False
                slot_ptr[].value.unsafe_ptr().unsafe_deinit_pointee()
            break
    if owns_alloc:
        _release_oneshot_slot(slot_ptr)


struct LocalOneshotSender[T: Send & Deinitable](Deinitable, Movable):
    """Single-use same-shard oneshot sender (explicitly `!Send`).

    Cannot be moved across OS threads; wakes same-shard receivers via
    `local_worker.push_fifo` with zero cross-shard `ShardWaker` setup.
    """

    var _slot: MutPointer[OneshotSlot[Self.T], MutUnsafeUntrackedOrigin]
    var _active: Bool

    def __init__(
        out self,
        slot: MutPointer[OneshotSlot[Self.T], MutUnsafeUntrackedOrigin],
    ):
        self._slot = slot
        self._active = True

    def __init__(out self, *, deinit move: Self):
        self._slot = move._slot
        self._active = move._active

    def send(deinit self, var val: Self.T):
        """Delivers `val` and wakes any same-shard parked receiver."""
        if not self._active:
            return
        _send_oneshot_slot(self._slot, val^)

    def close(deinit self):
        """Closes sender without delivering a value, waking any parked receiver.
        """
        if not self._active:
            return
        _close_oneshot_sender_slot(self._slot)

    def __deinit__(deinit self):
        if self._active:
            _close_oneshot_sender_slot(self._slot)


struct OneshotSender[T: Send & Deinitable](Deinitable, Movable, Send):
    """Single-use sending half of a oneshot channel (`deinit self` on `send`/`close`).
    """

    var _slot: MutPointer[OneshotSlot[Self.T], MutUnsafeUntrackedOrigin]
    var _active: Bool

    def __init__(
        out self,
        slot: MutPointer[OneshotSlot[Self.T], MutUnsafeUntrackedOrigin],
    ):
        self._slot = slot
        self._active = True

    def __init__(out self, *, deinit move: Self):
        self._slot = move._slot
        self._active = move._active

    def send(deinit self, var val: Self.T):
        """Delivers `val` atomically and wakes any parked receiver or `ShardWaker`.
        """
        if not self._active:
            return
        _send_oneshot_slot(self._slot, val^)

    def close(deinit self):
        """Closes sender without delivering a value, waking any parked receiver.
        """
        if not self._active:
            return
        _close_oneshot_sender_slot(self._slot)

    def __deinit__(deinit self):
        if self._active:
            _close_oneshot_sender_slot(self._slot)


def _oneshot_op_trampoline[
    T: Send & Deinitable,
    R: Receiver,
](
    op_ptr: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
):
    var self_ptr = op_ptr.unsafe_bitcast[OneshotOpState[T, R]]()
    self_ptr[]._complete_from_slot(worker)


struct OneshotOpState[T: Send & Deinitable, R: Receiver](
    not Movable, OperationState
):
    """Pinned P2300 `OperationState` for `OneshotReceiver[T]`.

    Uses `OneshotSlot.wake_hdr` (kept alive by slot `refcount`) as the MPSC/FIFO
    wake node and clears `OneshotSlot.op_state_ptr` in `__deinit__` so dropping
    an op-state while a cross-thread wake is queued in `mpsc_inbox` never UAFs.
    """

    var _slot: MutPointer[OneshotSlot[Self.T], MutUnsafeUntrackedOrigin]
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool
    var _has_slot: Bool
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        slot: MutPointer[OneshotSlot[Self.T], MutUnsafeUntrackedOrigin],
        var recv: Self.R,
        has_slot: Bool,
    ):
        self._slot = slot
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True
        self._has_slot = has_slot
        self._pin = None

    def _complete_from_slot(mut self, mut worker: WorkerHandle):
        self._slot[].op_state_ptr.store[ordering=.release](UInt(0))
        if not self._has_recv:
            return
        self._has_recv = False
        var recv = self._recv.unsafe_ptr().unsafe_take_pointee()
        var st = _load_oneshot_settled_state(self._slot)
        if st == ONESHOT_VALUE_READY and self._slot[].has_val:
            self._slot[].has_val = False
            var val = self._slot[].value.unsafe_ptr().unsafe_take_pointee()
            self._slot[].state.store[ordering=.release](ONESHOT_CLOSED)
            recv^.set_value(worker, val^)
        else:
            recv^.set_error(worker, IoError.CANCELED)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._pin = self_ptr.unsafe_bitcast[NoneType]()
        if not self._has_slot or not self._has_recv:
            if self._has_recv:
                self._has_recv = False
                var r = self._recv.unsafe_ptr().unsafe_take_pointee()
                r^.set_error(worker, IoError.CANCELED)
            return

        var cur = _load_oneshot_settled_state(self._slot)
        if cur == ONESHOT_VALUE_READY or cur == ONESHOT_CLOSED:
            self._complete_from_slot(worker)
            return

        self._slot[].op_complete_fn = _oneshot_op_trampoline[Self.T, Self.R]
        self._slot[].op_state_ptr.store[ordering=.release](UInt(Int(self_ptr)))
        self._slot[].waiter_kind = _WAITER_OP_HEADER
        if not Bool(self._slot[].waker):
            self._slot[].owner_tid = pthread_self()
            self._slot[].local_worker = Optional(worker)

        var expected = ONESHOT_INIT
        if self._slot[].state.compare_exchange[
            success_ordering=.acquire_release,
            failure_ordering=.acquire,
        ](expected, ONESHOT_WAITER_PARKED):
            return

        self._complete_from_slot(worker)

    def __deinit__(deinit self):
        if self._has_slot:
            self._slot[].op_state_ptr.store[ordering=.release](UInt(0))
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()
        if self._has_slot:
            _close_oneshot_receiver_slot(self._slot)


struct OneshotReceiver[T: Send & Deinitable](Deinitable, Movable, Send, Sender):
    """Receiving half of a oneshot channel (supports `try_recv`, `WaitNode`, & P2300 `Sender`).
    """

    comptime Value = Self.T
    comptime Error = IoError
    comptime OpState[R: Receiver] = OneshotOpState[Self.T, R]

    var _slot: MutPointer[OneshotSlot[Self.T], MutUnsafeUntrackedOrigin]
    var _active: Bool

    def __init__(
        out self,
        slot: MutPointer[OneshotSlot[Self.T], MutUnsafeUntrackedOrigin],
    ):
        self._slot = slot
        self._active = True

    def __init__(out self, *, deinit move: Self):
        self._slot = move._slot
        self._active = move._active

    def with_waker(var self, waker: ShardWaker) -> Self:
        if self._active:
            self._slot[].waker = Optional(waker.copy())
            self._slot[].doorbell = Optional(waker.doorbell.copy())
        return self^

    def with_doorbell(var self, doorbell: DoorbellHandle) -> Self:
        if self._active:
            self._slot[].doorbell = Optional(doorbell.copy())
        return self^

    @inline(.always)
    def is_ready(self) -> Bool:
        if not self._active:
            return False
        return _load_oneshot_settled_state(self._slot) == ONESHOT_VALUE_READY

    @inline(.always)
    def is_closed(self) -> Bool:
        if not self._active:
            return True
        return _load_oneshot_settled_state(self._slot) == ONESHOT_CLOSED

    @inline(.always)
    def try_recv(mut self) -> Optional[Self.T]:
        """Non-blocking receive; returns `Optional(val^)` if ready, else `None`.
        """
        if not self._active:
            return None
        var st = _load_oneshot_settled_state(self._slot)
        if st == ONESHOT_VALUE_READY and self._slot[].has_val:
            self._slot[].has_val = False
            var val = self._slot[].value.unsafe_ptr().unsafe_take_pointee()
            self._slot[].state.store[ordering=.release](ONESHOT_CLOSED)
            return Optional(val^)
        return None

    def attach_waiter(
        mut self,
        wait_node: MutPointer[WaitNode, MutUnsafeUntrackedOrigin],
        doorbell: Optional[DoorbellHandle] = None,
    ) -> Bool:
        """Parks `wait_node` for `block_on`/poll; returns `True` if already ready/closed.
        """
        if not self._active:
            wait_node[].err_code = IoError.CANCELED.code
            wait_node[].mark_done()
            return True
        var cur = _load_oneshot_settled_state(self._slot)
        if cur == ONESHOT_VALUE_READY or cur == ONESHOT_CLOSED:
            wait_node[].err_code = (
                Int32(0) if cur
                == ONESHOT_VALUE_READY else IoError.CANCELED.code
            )
            wait_node[].mark_done()
            return True

        if case .some(db) = doorbell:
            self._slot[].doorbell = Optional(db.copy())
        self._slot[].waiter_kind = _WAITER_WAIT_NODE
        self._slot[].waiter_ptr = wait_node.unsafe_bitcast[NoneType]()
        var expected = ONESHOT_INIT
        if self._slot[].state.compare_exchange[
            success_ordering=.acquire_release,
            failure_ordering=.acquire,
        ](expected, ONESHOT_WAITER_PARKED):
            return False

        var settled = (
            _load_oneshot_settled_state(self._slot) if expected
            == ONESHOT_NOTIFYING else expected
        )
        wait_node[].err_code = (
            Int32(0) if settled
            == ONESHOT_VALUE_READY else IoError.CANCELED.code
        )
        wait_node[].mark_done()
        return True

    def close(deinit self):
        """Closes receiver without waiting; safely discards any undelivered payload.
        """
        if not self._active:
            return
        _close_oneshot_receiver_slot(self._slot)

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        var active = self._active
        op = OneshotOpState[Self.T, R](self._slot, receiver^, active)

    def __deinit__(deinit self):
        if self._active:
            _close_oneshot_receiver_slot(self._slot)


struct OneshotChannel[T: Send & Deinitable](
    Defaultable, Deinitable, not Movable
):
    """Caller-pinned zero-heap-allocation oneshot channel container."""

    var _slot: OneshotSlot[Self.T]
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(out self):
        self._slot = OneshotSlot[Self.T](None, False, UInt8(0))
        self._pin = None

    def __init__(out self, waker: ShardWaker):
        self._slot = OneshotSlot[Self.T](
            Optional(waker.copy()), False, UInt8(0)
        )
        self._pin = None

    def split(
        mut self,
    ) -> Tuple[OneshotSender[Self.T], OneshotReceiver[Self.T]]:
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var ptr = Pointer(to=self._slot).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return (OneshotSender[Self.T](ptr), OneshotReceiver[Self.T](ptr))

    def split_local(
        mut self,
    ) -> Tuple[LocalOneshotSender[Self.T], OneshotReceiver[Self.T]]:
        """Splits into a `!Send` same-shard `LocalOneshotSender` and `OneshotReceiver`.
        """
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var ptr = Pointer(to=self._slot).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        return (LocalOneshotSender[Self.T](ptr), OneshotReceiver[Self.T](ptr))


def local_oneshot_channel[
    T: Send & Deinitable
]() -> Tuple[LocalOneshotSender[T], OneshotReceiver[T]]:
    """Allocates a refcounted same-shard oneshot returning `!Send` `LocalOneshotSender`.
    """
    var slot_ptr = alloc(Layout[OneshotSlot[T]](length=1)).unsafe_leak()

    def _init_slot() -> OneshotSlot[T]:
        return OneshotSlot[T](None, True, UInt8(2))

    slot_ptr.unsafe_write(init_with=_init_slot)
    return (LocalOneshotSender[T](slot_ptr), OneshotReceiver[T](slot_ptr))


def oneshot_channel[
    T: Send & Deinitable
](waker: ShardWaker) -> Tuple[OneshotSender[T], OneshotReceiver[T]]:
    """Allocates a refcounted `OneshotSlot[T]` bound to `waker` and returns `(tx, rx)`.
    """
    var slot_ptr = alloc(Layout[OneshotSlot[T]](length=1)).unsafe_leak()
    var wk_copy = waker.copy()
    var wk_ptr = Pointer(to=wk_copy).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _init_slot() {imm wk_ptr} -> OneshotSlot[T]:
        return OneshotSlot[T](Optional(wk_ptr[].copy()), True, UInt8(2))

    slot_ptr.unsafe_write(init_with=_init_slot)
    _ = wk_copy^
    return (OneshotSender[T](slot_ptr), OneshotReceiver[T](slot_ptr))


def oneshot_channel[
    T: Send & Deinitable
]() -> Tuple[OneshotSender[T], OneshotReceiver[T]]:
    """Allocates a standalone refcounted `OneshotSlot[T]` and returns `(tx, rx)`.
    """
    var slot_ptr = alloc(Layout[OneshotSlot[T]](length=1)).unsafe_leak()

    def _init_slot() -> OneshotSlot[T]:
        return OneshotSlot[T](None, True, UInt8(2))

    slot_ptr.unsafe_write(init_with=_init_slot)
    return (OneshotSender[T](slot_ptr), OneshotReceiver[T](slot_ptr))


# ===-----------------------------------------------------------------------===#
# CoreMpscChannel[T: Send & Deinitable]
# ===-----------------------------------------------------------------------===#


struct _MpscEnvelope[T: Send & Deinitable](not Movable):
    """Intrusive MPSC message envelope (`VyukovMpscNode` at offset 0)."""

    var node: VyukovMpscNode
    var from_slab: Bool
    var value: MaybeUninit[Self.T]

    def __init__(out self, var item: Self.T, from_slab: Bool):
        self.node = VyukovMpscNode()
        self.from_slab = from_slab
        self.value = MaybeUninit[Self.T](item^)

    def __deinit__(deinit self):
        self.value^.unsafe_forget()


@inline(.always)
def _init_mpsc_envelope[
    T: Send & Deinitable
](
    env_ptr: MutPointer[_MpscEnvelope[T], MutUnsafeUntrackedOrigin],
    var item: T,
    from_slab: Bool,
):
    var node_ptr = Pointer(to=env_ptr[].node).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _mk_node() -> VyukovMpscNode:
        return VyukovMpscNode()

    node_ptr.unsafe_write(init_with=_mk_node)
    Pointer(to=env_ptr[].from_slab).unsafe_write(from_slab)
    env_ptr[].value.unsafe_ptr().unsafe_write(item^)


struct CoreMpscChannel[T: Send & Deinitable](
    Defaultable, Deinitable, not Movable
):
    """Wait-free multi-producer single-consumer typed channel with `DoorbellHandle`.
    """

    var _queue: VyukovMpscQueue
    var _doorbell: Optional[DoorbellHandle]

    def __init__(out self):
        self._queue = VyukovMpscQueue()
        self._doorbell = None

    def __init__(out self, doorbell: DoorbellHandle):
        self._queue = VyukovMpscQueue()
        self._doorbell = Optional(doorbell.copy())

    def set_doorbell(mut self, doorbell: DoorbellHandle):
        self._doorbell = Optional(doorbell.copy())

    @inline(.always)
    def has_pending_nonblocking(self) -> Bool:
        return self._queue.has_pending_nonblocking()

    def send_and_wake(mut self, var item: Self.T) -> Bool:
        """Enqueues `item` onto the Vyukov MPSC queue and rings parked consumer doorbell.
        """
        var env_ptr = alloc(
            Layout[_MpscEnvelope[Self.T]](length=1)
        ).unsafe_leak()
        _init_mpsc_envelope(env_ptr, item^, False)
        var node_ptr = Pointer(to=env_ptr[].node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._queue.push(node_ptr)
        if case .some(db) = self._doorbell:
            db.ring_if_parked()
        return True

    def send_slab[
        STATS: Bool
    ](mut self, mut slab: SlabAllocator[STATS], var item: Self.T) -> Bool:
        """Slab-backed zero-`malloc` enqueue; falls back to `alloc` if size > 4096 B.
        """
        if size_of[_MpscEnvelope[Self.T]]() <= 4096:
            if case .some(env_ptr) = slab.alloc[_MpscEnvelope[Self.T]]():
                _init_mpsc_envelope(env_ptr, item^, True)
                var node_ptr = Pointer(to=env_ptr[].node).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                self._queue.push(node_ptr)
                if case .some(db) = self._doorbell:
                    db.ring_if_parked()
                return True
        return self.send_and_wake(item^)

    def try_recv(mut self) -> Optional[Self.T]:
        """Non-blocking consumer dequeue supporting both heap and slab envelopes.
        """
        match self._queue.try_pop():
            case .item(node_ptr):
                var env_ptr = node_ptr.unsafe_bitcast[_MpscEnvelope[Self.T]]()
                var val = env_ptr[].value.unsafe_ptr().unsafe_take_pointee()
                var is_slab = env_ptr[].from_slab
                env_ptr.unsafe_deinit_pointee()
                if is_slab:
                    SlabAllocator.free_remote_raw(
                        env_ptr.unsafe_bitcast[NoneType]()
                    )
                else:
                    dealloc(
                        Allocation(
                            unsafe_owned_ptr=env_ptr,
                            layout=Layout[_MpscEnvelope[Self.T]](length=1),
                        )
                    )
                return Optional(val^)
            case _:
                return None

    def try_recv_slab[
        STATS: Bool
    ](mut self, mut slab: SlabAllocator[STATS]) -> Optional[Self.T]:
        """Non-blocking consumer dequeue supporting both slab and heap envelopes.
        """
        match self._queue.try_pop():
            case .item(node_ptr):
                var env_ptr = node_ptr.unsafe_bitcast[_MpscEnvelope[Self.T]]()
                var is_slab = env_ptr[].from_slab
                var val = env_ptr[].value.unsafe_ptr().unsafe_take_pointee()
                env_ptr.unsafe_deinit_pointee()
                if is_slab:
                    slab.free(env_ptr.unsafe_bitcast[NoneType]())
                else:
                    dealloc(
                        Allocation(
                            unsafe_owned_ptr=env_ptr,
                            layout=Layout[_MpscEnvelope[Self.T]](length=1),
                        )
                    )
                return Optional(val^)
            case _:
                return None

    def __deinit__(deinit self):
        while True:
            match self._queue.try_pop():
                case .item(node_ptr):
                    var env_ptr = node_ptr.unsafe_bitcast[
                        _MpscEnvelope[Self.T]
                    ]()
                    var is_slab = env_ptr[].from_slab
                    env_ptr[].value.unsafe_ptr().unsafe_deinit_pointee()
                    env_ptr.unsafe_deinit_pointee()
                    if is_slab:
                        SlabAllocator.free_remote_raw(
                            env_ptr.unsafe_bitcast[NoneType]()
                        )
                    else:
                        dealloc(
                            Allocation(
                                unsafe_owned_ptr=env_ptr,
                                layout=Layout[_MpscEnvelope[Self.T]](length=1),
                            )
                        )
                case .retry_later():
                    cpu_relax()
                case .empty():
                    break
