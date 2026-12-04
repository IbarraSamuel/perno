"""Cross-shard P2300 `ScheduleOn` sender and non-reentrant `block_on` pump loops."""

from std.atomic import Atomic, Ordering
from std.builtin.rebind import downcast
from std.memory import (
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    forget_deinit,
)

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.traits import OperationState, Receiver, Sender
from perno.core.trampoline import run_or_defer
from perno.core.waker import DoorbellHandle, ShardWaker, WaitNode
from perno.proactor.traits import Proactor
from perno.sched.worker import CoreShard, ShardSpscRing


# ===-----------------------------------------------------------------------===#
# ScheduleOn Cross-Shard Sender
# ===-----------------------------------------------------------------------===#


def _schedule_on_complete_cb[
    R: Receiver
](
    op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var self_ptr = op.unsafe_bitcast[ScheduleOnOp[R]]()
    self_ptr[]._complete(worker)


struct ScheduleOnOp[R: Receiver](not Movable, OperationState):
    """Pinned `OperationState` transferring execution to a target `CoreShard`.
    """

    var header: IntrusiveOpHeader
    var _waker: ShardWaker
    var _target_spsc: Optional[MutPointer[ShardSpscRing, MutUntrackedOrigin]]
    var _target_non_empty: Optional[
        MutPointer[Atomic[UInt64], MutUntrackedOrigin]
    ]
    var _doorbell: Optional[DoorbellHandle]
    var _src_shard_id: UInt16
    var _target_shard_id: UInt16
    var _force_remote: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool
    var _pin: Optional[MutOpaquePointer[MutUntrackedOrigin]]

    def __init__(
        out self,
        waker: ShardWaker,
        target_shard_id: UInt16,
        target_spsc: Optional[MutPointer[ShardSpscRing, MutUntrackedOrigin]],
        target_non_empty: Optional[
            MutPointer[Atomic[UInt64], MutUntrackedOrigin]
        ],
        doorbell: Optional[DoorbellHandle],
        src_shard_id: UInt16,
        force_remote: Bool,
        var recv: Self.R,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK, _schedule_on_complete_cb[Self.R], UInt32(0)
        )
        self._waker = waker.copy()
        self._target_spsc = target_spsc
        self._target_non_empty = target_non_empty
        self._doorbell = doorbell.copy()
        self._src_shard_id = src_shard_id
        self._target_shard_id = target_shard_id
        self._force_remote = force_remote
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True
        self._pin = None

    def _complete(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        self.header.state = OpStateCode.DONE
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        r^.set_value(worker, None)

    def start(mut self, mut worker: WorkerHandle):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.header.state = OpStateCode.SUBMITTED

        if not self._force_remote and worker.shard_id == self._target_shard_id:
            run_or_defer(worker, hdr_ptr, Int32(0), UInt32(0))
            return

        if (
            worker.shard_id == self._src_shard_id
            and self._src_shard_id != self._target_shard_id
        ):
            if case .some(ring) = self._target_spsc:
                if ring[].try_push(hdr_ptr):
                    if case .some(bits_ptr) = self._target_non_empty:
                        var bit = UInt64(1) << UInt64(self._src_shard_id & 63)
                        while True:
                            var cur = bits_ptr[].load[
                                ordering=Ordering.acquire
                            ]()
                            var desired = cur | bit
                            if bits_ptr[].compare_exchange[
                                success_ordering=Ordering.acquire_release,
                                failure_ordering=Ordering.acquire,
                            ](cur, desired):
                                break
                    if case .some(db) = self._doorbell:
                        db.ring_if_parked()
                    return

        self._waker.wake_header(hdr_ptr)

    def __deinit__(deinit self):
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._recv^)


struct ScheduleOn(Sender):
    """P2300 `Sender` transferring continuation execution onto `target_shard_id`.
    """

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = ScheduleOnOp[R]

    var _waker: ShardWaker
    var _target_spsc: Optional[MutPointer[ShardSpscRing, MutUntrackedOrigin]]
    var _target_non_empty: Optional[
        MutPointer[Atomic[UInt64], MutUntrackedOrigin]
    ]
    var _doorbell: Optional[DoorbellHandle]
    var _src_shard_id: UInt16
    var _target_shard_id: UInt16
    var _force_remote: Bool

    def __init__(
        out self,
        waker: ShardWaker,
        target_shard_id: UInt16 = 0,
        force_remote: Bool = False,
    ):
        self._waker = waker.copy()
        self._target_spsc = None
        self._target_non_empty = None
        self._doorbell = Optional(waker.doorbell.copy())
        self._src_shard_id = 0
        self._target_shard_id = target_shard_id
        self._force_remote = force_remote

    def __init__(
        out self,
        target_spsc: MutPointer[ShardSpscRing, MutUntrackedOrigin],
        target_non_empty: MutPointer[Atomic[UInt64], MutUntrackedOrigin],
        doorbell: DoorbellHandle,
        src_shard_id: UInt16,
        target_shard_id: UInt16,
        fallback_waker: ShardWaker,
        force_remote: Bool = False,
    ):
        self._waker = fallback_waker.copy()
        self._target_spsc = Optional(target_spsc)
        self._target_non_empty = Optional(target_non_empty)
        self._doorbell = Optional(doorbell.copy())
        self._src_shard_id = src_shard_id
        self._target_shard_id = target_shard_id
        self._force_remote = force_remote

    def __init__(out self, *, deinit move: Self):
        self._waker = move._waker^
        self._target_spsc = move._target_spsc
        self._target_non_empty = move._target_non_empty
        self._doorbell = move._doorbell^
        self._src_shard_id = move._src_shard_id
        self._target_shard_id = move._target_shard_id
        self._force_remote = move._force_remote

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = ScheduleOnOp[R](
            self._waker,
            self._target_shard_id,
            self._target_spsc,
            self._target_non_empty,
            self._doorbell,
            self._src_shard_id,
            self._force_remote,
            receiver^,
        )


# ===-----------------------------------------------------------------------===#
# Non-Reentrant block_on Pump Loop
# ===-----------------------------------------------------------------------===#


struct _OpsBlockOnState[V: Movable, E: Movable & Deinitable](not Movable):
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
        forget_deinit(self.value^)
        forget_deinit(self.err^)


struct _OpsBlockOnReceiver[V: Movable, E: Movable & Deinitable](Receiver):
    var state: MutPointer[_OpsBlockOnState[Self.V, Self.E], MutUntrackedOrigin]

    def __init__(
        out self,
        state: MutPointer[_OpsBlockOnState[Self.V, Self.E], MutUntrackedOrigin],
    ):
        self.state = state

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = (
            Pointer(to=value).unsafe_bitcast[Self.V]().unsafe_take_pointee()
        )
        forget_deinit(value^)
        self.state[].value.unsafe_ptr().unsafe_write(typed^)
        self.state[].has_value = True
        self.state[].wait_node.mark_done()

    def set_error[
        ErrT: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: ErrT):
        var typed = (
            Pointer(to=err).unsafe_bitcast[Self.E]().unsafe_take_pointee()
        )
        forget_deinit(err^)
        self.state[].err.unsafe_ptr().unsafe_write(typed^)
        self.state[].has_err = True
        self.state[].wait_node.mark_done()

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self.state[].stopped = True
        self.state[].wait_node.mark_done()


def block_on[
    P: Proactor, S: Sender
](mut proactor: P, mut worker: WorkerHandle, var sender: S) raises -> S.Value:
    """Pumps `proactor` until `sender` completes; rejects reentrant calls."""
    if worker.in_block_on:
        raise Error("reentrant block_on on active WorkerHandle is forbidden")
    worker.in_block_on = True

    var state = _OpsBlockOnState[S.Value, S.Error]()
    var state_ptr = Pointer(to=state).unsafe_origin_cast[MutUntrackedOrigin]()
    var op = sender^.connect(_OpsBlockOnReceiver[S.Value, S.Error](state_ptr))

    try:
        op.start(worker)
        while not state.wait_node.is_done():
            _ = proactor.harvest_completions(64, worker)
            if proactor.should_flush_sq():
                _ = proactor.flush_sq()
            if state.wait_node.is_done():
                break
            _ = proactor.poll_and_wait(
                Optional[UInt64](UInt64(1_000_000)), worker
            )

        worker.in_block_on = False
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
        worker.in_block_on = False
        _ = op
        _ = state
        raise e^


def block_on[
    P: Proactor, S: Sender
](mut shard: CoreShard[P], var sender: S) raises -> S.Value:
    """Pumps `CoreShard` until `sender` completes; rejects reentrant calls."""
    return shard.block_on(sender^)
