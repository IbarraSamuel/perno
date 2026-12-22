"""Cross-shard P2300 `ScheduleOn` sender and non-reentrant `block_on` pump loops."""

from std.atomic import Atomic, Ordering
from std.builtin.rebind import downcast, rebind_var
from std.collections import List
from std.memory import (
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    OwnedPointer,
    Pointer,
    forget_deinit,
)
from std.time import sleep

from perno.core.combinators import ComposableSender
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.stop import (
    StopAwareSender,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import LinearCancelable, OperationState, Receiver, Sender
from perno.core.trampoline import run_or_defer
from perno.core.waker import DoorbellHandle, ShardWaker, WaitNode
from perno.mem.clock import CalibratedClock
from perno.proactor.traits import Proactor
from perno.sched.heartbeat import ComputeCtx
from perno.sched.worker import BlockingPoolHandle, CoreShard, ShardSpscRing
from perno.sys.arch import cpu_relax


# ===-----------------------------------------------------------------------===#
# ScheduleOn Cross-Shard Sender
# ===-----------------------------------------------------------------------===#


def _schedule_on_complete_cb[
    R: Receiver
](
    op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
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
    var _target_spsc: Optional[
        MutPointer[ShardSpscRing, MutUnsafeUntrackedOrigin]
    ]
    var _target_non_empty: Optional[
        MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin]
    ]
    var _doorbell: Optional[DoorbellHandle]
    var _src_shard_id: UInt16
    var _target_shard_id: UInt16
    var _force_remote: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        waker: ShardWaker,
        target_shard_id: UInt16,
        target_spsc: Optional[
            MutPointer[ShardSpscRing, MutUnsafeUntrackedOrigin]
        ],
        target_non_empty: Optional[
            MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin]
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
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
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
                var db_opt = self._doorbell.copy()
                var bits_opt = self._target_non_empty
                var src_id = self._src_shard_id
                if ring[].try_push(hdr_ptr):
                    if case .some(bits_ptr) = bits_opt:
                        var bit = UInt64(1) << UInt64(src_id & 63)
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
                    if case .some(db) = db_opt:
                        db.ring_if_parked()
                    return

        var waker = self._waker.copy()
        waker.wake_header(hdr_ptr)

    def __deinit__(deinit self):
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._recv^)


struct ScheduleOn(ComposableSender):
    """P2300 `Sender` transferring continuation execution onto `target_shard_id`.
    """

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = ScheduleOnOp[R]

    var _waker: ShardWaker
    var _target_spsc: Optional[
        MutPointer[ShardSpscRing, MutUnsafeUntrackedOrigin]
    ]
    var _target_non_empty: Optional[
        MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin]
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
        target_spsc: MutPointer[ShardSpscRing, MutUnsafeUntrackedOrigin],
        target_non_empty: MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin],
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
    var state: MutPointer[
        _OpsBlockOnState[Self.V, Self.E], MutUnsafeUntrackedOrigin
    ]

    def __init__(
        out self,
        state: MutPointer[
            _OpsBlockOnState[Self.V, Self.E], MutUnsafeUntrackedOrigin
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
            ), "_OpsBlockOnReceiver.set_value type mismatch"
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
        ), "_OpsBlockOnReceiver.set_error type mismatch"
        self.state[].err.unsafe_ptr().unsafe_write(rebind_var[Self.E](err^))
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
        comptime if conforms_to(S, Deinitable):
            _ = (
                Pointer(to=sender)
                .unsafe_bitcast[downcast[S, Deinitable]]()
                .unsafe_take_pointee()
            )
            forget_deinit(sender^)
        elif conforms_to(S, LinearCancelable):
            rebind_var[downcast[S, LinearCancelable]](
                sender^
            ).release_on_cancel()
        else:
            forget_deinit(sender^)
        raise Error("reentrant block_on on active WorkerHandle is forbidden")
    var state = _OpsBlockOnState[S.Value, S.Error]()
    var state_ptr = Pointer(to=state).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var op = sender^.connect(_OpsBlockOnReceiver[S.Value, S.Error](state_ptr))
    worker.in_block_on = True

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


# ===-----------------------------------------------------------------------===#
# Gap 1.1: Zero-Alloc `SpawnBlockingSender` & `AsyncComputeSender`
# ===-----------------------------------------------------------------------===#


def _spawn_blocking_resume_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def() raises -> R,
    Rcv: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    hdr.unsafe_bitcast[SpawnBlockingOp[P, R, F, Rcv]]()[]._complete_on_home(
        worker
    )


def _spawn_blocking_exec_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def() raises -> R,
    Rcv: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var op = hdr.unsafe_bitcast[SpawnBlockingOp[P, R, F, Rcv]]()
    if op[]._stop_tok.stop_requested():
        if op[]._has_func:
            op[]._has_func = False
            op[]._func.unsafe_ptr().unsafe_deinit_pointee()
        op[]._stopped = True
    elif op[]._has_func:
        op[]._has_func = False
        var fn_val = op[]._func.unsafe_ptr().unsafe_take_pointee()
        try:
            var out_val = fn_val()
            op[]._result.unsafe_ptr().unsafe_write(out_val^)
            op[]._has_result = True
        except err:
            op[]._has_err = True
            op[]._err = IoError.IO
            op[]._err_msg = Optional(String(err))

    if not worker._is_standalone and worker.shard_id == op[]._home_shard_id:
        op[]._complete_on_home(worker)
        return

    var waker = op[]._home_waker.copy()
    op[].header.complete_fn = _spawn_blocking_resume_cb[P, R, F, Rcv]
    op[].header.next = None
    op[].header.state = OpStateCode.SUBMITTED
    waker.wake_header(hdr)


struct SpawnBlockingOp[
    P: Proactor,
    R: Movable & Deinitable,
    F: def() raises -> R,
    Rcv: Receiver,
](not Movable, OperationState):
    """Stack-pinned zero-alloc `OperationState` offloading `func` onto the
    parked E-core / blocking pool (falling back to stealable P-core queue).
    """

    var header: IntrusiveOpHeader
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _pool: BlockingPoolHandle
    var _stop_tok: StopToken
    var _func: MaybeUninit[Self.F]
    var _has_func: Bool
    var _result: MaybeUninit[Self.R]
    var _has_result: Bool
    var _err: IoError
    var _has_err: Bool
    var _err_msg: Optional[String]
    var _err_out: Optional[
        MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
    ]
    var _stopped: Bool
    var _recv: MaybeUninit[Self.Rcv]
    var _has_recv: Bool
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        var func: Self.F,
        home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        home_waker: ShardWaker,
        home_shard_id: UInt16,
        pool: BlockingPoolHandle,
        var recv: Self.Rcv,
        err_out: Optional[
            MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK,
            _spawn_blocking_exec_cb[Self.P, Self.R, Self.F, Self.Rcv],
            UInt32(0),
        )
        self._home_shard = home_shard
        self._home_waker = home_waker.copy()
        self._home_shard_id = home_shard_id
        self._pool = pool.copy()
        self._stop_tok = StopToken()
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._result = MaybeUninit[Self.R]()
        self._has_result = False
        self._err = IoError(0)
        self._has_err = False
        self._err_msg = None
        self._err_out = err_out
        self._stopped = False
        self._recv = MaybeUninit[Self.Rcv](recv^)
        self._has_recv = True
        self._pin = None

    def _complete_on_home(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        self.header.state = OpStateCode.DONE
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        if self._stopped:
            r^.set_stopped(worker)
        elif self._has_err:
            self._has_err = False
            if case .some(var msg) = self._err_msg^:
                self._err_msg = None
                if case .some(out_p) = self._err_out:
                    out_p[] = Optional(msg.copy())
                self._home_shard[].record_offload_error(msg^)
            else:
                self._err_msg = None
            r^.set_error(worker, self._err)
        else:
            self._has_result = False
            var val = self._result.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, val^)

    def start(mut self, mut worker: WorkerHandle):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        comptime if conforms_to(Self.Rcv, StopTokenProvider):
            if self._has_recv:
                self._stop_tok = (
                    self._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.Rcv, StopTokenProvider]]()[]
                    .get_stop_token()
                )
        if self._stop_tok.stop_requested():
            if self._has_func:
                self._has_func = False
                self._func.unsafe_ptr().unsafe_deinit_pointee()
            self._stopped = True
            self._complete_on_home(worker)
            return

        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.header.state = OpStateCode.SUBMITTED
        if not self._pool.is_available():
            self._pool = self._home_shard[].ensure_blocking_pool()
        if self._pool.is_available():
            var rc = self._pool.submit(hdr_ptr)
            if rc.is_ok():
                return
            if self._has_func:
                self._has_func = False
                self._func.unsafe_ptr().unsafe_deinit_pointee()
            self._has_err = True
            self._err = rc
            self._complete_on_home(worker)
            return

        self._home_shard[].push_send(hdr_ptr, wake_sibling=True)

    def __deinit__(deinit self):
        if self._has_func:
            self._func.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_result:
            self._result.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._func^)
        forget_deinit(self._result^)
        forget_deinit(self._recv^)


struct SpawnBlockingSender[
    P: Proactor,
    R: Movable & Deinitable,
    F: def() raises -> R,
](ComposableSender, StopAwareSender):
    """Zero-alloc P2300 `Sender` offloading a raising blocking closure onto the
    parked E-core / blocking pool (or stealable P-core queue when no E pool).
    """

    comptime Value = Self.R
    comptime Error = IoError
    comptime OpState[Rcv: Receiver] = SpawnBlockingOp[
        Self.P, Self.R, Self.F, Rcv
    ]

    var _func: MaybeUninit[Self.F]
    var _has_func: Bool
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _pool: BlockingPoolHandle
    var _err_out: Optional[
        MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
    ]

    def __init__(
        out self,
        var func: Self.F,
        mut shard: CoreShard[Self.P],
        err_out: Optional[
            MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._home_shard = Pointer(to=shard).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._home_waker = shard.waker()
        self._home_shard_id = shard.shard_id
        self._pool = shard.blocking_pool()
        self._err_out = err_out

    def __init__(
        out self,
        var func: Self.F,
        shard_ptr: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        err_out: Optional[
            MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._home_shard = shard_ptr
        self._home_waker = shard_ptr[].waker()
        self._home_shard_id = shard_ptr[].shard_id
        self._pool = shard_ptr[].blocking_pool()
        self._err_out = err_out

    def __init__(out self, *, deinit move: Self):
        if move._has_func:
            self._func = MaybeUninit[Self.F](
                move._func.unsafe_ptr().unsafe_take_pointee()
            )
            self._has_func = True
        else:
            self._func = MaybeUninit[Self.F]()
            self._has_func = False
        forget_deinit(move._func^)
        self._home_shard = move._home_shard
        self._home_waker = move._home_waker^
        self._home_shard_id = move._home_shard_id
        self._pool = move._pool^
        self._err_out = move._err_out

    def __deinit__(deinit self):
        if self._has_func:
            self._func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._func^)

    def connect[
        Rcv: Receiver
    ](deinit self, var receiver: Rcv, out op: Self.OpState[Rcv]):
        var fn_val = self._func.unsafe_ptr().unsafe_take_pointee()
        forget_deinit(self._func^)
        op = SpawnBlockingOp[Self.P, Self.R, Self.F, Rcv](
            fn_val^,
            self._home_shard,
            self._home_waker,
            self._home_shard_id,
            self._pool,
            receiver^,
            self._err_out,
        )


def _spawn_blocking_pure_resume_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def() -> R,
    Rcv: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    hdr.unsafe_bitcast[SpawnBlockingPureOp[P, R, F, Rcv]]()[]._complete_on_home(
        worker
    )


def _spawn_blocking_pure_exec_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def() -> R,
    Rcv: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var op = hdr.unsafe_bitcast[SpawnBlockingPureOp[P, R, F, Rcv]]()
    if op[]._stop_tok.stop_requested():
        if op[]._has_func:
            op[]._has_func = False
            op[]._func.unsafe_ptr().unsafe_deinit_pointee()
        op[]._stopped = True
    elif op[]._has_func:
        op[]._has_func = False
        var fn_val = op[]._func.unsafe_ptr().unsafe_take_pointee()
        var out_val = fn_val()
        op[]._result.unsafe_ptr().unsafe_write(out_val^)
        op[]._has_result = True

    if not worker._is_standalone and worker.shard_id == op[]._home_shard_id:
        op[]._complete_on_home(worker)
        return

    var waker = op[]._home_waker.copy()
    op[].header.complete_fn = _spawn_blocking_pure_resume_cb[P, R, F, Rcv]
    op[].header.next = None
    op[].header.state = OpStateCode.SUBMITTED
    waker.wake_header(hdr)


struct SpawnBlockingPureOp[
    P: Proactor,
    R: Movable & Deinitable,
    F: def() -> R,
    Rcv: Receiver,
](not Movable, OperationState):
    """Stack-pinned zero-alloc `OperationState` for non-raising blocking work.
    """

    var header: IntrusiveOpHeader
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _pool: BlockingPoolHandle
    var _stop_tok: StopToken
    var _func: MaybeUninit[Self.F]
    var _has_func: Bool
    var _result: MaybeUninit[Self.R]
    var _has_result: Bool
    var _err: IoError
    var _has_err: Bool
    var _stopped: Bool
    var _recv: MaybeUninit[Self.Rcv]
    var _has_recv: Bool
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        var func: Self.F,
        home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        home_waker: ShardWaker,
        home_shard_id: UInt16,
        pool: BlockingPoolHandle,
        var recv: Self.Rcv,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK,
            _spawn_blocking_pure_exec_cb[Self.P, Self.R, Self.F, Self.Rcv],
            UInt32(0),
        )
        self._home_shard = home_shard
        self._home_waker = home_waker.copy()
        self._home_shard_id = home_shard_id
        self._pool = pool.copy()
        self._stop_tok = StopToken()
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._result = MaybeUninit[Self.R]()
        self._has_result = False
        self._err = IoError(0)
        self._has_err = False
        self._stopped = False
        self._recv = MaybeUninit[Self.Rcv](recv^)
        self._has_recv = True
        self._pin = None

    def _complete_on_home(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        self.header.state = OpStateCode.DONE
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        if self._stopped:
            r^.set_stopped(worker)
        elif self._has_err:
            self._has_err = False
            r^.set_error(worker, self._err)
        else:
            self._has_result = False
            var val = self._result.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, val^)

    def start(mut self, mut worker: WorkerHandle):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        comptime if conforms_to(Self.Rcv, StopTokenProvider):
            if self._has_recv:
                self._stop_tok = (
                    self._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.Rcv, StopTokenProvider]]()[]
                    .get_stop_token()
                )
        if self._stop_tok.stop_requested():
            if self._has_func:
                self._has_func = False
                self._func.unsafe_ptr().unsafe_deinit_pointee()
            self._stopped = True
            self._complete_on_home(worker)
            return

        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.header.state = OpStateCode.SUBMITTED
        if not self._pool.is_available():
            self._pool = self._home_shard[].ensure_blocking_pool()
        if self._pool.is_available():
            var rc = self._pool.submit(hdr_ptr)
            if rc.is_ok():
                return
            if self._has_func:
                self._has_func = False
                self._func.unsafe_ptr().unsafe_deinit_pointee()
            self._has_err = True
            self._err = rc
            self._complete_on_home(worker)
            return

        self._home_shard[].push_send(hdr_ptr, wake_sibling=True)

    def __deinit__(deinit self):
        if self._has_func:
            self._func.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_result:
            self._result.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._func^)
        forget_deinit(self._result^)
        forget_deinit(self._recv^)


struct SpawnBlockingPureSender[
    P: Proactor,
    R: Movable & Deinitable,
    F: def() -> R,
](ComposableSender, StopAwareSender):
    """Zero-alloc P2300 `Sender` offloading a non-raising blocking closure."""

    comptime Value = Self.R
    comptime Error = IoError
    comptime OpState[Rcv: Receiver] = SpawnBlockingPureOp[
        Self.P, Self.R, Self.F, Rcv
    ]

    var _func: MaybeUninit[Self.F]
    var _has_func: Bool
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _pool: BlockingPoolHandle

    def __init__(out self, var func: Self.F, mut shard: CoreShard[Self.P]):
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._home_shard = Pointer(to=shard).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._home_waker = shard.waker()
        self._home_shard_id = shard.shard_id
        self._pool = shard.blocking_pool()

    def __init__(
        out self,
        var func: Self.F,
        shard_ptr: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
    ):
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._home_shard = shard_ptr
        self._home_waker = shard_ptr[].waker()
        self._home_shard_id = shard_ptr[].shard_id
        self._pool = shard_ptr[].blocking_pool()

    def __init__(out self, *, deinit move: Self):
        if move._has_func:
            self._func = MaybeUninit[Self.F](
                move._func.unsafe_ptr().unsafe_take_pointee()
            )
            self._has_func = True
        else:
            self._func = MaybeUninit[Self.F]()
            self._has_func = False
        forget_deinit(move._func^)
        self._home_shard = move._home_shard
        self._home_waker = move._home_waker^
        self._home_shard_id = move._home_shard_id
        self._pool = move._pool^

    def __deinit__(deinit self):
        if self._has_func:
            self._func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._func^)

    def connect[
        Rcv: Receiver
    ](deinit self, var receiver: Rcv, out op: Self.OpState[Rcv]):
        var fn_val = self._func.unsafe_ptr().unsafe_take_pointee()
        forget_deinit(self._func^)
        op = SpawnBlockingPureOp[Self.P, Self.R, Self.F, Rcv](
            fn_val^,
            self._home_shard,
            self._home_waker,
            self._home_shard_id,
            self._pool,
            receiver^,
        )


def _spawn_blocking_stoppable_resume_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(StopToken) raises -> R,
    Rcv: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    hdr.unsafe_bitcast[
        SpawnBlockingStoppableOp[P, R, F, Rcv]
    ]()[]._complete_on_home(worker)


def _spawn_blocking_stoppable_exec_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(StopToken) raises -> R,
    Rcv: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var op = hdr.unsafe_bitcast[SpawnBlockingStoppableOp[P, R, F, Rcv]]()
    if op[]._stop_tok.stop_requested():
        if op[]._has_func:
            op[]._has_func = False
            op[]._func.unsafe_ptr().unsafe_deinit_pointee()
        op[]._stopped = True
    elif op[]._has_func:
        op[]._has_func = False
        var fn_val = op[]._func.unsafe_ptr().unsafe_take_pointee()
        var tok = op[]._stop_tok.copy()
        try:
            var out_val = fn_val(tok)
            op[]._result.unsafe_ptr().unsafe_write(out_val^)
            op[]._has_result = True
        except err:
            if tok.stop_requested():
                op[]._stopped = True
            else:
                op[]._has_err = True
                op[]._err = IoError.IO
                op[]._err_msg = Optional(String(err))

    if not worker._is_standalone and worker.shard_id == op[]._home_shard_id:
        op[]._complete_on_home(worker)
        return

    op[].header.complete_fn = _spawn_blocking_stoppable_resume_cb[P, R, F, Rcv]
    op[].header.next = None
    op[].header.state = OpStateCode.SUBMITTED
    op[]._home_waker.wake_header(hdr)


struct SpawnBlockingStoppableOp[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(StopToken) raises -> R,
    Rcv: Receiver,
](not Movable, OperationState):
    """Stack-pinned zero-alloc `OperationState` passing cooperative `StopToken`
    into blocking work on the parked E-core / blocking pool.
    """

    var header: IntrusiveOpHeader
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _pool: BlockingPoolHandle
    var _stop_tok: StopToken
    var _func: MaybeUninit[Self.F]
    var _has_func: Bool
    var _result: MaybeUninit[Self.R]
    var _has_result: Bool
    var _err: IoError
    var _has_err: Bool
    var _err_msg: Optional[String]
    var _err_out: Optional[
        MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
    ]
    var _stopped: Bool
    var _recv: MaybeUninit[Self.Rcv]
    var _has_recv: Bool
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        var func: Self.F,
        home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        home_waker: ShardWaker,
        home_shard_id: UInt16,
        pool: BlockingPoolHandle,
        stop_tok: StopToken,
        var recv: Self.Rcv,
        err_out: Optional[
            MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK,
            _spawn_blocking_stoppable_exec_cb[Self.P, Self.R, Self.F, Self.Rcv],
            UInt32(0),
        )
        self._home_shard = home_shard
        self._home_waker = home_waker.copy()
        self._home_shard_id = home_shard_id
        self._pool = pool.copy()
        self._stop_tok = stop_tok.copy()
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._result = MaybeUninit[Self.R]()
        self._has_result = False
        self._err = IoError(0)
        self._has_err = False
        self._err_msg = None
        self._err_out = err_out
        self._stopped = False
        self._recv = MaybeUninit[Self.Rcv](recv^)
        self._has_recv = True
        self._pin = None

    def _complete_on_home(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        self.header.state = OpStateCode.DONE
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        if self._stopped:
            r^.set_stopped(worker)
        elif self._has_err:
            self._has_err = False
            if case .some(var msg) = self._err_msg^:
                self._err_msg = None
                if case .some(out_p) = self._err_out:
                    out_p[] = Optional(msg.copy())
                self._home_shard[].record_offload_error(msg^)
            else:
                self._err_msg = None
            r^.set_error(worker, self._err)
        else:
            self._has_result = False
            var val = self._result.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, val^)

    def start(mut self, mut worker: WorkerHandle):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        if not self._stop_tok.stop_possible():
            comptime if conforms_to(Self.Rcv, StopTokenProvider):
                if self._has_recv:
                    self._stop_tok = (
                        self._recv.unsafe_ptr()
                        .unsafe_bitcast[
                            downcast[Self.Rcv, StopTokenProvider]
                        ]()[]
                        .get_stop_token()
                    )
        if self._stop_tok.stop_requested():
            if self._has_func:
                self._has_func = False
                self._func.unsafe_ptr().unsafe_deinit_pointee()
            self._stopped = True
            self._complete_on_home(worker)
            return

        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.header.state = OpStateCode.SUBMITTED
        if not self._pool.is_available():
            self._pool = self._home_shard[].ensure_blocking_pool()
        if self._pool.is_available():
            var rc = self._pool.submit(hdr_ptr)
            if rc.is_ok():
                return
            if self._has_func:
                self._has_func = False
                self._func.unsafe_ptr().unsafe_deinit_pointee()
            self._has_err = True
            self._err = rc
            self._complete_on_home(worker)
            return

        self._home_shard[].push_send(hdr_ptr, wake_sibling=True)

    def __deinit__(deinit self):
        if self._has_func:
            self._func.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_result:
            self._result.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._func^)
        forget_deinit(self._result^)
        forget_deinit(self._recv^)


struct SpawnBlockingStoppableSender[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(StopToken) raises -> R,
](ComposableSender, StopAwareSender):
    """Zero-alloc P2300 `Sender` offloading `func(stop_token)` onto the parked
    blocking pool with cooperative cancellation visibility.
    """

    comptime Value = Self.R
    comptime Error = IoError
    comptime OpState[Rcv: Receiver] = SpawnBlockingStoppableOp[
        Self.P, Self.R, Self.F, Rcv
    ]

    var _func: MaybeUninit[Self.F]
    var _has_func: Bool
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _pool: BlockingPoolHandle
    var _stop_tok: StopToken
    var _err_out: Optional[
        MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
    ]

    def __init__(
        out self,
        var func: Self.F,
        mut shard: CoreShard[Self.P],
        stop_token: StopToken = StopToken(),
        err_out: Optional[
            MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._home_shard = Pointer(to=shard).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._home_waker = shard.waker()
        self._home_shard_id = shard.shard_id
        self._pool = shard.blocking_pool()
        self._stop_tok = stop_token.copy()
        self._err_out = err_out

    def __init__(
        out self,
        var func: Self.F,
        shard_ptr: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        stop_token: StopToken = StopToken(),
        err_out: Optional[
            MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._home_shard = shard_ptr
        self._home_waker = shard_ptr[].waker()
        self._home_shard_id = shard_ptr[].shard_id
        self._pool = shard_ptr[].blocking_pool()
        self._stop_tok = stop_token.copy()
        self._err_out = err_out

    def __init__(out self, *, deinit move: Self):
        if move._has_func:
            self._func = MaybeUninit[Self.F](
                move._func.unsafe_ptr().unsafe_take_pointee()
            )
            self._has_func = True
        else:
            self._func = MaybeUninit[Self.F]()
            self._has_func = False
        forget_deinit(move._func^)
        self._home_shard = move._home_shard
        self._home_waker = move._home_waker^
        self._home_shard_id = move._home_shard_id
        self._pool = move._pool^
        self._stop_tok = move._stop_tok^
        self._err_out = move._err_out

    def __deinit__(deinit self):
        if self._has_func:
            self._func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._func^)

    def connect[
        Rcv: Receiver
    ](deinit self, var receiver: Rcv, out op: Self.OpState[Rcv]):
        var fn_val = self._func.unsafe_ptr().unsafe_take_pointee()
        forget_deinit(self._func^)
        op = SpawnBlockingStoppableOp[Self.P, Self.R, Self.F, Rcv](
            fn_val^,
            self._home_shard,
            self._home_waker,
            self._home_shard_id,
            self._pool,
            self._stop_tok,
            receiver^,
            self._err_out,
        )


def _async_compute_resume_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) raises -> R,
    Rcv: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    hdr.unsafe_bitcast[AsyncComputeOp[P, R, F, Rcv]]()[]._complete_on_home(
        worker
    )


def _async_compute_exec_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) raises -> R,
    Rcv: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var op = hdr.unsafe_bitcast[AsyncComputeOp[P, R, F, Rcv]]()
    if op[]._stop_tok.stop_requested():
        if op[]._has_func:
            op[]._has_func = False
            op[]._func.unsafe_ptr().unsafe_deinit_pointee()
        op[]._stopped = True
    elif op[]._has_func:
        op[]._has_func = False
        var fn_val = op[]._func.unsafe_ptr().unsafe_take_pointee()
        var exec_shard = op[]._home_shard
        if not worker._is_standalone:
            if case .some(sp) = worker.shard_ptr:
                exec_shard = sp.unsafe_bitcast[CoreShard[P]]()
        var ctx = exec_shard[].make_compute_ctx()
        try:
            var out_val = fn_val(ctx)
            op[]._result.unsafe_ptr().unsafe_write(out_val^)
            op[]._has_result = True
        except err:
            op[]._has_err = True
            op[]._err = IoError.IO
            op[]._err_msg = Optional(String(err))

    if not worker._is_standalone and worker.shard_id == op[]._home_shard_id:
        op[]._complete_on_home(worker)
        return

    var waker = op[]._home_waker.copy()
    op[].header.complete_fn = _async_compute_resume_cb[P, R, F, Rcv]
    op[].header.next = None
    op[].header.state = OpStateCode.SUBMITTED
    waker.wake_header(hdr)


struct AsyncComputeOp[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) raises -> R,
    Rcv: Receiver,
](not Movable, OperationState):
    """Stack-pinned zero-alloc `OperationState` offloading `func(mut ComputeCtx)`
    onto the work-stealable P-core `send_queue` and resuming on the home shard.
    """

    var header: IntrusiveOpHeader
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _stop_tok: StopToken
    var _func: MaybeUninit[Self.F]
    var _has_func: Bool
    var _result: MaybeUninit[Self.R]
    var _has_result: Bool
    var _err: IoError
    var _has_err: Bool
    var _err_msg: Optional[String]
    var _err_out: Optional[
        MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
    ]
    var _stopped: Bool
    var _recv: MaybeUninit[Self.Rcv]
    var _has_recv: Bool
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        var func: Self.F,
        home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        home_waker: ShardWaker,
        home_shard_id: UInt16,
        var recv: Self.Rcv,
        err_out: Optional[
            MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK,
            _async_compute_exec_cb[Self.P, Self.R, Self.F, Self.Rcv],
            UInt32(0),
        )
        self._home_shard = home_shard
        self._home_waker = home_waker.copy()
        self._home_shard_id = home_shard_id
        self._stop_tok = StopToken()
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._result = MaybeUninit[Self.R]()
        self._has_result = False
        self._err = IoError(0)
        self._has_err = False
        self._err_msg = None
        self._err_out = err_out
        self._stopped = False
        self._recv = MaybeUninit[Self.Rcv](recv^)
        self._has_recv = True
        self._pin = None

    def _complete_on_home(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        self.header.state = OpStateCode.DONE
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        if self._stopped:
            r^.set_stopped(worker)
        elif self._has_err:
            self._has_err = False
            if case .some(var msg) = self._err_msg^:
                self._err_msg = None
                if case .some(out_p) = self._err_out:
                    out_p[] = Optional(msg.copy())
                self._home_shard[].record_offload_error(msg^)
            else:
                self._err_msg = None
            r^.set_error(worker, self._err)
        else:
            self._has_result = False
            var val = self._result.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, val^)

    def start(mut self, mut worker: WorkerHandle):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        comptime if conforms_to(Self.Rcv, StopTokenProvider):
            if self._has_recv:
                self._stop_tok = (
                    self._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.Rcv, StopTokenProvider]]()[]
                    .get_stop_token()
                )
        if self._stop_tok.stop_requested():
            if self._has_func:
                self._has_func = False
                self._func.unsafe_ptr().unsafe_deinit_pointee()
            self._stopped = True
            self._complete_on_home(worker)
            return

        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.header.state = OpStateCode.SUBMITTED
        self._home_shard[].push_send(hdr_ptr, wake_sibling=True)

    def __deinit__(deinit self):
        if self._has_func:
            self._func.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_result:
            self._result.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._func^)
        forget_deinit(self._result^)
        forget_deinit(self._recv^)


struct AsyncComputeSender[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) raises -> R,
](ComposableSender, StopAwareSender):
    """Zero-alloc P2300 `Sender` offloading work-stealable `ComputeCtx` work
    onto `CoreShard.push_send` without blocking the calling fiber's reactor.
    """

    comptime Value = Self.R
    comptime Error = IoError
    comptime OpState[Rcv: Receiver] = AsyncComputeOp[
        Self.P, Self.R, Self.F, Rcv
    ]

    var _func: MaybeUninit[Self.F]
    var _has_func: Bool
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _err_out: Optional[
        MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
    ]

    def __init__(
        out self,
        var func: Self.F,
        mut shard: CoreShard[Self.P],
        err_out: Optional[
            MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._home_shard = Pointer(to=shard).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._home_waker = shard.waker()
        self._home_shard_id = shard.shard_id
        self._err_out = err_out

    def __init__(
        out self,
        var func: Self.F,
        shard_ptr: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        err_out: Optional[
            MutPointer[Optional[String], MutUnsafeUntrackedOrigin]
        ] = None,
    ):
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._home_shard = shard_ptr
        self._home_waker = shard_ptr[].waker()
        self._home_shard_id = shard_ptr[].shard_id
        self._err_out = err_out

    def __init__(out self, *, deinit move: Self):
        if move._has_func:
            self._func = MaybeUninit[Self.F](
                move._func.unsafe_ptr().unsafe_take_pointee()
            )
            self._has_func = True
        else:
            self._func = MaybeUninit[Self.F]()
            self._has_func = False
        forget_deinit(move._func^)
        self._home_shard = move._home_shard
        self._home_waker = move._home_waker^
        self._home_shard_id = move._home_shard_id
        self._err_out = move._err_out

    def __deinit__(deinit self):
        if self._has_func:
            self._func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._func^)

    def connect[
        Rcv: Receiver
    ](deinit self, var receiver: Rcv, out op: Self.OpState[Rcv]):
        var fn_val = self._func.unsafe_ptr().unsafe_take_pointee()
        forget_deinit(self._func^)
        op = AsyncComputeOp[Self.P, Self.R, Self.F, Rcv](
            fn_val^,
            self._home_shard,
            self._home_waker,
            self._home_shard_id,
            receiver^,
            self._err_out,
        )


def _async_compute_pure_resume_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) -> R,
    Rcv: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    hdr.unsafe_bitcast[AsyncComputePureOp[P, R, F, Rcv]]()[]._complete_on_home(
        worker
    )


def _async_compute_pure_exec_cb[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) -> R,
    Rcv: Receiver,
](
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var op = hdr.unsafe_bitcast[AsyncComputePureOp[P, R, F, Rcv]]()
    if op[]._stop_tok.stop_requested():
        if op[]._has_func:
            op[]._has_func = False
            op[]._func.unsafe_ptr().unsafe_deinit_pointee()
        op[]._stopped = True
    elif op[]._has_func:
        op[]._has_func = False
        var fn_val = op[]._func.unsafe_ptr().unsafe_take_pointee()
        var exec_shard = op[]._home_shard
        if not worker._is_standalone:
            if case .some(sp) = worker.shard_ptr:
                exec_shard = sp.unsafe_bitcast[CoreShard[P]]()
        var ctx = exec_shard[].make_compute_ctx()
        var out_val = fn_val(ctx)
        op[]._result.unsafe_ptr().unsafe_write(out_val^)
        op[]._has_result = True

    if not worker._is_standalone and worker.shard_id == op[]._home_shard_id:
        op[]._complete_on_home(worker)
        return

    var waker = op[]._home_waker.copy()
    op[].header.complete_fn = _async_compute_pure_resume_cb[P, R, F, Rcv]
    op[].header.next = None
    op[].header.state = OpStateCode.SUBMITTED
    waker.wake_header(hdr)


struct AsyncComputePureOp[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) -> R,
    Rcv: Receiver,
](not Movable, OperationState):
    """Stack-pinned zero-alloc `OperationState` for non-raising compute work."""

    var header: IntrusiveOpHeader
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16
    var _stop_tok: StopToken
    var _func: MaybeUninit[Self.F]
    var _has_func: Bool
    var _result: MaybeUninit[Self.R]
    var _has_result: Bool
    var _stopped: Bool
    var _recv: MaybeUninit[Self.Rcv]
    var _has_recv: Bool
    var _pin: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]

    def __init__(
        out self,
        var func: Self.F,
        home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
        home_waker: ShardWaker,
        home_shard_id: UInt16,
        var recv: Self.Rcv,
    ):
        self.header = IntrusiveOpHeader(
            OpKind.TASK,
            _async_compute_pure_exec_cb[Self.P, Self.R, Self.F, Self.Rcv],
            UInt32(0),
        )
        self._home_shard = home_shard
        self._home_waker = home_waker.copy()
        self._home_shard_id = home_shard_id
        self._stop_tok = StopToken()
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._result = MaybeUninit[Self.R]()
        self._has_result = False
        self._stopped = False
        self._recv = MaybeUninit[Self.Rcv](recv^)
        self._has_recv = True
        self._pin = None

    def _complete_on_home(mut self, mut worker: WorkerHandle):
        if not self._has_recv:
            return
        self._has_recv = False
        self.header.state = OpStateCode.DONE
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        if self._stopped:
            r^.set_stopped(worker)
        else:
            self._has_result = False
            var val = self._result.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, val^)

    def start(mut self, mut worker: WorkerHandle):
        self._pin = (
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        comptime if conforms_to(Self.Rcv, StopTokenProvider):
            if self._has_recv:
                self._stop_tok = (
                    self._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.Rcv, StopTokenProvider]]()[]
                    .get_stop_token()
                )
        if self._stop_tok.stop_requested():
            if self._has_func:
                self._has_func = False
                self._func.unsafe_ptr().unsafe_deinit_pointee()
            self._stopped = True
            self._complete_on_home(worker)
            return

        var hdr_ptr = Pointer(to=self.header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self.header.state = OpStateCode.SUBMITTED
        self._home_shard[].push_send(hdr_ptr, wake_sibling=True)

    def __deinit__(deinit self):
        if self._has_func:
            self._func.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_result:
            self._result.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._func^)
        forget_deinit(self._result^)
        forget_deinit(self._recv^)


struct AsyncComputePureSender[
    P: Proactor,
    R: Movable & Deinitable,
    F: def(mut ComputeCtx) -> R,
](ComposableSender, StopAwareSender):
    """Zero-alloc P2300 `Sender` offloading non-raising `ComputeCtx` work."""

    comptime Value = Self.R
    comptime Error = IoError
    comptime OpState[Rcv: Receiver] = AsyncComputePureOp[
        Self.P, Self.R, Self.F, Rcv
    ]

    var _func: MaybeUninit[Self.F]
    var _has_func: Bool
    var _home_shard: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin]
    var _home_waker: ShardWaker
    var _home_shard_id: UInt16

    def __init__(out self, var func: Self.F, mut shard: CoreShard[Self.P]):
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._home_shard = Pointer(to=shard).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._home_waker = shard.waker()
        self._home_shard_id = shard.shard_id

    def __init__(
        out self,
        var func: Self.F,
        shard_ptr: MutPointer[CoreShard[Self.P], MutUnsafeUntrackedOrigin],
    ):
        self._func = MaybeUninit[Self.F](func^)
        self._has_func = True
        self._home_shard = shard_ptr
        self._home_waker = shard_ptr[].waker()
        self._home_shard_id = shard_ptr[].shard_id

    def __init__(out self, *, deinit move: Self):
        if move._has_func:
            self._func = MaybeUninit[Self.F](
                move._func.unsafe_ptr().unsafe_take_pointee()
            )
            self._has_func = True
        else:
            self._func = MaybeUninit[Self.F]()
            self._has_func = False
        forget_deinit(move._func^)
        self._home_shard = move._home_shard
        self._home_waker = move._home_waker^
        self._home_shard_id = move._home_shard_id

    def __deinit__(deinit self):
        if self._has_func:
            self._func.unsafe_ptr().unsafe_deinit_pointee()
        forget_deinit(self._func^)

    def connect[
        Rcv: Receiver
    ](deinit self, var receiver: Rcv, out op: Self.OpState[Rcv]):
        var fn_val = self._func.unsafe_ptr().unsafe_take_pointee()
        forget_deinit(self._func^)
        op = AsyncComputePureOp[Self.P, Self.R, Self.F, Rcv](
            fn_val^,
            self._home_shard,
            self._home_waker,
            self._home_shard_id,
            receiver^,
        )


# ===-----------------------------------------------------------------------===#
# Gap 3.5: Multi-Shard-Safe `MultiShardStopSource`
# ===-----------------------------------------------------------------------===#


def _multi_shard_stop_cb(
    hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var slot = hdr.unsafe_bitcast[_ShardStopSlot]()
    _ = slot[].source.request_stop(worker)
    hdr[].state = OpStateCode.DONE
    slot[].done.store[ordering=Ordering.release](UInt8(1))


@align(128)
struct _ShardStopSlot(Defaultable, not Movable):
    var header: IntrusiveOpHeader
    var source: StopSource
    var waker: Optional[ShardWaker]
    var shard_id: UInt16
    var queued: Atomic[UInt8]
    var done: Atomic[UInt8]

    def __init__(out self):
        self.header = IntrusiveOpHeader(OpKind.TASK, _multi_shard_stop_cb)
        self.source = StopSource()
        self.waker = None
        self.shard_id = 0
        self.queued = Atomic[UInt8](0)
        self.done = Atomic[UInt8](0)


struct MultiShardStopSource(Defaultable, not Movable):
    """Thread-safe multi-shard cancellation coordinator (Gap `3.5`).

    Owns one shard-confined `StopSource` + `ShardWaker` per shard. Calling
    `request_stop()` from any thread (including signal watchers or peer shards)
    flips the top-level atomic flag and posts an intrusive trigger task onto
    every shard's MPSC inbox + Dekker doorbell so all `StopCallbackNode`s
    execute strictly on their owning shard's thread with zero data races.
    """

    var _stopped: OwnedPointer[Atomic[UInt64]]
    var _slots: List[OwnedPointer[_ShardStopSlot]]

    def __init__(out self):
        self._stopped = OwnedPointer[Atomic[UInt64]](
            init_with=lambda () -> Atomic[UInt64]: Atomic[UInt64](0)
        )
        self._slots = List[OwnedPointer[_ShardStopSlot]]()

    def attach_shard[P: Proactor](mut self, mut shard: CoreShard[P]) -> Int:
        """Attaches `shard` and returns its slot index."""
        var idx = len(self._slots)
        var w = shard.waker()
        var sid = shard.shard_id

        def _mk_slot() -> _ShardStopSlot:
            return _ShardStopSlot()

        var boxed = OwnedPointer[_ShardStopSlot](init_with=_mk_slot)
        boxed[].waker = Optional(w^)
        boxed[].shard_id = sid
        self._slots.append(boxed^)
        if self._stopped[].load[ordering=Ordering.acquire]() != 0:
            self._post_slot(idx)
        return idx

    def refresh_waker[
        P: Proactor
    ](mut self, shard_idx: Int, mut shard: CoreShard[P]):
        if shard_idx >= 0 and shard_idx < len(self._slots):
            self._slots[shard_idx][].waker = Optional(shard.waker())

    @inline(.always)
    def num_shards(self) -> Int:
        return len(self._slots)

    @inline(.always)
    def stop_requested(self) -> Bool:
        return self._stopped[].load[ordering=Ordering.acquire]() != 0

    def token_for_shard(self, shard_idx: Int) -> StopToken:
        """Returns the shard-confined `StopToken` for `shard_idx`."""
        var n = len(self._slots)
        if n == 0:
            return StopToken()
        var idx = shard_idx if (shard_idx >= 0 and shard_idx < n) else 0
        var slot_ptr = (
            Pointer(to=self._slots[idx][])
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        return slot_ptr[].source.token()

    def _post_slot(self, idx: Int):
        var slot = (
            Pointer(to=self._slots[idx][])
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var expected = UInt8(0)
        if not slot[].queued.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.acquire,
        ](expected, UInt8(1)):
            return
        if case .some(ref waker_ref) = slot[].waker:
            var waker = waker_ref.copy()
            slot[].header.next = None
            slot[].header.state = OpStateCode.SUBMITTED
            waker.wake_header(
                Pointer(to=slot[].header).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
            )

    def request_stop(self) -> Bool:
        """Broadcasts cancellation to every attached shard (safe from any thread).
        """
        var expected = UInt64(0)
        var stopped_ptr = (
            Pointer(to=self._stopped[])
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        if not stopped_ptr[].compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.acquire,
        ](expected, UInt64(1)):
            return False
        for i in range(len(self._slots)):
            self._post_slot(i)
        return True

    def request_stop_inline[
        P: Proactor
    ](mut self, shard_idx: Int, mut shard: CoreShard[P]):
        """Triggers shard `shard_idx`'s child `StopSource` inline (for unstarted runtimes).
        """
        self._stopped[].store[ordering=Ordering.release](UInt64(1))
        if shard_idx < 0 or shard_idx >= len(self._slots):
            return
        var slot = Pointer(to=self._slots[shard_idx][]).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var expected = UInt8(0)
        if slot[].queued.compare_exchange[
            success_ordering=Ordering.acquire_release,
            failure_ordering=Ordering.acquire,
        ](expected, UInt8(1)):
            var wh = shard.worker_handle()
            _ = slot[].source.request_stop(wh)
            slot[].done.store[ordering=Ordering.release](UInt8(1))

    def all_shards_quiesced(self) -> Bool:
        """Returns `True` once every attached shard has executed its stop task.
        """
        for i in range(len(self._slots)):
            if self._slots[i][].done.load[ordering=Ordering.acquire]() == 0:
                return False
        return True

    def wait_quiesced(self, timeout_ns: UInt64 = UInt64(5_000_000_000)) -> Bool:
        """Waits up to `timeout_ns` for all attached shards to execute their stop tasks.
        """
        if self.all_shards_quiesced():
            return True
        var clk = CalibratedClock()
        var start_ns = clk.now_ns()
        var spins = 0
        while not self.all_shards_quiesced():
            if spins < 256:
                cpu_relax()
                spins += 1
            else:
                sleep(0.0001)
            var now = clk.now_ns()
            if now >= start_ns and (now - start_ns) >= timeout_ns:
                return self.all_shards_quiesced()
        return True
