"""Zero-vtable P2300 combinators and operator algebra (`|`, `&`, `group`, `Just`, `JustError`, `SleepSender`, `Then`, `LetValue`, `WhenAll`, `WhenAllFlat`, `IoSelect`, `WithTimeout`, `WithStopToken`)."""

from std.builtin.rebind import downcast, rebind_var
from std.builtin.variadics import TypeList
from std.collections import Array
from std.memory import MaybeUninit, MutPointer, Pointer, forget_deinit
from std.os import abort
from std.sys import size_of
from std.traits import IsTriviallyDeinitable

from perno.core.duration import Duration
from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    TimerNode,
    WorkerHandle,
)
from perno.core.stop import (
    OptionalStopSlot,
    StopAwareSender,
    StopCallbackNode,
    StopSource,
    StopToken,
    StopTokenProvider,
)
from perno.core.traits import OperationState, Receiver, Sender


struct PinnedSlot[T: AnyType](
    Defaultable,
    Deinitable where IsTriviallyDeinitable[T] else (
        "T must be trivially deinitable, since PinnedSlot never runs T's"
        " __deinit__; call slot^.unsafe_deinit() or slot^.unsafe_forget()"
    ),
    not Movable,
):
    """Unmovable in-place uninitialized storage supporting `init_with` for `not Movable` `OperationState`s.
    """

    comptime __unsafe_is_trivially_deinitable = True
    comptime _mlir_type = __mlir_type[`!pop.array<1, `, Self.T, `>`]
    var _array: Self._mlir_type

    @inline(.always)
    def __init__(out self):
        __mlir_op.`lit.ownership.mark_initialized`(__get_mvalue_as_litref(self))

    @inline(.always)
    def unsafe_ptr(ref self) -> Pointer[Self.T, origin_of(self)]:
        return (
            Pointer(to=self._array)
            .unsafe_origin_cast[origin_of(self)]()
            .unsafe_bitcast[Self.T]()
        )

    @inline(.always)
    def unsafe_write(mut self, *, var init_with: Some[def() -> Self.T]):
        self.unsafe_ptr().unsafe_write(init_with=init_with)

    @inline(.always)
    def unsafe_assume_init(ref self) -> ref[self] Self.T:
        return self.unsafe_ptr()[]

    @inline(.always)
    def unsafe_deinit_in_place(
        mut self,
    ) where conforms_to(Self.T, Deinitable):
        """Destroys the pointee in place without consuming `self` (for slot reuse loops).
        """
        self.unsafe_ptr().unsafe_bitcast[
            downcast[Self.T, Deinitable]
        ]().unsafe_deinit_pointee()

    @inline(.always)
    def unsafe_deinit(
        deinit self,
    ) where conforms_to(Self.T, Deinitable):
        """Destroys the initialized pointee and consumes the linear `PinnedSlot`.
        """
        self.unsafe_ptr().unsafe_bitcast[
            downcast[Self.T, Deinitable]
        ]().unsafe_deinit_pointee()

    @inline(.always)
    def unsafe_forget(deinit self):
        """Consumes an uninitialized (or already-deinitialized) `PinnedSlot`."""
        pass


@inline(.always)
def _take_typed[Target: Movable, Source: Movable](var src: Source) -> Target:
    comptime if Target == NoneType and Source == type_of(None):
        forget_deinit(src^)
        return rebind_var[Target](NoneType())
    else:
        comptime assert Target == Source, (
            "P2300 type mismatch: sender produced incompatible value or error"
            " type"
        )
        return rebind_var[Target](src^)


@inline(.always)
def _drop_if_deinitable[T: Movable](var val: T):
    comptime if conforms_to(T, Deinitable):
        _ = (
            Pointer(to=val)
            .unsafe_bitcast[downcast[T, Deinitable]]()
            .unsafe_take_pointee()
        )
    forget_deinit(val^)


# ===-----------------------------------------------------------------------===#
# Just / JustError
# ===-----------------------------------------------------------------------===#


struct JustOp[T: Movable, R: Receiver](not Movable, OperationState):
    """Operation state for `Just[T]` supporting linear `Movable` values."""

    var _val: MaybeUninit[Self.T]
    var _recv: MaybeUninit[Self.R]
    var _consumed: Bool

    @inline(.always)
    def __init__(out self, var val: Self.T, var recv: Self.R):
        self._val = MaybeUninit[Self.T](val^)
        self._recv = MaybeUninit[Self.R](recv^)
        self._consumed = False

    @inline(.always)
    def start(mut self, mut worker: WorkerHandle):
        if not self._consumed:
            self._consumed = True
            var v = self._val.unsafe_ptr().unsafe_take_pointee()
            var r = self._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, v^)

    @inline(.always)
    def __deinit__(deinit self):
        if not self._consumed:
            comptime if conforms_to(Self.T, Deinitable):
                self._val.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.T, Deinitable]
                ]().unsafe_deinit_pointee()
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._val^.unsafe_forget()
        self._recv^.unsafe_forget()


struct Just[T: Movable](ComposableSender):
    """Completes immediately with `value: T` (supports linear non-`Deinitable` `T`).
    """

    comptime Value = Self.T
    comptime Error = IoError
    comptime OpState[R: Receiver] = JustOp[Self.T, R]

    var _val: MaybeUninit[Self.T]
    var _has_val: Bool

    @inline(.always)
    def __init__(out self, var val: Self.T):
        self._val = MaybeUninit[Self.T](val^)
        self._has_val = True

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self._val = MaybeUninit[Self.T]()
        self._has_val = move._has_val
        if move._has_val:
            self._val.unsafe_write(move._val.unsafe_ptr().unsafe_take_pointee())
        move._val^.unsafe_forget()

    @inline(.always)
    def __deinit__(deinit self):
        if self._has_val:
            comptime if conforms_to(Self.T, Deinitable):
                self._val.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.T, Deinitable]
                ]().unsafe_deinit_pointee()
        self._val^.unsafe_forget()

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        var v = self._val.unsafe_ptr().unsafe_take_pointee()
        self._val^.unsafe_forget()
        op = Self.OpState[R](v^, receiver^)


struct JustErrorOp[E: Movable & Deinitable, R: Receiver](
    not Movable, OperationState
):
    """Operation state for `JustError[E]`."""

    var _err: MaybeUninit[Self.E]
    var _recv: MaybeUninit[Self.R]
    var _consumed: Bool

    def __init__(out self, var err: Self.E, var recv: Self.R):
        self._err = MaybeUninit[Self.E](err^)
        self._recv = MaybeUninit[Self.R](recv^)
        self._consumed = False

    def start(mut self, mut worker: WorkerHandle):
        if not self._consumed:
            self._consumed = True
            var e = self._err.unsafe_ptr().unsafe_take_pointee()
            var r = self._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_error(worker, e^)

    def __deinit__(deinit self):
        if not self._consumed:
            self._err.unsafe_ptr().unsafe_deinit_pointee()
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._err^.unsafe_forget()
        self._recv^.unsafe_forget()


struct JustError[E: Movable & Deinitable, V: Movable = NoneType](
    ComposableSender
):
    """Completes immediately with `err: E`."""

    comptime Value = Self.V
    comptime Error = Self.E
    comptime OpState[R: Receiver] = JustErrorOp[Self.E, R]

    var _err: MaybeUninit[Self.E]
    var _has_err: Bool

    def __init__(out self, var err: Self.E):
        self._err = MaybeUninit[Self.E](err^)
        self._has_err = True

    def __init__(out self, *, deinit move: Self):
        self._err = MaybeUninit[Self.E]()
        self._has_err = move._has_err
        if move._has_err:
            self._err.unsafe_write(move._err.unsafe_ptr().unsafe_take_pointee())
        move._err^.unsafe_forget()

    def __deinit__(deinit self):
        if self._has_err:
            self._err.unsafe_ptr().unsafe_deinit_pointee()
        self._err^.unsafe_forget()

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        var e = self._err.unsafe_ptr().unsafe_take_pointee()
        self._err^.unsafe_forget()
        op = Self.OpState[R](e^, receiver^)


# ===-----------------------------------------------------------------------===#
# Then
# ===-----------------------------------------------------------------------===#


struct ThenReceiver[
    S: Sender,
    VOut: Movable,
    F: def(var S.Value) -> VOut,
    R: Receiver,
](Receiver, StopTokenProvider):
    var _f: Self.F
    var _r: Self.R

    @inline(.always)
    def __init__(out self, var f: Self.F, var r: Self.R):
        self._f = f^
        self._r = r^

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed_val = _take_typed[Self.S.Value](value^)
        var out_val = self._f(typed_val^)
        self._r^.set_value(worker, out_val^)

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        comptime assert (
            E == Self.S.Error
        ), "ThenReceiver error type mismatch with sender S.Error"
        self._r^.set_error(worker, err^)

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        self._r^.set_stopped(worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        comptime if conforms_to(Self.R, StopTokenProvider):
            return (
                Pointer(to=self._r)
                .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                .get_stop_token()
            )
        return StopToken()


struct ThenOp[
    S: Sender,
    VOut: Movable,
    F: def(var S.Value) -> VOut,
    R: Receiver,
](not Movable, OperationState):
    """Pinned operation state for `Then` constructed in place via `init_with`.
    """

    var _inner: PinnedSlot[
        Self.S.OpState[ThenReceiver[Self.S, Self.VOut, Self.F, Self.R]]
    ]

    @inline(.always)
    def __init__(
        out self,
        var sender: Self.S,
        var f: Self.F,
        var recv: Self.R,
    ):
        self._inner = PinnedSlot[
            Self.S.OpState[ThenReceiver[Self.S, Self.VOut, Self.F, Self.R]]
        ]()
        var staged_s = MaybeUninit[Self.S](sender^)
        var staged_r = MaybeUninit[
            ThenReceiver[Self.S, Self.VOut, Self.F, Self.R]
        ](ThenReceiver[Self.S, Self.VOut, Self.F, Self.R](f^, recv^))
        var sp = staged_s.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = staged_r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def make_op() {
            imm sp, imm rp
        } -> Self.S.OpState[ThenReceiver[Self.S, Self.VOut, Self.F, Self.R]]:
            return sp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        self._inner.unsafe_write(init_with=make_op)
        staged_s^.unsafe_forget()
        staged_r^.unsafe_forget()

    @inline(.always)
    def start(mut self, mut worker: WorkerHandle):
        self._inner.unsafe_assume_init().start(worker)

    @inline(.always)
    def __deinit__(deinit self):
        self._inner^.unsafe_deinit()


struct Then[
    S: Sender,
    VOut: Movable,
    F: def(var S.Value) -> VOut,
](
    ComposableSender,
    StopAwareSender where conforms_to(S, StopAwareSender),
):
    """Transforms `S.Value` with `f` (preserving linear non-`Deinitable` value flow).
    """

    comptime Value = Self.VOut
    comptime Error = Self.S.Error
    comptime OpState[R: Receiver] = ThenOp[Self.S, Self.VOut, Self.F, R]

    var _sender: Self.S
    var _f: Self.F

    @inline(.always)
    def __init__(out self, var sender: Self.S, var f: Self.F):
        self._sender = sender^
        self._f = f^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._sender^, self._f^, receiver^)


# ===-----------------------------------------------------------------------===#
# LetValue
# ===-----------------------------------------------------------------------===#


struct LetValueReceiver[
    S: Sender,
    SOut: Sender,
    F: def(var S.Value) -> SOut,
    R: Receiver,
](Receiver, StopTokenProvider):
    var _f: Self.F
    var _r: Self.R
    var _state_ptr: MutPointer[
        LetValueOp[Self.S, Self.SOut, Self.F, Self.R], MutUntrackedOrigin
    ]

    @inline(.always)
    def __init__(
        out self,
        var f: Self.F,
        var r: Self.R,
        state_ptr: MutPointer[
            LetValueOp[Self.S, Self.SOut, Self.F, Self.R], MutUntrackedOrigin
        ],
    ):
        self._f = f^
        self._r = r^
        self._state_ptr = state_ptr

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed_val = _take_typed[Self.S.Value](value^)
        var next_sender = self._f(typed_val^)
        self._state_ptr[].start_second(next_sender^, self._r^, worker)

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        comptime assert (
            Self.S.Error == Self.SOut.Error
        ), "LetValue requires S.Error == SOut.Error"
        comptime assert (
            E == Self.SOut.Error
        ), "LetValueReceiver error type mismatch with SOut.Error"
        self._r^.set_error(worker, rebind_var[Self.SOut.Error](err^))

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        self._r^.set_stopped(worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        comptime if conforms_to(Self.R, StopTokenProvider):
            return (
                Pointer(to=self._r)
                .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                .get_stop_token()
            )
        return StopToken()


struct LetValueOp[
    S: Sender,
    SOut: Sender,
    F: def(var S.Value) -> SOut,
    R: Receiver,
](not Movable, OperationState):
    """Pinned two-stage operation state for `LetValue` using `init_with` staging.
    """

    var _op1: PinnedSlot[
        Self.S.OpState[LetValueReceiver[Self.S, Self.SOut, Self.F, Self.R]]
    ]
    var _op2: PinnedSlot[Self.SOut.OpState[Self.R]]
    var _has_op2: Bool

    @inline(.always)
    def __init__(out self):
        comptime assert (
            Self.S.Error == Self.SOut.Error
        ), "LetValue requires S.Error == SOut.Error"
        self._op1 = PinnedSlot[
            Self.S.OpState[LetValueReceiver[Self.S, Self.SOut, Self.F, Self.R]]
        ]()
        self._op2 = PinnedSlot[Self.SOut.OpState[Self.R]]()
        self._has_op2 = False

    @inline(.always)
    def init_first(
        mut self,
        var sender: Self.S,
        var f: Self.F,
        var recv: Self.R,
    ):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        var staged_s = MaybeUninit[Self.S](sender^)
        var staged_r = MaybeUninit[
            LetValueReceiver[Self.S, Self.SOut, Self.F, Self.R]
        ](
            LetValueReceiver[Self.S, Self.SOut, Self.F, Self.R](
                f^, recv^, self_ptr
            )
        )
        var sp = staged_s.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = staged_r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def make_op1() {
            imm sp, imm rp
        } -> Self.S.OpState[
            LetValueReceiver[Self.S, Self.SOut, Self.F, Self.R]
        ]:
            return sp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        self._op1.unsafe_write(init_with=make_op1)
        staged_s^.unsafe_forget()
        staged_r^.unsafe_forget()

    @inline(.always)
    def start_second(
        mut self,
        var next_sender: Self.SOut,
        var recv: Self.R,
        mut worker: WorkerHandle,
    ):
        var staged_s2 = MaybeUninit[Self.SOut](next_sender^)
        var staged_r2 = MaybeUninit[Self.R](recv^)
        var sp = staged_s2.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = staged_r2.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def make_op2() {imm sp, imm rp} -> Self.SOut.OpState[Self.R]:
            return sp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        self._op2.unsafe_write(init_with=make_op2)
        self._has_op2 = True
        staged_s2^.unsafe_forget()
        staged_r2^.unsafe_forget()
        self._op2.unsafe_assume_init().start(worker)

    @inline(.always)
    def start(mut self, mut worker: WorkerHandle):
        self._op1.unsafe_assume_init().start(worker)

    @inline(.always)
    def __deinit__(deinit self):
        if self._has_op2:
            self._op2^.unsafe_deinit()
        else:
            self._op2^.unsafe_forget()
        self._op1^.unsafe_deinit()


struct LetValue[
    S: Sender,
    SOut: Sender,
    F: def(var S.Value) -> SOut,
](
    ComposableSender,
    StopAwareSender where conforms_to(S, StopAwareSender) and conforms_to(
        SOut, StopAwareSender
    ),
):
    """Monadic `S -> f(S.Value) -> SOut` sender supporting linear `S.Value`."""

    comptime Value = Self.SOut.Value
    comptime Error = Self.SOut.Error
    comptime OpState[R: Receiver] = LetValueOp[Self.S, Self.SOut, Self.F, R]

    var _sender: Self.S
    var _f: Self.F

    @inline(.always)
    def __init__(out self, var sender: Self.S, var f: Self.F):
        comptime assert (
            Self.S.Error == Self.SOut.Error
        ), "LetValue requires S.Error == SOut.Error"
        self._sender = sender^
        self._f = f^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        comptime assert (
            Self.S.Error == Self.SOut.Error
        ), "LetValue requires S.Error == SOut.Error"
        op = Self.OpState[R]()
        op.init_first(self._sender^, self._f^, receiver^)


# ===-----------------------------------------------------------------------===#
# WhenAll[S1, S2] (requires Value: Movable & Deinitable)
# ===-----------------------------------------------------------------------===#


struct _WhenAllBranch1Recv[S1: Sender, S2: Sender, R: Receiver](
    Receiver, StopTokenProvider
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    var _state: MutPointer[
        WhenAllOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin
    ]

    def __init__(
        out self,
        state: MutPointer[
            WhenAllOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin
        ],
    ):
        self._state = state

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S1.Value](value^)
        WhenAllOp[Self.S1, Self.S2, Self.R]._on_value1(
            self._state, typed^, worker
        )

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.S1.Error](err^)
        WhenAllOp[Self.S1, Self.S2, Self.R]._on_error1(
            self._state, typed^, worker
        )

    def set_stopped(deinit self, mut worker: WorkerHandle):
        WhenAllOp[Self.S1, Self.S2, Self.R]._on_stopped(self._state, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self._state[]._stop_src.token()


struct _WhenAllBranch2Recv[S1: Sender, S2: Sender, R: Receiver](
    Receiver, StopTokenProvider
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    var _state: MutPointer[
        WhenAllOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin
    ]

    def __init__(
        out self,
        state: MutPointer[
            WhenAllOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin
        ],
    ):
        self._state = state

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S2.Value](value^)
        WhenAllOp[Self.S1, Self.S2, Self.R]._on_value2(
            self._state, typed^, worker
        )

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.S2.Error](err^)
        WhenAllOp[Self.S1, Self.S2, Self.R]._on_error2(
            self._state, typed^, worker
        )

    def set_stopped(deinit self, mut worker: WorkerHandle):
        WhenAllOp[Self.S1, Self.S2, Self.R]._on_stopped(self._state, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self._state[]._stop_src.token()


def _dispatch_when_all_parent_stop[
    S1: Sender, S2: Sender, R: Receiver
](
    ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    _ = ctx.unsafe_bitcast[WhenAllOp[S1, S2, R]]()[]._stop_src.request_stop(
        worker
    )


struct WhenAllOp[S1: Sender, S2: Sender, R: Receiver](
    not Movable, OperationState
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    """Non-blocking `WhenAll` join state machine with `StopToken` propagation and `DRAINING` cleanup.
    """

    var _op1: PinnedSlot[
        Self.S1.OpState[_WhenAllBranch1Recv[Self.S1, Self.S2, Self.R]]
    ]
    var _op2: PinnedSlot[
        Self.S2.OpState[_WhenAllBranch2Recv[Self.S1, Self.S2, Self.R]]
    ]
    var _has_op1: Bool
    var _has_op2: Bool
    var _stop_src: StopSource
    var _parent_stop: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _val1: MaybeUninit[Self.S1.Value]
    var _val2: MaybeUninit[Self.S2.Value]
    var _has_val1: Bool
    var _has_val2: Bool
    var _err1: MaybeUninit[Self.S1.Error]
    var _has_err1: Bool
    var _err2: MaybeUninit[Self.S2.Error]
    var _has_err2: Bool
    var _stopped: Bool
    var _remaining: Int
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(out self, var recv: Self.R):
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "WhenAll requires S1.Error == S2.Error"
        self._op1 = PinnedSlot[
            Self.S1.OpState[_WhenAllBranch1Recv[Self.S1, Self.S2, Self.R]]
        ]()
        self._op2 = PinnedSlot[
            Self.S2.OpState[_WhenAllBranch2Recv[Self.S1, Self.S2, Self.R]]
        ]()
        self._has_op1 = False
        self._has_op2 = False
        self._stop_src = StopSource()
        self._parent_stop = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._val1 = MaybeUninit[Self.S1.Value]()
        self._val2 = MaybeUninit[Self.S2.Value]()
        self._has_val1 = False
        self._has_val2 = False
        self._err1 = MaybeUninit[Self.S1.Error]()
        self._has_err1 = False
        self._err2 = MaybeUninit[Self.S2.Error]()
        self._has_err2 = False
        self._stopped = False
        self._remaining = 2
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    def init_branches(mut self, var s1: Self.S1, var s2: Self.S2):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        var st1 = MaybeUninit[Self.S1](s1^)
        var r1 = MaybeUninit[_WhenAllBranch1Recv[Self.S1, Self.S2, Self.R]](
            _WhenAllBranch1Recv[Self.S1, Self.S2, Self.R](self_ptr)
        )
        var sp1 = st1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp1 = r1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def mk1() {
            imm sp1, imm rp1
        } -> Self.S1.OpState[_WhenAllBranch1Recv[Self.S1, Self.S2, Self.R]]:
            return sp1.unsafe_take_pointee().connect(rp1.unsafe_take_pointee())

        self_ptr[]._op1.unsafe_write(init_with=mk1)
        self_ptr[]._has_op1 = True
        st1^.unsafe_forget()
        r1^.unsafe_forget()

        var st2 = MaybeUninit[Self.S2](s2^)
        var r2 = MaybeUninit[_WhenAllBranch2Recv[Self.S1, Self.S2, Self.R]](
            _WhenAllBranch2Recv[Self.S1, Self.S2, Self.R](self_ptr)
        )
        var sp2 = st2.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp2 = r2.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def mk2() {
            imm sp2, imm rp2
        } -> Self.S2.OpState[_WhenAllBranch2Recv[Self.S1, Self.S2, Self.R]]:
            return sp2.unsafe_take_pointee().connect(rp2.unsafe_take_pointee())

        self_ptr[]._op2.unsafe_write(init_with=mk2)
        self_ptr[]._has_op2 = True
        st2^.unsafe_forget()
        r2^.unsafe_forget()

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        Self._start_ptr(self_ptr, worker)

    @staticmethod
    def _start_ptr(
        self_ptr: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._has_recv:
                var tok = (
                    self_ptr[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        _ = self_ptr[]._stop_src.request_stop(worker)
                    else:
                        self_ptr[]._parent_stop.arm(
                            tok^,
                            _dispatch_when_all_parent_stop[
                                Self.S1, Self.S2, Self.R
                            ],
                            self_ptr.unsafe_bitcast[NoneType](),
                        )
                        _ = self_ptr[]._parent_stop.register(worker)
        if self_ptr[]._has_op1:
            self_ptr[]._op1.unsafe_assume_init().start(worker)
        if self_ptr[]._has_op2:
            self_ptr[]._op2.unsafe_assume_init().start(worker)

    @staticmethod
    def _finish_if_ready(
        self_ptr: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "WhenAll requires S1.Error == S2.Error"
        self_ptr[]._remaining -= 1
        if self_ptr[]._remaining > 0 or not self_ptr[]._has_recv:
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._parent_stop.unregister_if_registered()
        self_ptr[]._has_recv = False
        var r = self_ptr[]._recv.unsafe_ptr().unsafe_take_pointee()
        if self_ptr[]._has_err1:
            self_ptr[]._has_err1 = False
            var e = self_ptr[]._err1.unsafe_ptr().unsafe_take_pointee()
            r^.set_error(worker, e^)
        elif self_ptr[]._has_err2:
            self_ptr[]._has_err2 = False
            var e = rebind_var[Self.S1.Error](
                self_ptr[]._err2.unsafe_ptr().unsafe_take_pointee()
            )
            r^.set_error(worker, e^)
        elif self_ptr[]._stopped:
            r^.set_stopped(worker)
        else:
            self_ptr[]._has_val1 = False
            self_ptr[]._has_val2 = False
            var v1 = self_ptr[]._val1.unsafe_ptr().unsafe_take_pointee()
            var v2 = self_ptr[]._val2.unsafe_ptr().unsafe_take_pointee()
            var pair = Tuple[Self.S1.Value, Self.S2.Value](v1^, v2^)
            r^.set_value(worker, pair^)

    @staticmethod
    def _on_value1(
        self_ptr: MutPointer[Self, MutUntrackedOrigin],
        var v: Self.S1.Value,
        mut worker: WorkerHandle,
    ):
        if (
            not self_ptr[]._has_err1
            and not self_ptr[]._has_err2
            and not self_ptr[]._stopped
        ):
            self_ptr[]._val1.unsafe_write(v^)
            self_ptr[]._has_val1 = True
        else:
            _drop_if_deinitable(v^)
        Self._finish_if_ready(self_ptr, worker)

    @staticmethod
    def _on_value2(
        self_ptr: MutPointer[Self, MutUntrackedOrigin],
        var v: Self.S2.Value,
        mut worker: WorkerHandle,
    ):
        if (
            not self_ptr[]._has_err1
            and not self_ptr[]._has_err2
            and not self_ptr[]._stopped
        ):
            self_ptr[]._val2.unsafe_write(v^)
            self_ptr[]._has_val2 = True
        else:
            _drop_if_deinitable(v^)
        Self._finish_if_ready(self_ptr, worker)

    @staticmethod
    def _on_error1(
        self_ptr: MutPointer[Self, MutUntrackedOrigin],
        var e: Self.S1.Error,
        mut worker: WorkerHandle,
    ):
        var trigger_stop = False
        if (
            not self_ptr[]._has_err1
            and not self_ptr[]._has_err2
            and not self_ptr[]._stopped
        ):
            self_ptr[]._err1.unsafe_write(e^)
            self_ptr[]._has_err1 = True
            if self_ptr[]._has_val2:
                self_ptr[]._has_val2 = False
                self_ptr[]._val2.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.S2.Value, Deinitable]
                ]().unsafe_deinit_pointee()
            trigger_stop = True
        if trigger_stop:
            _ = self_ptr[]._stop_src.request_stop(worker)
        Self._finish_if_ready(self_ptr, worker)

    @staticmethod
    def _on_error2(
        self_ptr: MutPointer[Self, MutUntrackedOrigin],
        var e: Self.S2.Error,
        mut worker: WorkerHandle,
    ):
        var trigger_stop = False
        if (
            not self_ptr[]._has_err1
            and not self_ptr[]._has_err2
            and not self_ptr[]._stopped
        ):
            self_ptr[]._err2.unsafe_write(e^)
            self_ptr[]._has_err2 = True
            if self_ptr[]._has_val1:
                self_ptr[]._has_val1 = False
                self_ptr[]._val1.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.S1.Value, Deinitable]
                ]().unsafe_deinit_pointee()
            trigger_stop = True
        if trigger_stop:
            _ = self_ptr[]._stop_src.request_stop(worker)
        Self._finish_if_ready(self_ptr, worker)

    @staticmethod
    def _on_stopped(
        self_ptr: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var trigger_stop = False
        if (
            not self_ptr[]._has_err1
            and not self_ptr[]._has_err2
            and not self_ptr[]._stopped
        ):
            self_ptr[]._stopped = True
            if self_ptr[]._has_val1:
                self_ptr[]._has_val1 = False
                self_ptr[]._val1.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.S1.Value, Deinitable]
                ]().unsafe_deinit_pointee()
            if self_ptr[]._has_val2:
                self_ptr[]._has_val2 = False
                self_ptr[]._val2.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.S2.Value, Deinitable]
                ]().unsafe_deinit_pointee()
            trigger_stop = True
        if trigger_stop:
            _ = self_ptr[]._stop_src.request_stop(worker)
        Self._finish_if_ready(self_ptr, worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._parent_stop.unregister_if_registered()
        if self._has_val1:
            self._val1.unsafe_ptr().unsafe_bitcast[
                downcast[Self.S1.Value, Deinitable]
            ]().unsafe_deinit_pointee()
        if self._has_val2:
            self._val2.unsafe_ptr().unsafe_bitcast[
                downcast[Self.S2.Value, Deinitable]
            ]().unsafe_deinit_pointee()
        if self._has_err1:
            self._err1.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_err2:
            self._err2.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._val1^.unsafe_forget()
        self._val2^.unsafe_forget()
        self._err1^.unsafe_forget()
        self._err2^.unsafe_forget()
        self._recv^.unsafe_forget()
        if self._has_op2:
            self._op2^.unsafe_deinit()
        else:
            self._op2^.unsafe_forget()
        if self._has_op1:
            self._op1^.unsafe_deinit()
        else:
            self._op1^.unsafe_forget()


struct WhenAll[S1: Sender, S2: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S1, StopAwareSender) and conforms_to(
        S2, StopAwareSender
    ),
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    """Joins two senders, returning `Tuple[S1.Value, S2.Value]` (requires `Deinitable` values).
    """

    comptime Value = Tuple[Self.S1.Value, Self.S2.Value]
    comptime Error = Self.S1.Error
    comptime OpState[R: Receiver] = WhenAllOp[Self.S1, Self.S2, R]

    var _s1: Self.S1
    var _s2: Self.S2

    def __init__(out self, var s1: Self.S1, var s2: Self.S2):
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "WhenAll requires S1.Error == S2.Error"
        self._s1 = s1^
        self._s2 = s2^

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "WhenAll requires S1.Error == S2.Error"
        op = Self.OpState[R](receiver^)
        op.init_branches(self._s1^, self._s2^)


# ===-----------------------------------------------------------------------===#
# IoSelect[S1, S2] (requires Value: Movable & Deinitable)
# ===-----------------------------------------------------------------------===#


__union SelectValue[A: Movable & Deinitable, B: Movable & Deinitable](
    Deinitable, Movable
):
    """Tagged union result for `IoSelect[S1, S2]` (overlays arms; works when `A == B`).
    """

    case first(Self.A)
    case second(Self.B)

    @inline(.always)
    def is_first(self) -> Bool:
        match self:
            case .first(_):
                return True
            case .second(_):
                return False

    @inline(.always)
    def is_second(self) -> Bool:
        match self:
            case .second(_):
                return True
            case .first(_):
                return False

    @inline(.always)
    def take_first(deinit self) -> Self.A:
        match self:
            case .first(ref a):
                var out = (
                    Pointer(to=a).unsafe_mut_cast[True]().unsafe_take_pointee()
                )
                forget_deinit(self^)
                return out^
            case .second(_):
                abort(t"SelectValue.take_first() called on .second")

    @inline(.always)
    def take_second(deinit self) -> Self.B:
        match self:
            case .second(ref b):
                var out = (
                    Pointer(to=b).unsafe_mut_cast[True]().unsafe_take_pointee()
                )
                forget_deinit(self^)
                return out^
            case .first(_):
                abort(t"SelectValue.take_second() called on .first")


struct _SelectBranch1Recv[S1: Sender, S2: Sender, R: Receiver](
    Receiver, StopTokenProvider
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    var _state: MutPointer[
        IoSelectOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin
    ]

    def __init__(
        out self,
        state: MutPointer[
            IoSelectOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin
        ],
    ):
        self._state = state

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S1.Value](value^)
        self._state[].on_value1(typed^, worker)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.S1.Error](err^)
        self._state[].on_error1(typed^, worker)

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self._state[].on_stopped(worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self._state[].stop_token()


struct _SelectBranch2Recv[S1: Sender, S2: Sender, R: Receiver](
    Receiver, StopTokenProvider
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    var _state: MutPointer[
        IoSelectOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin
    ]

    def __init__(
        out self,
        state: MutPointer[
            IoSelectOp[Self.S1, Self.S2, Self.R], MutUntrackedOrigin
        ],
    ):
        self._state = state

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S2.Value](value^)
        self._state[].on_value2(typed^, worker)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.S2.Error](err^)
        self._state[].on_error2(typed^, worker)

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self._state[].on_stopped(worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self._state[].stop_token()


def _dispatch_select_parent_stop[
    S1: Sender, S2: Sender, R: Receiver
](
    ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    var st = ctx.unsafe_bitcast[IoSelectOp[S1, S2, R]]()
    var trigger = False
    if st[]._winner == 0:
        st[]._winner = 5
        trigger = True
    if trigger:
        _ = st[]._stop_src.request_stop(worker)


struct IoSelectOp[S1: Sender, S2: Sender, R: Receiver](
    not Movable, OperationState
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    """Non-blocking `IoSelect` race state machine (`Draining` until loser completes).
    """

    var _op1: PinnedSlot[
        Self.S1.OpState[_SelectBranch1Recv[Self.S1, Self.S2, Self.R]]
    ]
    var _op2: PinnedSlot[
        Self.S2.OpState[_SelectBranch2Recv[Self.S1, Self.S2, Self.R]]
    ]
    var _has_op1: Bool
    var _has_op2: Bool
    var _stop_src: StopSource
    var _parent_stop: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _winner: UInt8  # 0=none, 1=val1, 2=val2, 3=err1, 4=err2, 5=stopped
    var _val1: MaybeUninit[Self.S1.Value]
    var _val2: MaybeUninit[Self.S2.Value]
    var _err1: MaybeUninit[Self.S1.Error]
    var _err2: MaybeUninit[Self.S2.Error]
    var _remaining: Int
    var _draining: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(out self, var recv: Self.R):
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "IoSelect requires S1.Error == S2.Error"
        self._op1 = PinnedSlot[
            Self.S1.OpState[_SelectBranch1Recv[Self.S1, Self.S2, Self.R]]
        ]()
        self._op2 = PinnedSlot[
            Self.S2.OpState[_SelectBranch2Recv[Self.S1, Self.S2, Self.R]]
        ]()
        self._has_op1 = False
        self._has_op2 = False
        self._stop_src = StopSource()
        self._parent_stop = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._winner = 0
        self._val1 = MaybeUninit[Self.S1.Value]()
        self._val2 = MaybeUninit[Self.S2.Value]()
        self._err1 = MaybeUninit[Self.S1.Error]()
        self._err2 = MaybeUninit[Self.S2.Error]()
        self._remaining = 2
        self._draining = False
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    @inline(.always)
    def stop_token(mut self) -> StopToken:
        return self._stop_src.token()

    def init_branches(mut self, var s1: Self.S1, var s2: Self.S2):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        var st1 = MaybeUninit[Self.S1](s1^)
        var r1 = MaybeUninit[_SelectBranch1Recv[Self.S1, Self.S2, Self.R]](
            _SelectBranch1Recv[Self.S1, Self.S2, Self.R](self_ptr)
        )
        var sp1 = st1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp1 = r1.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def mk1() {
            imm sp1, imm rp1
        } -> Self.S1.OpState[_SelectBranch1Recv[Self.S1, Self.S2, Self.R]]:
            return sp1.unsafe_take_pointee().connect(rp1.unsafe_take_pointee())

        self._op1.unsafe_write(init_with=mk1)
        self._has_op1 = True
        st1^.unsafe_forget()
        r1^.unsafe_forget()

        var st2 = MaybeUninit[Self.S2](s2^)
        var r2 = MaybeUninit[_SelectBranch2Recv[Self.S1, Self.S2, Self.R]](
            _SelectBranch2Recv[Self.S1, Self.S2, Self.R](self_ptr)
        )
        var sp2 = st2.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp2 = r2.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def mk2() {
            imm sp2, imm rp2
        } -> Self.S2.OpState[_SelectBranch2Recv[Self.S1, Self.S2, Self.R]]:
            return sp2.unsafe_take_pointee().connect(rp2.unsafe_take_pointee())

        self._op2.unsafe_write(init_with=mk2)
        self._has_op2 = True
        st2^.unsafe_forget()
        r2^.unsafe_forget()

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._has_recv:
                var tok = (
                    self_ptr[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        if self_ptr[]._winner == 0:
                            self_ptr[]._winner = 5
                        _ = self_ptr[]._stop_src.request_stop(worker)
                    else:
                        self_ptr[]._parent_stop.arm(
                            tok^,
                            _dispatch_select_parent_stop[
                                Self.S1, Self.S2, Self.R
                            ],
                            self_ptr.unsafe_bitcast[NoneType](),
                        )
                        _ = self_ptr[]._parent_stop.register(worker)
        if self_ptr[]._has_op1:
            self_ptr[]._op1.unsafe_assume_init().start(worker)
        # Both branches start so lifetime/drain invariant matches multi-branch race.
        if self_ptr[]._has_op2:
            self_ptr[]._op2.unsafe_assume_init().start(worker)

    def _deliver_if_drained(mut self, mut worker: WorkerHandle):
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "IoSelect requires S1.Error == S2.Error"
        self._remaining -= 1
        if self._remaining > 0:
            self._draining = True
            return
        self._draining = False
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._parent_stop.unregister_if_registered()
        if not self._has_recv:
            return
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        var w = self._winner
        self._winner = 0
        if w == 1:
            var v1 = self._val1.unsafe_ptr().unsafe_take_pointee()
            var sv = SelectValue[
                downcast[Self.S1.Value, Deinitable],
                downcast[Self.S2.Value, Deinitable],
            ].first(
                Pointer(to=v1)
                .unsafe_bitcast[downcast[Self.S1.Value, Deinitable]]()
                .unsafe_take_pointee()
            )
            forget_deinit(v1^)
            r^.set_value(worker, sv^)
        elif w == 2:
            var v2 = self._val2.unsafe_ptr().unsafe_take_pointee()
            var sv = SelectValue[
                downcast[Self.S1.Value, Deinitable],
                downcast[Self.S2.Value, Deinitable],
            ].second(
                Pointer(to=v2)
                .unsafe_bitcast[downcast[Self.S2.Value, Deinitable]]()
                .unsafe_take_pointee()
            )
            forget_deinit(v2^)
            r^.set_value(worker, sv^)
        elif w == 3:
            var e1 = self._err1.unsafe_ptr().unsafe_take_pointee()
            r^.set_error(worker, e1^)
        elif w == 4:
            var e2 = rebind_var[Self.S1.Error](
                self._err2.unsafe_ptr().unsafe_take_pointee()
            )
            r^.set_error(worker, e2^)
        else:
            r^.set_stopped(worker)

    def on_value1(mut self, var v: Self.S1.Value, mut worker: WorkerHandle):
        var trigger_stop = False
        if self._winner == 0:
            self._winner = 1
            self._val1.unsafe_write(v^)
            trigger_stop = True
        else:
            _drop_if_deinitable(v^)
        if trigger_stop:
            _ = self._stop_src.request_stop(worker)
        self._deliver_if_drained(worker)

    def on_value2(mut self, var v: Self.S2.Value, mut worker: WorkerHandle):
        var trigger_stop = False
        if self._winner == 0:
            self._winner = 2
            self._val2.unsafe_write(v^)
            trigger_stop = True
        else:
            _drop_if_deinitable(v^)
        if trigger_stop:
            _ = self._stop_src.request_stop(worker)
        self._deliver_if_drained(worker)

    def on_error1(mut self, var e: Self.S1.Error, mut worker: WorkerHandle):
        var trigger_stop = False
        if self._winner == 0:
            self._winner = 3
            self._err1.unsafe_write(e^)
            trigger_stop = True
        if trigger_stop:
            _ = self._stop_src.request_stop(worker)
        self._deliver_if_drained(worker)

    def on_error2(mut self, var e: Self.S2.Error, mut worker: WorkerHandle):
        var trigger_stop = False
        if self._winner == 0:
            self._winner = 4
            self._err2.unsafe_write(e^)
            trigger_stop = True
        if trigger_stop:
            _ = self._stop_src.request_stop(worker)
        self._deliver_if_drained(worker)

    def on_stopped(mut self, mut worker: WorkerHandle):
        var trigger_stop = False
        if self._winner == 0:
            self._winner = 5
            trigger_stop = True
        if trigger_stop:
            _ = self._stop_src.request_stop(worker)
        self._deliver_if_drained(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._parent_stop.unregister_if_registered()
        if self._winner == 1:
            self._val1.unsafe_ptr().unsafe_bitcast[
                downcast[Self.S1.Value, Deinitable]
            ]().unsafe_deinit_pointee()
        elif self._winner == 2:
            self._val2.unsafe_ptr().unsafe_bitcast[
                downcast[Self.S2.Value, Deinitable]
            ]().unsafe_deinit_pointee()
        elif self._winner == 3:
            self._err1.unsafe_ptr().unsafe_deinit_pointee()
        elif self._winner == 4:
            self._err2.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._val1^.unsafe_forget()
        self._val2^.unsafe_forget()
        self._err1^.unsafe_forget()
        self._err2^.unsafe_forget()
        self._recv^.unsafe_forget()
        if self._has_op2:
            self._op2^.unsafe_deinit()
        else:
            self._op2^.unsafe_forget()
        if self._has_op1:
            self._op1^.unsafe_deinit()
        else:
            self._op1^.unsafe_forget()


struct IoSelect[S1: Sender, S2: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S1, StopAwareSender) and conforms_to(
        S2, StopAwareSender
    ),
) where conforms_to(S1.Value, Deinitable) and conforms_to(S2.Value, Deinitable):
    """Races two senders; enters non-blocking `Draining` until the losing branch finishes.
    """

    comptime Value = SelectValue[
        downcast[Self.S1.Value, Deinitable],
        downcast[Self.S2.Value, Deinitable],
    ]
    comptime Error = Self.S1.Error
    comptime OpState[R: Receiver] = IoSelectOp[Self.S1, Self.S2, R]

    var _s1: Self.S1
    var _s2: Self.S2

    def __init__(out self, var s1: Self.S1, var s2: Self.S2):
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "IoSelect requires S1.Error == S2.Error"
        self._s1 = s1^
        self._s2 = s2^

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        comptime assert (
            Self.S1.Error == Self.S2.Error
        ), "IoSelect requires S1.Error == S2.Error"
        op = Self.OpState[R](receiver^)
        op.init_branches(self._s1^, self._s2^)


# ===-----------------------------------------------------------------------===#
# SleepSender (Zero-Allocation TimingWheel Delay Sender)
# ===-----------------------------------------------------------------------===#


struct SleepOp[R: Receiver](not Movable, OperationState):
    """Zero-allocation `TimingWheel` delay operation state (stop-token aware).
    """

    var _header: IntrusiveOpHeader
    var _recv: MaybeUninit[Self.R]
    var _timer: TimerNode
    var _delay_ns: UInt64
    var _stop_slot: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _has_recv: Bool
    var _done: Bool

    @inline(.always)
    def __init__(out self, delay_ns: UInt64, var recv: Self.R):
        self._header = IntrusiveOpHeader(OpKind.TIMEOUT, Self._on_timer)
        self._recv = MaybeUninit[Self.R](recv^)
        self._timer = TimerNode()
        self._delay_ns = delay_ns
        self._stop_slot = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._has_recv = True
        self._done = False

    @staticmethod
    def _on_timer(
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        var sp = op.unsafe_bitcast[Self]()
        if sp[]._done:
            return
        sp[]._done = True
        sp[]._header.state = OpStateCode.DONE
        comptime if conforms_to(Self.R, StopTokenProvider):
            sp[]._stop_slot.unregister_if_registered()
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, NoneType())

    @staticmethod
    def _on_stop(
        ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var sp = ctx.unsafe_bitcast[Self]()
        if sp[]._done:
            return
        sp[]._done = True
        sp[]._header.state = OpStateCode.DONE
        worker.cancel_timer(
            Pointer(to=sp[]._timer).unsafe_origin_cast[MutUntrackedOrigin]()
        )
        if sp[]._has_recv:
            sp[]._has_recv = False
            var r = sp[]._recv.unsafe_ptr().unsafe_take_pointee()
            r^.set_stopped(worker)

    @inline(.always)
    def start(mut self, mut worker: WorkerHandle):
        # Escape whole `self` (not sub-field `_header`) so LLVM SROA never splits
        # and dead-store-eliminates fields past offset 32.
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._has_recv:
                var tok = (
                    self_ptr[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        self_ptr[]._done = True
                        self_ptr[]._header.state = OpStateCode.DONE
                        self_ptr[]._has_recv = False
                        var r = (
                            self_ptr[]._recv.unsafe_ptr().unsafe_take_pointee()
                        )
                        r^.set_stopped(worker)
                        return
                    self_ptr[]._stop_slot.arm(
                        tok^,
                        Self._on_stop,
                        self_ptr.unsafe_bitcast[NoneType](),
                    )
        self_ptr[]._header.reset(OpKind.TIMEOUT, Self._on_timer)
        self_ptr[]._header.state = OpStateCode.SUBMITTED
        var hdr_ptr = self_ptr.unsafe_bitcast[IntrusiveOpHeader]()
        var t_ptr = Pointer(to=self_ptr[]._timer).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        t_ptr[].header = Optional(hdr_ptr)
        worker.schedule_timer(t_ptr, self_ptr[]._delay_ns)
        comptime if conforms_to(Self.R, StopTokenProvider):
            if not self_ptr[]._done:
                _ = self_ptr[]._stop_slot.register(worker)

    @inline(.always)
    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._stop_slot.unregister_if_registered()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()


struct SleepSender(ComposableSender, StopAwareSender):
    """Zero-allocation `TimingWheel` delay sender completing with `None`."""

    comptime Value = NoneType
    comptime Error = IoError
    comptime OpState[R: Receiver] = SleepOp[R]

    var delay_ns: UInt64

    @inline(.always)
    def __init__(out self, delay_ns: UInt64):
        self.delay_ns = delay_ns

    @inline(.always)
    def __init__(out self, duration: Duration):
        self.delay_ns = duration.as_ns()

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self.delay_ns, receiver^)


# ===-----------------------------------------------------------------------===#
# WithTimeout[S] (supports Deinitable values & StopAwareSender linear senders)
# ===-----------------------------------------------------------------------===#


def _with_timeout_timer_cb(
    hdr_ptr: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    var box_ptr = hdr_ptr.unsafe_bitcast[_TimeoutTimerBox]()
    box_ptr[].on_fire(box_ptr[].owner, worker)


def _noop_timeout_fire(
    owner: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
):
    pass


struct _TimeoutTimerBox(Defaultable, not Movable):
    """Offset-0 `IntrusiveOpHeader` overlay for `WithTimeout` timer callbacks.
    """

    var hdr: IntrusiveOpHeader
    var owner: MutOpaquePointer[MutUntrackedOrigin]
    var on_fire: def(
        MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
    ) thin -> None

    def __init__(out self):
        self.hdr = IntrusiveOpHeader(OpKind.TIMEOUT, _with_timeout_timer_cb)
        self.owner = MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8)
        self.on_fire = _noop_timeout_fire


struct _WithTimeoutInnerRecv[S: Sender, R: Receiver](
    Receiver, StopTokenProvider
):
    var _state: MutPointer[WithTimeoutOp[Self.S, Self.R], MutUntrackedOrigin]

    def __init__(
        out self,
        state: MutPointer[WithTimeoutOp[Self.S, Self.R], MutUntrackedOrigin],
    ):
        self._state = state

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.S.Value](value^)
        self._state[].on_inner_value(typed^, worker)

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.S.Error](err^)
        self._state[].on_inner_error(typed^, worker)

    def set_stopped(deinit self, mut worker: WorkerHandle):
        self._state[].on_inner_stopped(worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self._state[].stop_token()


def _dispatch_timeout_fire[
    S: Sender, R: Receiver
](owner: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle):
    var st = owner.unsafe_bitcast[WithTimeoutOp[S, R]]()
    st[].on_timer_fired(worker)


def _dispatch_timeout_parent_stop[
    S: Sender, R: Receiver
](owner: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle):
    var st = owner.unsafe_bitcast[WithTimeoutOp[S, R]]()
    st[].on_parent_stop(worker)


struct WithTimeoutOp[S: Sender, R: Receiver](not Movable, OperationState):
    """Non-blocking `WithTimeout` state machine (`Draining` on timeout or parent stop).
    """

    var _inner_op: PinnedSlot[
        Self.S.OpState[_WithTimeoutInnerRecv[Self.S, Self.R]]
    ]
    var _has_inner: Bool
    var _timer_node: TimerNode
    var _timer_box: _TimeoutTimerBox
    var _stop_src: StopSource
    var _parent_stop: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _delay_ns: UInt64
    var _val: MaybeUninit[Self.S.Value]
    var _err: MaybeUninit[Self.S.Error]
    var _outcome: UInt8  # 0=pending, 1=val, 2=err, 3=stopped, 4=timed_out
    var _inner_done: Bool
    var _timer_done: Bool
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(out self, delay_ns: UInt64, var recv: Self.R):
        comptime assert (
            Self.S.Error == IoError
        ), "WithTimeout requires S.Error == IoError"
        comptime assert conforms_to(Self.S.Value, Deinitable) or conforms_to(
            Self.S, StopAwareSender
        ), (
            "WithTimeout requires S.Value to be Deinitable or S to conform to"
            " StopAwareSender"
        )
        self._inner_op = PinnedSlot[
            Self.S.OpState[_WithTimeoutInnerRecv[Self.S, Self.R]]
        ]()
        self._has_inner = False
        self._timer_node = TimerNode()
        self._timer_box = _TimeoutTimerBox()
        self._stop_src = StopSource()
        self._parent_stop = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._delay_ns = delay_ns
        self._val = MaybeUninit[Self.S.Value]()
        self._err = MaybeUninit[Self.S.Error]()
        self._outcome = 0
        self._inner_done = False
        self._timer_done = False
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    def init_inner(mut self, var sender: Self.S):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        self._timer_box.owner = self_ptr.unsafe_bitcast[NoneType]()
        self._timer_box.on_fire = _dispatch_timeout_fire[Self.S, Self.R]
        var st = MaybeUninit[Self.S](sender^)
        var r = MaybeUninit[_WithTimeoutInnerRecv[Self.S, Self.R]](
            _WithTimeoutInnerRecv[Self.S, Self.R](self_ptr)
        )
        var sp = st.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def mk() {
            imm sp, imm rp
        } -> Self.S.OpState[_WithTimeoutInnerRecv[Self.S, Self.R]]:
            return sp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        self._inner_op.unsafe_write(init_with=mk)
        self._has_inner = True
        st^.unsafe_forget()
        r^.unsafe_forget()

    @inline(.always)
    def stop_token(mut self) -> StopToken:
        return self._stop_src.token()

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        var parent_already_stopped = False
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._has_recv:
                var tok = (
                    self_ptr[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        parent_already_stopped = True
                    else:
                        self_ptr[]._parent_stop.arm(
                            tok^,
                            _dispatch_timeout_parent_stop[Self.S, Self.R],
                            self_ptr.unsafe_bitcast[NoneType](),
                        )
        if parent_already_stopped:
            self_ptr[]._outcome = 3
            self_ptr[]._timer_done = True
            _ = self_ptr[]._stop_src.request_stop(worker)
            if self_ptr[]._has_inner:
                self_ptr[]._inner_op.unsafe_assume_init().start(worker)
            return

        self_ptr[]._timer_box.hdr.reset(OpKind.TIMEOUT, _with_timeout_timer_cb)
        self_ptr[]._timer_box.hdr.state = OpStateCode.SUBMITTED
        # Escape whole `_timer_box` (offset 0 is `hdr`) so LLVM SROA cannot split it.
        var hdr_ptr = (
            Pointer(to=self_ptr[]._timer_box)
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[IntrusiveOpHeader]()
        )
        var tn_ptr = Pointer(to=self_ptr[]._timer_node).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        tn_ptr[].header = hdr_ptr
        worker.schedule_timer(tn_ptr, self_ptr[]._delay_ns)
        comptime if conforms_to(Self.R, StopTokenProvider):
            _ = self_ptr[]._parent_stop.register(worker)
        if self_ptr[]._has_inner:
            self_ptr[]._inner_op.unsafe_assume_init().start(worker)

    def _try_complete(mut self, mut worker: WorkerHandle):
        comptime assert (
            Self.S.Error == IoError
        ), "WithTimeout requires S.Error == IoError"
        if not self._inner_done or not self._timer_done or not self._has_recv:
            return
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._parent_stop.unregister_if_registered()
        self._has_recv = False
        var r = self._recv.unsafe_ptr().unsafe_take_pointee()
        var out_code = self._outcome
        self._outcome = 0
        if out_code == 1:
            var v = self._val.unsafe_ptr().unsafe_take_pointee()
            r^.set_value(worker, v^)
        elif out_code == 2:
            var e = rebind_var[IoError](
                self._err.unsafe_ptr().unsafe_take_pointee()
            )
            r^.set_error(worker, e)
        elif out_code == 3:
            r^.set_stopped(worker)
        else:
            r^.set_error(worker, IoError.TIMED_OUT)

    def on_inner_value(mut self, var v: Self.S.Value, mut worker: WorkerHandle):
        self._inner_done = True
        if self._outcome == 0:
            self._outcome = 1
            self._val.unsafe_write(v^)
            if not self._timer_done:
                self._timer_done = True
                worker.cancel_timer(
                    Pointer(to=self._timer_node).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
        else:
            comptime if conforms_to(Self.S.Value, Deinitable):
                _drop_if_deinitable(v^)
            else:
                debug_assert(
                    False,
                    (
                        "StopAwareSender delivered linear value after"
                        " stop_requested()"
                    ),
                )
                forget_deinit(v^)
        self._try_complete(worker)

    def on_inner_error(mut self, var e: Self.S.Error, mut worker: WorkerHandle):
        self._inner_done = True
        if self._outcome == 0:
            self._outcome = 2
            self._err.unsafe_write(e^)
            if not self._timer_done:
                self._timer_done = True
                worker.cancel_timer(
                    Pointer(to=self._timer_node).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
        self._try_complete(worker)

    def on_inner_stopped(mut self, mut worker: WorkerHandle):
        self._inner_done = True
        if self._outcome == 0:
            self._outcome = 3
            if not self._timer_done:
                self._timer_done = True
                worker.cancel_timer(
                    Pointer(to=self._timer_node).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
        self._try_complete(worker)

    def on_timer_fired(mut self, mut worker: WorkerHandle):
        self._timer_done = True
        if self._outcome == 0:
            self._outcome = 4
            _ = self._stop_src.request_stop(worker)
        self._try_complete(worker)

    def on_parent_stop(mut self, mut worker: WorkerHandle):
        if self._outcome == 0:
            self._outcome = 3
            if not self._timer_done:
                self._timer_done = True
                worker.cancel_timer(
                    Pointer(to=self._timer_node).unsafe_origin_cast[
                        MutUntrackedOrigin
                    ]()
                )
            _ = self._stop_src.request_stop(worker)
        self._try_complete(worker)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._parent_stop.unregister_if_registered()
        if self._outcome == 1:
            comptime if conforms_to(Self.S.Value, Deinitable):
                self._val.unsafe_ptr().unsafe_bitcast[
                    downcast[Self.S.Value, Deinitable]
                ]().unsafe_deinit_pointee()
            else:
                debug_assert(
                    False, "WithTimeoutOp dropped with undelivered linear value"
                )
        elif self._outcome == 2:
            self._err.unsafe_ptr().unsafe_deinit_pointee()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._val^.unsafe_forget()
        self._err^.unsafe_forget()
        self._recv^.unsafe_forget()
        if self._has_inner:
            self._inner_op^.unsafe_deinit()
        else:
            self._inner_op^.unsafe_forget()


struct WithTimeout[S: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S, StopAwareSender),
):
    """Wraps `S` with a `TimingWheel` deadline (`IoError.TIMED_OUT` on expiry).
    """

    comptime Value = Self.S.Value
    comptime Error = IoError
    comptime OpState[R: Receiver] = WithTimeoutOp[Self.S, R]

    var _sender: Self.S
    var _delay_ns: UInt64

    @inline(.always)
    def __init__(out self, var sender: Self.S, delay_ns: UInt64):
        comptime assert (
            Self.S.Error == IoError
        ), "WithTimeout requires S.Error == IoError"
        comptime assert conforms_to(Self.S.Value, Deinitable) or conforms_to(
            Self.S, StopAwareSender
        ), (
            "WithTimeout requires S.Value to be Deinitable or S to conform to"
            " StopAwareSender"
        )
        self._sender = sender^
        self._delay_ns = delay_ns

    @inline(.always)
    def __init__(out self, var sender: Self.S, duration: Duration):
        comptime assert (
            Self.S.Error == IoError
        ), "WithTimeout requires S.Error == IoError"
        comptime assert conforms_to(Self.S.Value, Deinitable) or conforms_to(
            Self.S, StopAwareSender
        ), (
            "WithTimeout requires S.Value to be Deinitable or S to conform to"
            " StopAwareSender"
        )
        self._sender = sender^
        self._delay_ns = duration.as_ns()

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        comptime assert (
            Self.S.Error == IoError
        ), "WithTimeout requires S.Error == IoError"
        comptime assert conforms_to(Self.S.Value, Deinitable) or conforms_to(
            Self.S, StopAwareSender
        ), (
            "WithTimeout requires S.Value to be Deinitable or S to conform to"
            " StopAwareSender"
        )
        op = Self.OpState[R](self._delay_ns, receiver^)
        op.init_inner(self._sender^)


# ===-----------------------------------------------------------------------===#
# WithStopToken[S] (zero-allocation stop-token injection for StopAwareSenders)
# ===-----------------------------------------------------------------------===#


struct _WithStopTokenRecv[R: Receiver](Receiver, StopTokenProvider):
    var _r: Self.R
    var _tok: StopToken

    @inline(.always)
    def __init__(out self, var r: Self.R, tok: StopToken):
        self._r = r^
        self._tok = tok.copy()

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        self._r^.set_value(worker, value^)

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        self._r^.set_error(worker, err^)

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        self._r^.set_stopped(worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return self._tok.copy()


struct WithStopTokenOp[S: Sender, R: Receiver](not Movable, OperationState):
    """Pinned zero-allocation operation state for `WithStopToken[S]`."""

    var _inner: PinnedSlot[Self.S.OpState[_WithStopTokenRecv[Self.R]]]

    @inline(.always)
    def __init__(
        out self, var sender: Self.S, tok: StopToken, var recv: Self.R
    ):
        self._inner = PinnedSlot[Self.S.OpState[_WithStopTokenRecv[Self.R]]]()
        var st_s = MaybeUninit[Self.S](sender^)
        var st_r = MaybeUninit[_WithStopTokenRecv[Self.R]](
            _WithStopTokenRecv[Self.R](recv^, tok)
        )
        var sp = st_s.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var rp = st_r.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

        def _mk() {
            imm sp, imm rp
        } -> Self.S.OpState[_WithStopTokenRecv[Self.R]]:
            return sp.unsafe_take_pointee().connect(rp.unsafe_take_pointee())

        self._inner.unsafe_write(init_with=_mk)
        st_s^.unsafe_forget()
        st_r^.unsafe_forget()

    @inline(.always)
    def start(mut self, mut worker: WorkerHandle):
        self._inner.unsafe_assume_init().start(worker)

    @inline(.always)
    def __deinit__(deinit self):
        self._inner^.unsafe_deinit()


struct WithStopToken[S: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S, StopAwareSender),
):
    """Zero-allocation combinator attaching a `StopToken` to any `Sender`.

    When wrapping a `StopAwareSender` (`SleepSender`, `AcceptSender`,
    `RecvSender`, `RecvTimeoutSender`, etc.), requesting stop on the paired
    `StopSource` cancels the in-flight operation with zero heap allocations.
    """

    comptime Value = Self.S.Value
    comptime Error = Self.S.Error
    comptime OpState[R: Receiver] = WithStopTokenOp[Self.S, R]

    var _sender: Self.S
    var _tok: StopToken

    @inline(.always)
    def __init__(out self, var sender: Self.S, tok: StopToken):
        self._sender = sender^
        self._tok = tok.copy()

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = Self.OpState[R](self._sender^, self._tok, receiver^)


# ===-----------------------------------------------------------------------===#
# Unified `|` / `&` / `group(...)` Operator Algebra & Associative `WhenAllFlat`
# ===-----------------------------------------------------------------------===#


comptime _SenderParamList = __mlir_type[`!kgen.param_list<`, Sender, `>`]

comptime _SenderErrorEq[E: Movable & Deinitable, S: Sender] = S.Error == E
comptime _AllSameError[Ss: TypeList[Trait=Sender, _]] = Ss.all[
    _SenderErrorEq[Ss[0].Error, _]
]()
comptime _SenderValIsDeinitable[S: Sender] = conforms_to(S.Value, Deinitable)
comptime _AllValuesDeinitable[Ss: TypeList[Trait=Sender, _]] = Ss.all[
    _SenderValIsDeinitable
]()
comptime _SenderToVal[S: Sender]: Movable = S.Value


trait _IsWhenAllFlat:
    """Internal marker trait for associatively flattened `WhenAllFlat` senders.
    """

    comptime _FlatSenderValues: _SenderParamList

    def _into_flat_senders(
        deinit self,
    ) -> Tuple[*TypeList[Trait=Sender, Self._FlatSenderValues]()]:
        ...


comptime _SendersOf[S: Sender] = TypeList[
    Trait=Sender,
    downcast[S, _IsWhenAllFlat]
    ._FlatSenderValues if conforms_to(S, _IsWhenAllFlat) else TypeList.of[
        Trait=Sender, S
    ]
    .values,
]()

comptime _ConcatSenderMany[
    s1: TypeList[Trait=Sender, _], s2: TypeList[Trait=Sender, _]
] = TypeList._concat[s1.values, s2.values]


@inline(.always)
def _to_sender_tuple[S: Sender](var s: S, out result: Tuple[*_SendersOf[S]]):
    comptime OutT = type_of(result)
    comptime if conforms_to(S, _IsWhenAllFlat):
        var flat = (
            Pointer(to=s)
            .unsafe_bitcast[downcast[S, _IsWhenAllFlat]]()
            .unsafe_take_pointee()
        )
        forget_deinit(s^)
        var tup = flat^._into_flat_senders()
        result = rebind_var[OutT](tup^)
    else:
        var tup = Tuple(s^)
        result = rebind_var[OutT](tup^)


trait SenderAdaptor(Deinitable, Movable):
    """Extensible pipe-stage protocol applied on the RHS of `sender | adaptor`.

    Implement this trait on custom or Option B stage structs (such as
    `perno.resilience` adaptors) so they compose seamlessly with any
    `ComposableSender` via `|`.
    """

    comptime OutSender[S: Sender]: Sender

    def apply[S: Sender](deinit self, var sender: S) -> Self.OutSender[S]:
        ...


struct ThenStage[VIn: Movable, VOut: Movable, F: def(var VIn) -> VOut](
    Deinitable, Movable
):
    """Pipeable `Then` stage created by `then(f)` for `sender | then(f)`."""

    var _f: Self.F

    @inline(.always)
    def __init__(out self, var f: Self.F):
        self._f = f^

    @inline(.always)
    def _into_fn(deinit self) -> Self.F:
        return self._f^


@inline(.always)
def then[
    VIn: Movable, VOut: Movable, F: def(var VIn) -> VOut
](var f: F) -> ThenStage[VIn, VOut, F]:
    """Lifts a value-transforming function or closure into a pipeable `ThenStage`.
    """
    return ThenStage[VIn, VOut, F](f^)


struct LetValueStage[VIn: Movable, SOut: Sender, F: def(var VIn) -> SOut](
    Deinitable, Movable
):
    """Pipeable `LetValue` stage created by `let_value(f)` for `sender | let_value(f)`.
    """

    var _f: Self.F

    @inline(.always)
    def __init__(out self, var f: Self.F):
        self._f = f^

    @inline(.always)
    def _into_fn(deinit self) -> Self.F:
        return self._f^


@inline(.always)
def let_value[
    VIn: Movable, SOut: Sender, F: def(var VIn) -> SOut
](var f: F) -> LetValueStage[VIn, SOut, F]:
    """Lifts a sender-returning function or closure into a pipeable `LetValueStage`.
    """
    return LetValueStage[VIn, SOut, F](f^)


struct WithTimeoutStage(SenderAdaptor):
    """Pipeable `WithTimeout` adaptor created by `with_timeout(...)`."""

    comptime OutSender[S: Sender] = WithTimeout[S]

    var _delay_ns: UInt64

    @inline(.always)
    def __init__(out self, delay_ns: UInt64):
        self._delay_ns = delay_ns

    @inline(.always)
    def __init__(out self, duration: Duration):
        self._delay_ns = duration.as_ns()

    @inline(.always)
    def apply[S: Sender](deinit self, var sender: S) -> Self.OutSender[S]:
        return WithTimeout[S](sender^, self._delay_ns)


@inline(.always)
def with_timeout(delay_ns: UInt64) -> WithTimeoutStage:
    """Creates a pipeable timeout adaptor (`sender | with_timeout(delay_ns)`).
    """
    return WithTimeoutStage(delay_ns)


@inline(.always)
def with_timeout(duration: Duration) -> WithTimeoutStage:
    """Creates a pipeable timeout adaptor (`sender | with_timeout(duration)`).
    """
    return WithTimeoutStage(duration)


struct WithStopTokenStage(SenderAdaptor):
    """Pipeable `WithStopToken` adaptor created by `with_stop_token(tok)`."""

    comptime OutSender[S: Sender] = WithStopToken[S]

    var _tok: StopToken

    @inline(.always)
    def __init__(out self, tok: StopToken):
        self._tok = tok.copy()

    @inline(.always)
    def apply[S: Sender](deinit self, var sender: S) -> Self.OutSender[S]:
        return WithStopToken[S](sender^, self._tok)


@inline(.always)
def with_stop_token(tok: StopToken) -> WithStopTokenStage:
    """Creates a pipeable stop-token adaptor (`sender | with_stop_token(tok)`).
    """
    return WithStopTokenStage(tok)


trait ComposableSender(Sender):
    """Mixin trait providing zero-overhead `|` (pipe) and associatively flattened `&` (when-all).

    Conforming any `Sender` struct to `ComposableSender` instead of `Sender`
    adds zero fields and zero bytes to the sender or its `OperationState` while
    enabling `sender | then(f)`, `sender | let_value(f)`, `sender | adaptor`,
    and flat variadic `a & b & c` fan-out.
    """

    @inline(.always)
    def __or__[
        _PipeVOut: Movable,
        _PipeF: def(var Self.Value) -> _PipeVOut,
    ](
        deinit self,
        var stage: ThenStage[Self.Value, _PipeVOut, _PipeF],
    ) -> Then[Self, _PipeVOut, _PipeF]:
        return Then[Self, _PipeVOut, _PipeF](self^, stage^._into_fn())

    @inline(.always)
    def __or__[
        _PipeSOut: Sender,
        _PipeF: def(var Self.Value) -> _PipeSOut,
    ](
        deinit self,
        var stage: LetValueStage[Self.Value, _PipeSOut, _PipeF],
    ) -> LetValue[Self, _PipeSOut, _PipeF]:
        return LetValue[Self, _PipeSOut, _PipeF](self^, stage^._into_fn())

    @inline(.always)
    def __or__[
        _PipeAdaptor: SenderAdaptor
    ](deinit self, var adaptor: _PipeAdaptor) -> _PipeAdaptor.OutSender[Self]:
        return adaptor^.apply(self^)

    @inline(.always)
    def __and__[
        _PipeOther: Sender
    ](deinit self, var other: _PipeOther) -> WhenAllFlat[
        *_ConcatSenderMany[_SendersOf[Self], _SendersOf[_PipeOther]]()
    ]:
        comptime Res = WhenAllFlat[
            *_ConcatSenderMany[_SendersOf[Self], _SendersOf[_PipeOther]]()
        ]
        var lhs = _to_sender_tuple(self^)
        var rhs = _to_sender_tuple(other^)
        return Res(rebind_var[Tuple[*Res.Ss]](lhs^.concat(rhs^)))


# ===-----------------------------------------------------------------------===#
# Variadic `WhenAllFlat[*Ss]` (Zero-Alloc, Flat Tuples, Linear & StopToken Safe)
# ===-----------------------------------------------------------------------===#


def _noop_flat_finish(
    owner: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle
):
    pass


comptime _BranchValSlot[
    sv: _SenderParamList, Idx: Int
]: Defaultable = MaybeUninit[TypeList[Trait=Sender, sv]()[Idx].Value]


struct _WhenAllFlatShared[sv: _SenderParamList](not Movable):
    """Non-receiver-dependent join state embedded inside `WhenAllFlatOp`.

    All completion entry points are static methods taking a raw pointer so
    synchronous completion inside `start()` never creates overlapping `mut self`
    `noalias` references.
    """

    comptime Ss = TypeList[Trait=Sender, Self.sv]()
    comptime N = Self.Ss.length
    comptime ValSlots = TypeList.tabulate[
        Trait=Defaultable, Self.N, _BranchValSlot[Self.sv, _]
    ]()

    var _vals: Tuple[*Self.ValSlots]
    var _has_val: Array[Bool, Self.N]
    var _stop_src: StopSource
    var _err: MaybeUninit[Self.Ss[0].Error]
    var _has_err: Bool
    var _stopped: Bool
    var _remaining: Int
    var _owner: MutOpaquePointer[MutUntrackedOrigin]
    var _finish_fn: def(
        MutOpaquePointer[MutUntrackedOrigin], mut WorkerHandle
    ) thin -> None

    def __init__(out self):
        comptime assert Self.N >= 2, "WhenAllFlat requires at least 2 senders"
        comptime assert _AllSameError[
            Self.Ss
        ], "WhenAllFlat requires all senders to share the same Error type"
        self._vals = Tuple[*Self.ValSlots]()
        self._has_val = Array[Bool, Self.N](fill=False)
        self._stop_src = StopSource()
        self._err = MaybeUninit[Self.Ss[0].Error]()
        self._has_err = False
        self._stopped = False
        self._remaining = Self.N
        self._owner = MutOpaquePointer[MutUntrackedOrigin](
            unsafe_from_address=8
        )
        self._finish_fn = _noop_flat_finish

    @staticmethod
    @inline(.always)
    def stop_token_of(sp: MutPointer[Self, MutUntrackedOrigin]) -> StopToken:
        return sp[]._stop_src.token()

    @staticmethod
    def _drop_stored_vals(sp: MutPointer[Self, MutUntrackedOrigin]):
        comptime for i in range(Self.N):
            if sp[]._has_val[i]:
                sp[]._has_val[i] = False
                comptime if conforms_to(Self.Ss[i].Value, Deinitable):
                    Pointer(to=sp[]._vals[i]).unsafe_bitcast[
                        MaybeUninit[Self.Ss[i].Value]
                    ]()[].unsafe_ptr().unsafe_bitcast[
                        downcast[Self.Ss[i].Value, Deinitable]
                    ]().unsafe_deinit_pointee()
                else:
                    debug_assert(
                        False,
                        (
                            "WhenAllFlat dropped undelivered linear value after"
                            " sibling error or stop"
                        ),
                    )

    @staticmethod
    def on_value[
        Idx: Int
    ](
        sp: MutPointer[Self, MutUntrackedOrigin],
        var v: Self.Ss[Idx].Value,
        mut worker: WorkerHandle,
    ):
        if not sp[]._has_err and not sp[]._stopped:
            Pointer(to=sp[]._vals[Idx]).unsafe_bitcast[
                MaybeUninit[Self.Ss[Idx].Value]
            ]()[].unsafe_write(v^)
            sp[]._has_val[Idx] = True
        else:
            comptime if conforms_to(Self.Ss[Idx].Value, Deinitable):
                _drop_if_deinitable(v^)
            else:
                debug_assert(
                    False,
                    (
                        "WhenAllFlat dropped late linear value after sibling"
                        " error or stop"
                    ),
                )
                forget_deinit(v^)
        sp[]._remaining -= 1
        if sp[]._remaining == 0:
            var f = sp[]._finish_fn
            var owner = sp[]._owner
            f(owner, worker)

    @staticmethod
    def on_error(
        sp: MutPointer[Self, MutUntrackedOrigin],
        var e: Self.Ss[0].Error,
        mut worker: WorkerHandle,
    ):
        var trigger_stop = False
        if not sp[]._has_err and not sp[]._stopped:
            sp[]._err.unsafe_write(e^)
            sp[]._has_err = True
            Self._drop_stored_vals(sp)
            trigger_stop = True
        if trigger_stop:
            _ = sp[]._stop_src.request_stop(worker)
        sp[]._remaining -= 1
        if sp[]._remaining == 0:
            var f = sp[]._finish_fn
            var owner = sp[]._owner
            f(owner, worker)

    @staticmethod
    def on_stopped(
        sp: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        var trigger_stop = False
        if not sp[]._has_err and not sp[]._stopped:
            sp[]._stopped = True
            Self._drop_stored_vals(sp)
            trigger_stop = True
        if trigger_stop:
            _ = sp[]._stop_src.request_stop(worker)
        sp[]._remaining -= 1
        if sp[]._remaining == 0:
            var f = sp[]._finish_fn
            var owner = sp[]._owner
            f(owner, worker)

    def __deinit__(deinit self):
        comptime for i in range(Self.N):
            if self._has_val[i]:
                comptime if conforms_to(Self.Ss[i].Value, Deinitable):
                    Pointer(to=self._vals[i]).unsafe_bitcast[
                        MaybeUninit[Self.Ss[i].Value]
                    ]()[].unsafe_ptr().unsafe_bitcast[
                        downcast[Self.Ss[i].Value, Deinitable]
                    ]().unsafe_deinit_pointee()
                else:
                    debug_assert(
                        False,
                        "WhenAllFlatOp dropped with undelivered linear value",
                    )
        forget_deinit(self._vals^)
        if self._has_err:
            self._err.unsafe_ptr().unsafe_deinit_pointee()
        self._err^.unsafe_forget()


struct _WhenAllFlatBranchRecv[sv: _SenderParamList, Idx: Int](
    Receiver, StopTokenProvider
):
    """Per-branch zero-vtable receiver forwarding completions and `StopToken`.
    """

    comptime Ss = TypeList[Trait=Sender, Self.sv]()
    var _shared: MutPointer[_WhenAllFlatShared[Self.sv], MutUntrackedOrigin]

    @inline(.always)
    def __init__(
        out self,
        shared: MutPointer[_WhenAllFlatShared[Self.sv], MutUntrackedOrigin],
    ):
        self._shared = shared

    @inline(.always)
    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        var typed = _take_typed[Self.Ss[Self.Idx].Value](value^)
        _WhenAllFlatShared[Self.sv].on_value[Self.Idx](
            self._shared, typed^, worker
        )

    @inline(.always)
    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        var typed = _take_typed[Self.Ss[0].Error](err^)
        _WhenAllFlatShared[Self.sv].on_error(self._shared, typed^, worker)

    @inline(.always)
    def set_stopped(deinit self, mut worker: WorkerHandle):
        _WhenAllFlatShared[Self.sv].on_stopped(self._shared, worker)

    @inline(.always)
    def get_stop_token(self) -> StopToken:
        return _WhenAllFlatShared[Self.sv].stop_token_of(self._shared)


comptime _BranchOpSlot[
    sv: _SenderParamList, Idx: Int
]: Defaultable = PinnedSlot[
    TypeList[Trait=Sender, sv]()[Idx].OpState[_WhenAllFlatBranchRecv[sv, Idx]]
]


def _dispatch_flat_finish[
    sv: _SenderParamList, R: Receiver
](owner: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle):
    WhenAllFlatOp[sv, R]._deliver(
        owner.unsafe_bitcast[WhenAllFlatOp[sv, R]](), worker
    )


def _dispatch_flat_parent_stop[
    sv: _SenderParamList, R: Receiver
](ctx: MutOpaquePointer[MutUntrackedOrigin], mut worker: WorkerHandle):
    _ = ctx.unsafe_bitcast[
        WhenAllFlatOp[sv, R]
    ]()[]._shared._stop_src.request_stop(worker)


struct WhenAllFlatOp[sv: _SenderParamList, R: Receiver](
    not Movable, OperationState
):
    """Pinned zero-allocation variadic `WhenAllFlat` operation state.

    Supports arbitrary arity `N >= 2`, flat tuple results, linear `not Deinitable`
    values (such as `BufLease`), top-down parent `StopToken` propagation, and
    sibling cancellation on first error or stop.
    """

    comptime Ss = TypeList[Trait=Sender, Self.sv]()
    comptime N = Self.Ss.length
    comptime ValueTypes = Self.Ss.map[_SenderToVal]()
    comptime ValueTuple = Tuple[*Self.ValueTypes]
    comptime OpSlots = TypeList.tabulate[
        Trait=Defaultable, Self.N, _BranchOpSlot[Self.sv, _]
    ]()

    var _shared: _WhenAllFlatShared[Self.sv]
    var _ops: Tuple[*Self.OpSlots]
    var _has_op: Array[Bool, Self.N]
    var _parent_stop: OptionalStopSlot[conforms_to(Self.R, StopTokenProvider)]
    var _recv: MaybeUninit[Self.R]
    var _has_recv: Bool

    def __init__(out self, var recv: Self.R):
        comptime assert Self.N >= 2, "WhenAllFlat requires at least 2 senders"
        comptime assert _AllSameError[
            Self.Ss
        ], "WhenAllFlat requires all senders to share the same Error type"
        self._shared = _WhenAllFlatShared[Self.sv]()
        self._ops = Tuple[*Self.OpSlots]()
        self._has_op = Array[Bool, Self.N](fill=False)
        self._parent_stop = OptionalStopSlot[
            conforms_to(Self.R, StopTokenProvider)
        ]()
        self._recv = MaybeUninit[Self.R](recv^)
        self._has_recv = True

    def init_branches(mut self, var senders: Tuple[*Self.Ss]):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        Self._init_branches_ptr(self_ptr, senders^)

    @staticmethod
    def _init_branches_ptr(
        self_ptr: MutPointer[Self, MutUntrackedOrigin],
        var senders: Tuple[*Self.Ss],
    ):
        var shared_ptr = Pointer(to=self_ptr[]._shared).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self_ptr[]._shared._owner = self_ptr.unsafe_bitcast[NoneType]()
        self_ptr[]._shared._finish_fn = _dispatch_flat_finish[Self.sv, Self.R]

        def init_one[
            idx: Int
        ](var s: Self.Ss[idx]) {imm self_ptr, imm shared_ptr}:
            var st = MaybeUninit[Self.Ss[idx]](s^)
            var br = MaybeUninit[_WhenAllFlatBranchRecv[Self.sv, idx]](
                _WhenAllFlatBranchRecv[Self.sv, idx](shared_ptr)
            )
            var sp = st.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
            var rp = br.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

            def mk() {
                imm sp, imm rp
            } -> Self.Ss[idx].OpState[_WhenAllFlatBranchRecv[Self.sv, idx]]:
                return sp.unsafe_take_pointee().connect(
                    rp.unsafe_take_pointee()
                )

            Pointer(to=self_ptr[]._ops[idx]).unsafe_bitcast[
                PinnedSlot[
                    Self.Ss[idx].OpState[_WhenAllFlatBranchRecv[Self.sv, idx]]
                ]
            ]()[].unsafe_write(init_with=mk)
            self_ptr[]._has_op[idx] = True
            st^.unsafe_forget()
            br^.unsafe_forget()

        senders^.consume_elements(init_one)

    def start(mut self, mut worker: WorkerHandle):
        var self_ptr = Pointer(to=self).unsafe_origin_cast[MutUntrackedOrigin]()
        Self._start_ptr(self_ptr, worker)

    @staticmethod
    def _start_ptr(
        self_ptr: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        self_ptr[]._shared._owner = self_ptr.unsafe_bitcast[NoneType]()
        comptime if conforms_to(Self.R, StopTokenProvider):
            if self_ptr[]._has_recv:
                var tok = (
                    self_ptr[]
                    ._recv.unsafe_ptr()
                    .unsafe_bitcast[downcast[Self.R, StopTokenProvider]]()[]
                    .get_stop_token()
                )
                if tok.stop_possible():
                    if tok.stop_requested():
                        _ = self_ptr[]._shared._stop_src.request_stop(worker)
                    else:
                        self_ptr[]._parent_stop.arm(
                            tok^,
                            _dispatch_flat_parent_stop[Self.sv, Self.R],
                            self_ptr.unsafe_bitcast[NoneType](),
                        )
                        _ = self_ptr[]._parent_stop.register(worker)

        comptime for i in range(Self.N):
            if self_ptr[]._has_op[i]:
                Pointer(to=self_ptr[]._ops[i]).unsafe_bitcast[
                    PinnedSlot[
                        Self.Ss[i].OpState[_WhenAllFlatBranchRecv[Self.sv, i]]
                    ]
                ]()[].unsafe_assume_init().start(worker)

    @staticmethod
    def _deliver(
        self_ptr: MutPointer[Self, MutUntrackedOrigin], mut worker: WorkerHandle
    ):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self_ptr[]._parent_stop.unregister_if_registered()
        if not self_ptr[]._has_recv:
            return
        self_ptr[]._has_recv = False
        var r = self_ptr[]._recv.unsafe_ptr().unsafe_take_pointee()
        if self_ptr[]._shared._has_err:
            self_ptr[]._shared._has_err = False
            var e = self_ptr[]._shared._err.unsafe_ptr().unsafe_take_pointee()
            r^.set_error(worker, e^)
        elif self_ptr[]._shared._stopped:
            r^.set_stopped(worker)
        else:

            def take_elem[idx: Int]() {imm self_ptr} -> Self.ValueTuple.Ts[idx]:
                self_ptr[]._shared._has_val[idx] = False
                var vi = (
                    Pointer(to=self_ptr[]._shared._vals[idx])
                    .unsafe_bitcast[MaybeUninit[Self.Ss[idx].Value]]()[]
                    .unsafe_ptr()
                    .unsafe_take_pointee()
                )
                return rebind_var[Self.ValueTuple.Ts[idx]](vi^)

            var out_tup = Self.ValueTuple(init_with=take_elem)
            r^.set_value(worker, out_tup^)

    def __deinit__(deinit self):
        comptime if conforms_to(Self.R, StopTokenProvider):
            self._parent_stop.unregister_if_registered()
        if self._has_recv:
            self._recv.unsafe_ptr().unsafe_deinit_pointee()
        self._recv^.unsafe_forget()
        # Destroy child op states while `_shared` (and `_shared._stop_src`) remain live.
        comptime for i in range(Self.N):
            comptime rev = Self.N - 1 - i
            if self._has_op[rev]:
                Pointer(to=self._ops[rev]).unsafe_bitcast[
                    PinnedSlot[
                        Self.Ss[rev].OpState[
                            _WhenAllFlatBranchRecv[Self.sv, rev]
                        ]
                    ]
                ]()[].unsafe_deinit_in_place()
        forget_deinit(self._ops^)


struct WhenAllFlat[*Ss: Sender](
    ComposableSender,
    StopAwareSender where (
        Ss.all_conforms_to[StopAwareSender]() and _AllValuesDeinitable[Ss]
    ),
    _IsWhenAllFlat,
):
    """Associatively flattened variadic `WhenAll` sender producing a flat `Tuple`.

    Produced by `a & b & c` or `when_all(a, b, c)`. Supports linear `not Deinitable`
    values (such as `BufLease`) and full `StopToken` propagation. Wrap a fan-out
    in `group(...)` to opt into nested tuple output when composing further with `&`.
    """

    comptime _FlatSenderValues = Self.Ss.values
    comptime ValueTypes = Self.Ss.map[_SenderToVal]()
    comptime Value = Tuple[*Self.ValueTypes]
    comptime Error = Self.Ss[0].Error
    comptime OpState[R: Receiver] = WhenAllFlatOp[Self.Ss.values, R]

    var _senders: Tuple[*Self.Ss]

    @inline(.always)
    def __init__(out self, var senders: Tuple[*Self.Ss]):
        comptime assert (
            Self.Ss.length >= 2
        ), "WhenAllFlat requires at least 2 senders"
        comptime assert _AllSameError[
            Self.Ss
        ], "WhenAllFlat requires all senders to share the same Error type"
        self._senders = senders^

    @inline(.always)
    def _into_flat_senders(
        deinit self,
    ) -> Tuple[*TypeList[Trait=Sender, Self._FlatSenderValues]()]:
        return self._senders^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        comptime assert (
            Self.Ss.length >= 2
        ), "WhenAllFlat requires at least 2 senders"
        comptime assert _AllSameError[
            Self.Ss
        ], "WhenAllFlat requires all senders to share the same Error type"
        op = Self.OpState[R](receiver^)
        op.init_branches(self._senders^)


@inline(.always)
def when_all[
    *Ss: Sender
](var *senders: *Ss) -> WhenAllFlat[*Ss] where Ss.length >= 2:
    """Joins two or more senders into a single flat `WhenAllFlat[*Ss]`."""
    comptime assert _AllSameError[
        Ss
    ], "WhenAllFlat requires all senders to share the same Error type"
    var slot = MaybeUninit[Tuple[*Ss]]()
    var slot_ptr = slot.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    def init_elt[idx: Int](var elt: Ss[idx]) {imm slot_ptr}:
        Pointer(to=slot_ptr[][idx]).unsafe_write(elt^)

    senders^.consume_elements(init_elt)
    var tup = slot.unsafe_ptr().unsafe_take_pointee()
    slot^.unsafe_forget()
    return WhenAllFlat[*Ss](tup^)


# ===-----------------------------------------------------------------------===#
# `GroupSender` / `group(...)` & `PipeSender` / `pipe(...)` (Zero-Byte OpState)
# ===-----------------------------------------------------------------------===#


struct GroupSender[S: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S, StopAwareSender),
):
    """Opaque grouping wrapper preventing `&` from flattening an inner `WhenAllFlat`.

    Has zero `OperationState` overhead (`OpState[R] == S.OpState[R]`), preserves
    linear `not Deinitable` values, and forwards `StopToken` directly.
    """

    comptime Value = Self.S.Value
    comptime Error = Self.S.Error
    comptime OpState[R: Receiver] = Self.S.OpState[R]

    var _inner: Self.S

    @inline(.always)
    def __init__(out self, var inner: Self.S):
        self._inner = inner^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = self._inner^.connect(receiver^)


@inline(.always)
def group[S: Sender](var sender: S) -> GroupSender[S]:
    """Wraps `sender` in an opaque `GroupSender` so `&` keeps nested tuple output.
    """
    return GroupSender[S](sender^)


struct PipeSender[S: Sender](
    ComposableSender,
    StopAwareSender where conforms_to(S, StopAwareSender),
):
    """Zero-cost adapter lifting any plain `Sender` into the `|` / `&` algebra.

    Use `pipe(s)` when a custom or external `Sender` does not conform directly
    to `ComposableSender`. Has zero `OperationState` overhead (`OpState[R] == S.OpState[R]`).
    """

    comptime Value = Self.S.Value
    comptime Error = Self.S.Error
    comptime OpState[R: Receiver] = Self.S.OpState[R]

    var _inner: Self.S

    @inline(.always)
    def __init__(out self, var inner: Self.S):
        self._inner = inner^

    @inline(.always)
    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        op = self._inner^.connect(receiver^)


@inline(.always)
def pipe[S: Sender](var sender: S) -> PipeSender[S]:
    """Lifts any plain `Sender` into a `PipeSender` supporting `|` and `&`."""
    return PipeSender[S](sender^)
