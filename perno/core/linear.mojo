"""Linear (`not Deinitable`) in-flight I/O tokens and buffer leases."""

from std.memory import (
    MutOpaquePointer,
    MutPointer,
    Pointer,
)

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.traits import AsyncCancelSink, BufferRecycler
from perno.mem.arena import CancelQuarantine, CleanupFn
from perno.sys.linux_uring import IORING_CQE_F_MORE, IORING_CQE_F_NOTIF


def _inflight_complete_cb(
    op_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut worker: WorkerHandle,
    res: Int32,
    flags: UInt32,
):
    """Completion callback with dynamic `CQE_F_MORE` -> `WAIT_NOTIF` / multishot handling.
    """
    if (flags & IORING_CQE_F_NOTIF) != 0:
        if op_ptr[].state != OpStateCode.WAIT_NOTIF:
            op_ptr[].res = res
        op_ptr[].flags = flags
        op_ptr[].state = OpStateCode.DONE
        return

    op_ptr[].res = res
    op_ptr[].flags = flags
    if (flags & IORING_CQE_F_MORE) != 0:
        if op_ptr[].op_kind == OpKind.SEND_ZC:
            # Kernel still retains user buffer until the subsequent CQE_F_NOTIF arrives.
            op_ptr[].state = OpStateCode.WAIT_NOTIF
        elif op_ptr[].state != OpStateCode.CANCEL_PENDING:
            # Multishot SQE (ACCEPT, RECV_BUFFERED, POLL, etc.): kernel still holds
            # op_ptr until a terminating CQE without IORING_CQE_F_MORE arrives.
            op_ptr[].state = OpStateCode.SUBMITTED
    else:
        op_ptr[].state = OpStateCode.DONE


def _pump_until_done[
    P: AsyncCancelSink
](
    header_ptr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    mut proactor: P,
    mut worker: WorkerHandle,
):
    while (
        header_ptr[].state != OpStateCode.DONE
        or (header_ptr[].flags & IORING_CQE_F_MORE) != 0
    ):
        var n = proactor.harvest_completions(64, worker)
        if (
            header_ptr[].state == OpStateCode.DONE
            and (header_ptr[].flags & IORING_CQE_F_MORE) == 0
        ):
            break
        if n == 0:
            _ = proactor.poll_and_wait(None, worker)


struct InFlightOp[buf_origin: MutOrigin, P: AsyncCancelSink](
    not Deinitable else (
        "InFlightOp must be consumed via op^.await_complete(proactor, worker),"
        " op^.cancel_and_drain(proactor, worker), or wrapped in `with"
        " InFlightOp.scope(...) as op:` for unwind safety"
    ),
    not Movable,
):
    """Pinned linear token representing an active I/O operation borrowing a caller buffer.

    Cannot be moved or implicitly dropped (including across `raise` boundaries),
    guaranteeing the borrowed `buf_origin` outlives kernel DMA / `SEND_ZC` `CQE_F_NOTIF`.
    """

    var _header: IntrusiveOpHeader
    var _pinned_hdr: Optional[
        MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    ]
    var _buf_ptr: MutPointer[UInt8, Self.buf_origin]
    var _buf_len: Int
    var _fd: Int32
    var _done: Bool

    def __init__(
        out self,
        buf_ptr: MutPointer[UInt8, Self.buf_origin],
        buf_len: Int,
        fd: Int32,
        op_kind: OpKind = OpKind.RECV,
    ):
        self._header = IntrusiveOpHeader(op_kind, _inflight_complete_cb)
        self._header.state = OpStateCode.INIT
        self._pinned_hdr = None
        self._buf_ptr = buf_ptr
        self._buf_len = buf_len
        self._fd = fd
        self._done = False

    @inline(.always)
    def header_ptr(
        mut self,
    ) -> MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]:
        var p = Pointer(to=self._header).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._pinned_hdr = p
        return p

    @inline(.always)
    def is_done(self) -> Bool:
        if case .some(p) = self._pinned_hdr:
            return (
                p[].state == OpStateCode.DONE
                and (p[].flags & IORING_CQE_F_MORE) == 0
            )
        return (
            self._header.state == OpStateCode.DONE
            and (self._header.flags & IORING_CQE_F_MORE) == 0
        )

    @inline(.always)
    def state_code(self) -> OpStateCode:
        if case .some(p) = self._pinned_hdr:
            return p[].state
        return self._header.state

    @inline(.always)
    def fd(self) -> Int32:
        return self._fd

    @inline(.always)
    def buf_len(self) -> Int:
        return self._buf_len

    @staticmethod
    @inline(.always)
    def scope[
        proactor_origin: MutOrigin,
        worker_origin: MutOrigin,
        //,
    ](
        buf_ptr: MutPointer[UInt8, Self.buf_origin],
        buf_len: Int,
        fd: Int32,
        ref[proactor_origin] proactor: Self.P,
        ref[worker_origin] worker: WorkerHandle,
        op_kind: OpKind = OpKind.RECV,
        out scoped: ScopedInFlightOp[
            proactor_origin=proactor_origin,
            worker_origin=worker_origin,
            buf_origin=Self.buf_origin,
            P=Self.P,
        ],
    ):
        """Constructs an owning linear `ScopedInFlightOp` for `with`-block unwind safety.
        """
        scoped = ScopedInFlightOp[
            proactor_origin=proactor_origin,
            worker_origin=worker_origin,
            buf_origin=Self.buf_origin,
            P=Self.P,
        ](buf_ptr, buf_len, fd, proactor, worker, op_kind)

    def await_complete(
        deinit self, mut proactor: Self.P, mut worker: WorkerHandle
    ) raises IoError -> Int:
        """Drains completions until `DONE` (including any dynamic `CQE_F_NOTIF`).
        """
        var hdr_ptr = self._pinned_hdr.or_else(
            Pointer(to=self._header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        if hdr_ptr[].state == OpStateCode.INIT:
            raise IoError.INVAL
        _pump_until_done(hdr_ptr, proactor, worker)
        var res = hdr_ptr[].res
        if res < 0:
            raise IoError(res)
        return Int(res)

    def cancel_and_drain(
        deinit self, mut proactor: Self.P, mut worker: WorkerHandle
    ) -> Optional[Int]:
        """Cancels if submitted and not `DONE`, draining until `DONE`."""
        guard case .some(hdr_ptr) = self._pinned_hdr else:
            return None
        if hdr_ptr[].state == OpStateCode.INIT:
            return None
        if (
            hdr_ptr[].state == OpStateCode.DONE
            and (hdr_ptr[].flags & IORING_CQE_F_MORE) == 0
        ):
            return Optional(Int(hdr_ptr[].res))

        if hdr_ptr[].state != OpStateCode.WAIT_NOTIF:
            hdr_ptr[].state = OpStateCode.CANCEL_PENDING
            proactor.submit_cancel(hdr_ptr)

        _pump_until_done(hdr_ptr, proactor, worker)
        if hdr_ptr[].res == IoError.CANCELED.code:
            return None
        return Optional(Int(hdr_ptr[].res))


struct ScopedInFlightOp[
    proactor_origin: MutOrigin,
    worker_origin: MutOrigin,
    buf_origin: MutOrigin,
    //,
    P: AsyncCancelSink,
](
    not Deinitable else (
        "ScopedInFlightOp must be consumed via a `with` statement (e.g. `with"
        " InFlightOp.scope(...) as op:` so it cancels and drains on normal and"
        " `raise` exits)"
    ),
    not Movable,
):
    """Owning linear `with`-block guard for a pinned `InFlightOp`.

    Tracks `proactor_origin`, `worker_origin`, and `buf_origin` without erasing
    origins, and cancels + drains on every exit path (normal exit, `raises IoError`,
    `raises Error`, or any custom error type).
    """

    var _op: InFlightOp[Self.buf_origin, Self.P]
    var _proactor: MutPointer[Self.P, Self.proactor_origin]
    var _worker: MutPointer[WorkerHandle, Self.worker_origin]

    @inline(.always)
    def __init__(
        out self,
        buf_ptr: MutPointer[UInt8, Self.buf_origin],
        buf_len: Int,
        fd: Int32,
        ref[Self.proactor_origin] proactor: Self.P,
        ref[Self.worker_origin] worker: WorkerHandle,
        op_kind: OpKind = OpKind.RECV,
    ):
        self._op = InFlightOp[Self.buf_origin, Self.P](
            buf_ptr, buf_len, fd, op_kind
        )
        self._proactor = Pointer(to=proactor)
        self._worker = Pointer(to=worker)

    @inline(.always)
    def header_ptr(
        mut self,
    ) -> MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin] __accesses(
        none Self.proactor_origin, none Self.worker_origin
    ):
        return self._op.header_ptr()

    @inline(.always)
    def is_done(
        self,
    ) -> Bool __accesses(none Self.proactor_origin, none Self.worker_origin):
        return self._op.is_done()

    @inline(.always)
    def state_code(
        self,
    ) -> OpStateCode __accesses(
        none Self.proactor_origin, none Self.worker_origin
    ):
        return self._op.state_code()

    @inline(.always)
    def fd(
        self,
    ) -> Int32 __accesses(none Self.proactor_origin, none Self.worker_origin):
        return self._op.fd()

    @inline(.always)
    def buf_len(
        self,
    ) -> Int __accesses(none Self.proactor_origin, none Self.worker_origin):
        return self._op.buf_len()

    @inline(.always)
    def await_complete(mut self) raises IoError -> Int:
        """Drains completions until `DONE` (including any dynamic `CQE_F_NOTIF`).
        """
        var hdr_ptr = self._op._pinned_hdr.or_else(
            Pointer(to=self._op._header).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        if hdr_ptr[].state == OpStateCode.INIT:
            raise IoError.INVAL
        _pump_until_done(hdr_ptr, self._proactor[], self._worker[])
        var res = hdr_ptr[].res
        if res < 0:
            raise IoError(res)
        return Int(res)

    @inline(.always)
    def __enter__(
        mut self,
    ) -> MutPointer[Self, origin_of(self)]:
        return Pointer(to=self)

    @inline(.always)
    def __exit__(deinit self):
        _ = self._op^.cancel_and_drain(self._proactor[], self._worker[])


comptime InFlightScope = ScopedInFlightOp


struct OwnedInFlightOp[P: AsyncCancelSink](
    not Deinitable else (
        "OwnedInFlightOp must be consumed via op^.await_complete(proactor,"
        " worker) or transferred via op^.cancel_to_quarantine(proactor,"
        " quarantine, cleanup_fn, ctx)"
    ),
    not Movable,
):
    """Linear token for slab-allocated I/O ops transferable to `CancelQuarantine` in O(1).

    The underlying `IntrusiveOpHeader` and buffer live inside a slab block
    (never on the caller's stack), so `cancel_to_quarantine()` transfers only
    the pointer without moving `IntrusiveOpHeader`.
    """

    var slab_header: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]
    var buf_ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var buf_len: Int
    var fd: Int32

    def __init__(
        out self,
        slab_header: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        buf_ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        buf_len: Int,
        fd: Int32,
        op_kind: OpKind = OpKind.RECV,
    ):
        def make_hdr() {imm op_kind} -> IntrusiveOpHeader:
            return IntrusiveOpHeader(op_kind, _inflight_complete_cb)

        slab_header.unsafe_write(init_with=make_hdr)
        slab_header[].state = OpStateCode.INIT
        self.slab_header = slab_header
        self.buf_ptr = buf_ptr
        self.buf_len = buf_len
        self.fd = fd

    @inline(.always)
    def header_ptr(
        self,
    ) -> MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]:
        return self.slab_header

    @inline(.always)
    def is_done(self) -> Bool:
        return (
            self.slab_header[].state == OpStateCode.DONE
            and (self.slab_header[].flags & IORING_CQE_F_MORE) == 0
        )

    def await_complete(
        deinit self, mut proactor: Self.P, mut worker: WorkerHandle
    ) raises IoError -> Int:
        """Drains completions until `DONE` (caller still retains slab cleanup responsibility).
        """
        if self.slab_header[].state == OpStateCode.INIT:
            raise IoError.INVAL
        _pump_until_done(self.slab_header, proactor, worker)
        var res = self.slab_header[].res
        if res < 0:
            raise IoError(res)
        return Int(res)

    def cancel_to_quarantine(
        deinit self,
        mut proactor: Self.P,
        mut quarantine: CancelQuarantine,
        cleanup_fn: CleanupFn,
        cleanup_ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ):
        """Non-blocking cancellation: moves only the slab pointer into `CancelQuarantine`.
        """
        if self.slab_header[].state == OpStateCode.INIT or (
            self.slab_header[].state == OpStateCode.DONE
            and (self.slab_header[].flags & IORING_CQE_F_MORE) == 0
        ):
            cleanup_fn(self.slab_header, cleanup_ctx)
            return

        if (
            self.slab_header[].state != OpStateCode.WAIT_NOTIF
            and self.slab_header[].state != OpStateCode.CANCEL_PENDING
        ):
            self.slab_header[].state = OpStateCode.CANCEL_PENDING
            proactor.submit_cancel(self.slab_header)
        quarantine.push(self.slab_header, cleanup_fn, cleanup_ctx)


struct BufLease(
    not Deinitable else (
        "BufLease must be returned via release(io) (`lease^.release(io)`),"
        " transferred via `stream.send_lease(io, lease^)`, or scoped with `with"
        " lease^.scope(io) as data:` (required on all `raise` paths too)"
    ),
    Movable,
    Sized,
):
    """Linear zero-copy buffer lease obtained from a kernel/sim buffer ring."""

    var bgid: UInt16
    var bid: UInt16
    var ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
    var len: Int
    var flags: UInt32

    @inline(.always)
    def __init__(
        out self,
        bgid: UInt16,
        bid: UInt16,
        ptr: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        flags: UInt32 = 0,
    ):
        self.bgid = bgid
        self.bid = bid
        self.ptr = ptr
        self.len = len
        self.flags = flags

    @inline(.always)
    def __init__(out self, *, deinit move: Self):
        self.bgid = move.bgid
        self.bid = move.bid
        self.ptr = move.ptr
        self.len = move.len
        self.flags = move.flags

    @inline(.always)
    def __len__(self) -> Int:
        return self.len

    @inline(.always)
    def is_empty(self) -> Bool:
        return self.len == 0

    @inline(.always)
    def as_span(ref self) -> Span[UInt8, origin_of(self)]:
        return Span[UInt8, origin_of(self)](
            unsafe_ptr=self.ptr.unsafe_mut_cast[
                origin_of(self).mut
            ]().unsafe_origin_cast[origin_of(self)](),
            length=self.len,
        )

    @inline(.always)
    def advance(mut self, n: Int):
        """Advances the readable view forward by `n` bytes in place (zero-copy, clamped).
        """
        if n <= 0:
            return
        var step = n if n <= self.len else self.len
        self.ptr = self.ptr.unsafe_offset(step)
        self.len -= step

    @inline(.always)
    def slice(deinit self, lo: Int, hi: Int) -> Self:
        """Consumes `self` and returns a narrowed zero-copy view `[lo, hi)` (clamped).
        """
        var start = lo if lo > 0 else 0
        if start > self.len:
            start = self.len
        var end = hi if hi <= self.len else self.len
        if end < start:
            end = start
        return Self(
            self.bgid,
            self.bid,
            self.ptr.unsafe_offset(start),
            end - start,
            self.flags,
        )

    @inline(.always)
    def try_clone[P: BufferRecycler](self, mut proactor: P) -> Optional[Self]:
        """Ref-clones this lease via `proactor.retain_buf` (`active_leases[bid]++`).

        Returns `None` if the backend does not support ref-cloning or the buffer
        refcount cannot be incremented. Both the original and cloned `BufLease`
        must be independently released via `.release(proactor)`.
        """
        if not proactor.retain_buf(self.bgid, self.bid, self.flags):
            return None
        return Self(self.bgid, self.bid, self.ptr, self.len, self.flags)

    @inline(.always)
    def try_slice[
        P: BufferRecycler
    ](self, mut proactor: P, lo: Int, hi: Int) -> Optional[Self]:
        """Ref-clones this lease and narrows the clone to `[lo, hi)` (zero-copy).
        """
        if not proactor.retain_buf(self.bgid, self.bid, self.flags):
            return None
        return Self(self.bgid, self.bid, self.ptr, self.len, self.flags).slice(
            lo, hi
        )

    @inline(.always)
    def release[P: BufferRecycler](deinit self, mut proactor: P):
        """Returns this buffer slice to the kernel/proactor ring (`active_leases[bid]--`).
        """
        proactor.recycle_buf(self.bgid, self.bid, self.flags)

    @inline(.always)
    def scope[
        proactor_origin: MutOrigin, //, P: BufferRecycler
    ](var self, ref[proactor_origin] proactor: P) -> BufLeaseScope[
        proactor_origin=proactor_origin, P=P
    ]:
        """Moves this `BufLease` into a linear `with`-compatible guard that calls `release()`.
        """
        return BufLeaseScope[proactor_origin=proactor_origin, P=P](
            self^, Pointer(to=proactor)
        )


struct BufLeaseScope[
    proactor_origin: MutOrigin,
    //,
    P: BufferRecycler,
](
    not Deinitable else (
        "BufLeaseScope must be consumed via a `with` statement (e.g. `with"
        " lease^.scope(io) as data:` so the kernel buffer is recycled on normal"
        " and `raise` exits)"
    ),
    Movable,
):
    """Linear `with`-block guard releasing a `BufLease` on normal or error exit.
    """

    var _lease: BufLease
    var _proactor: MutPointer[Self.P, Self.proactor_origin]

    @inline(.always)
    def __init__(
        out self,
        var lease: BufLease,
        proactor: MutPointer[Self.P, Self.proactor_origin],
    ) __accesses(none Self.proactor_origin):
        self._lease = lease^
        self._proactor = proactor

    @inline(.always)
    def __enter__(
        ref self,
    ) -> Span[UInt8, origin_of(self)] __accesses(none Self.proactor_origin):
        return Span[UInt8, origin_of(self)](
            unsafe_ptr=self._lease.ptr.unsafe_mut_cast[
                origin_of(self).mut
            ]().unsafe_origin_cast[origin_of(self)](),
            length=self._lease.len,
        )

    @inline(.always)
    def __exit__(deinit self):
        self._lease^.release(self._proactor[])
