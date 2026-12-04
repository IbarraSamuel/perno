"""Core Layer 0 traits: `Send`, `Sync`, proactor-separation leaf traits, P2300, and `IoBuffer`."""

from std.memory import MutPointer

from perno.core.header import IntrusiveOpHeader, WorkerHandle


trait Send(Movable):
    """Marker trait for values safe to transfer across shard threads."""

    pass


trait Sync:
    """Marker trait for values safe to share across shard threads."""

    pass


trait BufferRecycler:
    """Leaf trait allowing `BufLease` to recycle buffers without importing `proactor`.
    """

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        ...


trait AsyncCancelSink:
    """Leaf trait allowing `InFlightOp` / `OwnedInFlightOp` to cancel and pump.
    """

    def submit_cancel(
        mut self, target_op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        ...

    def harvest_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        ...

    def poll_and_wait(
        mut self, timeout_ns: Optional[UInt64], mut worker: WorkerHandle
    ) -> Int:
        ...


trait ProactorDrainer(AsyncCancelSink, BufferRecycler):
    """Combined leaf trait for proactor buffer recycling and async cancel/drain.
    """

    pass


trait Receiver(Deinitable, Movable):
    """P2300 completion receiver supporting linear `Movable` values (e.g., `BufLease`).
    """

    def set_value[
        T: Movable
    ](deinit self, mut worker: WorkerHandle, var value: T):
        ...

    def set_error[
        E: Movable & Deinitable
    ](deinit self, mut worker: WorkerHandle, var err: E):
        ...

    def set_stopped(deinit self, mut worker: WorkerHandle):
        ...


trait OperationState(Deinitable):
    """Pinned (`not Movable` in concrete impls) P2300 operation state."""

    def start(mut self, mut worker: WorkerHandle):
        ...


trait Sender(Deinitable, Movable):
    """Zero-vtable P2300 sender producing `Value` or `Error` into a connected `Receiver`.
    """

    comptime Value: Movable
    comptime Error: Movable & Deinitable
    comptime OpState[R: Receiver]: OperationState

    def connect[
        R: Receiver
    ](deinit self, var receiver: R, out op: Self.OpState[R]):
        ...


trait IoBuffer(Movable):
    """Memory-domain descriptor bridging host, registered, slab, and GPU pinned buffers.
    """

    def io_ptr(mut self) -> MutPointer[UInt8, MutUntrackedOrigin]:
        ...

    def io_len(self) -> Int:
        ...

    def io_domain_kind(self) -> UInt8:
        ...

    def io_reg_index(self) -> Int32:
        ...


struct IoBufferDomain:
    """Domain kind constants returned by `IoBuffer.io_domain_kind()`."""

    comptime HOST: UInt8 = 0
    comptime REGISTERED: UInt8 = 1
    comptime SLAB: UInt8 = 2
    comptime GPU_PINNED: UInt8 = 3


struct RawIoBuffer(IoBuffer):
    """Lightweight host `IoBuffer` view over a caller-managed byte range."""

    var ptr: MutPointer[UInt8, MutUntrackedOrigin]
    var len: Int
    var domain_kind: UInt8
    var reg_index: Int32

    def __init__(
        out self,
        ptr: MutPointer[UInt8, MutUntrackedOrigin],
        len: Int,
        domain_kind: UInt8 = IoBufferDomain.HOST,
        reg_index: Int32 = -1,
    ):
        self.ptr = ptr
        self.len = len
        self.domain_kind = domain_kind
        self.reg_index = reg_index

    @inline(.always)
    def io_ptr(mut self) -> MutPointer[UInt8, MutUntrackedOrigin]:
        return self.ptr

    @inline(.always)
    def io_len(self) -> Int:
        return self.len

    @inline(.always)
    def io_domain_kind(self) -> UInt8:
        return self.domain_kind

    @inline(.always)
    def io_reg_index(self) -> Int32:
        return self.reg_index
