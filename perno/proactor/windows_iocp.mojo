"""Windows `IOCP` (`OVERLAPPED` at offset 0, `GetQueuedCompletionStatusEx`) `Proactor`."""

from std.atomic import Atomic
from std.collections import Array
from std.ffi import external_call
from std.memory import (
    Allocation,
    ImmOpaquePointer,
    ImmPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import CompilationTarget, align_of, size_of

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.linear import BufLease
from perno.core.trampoline import run_or_defer
from perno.core.waker import DoorbellHandle
from perno.proactor.traits import KernelCaps, Proactor, ProactorConfig
from perno.sys.windows_iocp import (
    CancelIoEx,
    CloseHandle,
    CreateIoCompletionPort,
    ERROR_IO_PENDING,
    ERROR_OPERATION_ABORTED,
    GetLastError,
    GetQueuedCompletionStatusEx,
    INFINITE_TIMEOUT,
    INVALID_HANDLE_VALUE,
    OVERLAPPED,
    OVERLAPPED_ENTRY,
    PostQueuedCompletionStatus,
    WAIT_TIMEOUT,
    WSABUF,
    WSA_IO_PENDING,
)


# ===-----------------------------------------------------------------------===#
# IOCP Constants & Guarded Win32 / Winsock Calls
# ===-----------------------------------------------------------------------===#

comptime IOCP_DOORBELL_KEY: UInt = 0x5045524E_4F57414B
comptime IOCP_SLOT_CAPACITY: Int = 1024
comptime IOCP_BUF_COUNT: Int = 256
comptime IOCP_BUF_SIZE: Int = 4096
comptime IOCP_BATCH_ENTRIES: Int = 64

# Common Win32 / NTSTATUS codes stored in OVERLAPPED.Internal on completion
comptime STATUS_SUCCESS: UInt64 = 0x00000000
comptime STATUS_PENDING: UInt64 = 0x00000103
comptime STATUS_END_OF_FILE: UInt64 = 0xC0000011
comptime STATUS_CANCELLED: UInt64 = 0xC0000120
comptime STATUS_CONNECTION_RESET: UInt64 = 0xC000020D
comptime STATUS_CONNECTION_REFUSED: UInt64 = 0xC0000236
comptime STATUS_PIPE_BROKEN: UInt64 = 0xC000014B


@inline(.always)
def _win_read_file(
    handle: UInt,
    buf: MutPointer[UInt8, MutUntrackedOrigin],
    num_bytes: UInt32,
    bytes_read: MutPointer[UInt32, MutUntrackedOrigin],
    overlapped: MutPointer[OVERLAPPED, MutUntrackedOrigin],
) -> Int32:
    comptime if CompilationTarget._os() == "windows":
        return external_call["ReadFile", Int32](
            handle, buf, num_bytes, bytes_read, overlapped
        )
    else:
        return 0


@inline(.always)
def _win_write_file(
    handle: UInt,
    buf: ImmPointer[UInt8, ImmUntrackedOrigin],
    num_bytes: UInt32,
    bytes_written: MutPointer[UInt32, MutUntrackedOrigin],
    overlapped: MutPointer[OVERLAPPED, MutUntrackedOrigin],
) -> Int32:
    comptime if CompilationTarget._os() == "windows":
        return external_call["WriteFile", Int32](
            handle, buf, num_bytes, bytes_written, overlapped
        )
    else:
        return 0


@inline(.always)
def _win_flush_file_buffers(handle: UInt) -> Int32:
    comptime if CompilationTarget._os() == "windows":
        return external_call["FlushFileBuffers", Int32](handle)
    else:
        return 0


@inline(.always)
def _win_wsa_recv(
    sock: UInt,
    bufs: MutPointer[WSABUF, MutUntrackedOrigin],
    buf_count: UInt32,
    bytes_recvd: MutPointer[UInt32, MutUntrackedOrigin],
    flags: MutPointer[UInt32, MutUntrackedOrigin],
    overlapped: MutPointer[OVERLAPPED, MutUntrackedOrigin],
) -> Int32:
    comptime if CompilationTarget._os() == "windows":
        var null_cb = Optional[MutOpaquePointer[MutUntrackedOrigin]]()
        return external_call["WSARecv", Int32](
            sock, bufs, buf_count, bytes_recvd, flags, overlapped, null_cb
        )
    else:
        return -1


@inline(.always)
def _win_wsa_send(
    sock: UInt,
    bufs: MutPointer[WSABUF, MutUntrackedOrigin],
    buf_count: UInt32,
    bytes_sent: MutPointer[UInt32, MutUntrackedOrigin],
    flags: UInt32,
    overlapped: MutPointer[OVERLAPPED, MutUntrackedOrigin],
) -> Int32:
    comptime if CompilationTarget._os() == "windows":
        var null_cb = Optional[MutOpaquePointer[MutUntrackedOrigin]]()
        return external_call["WSASend", Int32](
            sock, bufs, buf_count, bytes_sent, flags, overlapped, null_cb
        )
    else:
        return -1


@inline(.always)
def _win_wsa_get_last_error() -> Int32:
    comptime if CompilationTarget._os() == "windows":
        return external_call["WSAGetLastError", Int32]()
    else:
        return 0


@inline(.always)
def _win_closesocket(sock: UInt) -> Int32:
    comptime if CompilationTarget._os() == "windows":
        return external_call["closesocket", Int32](sock)
    else:
        return -1


@inline(.always)
def _win_connect(
    sock: UInt,
    addr: ImmOpaquePointer[ImmUntrackedOrigin],
    addrlen: Int32,
) -> Int32:
    comptime if CompilationTarget._os() == "windows":
        return external_call["connect", Int32](sock, addr, addrlen)
    else:
        return -1


# ===-----------------------------------------------------------------------===#
# OVERLAPPED Wrapper & Completion Status Normalization (Cross-Platform)
# ===-----------------------------------------------------------------------===#


struct IocpOverlappedOp(Defaultable, not Movable):
    """Win32 `OVERLAPPED` at offset 0 embedding `IntrusiveOpHeader` and `WSABUF`.

    Because `overlapped` is strictly at byte offset 0 (`align 8`), any
    `lpOverlapped` pointer dequeued from `GetQueuedCompletionStatusEx` casts
    directly to `MutPointer[IocpOverlappedOp, MutUntrackedOrigin]`.
    """

    var overlapped: OVERLAPPED
    var embedded_header: IntrusiveOpHeader
    var target_op: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var wsabuf: WSABUF
    var wsa_flags: UInt32
    var io_bytes: UInt32
    var handle: UInt
    var slot_idx: Int32
    var next_free: Int32
    var active: Bool
    var is_buffered: Bool
    var bid: UInt16
    var bgid: UInt16

    def __init__(out self):
        self.overlapped = OVERLAPPED()
        self.embedded_header = IntrusiveOpHeader()
        self.target_op = None
        self.wsabuf = WSABUF()
        self.wsa_flags = 0
        self.io_bytes = 0
        self.handle = 0
        self.slot_idx = -1
        self.next_free = -1
        self.active = False
        self.is_buffered = False
        self.bid = 0
        self.bgid = 0

    @inline(.always)
    def reset_for_op(
        mut self,
        target: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        handle: UInt,
        offset: Int64 = 0,
    ):
        self.overlapped = OVERLAPPED()
        var off_u = UInt64(offset)
        self.overlapped.Offset = UInt32(off_u & 0xFFFFFFFF)
        self.overlapped.OffsetHigh = UInt32((off_u >> 32) & 0xFFFFFFFF)
        self.target_op = target
        self.wsabuf = WSABUF()
        self.wsa_flags = 0
        self.io_bytes = 0
        self.handle = handle
        self.active = True
        self.is_buffered = False
        self.bid = 0
        self.bgid = 0

    @inline(.always)
    def overlapped_ptr(
        mut self,
    ) -> MutPointer[OVERLAPPED, MutUntrackedOrigin]:
        return Pointer(to=self.overlapped).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

    @inline(.always)
    @staticmethod
    def from_overlapped_ptr(
        ov: MutPointer[OVERLAPPED, MutUntrackedOrigin],
    ) -> MutPointer[IocpOverlappedOp, MutUntrackedOrigin]:
        """Recovers `IocpOverlappedOp` from an offset-0 `OVERLAPPED` pointer."""
        return ov.unsafe_bitcast[IocpOverlappedOp]()


@inline(.always)
def win32_iocp_status_to_result(
    internal_status: UInt64, bytes_transferred: UInt32
) -> Int32:
    """Converts `OVERLAPPED.Internal` NTSTATUS + byte count into normalized `Int32` result.
    """
    var status32 = UInt32(internal_status & 0xFFFFFFFF)
    if status32 == 0 or status32 == UInt32(STATUS_PENDING):
        return Int32(bytes_transferred)
    if status32 == UInt32(STATUS_END_OF_FILE):
        return 0
    if status32 == UInt32(STATUS_CANCELLED):
        return IoError.CANCELED.code
    if status32 == UInt32(STATUS_CONNECTION_RESET):
        return IoError.CONNRESET.code
    if status32 == UInt32(STATUS_CONNECTION_REFUSED):
        return IoError.CONNREFUSED.code
    if status32 == UInt32(STATUS_PIPE_BROKEN):
        return IoError.PIPE.code
    if (status32 & 0xC0000000) == 0xC0000000:
        return IoError.IO.code
    return Int32(bytes_transferred)


# ===-----------------------------------------------------------------------===#
# Doorbell Callback
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _IocpDoorbellCtx(Defaultable, TrivialRegisterPassable):
    var iocp_handle: UInt

    def __init__(out self):
        self.iocp_handle = 0


def _iocp_doorbell_wake(ctx: MutOpaquePointer[MutUntrackedOrigin]):
    comptime if CompilationTarget._os() == "windows":
        var dctx = ctx.unsafe_bitcast[_IocpDoorbellCtx]()
        if dctx[].iocp_handle != 0:
            var null_ov = Optional[MutPointer[OVERLAPPED, MutUntrackedOrigin]]()
            _ = PostQueuedCompletionStatus(
                dctx[].iocp_handle, 0, IOCP_DOORBELL_KEY, null_ov
            )


# ===-----------------------------------------------------------------------===#
# WindowsIocpProactor
# ===-----------------------------------------------------------------------===#


struct WindowsIocpProactor(Deinitable, not Movable, Proactor):
    """Windows IOCP per-shard `Proactor` (`not Movable`, `Fd = UInt`)."""

    comptime Fd = UInt

    var config: ProactorConfig
    var shard_id: Int
    var _iocp_handle: UInt
    var _doorbell_ctx: _IocpDoorbellCtx
    var _initialized: Bool

    # Preallocated pool of offset-0 IocpOverlappedOp slots (zero hot-path allocs)
    var _slots_mem: Allocation[IocpOverlappedOp]
    var _slots_ptr: MutPointer[IocpOverlappedOp, MutUntrackedOrigin]
    var _free_head: Int32
    var _active_ops: Int

    # Preallocated OVERLAPPED_ENTRY harvest batch buffer
    var _entries: Array[OVERLAPPED_ENTRY, IOCP_BATCH_ENTRIES]

    # Buffered recv pool (satisfying BufferRecycler / submit_recv_buffered)
    var _buf_mem: Allocation[UInt8]
    var _buf_ptr: MutPointer[UInt8, MutUntrackedOrigin]
    var _buf_in_pool: Array[Bool, IOCP_BUF_COUNT]
    var _active_leases: Array[UInt16, IOCP_BUF_COUNT]
    var _next_bid: Int
    var _doorbell_wakes_seen: Int

    def __init__(out self, config: ProactorConfig = ProactorConfig()):
        self.config = config.copy()
        self.shard_id = 0
        self._iocp_handle = 0
        self._doorbell_ctx = _IocpDoorbellCtx(0)
        self._initialized = False

        self._slots_mem = alloc(
            Layout[IocpOverlappedOp](length=IOCP_SLOT_CAPACITY)
        )
        self._slots_ptr = self._slots_mem.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()

        def make_slot() -> IocpOverlappedOp:
            return IocpOverlappedOp()

        for i in range(IOCP_SLOT_CAPACITY):
            var p = self._slots_ptr.unsafe_offset(i)
            p.unsafe_write(init_with=make_slot)
            p[].slot_idx = Int32(i)
            p[].next_free = Int32(
                i + 1
            ) if i + 1 < IOCP_SLOT_CAPACITY else Int32(-1)
        self._free_head = 0
        self._active_ops = 0

        self._entries = Array[OVERLAPPED_ENTRY, IOCP_BATCH_ENTRIES](
            fill=OVERLAPPED_ENTRY()
        )

        self._buf_mem = alloc(
            Layout[UInt8](length=IOCP_BUF_COUNT * IOCP_BUF_SIZE)
        )
        self._buf_ptr = self._buf_mem.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self._buf_in_pool = Array[Bool, IOCP_BUF_COUNT](fill=True)
        self._active_leases = Array[UInt16, IOCP_BUF_COUNT](fill=UInt16(0))
        self._next_bid = 0
        self._doorbell_wakes_seen = 0

    def __deinit__(deinit self):
        comptime if CompilationTarget._os() == "windows":
            if self._iocp_handle != 0:
                _ = CloseHandle(self._iocp_handle)
        dealloc(self._slots_mem^)
        dealloc(self._buf_mem^)

    def init_for_shard(
        mut self, shard_id: Int, cpu_id: Int = -1
    ) raises IoError:
        """Creates the shard's private IOCP handle (`CreateIoCompletionPort`).
        """
        self.shard_id = shard_id
        comptime if CompilationTarget._os() == "windows":
            var h = CreateIoCompletionPort(INVALID_HANDLE_VALUE, 0, 0, 1)
            if h == 0:
                raise IoError.from_win32_error(GetLastError())
            self._iocp_handle = h
            self._doorbell_ctx.iocp_handle = h
            self._initialized = True
        else:
            self._initialized = True

    def associate_handle(
        mut self, handle: UInt, completion_key: UInt = 0
    ) raises IoError:
        """Associates a Win32 `HANDLE` or Winsock `SOCKET` with this shard's IOCP.
        """
        comptime if CompilationTarget._os() == "windows":
            if self._iocp_handle == 0:
                raise IoError.BADF
            var res = CreateIoCompletionPort(
                handle, self._iocp_handle, completion_key, 0
            )
            if res == 0:
                raise IoError.from_win32_error(GetLastError())

    @inline(.always)
    def _acquire_slot(
        mut self,
    ) -> Optional[MutPointer[IocpOverlappedOp, MutUntrackedOrigin]]:
        if self._free_head < 0:
            return None
        var idx = Int(self._free_head)
        var slot = self._slots_ptr.unsafe_offset(idx)
        self._free_head = slot[].next_free
        slot[].next_free = -1
        slot[].active = True
        self._active_ops += 1
        return slot

    @inline(.always)
    def _release_slot(
        mut self, slot: MutPointer[IocpOverlappedOp, MutUntrackedOrigin]
    ):
        slot[].active = False
        slot[].target_op = None
        slot[].next_free = self._free_head
        self._free_head = slot[].slot_idx
        if self._active_ops > 0:
            self._active_ops -= 1

    @inline(.always)
    def _alloc_bid(mut self) -> Optional[UInt16]:
        for step in range(IOCP_BUF_COUNT):
            var bid = (self._next_bid + step) % IOCP_BUF_COUNT
            if self._buf_in_pool[bid]:
                self._buf_in_pool[bid] = False
                self._next_bid = (bid + 1) % IOCP_BUF_COUNT
                return UInt16(bid)
        return None

    @inline(.always)
    def _lease_ptr(self, bid: UInt16) -> MutPointer[UInt8, MutUntrackedOrigin]:
        var b = Int(bid) % IOCP_BUF_COUNT
        return self._buf_ptr.unsafe_offset(b * IOCP_BUF_SIZE)

    @inline(.always)
    def caps(self) -> KernelCaps:
        var c = KernelCaps()
        c.tier = 1
        c.has_multishot_accept = False
        c.has_multishot_recv = False
        c.has_pbuf_ring = False
        c.has_pbuf_ring_inc = False
        c.has_send_zc = False
        c.supports_registered_buffers = False
        c.supports_registered_files = False
        return c^

    @inline(.always)
    def should_flush_sq(self) -> Bool:
        return False

    @inline(.always)
    def flush_sq(mut self) -> Int:
        return 0

    def make_doorbell(
        mut self, park_state: MutPointer[Atomic[UInt8], MutUntrackedOrigin]
    ) -> DoorbellHandle:
        return DoorbellHandle(
            park_state,
            _iocp_doorbell_wake,
            Pointer(to=self._doorbell_ctx)
            .unsafe_origin_cast[MutUntrackedOrigin]()
            .unsafe_bitcast[NoneType](),
        )

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        var b = Int(bid) % IOCP_BUF_COUNT
        if self._active_leases[b] > 0:
            self._active_leases[b] -= 1
        if self._active_leases[b] == 0:
            self._buf_in_pool[b] = True

    def submit_accept_multi(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        listen_fd: UInt,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.ACCEPT
        op[].state = OpStateCode.SUBMITTED
        # Windows AcceptEx requires socket pre-creation & address buffer;
        # notify NOT_SUPPORTED unless overridden with a preallocated AcceptEx socket.
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: UInt,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.RECV
        op[].state = OpStateCode.SUBMITTED

        guard case .some(slot) = self._acquire_slot() else:
            run_or_defer(worker, op, IoError.RING_FULL.code, 0)
            return

        slot[].reset_for_op(op, fd)
        slot[].wsabuf.len = UInt32(len)
        slot[].wsabuf.buf = UInt64(Int(buf))
        op[].user_tag = UInt32(slot[].slot_idx)

        comptime if CompilationTarget._os() == "windows":
            var rc = _win_wsa_recv(
                fd,
                Pointer(to=slot[].wsabuf).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                1,
                Pointer(to=slot[].io_bytes).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                Pointer(to=slot[].wsa_flags).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                slot[].overlapped_ptr(),
            )
            if rc != 0:
                var err = _win_wsa_get_last_error()
                if err != WSA_IO_PENDING:
                    self._release_slot(slot)
                    run_or_defer(
                        worker,
                        op,
                        IoError.from_win32_error(UInt32(err)).code,
                        0,
                    )
        else:
            self._release_slot(slot)
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_recv_buffered(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: UInt,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.RECV_BUFFERED
        op[].state = OpStateCode.SUBMITTED

        var bid_opt = self._alloc_bid()
        guard case .some(bid) = bid_opt else:
            run_or_defer(worker, op, IoError.NO_BUFS.code, 0)
            return

        guard case .some(slot) = self._acquire_slot() else:
            self._buf_in_pool[Int(bid)] = True
            run_or_defer(worker, op, IoError.RING_FULL.code, 0)
            return

        slot[].reset_for_op(op, fd)
        slot[].is_buffered = True
        slot[].bid = bid
        slot[].bgid = bgid
        slot[].wsabuf.len = UInt32(IOCP_BUF_SIZE)
        slot[].wsabuf.buf = UInt64(Int(self._lease_ptr(bid)))
        op[].user_tag = UInt32(slot[].slot_idx)

        comptime if CompilationTarget._os() == "windows":
            var rc = _win_wsa_recv(
                fd,
                Pointer(to=slot[].wsabuf).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                1,
                Pointer(to=slot[].io_bytes).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                Pointer(to=slot[].wsa_flags).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                slot[].overlapped_ptr(),
            )
            if rc != 0:
                var err = _win_wsa_get_last_error()
                if err != WSA_IO_PENDING:
                    self._buf_in_pool[Int(bid)] = True
                    self._release_slot(slot)
                    run_or_defer(
                        worker,
                        op,
                        IoError.from_win32_error(UInt32(err)).code,
                        0,
                    )
        else:
            self._buf_in_pool[Int(bid)] = True
            self._release_slot(slot)
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: UInt,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.SEND
        op[].state = OpStateCode.SUBMITTED

        guard case .some(slot) = self._acquire_slot() else:
            run_or_defer(worker, op, IoError.RING_FULL.code, 0)
            return

        slot[].reset_for_op(op, fd)
        slot[].wsabuf.len = UInt32(len)
        slot[].wsabuf.buf = UInt64(Int(buf))
        op[].user_tag = UInt32(slot[].slot_idx)

        comptime if CompilationTarget._os() == "windows":
            var rc = _win_wsa_send(
                fd,
                Pointer(to=slot[].wsabuf).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                1,
                Pointer(to=slot[].io_bytes).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                0,
                slot[].overlapped_ptr(),
            )
            if rc != 0:
                var err = _win_wsa_get_last_error()
                if err != WSA_IO_PENDING:
                    self._release_slot(slot)
                    run_or_defer(
                        worker,
                        op,
                        IoError.from_win32_error(UInt32(err)).code,
                        0,
                    )
        else:
            self._release_slot(slot)
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_connect(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: UInt,
        addr_ptr: ImmOpaquePointer[ImmUntrackedOrigin],
        addr_len: UInt32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.CONNECT
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget._os() == "windows":
            var rc = _win_connect(fd, addr_ptr, Int32(addr_len))
            if rc == 0:
                run_or_defer(worker, op, 0, 0)
            else:
                var err = _win_wsa_get_last_error()
                run_or_defer(
                    worker, op, IoError.from_win32_error(UInt32(err)).code, 0
                )
        else:
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_file_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: UInt,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.READ_AT
        op[].state = OpStateCode.SUBMITTED

        guard case .some(slot) = self._acquire_slot() else:
            run_or_defer(worker, op, IoError.RING_FULL.code, 0)
            return

        slot[].reset_for_op(op, fd, offset)
        op[].user_tag = UInt32(slot[].slot_idx)

        comptime if CompilationTarget._os() == "windows":
            var ok = _win_read_file(
                fd,
                buf,
                UInt32(len),
                Pointer(to=slot[].io_bytes).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                slot[].overlapped_ptr(),
            )
            if ok == 0:
                var err = GetLastError()
                if err != ERROR_IO_PENDING:
                    self._release_slot(slot)
                    run_or_defer(
                        worker, op, IoError.from_win32_error(err).code, 0
                    )
        else:
            self._release_slot(slot)
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: UInt,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.WRITE_AT
        op[].state = OpStateCode.SUBMITTED

        guard case .some(slot) = self._acquire_slot() else:
            run_or_defer(worker, op, IoError.RING_FULL.code, 0)
            return

        slot[].reset_for_op(op, fd, offset)
        op[].user_tag = UInt32(slot[].slot_idx)

        comptime if CompilationTarget._os() == "windows":
            var ok = _win_write_file(
                fd,
                buf,
                UInt32(len),
                Pointer(to=slot[].io_bytes).unsafe_origin_cast[
                    MutUntrackedOrigin
                ](),
                slot[].overlapped_ptr(),
            )
            if ok == 0:
                var err = GetLastError()
                if err != ERROR_IO_PENDING:
                    self._release_slot(slot)
                    run_or_defer(
                        worker, op, IoError.from_win32_error(err).code, 0
                    )
        else:
            self._release_slot(slot)
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: UInt,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.FSYNC
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget._os() == "windows":
            if _win_flush_file_buffers(fd) != 0:
                run_or_defer(worker, op, 0, 0)
            else:
                run_or_defer(
                    worker, op, IoError.from_win32_error(GetLastError()).code, 0
                )
        else:
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_close(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: UInt,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.CLOSE
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget._os() == "windows":
            if CloseHandle(fd) != 0 or _win_closesocket(fd) == 0:
                run_or_defer(worker, op, 0, 0)
            else:
                run_or_defer(
                    worker, op, IoError.from_win32_error(GetLastError()).code, 0
                )
        else:
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_cancel(
        mut self, target_op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        """Cancels an in-flight IOCP operation via `CancelIoEx`."""
        if (
            target_op[].state == OpStateCode.DONE
            or target_op[].state == OpStateCode.INIT
        ):
            return
        target_op[].state = OpStateCode.CANCEL_PENDING
        var idx = Int(target_op[].user_tag)
        if idx >= 0 and idx < IOCP_SLOT_CAPACITY:
            var slot = self._slots_ptr.unsafe_offset(idx)
            if slot[].active:
                if case .some(slot_op) = slot[].target_op:
                    if Int(slot_op) == Int(target_op):
                        comptime if CompilationTarget._os() == "windows":
                            _ = CancelIoEx(
                                slot[].handle, slot[].overlapped_ptr()
                            )

    def _dispatch_entry(
        mut self, entry: OVERLAPPED_ENTRY, mut worker: WorkerHandle
    ) -> Bool:
        if (
            entry.lpCompletionKey == UInt64(IOCP_DOORBELL_KEY)
            and entry.lpOverlapped == 0
        ):
            self._doorbell_wakes_seen += 1
            return False

        if entry.lpOverlapped == 0:
            return False

        var ov_ptr = MutPointer[OVERLAPPED, MutUntrackedOrigin](
            unsafe_from_address=Int(entry.lpOverlapped)
        )
        var slot = IocpOverlappedOp.from_overlapped_ptr(ov_ptr)
        var target_opt = slot[].target_op
        var res = win32_iocp_status_to_result(
            entry.Internal, entry.dwNumberOfBytesTransferred
        )

        var flags: UInt32 = 0
        if slot[].is_buffered:
            var bid = slot[].bid
            if res > 0:
                self._active_leases[Int(bid)] += 1
                flags = (1 << 0) | (UInt32(bid) << 16)  # IORING_CQE_F_BUFFER
            else:
                self._buf_in_pool[Int(bid)] = True

        self._release_slot(slot)
        if case .some(op) = target_opt:
            run_or_defer(worker, op, res, flags)
            return True
        return False

    def _poll_internal(
        mut self, max_events: Int, timeout_ms: UInt32, mut worker: WorkerHandle
    ) -> Int:
        comptime if CompilationTarget._os() == "windows":
            if self._iocp_handle == 0:
                return 0
            var cap = (
                max_events if max_events
                < IOCP_BATCH_ENTRIES else IOCP_BATCH_ENTRIES
            )
            if cap <= 0:
                return 0
            var removed: UInt32 = 0
            var entries_ptr = (
                self._entries.unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_origin_cast[MutUntrackedOrigin]()
            )
            var ok = GetQueuedCompletionStatusEx(
                self._iocp_handle,
                entries_ptr,
                UInt32(cap),
                Pointer(to=removed).unsafe_origin_cast[MutUntrackedOrigin](),
                timeout_ms,
                0,
            )
            if ok == 0:
                _ = removed
                return 0
            var dispatched = 0
            for i in range(Int(removed)):
                if self._dispatch_entry(self._entries[i], worker):
                    dispatched += 1
            return dispatched
        else:
            return 0

    def harvest_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        return self._poll_internal(max_events, 0, worker)

    def poll_and_wait(
        mut self, timeout_ns: Optional[UInt64], mut worker: WorkerHandle
    ) -> Int:
        var ms: UInt32 = INFINITE_TIMEOUT
        if case .some(tmo_ns) = timeout_ns:
            var millis = tmo_ns // 1_000_000
            if millis == 0 and tmo_ns > 0:
                millis = 1
            ms = UInt32(millis) if millis < UInt64(INFINITE_TIMEOUT) else (
                INFINITE_TIMEOUT - 1
            )
        return self._poll_internal(IOCP_BATCH_ENTRIES, ms, worker)


def verify_windows_iocp_proactor_abi():
    """Compile-time layout assertions for `IocpOverlappedOp` and `OVERLAPPED`.
    """
    comptime assert size_of[OVERLAPPED]() == 32
    comptime assert align_of[OVERLAPPED]() == 8
    comptime assert align_of[IocpOverlappedOp]() == 8
    comptime assert size_of[IocpOverlappedOp]() >= 64
