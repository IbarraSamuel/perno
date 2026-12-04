"""Shared readiness-to-completion adapter (`ReadinessAdapter`, `FdTable`, `BlockingFilePool`).

Used by `KqueueProactor` (`perno/proactor/macos_kqueue.mojo`) and `EpollProactor`
(`perno/proactor/linux_epoll.mojo`) to adapt edge-triggered OS readiness into
Perno's completion-based `Proactor` contract with:
  - Opportunistic inline non-blocking `send`/`recv`/`accept` fast-path
    (dispatched via `Trampoline.run_or_defer`, 0 OS readiness round-trips on
    ready writes and already-readable sockets; readiness armed lazily on `EAGAIN`)
  - Core-local `BufLease` buffer pool emulation (`256 x 4096 B`)
  - Bounded 4-8 thread `BlockingFilePool` (`QOS_CLASS_USER_INITIATED` on macOS)
    returning `pread`/`pwrite`/`fsync`/`F_FULLFSYNC` completions via
    `ShardWaker` / `VyukovMpscQueue` using the offset-0 `IntrusiveOpHeader` ABI.
"""

from std.atomic import Atomic, Ordering
from std.collections import Array
from std.ffi import c_int, c_uint, external_call
from std.memory import (
    Allocation,
    ImmOpaquePointer,
    ImmPointer,
    Layout,
    MaybeUninit,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
    forget_deinit,
)
from std.sys import CompilationTarget, size_of

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    IntrusiveOpQueue,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.linear import BufLease
from perno.core.trampoline import run_or_defer
from perno.core.waker import DoorbellHandle, ShardWaker
from perno.sync.mpsc import VyukovMpscNode, VyukovMpscQueue
from perno.sys.linux_uring import IORING_CQE_BUFFER_SHIFT, IORING_CQE_F_BUFFER
from perno.sys.posix import errno_val
from perno.sys.socket import (
    MSG_NOSIGNAL,
    SO_ERROR,
    SOL_SOCKET,
    accept,
    close,
    connect,
    f_fullfsync,
    fsync,
    getsockopt,
    pread,
    pwrite,
    recv,
    send,
    set_nonblocking,
    set_nosigpipe,
    set_tcp_nodelay,
)
from perno.sys.thread import (
    QOS_CLASS_USER_INITIATED,
    Thread,
    set_current_thread_qos,
)


comptime READINESS_BUF_COUNT: Int = 256
comptime READINESS_BUF_SIZE: Int = 4096
comptime READINESS_POOL_BYTES: Int = READINESS_BUF_COUNT * READINESS_BUF_SIZE

comptime FILE_POOL_DEFAULT_THREADS: Int = 4
comptime FILE_POOL_MIN_THREADS: Int = 4
comptime FILE_POOL_MAX_THREADS: Int = 8
comptime FILE_POOL_QUEUE_CAP: Int = 256

comptime _SEND_FLAGS: c_int = (
    c_int(0) if CompilationTarget.is_macos() else MSG_NOSIGNAL
)


@fieldwise_init
struct ReadinessArmMask(Equatable, TrivialRegisterPassable):
    """Bitmask indicating which OS readiness filters must be armed for an fd."""

    var bits: UInt8

    comptime NONE = Self(0)
    comptime ARM_READ = Self(1)
    comptime ARM_WRITE = Self(2)
    comptime ARM_READ_WRITE = Self(3)

    @inline(.always)
    def needs_read(self) -> Bool:
        return (self.bits & 1) != 0

    @inline(.always)
    def needs_write(self) -> Bool:
        return (self.bits & 2) != 0


@fieldwise_init
struct PendingIo(Copyable, Defaultable, Movable):
    """Parked readiness-backed I/O operation waiting on `EAGAIN`/`EINPROGRESS`.
    """

    var op: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var buf: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var length: Int
    var bgid: UInt16
    var op_kind: UInt8

    def __init__(out self):
        self.op = None
        self.buf = None
        self.length = 0
        self.bgid = 0
        self.op_kind = OpKind.NOP

    @inline(.always)
    def is_present(self) -> Bool:
        return Bool(self.op)


struct FdSlot(Copyable, Defaultable, Movable):
    """Per-file-descriptor readiness state and inline parked waiter slots."""

    var active: Bool
    var is_listener: Bool
    var read_ready: Bool
    var write_ready: Bool
    var read_armed: Bool
    var write_armed: Bool
    var connect_pending: Bool
    var peer_eof: Bool
    var gen: UInt32
    var read_avail_hint: Int32
    var read_waiter: PendingIo
    var write_waiter: PendingIo
    var extra_read_waiters: List[PendingIo]
    var extra_write_waiters: List[PendingIo]

    def __init__(out self):
        comptime assert (
            size_of[Self]() == 128
        ), "FdSlot must fit in one 128-byte Apple Silicon cache line"
        self.active = False
        self.is_listener = False
        self.read_ready = False
        self.write_ready = False
        self.read_armed = False
        self.write_armed = False
        self.connect_pending = False
        self.peer_eof = False
        self.gen = 0
        self.read_avail_hint = -1
        self.read_waiter = PendingIo()
        self.write_waiter = PendingIo()
        self.extra_read_waiters = List[PendingIo]()
        self.extra_write_waiters = List[PendingIo]()

    @inline(.always)
    def activate(mut self, is_listener: Bool = False):
        self.active = True
        self.is_listener = is_listener
        self.read_ready = True
        self.write_ready = True
        self.read_armed = False
        self.write_armed = False
        self.connect_pending = False
        self.peer_eof = False
        self.read_avail_hint = -1
        self.read_waiter.op = None
        self.write_waiter.op = None
        self.extra_read_waiters.clear()
        self.extra_write_waiters.clear()

    @inline(.always)
    def reset(mut self):
        self.active = False
        self.is_listener = False
        self.read_ready = False
        self.write_ready = False
        self.read_armed = False
        self.write_armed = False
        self.connect_pending = False
        self.peer_eof = False
        self.gen += 1
        self.read_avail_hint = -1
        self.read_waiter.op = None
        self.write_waiter.op = None
        self.extra_read_waiters.clear()
        self.extra_write_waiters.clear()

    @inline(.always)
    def has_read_waiter(self) -> Bool:
        return self.read_waiter.is_present()

    @inline(.always)
    def has_write_waiter(self) -> Bool:
        return self.write_waiter.is_present()

    @inline(.always)
    def push_read_waiter(mut self, var item: PendingIo):
        if not self.read_waiter.is_present():
            self.read_waiter = item^
        else:
            self.extra_read_waiters.append(item^)

    @inline(.never)
    def push_read_waiter_front(mut self, var item: PendingIo):
        if not self.read_waiter.is_present():
            self.read_waiter = item^
        else:
            var prev = self.read_waiter.copy()
            self.read_waiter = item^
            self.extra_read_waiters.insert(0, prev^)

    @inline(.always)
    def pop_read_waiter(mut self) -> PendingIo:
        var out = self.read_waiter.copy()
        if len(self.extra_read_waiters) == 0:
            self.read_waiter.op = None
        else:
            self._pop_extra_read_waiter()
        return out^

    @inline(.never)
    def _pop_extra_read_waiter(mut self):
        self.read_waiter = self.extra_read_waiters[0].copy()
        for i in range(1, len(self.extra_read_waiters)):
            self.extra_read_waiters[i - 1] = self.extra_read_waiters[i].copy()
        _ = self.extra_read_waiters.pop()

    @inline(.always)
    def push_write_waiter(mut self, var item: PendingIo):
        if not self.write_waiter.is_present():
            self.write_waiter = item^
        else:
            self.extra_write_waiters.append(item^)

    @inline(.never)
    def push_write_waiter_front(mut self, var item: PendingIo):
        if not self.write_waiter.is_present():
            self.write_waiter = item^
        else:
            var prev = self.write_waiter.copy()
            self.write_waiter = item^
            self.extra_write_waiters.insert(0, prev^)

    @inline(.always)
    def pop_write_waiter(mut self) -> PendingIo:
        var out = self.write_waiter.copy()
        if len(self.extra_write_waiters) == 0:
            self.write_waiter.op = None
        else:
            self._pop_extra_write_waiter()
        return out^

    @inline(.never)
    def _pop_extra_write_waiter(mut self):
        self.write_waiter = self.extra_write_waiters[0].copy()
        for i in range(1, len(self.extra_write_waiters)):
            self.extra_write_waiters[i - 1] = self.extra_write_waiters[i].copy()
        _ = self.extra_write_waiters.pop()

    def cancel_op(
        mut self,
        target_op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut canceled_ops: IntrusiveOpQueue,
    ) -> Bool:
        var target_addr = UInt(Int(target_op))
        if case .some(rop) = self.read_waiter.op:
            if UInt(Int(rop)) == target_addr:
                _ = self.pop_read_waiter()
                target_op[].res = IoError.CANCELED.code
                target_op[].flags = 0
                canceled_ops.push_back(target_op)
                return True
        for i in range(len(self.extra_read_waiters)):
            if case .some(rop) = self.extra_read_waiters[i].op:
                if UInt(Int(rop)) == target_addr:
                    for j in range(i + 1, len(self.extra_read_waiters)):
                        self.extra_read_waiters[
                            j - 1
                        ] = self.extra_read_waiters[j].copy()
                    _ = self.extra_read_waiters.pop()
                    target_op[].res = IoError.CANCELED.code
                    target_op[].flags = 0
                    canceled_ops.push_back(target_op)
                    return True
        if case .some(wop) = self.write_waiter.op:
            if UInt(Int(wop)) == target_addr:
                var popped = self.pop_write_waiter()
                target_op[].res = IoError.CANCELED.code
                target_op[].flags = 0
                canceled_ops.push_back(target_op)
                if popped.op_kind == OpKind.CONNECT:
                    self.connect_pending = False
                    # Fail/drain any write_waiters (e.g., SEND) queued behind
                    # the canceled CONNECT with ECANCELED instead of leaving
                    # connect_pending=True (silent data loss) or stranding them.
                    while self.has_write_waiter():
                        var queued = self.pop_write_waiter()
                        if case .some(qop) = queued.op:
                            qop[].res = IoError.CANCELED.code
                            qop[].flags = 0
                            canceled_ops.push_back(qop)
                elif not self.has_write_waiter():
                    self.connect_pending = False
                return True
        for i in range(len(self.extra_write_waiters)):
            if case .some(wop) = self.extra_write_waiters[i].op:
                if UInt(Int(wop)) == target_addr:
                    var kind = self.extra_write_waiters[i].op_kind
                    for j in range(i + 1, len(self.extra_write_waiters)):
                        self.extra_write_waiters[
                            j - 1
                        ] = self.extra_write_waiters[j].copy()
                    _ = self.extra_write_waiters.pop()
                    if kind == OpKind.CONNECT:
                        self.connect_pending = False
                    target_op[].res = IoError.CANCELED.code
                    target_op[].flags = 0
                    canceled_ops.push_back(target_op)
                    return True
        return False


struct FdTable(not Movable):
    """O(1) direct-indexed per-FD state table (`0` hash lookups/allocs in steady state).
    """

    var _slots: List[FdSlot]
    var _active_fds: List[Int32]

    def __init__(out self, initial_capacity: Int = 256):
        self._slots = List[FdSlot](capacity=initial_capacity)
        for _ in range(initial_capacity):
            self._slots.append(FdSlot())
        self._active_fds = List[Int32](capacity=64)

    @inline(.never)
    def _grow_to(mut self, min_len: Int):
        var cur = len(self._slots)
        if cur >= min_len:
            return
        var new_cap = cur * 2 if cur > 0 else 256
        while new_cap < min_len:
            new_cap *= 2
        while len(self._slots) < new_cap:
            self._slots.append(FdSlot())

    @inline(.always)
    def ensure_slot(
        mut self, fd: Int32, is_listener: Bool = False
    ) -> MutPointer[FdSlot, MutUntrackedOrigin]:
        var idx = Int(fd)
        if idx >= len(self._slots):
            self._grow_to(idx + 1)
        var ptr = (
            self._slots.unsafe_ptr()
            .unsafe_offset(idx)
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        if not ptr[].active:
            ptr[].activate(is_listener)
            self._active_fds.append(fd)
        elif is_listener:
            ptr[].is_listener = True
        return ptr

    @inline(.always)
    def get_slot(
        mut self, fd: Int32
    ) -> Optional[MutPointer[FdSlot, MutUntrackedOrigin]]:
        var idx = Int(fd)
        if UInt(idx) >= UInt(len(self._slots)):
            return None
        var ptr = (
            self._slots.unsafe_ptr()
            .unsafe_offset(idx)
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )
        if not ptr[].active:
            return None
        return ptr

    @inline(.always)
    def slot_gen(self, fd: Int32) -> UInt32:
        var idx = Int(fd)
        if UInt(idx) < UInt(len(self._slots)):
            return self._slots.unsafe_ptr().unsafe_offset(idx)[].gen
        return 0

    @inline(.always)
    def is_stale_event(self, fd: Int32, ev_gen: UInt32) -> Bool:
        var idx = Int(fd)
        if UInt(idx) >= UInt(len(self._slots)):
            return True
        var ptr = self._slots.unsafe_ptr().unsafe_offset(idx)
        return not ptr[].active or ptr[].gen != ev_gen

    def reset_fd(mut self, fd: Int32):
        var idx = Int(fd)
        if idx < 0:
            return
        if idx >= len(self._slots):
            self._grow_to(idx + 1)
        var ptr = self._slots.unsafe_ptr().unsafe_offset(idx)
        var was_active = ptr[].active
        ptr[].reset()
        if was_active:
            for i in range(len(self._active_fds)):
                if self._active_fds[i] == fd:
                    var last = len(self._active_fds) - 1
                    if i != last:
                        self._active_fds[i] = self._active_fds[last]
                    _ = self._active_fds.pop()
                    break

    def cancel_op(
        mut self,
        target_op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut canceled_ops: IntrusiveOpQueue,
    ) -> Bool:
        for i in range(len(self._active_fds)):
            var idx = Int(self._active_fds[i])
            if idx >= 0 and idx < len(self._slots):
                var ptr = self._slots.unsafe_ptr().unsafe_offset(idx)
                if ptr[].active:
                    if ptr[].cancel_op(target_op, canceled_ops):
                        return True
        return False


# ===-----------------------------------------------------------------------===#
# Guarded POSIX pthread mutex/condvar helpers for `BlockingFilePool`
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _pt_mutex_init(m: MutOpaquePointer[MutUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var null_attr = Optional[MutOpaquePointer[MutUntrackedOrigin]]()
        return external_call["pthread_mutex_init", c_int](m, null_attr)
    else:
        return -1


@inline(.always)
def _pt_mutex_destroy(m: MutOpaquePointer[MutUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_destroy", c_int](m)
    else:
        return 0


@inline(.always)
def _pt_mutex_lock(m: MutOpaquePointer[MutUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_lock", c_int](m)
    else:
        return -1


@inline(.always)
def _pt_mutex_unlock(m: MutOpaquePointer[MutUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_unlock", c_int](m)
    else:
        return -1


@inline(.always)
def _pt_cond_init(c: MutOpaquePointer[MutUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var null_attr = Optional[MutOpaquePointer[MutUntrackedOrigin]]()
        return external_call["pthread_cond_init", c_int](c, null_attr)
    else:
        return -1


@inline(.always)
def _pt_cond_destroy(c: MutOpaquePointer[MutUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_destroy", c_int](c)
    else:
        return 0


@inline(.always)
def _pt_cond_wait(
    c: MutOpaquePointer[MutUntrackedOrigin],
    m: MutOpaquePointer[MutUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_wait", c_int](c, m)
    else:
        return -1


@inline(.always)
def _pt_cond_signal(c: MutOpaquePointer[MutUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_signal", c_int](c)
    else:
        return -1


@inline(.always)
def _pt_cond_broadcast(c: MutOpaquePointer[MutUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_broadcast", c_int](c)
    else:
        return -1


# ===-----------------------------------------------------------------------===#
# Bounded 4-8 Thread BlockingFilePool
# ===-----------------------------------------------------------------------===#


struct _FileJobKind:
    comptime NONE: UInt8 = 0
    comptime READ_AT: UInt8 = 1
    comptime WRITE_AT: UInt8 = 2
    comptime FSYNC: UInt8 = 3


@fieldwise_init
struct _FileJob(Copyable, Defaultable, Movable):
    var kind: UInt8
    var op: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]
    var fd: Int32
    var mut_buf: Optional[MutPointer[UInt8, MutUntrackedOrigin]]
    var imm_buf: Optional[ImmPointer[UInt8, ImmUntrackedOrigin]]
    var length: Int
    var offset: Int64
    var full_sync: Bool

    def __init__(out self):
        self.kind = _FileJobKind.NONE
        self.op = None
        self.fd = -1
        self.mut_buf = None
        self.imm_buf = None
        self.length = 0
        self.offset = 0
        self.full_sync = False


struct _BlockingPoolShared(not Movable):
    """Heap-pinned shared queue + mutex/condvar + `ShardWaker` for `BlockingFilePool`.
    """

    var _mutex: Array[UInt64, 8]
    var _cond: Array[UInt64, 8]
    var _queue: Array[_FileJob, FILE_POOL_QUEUE_CAP]
    var _head: Int
    var _tail: Int
    var _count: Int
    var _overflow: List[_FileJob]
    var _stop: Bool
    var _sync_init: Bool
    var _waker: ShardWaker

    def __init__(out self, waker: ShardWaker):
        self._mutex = Array[UInt64, 8](fill=0)
        self._cond = Array[UInt64, 8](fill=0)
        self._queue = Array[_FileJob, FILE_POOL_QUEUE_CAP](fill=_FileJob())
        self._head = 0
        self._tail = 0
        self._count = 0
        self._overflow = List[_FileJob]()
        self._stop = False
        self._sync_init = False
        self._waker = waker.copy()

    @inline(.always)
    def mutex_ptr(mut self) -> MutOpaquePointer[MutUntrackedOrigin]:
        return (
            self._mutex.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    @inline(.always)
    def cond_ptr(mut self) -> MutOpaquePointer[MutUntrackedOrigin]:
        return (
            self._cond.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    def init_sync(mut self) -> Bool:
        if self._sync_init:
            return True
        if _pt_mutex_init(self.mutex_ptr()) != 0:
            return False
        if _pt_cond_init(self.cond_ptr()) != 0:
            _ = _pt_mutex_destroy(self.mutex_ptr())
            return False
        self._sync_init = True
        return True

    def destroy_sync(mut self):
        if self._sync_init:
            self._sync_init = False
            _ = _pt_cond_destroy(self.cond_ptr())
            _ = _pt_mutex_destroy(self.mutex_ptr())

    @inline(.always)
    def _has_jobs(self) -> Bool:
        return self._count > 0 or len(self._overflow) > 0

    def push_job(mut self, var job: _FileJob):
        if self._count < FILE_POOL_QUEUE_CAP:
            self._queue[self._tail] = job^
            self._tail = (self._tail + 1) % FILE_POOL_QUEUE_CAP
            self._count += 1
        else:
            self._overflow.append(job^)

    def pop_job(mut self) -> _FileJob:
        if self._count > 0:
            var job = self._queue[self._head].copy()
            self._head = (self._head + 1) % FILE_POOL_QUEUE_CAP
            self._count -= 1
            return job^
        var ov = self._overflow[0].copy()
        for i in range(1, len(self._overflow)):
            self._overflow[i - 1] = self._overflow[i].copy()
        _ = self._overflow.pop()
        return ov^


def _blocking_file_worker_entry(
    arg: MutOpaquePointer[MutUntrackedOrigin],
) -> MutOpaquePointer[MutUntrackedOrigin]:
    """Worker thread entry: executes `pread`/`pwrite`/`fsync`/`F_FULLFSYNC` and wakes shard.
    """
    _ = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    var shared = arg.unsafe_bitcast[_BlockingPoolShared]()
    var mtx = shared[].mutex_ptr()
    var cond = shared[].cond_ptr()

    while True:
        _ = _pt_mutex_lock(mtx)
        while not shared[]._has_jobs() and not shared[]._stop:
            _ = _pt_cond_wait(cond, mtx)
        if shared[]._stop and not shared[]._has_jobs():
            _ = _pt_mutex_unlock(mtx)
            break

        var job = shared[].pop_job()
        var waker = shared[]._waker.copy()
        _ = _pt_mutex_unlock(mtx)

        var res_code: Int32 = 0
        if job.kind == _FileJobKind.READ_AT:
            if case .some(mbuf) = job.mut_buf:
                while True:
                    var n = pread(
                        job.fd,
                        mbuf.unsafe_bitcast[NoneType](),
                        job.length,
                        job.offset,
                    )
                    if n >= 0:
                        res_code = Int32(n)
                        break
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.INTR:
                        continue
                    res_code = err.code
                    break
            else:
                res_code = IoError.INVAL.code
        elif job.kind == _FileJobKind.WRITE_AT:
            if case .some(ibuf) = job.imm_buf:
                while True:
                    var n = pwrite(
                        job.fd,
                        ibuf.unsafe_bitcast[NoneType](),
                        job.length,
                        job.offset,
                    )
                    if n >= 0:
                        res_code = Int32(n)
                        break
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.INTR:
                        continue
                    res_code = err.code
                    break
            else:
                res_code = IoError.INVAL.code
        elif job.kind == _FileJobKind.FSYNC:
            while True:
                var rc = f_fullfsync(job.fd) if job.full_sync else fsync(job.fd)
                if rc == 0:
                    res_code = 0
                    break
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                res_code = err.code
                break

        if case .some(op_ptr) = job.op:
            op_ptr[].res = res_code
            op_ptr[].flags = 0
            waker.wake_header(op_ptr)

    return arg


def _clamp_file_pool_threads(n: Int) -> Int:
    if n < FILE_POOL_MIN_THREADS:
        return FILE_POOL_MIN_THREADS
    if n > FILE_POOL_MAX_THREADS:
        return FILE_POOL_MAX_THREADS
    return n


struct BlockingFilePool(Deinitable, not Movable):
    """Bounded 4-8 thread pool for blocking `pread`/`pwrite`/`fsync`/`F_FULLFSYNC`.
    """

    var _shared_alloc: MaybeUninit[Allocation[_BlockingPoolShared]]
    var _shared: Optional[MutPointer[_BlockingPoolShared, MutUntrackedOrigin]]
    var _threads: List[Thread]
    var _num_threads: Int
    var _started: Bool
    var _waker: Optional[ShardWaker]

    def __init__(
        out self,
        waker: ShardWaker,
        num_threads: Int = FILE_POOL_DEFAULT_THREADS,
    ):
        self._shared_alloc = MaybeUninit[Allocation[_BlockingPoolShared]]()
        self._shared = None
        self._threads = List[Thread]()
        self._num_threads = _clamp_file_pool_threads(num_threads)
        self._started = False
        self._waker = waker.copy()

    @inline(.always)
    def thread_count(self) -> Int:
        return self._num_threads

    @inline(.always)
    def is_started(self) -> Bool:
        return self._started

    def set_waker(mut self, waker: ShardWaker):
        self._waker = waker.copy()
        if case .some(sh) = self._shared:
            _ = _pt_mutex_lock(sh[].mutex_ptr())
            sh[]._waker = waker.copy()
            _ = _pt_mutex_unlock(sh[].mutex_ptr())

    def _ensure_started(mut self) -> Bool:
        if self._started:
            return True
        comptime if (
            not CompilationTarget.is_macos()
            and not CompilationTarget.is_linux()
        ):
            return False
        else:
            guard case .some(ref w) = self._waker else:
                return False
            var sh_alloc = alloc(Layout[_BlockingPoolShared](length=1))
            var sh_ptr = sh_alloc.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
            var w_copy = w.copy()

            def _init_sh() {imm w_copy} -> _BlockingPoolShared:
                return _BlockingPoolShared(w_copy.copy())

            sh_ptr.unsafe_write(init_with=_init_sh)
            if not sh_ptr[].init_sync():
                sh_ptr.unsafe_deinit_pointee()
                dealloc(sh_alloc^)
                return False

            self._shared_alloc.unsafe_write(sh_alloc^)
            self._shared = sh_ptr
            var arg_opaque = sh_ptr.unsafe_bitcast[NoneType]()
            for _ in range(self._num_threads):
                try:
                    self._threads.append(
                        Thread.spawn(_blocking_file_worker_entry, arg_opaque)
                    )
                except:
                    break

            if len(self._threads) == 0:
                sh_ptr[].destroy_sync()
                sh_ptr.unsafe_deinit_pointee()
                var a = self._shared_alloc.unsafe_ptr().unsafe_take_pointee()
                dealloc(a^)
                self._shared = None
                return False

            self._started = True
            return True

    def _submit_job(
        mut self,
        var job: _FileJob,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        if not self._ensure_started():
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)
            return
        if case .some(sh) = self._shared:
            _ = _pt_mutex_lock(sh[].mutex_ptr())
            sh[].push_job(job^)
            _ = _pt_cond_signal(sh[].cond_ptr())
            _ = _pt_mutex_unlock(sh[].mutex_ptr())

    def submit_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.READ_AT
        op[].state = OpStateCode.SUBMITTED
        self._submit_job(
            _FileJob(
                _FileJobKind.READ_AT,
                op,
                fd,
                buf,
                None,
                length,
                offset,
                False,
            ),
            op,
            worker,
        )

    def submit_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.WRITE_AT
        op[].state = OpStateCode.SUBMITTED
        self._submit_job(
            _FileJob(
                _FileJobKind.WRITE_AT,
                op,
                fd,
                None,
                buf,
                length,
                offset,
                False,
            ),
            op,
            worker,
        )

    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.FSYNC
        op[].state = OpStateCode.SUBMITTED
        self._submit_job(
            _FileJob(
                _FileJobKind.FSYNC,
                op,
                fd,
                None,
                None,
                0,
                0,
                full_sync,
            ),
            op,
            worker,
        )

    def shutdown(mut self):
        if self._started:
            self._started = False
            if case .some(sh) = self._shared:
                _ = _pt_mutex_lock(sh[].mutex_ptr())
                sh[]._stop = True
                _ = _pt_cond_broadcast(sh[].cond_ptr())
                _ = _pt_mutex_unlock(sh[].mutex_ptr())

            for i in range(len(self._threads)):
                _ = self._threads[i].join()
            self._threads.clear()

            if case .some(sh) = self._shared:
                sh[].destroy_sync()
                sh.unsafe_deinit_pointee()
                self._shared = None
                var a = self._shared_alloc.unsafe_ptr().unsafe_take_pointee()
                dealloc(a^)

    def __deinit__(deinit self):
        if self._started:
            if case .some(sh) = self._shared:
                _ = _pt_mutex_lock(sh[].mutex_ptr())
                sh[]._stop = True
                _ = _pt_cond_broadcast(sh[].cond_ptr())
                _ = _pt_mutex_unlock(sh[].mutex_ptr())

            for i in range(len(self._threads)):
                _ = self._threads[i].join()

            if case .some(sh) = self._shared:
                sh[].destroy_sync()
                sh.unsafe_deinit_pointee()
                var a = self._shared_alloc.unsafe_ptr().unsafe_take_pointee()
                dealloc(a^)
        forget_deinit(self._shared_alloc^)


# ===-----------------------------------------------------------------------===#
# Shared ReadinessAdapter
# ===-----------------------------------------------------------------------===#


def _default_noop_wake(ctx: MutOpaquePointer[MutUntrackedOrigin]):
    pass


struct ReadinessAdapter(Deinitable, not Movable):
    """Shared readiness-to-completion adapter for `KqueueProactor` and `EpollProactor`.
    """

    var fd_table: FdTable
    var file_mpsc: VyukovMpscQueue
    var _dummy_park: Atomic[UInt8]
    var file_pool: BlockingFilePool
    var _canceled_ops: IntrusiveOpQueue

    # Core-local BufLease pool emulation (256 x 4096 B)
    var _pool_mem: Allocation[UInt8]
    var _free_bids: Array[UInt16, READINESS_BUF_COUNT]
    var _free_top: Int
    var active_leases: Array[UInt16, READINESS_BUF_COUNT]
    var allocated_slabs: Int
    var freed_slabs: Int

    # Telemetry counters
    var inline_read_completions: Int
    var inline_write_completions: Int
    var inline_accept_completions: Int

    def __init__(out self, file_pool_threads: Int = FILE_POOL_DEFAULT_THREADS):
        self.fd_table = FdTable()
        self.file_mpsc = VyukovMpscQueue()
        self._dummy_park = Atomic[UInt8](0)
        var init_doorbell = DoorbellHandle(
            MutPointer[Atomic[UInt8], MutUntrackedOrigin](
                unsafe_from_address=8
            ),
            _default_noop_wake,
            MutOpaquePointer[MutUntrackedOrigin](unsafe_from_address=8),
        )
        var init_waker = ShardWaker(
            MutPointer[VyukovMpscQueue, MutUntrackedOrigin](
                unsafe_from_address=8
            ),
            init_doorbell^,
        )
        self.file_pool = BlockingFilePool(init_waker, file_pool_threads)
        self._canceled_ops = IntrusiveOpQueue()

        self._pool_mem = alloc(Layout[UInt8](length=READINESS_POOL_BYTES))
        self._free_bids = Array[UInt16, READINESS_BUF_COUNT](fill=0)
        for i in range(READINESS_BUF_COUNT):
            self._free_bids[i] = UInt16(READINESS_BUF_COUNT - 1 - i)
        self._free_top = READINESS_BUF_COUNT
        self.active_leases = Array[UInt16, READINESS_BUF_COUNT](fill=0)
        self.allocated_slabs = 0
        self.freed_slabs = 0

        self.inline_read_completions = 0
        self.inline_write_completions = 0
        self.inline_accept_completions = 0

    def __deinit__(deinit self):
        dealloc(self._pool_mem^)

    def set_file_doorbell(mut self, doorbell: DoorbellHandle):
        """Binds `BlockingFilePool` wakes to `self.file_mpsc` + `doorbell`."""
        var mpsc_ptr = Pointer(to=self.file_mpsc).unsafe_origin_cast[
            MutUntrackedOrigin
        ]()
        self.file_pool.set_waker(ShardWaker(mpsc_ptr, doorbell.copy()))

    def bind_default_doorbell(mut self, doorbell: DoorbellHandle):
        """Alias for `set_file_doorbell`."""
        self.set_file_doorbell(doorbell)

    @inline(.always)
    def has_pending_file_completions(self) -> Bool:
        if not self.file_pool.is_started():
            return False
        return self.file_mpsc.has_pending_nonblocking()

    @inline(.always)
    def has_pending_canceled(self) -> Bool:
        return not self._canceled_ops.is_empty()

    @inline(.always)
    def buf_ptr(self, bid: UInt16) -> MutPointer[UInt8, MutUntrackedOrigin]:
        var b = Int(bid) % READINESS_BUF_COUNT
        return (
            self._pool_mem.unsafe_ptr()
            .unsafe_offset(b * READINESS_BUF_SIZE)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUntrackedOrigin]()
        )

    @inline(.always)
    def _alloc_bid(mut self) -> Optional[UInt16]:
        if self._free_top <= 0:
            return None
        self._free_top -= 1
        return self._free_bids[self._free_top]

    @inline(.always)
    def _release_bid_to_free_stack(mut self, bid: UInt16):
        if self._free_top < READINESS_BUF_COUNT:
            self._free_bids[self._free_top] = bid
            self._free_top += 1

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        """Decrements `active_leases[bid]` and returns buffer when count hits 0.
        """
        var b = Int(bid) % READINESS_BUF_COUNT
        if self.active_leases[b] > 0:
            self.active_leases[b] -= 1
            if self.active_leases[b] == 0:
                self._release_bid_to_free_stack(UInt16(b))
                self.freed_slabs += 1

    def take_lease_from_cqe(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) -> Optional[BufLease]:
        """Materializes a `BufLease` from a `recv_buffered` CQE result & flags.
        """
        if res <= 0 or (flags & IORING_CQE_F_BUFFER) == 0:
            return None
        var bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
        return BufLease(bgid, bid, self.buf_ptr(bid), Int(res), flags)

    def take_lease_or_raise(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) raises IoError -> BufLease:
        """Materializes a `BufLease` or raises `IoError` on EOF/error."""
        if res < 0:
            raise IoError(res)
        if res == 0 or (flags & IORING_CQE_F_BUFFER) == 0:
            raise IoError.EOF
        var bid = UInt16((flags >> IORING_CQE_BUFFER_SHIFT) & 0xFFFF)
        return BufLease(bgid, bid, self.buf_ptr(bid), Int(res), flags)

    @inline(.always)
    def active_lease_total(self) -> Int:
        var total = 0
        for i in range(READINESS_BUF_COUNT):
            total += Int(self.active_leases[i])
        return total

    @inline(.always)
    def verify_zero_leaks(self) -> Bool:
        return (
            self.allocated_slabs == self.freed_slabs
            and self.active_lease_total() == 0
        )

    @inline(.always)
    def _configure_accepted_fd(mut self, client_fd: Int32):
        _ = set_nonblocking(client_fd)
        _ = set_nosigpipe(client_fd, True)
        _ = set_tcp_nodelay(client_fd, True)
        _ = self.fd_table.ensure_slot(client_fd, is_listener=False)

    # ===-------------------------------------------------------------------===#
    # Opportunistic Inline Fast-Path Submissions
    # ===-------------------------------------------------------------------===#

    def submit_accept_multi(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.ACCEPT
        op[].state = OpStateCode.SUBMITTED
        if listen_fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(listen_fd, is_listener=True)
        if slot[].read_ready and not slot[].has_read_waiter():
            while True:
                var cfd = accept(listen_fd, None, None)
                if cfd >= 0:
                    self.inline_accept_completions += 1
                    self._configure_accepted_fd(Int32(cfd))
                    # Re-fetch slot after ensure_slot on cfd (table may resize).
                    var lslot = self.fd_table.ensure_slot(
                        listen_fd, is_listener=True
                    )
                    lslot[].read_ready = True
                    run_or_defer(worker, op, Int32(cfd), 0)
                    return ReadinessArmMask.NONE.bits
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    slot[].read_ready = False
                    break
                slot[].read_ready = False
                run_or_defer(worker, op, err.code, 0)
                return ReadinessArmMask.NONE.bits

        slot[].push_read_waiter(PendingIo(op, None, 0, 0, OpKind.ACCEPT))
        if not slot[].read_armed:
            slot[].read_armed = True
            return ReadinessArmMask.ARM_READ.bits
        return ReadinessArmMask.NONE.bits

    def submit_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.RECV
        op[].state = OpStateCode.SUBMITTED
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if slot[].read_ready and not slot[].has_read_waiter():
            while True:
                var n = recv(fd, buf.unsafe_bitcast[NoneType](), length, 0)
                if n > 0:
                    self.inline_read_completions += 1
                    if n < length:
                        if not slot[].peer_eof:
                            slot[].read_ready = False
                            slot[].read_avail_hint = -1
                    elif length > 0 and slot[].read_avail_hint >= 0:
                        var rem = Int64(slot[].read_avail_hint) - Int64(n)
                        if rem <= 0:
                            if not slot[].peer_eof:
                                slot[].read_ready = False
                            slot[].read_avail_hint = -1
                        else:
                            slot[].read_avail_hint = Int32(rem)
                    run_or_defer(worker, op, Int32(n), 0)
                    return ReadinessArmMask.NONE.bits
                if n == 0:
                    self.inline_read_completions += 1
                    if length > 0:
                        slot[].peer_eof = True
                    elif not slot[].peer_eof:
                        slot[].read_ready = False
                    slot[].read_avail_hint = -1
                    run_or_defer(worker, op, Int32(0), 0)
                    return ReadinessArmMask.NONE.bits
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    slot[].read_ready = False
                    slot[].read_avail_hint = -1
                    break
                slot[].read_ready = False
                slot[].read_avail_hint = -1
                run_or_defer(worker, op, err.code, 0)
                return ReadinessArmMask.NONE.bits

        slot[].push_read_waiter(
            PendingIo(
                op,
                buf.unsafe_bitcast[NoneType](),
                length,
                0,
                OpKind.RECV,
            )
        )
        if not slot[].read_armed:
            slot[].read_armed = True
            return ReadinessArmMask.ARM_READ.bits
        return ReadinessArmMask.NONE.bits

    def submit_recv_buffered(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.RECV_BUFFERED
        op[].state = OpStateCode.SUBMITTED
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if slot[].read_ready and not slot[].has_read_waiter():
            var bid_opt = self._alloc_bid()
            guard case .some(bid) = bid_opt else:
                run_or_defer(worker, op, IoError.NO_BUFS.code, 0)
                return ReadinessArmMask.NONE.bits
            var dst = self.buf_ptr(bid)
            while True:
                var n = recv(
                    fd,
                    dst.unsafe_bitcast[NoneType](),
                    READINESS_BUF_SIZE,
                    0,
                )
                if n > 0:
                    self.inline_read_completions += 1
                    if n < READINESS_BUF_SIZE:
                        if not slot[].peer_eof:
                            slot[].read_ready = False
                            slot[].read_avail_hint = -1
                    elif slot[].read_avail_hint >= 0:
                        var rem = Int64(slot[].read_avail_hint) - Int64(n)
                        if rem <= 0:
                            if not slot[].peer_eof:
                                slot[].read_ready = False
                            slot[].read_avail_hint = -1
                        else:
                            slot[].read_avail_hint = Int32(rem)
                    var b = Int(bid) % READINESS_BUF_COUNT
                    self.active_leases[b] += 1
                    self.allocated_slabs += 1
                    var cqe_flags = IORING_CQE_F_BUFFER | (
                        UInt32(bid) << IORING_CQE_BUFFER_SHIFT
                    )
                    run_or_defer(worker, op, Int32(n), cqe_flags)
                    return ReadinessArmMask.NONE.bits
                if n == 0:
                    self._release_bid_to_free_stack(bid)
                    slot[].peer_eof = True
                    slot[].read_avail_hint = -1
                    run_or_defer(worker, op, 0, 0)
                    return ReadinessArmMask.NONE.bits
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                self._release_bid_to_free_stack(bid)
                if err.is_would_block():
                    slot[].read_ready = False
                    slot[].read_avail_hint = -1
                    break
                slot[].read_ready = False
                slot[].read_avail_hint = -1
                run_or_defer(worker, op, err.code, 0)
                return ReadinessArmMask.NONE.bits

        slot[].push_read_waiter(
            PendingIo(op, None, 0, bgid, OpKind.RECV_BUFFERED)
        )
        if not slot[].read_armed:
            slot[].read_armed = True
            return ReadinessArmMask.ARM_READ.bits
        return ReadinessArmMask.NONE.bits

    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.SEND
        op[].state = OpStateCode.SUBMITTED
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if length <= 0:
            run_or_defer(worker, op, 0, 0)
            return ReadinessArmMask.NONE.bits

        if (
            slot[].write_ready
            and not slot[].has_write_waiter()
            and not slot[].connect_pending
        ):
            while True:
                var n = send(
                    fd, buf.unsafe_bitcast[NoneType](), length, _SEND_FLAGS
                )
                if n >= 0:
                    self.inline_write_completions += 1
                    if n < length:
                        slot[].write_ready = False
                    run_or_defer(worker, op, Int32(n), 0)
                    return ReadinessArmMask.NONE.bits
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                if err.is_would_block():
                    slot[].write_ready = False
                    break
                slot[].write_ready = False
                run_or_defer(worker, op, err.code, 0)
                return ReadinessArmMask.NONE.bits

        slot[].push_write_waiter(
            PendingIo(
                op,
                buf.unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUntrackedOrigin](),
                length,
                0,
                OpKind.SEND,
            )
        )
        if not slot[].write_armed:
            slot[].write_armed = True
            return ReadinessArmMask.ARM_WRITE.bits
        return ReadinessArmMask.NONE.bits

    def submit_connect(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        addr_ptr: ImmOpaquePointer[ImmUntrackedOrigin],
        addr_len: UInt32,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.CONNECT
        op[].state = OpStateCode.SUBMITTED
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        _ = set_nonblocking(fd)
        _ = set_nosigpipe(fd, True)
        _ = set_tcp_nodelay(fd, True)
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)

        var rc = connect(fd, addr_ptr, c_uint(addr_len))
        if rc == 0:
            slot[].write_ready = True
            slot[].connect_pending = False
            run_or_defer(worker, op, 0, 0)
            return ReadinessArmMask.NONE.bits

        var err = IoError.from_errno(errno_val())
        if (
            err == IoError.INPROGRESS
            or err.is_would_block()
            or err == IoError.ALREADY
        ):
            slot[].write_ready = False
            slot[].connect_pending = True
            slot[].push_write_waiter(PendingIo(op, None, 0, 0, OpKind.CONNECT))
            if not slot[].write_armed:
                slot[].write_armed = True
                return ReadinessArmMask.ARM_WRITE.bits
            return ReadinessArmMask.NONE.bits

        run_or_defer(worker, op, err.code, 0)
        return ReadinessArmMask.NONE.bits

    def submit_file_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_read(op, fd, buf, length, offset, worker)

    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_write(op, fd, buf, length, offset, worker)

    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_fsync(op, fd, full_sync, worker)

    def submit_close(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin],
        fd: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.CLOSE
        op[].state = OpStateCode.SUBMITTED
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return
        # Cancel any parked waiters on this fd before closing.
        if case .some(slot) = self.fd_table.get_slot(fd):
            while slot[].has_read_waiter():
                var w = slot[].pop_read_waiter()
                if case .some(wop) = w.op:
                    wop[].res = IoError.CANCELED.code
                    wop[].flags = 0
                    self._canceled_ops.push_back(wop)
            while slot[].has_write_waiter():
                var w = slot[].pop_write_waiter()
                if case .some(wop) = w.op:
                    wop[].res = IoError.CANCELED.code
                    wop[].flags = 0
                    self._canceled_ops.push_back(wop)
        self.fd_table.reset_fd(fd)
        var rc = close(fd)
        var res_code = (
            Int32(0) if rc == 0 else IoError.from_errno(errno_val()).code
        )
        run_or_defer(worker, op, res_code, 0)

    def submit_cancel(
        mut self, target_op: MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]
    ):
        if (
            target_op[].state == OpStateCode.DONE
            or target_op[].state == OpStateCode.INIT
        ):
            return
        _ = self.fd_table.cancel_op(target_op, self._canceled_ops)

    # ===-------------------------------------------------------------------===#
    # Completion Harvesting & Readiness Event Dispatch
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def drain_canceled_and_file_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        var has_canceled = not self._canceled_ops.is_empty()
        var has_file_pool = self.file_pool.is_started()
        if not has_canceled and not has_file_pool:
            return 0
        var dispatched = 0
        if has_canceled:
            while dispatched < max_events:
                if case .some(op) = self._canceled_ops.pop_front():
                    run_or_defer(worker, op, op[].res, op[].flags)
                    dispatched += 1
                else:
                    break

        if has_file_pool:
            while dispatched < max_events:
                var res = self.file_mpsc.try_pop()
                if res.is_item():
                    var node_ptr = res.take_item()
                    var op = IntrusiveOpHeader.from_mpsc_node_ptr(node_ptr)
                    op[].next = None
                    run_or_defer(worker, op, op[].res, op[].flags)
                    dispatched += 1
                else:
                    break

        return dispatched

    def on_fd_event(
        mut self,
        fd: Int32,
        can_read: Bool,
        can_write: Bool,
        has_error: Bool,
        mut worker: WorkerHandle,
        read_avail_hint: Int64 = -1,
        has_eof: Bool = False,
    ) -> Int:
        """Processes a readiness notification for `fd`, draining parked waiters.
        """
        var slot_opt = self.fd_table.get_slot(fd)
        guard case .some(init_slot) = slot_opt else:
            return 0

        var init_gen = init_slot[].gen
        var dispatched = 0

        if can_read or has_error:
            init_slot[].read_ready = True
            if has_eof:
                init_slot[].peer_eof = True
            if not has_error and not has_eof and not init_slot[].is_listener:
                if read_avail_hint > Int64(Int32.max):
                    init_slot[].read_avail_hint = Int32.max
                elif read_avail_hint >= 0:
                    init_slot[].read_avail_hint = Int32(read_avail_hint)
                else:
                    init_slot[].read_avail_hint = -1
            else:
                init_slot[].read_avail_hint = -1
            var slot = init_slot
            var first_read_iter = True
            while True:
                if not first_read_iter:
                    var cur_opt = self.fd_table.get_slot(fd)
                    guard case .some(cur_slot) = cur_opt else:
                        break
                    if cur_slot[].gen != init_gen:
                        break
                    slot = cur_slot
                first_read_iter = False
                if not slot[].read_ready or not slot[].has_read_waiter():
                    break
                var item = slot[].pop_read_waiter()
                guard case .some(op) = item.op else:
                    continue

                if item.op_kind == OpKind.RECV:
                    if case .some(mbuf) = item.buf:
                        var keep_reading = True
                        while True:
                            var n = recv(fd, mbuf, item.length, 0)
                            if n > 0:
                                if n < item.length:
                                    if not slot[].peer_eof:
                                        slot[].read_ready = False
                                        slot[].read_avail_hint = -1
                                        keep_reading = False
                                elif (
                                    item.length > 0
                                    and slot[].read_avail_hint >= 0
                                ):
                                    var rem = Int64(
                                        slot[].read_avail_hint
                                    ) - Int64(n)
                                    if rem <= 0:
                                        if not slot[].peer_eof:
                                            slot[].read_ready = False
                                            keep_reading = False
                                        slot[].read_avail_hint = -1
                                    else:
                                        slot[].read_avail_hint = Int32(rem)
                                run_or_defer(worker, op, Int32(n), 0)
                                dispatched += 1
                                break
                            if n == 0:
                                if item.length > 0:
                                    slot[].peer_eof = True
                                elif not slot[].peer_eof:
                                    slot[].read_ready = False
                                    keep_reading = False
                                slot[].read_avail_hint = -1
                                run_or_defer(worker, op, Int32(0), 0)
                                dispatched += 1
                                break
                            var err = IoError.from_errno(errno_val())
                            if err == IoError.INTR:
                                continue
                            if err.is_would_block():
                                slot[].read_ready = False
                                slot[].read_avail_hint = -1
                                slot[].push_read_waiter_front(item^)
                                keep_reading = False
                                break
                            slot[].read_ready = False
                            slot[].read_avail_hint = -1
                            keep_reading = False
                            run_or_defer(worker, op, err.code, 0)
                            dispatched += 1
                            break
                        if not keep_reading:
                            break
                    else:
                        run_or_defer(worker, op, IoError.INVAL.code, 0)
                        dispatched += 1
                elif item.op_kind == OpKind.RECV_BUFFERED:
                    var bid_opt = self._alloc_bid()
                    guard case .some(bid) = bid_opt else:
                        run_or_defer(worker, op, IoError.NO_BUFS.code, 0)
                        dispatched += 1
                        continue
                    var dst = self.buf_ptr(bid)
                    var keep_reading = True
                    while True:
                        var n = recv(
                            fd,
                            dst.unsafe_bitcast[NoneType](),
                            READINESS_BUF_SIZE,
                            0,
                        )
                        if n > 0:
                            if n < READINESS_BUF_SIZE:
                                if not slot[].peer_eof:
                                    slot[].read_ready = False
                                    slot[].read_avail_hint = -1
                                    keep_reading = False
                            elif slot[].read_avail_hint >= 0:
                                var rem = Int64(slot[].read_avail_hint) - Int64(
                                    n
                                )
                                if rem <= 0:
                                    if not slot[].peer_eof:
                                        slot[].read_ready = False
                                        keep_reading = False
                                    slot[].read_avail_hint = -1
                                else:
                                    slot[].read_avail_hint = Int32(rem)
                            var b = Int(bid) % READINESS_BUF_COUNT
                            self.active_leases[b] += 1
                            self.allocated_slabs += 1
                            var cqe_flags = IORING_CQE_F_BUFFER | (
                                UInt32(bid) << IORING_CQE_BUFFER_SHIFT
                            )
                            run_or_defer(worker, op, Int32(n), cqe_flags)
                            dispatched += 1
                            break
                        if n == 0:
                            self._release_bid_to_free_stack(bid)
                            slot[].peer_eof = True
                            slot[].read_avail_hint = -1
                            run_or_defer(worker, op, 0, 0)
                            dispatched += 1
                            break
                        var err = IoError.from_errno(errno_val())
                        if err == IoError.INTR:
                            continue
                        self._release_bid_to_free_stack(bid)
                        if err.is_would_block():
                            slot[].read_ready = False
                            slot[].read_avail_hint = -1
                            slot[].push_read_waiter_front(item^)
                            keep_reading = False
                            break
                        slot[].read_ready = False
                        slot[].read_avail_hint = -1
                        keep_reading = False
                        run_or_defer(worker, op, err.code, 0)
                        dispatched += 1
                        break
                    if not keep_reading:
                        break
                elif item.op_kind == OpKind.ACCEPT:
                    var keep_accepting = True
                    while True:
                        var cfd = accept(fd, None, None)
                        if cfd >= 0:
                            self._configure_accepted_fd(Int32(cfd))
                            if case .some(lslot) = self.fd_table.get_slot(fd):
                                if lslot[].gen == init_gen:
                                    lslot[].read_ready = True
                            run_or_defer(worker, op, Int32(cfd), 0)
                            dispatched += 1
                            break
                        var err = IoError.from_errno(errno_val())
                        if err == IoError.INTR:
                            continue
                        if err.is_would_block():
                            slot[].read_ready = False
                            slot[].push_read_waiter_front(item^)
                            keep_accepting = False
                            break
                        slot[].read_ready = False
                        keep_accepting = False
                        run_or_defer(worker, op, err.code, 0)
                        dispatched += 1
                        break
                    if not keep_accepting:
                        break

        if can_write or has_error:
            if case .some(slot) = self.fd_table.get_slot(fd):
                if slot[].gen != init_gen:
                    return dispatched
                if (
                    slot[].connect_pending
                    and slot[].has_write_waiter()
                    and slot[].write_waiter.op_kind == OpKind.CONNECT
                ):
                    var item = slot[].pop_write_waiter()
                    slot[].connect_pending = False
                    var so_err: c_int = 0
                    var so_len = c_uint(size_of[c_int]())
                    var rc = getsockopt(
                        fd,
                        SOL_SOCKET,
                        SO_ERROR,
                        Pointer(to=so_err).unsafe_bitcast[NoneType](),
                        Pointer(to=so_len),
                    )
                    var connect_ok = rc == 0 and so_err == 0
                    var ecode = Int32(0)
                    if not connect_ok:
                        ecode = (
                            IoError.from_errno(Int32(so_err)).code if rc
                            == 0 else IoError.from_errno(errno_val()).code
                        )
                        slot[].read_ready = False
                        slot[].write_ready = False
                    else:
                        slot[].write_ready = True
                    if case .some(op) = item.op:
                        run_or_defer(worker, op, ecode, 0)
                        dispatched += 1
                    if not connect_ok:
                        # Drain any write/read waiters queued behind the failed
                        # non-blocking connect so they fail with `ecode` instead
                        # of hanging forever on an edge-triggered socket.
                        while True:
                            var fslot_opt = self.fd_table.get_slot(fd)
                            guard case .some(fslot) = fslot_opt else:
                                break
                            if fslot[].gen != init_gen:
                                break
                            if fslot[].has_write_waiter():
                                var witem = fslot[].pop_write_waiter()
                                if case .some(wop) = witem.op:
                                    run_or_defer(worker, wop, ecode, 0)
                                    dispatched += 1
                                continue
                            if fslot[].has_read_waiter():
                                var ritem = fslot[].pop_read_waiter()
                                if case .some(rop) = ritem.op:
                                    run_or_defer(worker, rop, ecode, 0)
                                    dispatched += 1
                                continue
                            break
                else:
                    slot[].connect_pending = False
                    slot[].write_ready = True

            while True:
                var cur_opt = self.fd_table.get_slot(fd)
                guard case .some(slot) = cur_opt else:
                    break
                if slot[].gen != init_gen:
                    break
                if not slot[].write_ready or not slot[].has_write_waiter():
                    break
                var item = slot[].pop_write_waiter()
                guard case .some(op) = item.op else:
                    continue
                if case .some(ibuf) = item.buf:
                    var keep_writing = True
                    while True:
                        var n = send(
                            fd,
                            ibuf.unsafe_mut_cast[False](),
                            item.length,
                            _SEND_FLAGS,
                        )
                        if n >= 0:
                            if n < item.length:
                                slot[].write_ready = False
                                keep_writing = False
                            run_or_defer(worker, op, Int32(n), 0)
                            dispatched += 1
                            break
                        var err = IoError.from_errno(errno_val())
                        if err == IoError.INTR:
                            continue
                        if err.is_would_block():
                            slot[].write_ready = False
                            slot[].push_write_waiter_front(item^)
                            keep_writing = False
                            break
                        slot[].write_ready = False
                        keep_writing = False
                        run_or_defer(worker, op, err.code, 0)
                        dispatched += 1
                        break
                    if not keep_writing:
                        break
                else:
                    run_or_defer(worker, op, IoError.INVAL.code, 0)
                    dispatched += 1

        return dispatched
