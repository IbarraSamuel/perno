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
from std.ffi import (
    CStringSpan,
    c_char,
    c_int,
    c_long,
    c_size_t,
    c_ssize_t,
    c_uint,
    external_call,
)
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
from perno.proactor.traits import (
    BlockingWorkFn,
    ProactorFileStat,
    ProactorStatBuf,
)
from perno.sync.mpsc import VyukovMpscNode, VyukovMpscQueue
from perno.sys.linux_uring import (
    AT_FDCWD_LINUX,
    AT_SYMLINK_NOFOLLOW_LINUX,
    IORING_CQE_BUFFER_SHIFT,
    IORING_CQE_F_BUFFER,
)
from perno.sys.posix import (
    errno_val,
    fstat as posix_fstat,
    ftruncate as posix_ftruncate,
    stat_t,
)
from perno.sys.socket import (
    AT_REMOVEDIR,
    MSG_NOSIGNAL,
    POLLIN,
    POLLOUT,
    SO_ERROR,
    SOCK_CLOEXEC_LINUX,
    SOCK_NONBLOCK_LINUX,
    SOL_SOCKET,
    accept,
    accept4,
    close,
    connect,
    f_fullfsync,
    fsync,
    getsockopt,
    iovec,
    msghdr,
    openat_cstr,
    pread,
    pwrite,
    readv,
    recv,
    recvmsg,
    send,
    sendmsg,
    set_nonblocking,
    set_nosigpipe,
    set_tcp_nodelay,
    unlinkat_cstr,
    writev,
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
comptime FILE_POOL_MAX_OVERFLOW_CAP: Int = 4096

comptime _SEND_FLAGS: c_int = (
    c_int(0) if CompilationTarget.is_macos() else MSG_NOSIGNAL
)

# Internal `PendingIo.op_kind` discriminants for POSIX pipe `read`/`write`
# and vectored `readv`/`writev` (preserves 32-byte `IntrusiveOpHeader` and
# 128-byte `FdSlot` layout).
comptime _PIPE_READ_OP: UInt8 = 17
comptime _PIPE_WRITE_OP: UInt8 = 18
comptime _READV_OP: UInt8 = 19
comptime _WRITEV_OP: UInt8 = 20
comptime _POLL_READ_OP: UInt8 = 21
comptime _POLL_WRITE_OP: UInt8 = 22


@fieldwise_init
struct _ReadyPollFd(Defaultable, TrivialRegisterPassable):
    var fd: c_int
    var events: Int16
    var revents: Int16

    def __init__(out self):
        self.fd = 0
        self.events = 0
        self.revents = 0


@inline(.always)
def _poll_fd_now(fd: c_int, events: Int16) -> Int32:
    """Non-blocking `poll(&pfd, 1, 0)` readiness probe; returns >0 ready, 0 not ready, <0 -errno.
    """
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var pfd = _ReadyPollFd(fd, events, Int16(0))
        while True:
            var ptr = Pointer(to=pfd).unsafe_bitcast[NoneType]()
            var rc: c_int
            comptime if CompilationTarget.is_macos():
                rc = external_call["poll", c_int](ptr, c_uint(1), c_int(0))
            else:
                rc = external_call["poll", c_int](ptr, c_size_t(1), c_int(0))
            _ = pfd
            if rc >= 0:
                return Int32(rc)
            var err = IoError.from_errno(errno_val())
            if err == IoError.INTR:
                continue
            return err.code
    else:
        return Int32(0)


@inline(.always)
def _iov_total_bytes(iov: ImmPointer[iovec, _], iovcnt: Int) -> Int:
    var total = 0
    for i in range(iovcnt):
        total += Int(iov[unsafe_offset=i].iov_len)
    return total


@inline(.always)
def _posix_pipe_read(fd: c_int, buf: MutOpaquePointer[_], length: Int) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["read", c_ssize_t](fd, buf, c_size_t(length)))
    else:
        return -1


@inline(.always)
def _posix_pipe_write(fd: c_int, buf: ImmOpaquePointer[_], length: Int) -> Int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["write", c_ssize_t](fd, buf, c_size_t(length)))
    else:
        return -1


@inline(.always)
def _is_transient_accept_err(err: IoError) -> Bool:
    """Returns `True` for transient `accept()` errors where kernel backlog may still hold peers.
    """
    return (
        err == IoError.CONNABORTED
        or err == IoError.CONNRESET
        or err == IoError.MFILE
        or err == IoError.NFILE
        or err == IoError.NO_BUFS
        or err == IoError.NOMEM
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


struct PendingIo(Copyable, Defaultable, Movable):
    """Parked readiness-backed I/O operation waiting on `EAGAIN`/`EINPROGRESS`.
    """

    var op: Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]]
    var buf: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var length: Int
    var bgid: UInt16
    var op_kind: UInt8

    def __init__(out self):
        self.op = None
        self.buf = None
        self.length = 0
        self.bgid = 0
        self.op_kind = OpKind.NOP.raw_value()

    @inline(.always)
    def __init__(
        out self,
        op: Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]],
        buf: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
        length: Int,
        bgid: UInt16,
        op_kind: UInt8,
    ):
        self.op = op
        self.buf = buf
        self.length = length
        self.bgid = bgid
        self.op_kind = op_kind

    @inline(.always)
    def __init__(
        out self,
        op: Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]],
        buf: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
        length: Int,
        bgid: UInt16,
        op_kind: OpKind,
    ):
        self.op = op
        self.buf = buf
        self.length = length
        self.bgid = bgid
        self.op_kind = op_kind.raw_value()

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
        target_op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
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
                if popped.op_kind == OpKind.CONNECT.raw_value():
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
                    if kind == OpKind.CONNECT.raw_value():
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
    var _fd_to_active_idx: List[Int32]
    var _active_fds: List[Int32]

    def __init__(out self, initial_capacity: Int = 256):
        self._slots = List[FdSlot](capacity=initial_capacity)
        self._fd_to_active_idx = List[Int32](capacity=initial_capacity)
        for _ in range(initial_capacity):
            self._slots.append(FdSlot())
            self._fd_to_active_idx.append(Int32(-1))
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
            self._fd_to_active_idx.append(Int32(-1))

    @inline(.always)
    def ensure_slot(
        mut self, fd: Int32, is_listener: Bool = False
    ) -> MutPointer[FdSlot, MutUnsafeUntrackedOrigin]:
        var idx = Int(fd)
        if idx >= len(self._slots):
            self._grow_to(idx + 1)
        var ptr = (
            self._slots.unsafe_ptr()
            .unsafe_offset(idx)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        if not ptr[].active:
            ptr[].activate(is_listener)
            self._fd_to_active_idx.unsafe_ptr().unsafe_offset(idx)[] = Int32(
                len(self._active_fds)
            )
            self._active_fds.append(fd)
        elif is_listener:
            ptr[].is_listener = True
        return ptr

    @inline(.always)
    def get_slot(
        mut self, fd: Int32
    ) -> Optional[MutPointer[FdSlot, MutUnsafeUntrackedOrigin]]:
        var idx = Int(fd)
        if UInt(idx) >= UInt(len(self._slots)):
            return None
        var ptr = (
            self._slots.unsafe_ptr()
            .unsafe_offset(idx)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        if not ptr[].active:
            return None
        return ptr

    @inline(.always)
    def is_active(self, fd: Int32) -> Bool:
        var idx = Int(fd)
        if UInt(idx) >= UInt(len(self._slots)):
            return False
        return self._slots.unsafe_ptr().unsafe_offset(idx)[].active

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
            var idx_map = self._fd_to_active_idx.unsafe_ptr()
            var pos = Int(idx_map.unsafe_offset(idx)[])
            idx_map.unsafe_offset(idx)[] = Int32(-1)
            var active_len = len(self._active_fds)
            if pos >= 0 and pos < active_len:
                var last = active_len - 1
                if pos != last:
                    var moved_fd = self._active_fds[last]
                    self._active_fds[pos] = moved_fd
                    var moved_idx = Int(moved_fd)
                    if moved_idx >= 0 and moved_idx < len(
                        self._fd_to_active_idx
                    ):
                        idx_map.unsafe_offset(moved_idx)[] = Int32(pos)
                _ = self._active_fds.pop()

    def cancel_op(
        mut self,
        target_op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut canceled_ops: IntrusiveOpQueue,
    ) -> Bool:
        # O(1) direct lookup via IntrusiveOpHeader.user_tag (stores fd at submit time)
        var hint_fd = Int(Int32(target_op[].user_tag))
        if hint_fd >= 0 and hint_fd < len(self._slots):
            var hint_ptr = self._slots.unsafe_ptr().unsafe_offset(hint_fd)
            if hint_ptr[].active:
                if hint_ptr[].cancel_op(target_op, canceled_ops):
                    return True
        # Cold fallback for synthetic/manual waiters without user_tag set
        for i in range(len(self._active_fds)):
            var idx = Int(self._active_fds[i])
            if idx != hint_fd and idx >= 0 and idx < len(self._slots):
                var ptr = self._slots.unsafe_ptr().unsafe_offset(idx)
                if ptr[].active:
                    if ptr[].cancel_op(target_op, canceled_ops):
                        return True
        return False


# ===-----------------------------------------------------------------------===#
# Guarded POSIX pthread mutex/condvar helpers for `BlockingFilePool`
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _pt_mutex_init(m: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        return external_call["pthread_mutex_init", c_int](m, null_attr)
    else:
        return -1


@inline(.always)
def _pt_mutex_destroy(m: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_destroy", c_int](m)
    else:
        return 0


@inline(.always)
def _pt_mutex_lock(m: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_lock", c_int](m)
    else:
        return -1


@inline(.always)
def _pt_mutex_unlock(m: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_mutex_unlock", c_int](m)
    else:
        return -1


@inline(.always)
def _pt_cond_init(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        return external_call["pthread_cond_init", c_int](c, null_attr)
    else:
        return -1


@inline(.always)
def _pt_cond_destroy(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_destroy", c_int](c)
    else:
        return 0


@inline(.always)
def _pt_cond_wait(
    c: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    m: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_wait", c_int](c, m)
    else:
        return -1


@inline(.always)
def _pt_cond_signal(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_cond_signal", c_int](c)
    else:
        return -1


@inline(.always)
def _pt_cond_broadcast(c: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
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
    comptime BLOCKING_FN: UInt8 = 4
    comptime OPENAT: UInt8 = 5
    comptime STATX: UInt8 = 6
    comptime MKDIRAT: UInt8 = 7
    comptime UNLINKAT: UInt8 = 8
    comptime RENAMEAT: UInt8 = 9
    comptime FTRUNCATE: UInt8 = 10
    comptime OPENAT_DIRFD: UInt8 = 11
    comptime FSTAT: UInt8 = 12
    comptime UNLINKAT_DIRFD: UInt8 = 13


comptime _POOL_NR_NEWFSTATAT: c_long = (
    c_long(262) if CompilationTarget.is_x86() else c_long(79)
)


@inline(.always)
def _cstr_open(
    path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    flags: c_int,
    mode: c_int,
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["open", c_int, num_fixed_args=2](
            CStringSpan(unsafe_from_ptr=path_cstr.unsafe_bitcast[c_char]()),
            flags,
            mode,
        )
    else:
        return -1


@inline(.always)
def _cstr_stat(
    path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    follow_symlinks: Bool,
    buf: MutPointer[stat_t, MutUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos():
        var cpath = CStringSpan(
            unsafe_from_ptr=path_cstr.unsafe_bitcast[c_char]()
        )
        if follow_symlinks:
            return external_call["stat", c_int](cpath, buf)
        return external_call["lstat", c_int](cpath, buf)
    elif CompilationTarget.is_linux():
        var at_flags = c_long(0) if follow_symlinks else c_long(
            AT_SYMLINK_NOFOLLOW_LINUX
        )
        return external_call["syscall", c_int, num_fixed_args=1](
            _POOL_NR_NEWFSTATAT,
            c_long(AT_FDCWD_LINUX),
            CStringSpan(unsafe_from_ptr=path_cstr.unsafe_bitcast[c_char]()),
            buf,
            at_flags,
        )
    else:
        return -1


@inline(.always)
def _cstr_mkdir(
    path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin], mode: c_int
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["mkdir", c_int](
            CStringSpan(unsafe_from_ptr=path_cstr.unsafe_bitcast[c_char]()),
            Int(mode),
        )
    else:
        return -1


@inline(.always)
def _cstr_unlink(
    path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin], is_dir: Bool
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var cpath = CStringSpan(
            unsafe_from_ptr=path_cstr.unsafe_bitcast[c_char]()
        )
        if is_dir:
            return external_call["rmdir", c_int](cpath)
        return external_call["unlink", c_int](cpath)
    else:
        return -1


@inline(.always)
def _cstr_rename(
    src_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
    dst_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
) -> c_int:
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["rename", c_int](
            CStringSpan(unsafe_from_ptr=src_cstr.unsafe_bitcast[c_char]()),
            CStringSpan(unsafe_from_ptr=dst_cstr.unsafe_bitcast[c_char]()),
        )
    else:
        return -1


@fieldwise_init
struct _FileJob(Copyable, Defaultable, Movable):
    var kind: UInt8
    var op: Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]]
    var fd: Int32
    var mut_buf: Optional[MutPointer[UInt8, MutUnsafeUntrackedOrigin]]
    var imm_buf: Optional[ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]]
    var imm_buf2: Optional[ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]]
    var length: Int
    var offset: Int64
    var flags: Int32
    var mode: Int32
    var full_sync: Bool
    var work_fn: Optional[BlockingWorkFn]
    var work_ctx: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var stat_buf: Optional[
        MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin]
    ]

    def __init__(out self):
        self.kind = _FileJobKind.NONE
        self.op = None
        self.fd = -1
        self.mut_buf = None
        self.imm_buf = None
        self.imm_buf2 = None
        self.length = 0
        self.offset = 0
        self.flags = 0
        self.mode = 0
        self.full_sync = False
        self.work_fn = None
        self.work_ctx = None
        self.stat_buf = None

    def __init__(
        out self,
        kind: UInt8,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        mut_buf: Optional[MutPointer[UInt8, MutUnsafeUntrackedOrigin]],
        imm_buf: Optional[ImmPointer[UInt8, ImmUnsafeUntrackedOrigin]],
        length: Int,
        offset: Int64,
        full_sync: Bool,
    ):
        self.kind = kind
        self.op = op
        self.fd = fd
        self.mut_buf = mut_buf
        self.imm_buf = imm_buf
        self.imm_buf2 = None
        self.length = length
        self.offset = offset
        self.flags = 0
        self.mode = 0
        self.full_sync = full_sync
        self.work_fn = None
        self.work_ctx = None
        self.stat_buf = None


struct _BlockingPoolShared(not Movable):
    """Heap-pinned shared queue + mutex/condvar + `ShardWaker` for `BlockingFilePool`.
    """

    var _mutex: Array[UInt64, 8]
    var _cond: Array[UInt64, 8]
    var _queue: Array[_FileJob, FILE_POOL_QUEUE_CAP]
    var _head: Int
    var _tail: Int
    var _count: Int
    var _ov_buf: List[_FileJob]
    var _ov_head: Int
    var _ov_tail: Int
    var _ov_count: Int
    var _ov_cap: Int
    var _max_overflow_cap: Int
    var _stop: Bool
    var _sync_init: Bool
    var _waker: ShardWaker

    def __init__(
        out self,
        waker: ShardWaker,
        max_overflow_cap: Int = FILE_POOL_MAX_OVERFLOW_CAP,
    ):
        self._mutex = Array[UInt64, 8](fill=0)
        self._cond = Array[UInt64, 8](fill=0)
        self._queue = Array[_FileJob, FILE_POOL_QUEUE_CAP](fill=_FileJob())
        self._head = 0
        self._tail = 0
        self._count = 0
        self._ov_buf = List[_FileJob]()
        self._ov_head = 0
        self._ov_tail = 0
        self._ov_count = 0
        self._ov_cap = 0
        var cap_bound = (
            max_overflow_cap if max_overflow_cap
            >= 0 else FILE_POOL_MAX_OVERFLOW_CAP
        )
        self._max_overflow_cap = cap_bound
        self._stop = False
        self._sync_init = False
        self._waker = waker.copy()

    @inline(.always)
    def mutex_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self._mutex.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def cond_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self._cond.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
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
        return self._count > 0 or self._ov_count > 0

    @inline(.never)
    def _grow_overflow_ring(mut self) -> Bool:
        if self._ov_count >= self._max_overflow_cap:
            return False
        var new_cap = self._ov_cap * 2 if self._ov_cap > 0 else 256
        if new_cap > self._max_overflow_cap:
            new_cap = self._max_overflow_cap
        var new_buf = List[_FileJob](capacity=new_cap)
        for i in range(self._ov_count):
            var src_idx = (self._ov_head + i) % self._ov_cap
            new_buf.append(self._ov_buf[src_idx].copy())
        while len(new_buf) < new_cap:
            new_buf.append(_FileJob())
        self._ov_buf = new_buf^
        self._ov_head = 0
        self._ov_tail = self._ov_count % new_cap
        self._ov_cap = new_cap
        return True

    def push_job(mut self, var job: _FileJob) -> Bool:
        if self._ov_count == 0 and self._count < FILE_POOL_QUEUE_CAP:
            self._queue[self._tail] = job^
            self._tail = (self._tail + 1) % FILE_POOL_QUEUE_CAP
            self._count += 1
            return True
        if self._ov_count >= self._max_overflow_cap:
            return False
        if self._ov_count >= self._ov_cap:
            if not self._grow_overflow_ring():
                return False
        self._ov_buf[self._ov_tail] = job^
        self._ov_tail = (self._ov_tail + 1) % self._ov_cap
        self._ov_count += 1
        return True

    def pop_job(mut self) -> _FileJob:
        if self._count > 0:
            var job = self._queue[self._head].copy()
            self._head = (self._head + 1) % FILE_POOL_QUEUE_CAP
            self._count -= 1
            return job^
        var ov = self._ov_buf[self._ov_head].copy()
        self._ov_head = (self._ov_head + 1) % self._ov_cap
        self._ov_count -= 1
        return ov^


def _blocking_file_worker_entry(
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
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
        elif job.kind == _FileJobKind.BLOCKING_FN:
            if case .some(fn_ptr) = job.work_fn:
                if case .some(ctx_ptr) = job.work_ctx:
                    res_code = fn_ptr(ctx_ptr)
                else:
                    res_code = IoError.INVAL.code
            else:
                res_code = IoError.INVAL.code
        elif job.kind == _FileJobKind.OPENAT:
            if case .some(path_cstr) = job.imm_buf:
                while True:
                    var raw_fd = _cstr_open(
                        path_cstr, c_int(job.flags), c_int(job.mode)
                    )
                    if raw_fd >= 0:
                        res_code = Int32(raw_fd)
                        break
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.INTR:
                        continue
                    res_code = err.code
                    break
            else:
                res_code = IoError.INVAL.code
        elif job.kind == _FileJobKind.STATX:
            if case .some(path_cstr) = job.imm_buf:
                if case .some(sbuf) = job.stat_buf:
                    var st = stat_t()
                    var st_ptr = Pointer(to=st).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                    var follow = job.flags != 0
                    while True:
                        var rc = _cstr_stat(path_cstr, follow, st_ptr)
                        if rc == 0:
                            sbuf[].norm = ProactorFileStat(
                                st.st_mode(),
                                st.st_size(),
                                st.st_ino(),
                                st.st_mtime_sec(),
                                st.st_mtime_nsec(),
                            )
                            sbuf[].has_norm = True
                            res_code = 0
                            break
                        var err = IoError.from_errno(errno_val())
                        if err == IoError.INTR:
                            continue
                        res_code = err.code
                        break
                    _ = st
                else:
                    res_code = IoError.INVAL.code
            else:
                res_code = IoError.INVAL.code
        elif job.kind == _FileJobKind.MKDIRAT:
            if case .some(path_cstr) = job.imm_buf:
                while True:
                    var rc = _cstr_mkdir(path_cstr, c_int(job.mode))
                    if rc == 0:
                        res_code = 0
                        break
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.INTR:
                        continue
                    res_code = err.code
                    break
            else:
                res_code = IoError.INVAL.code
        elif job.kind == _FileJobKind.UNLINKAT:
            if case .some(path_cstr) = job.imm_buf:
                var is_dir = job.flags != 0
                while True:
                    var rc = _cstr_unlink(path_cstr, is_dir)
                    if rc == 0:
                        res_code = 0
                        break
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.INTR:
                        continue
                    res_code = err.code
                    break
            else:
                res_code = IoError.INVAL.code
        elif job.kind == _FileJobKind.UNLINKAT_DIRFD:
            if case .some(path_cstr) = job.imm_buf:
                var uflags = AT_REMOVEDIR if job.flags != 0 else c_int(0)
                while True:
                    var rc = unlinkat_cstr(c_int(job.fd), path_cstr, uflags)
                    if rc == 0:
                        res_code = 0
                        break
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.INTR:
                        continue
                    res_code = err.code
                    break
            else:
                res_code = IoError.INVAL.code
        elif job.kind == _FileJobKind.RENAMEAT:
            if case .some(src_cstr) = job.imm_buf:
                if case .some(dst_cstr) = job.imm_buf2:
                    while True:
                        var rc = _cstr_rename(src_cstr, dst_cstr)
                        if rc == 0:
                            res_code = 0
                            break
                        var err = IoError.from_errno(errno_val())
                        if err == IoError.INTR:
                            continue
                        res_code = err.code
                        break
                else:
                    res_code = IoError.INVAL.code
            else:
                res_code = IoError.INVAL.code
        elif job.kind == _FileJobKind.FTRUNCATE:
            while True:
                var rc = posix_ftruncate(c_int(job.fd), job.offset)
                if rc == 0:
                    res_code = 0
                    break
                var err = IoError.from_errno(errno_val())
                if err == IoError.INTR:
                    continue
                res_code = err.code
                break
        elif job.kind == _FileJobKind.OPENAT_DIRFD:
            if case .some(path_cstr) = job.imm_buf:
                while True:
                    var raw_fd = openat_cstr(
                        c_int(job.fd),
                        path_cstr,
                        c_int(job.flags),
                        c_int(job.mode),
                    )
                    if raw_fd >= 0:
                        res_code = Int32(raw_fd)
                        break
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.INTR:
                        continue
                    res_code = err.code
                    break
            else:
                res_code = IoError.INVAL.code
        elif job.kind == _FileJobKind.FSTAT:
            if case .some(sbuf) = job.stat_buf:
                var st = stat_t()
                while True:
                    var rc = posix_fstat(c_int(job.fd), Pointer(to=st))
                    if rc == 0:
                        sbuf[].norm = ProactorFileStat(
                            st.st_mode(),
                            st.st_size(),
                            st.st_ino(),
                            st.st_mtime_sec(),
                            st.st_mtime_nsec(),
                        )
                        sbuf[].has_norm = True
                        res_code = 0
                        break
                    var err = IoError.from_errno(errno_val())
                    if err == IoError.INTR:
                        continue
                    res_code = err.code
                    break
                _ = st
            else:
                res_code = IoError.INVAL.code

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
    var _shared: Optional[
        MutPointer[_BlockingPoolShared, MutUnsafeUntrackedOrigin]
    ]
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
                MutUnsafeUntrackedOrigin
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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        if not self._ensure_started():
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)
            return
        if case .some(sh) = self._shared:
            _ = _pt_mutex_lock(sh[].mutex_ptr())
            var pushed = sh[].push_job(job^)
            if pushed:
                _ = _pt_cond_signal(sh[].cond_ptr())
            _ = _pt_mutex_unlock(sh[].mutex_ptr())
            if not pushed:
                run_or_defer(worker, op, IoError.AGAIN.code, 0)

    def submit_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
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

    def submit_blocking(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        var job = _FileJob()
        job.kind = _FileJobKind.BLOCKING_FN
        job.op = op
        job.work_fn = work_fn
        job.work_ctx = ctx
        self._submit_job(job^, op, worker)

    def submit_openat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        var job = _FileJob()
        job.kind = _FileJobKind.OPENAT
        job.op = op
        job.imm_buf = path_cstr
        job.flags = flags
        job.mode = mode
        self._submit_job(job^, op, worker)

    def submit_statx(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        follow_symlinks: Bool,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        var job = _FileJob()
        job.kind = _FileJobKind.STATX
        job.op = op
        job.imm_buf = path_cstr
        job.flags = Int32(1) if follow_symlinks else Int32(0)
        job.stat_buf = stat_buf
        self._submit_job(job^, op, worker)

    def submit_mkdirat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        var job = _FileJob()
        job.kind = _FileJobKind.MKDIRAT
        job.op = op
        job.imm_buf = path_cstr
        job.mode = mode
        self._submit_job(job^, op, worker)

    def submit_unlinkat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        var job = _FileJob()
        job.kind = _FileJobKind.UNLINKAT
        job.op = op
        job.imm_buf = path_cstr
        job.flags = Int32(1) if is_dir else Int32(0)
        self._submit_job(job^, op, worker)

    def submit_unlinkat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        var job = _FileJob()
        job.kind = _FileJobKind.UNLINKAT_DIRFD
        job.op = op
        job.fd = dirfd
        job.imm_buf = path_cstr
        job.flags = Int32(1) if is_dir else Int32(0)
        self._submit_job(job^, op, worker)

    def submit_renameat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        src_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        dst_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        var job = _FileJob()
        job.kind = _FileJobKind.RENAMEAT
        job.op = op
        job.imm_buf = src_cstr
        job.imm_buf2 = dst_cstr
        self._submit_job(job^, op, worker)

    def submit_ftruncate(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        size: Int64,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        var job = _FileJob()
        job.kind = _FileJobKind.FTRUNCATE
        job.op = op
        job.fd = fd
        job.offset = size
        self._submit_job(job^, op, worker)

    def submit_openat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        var job = _FileJob()
        job.kind = _FileJobKind.OPENAT_DIRFD
        job.op = op
        job.fd = dirfd
        job.imm_buf = path_cstr
        job.flags = flags
        job.mode = mode
        self._submit_job(job^, op, worker)

    def submit_fstat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.TASK
        op[].state = OpStateCode.SUBMITTED
        var job = _FileJob()
        job.kind = _FileJobKind.FSTAT
        job.op = op
        job.fd = fd
        job.stat_buf = stat_buf
        self._submit_job(job^, op, worker)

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


def _default_noop_wake(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    pass


struct ReadinessAdapter(Deinitable, not Movable):
    """Shared readiness-to-completion adapter for `KqueueProactor` and `EpollProactor`.
    """

    var fd_table: FdTable
    var file_mpsc: VyukovMpscQueue
    var _dummy_park: Atomic[UInt8]
    var file_pool: BlockingFilePool
    var _canceled_ops: IntrusiveOpQueue

    # Core-local BufLease pool emulation (configurable via ProactorConfig)
    var _buf_count: Int
    var _buf_size: Int
    var _pool_mem: Allocation[UInt8]
    var _free_bids_mem: Allocation[UInt16]
    var _free_bids_ptr: MutPointer[UInt16, MutUnsafeUntrackedOrigin]
    var _free_top: Int
    var _active_leases_mem: Allocation[UInt16]
    var _active_leases_ptr: MutPointer[UInt16, MutUnsafeUntrackedOrigin]
    var allocated_slabs: Int
    var freed_slabs: Int

    # Low-water read backpressure (`13.7`): FDs whose buffered-recv waiters are
    # parked because the lease pool is exhausted. They are resumed from
    # `drain_canceled_and_file_completions` once `recycle_buf` frees buffers.
    var _starved_fds: List[Int32]
    var buf_starved_events: Int
    var buf_starved_resumes: Int

    # Telemetry counters
    var inline_read_completions: Int
    var inline_write_completions: Int
    var inline_accept_completions: Int

    def __init__(
        out self,
        file_pool_threads: Int = FILE_POOL_DEFAULT_THREADS,
        buf_count: Int = READINESS_BUF_COUNT,
        buf_size: Int = READINESS_BUF_SIZE,
    ):
        self.fd_table = FdTable()
        self.file_mpsc = VyukovMpscQueue()
        self._dummy_park = Atomic[UInt8](0)
        var init_doorbell = DoorbellHandle(
            MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin](
                unsafe_from_address=8
            ),
            _default_noop_wake,
            MutOpaquePointer[MutUnsafeUntrackedOrigin](unsafe_from_address=8),
        )
        var init_waker = ShardWaker(
            MutPointer[VyukovMpscQueue, MutUnsafeUntrackedOrigin](
                unsafe_from_address=8
            ),
            init_doorbell^,
        )
        self.file_pool = BlockingFilePool(init_waker, file_pool_threads)
        self._canceled_ops = IntrusiveOpQueue()

        var cnt = buf_count if buf_count > 0 else READINESS_BUF_COUNT
        if cnt > 65535:
            cnt = 65535
        var bsz = buf_size if buf_size > 0 else READINESS_BUF_SIZE
        self._buf_count = cnt
        self._buf_size = bsz
        self._pool_mem = alloc(Layout[UInt8](length=cnt * bsz))
        self._free_bids_mem = alloc(Layout[UInt16](length=cnt))
        self._free_bids_ptr = (
            self._free_bids_mem.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        self._active_leases_mem = alloc(Layout[UInt16](length=cnt))
        self._active_leases_ptr = (
            self._active_leases_mem.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
        )
        for i in range(cnt):
            self._free_bids_ptr.unsafe_offset(i)[] = UInt16(cnt - 1 - i)
            self._active_leases_ptr.unsafe_offset(i)[] = UInt16(0)
        self._free_top = cnt
        self.allocated_slabs = 0
        self.freed_slabs = 0
        self._starved_fds = List[Int32]()
        self.buf_starved_events = 0
        self.buf_starved_resumes = 0

        self.inline_read_completions = 0
        self.inline_write_completions = 0
        self.inline_accept_completions = 0

    def __deinit__(deinit self):
        dealloc(self._active_leases_mem^)
        dealloc(self._free_bids_mem^)
        dealloc(self._pool_mem^)

    @inline(.always)
    def buf_count(self) -> Int:
        return self._buf_count

    @inline(.always)
    def buf_size(self) -> Int:
        return self._buf_size

    @inline(.always)
    def _bid_index(self, bid: UInt16) -> Int:
        var b = Int(bid)
        if b >= self._buf_count:
            b = b % self._buf_count
        return b

    def set_file_doorbell(mut self, doorbell: DoorbellHandle):
        """Binds `BlockingFilePool` wakes to `self.file_mpsc` + `doorbell`."""
        var mpsc_ptr = Pointer(to=self.file_mpsc).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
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
        return (
            not self._canceled_ops.is_empty() or self._has_resumable_starved()
        )

    @inline(.always)
    def _has_resumable_starved(self) -> Bool:
        return len(self._starved_fds) > 0 and self._free_top > 0

    @inline(.always)
    def starved_fd_count(self) -> Int:
        """Number of FDs whose buffered-recv waiters await a free lease (`13.7`).
        """
        return len(self._starved_fds)

    @inline(.always)
    def free_buf_count(self) -> Int:
        return self._free_top

    @inline(.never)
    def _mark_starved(mut self, fd: Int32):
        """Records `fd` as buffer-starved (deduplicated, cold path)."""
        self.buf_starved_events += 1
        for i in range(len(self._starved_fds)):
            if self._starved_fds[i] == fd:
                return
        self._starved_fds.append(fd)

    @inline(.never)
    def _forget_starved(mut self, fd: Int32):
        var n = len(self._starved_fds)
        for i in range(n):
            if self._starved_fds[i] == fd:
                self._starved_fds[i] = self._starved_fds[n - 1]
                _ = self._starved_fds.pop()
                return

    @inline(.never)
    def _resume_starved(mut self, mut worker: WorkerHandle) -> Int:
        """Re-drives parked buffered-recv waiters on starved FDs (FIFO)."""
        var pending = self._starved_fds^
        self._starved_fds = List[Int32]()
        var dispatched = 0
        for i in range(len(pending)):
            var fd = pending[i]
            if self._free_top <= 0:
                # Still exhausted: keep the remaining FDs parked.
                self._mark_starved_no_count(fd)
                continue
            self.buf_starved_resumes += 1
            dispatched += self.on_fd_event(fd, True, False, False, worker)
        return dispatched

    @inline(.never)
    def _mark_starved_no_count(mut self, fd: Int32):
        for i in range(len(self._starved_fds)):
            if self._starved_fds[i] == fd:
                return
        self._starved_fds.append(fd)

    @inline(.always)
    def buf_ptr(
        self, bid: UInt16
    ) -> MutPointer[UInt8, MutUnsafeUntrackedOrigin]:
        var b = self._bid_index(bid)
        return (
            self._pool_mem.unsafe_ptr()
            .unsafe_offset(b * self._buf_size)
            .unsafe_mut_cast[True]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def _alloc_bid(mut self) -> Optional[UInt16]:
        if self._free_top <= 0:
            return None
        self._free_top -= 1
        return self._free_bids_ptr.unsafe_offset(self._free_top)[]

    @inline(.always)
    def _release_bid_to_free_stack(mut self, bid: UInt16):
        if self._free_top < self._buf_count:
            self._free_bids_ptr.unsafe_offset(self._free_top)[] = bid
            self._free_top += 1

    @inline(.always)
    def retain_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32) -> Bool:
        """Increments `active_leases[bid]` if currently leased (`> 0`)."""
        var b = self._bid_index(bid)
        var ap = self._active_leases_ptr.unsafe_offset(b)
        if ap[] == 0 or ap[] == UInt16.max:
            return False
        ap[] += 1
        return True

    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        """Decrements `active_leases[bid]` and returns buffer when count hits 0.
        """
        var b = self._bid_index(bid)
        var ap = self._active_leases_ptr.unsafe_offset(b)
        if ap[] > 0:
            ap[] -= 1
            if ap[] == 0:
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
        for i in range(self._buf_count):
            total += Int(self._active_leases_ptr.unsafe_offset(i)[])
        return total

    @inline(.always)
    def verify_zero_leaks(self) -> Bool:
        return (
            self.allocated_slabs == self.freed_slabs
            and self.active_lease_total() == 0
        )

    @inline(.always)
    def _configure_accepted_fd(mut self, client_fd: Int32):
        comptime if CompilationTarget.is_linux():
            # `accept4(SOCK_NONBLOCK | SOCK_CLOEXEC)` already sets non-blocking & cloexec atomically.
            _ = set_tcp_nodelay(client_fd, True)
        else:
            _ = set_nonblocking(client_fd)
            _ = set_nosigpipe(client_fd, True)
            _ = set_tcp_nodelay(client_fd, True)
        # Clear any stale readiness/armed state if the kernel recycled an FD
        # whose prior owner closed it directly via `__deinit__` (`sys_close`).
        self.fd_table.reset_fd(client_fd)
        _ = self.fd_table.ensure_slot(client_fd, is_listener=False)

    # ===-------------------------------------------------------------------===#
    # Opportunistic Inline Fast-Path Submissions
    # ===-------------------------------------------------------------------===#

    def submit_accept_multi(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.ACCEPT
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(listen_fd)
        if listen_fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(listen_fd, is_listener=True)
        if (
            slot[].read_ready
            and not slot[].has_read_waiter()
            and not slot[].connect_pending
        ):
            while True:
                var cfd: c_int
                comptime if CompilationTarget.is_linux():
                    cfd = accept4(
                        listen_fd,
                        None,
                        None,
                        SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX,
                    )
                else:
                    cfd = accept(listen_fd, None, None)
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
                # Preserve read_ready=True on transient accept errors (EMFILE/ENFILE/ECONNABORTED)
                # so edge-triggered listeners never stall with connections still in kernel backlog.
                if not _is_transient_accept_err(err):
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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.RECV
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if (
            slot[].read_ready
            and not slot[].has_read_waiter()
            and not slot[].connect_pending
        ):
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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.RECV_BUFFERED
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if (
            slot[].read_ready
            and not slot[].has_read_waiter()
            and not slot[].connect_pending
        ):
            var bid_opt = self._alloc_bid()
            if case .some(bid) = bid_opt:
                var dst = self.buf_ptr(bid)
                var bsz = self._buf_size
                while True:
                    var n = recv(
                        fd,
                        dst.unsafe_bitcast[NoneType](),
                        bsz,
                        0,
                    )
                    if n > 0:
                        self.inline_read_completions += 1
                        if n < bsz:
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
                        var b = self._bid_index(bid)
                        self._active_leases_ptr.unsafe_offset(b)[] += 1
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
            else:
                # Lease pool exhausted (`13.7` low-water backpressure): park the
                # waiter instead of failing healthy peers with `NO_BUFS`; it is
                # resumed once `recycle_buf` returns a buffer.
                self._mark_starved(fd)

        slot[].push_read_waiter(
            PendingIo(op, None, 0, bgid, OpKind.RECV_BUFFERED)
        )
        if not slot[].read_armed:
            slot[].read_armed = True
            return ReadinessArmMask.ARM_READ.bits
        return ReadinessArmMask.NONE.bits

    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.SEND
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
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
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                length,
                0,
                OpKind.SEND,
            )
        )
        if not slot[].write_armed:
            slot[].write_armed = True
            return ReadinessArmMask.ARM_WRITE.bits
        return ReadinessArmMask.NONE.bits

    def submit_recv_from(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.RECV_FROM
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if (
            slot[].read_ready
            and not slot[].has_read_waiter()
            and not slot[].connect_pending
        ):
            while True:
                var n = recvmsg(fd, msg, 0)
                if n >= 0:
                    self.inline_read_completions += 1
                    # Datagram sockets may hold additional packets on one ET edge:
                    # keep read_ready=True until an actual EAGAIN is observed.
                    slot[].read_avail_hint = -1
                    run_or_defer(worker, op, Int32(n), 0)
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
                msg.unsafe_bitcast[NoneType](),
                0,
                0,
                OpKind.RECV_FROM,
            )
        )
        if not slot[].read_armed:
            slot[].read_armed = True
            return ReadinessArmMask.ARM_READ.bits
        return ReadinessArmMask.NONE.bits

    def submit_send_to(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.SEND_TO
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if (
            slot[].write_ready
            and not slot[].has_write_waiter()
            and not slot[].connect_pending
        ):
            while True:
                var n = sendmsg(fd, msg, _SEND_FLAGS)
                if n >= 0:
                    self.inline_write_completions += 1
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
                msg.unsafe_bitcast[NoneType](),
                0,
                0,
                OpKind.SEND_TO,
            )
        )
        if not slot[].write_armed:
            slot[].write_armed = True
            return ReadinessArmMask.ARM_WRITE.bits
        return ReadinessArmMask.NONE.bits

    def submit_pipe_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.RECV
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if (
            slot[].read_ready
            and not slot[].has_read_waiter()
            and not slot[].connect_pending
        ):
            while True:
                var n = _posix_pipe_read(
                    fd, buf.unsafe_bitcast[NoneType](), length
                )
                if n > 0:
                    self.inline_read_completions += 1
                    if n < length and not slot[].peer_eof:
                        slot[].read_ready = False
                        slot[].read_avail_hint = -1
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
                _PIPE_READ_OP,
            )
        )
        if not slot[].read_armed:
            slot[].read_armed = True
            return ReadinessArmMask.ARM_READ.bits
        return ReadinessArmMask.NONE.bits

    def submit_pipe_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.SEND
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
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
                var n = _posix_pipe_write(
                    fd, buf.unsafe_bitcast[NoneType](), length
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
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                length,
                0,
                _PIPE_WRITE_OP,
            )
        )
        if not slot[].write_armed:
            slot[].write_armed = True
            return ReadinessArmMask.ARM_WRITE.bits
        return ReadinessArmMask.NONE.bits

    def submit_readv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.RECV
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        if iovcnt < 0:
            run_or_defer(worker, op, IoError.INVAL.code, 0)
            return ReadinessArmMask.NONE.bits
        var total_bytes = _iov_total_bytes(iov.as_imm(), iovcnt)
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if iovcnt == 0 or total_bytes == 0:
            run_or_defer(worker, op, 0, 0)
            return ReadinessArmMask.NONE.bits
        if (
            slot[].read_ready
            and not slot[].has_read_waiter()
            and not slot[].connect_pending
        ):
            while True:
                var n = readv(fd, iov, c_int(iovcnt))
                if n > 0:
                    self.inline_read_completions += 1
                    if n < total_bytes:
                        if not slot[].peer_eof:
                            slot[].read_ready = False
                            slot[].read_avail_hint = -1
                    elif total_bytes > 0 and slot[].read_avail_hint >= 0:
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
                    if total_bytes > 0:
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
                iov.unsafe_bitcast[NoneType](),
                iovcnt,
                0,
                _READV_OP,
            )
        )
        if not slot[].read_armed:
            slot[].read_armed = True
            return ReadinessArmMask.ARM_READ.bits
        return ReadinessArmMask.NONE.bits

    def submit_writev(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.SEND
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        if iovcnt < 0:
            run_or_defer(worker, op, IoError.INVAL.code, 0)
            return ReadinessArmMask.NONE.bits
        var total_bytes = _iov_total_bytes(iov, iovcnt)
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if iovcnt == 0 or total_bytes == 0:
            run_or_defer(worker, op, 0, 0)
            return ReadinessArmMask.NONE.bits
        if (
            slot[].write_ready
            and not slot[].has_write_waiter()
            and not slot[].connect_pending
        ):
            while True:
                var n = writev(fd, iov, c_int(iovcnt))
                if n >= 0:
                    self.inline_write_completions += 1
                    if n < total_bytes:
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
                iov.unsafe_mut_cast[True]()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
                iovcnt,
                0,
                _WRITEV_OP,
            )
        )
        if not slot[].write_armed:
            slot[].write_armed = True
            return ReadinessArmMask.ARM_WRITE.bits
        return ReadinessArmMask.NONE.bits

    def submit_connect(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        addr_len: UInt32,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.CONNECT
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var slot: MutPointer[FdSlot, MutUnsafeUntrackedOrigin]
        if case .some(existing) = self.fd_table.get_slot(fd):
            if (
                existing[].read_armed
                or existing[].write_armed
                or existing[].peer_eof
                or existing[].connect_pending
            ):
                # Stale slot from a recycled FD closed outside `submit_close`
                # (e.g. `OwnedReadHalf.__deinit__` / `OwnedWriteHalf.__deinit__`).
                self.fd_table.reset_fd(fd)
                _ = set_nonblocking(fd)
                _ = set_nosigpipe(fd, True)
                _ = set_tcp_nodelay(fd, True)
                slot = self.fd_table.ensure_slot(fd, is_listener=False)
            else:
                # Already configured by caller/configure_stream_socket: skip redundant setup syscalls.
                slot = existing
        else:
            _ = set_nonblocking(fd)
            _ = set_nosigpipe(fd, True)
            _ = set_tcp_nodelay(fd, True)
            slot = self.fd_table.ensure_slot(fd, is_listener=False)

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
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_read(op, fd, buf, length, offset, worker)

    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_write(op, fd, buf, length, offset, worker)

    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_fsync(op, fd, full_sync, worker)

    def submit_blocking(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_blocking(op, work_fn, ctx, worker)

    def submit_openat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_openat(op, path_cstr, flags, mode, worker)

    def submit_statx(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        follow_symlinks: Bool,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_statx(
            op, path_cstr, follow_symlinks, stat_buf, worker
        )

    def submit_mkdirat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_mkdirat(op, path_cstr, mode, worker)

    def submit_unlinkat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_unlinkat(op, path_cstr, is_dir, worker)

    def submit_unlinkat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_unlinkat_dirfd(
            op, dirfd, path_cstr, is_dir, worker
        )

    def submit_renameat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        src_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        dst_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_renameat(op, src_cstr, dst_cstr, worker)

    def submit_ftruncate(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        size: Int64,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_ftruncate(op, fd, size, worker)

    def submit_openat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_openat_dirfd(
            op, dirfd, path_cstr, flags, mode, worker
        )

    def submit_fstat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self.file_pool.submit_fstat(op, fd, stat_buf, worker)

    def submit_poll_fd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        events: Int16,
        mut worker: WorkerHandle,
    ) -> UInt8:
        op[].op_kind = OpKind.POLL
        op[].state = OpStateCode.SUBMITTED
        op[].user_tag = UInt32(fd)
        if fd < 0:
            run_or_defer(worker, op, IoError.BADF.code, 0)
            return ReadinessArmMask.NONE.bits
        var want_read = (events & POLLIN) != 0
        var want_write = (events & POLLOUT) != 0
        if not want_read and not want_write:
            run_or_defer(worker, op, IoError.INVAL.code, 0)
            return ReadinessArmMask.NONE.bits
        var probe = _poll_fd_now(c_int(fd), events)
        if probe > 0:
            run_or_defer(worker, op, Int32(0), 0)
            return ReadinessArmMask.NONE.bits
        if probe < 0:
            run_or_defer(worker, op, probe, 0)
            return ReadinessArmMask.NONE.bits
        var slot = self.fd_table.ensure_slot(fd, is_listener=False)
        if want_read:
            slot[].read_ready = False
            slot[].push_read_waiter(PendingIo(op, None, 0, 0, _POLL_READ_OP))
            if not slot[].read_armed:
                slot[].read_armed = True
                return ReadinessArmMask.ARM_READ.bits
            return ReadinessArmMask.NONE.bits
        slot[].write_ready = False
        slot[].push_write_waiter(PendingIo(op, None, 0, 0, _POLL_WRITE_OP))
        if not slot[].write_armed:
            slot[].write_armed = True
            return ReadinessArmMask.ARM_WRITE.bits
        return ReadinessArmMask.NONE.bits

    def submit_close(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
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
        if len(self._starved_fds) > 0:
            self._forget_starved(fd)
        self.fd_table.reset_fd(fd)
        var rc = close(fd)
        var res_code = (
            Int32(0) if rc == 0 else IoError.from_errno(errno_val()).code
        )
        run_or_defer(worker, op, res_code, 0)

    def submit_cancel(
        mut self,
        target_op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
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
        var has_starved = self._has_resumable_starved()
        if not has_canceled and not has_file_pool and not has_starved:
            return 0
        var dispatched = 0
        if has_starved:
            dispatched += self._resume_starved(worker)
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
        guard case .some(var init_slot) = slot_opt else:
            return 0

        var init_gen = init_slot[].gen
        var dispatched = 0

        # Resolve pending non-blocking connect BEFORE dispatching any queued
        # read waiters: calling `recv()` on a failed-connect socket consumes
        # and clears kernel `SO_ERROR`, which would cause `getsockopt(SO_ERROR)`
        # to misreport `IoError.OK` instead of `ECONNREFUSED` when `EVFILT_READ`
        # (with `EV_EOF`) or `EPOLLERR|EPOLLIN` arrives before `EVFILT_WRITE`.
        if init_slot[].connect_pending:
            if not (can_write or has_error or has_eof):
                return 0
            if (
                init_slot[].has_write_waiter()
                and init_slot[].write_waiter.op_kind
                == OpKind.CONNECT.raw_value()
            ):
                var item = init_slot[].pop_write_waiter()
                init_slot[].connect_pending = False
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
                    init_slot[].read_ready = False
                    init_slot[].write_ready = False
                else:
                    init_slot[].write_ready = True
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
                    return dispatched
                var post_conn_opt = self.fd_table.get_slot(fd)
                guard case .some(post_slot) = post_conn_opt else:
                    return dispatched
                if post_slot[].gen != init_gen:
                    return dispatched
                init_slot = post_slot
            else:
                init_slot[].connect_pending = False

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

                if item.op_kind == OpKind.RECV.raw_value():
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
                elif item.op_kind == OpKind.RECV_BUFFERED.raw_value():
                    var bid_opt = self._alloc_bid()
                    guard case .some(bid) = bid_opt else:
                        # Lease pool exhausted: keep the waiter parked at the
                        # front (low-water backpressure, `13.7`) and resume it
                        # once `recycle_buf` frees a buffer.
                        slot[].push_read_waiter_front(item^)
                        self._mark_starved(fd)
                        break
                    var dst = self.buf_ptr(bid)
                    var bsz = self._buf_size
                    var keep_reading = True
                    while True:
                        var n = recv(
                            fd,
                            dst.unsafe_bitcast[NoneType](),
                            bsz,
                            0,
                        )
                        if n > 0:
                            if n < bsz:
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
                            var b = self._bid_index(bid)
                            self._active_leases_ptr.unsafe_offset(b)[] += 1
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
                elif item.op_kind == OpKind.ACCEPT.raw_value():
                    var keep_accepting = True
                    while True:
                        var cfd: c_int
                        comptime if CompilationTarget.is_linux():
                            cfd = accept4(
                                fd,
                                None,
                                None,
                                SOCK_NONBLOCK_LINUX | SOCK_CLOEXEC_LINUX,
                            )
                        else:
                            cfd = accept(fd, None, None)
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
                        # Preserve read_ready=True on transient accept errors (EMFILE/ENFILE/ECONNABORTED)
                        # while yielding out of this drain batch to avoid a 100% CPU loop.
                        if not _is_transient_accept_err(err):
                            slot[].read_ready = False
                        keep_accepting = False
                        run_or_defer(worker, op, err.code, 0)
                        dispatched += 1
                        break
                    if not keep_accepting:
                        break
                elif item.op_kind == OpKind.RECV_FROM.raw_value():
                    if case .some(mbuf) = item.buf:
                        var msg_ptr = mbuf.unsafe_bitcast[msghdr]()
                        var keep_reading = True
                        while True:
                            var n = recvmsg(fd, msg_ptr, 0)
                            if n >= 0:
                                slot[].read_avail_hint = -1
                                run_or_defer(worker, op, Int32(n), 0)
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
                elif item.op_kind == _PIPE_READ_OP:
                    if case .some(mbuf) = item.buf:
                        var keep_reading = True
                        while True:
                            var n = _posix_pipe_read(fd, mbuf, item.length)
                            if n > 0:
                                if n < item.length and not slot[].peer_eof:
                                    slot[].read_ready = False
                                    slot[].read_avail_hint = -1
                                    keep_reading = False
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
                elif item.op_kind == _READV_OP:
                    if case .some(mbuf) = item.buf:
                        var iov_ptr = mbuf.unsafe_bitcast[iovec]()
                        var total_bytes = _iov_total_bytes(
                            iov_ptr.as_imm(), item.length
                        )
                        var keep_reading = True
                        while True:
                            var n = readv(fd, iov_ptr, c_int(item.length))
                            if n > 0:
                                if n < total_bytes:
                                    if not slot[].peer_eof:
                                        slot[].read_ready = False
                                        slot[].read_avail_hint = -1
                                        keep_reading = False
                                elif (
                                    total_bytes > 0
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
                                if total_bytes > 0:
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
                elif item.op_kind == _POLL_READ_OP:
                    run_or_defer(worker, op, Int32(0), 0)
                    dispatched += 1

        if can_write or has_error:
            if case .some(slot) = self.fd_table.get_slot(fd):
                if slot[].gen != init_gen:
                    return dispatched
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
                if item.op_kind == _POLL_WRITE_OP:
                    run_or_defer(worker, op, Int32(0), 0)
                    dispatched += 1
                    continue
                if case .some(ibuf) = item.buf:
                    if item.op_kind == OpKind.SEND.raw_value():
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
                    elif item.op_kind == OpKind.SEND_TO.raw_value():
                        var msg_ptr = ibuf.unsafe_bitcast[msghdr]()
                        var keep_writing = True
                        while True:
                            var n = sendmsg(fd, msg_ptr, _SEND_FLAGS)
                            if n >= 0:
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
                    elif item.op_kind == _PIPE_WRITE_OP:
                        var keep_writing = True
                        while True:
                            var n = _posix_pipe_write(
                                fd,
                                ibuf.unsafe_mut_cast[False](),
                                item.length,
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
                    elif item.op_kind == _WRITEV_OP:
                        var iov_ptr = ibuf.unsafe_bitcast[iovec]().as_imm()
                        var total_bytes = _iov_total_bytes(iov_ptr, item.length)
                        var keep_writing = True
                        while True:
                            var n = writev(fd, iov_ptr, c_int(item.length))
                            if n >= 0:
                                if n < total_bytes:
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
                else:
                    run_or_defer(worker, op, IoError.INVAL.code, 0)
                    dispatched += 1

        return dispatched
