"""Darwin `KqueueProactor` implementing `Proactor` over `kevent64` + `ReadinessAdapter`.

Key properties:
  - Uses naturally-aligned `kevent64_s` (48 B, align 8)
  - Batches `changelist[256]` + `eventlist[256]` into a single `kevent64()` syscall
  - Persistent `EV_CLEAR` edge-triggered filters armed lazily on `EAGAIN`
  - Ready writes execute inline via `ReadinessAdapter` (`0` `kevent64` write arms!)
  - Ignores `SIGPIPE` + configures `SO_NOSIGPIPE` & `TCP_NODELAY`
  - Uses `EVFILT_USER` (`NOTE_TRIGGER`) for `DoorbellHandle` / `BlockingFilePool` wakes
  - Guards Darwin-only syscalls behind `comptime if CompilationTarget.is_macos()`
"""

from std.atomic import Atomic, fence
from std.collections import Array
from std.ffi import c_int, c_uint, external_call
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
    Pointer,
)
from std.sys import CompilationTarget

from perno.core.error import IoError
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
)
from perno.core.linear import BufLease
from perno.core.trampoline import run_or_defer
from perno.core.waker import (
    DoorbellHandle,
    PARK_PARKED,
    PARK_RUNNING,
)
from perno.proactor.readiness import (
    FILE_POOL_DEFAULT_THREADS,
    ReadinessAdapter,
    ReadinessArmMask,
)
from perno.proactor.traits import (
    BlockingWorkFn,
    KernelCaps,
    Proactor,
    ProactorConfig,
    ProactorStatBuf,
)
from perno.proactor.traits import KernelCaps, Proactor, ProactorConfig
from perno.sys.posix import errno_val
from perno.sys.macos_kqueue import (
    EV_ADD,
    EV_CLEAR,
    EV_DELETE,
    EV_EOF,
    EV_ERROR,
    EV_ONESHOT,
    EVFILT_PROC,
    EVFILT_READ,
    EVFILT_USER,
    EVFILT_WRITE,
    KEVENT_FLAG_IMMEDIATE,
    KEVENT_FLAG_NONE,
    NOTE_EXIT,
    NOTE_FFNOP,
    NOTE_TRIGGER,
    kevent64,
    kevent64_s,
    kqueue,
    timespec_c,
)
from perno.sys.socket import (
    close,
    iovec,
    msghdr,
    set_nonblocking,
    set_nosigpipe,
    set_tcp_nodelay,
)


comptime KQUEUE_BATCH_CAP: Int = 256
comptime KQUEUE_USER_DOORBELL_IDENT: UInt64 = 1
comptime _SIGPIPE: c_int = 13


def _ignore_sigpipe_once():
    comptime if CompilationTarget.is_macos():
        _ = external_call["signal", UInt](_SIGPIPE, UInt(1))


def _kqueue_doorbell_wake(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    comptime if CompilationTarget.is_macos():
        var kq_ptr = ctx.unsafe_bitcast[c_int]()
        var kq = kq_ptr[]
        if kq < 0:
            return
        var trig = kevent64_s(
            ident=KQUEUE_USER_DOORBELL_IDENT,
            filter=EVFILT_USER,
            flags=UInt16(0),
            fflags=NOTE_TRIGGER,
            data=0,
            udata=0,
            ext=Array[UInt64, 2](fill=0),
        )
        var empty_ev = Optional[
            MutPointer[kevent64_s, MutUnsafeUntrackedOrigin]
        ]()
        var empty_to = Optional[
            ImmPointer[timespec_c, ImmUnsafeUntrackedOrigin]
        ]()
        var rc = kevent64(
            kq,
            Optional(Pointer(to=trig).as_imm()),
            c_int(1),
            empty_ev,
            c_int(0),
            KEVENT_FLAG_IMMEDIATE,
            empty_to,
        )
        _ = rc
        _ = trig


@fieldwise_init
struct _KqueueProcWaiter(Copyable, Defaultable, Movable):
    var active: Bool
    var pid: Int32
    var gen: UInt32
    var op: Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]]

    def __init__(out self):
        self.active = False
        self.pid = -1
        self.gen = 0
        self.op = None


struct KqueueProactor(Deinitable, not Movable, Proactor):
    """Darwin `kevent64` + `ReadinessAdapter` zero-vtable per-shard `Proactor`.
    """

    comptime Fd = Int32

    var config: ProactorConfig
    var adapter: ReadinessAdapter
    var _kq: c_int
    var _changelist: Array[kevent64_s, KQUEUE_BATCH_CAP]
    var _eventlist: Array[kevent64_s, KQUEUE_BATCH_CAP]
    var _nchanges: Int
    var _local_park_state: Atomic[UInt8]
    var _using_local_park: Bool
    var _doorbell_bound: Bool
    var _init_err: IoError
    var _proc_waiters: List[_KqueueProcWaiter]

    # Telemetry counters exposed for Phase 2 gates and tests
    var kqueue_write_arm_count: Int
    var kqueue_read_arm_count: Int
    var kqueue_syscalls: Int
    var inline_write_completions: Int
    var inline_read_completions: Int
    var inline_accept_completions: Int
    var doorbell_wake_events: Int

    def __init__(
        out self,
        config: ProactorConfig = ProactorConfig(),
        file_pool_threads: Int = FILE_POOL_DEFAULT_THREADS,
    ):
        self.config = config.copy()
        self.adapter = ReadinessAdapter(
            file_pool_threads,
            Int(config.pbuf_ring_entries),
            Int(config.pbuf_size),
        )
        self._kq = -1
        self._changelist = Array[kevent64_s, KQUEUE_BATCH_CAP](
            fill=kevent64_s()
        )
        self._eventlist = Array[kevent64_s, KQUEUE_BATCH_CAP](fill=kevent64_s())
        self._nchanges = 0
        self._local_park_state = Atomic[UInt8](PARK_RUNNING)
        self._using_local_park = True
        self._doorbell_bound = False
        self._init_err = IoError.OK
        self._proc_waiters = List[_KqueueProcWaiter]()

        self.kqueue_write_arm_count = 0
        self.kqueue_read_arm_count = 0
        self.kqueue_syscalls = 0
        self.inline_write_completions = 0
        self.inline_read_completions = 0
        self.inline_accept_completions = 0
        self.doorbell_wake_events = 0

        comptime if CompilationTarget.is_macos():
            _ignore_sigpipe_once()
            self._kq = kqueue()
            if self._kq < 0:
                self._init_err = IoError.from_errno(errno_val())
            else:
                var reg = kevent64_s(
                    ident=KQUEUE_USER_DOORBELL_IDENT,
                    filter=EVFILT_USER,
                    flags=EV_ADD | EV_CLEAR,
                    fflags=NOTE_FFNOP,
                    data=0,
                    udata=0,
                    ext=Array[UInt64, 2](fill=0),
                )
                var empty_ev = Optional[
                    MutPointer[kevent64_s, MutUnsafeUntrackedOrigin]
                ]()
                var empty_to = Optional[
                    ImmPointer[timespec_c, ImmUnsafeUntrackedOrigin]
                ]()
                _ = kevent64(
                    self._kq,
                    Optional(Pointer(to=reg).as_imm()),
                    c_int(1),
                    empty_ev,
                    c_int(0),
                    KEVENT_FLAG_IMMEDIATE,
                    empty_to,
                )
                _ = reg

    @staticmethod
    def create_checked(
        config: ProactorConfig = ProactorConfig(),
        file_pool_threads: Int = FILE_POOL_DEFAULT_THREADS,
        out proactor: Self,
    ) raises IoError:
        """Creates `KqueueProactor` and raises `IoError` loudly if `kqueue()` fails (e.g. `EMFILE`).
        """
        proactor = Self(config, file_pool_threads)
        if proactor._init_err != IoError.OK:
            raise proactor._init_err

    @inline(.always)
    def init_error(self) -> IoError:
        """Returns `IoError.OK` if `kqueue()` succeeded, else the captured errno.
        """
        return self._init_err

    @inline(.always)
    def ensure_initialized(self) raises IoError:
        """Raises loudly if `kqueue()` failed during construction."""
        if self._init_err != IoError.OK:
            raise self._init_err

    def __deinit__(deinit self):
        comptime if CompilationTarget.is_macos():
            if self._kq >= 0:
                _ = close(self._kq)

    @inline(.always)
    def kq_fd(self) -> Int32:
        return Int32(self._kq)

    @inline(.always)
    def _ensure_doorbell_bound(mut self):
        if not self._doorbell_bound:
            self._doorbell_bound = True
            var park_ptr = Pointer(
                to=self._local_park_state
            ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            var kq_ctx = (
                Pointer(to=self._kq)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            self.adapter.set_file_doorbell(
                DoorbellHandle(park_ptr, _kqueue_doorbell_wake, kq_ctx)
            )

    @inline(.always)
    def configure_stream_socket(mut self, fd: Int32):
        """Applies `O_NONBLOCK`, `SO_NOSIGPIPE`, and `TCP_NODELAY`, and initializes `FdSlot`.
        """
        _ = set_nonblocking(fd)
        _ = set_nosigpipe(fd, True)
        _ = set_tcp_nodelay(fd, True)
        self.adapter.fd_table.reset_fd(fd)
        _ = self.adapter.fd_table.ensure_slot(fd, is_listener=False)

    @inline(.always)
    def _sync_counters(mut self):
        self.inline_write_completions = self.adapter.inline_write_completions
        self.inline_read_completions = self.adapter.inline_read_completions
        self.inline_accept_completions = self.adapter.inline_accept_completions

    @inline(.never)
    def _queue_arm_mask_slow(mut self, fd: Int32, mask: UInt8):
        var gen = self.adapter.fd_table.slot_gen(fd)
        var packed_udata = (UInt64(gen) << 32) | UInt64(UInt32(fd))
        var cl = self._changelist.unsafe_ptr()
        if (mask & ReadinessArmMask.ARM_READ.bits) != 0:
            if self._nchanges >= KQUEUE_BATCH_CAP:
                _ = self.flush_sq()
            cl.unsafe_offset(self._nchanges)[] = kevent64_s(
                ident=UInt64(fd),
                filter=EVFILT_READ,
                flags=EV_ADD | EV_CLEAR,
                fflags=0,
                data=0,
                udata=packed_udata,
                ext=Array[UInt64, 2](fill=0),
            )
            self._nchanges += 1
            self.kqueue_read_arm_count += 1
        if (mask & ReadinessArmMask.ARM_WRITE.bits) != 0:
            if self._nchanges >= KQUEUE_BATCH_CAP:
                _ = self.flush_sq()
            cl.unsafe_offset(self._nchanges)[] = kevent64_s(
                ident=UInt64(fd),
                filter=EVFILT_WRITE,
                flags=EV_ADD | EV_CLEAR,
                fflags=0,
                data=0,
                udata=packed_udata,
                ext=Array[UInt64, 2](fill=0),
            )
            self._nchanges += 1
            self.kqueue_write_arm_count += 1

    @inline(.always)
    def _queue_arm_mask(mut self, fd: Int32, mask: UInt8):
        if mask != 0:
            self._queue_arm_mask_slow(fd, mask)

    # ===-------------------------------------------------------------------===#
    # Proactor Trait Contract
    # ===-------------------------------------------------------------------===#

    def caps(self) -> KernelCaps:
        var c = KernelCaps()
        c.tier = 1
        return c^

    @inline(.always)
    def should_flush_sq(self) -> Bool:
        return self._nchanges >= KQUEUE_BATCH_CAP

    def flush_sq(mut self) -> Int:
        var n = self._nchanges
        if n <= 0:
            return 0
        self._nchanges = 0
        comptime if CompilationTarget.is_macos():
            if self._kq >= 0:
                var cl_ptr = self._changelist.unsafe_ptr().as_imm()
                var empty_ev = Optional[
                    MutPointer[kevent64_s, MutUnsafeUntrackedOrigin]
                ]()
                var empty_to = Optional[
                    ImmPointer[timespec_c, ImmUnsafeUntrackedOrigin]
                ]()
                _ = kevent64(
                    self._kq,
                    Optional(cl_ptr),
                    c_int(n),
                    empty_ev,
                    c_int(0),
                    KEVENT_FLAG_IMMEDIATE,
                    empty_to,
                )
                self.kqueue_syscalls += 1
        return n

    def make_doorbell(
        mut self,
        park_state: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
    ) -> DoorbellHandle:
        self._using_local_park = False
        self._doorbell_bound = True
        var kq_ctx = (
            Pointer(to=self._kq)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var dh = DoorbellHandle(park_state, _kqueue_doorbell_wake, kq_ctx)
        self.adapter.set_file_doorbell(dh.copy())
        return dh^

    # ===-------------------------------------------------------------------===#
    # BufferRecycler & BufLease Helpers
    # ===-------------------------------------------------------------------===#

    @inline(.always)
    def retain_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32) -> Bool:
        return self.adapter.retain_buf(bgid, bid, flags)

    @inline(.always)
    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        self.adapter.recycle_buf(bgid, bid, flags)

    @inline(.always)
    def take_lease_from_cqe(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) -> Optional[BufLease]:
        return self.adapter.take_lease_from_cqe(bgid, res, flags)

    @inline(.always)
    def take_lease_or_raise(
        mut self, bgid: UInt16, res: Int32, flags: UInt32
    ) raises IoError -> BufLease:
        return self.adapter.take_lease_or_raise(bgid, res, flags)

    @inline(.always)
    def active_lease_total(self) -> Int:
        return self.adapter.active_lease_total()

    @inline(.always)
    def verify_zero_leaks(self) -> Bool:
        return self.adapter.verify_zero_leaks()

    # ===-------------------------------------------------------------------===#
    # Submissions
    # ===-------------------------------------------------------------------===#

    @inline(.never)
    def _fail_uninit(
        self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var err = (
            self._init_err if self._init_err != IoError.OK else IoError.BADF
        )
        run_or_defer(worker, op, err.code, 0)

    def submit_accept_multi(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_accept_multi(op, listen_fd, worker)
        self._queue_arm_mask(listen_fd, mask)

    @inline(.always)
    def submit_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_recv(op, fd, buf, length, worker)
        self._queue_arm_mask(fd, mask)

    @inline(.always)
    def submit_recv_buffered(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_recv_buffered(op, fd, bgid, worker)
        self._queue_arm_mask(fd, mask)

    @inline(.always)
    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_send(op, fd, buf, length, worker)
        self.inline_write_completions = self.adapter.inline_write_completions
        self._queue_arm_mask(fd, mask)

    @inline(.always)
    def submit_recv_from(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_recv_from(op, fd, msg, worker)
        self._queue_arm_mask(fd, mask)

    @inline(.always)
    def submit_send_to(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_send_to(op, fd, msg, worker)
        self.inline_write_completions = self.adapter.inline_write_completions
        self._queue_arm_mask(fd, mask)

    @inline(.always)
    def submit_pipe_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_pipe_read(op, fd, buf, len, worker)
        self._queue_arm_mask(fd, mask)

    @inline(.always)
    def submit_pipe_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_pipe_write(op, fd, buf, len, worker)
        self.inline_write_completions = self.adapter.inline_write_completions
        self._queue_arm_mask(fd, mask)

    @inline(.always)
    def submit_writev(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_writev(op, fd, iov, iovcnt, worker)
        self.inline_write_completions = self.adapter.inline_write_completions
        self._queue_arm_mask(fd, mask)

    @inline(.always)
    def submit_readv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_readv(op, fd, iov, iovcnt, worker)
        self._queue_arm_mask(fd, mask)

    def submit_proc_exit(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        pid: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.POLL
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
            if pid <= 0:
                run_or_defer(worker, op, IoError.INVAL.code, 0)
                return
            var slot_idx = -1
            for i in range(len(self._proc_waiters)):
                if not self._proc_waiters[i].active:
                    slot_idx = i
                    break
            if slot_idx < 0:
                slot_idx = len(self._proc_waiters)
                self._proc_waiters.append(_KqueueProcWaiter())
            self._proc_waiters[slot_idx].active = True
            self._proc_waiters[slot_idx].pid = pid
            self._proc_waiters[slot_idx].op = Optional(op)
            var gen = self._proc_waiters[slot_idx].gen
            var packed_udata = (UInt64(gen) << 32) | UInt64(UInt32(slot_idx))
            var ch = kevent64_s(
                ident=UInt64(pid),
                filter=EVFILT_PROC,
                flags=EV_ADD | EV_ONESHOT,
                fflags=NOTE_EXIT,
                data=0,
                udata=packed_udata,
                ext=Array[UInt64, 2](fill=0),
            )
            var ev = kevent64_s()
            var empty_to = Optional[
                ImmPointer[timespec_c, ImmUnsafeUntrackedOrigin]
            ]()
            var rc = kevent64(
                self._kq,
                Optional(
                    Pointer(to=ch)
                    .as_imm()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                ),
                c_int(1),
                Optional(
                    Pointer(to=ev).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                ),
                c_int(1),
                KEVENT_FLAG_IMMEDIATE,
                empty_to,
            )
            self.kqueue_syscalls += 1
            _ = ch
            if rc > 0:
                self._proc_waiters[slot_idx].active = False
                self._proc_waiters[slot_idx].gen += 1
                self._proc_waiters[slot_idx].op = None
                if (ev.flags & EV_ERROR) != 0 and ev.data != Int64(3):
                    run_or_defer(
                        worker, op, IoError.from_errno(Int32(ev.data)).code, 0
                    )
                else:
                    run_or_defer(worker, op, 0, 0)
                return
            if rc < 0:
                var e = errno_val()
                self._proc_waiters[slot_idx].active = False
                self._proc_waiters[slot_idx].gen += 1
                self._proc_waiters[slot_idx].op = None
                if e == Int32(3):  # ESRCH: child already exited
                    run_or_defer(worker, op, 0, 0)
                else:
                    run_or_defer(worker, op, IoError.from_errno(e).code, 0)
                return
        else:
            run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, 0)

    def submit_connect(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        addr_len: UInt32,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_connect(
            op, fd, addr_ptr, addr_len, worker
        )
        self._queue_arm_mask(fd, mask)

    def submit_file_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_file_read(op, fd, buf, length, offset, worker)

    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        length: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_file_write(op, fd, buf, length, offset, worker)

    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_fsync(op, fd, full_sync, worker)

    def submit_blocking(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        work_fn: BlockingWorkFn,
        ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_blocking(op, work_fn, ctx, worker)

    def submit_openat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_openat(op, path_cstr, flags, mode, worker)

    def submit_statx(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        follow_symlinks: Bool,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_statx(
            op, path_cstr, follow_symlinks, stat_buf, worker
        )

    def submit_openat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        flags: Int32,
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_openat_dirfd(
            op, dirfd, path_cstr, flags, mode, worker
        )

    def submit_fstat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        stat_buf: MutPointer[ProactorStatBuf, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_fstat(op, fd, stat_buf, worker)

    def submit_poll_fd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        events: Int16,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_poll_fd(op, fd, events, worker)
        self._queue_arm_mask(fd, mask)

    def submit_mkdirat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mode: Int32,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_mkdirat(op, path_cstr, mode, worker)

    def submit_unlinkat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_unlinkat(op, path_cstr, is_dir, worker)

    def submit_unlinkat_dirfd(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        dirfd: Int32,
        path_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        is_dir: Bool,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_unlinkat_dirfd(op, dirfd, path_cstr, is_dir, worker)

    def submit_renameat(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        src_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        dst_cstr: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_renameat(op, src_cstr, dst_cstr, worker)

    def submit_ftruncate(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        size: Int64,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_ftruncate(op, fd, size, worker)

    def submit_close(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        mut worker: WorkerHandle,
    ):
        if fd >= 0 and self._nchanges > 0:
            var target_ident = UInt64(fd)
            var write_idx = 0
            for i in range(self._nchanges):
                if (
                    self._changelist[i].ident == target_ident
                    and self._changelist[i].filter != EVFILT_USER
                ):
                    continue
                if write_idx != i:
                    self._changelist[write_idx] = self._changelist[i].copy()
                write_idx += 1
            self._nchanges = write_idx
        self.adapter.submit_close(op, fd, worker)

    def submit_cancel(
        mut self,
        target_op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ):
        if target_op[].op_kind == OpKind.POLL:
            if (
                target_op[].state == OpStateCode.DONE
                or target_op[].state == OpStateCode.INIT
            ):
                return
            var target_addr = UInt(Int(target_op))
            for i in range(len(self._proc_waiters)):
                if self._proc_waiters[i].active:
                    if case .some(pop) = self._proc_waiters[i].op:
                        if UInt(Int(pop)) == target_addr:
                            var pid = self._proc_waiters[i].pid
                            self._proc_waiters[i].active = False
                            self._proc_waiters[i].gen += 1
                            self._proc_waiters[i].op = None
                            comptime if CompilationTarget.is_macos():
                                if self._kq >= 0:
                                    var ch = kevent64_s(
                                        ident=UInt64(pid),
                                        filter=EVFILT_PROC,
                                        flags=EV_DELETE,
                                        fflags=UInt32(0),
                                        data=0,
                                        udata=0,
                                        ext=Array[UInt64, 2](fill=0),
                                    )
                                    var empty_ev = Optional[
                                        MutPointer[
                                            kevent64_s, MutUnsafeUntrackedOrigin
                                        ]
                                    ]()
                                    var empty_to = Optional[
                                        ImmPointer[
                                            timespec_c, ImmUnsafeUntrackedOrigin
                                        ]
                                    ]()
                                    _ = kevent64(
                                        self._kq,
                                        Optional(
                                            Pointer(to=ch)
                                            .as_imm()
                                            .unsafe_origin_cast[
                                                ImmUnsafeUntrackedOrigin
                                            ]()
                                        ),
                                        c_int(1),
                                        empty_ev,
                                        c_int(0),
                                        KEVENT_FLAG_IMMEDIATE,
                                        empty_to,
                                    )
                                    _ = ch
                            target_op[].res = IoError.CANCELED.code
                            target_op[].flags = 0
                            self.adapter._canceled_ops.push_back(target_op)
                            return
        self.adapter.submit_cancel(target_op)

    # ===-------------------------------------------------------------------===#
    # Combined kevent64() Harvest & Poll
    # ===-------------------------------------------------------------------===#

    def _process_kevents(
        mut self, n_events: Int, mut worker: WorkerHandle
    ) -> Int:
        var dispatched = 0
        var evs = self._eventlist.unsafe_ptr()
        for i in range(n_events):
            ref ev = evs.unsafe_offset(i)[]
            if ev.filter == EVFILT_USER:
                self.doorbell_wake_events += 1
                continue
            if ev.filter == EVFILT_PROC:
                var slot_idx = Int(ev.udata & UInt64(0xFFFF_FFFF))
                var ev_gen = UInt32(ev.udata >> 32)
                if slot_idx >= 0 and slot_idx < len(self._proc_waiters):
                    if (
                        self._proc_waiters[slot_idx].active
                        and self._proc_waiters[slot_idx].gen == ev_gen
                    ):
                        var op_opt = self._proc_waiters[slot_idx].op
                        self._proc_waiters[slot_idx].active = False
                        self._proc_waiters[slot_idx].gen += 1
                        self._proc_waiters[slot_idx].op = None
                        if case .some(op) = op_opt:
                            var res_code = Int32(0)
                            if (ev.flags & EV_ERROR) != 0 and ev.data != Int64(
                                3
                            ):
                                res_code = IoError.from_errno(
                                    Int32(ev.data)
                                ).code
                            run_or_defer(worker, op, res_code, 0)
                            dispatched += 1
                continue
            var fd = Int32(ev.ident)
            var ev_gen = UInt32(ev.udata >> 32)
            if self.adapter.fd_table.is_stale_event(fd, ev_gen):
                continue
            var has_error = (ev.flags & EV_ERROR) != 0
            var has_eof = (ev.flags & EV_EOF) != 0
            var can_read = ev.filter == EVFILT_READ
            var can_write = ev.filter == EVFILT_WRITE
            var read_eof = can_read and has_eof
            var read_avail: Int64 = -1
            if can_read and not has_error and not has_eof:
                read_avail = ev.data
            if has_error and not has_eof:
                can_read = True
                can_write = True
            dispatched += self.adapter.on_fd_event(
                fd, can_read, can_write, has_error, worker, read_avail, read_eof
            )
        return dispatched

    def harvest_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        var dispatched = self.adapter.drain_canceled_and_file_completions(
            max_events, worker
        )
        if dispatched >= max_events:
            if self._nchanges > 0:
                _ = self.flush_sq()
            return dispatched

        comptime if CompilationTarget.is_macos():
            if self._kq >= 0:
                var rem = max_events - dispatched
                var nev = rem if rem < KQUEUE_BATCH_CAP else KQUEUE_BATCH_CAP
                if nev < 1:
                    nev = 1
                var nchanges = self._nchanges
                self._nchanges = 0
                var cl_opt = (
                    Optional[ImmPointer[kevent64_s, ImmUnsafeUntrackedOrigin]](
                        self._changelist.unsafe_ptr()
                        .as_imm()
                        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                    ) if nchanges
                    > 0 else Optional[
                        ImmPointer[kevent64_s, ImmUnsafeUntrackedOrigin]
                    ]()
                )
                var ev_opt = Optional(self._eventlist.unsafe_ptr())
                var empty_to = Optional[
                    ImmPointer[timespec_c, ImmUnsafeUntrackedOrigin]
                ]()
                var rc = kevent64(
                    self._kq,
                    cl_opt,
                    c_int(nchanges),
                    ev_opt,
                    c_int(nev),
                    KEVENT_FLAG_IMMEDIATE,
                    empty_to,
                )
                self.kqueue_syscalls += 1
                if rc > 0:
                    dispatched += self._process_kevents(Int(rc), worker)
                dispatched += self.adapter.drain_canceled_and_file_completions(
                    max_events - dispatched, worker
                )

        return dispatched

    def poll_and_wait(
        mut self, timeout_ns: Optional[UInt64], mut worker: WorkerHandle
    ) -> Int:
        var pre = self.adapter.drain_canceled_and_file_completions(
            KQUEUE_BATCH_CAP, worker
        )
        if pre > 0:
            if self._nchanges > 0:
                _ = self.flush_sq()
            return pre

        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                return 0

            var local_park_active = (
                self._using_local_park and self._doorbell_bound
            )
            if local_park_active:
                self._local_park_state.store[ordering=.release](PARK_PARKED)
                fence[ordering=.sequential]()
                if (
                    self.adapter.has_pending_file_completions()
                    or self.adapter.has_pending_canceled()
                ):
                    self._local_park_state.store[ordering=.relaxed](
                        PARK_RUNNING
                    )
                    return self.adapter.drain_canceled_and_file_completions(
                        KQUEUE_BATCH_CAP, worker
                    )

            var ts = timespec_c(0, 0)
            var to_opt = Optional[
                ImmPointer[timespec_c, ImmUnsafeUntrackedOrigin]
            ]()
            var kev_flags: c_uint = KEVENT_FLAG_NONE
            if case .some(ns) = timeout_ns:
                if ns == 0:
                    kev_flags = KEVENT_FLAG_IMMEDIATE
                else:
                    if ns < UInt64(1_000_000_000):
                        ts = timespec_c(0, Int64(ns))
                    else:
                        ts = timespec_c(
                            Int64(ns // UInt64(1_000_000_000)),
                            Int64(ns % UInt64(1_000_000_000)),
                        )
                    to_opt = Optional[
                        ImmPointer[timespec_c, ImmUnsafeUntrackedOrigin]
                    ](
                        Pointer(to=ts)
                        .as_imm()
                        .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                    )

            var nchanges = self._nchanges
            self._nchanges = 0
            var cl_opt = (
                Optional[ImmPointer[kevent64_s, ImmUnsafeUntrackedOrigin]](
                    self._changelist.unsafe_ptr()
                    .as_imm()
                    .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                ) if nchanges
                > 0 else Optional[
                    ImmPointer[kevent64_s, ImmUnsafeUntrackedOrigin]
                ]()
            )
            var ev_opt = Optional(self._eventlist.unsafe_ptr())

            var rc = kevent64(
                self._kq,
                cl_opt,
                c_int(nchanges),
                ev_opt,
                c_int(KQUEUE_BATCH_CAP),
                kev_flags,
                to_opt,
            )
            _ = ts
            self.kqueue_syscalls += 1

            if local_park_active:
                self._local_park_state.store[ordering=.relaxed](PARK_RUNNING)

            var dispatched = 0
            if rc > 0:
                dispatched += self._process_kevents(Int(rc), worker)
            dispatched += self.adapter.drain_canceled_and_file_completions(
                KQUEUE_BATCH_CAP, worker
            )
            return dispatched
        else:
            return 0
