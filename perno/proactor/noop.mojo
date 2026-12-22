"""Zero-buffer, zero-FD OS-parked `NoopProactor` for pure-compute `ComputePool` (`1.2`).

Allocates `0` bytes of I/O buffer pools and opens `0` OS file descriptors
(`kqueue`/`epoll`/`io_uring`), while providing full Dekker-synchronized OS
parking via `pthread_mutex_t` / `pthread_cond_t` so `Runtime[NoopProactor]`
(`ComputePool`) burns ~0% CPU when idle and wakes in microseconds on compute
submission or shutdown.
"""

from std.atomic import Atomic, Ordering
from std.collections import Array
from std.ffi import c_int, external_call
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
    Pointer,
)
from std.sys import CompilationTarget

from perno.core.error import IoError
from perno.core.header import IntrusiveOpHeader, OpStateCode, WorkerHandle
from perno.core.trampoline import run_or_defer
from perno.core.waker import DoorbellHandle
from perno.proactor.traits import KernelCaps, Proactor, ProactorConfig
from perno.sys.posix import CLOCK_REALTIME, clock_gettime, timespec_t
from perno.sys.socket import iovec


@inline(.always)
def _noop_pt_mutex_init(
    mutex: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
    return external_call["pthread_mutex_init", c_int](mutex, null_attr)


@inline(.always)
def _noop_pt_mutex_destroy(
    mutex: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    return external_call["pthread_mutex_destroy", c_int](mutex)


@inline(.always)
def _noop_pt_mutex_lock(
    mutex: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    return external_call["pthread_mutex_lock", c_int](mutex)


@inline(.always)
def _noop_pt_mutex_unlock(
    mutex: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    return external_call["pthread_mutex_unlock", c_int](mutex)


@inline(.always)
def _noop_pt_cond_init(
    cond: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
    return external_call["pthread_cond_init", c_int](cond, null_attr)


@inline(.always)
def _noop_pt_cond_destroy(
    cond: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    return external_call["pthread_cond_destroy", c_int](cond)


@inline(.always)
def _noop_pt_cond_wait(
    cond: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mutex: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    return external_call["pthread_cond_wait", c_int](cond, mutex)


@inline(.always)
def _noop_pt_cond_timedwait(
    cond: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    mutex: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    abstime: MutPointer[timespec_t, MutUnsafeUntrackedOrigin],
) -> c_int:
    return external_call["pthread_cond_timedwait", c_int](cond, mutex, abstime)


@inline(.always)
def _noop_pt_cond_signal(
    cond: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> c_int:
    return external_call["pthread_cond_signal", c_int](cond)


struct _NoopCondPark(Defaultable, Deinitable, not Movable):
    """Self-contained pinned POSIX condvar sleeper (zero scheduler imports)."""

    var _mutex: Array[UInt64, 8]
    var _cond: Array[UInt64, 8]
    var _initialized: Bool

    def __init__(out self):
        self._mutex = Array[UInt64, 8](fill=UInt64(0))
        self._cond = Array[UInt64, 8](fill=UInt64(0))
        self._initialized = False

    @inline(.always)
    def is_initialized(self) -> Bool:
        return self._initialized

    @inline(.always)
    def _mutex_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self._mutex.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def _cond_ptr(mut self) -> MutOpaquePointer[MutUnsafeUntrackedOrigin]:
        return (
            self._cond.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    def ensure_init(mut self) -> Bool:
        if self._initialized:
            return True
        if _noop_pt_mutex_init(self._mutex_ptr()) != 0:
            return False
        if _noop_pt_cond_init(self._cond_ptr()) != 0:
            _ = _noop_pt_mutex_destroy(self._mutex_ptr())
            return False
        self._initialized = True
        return True

    @inline(.always)
    def lock(mut self):
        _ = _noop_pt_mutex_lock(self._mutex_ptr())

    @inline(.always)
    def unlock(mut self):
        _ = _noop_pt_mutex_unlock(self._mutex_ptr())

    @inline(.always)
    def wait(mut self):
        _ = _noop_pt_cond_wait(self._cond_ptr(), self._mutex_ptr())

    def timedwait_ns(mut self, wait_ns: UInt64) -> Int32:
        var ts = timespec_t()
        if clock_gettime(CLOCK_REALTIME, Pointer(to=ts)) != 0:
            return Int32(-1)
        var clamped = wait_ns if wait_ns < UInt64(
            3_600_000_000_000
        ) else UInt64(3_600_000_000_000)
        var total_ns = ts.tv_nsec + Int64(clamped)
        ts.tv_sec += total_ns // Int64(1_000_000_000)
        ts.tv_nsec = total_ns % Int64(1_000_000_000)
        var rc = _noop_pt_cond_timedwait(
            self._cond_ptr(),
            self._mutex_ptr(),
            Pointer(to=ts).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )
        _ = ts
        return Int32(rc)

    @inline(.always)
    def signal(mut self):
        _ = _noop_pt_cond_signal(self._cond_ptr())

    def __deinit__(deinit self):
        if self._initialized:
            _ = _noop_pt_cond_destroy(self._cond_ptr())
            _ = _noop_pt_mutex_destroy(self._mutex_ptr())


def _noop_doorbell_wake(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    var p = ctx.unsafe_bitcast[NoopProactor]()
    p[]._wake_from_doorbell()


struct NoopProactor(Defaultable, Deinitable, not Movable, Proactor):
    """Compute-only `Proactor` with `0 B` I/O buffer pools and `0` OS FDs (`1.2`).

    Supports timers, cross-shard MPSC/SPSC messaging, Heartbeat work-stealing,
    and Dekker-synchronized OS condvar parking. Socket/file I/O ops complete
    immediately with `IoError.NOT_SUPPORTED`.
    """

    comptime Fd = Int32

    var _park: _NoopCondPark
    var _woken: Atomic[UInt8]
    var _poll_calls: Atomic[UInt64]
    var _park_count: Atomic[UInt64]
    var _doorbell_wakes: Atomic[UInt64]

    def __init__(out self):
        self._park = _NoopCondPark()
        self._woken = Atomic[UInt8](0)
        self._poll_calls = Atomic[UInt64](0)
        self._park_count = Atomic[UInt64](0)
        self._doorbell_wakes = Atomic[UInt64](0)

    def __init__(out self, config: ProactorConfig):
        self._park = _NoopCondPark()
        self._woken = Atomic[UInt8](0)
        self._poll_calls = Atomic[UInt64](0)
        self._park_count = Atomic[UInt64](0)
        self._doorbell_wakes = Atomic[UInt64](0)

    @inline(.always)
    def _wake_from_doorbell(mut self):
        _ = self._doorbell_wakes.fetch_add[ordering=Ordering.relaxed](UInt64(1))
        if self._park.is_initialized():
            self._park.lock()
            self._woken.store[ordering=Ordering.release](UInt8(1))
            self._park.signal()
            self._park.unlock()
        else:
            self._woken.store[ordering=Ordering.release](UInt8(1))

    @inline(.always)
    def poll_calls(self) -> UInt64:
        return self._poll_calls.load[ordering=Ordering.acquire]()

    @inline(.always)
    def park_count(self) -> UInt64:
        return self._park_count.load[ordering=Ordering.acquire]()

    @inline(.always)
    def doorbell_wakes(self) -> UInt64:
        return self._doorbell_wakes.load[ordering=Ordering.acquire]()

    @inline(.always)
    def caps(self) -> KernelCaps:
        return KernelCaps()

    @inline(.always)
    def should_flush_sq(self) -> Bool:
        return False

    @inline(.always)
    def flush_sq(mut self) -> Int:
        return 0

    def make_doorbell(
        mut self,
        park_state: MutPointer[Atomic[UInt8], MutUnsafeUntrackedOrigin],
    ) -> DoorbellHandle:
        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            _ = self._park.ensure_init()
        return DoorbellHandle(
            park_state,
            _noop_doorbell_wake,
            Pointer(to=self)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        )

    @inline(.always)
    def _fail_unsupported(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        op[].state = OpStateCode.SUBMITTED
        run_or_defer(worker, op, IoError.NOT_SUPPORTED.code, UInt32(0))

    def submit_accept_multi(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def try_recv(
        mut self,
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        length: Int,
    ) -> Int32:
        _ = fd
        _ = buf
        _ = length
        return IoError.NOT_SUPPORTED.code

    def submit_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_recv_buffered(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_connect(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        addr_ptr: ImmOpaquePointer[ImmUnsafeUntrackedOrigin],
        addr_len: UInt32,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_file_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_fsync(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        full_sync: Bool,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_close(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_writev(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_readv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_proc_exit(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        pid: Int32,
        mut worker: WorkerHandle,
    ):
        self._fail_unsupported(op, worker)

    def submit_cancel(
        mut self,
        target_op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ):
        pass

    @inline(.always)
    def harvest_completions(
        mut self, max_batch: Int, mut worker: WorkerHandle
    ) -> Int:
        return 0

    def poll_and_wait(
        mut self, timeout_ns: Optional[UInt64], mut worker: WorkerHandle
    ) -> Int:
        _ = self._poll_calls.fetch_add[ordering=Ordering.relaxed](UInt64(1))
        if case .some(t) = timeout_ns:
            if t == UInt64(0):
                var was = self._woken.load[ordering=Ordering.acquire]()
                if was != UInt8(0):
                    self._woken.store[ordering=Ordering.release](UInt8(0))
                    return 1
                return 0

        comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
            if self._park.ensure_init():
                self._park.lock()
                if self._woken.load[ordering=Ordering.acquire]() != UInt8(0):
                    self._woken.store[ordering=Ordering.release](UInt8(0))
                    self._park.unlock()
                    return 1
                _ = self._park_count.fetch_add[ordering=Ordering.relaxed](
                    UInt64(1)
                )
                if case .some(t) = timeout_ns:
                    _ = self._park.timedwait_ns(t)
                else:
                    self._park.wait()
                var woke = self._woken.load[ordering=Ordering.acquire]()
                self._woken.store[ordering=Ordering.release](UInt8(0))
                self._park.unlock()
                return 1 if woke != UInt8(0) else 0
        return 0

    @inline(.always)
    def recycle_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32):
        pass

    @inline(.always)
    def retain_buf(mut self, bgid: UInt16, bid: UInt16, flags: UInt32) -> Bool:
        return False

    def __deinit__(deinit self):
        pass
