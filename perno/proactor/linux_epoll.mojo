"""Explicit opt-in Linux `epoll` (`EPOLLET`, `eventfd` doorbell) `Proactor` & LD-3 gate."""

from std.atomic import Atomic, fence
from std.collections import Array
from std.ffi import c_int, c_size_t, c_ssize_t, external_call
from std.memory import (
    ImmOpaquePointer,
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
    Pointer,
)
from std.sys import CompilationTarget, inlined_assembly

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
from perno.proactor.linux_uring import (
    IoUringProactor,
    LinuxKernelVersion,
    URING_MIN_KERNEL_MAJOR,
    URING_MIN_KERNEL_MINOR,
    UringTier,
    build_uring_probe_plan,
    format_uring_fallback_diagnostic,
    handle_uring_init_failure,
    should_allow_epoll_fallback,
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
from perno.sys.linux_epoll import (
    EFD_CLOEXEC,
    EFD_NONBLOCK,
    EPOLL_CLOEXEC,
    EPOLL_CTL_ADD,
    EPOLL_CTL_DEL,
    EPOLL_CTL_MOD,
    EPOLLERR,
    EPOLLET,
    EPOLLHUP,
    EPOLLIN,
    EPOLLONESHOT,
    EPOLLOUT,
    EPOLLRDHUP,
    epoll_create1,
    epoll_ctl,
    epoll_event,
    epoll_event_arm64,
    epoll_event_x86_64,
    epoll_pwait2,
    epoll_wait,
    eventfd,
)
from perno.sys.linux_uring import io_uring_params, io_uring_setup
from perno.sys.posix import errno_val, pidfd_open, timespec_t
from perno.sys.socket import (
    close,
    iovec,
    msghdr,
    set_nonblocking,
    set_tcp_nodelay,
)


comptime EPOLL_BATCH_CAP: Int = 256
comptime EPOLL_DOORBELL_DATA: UInt64 = ~UInt64(0)
comptime EPOLL_PROC_TAG_BIT: UInt64 = UInt64(1) << 63
comptime _SIGPIPE_LINUX: c_int = 13


def _ignore_sigpipe_linux_once():
    comptime if CompilationTarget.is_linux():
        _ = external_call["signal", UInt](_SIGPIPE_LINUX, UInt(1))


def _epoll_doorbell_wake(ctx: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    comptime if CompilationTarget.is_linux():
        var efd_ptr = ctx.unsafe_bitcast[c_int]()
        var efd = efd_ptr[]
        if efd >= 0:
            var one: UInt64 = 1
            _ = external_call["write", c_ssize_t](
                efd,
                Pointer(to=one).unsafe_bitcast[NoneType](),
                c_size_t(8),
            )
            _ = one


def _drain_eventfd(efd: c_int):
    comptime if CompilationTarget.is_linux():
        if efd >= 0:
            var buf: UInt64 = 0
            _ = external_call["read", c_ssize_t](
                efd,
                Pointer(to=buf).unsafe_bitcast[NoneType](),
                c_size_t(8),
            )
            _ = buf


@inline(.always)
def _make_epoll_event(events: UInt32, data: UInt64) -> epoll_event:
    comptime if CompilationTarget.is_x86():
        var ev = epoll_event_x86_64(events, data)
        return rebind[epoll_event](ev).copy()
    else:
        var ev = epoll_event_arm64(events, data)
        return rebind[epoll_event](ev)


@inline(.always)
def _epoll_ev_events(ev: epoll_event) -> UInt32:
    comptime if CompilationTarget.is_x86():
        return rebind[epoll_event_x86_64](ev).events()
    else:
        return rebind[epoll_event_arm64](ev).events()


@inline(.always)
def _epoll_ev_data(ev: epoll_event) -> UInt64:
    comptime if CompilationTarget.is_x86():
        return rebind[epoll_event_x86_64](ev).data()
    else:
        return rebind[epoll_event_arm64](ev).data()


# ===-----------------------------------------------------------------------===#
# Locked Decision 3: Explicit Opt-In Selection & Loud-Fail Policy
# ===-----------------------------------------------------------------------===#


enum LinuxProactorKind(Equatable, TrivialRegisterPassable, Writable):
    """Selected Linux proactor backend."""

    case IO_URING
    case EPOLL

    def write_to(self, mut writer: Some[Writer]):
        match self:
            case .IO_URING:
                writer.write("LinuxProactorKind.IO_URING")
            case .EPOLL:
                writer.write("LinuxProactorKind.EPOLL")


@fieldwise_init
struct LinuxProactorSelection(Copyable, Movable, Writable):
    """Outcome of Linux backend selection under Locked Decision 3."""

    var kind: LinuxProactorKind
    var uring_tier: UringTier
    var diagnostic: String
    var used_explicit_fallback: Bool

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "LinuxProactorSelection(kind=",
            self.kind,
            ", tier=",
            self.uring_tier,
            ", fallback=",
            self.used_explicit_fallback,
            ")",
        )


def select_linux_proactor(
    config: ProactorConfig,
    simulated_setup_err: IoError = IoError.OK,
    kernel_version: LinuxKernelVersion = LinuxKernelVersion(6, 12, 0),
) raises IoError -> LinuxProactorSelection:
    """Evaluates Linux proactor selection policy (LD-3 + 5.15 floor).

    - If `simulated_setup_err == IoError.OK`: validates the Linux 5.15 floor via
      `build_uring_probe_plan` (raising `IoError.NOT_SUPPORTED` if `< 5.15`) and
      selects `IO_URING`.
    - If `simulated_setup_err` is `-EPERM`/`-ENOSYS`/`-EOPNOTSUPP`: fails loudly
      with `IoError.EPOLL_FALLBACK_REQUIRED` unless `config.allow_epoll_fallback`
      is `True` OR `PERNO_ALLOW_EPOLL_FALLBACK=1` is set in the environment.
    """
    if simulated_setup_err == IoError.OK:
        var plan = build_uring_probe_plan(kernel_version, config)
        return LinuxProactorSelection(
            LinuxProactorKind.IO_URING, plan.tier, String(""), False
        )

    var allowed = handle_uring_init_failure(simulated_setup_err, config)
    if allowed:
        return LinuxProactorSelection(
            LinuxProactorKind.EPOLL,
            UringTier.UNSUPPORTED,
            format_uring_fallback_diagnostic(simulated_setup_err),
            True,
        )
    raise IoError.EPOLL_FALLBACK_REQUIRED


@inline(.always)
def _epoll_pin_ptr[T: AnyType](p: MutPointer[T, MutUnsafeUntrackedOrigin]):
    """Compiler barrier preventing ASAP `lifetime.end` / DSE across syscalls."""
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p.unsafe_bitcast[NoneType]())


def probe_linux_proactor_kind(
    config: ProactorConfig = ProactorConfig(),
) raises IoError -> LinuxProactorKind:
    """Zero-allocation runtime probe selecting `IO_URING` vs `EPOLL` under LD-3.

    Executes a minimal 2-entry `io_uring_setup` syscall and immediately closes
    the returned ring FD — allocating zero 1 MiB rings and constructing no
    proactor state:
    - On Linux: enforces the Linux 5.15 kernel floor (`IoError.NOT_SUPPORTED`
      if older). Returns `LinuxProactorKind.IO_URING` if `io_uring_setup`
      succeeds. On `ENOSYS` / `EPERM` / `EOPNOTSUPP` (e.g. Docker/seccomp),
      returns `LinuxProactorKind.EPOLL` iff `config.allow_epoll_fallback` is
      `True` or `PERNO_ALLOW_EPOLL_FALLBACK=1`; otherwise fails loudly with
      `IoError.EPOLL_FALLBACK_REQUIRED` (LD-3). Other errors are re-raised.
    - On non-Linux targets (e.g. macOS): raises `IoError.NOT_SUPPORTED`.
    """
    comptime if CompilationTarget.is_linux():
        var ver = LinuxKernelVersion.detect()
        if ver.major > 0 and not ver.is_at_least(
            URING_MIN_KERNEL_MAJOR, URING_MIN_KERNEL_MINOR
        ):
            raise IoError.NOT_SUPPORTED

        var params = io_uring_params()
        var params_ptr = Pointer(to=params).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        _epoll_pin_ptr(params_ptr)
        var fd = io_uring_setup(UInt32(2), params_ptr)
        _epoll_pin_ptr(params_ptr)
        _ = params
        if fd >= 0:
            _ = close(fd)
            return LinuxProactorKind.IO_URING

        var err = IoError.from_errno(errno_val())
        if handle_uring_init_failure(err, config):
            return LinuxProactorKind.EPOLL
        raise IoError.EPOLL_FALLBACK_REQUIRED
    else:
        raise IoError.NOT_SUPPORTED


def probe_or_fallback(
    mut uring: IoUringProactor,
    mut epoll: EpollProactor,
    config: ProactorConfig,
    shard_id: Int = 0,
    cpu_id: Int = -1,
    simulated_uring_err: IoError = IoError.OK,
    kernel_version: LinuxKernelVersion = LinuxKernelVersion(6, 12, 0),
) raises IoError -> LinuxProactorSelection:
    """Probes `IoUringProactor` first and activates `EpollProactor` ONLY on explicit opt-in.
    """
    if simulated_uring_err != IoError.OK:
        var sel = select_linux_proactor(
            config, simulated_uring_err, kernel_version
        )
        if sel.kind == LinuxProactorKind.EPOLL:
            epoll.init_for_shard(shard_id, cpu_id)
        return sel^

    comptime if CompilationTarget.is_linux():
        try:
            uring.init_for_shard(shard_id, cpu_id)
            return LinuxProactorSelection(
                LinuxProactorKind.IO_URING, uring.plan.tier, String(""), False
            )
        except err:
            var allowed = handle_uring_init_failure(err, config)
            if allowed:
                epoll.init_for_shard(shard_id, cpu_id)
                return LinuxProactorSelection(
                    LinuxProactorKind.EPOLL,
                    UringTier.UNSUPPORTED,
                    format_uring_fallback_diagnostic(err),
                    True,
                )
            raise IoError.EPOLL_FALLBACK_REQUIRED
    else:
        return select_linux_proactor(config, IoError.OK, kernel_version)


# ===-----------------------------------------------------------------------===#
# EpollProactor
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct _EpollProcWaiter(Copyable, Defaultable, Movable):
    var active: Bool
    var pfd: Int32
    var pid: Int32
    var gen: UInt32
    var op: Optional[MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin]]

    def __init__(out self):
        self.active = False
        self.pfd = -1
        self.pid = -1
        self.gen = 0
        self.op = None


struct EpollProactor(Deinitable, not Movable, Proactor):
    """Explicit opt-in Linux `epoll` (`EPOLLET` + `ReadinessAdapter` + `eventfd`).
    """

    comptime Fd = Int32

    var config: ProactorConfig
    var adapter: ReadinessAdapter
    var _epfd: c_int
    var _wakeup_efd: c_int
    var _events: Array[epoll_event, EPOLL_BATCH_CAP]
    var _fd_interest: List[UInt32]
    var _kernel_interest: List[UInt32]
    var _local_park_state: Atomic[UInt8]
    var _using_local_park: Bool
    var _doorbell_bound: Bool
    var _initialized: Bool
    var _init_err: IoError
    var _pwait2_unsupported: Bool
    var _proc_waiters: List[_EpollProcWaiter]

    # Telemetry counters
    var epoll_read_arm_count: Int
    var epoll_write_arm_count: Int
    var epoll_ctl_syscalls: Int
    var epoll_wait_syscalls: Int
    var epoll_pwait2_syscalls: Int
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
        self._epfd = -1
        self._wakeup_efd = -1
        self._events = Array[epoll_event, EPOLL_BATCH_CAP](fill=epoll_event())
        self._fd_interest = List[UInt32]()
        self._fd_interest.resize(256, UInt32(0))
        self._kernel_interest = List[UInt32]()
        self._kernel_interest.resize(256, UInt32(0))
        self._local_park_state = Atomic[UInt8](PARK_RUNNING)
        self._using_local_park = True
        self._doorbell_bound = False
        self._initialized = False
        self._init_err = IoError.OK
        self._pwait2_unsupported = False
        self._proc_waiters = List[_EpollProcWaiter]()

        self.epoll_read_arm_count = 0
        self.epoll_write_arm_count = 0
        self.epoll_ctl_syscalls = 0
        self.epoll_wait_syscalls = 0
        self.epoll_pwait2_syscalls = 0
        self.inline_write_completions = 0
        self.inline_read_completions = 0
        self.inline_accept_completions = 0
        self.doorbell_wake_events = 0

        comptime if CompilationTarget.is_linux():
            self._init_err = self._open_epoll_fds()

    @staticmethod
    def create_checked(
        config: ProactorConfig,
        file_pool_threads: Int = FILE_POOL_DEFAULT_THREADS,
        out proactor: Self,
    ) raises IoError:
        """Creates `EpollProactor` only if LD-3 explicit fallback opt-in is enabled,
        failing loudly if `epoll_create1()` or `eventfd()` fails on Linux."""
        if not should_allow_epoll_fallback(config):
            raise IoError.EPOLL_FALLBACK_REQUIRED
        proactor = Self(config, file_pool_threads)
        comptime if CompilationTarget.is_linux():
            if proactor._epfd < 0:
                var err = (
                    proactor._init_err if proactor._init_err
                    != IoError.OK else IoError.BADF
                )
                raise err

    @inline(.always)
    def init_error(self) -> IoError:
        """Returns `IoError.OK` if `epoll_create1` succeeded, else the captured error.
        """
        return self._init_err

    def ensure_initialized(mut self) raises IoError:
        """Raises loudly if `epoll_create1()` / `eventfd()` failed on Linux."""
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                if self._init_err != IoError.OK:
                    raise self._init_err
                var err = self._open_epoll_fds()
                if err != IoError.OK:
                    self._init_err = err
                    raise err

    @inline(.never)
    def _fail_uninit(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        var err = (
            self._init_err if self._init_err != IoError.OK else IoError.BADF
        )
        run_or_defer(worker, op, err.code, UInt32(0))

    def _open_epoll_fds(mut self) -> IoError:
        comptime if CompilationTarget.is_linux():
            if self._epfd >= 0:
                return IoError.OK
            _ignore_sigpipe_linux_once()
            var ep = epoll_create1(EPOLL_CLOEXEC)
            if ep < 0:
                return IoError.from_errno(errno_val())
            var efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)
            if efd < 0:
                var err = IoError.from_errno(errno_val())
                _ = close(ep)
                return err

            var ev = _make_epoll_event(EPOLLIN | EPOLLET, EPOLL_DOORBELL_DATA)
            var rc = epoll_ctl(
                ep,
                EPOLL_CTL_ADD,
                efd,
                Pointer(to=ev).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            )
            _ = ev
            if rc < 0:
                var err = IoError.from_errno(errno_val())
                _ = close(efd)
                _ = close(ep)
                return err

            self._epfd = ep
            self._wakeup_efd = efd
            self._initialized = True
            return IoError.OK
        else:
            self._initialized = True
            return IoError.OK

    def init_for_shard(
        mut self, shard_id: Int, cpu_id: Int = -1
    ) raises IoError:
        """Initializes `EpollProactor` for a shard (enforcing LD-3 opt-in gate).
        """
        if not should_allow_epoll_fallback(self.config):
            raise IoError.EPOLL_FALLBACK_REQUIRED
        var err = self._open_epoll_fds()
        if err != IoError.OK:
            raise err

    def __deinit__(deinit self):
        comptime if CompilationTarget.is_linux():
            for i in range(len(self._proc_waiters)):
                if (
                    self._proc_waiters[i].active
                    and self._proc_waiters[i].pfd >= 0
                ):
                    if self._epfd >= 0:
                        _ = epoll_ctl(
                            self._epfd,
                            EPOLL_CTL_DEL,
                            self._proc_waiters[i].pfd,
                            None,
                        )
                    _ = close(self._proc_waiters[i].pfd)
                    self._proc_waiters[i].pfd = -1
                    self._proc_waiters[i].active = False
            if self._wakeup_efd >= 0:
                _ = close(self._wakeup_efd)
            if self._epfd >= 0:
                _ = close(self._epfd)

    @inline(.always)
    def epoll_fd(self) -> Int32:
        return Int32(self._epfd)

    @inline(.always)
    def wakeup_fd(self) -> Int32:
        return Int32(self._wakeup_efd)

    @inline(.always)
    def _ensure_doorbell_bound(mut self):
        if not self._doorbell_bound:
            self._doorbell_bound = True
            var park_ptr = Pointer(
                to=self._local_park_state
            ).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            var efd_ctx = (
                Pointer(to=self._wakeup_efd)
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            self.adapter.set_file_doorbell(
                DoorbellHandle(park_ptr, _epoll_doorbell_wake, efd_ctx)
            )

    @inline(.always)
    def configure_stream_socket(mut self, fd: Int32):
        _ = set_nonblocking(fd)
        _ = set_tcp_nodelay(fd, True)
        self.adapter.fd_table.reset_fd(fd)
        if fd >= 0 and Int(fd) < len(self._fd_interest):
            self._fd_interest[Int(fd)] = UInt32(0)
            self._kernel_interest[Int(fd)] = UInt32(0)
        _ = self.adapter.fd_table.ensure_slot(fd, is_listener=False)

    @inline(.always)
    def _sync_counters(mut self):
        self.inline_write_completions = self.adapter.inline_write_completions
        self.inline_read_completions = self.adapter.inline_read_completions
        self.inline_accept_completions = self.adapter.inline_accept_completions

    def _ensure_interest_capacity(mut self, fd: Int32):
        var idx = Int(fd)
        if idx >= len(self._fd_interest):
            var new_len = len(self._fd_interest) * 2
            while new_len <= idx:
                new_len *= 2
            self._fd_interest.resize(new_len, UInt32(0))
            self._kernel_interest.resize(new_len, UInt32(0))

    @inline(.always)
    def _apply_arm_mask(mut self, fd: Int32, mask: UInt8):
        if mask == 0 or fd < 0:
            return
        self._ensure_interest_capacity(fd)
        var idx = Int(fd)
        var prev = self._fd_interest[idx]
        var desired = prev | EPOLLET | EPOLLRDHUP
        if (mask & ReadinessArmMask.ARM_READ.bits) != 0:
            desired |= EPOLLIN
        if (mask & ReadinessArmMask.ARM_WRITE.bits) != 0:
            desired |= EPOLLOUT

        if desired == prev:
            return
        var added = desired & ~prev
        if (added & EPOLLIN) != 0:
            self.epoll_read_arm_count += 1
        if (added & EPOLLOUT) != 0:
            self.epoll_write_arm_count += 1
        self._fd_interest[idx] = desired

        # For non-listener stream sockets, register both EPOLLIN|EPOLLOUT|EPOLLRDHUP|EPOLLET
        # in a single EPOLL_CTL_ADD so subsequent write/read arming requires zero EPOLL_CTL_MOD.
        var kprev = self._kernel_interest[idx]
        var kdesired = desired
        if kprev == 0:
            var is_listener = False
            if case .some(slot) = self.adapter.fd_table.get_slot(fd):
                is_listener = slot[].is_listener
            if not is_listener:
                kdesired |= EPOLLIN | EPOLLOUT
        else:
            kdesired |= kprev
        if kdesired == kprev:
            return
        self._kernel_interest[idx] = kdesired

        comptime if CompilationTarget.is_linux():
            if self._epfd >= 0:
                var op = EPOLL_CTL_ADD if kprev == 0 else EPOLL_CTL_MOD
                var gen = self.adapter.fd_table.slot_gen(fd)
                var packed_data = (UInt64(gen) << 32) | UInt64(UInt32(fd))
                var ev = _make_epoll_event(kdesired, packed_data)
                var rc = epoll_ctl(
                    self._epfd,
                    op,
                    fd,
                    Pointer(to=ev).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ](),
                )
                if rc < 0 and op == EPOLL_CTL_MOD and errno_val() == Int32(2):
                    # FD was closed directly outside `submit_close` and recycled by the kernel.
                    _ = epoll_ctl(
                        self._epfd,
                        EPOLL_CTL_ADD,
                        fd,
                        Pointer(to=ev).unsafe_origin_cast[
                            MutUnsafeUntrackedOrigin
                        ](),
                    )
                    self.epoll_ctl_syscalls += 1
                self.epoll_ctl_syscalls += 1
                _ = ev

    # ===-------------------------------------------------------------------===#
    # Proactor Trait Contract
    # ===-------------------------------------------------------------------===#

    def caps(self) -> KernelCaps:
        var c = KernelCaps()
        c.tier = 4
        return c^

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
        self._using_local_park = False
        self._doorbell_bound = True
        var efd_ctx = (
            Pointer(to=self._wakeup_efd)
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var dh = DoorbellHandle(park_state, _epoll_doorbell_wake, efd_ctx)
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

    def submit_accept_multi(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        listen_fd: Int32,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_accept_multi(op, listen_fd, worker)
        self._apply_arm_mask(listen_fd, mask)

    @inline(.always)
    def submit_recv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_recv(op, fd, buf, len, worker)
        self._apply_arm_mask(fd, mask)

    @inline(.always)
    def submit_recv_buffered(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        bgid: UInt16,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_recv_buffered(op, fd, bgid, worker)
        self._apply_arm_mask(fd, mask)

    @inline(.always)
    def submit_send(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_send(op, fd, buf, len, worker)
        self.inline_write_completions = self.adapter.inline_write_completions
        self._apply_arm_mask(fd, mask)

    @inline(.always)
    def submit_recv_from(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_recv_from(op, fd, msg, worker)
        self._apply_arm_mask(fd, mask)

    @inline(.always)
    def submit_send_to(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        msg: MutPointer[msghdr, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_send_to(op, fd, msg, worker)
        self.inline_write_completions = self.adapter.inline_write_completions
        self._apply_arm_mask(fd, mask)

    @inline(.always)
    def submit_pipe_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_pipe_read(op, fd, buf, len, worker)
        self._apply_arm_mask(fd, mask)

    @inline(.always)
    def submit_pipe_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_pipe_write(op, fd, buf, len, worker)
        self.inline_write_completions = self.adapter.inline_write_completions
        self._apply_arm_mask(fd, mask)

    @inline(.always)
    def submit_writev(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: ImmPointer[iovec, ImmUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_writev(op, fd, iov, iovcnt, worker)
        self.inline_write_completions = self.adapter.inline_write_completions
        self._apply_arm_mask(fd, mask)

    @inline(.always)
    def submit_readv(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        iov: MutPointer[iovec, MutUnsafeUntrackedOrigin],
        iovcnt: Int,
        mut worker: WorkerHandle,
    ):
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_readv(op, fd, iov, iovcnt, worker)
        self._apply_arm_mask(fd, mask)

    def submit_proc_exit(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        pid: Int32,
        mut worker: WorkerHandle,
    ):
        op[].op_kind = OpKind.POLL
        op[].state = OpStateCode.SUBMITTED
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
            if pid <= 0:
                run_or_defer(worker, op, IoError.INVAL.code, 0)
                return
            var pfd = pidfd_open(pid, UInt32(0))
            if pfd < 0:
                var err = IoError.from_errno(errno_val())
                if err.code == Int32(-3):  # ESRCH: child already exited
                    run_or_defer(worker, op, 0, 0)
                else:
                    run_or_defer(worker, op, err.code, 0)
                return
            var slot_idx = -1
            for i in range(len(self._proc_waiters)):
                if not self._proc_waiters[i].active:
                    slot_idx = i
                    break
            if slot_idx < 0:
                slot_idx = len(self._proc_waiters)
                self._proc_waiters.append(_EpollProcWaiter())
            self._proc_waiters[slot_idx].active = True
            self._proc_waiters[slot_idx].pfd = pfd
            self._proc_waiters[slot_idx].pid = pid
            self._proc_waiters[slot_idx].op = Optional(op)
            var gen_tag = self._proc_waiters[slot_idx].gen & UInt32(0x7FFF_FFFF)
            var data = (
                EPOLL_PROC_TAG_BIT
                | (UInt64(gen_tag) << 32)
                | UInt64(UInt32(slot_idx))
            )
            var ev = _make_epoll_event(EPOLLIN | EPOLLONESHOT, data)
            var rc = epoll_ctl(
                self._epfd,
                EPOLL_CTL_ADD,
                pfd,
                Pointer(to=ev).unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            )
            self.epoll_ctl_syscalls += 1
            _ = ev
            if rc < 0:
                var err = IoError.from_errno(errno_val())
                _ = close(pfd)
                self._proc_waiters[slot_idx].active = False
                self._proc_waiters[slot_idx].pfd = -1
                self._proc_waiters[slot_idx].gen += 1
                self._proc_waiters[slot_idx].op = None
                run_or_defer(worker, op, err.code, 0)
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
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        if fd >= 0 and Int(fd) < len(self._fd_interest):
            self._fd_interest[Int(fd)] = UInt32(0)
            self._kernel_interest[Int(fd)] = UInt32(0)
        var mask = self.adapter.submit_connect(
            op, fd, addr_ptr, addr_len, worker
        )
        self._apply_arm_mask(fd, mask)

    def submit_file_read(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_file_read(op, fd, buf, len, offset, worker)

    def submit_file_write(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        fd: Int32,
        buf: ImmPointer[UInt8, ImmUnsafeUntrackedOrigin],
        len: Int,
        offset: Int64,
        mut worker: WorkerHandle,
    ):
        self._ensure_doorbell_bound()
        self.adapter.submit_file_write(op, fd, buf, len, offset, worker)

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
        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                self._fail_uninit(op, worker)
                return
        var mask = self.adapter.submit_poll_fd(op, fd, events, worker)
        self._apply_arm_mask(fd, mask)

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
        # Elide redundant EPOLL_CTL_DEL before close(fd): Linux automatically
        # removes the closed file description from epoll, and `adapter.submit_close`
        # bumps the FdSlot generation so any in-flight event is discarded.
        var idx = Int(fd)
        if idx >= 0 and idx < len(self._fd_interest):
            self._fd_interest[idx] = 0
            self._kernel_interest[idx] = 0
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
                            var pfd = self._proc_waiters[i].pfd
                            self._proc_waiters[i].active = False
                            self._proc_waiters[i].pfd = -1
                            self._proc_waiters[i].gen += 1
                            self._proc_waiters[i].op = None
                            comptime if CompilationTarget.is_linux():
                                if self._epfd >= 0 and pfd >= 0:
                                    _ = epoll_ctl(
                                        self._epfd, EPOLL_CTL_DEL, pfd, None
                                    )
                                if pfd >= 0:
                                    _ = close(pfd)
                            target_op[].res = IoError.CANCELED.code
                            target_op[].flags = 0
                            self.adapter._canceled_ops.push_back(target_op)
                            return
        self.adapter.submit_cancel(target_op)

    # ===-------------------------------------------------------------------===#
    # epoll_wait Harvest & Poll
    # ===-------------------------------------------------------------------===#

    def _process_epoll_events(
        mut self, n_events: Int, mut worker: WorkerHandle
    ) -> Int:
        var dispatched = 0
        var evs = self._events.unsafe_ptr()
        for i in range(n_events):
            ref ev = evs.unsafe_offset(i)[]
            var data = _epoll_ev_data(ev)
            if data == EPOLL_DOORBELL_DATA:
                _drain_eventfd(self._wakeup_efd)
                self.doorbell_wake_events += 1
                continue
            if (data & EPOLL_PROC_TAG_BIT) != 0:
                var slot_idx = Int(data & UInt64(0xFFFF_FFFF))
                var ev_gen = UInt32((data >> 32) & UInt64(0x7FFF_FFFF))
                if slot_idx >= 0 and slot_idx < len(self._proc_waiters):
                    if (
                        self._proc_waiters[slot_idx].active
                        and (
                            self._proc_waiters[slot_idx].gen
                            & UInt32(0x7FFF_FFFF)
                        )
                        == ev_gen
                    ):
                        var pfd = self._proc_waiters[slot_idx].pfd
                        var op_opt = self._proc_waiters[slot_idx].op
                        self._proc_waiters[slot_idx].active = False
                        self._proc_waiters[slot_idx].pfd = -1
                        self._proc_waiters[slot_idx].gen += 1
                        self._proc_waiters[slot_idx].op = None
                        comptime if CompilationTarget.is_linux():
                            if self._epfd >= 0 and pfd >= 0:
                                _ = epoll_ctl(
                                    self._epfd, EPOLL_CTL_DEL, pfd, None
                                )
                            if pfd >= 0:
                                _ = close(pfd)
                        if case .some(op) = op_opt:
                            run_or_defer(worker, op, 0, 0)
                            dispatched += 1
                continue
            var fd = Int32(data & UInt64(0xFFFF_FFFF))
            var ev_gen = UInt32(data >> 32)
            if self.adapter.fd_table.is_stale_event(fd, ev_gen):
                continue
            var ev_bits = _epoll_ev_events(ev)
            var has_error = (ev_bits & (EPOLLERR | EPOLLHUP)) != 0
            var has_eof = (ev_bits & (EPOLLRDHUP | EPOLLHUP)) != 0
            var can_read = (
                ev_bits & (EPOLLIN | EPOLLRDHUP | EPOLLERR | EPOLLHUP)
            ) != 0
            var can_write = (ev_bits & (EPOLLOUT | EPOLLERR | EPOLLHUP)) != 0
            dispatched += self.adapter.on_fd_event(
                fd, can_read, can_write, has_error, worker, Int64(-1), has_eof
            )
        return dispatched

    def harvest_completions(
        mut self, max_events: Int, mut worker: WorkerHandle
    ) -> Int:
        var dispatched = self.adapter.drain_canceled_and_file_completions(
            max_events, worker
        )
        if dispatched >= max_events:
            return dispatched

        comptime if CompilationTarget.is_linux():
            if self._epfd >= 0:
                var rem = max_events - dispatched
                var nev = rem if rem < EPOLL_BATCH_CAP else EPOLL_BATCH_CAP
                if nev < 1:
                    nev = 1
                var ev_ptr = self._events.unsafe_ptr().unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var rc = epoll_wait(self._epfd, ev_ptr, c_int(nev), c_int(0))
                self.epoll_wait_syscalls += 1
                if rc > 0:
                    dispatched += self._process_epoll_events(Int(rc), worker)
                dispatched += self.adapter.drain_canceled_and_file_completions(
                    max_events - dispatched, worker
                )
        return dispatched

    def poll_and_wait(
        mut self, timeout_ns: Optional[UInt64], mut worker: WorkerHandle
    ) -> Int:
        var pre = self.adapter.drain_canceled_and_file_completions(
            EPOLL_BATCH_CAP, worker
        )
        if pre > 0:
            return pre

        comptime if CompilationTarget.is_linux():
            if self._epfd < 0:
                return 0

            var local_park_fence = (
                self._using_local_park and self._doorbell_bound
            )
            if local_park_fence:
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
                        EPOLL_BATCH_CAP, worker
                    )

            var ev_ptr = self._events.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var rc: c_int = 0
            var used_pwait2 = False
            if not self._pwait2_unsupported:
                if case .some(ns) = timeout_ns:
                    if ns > 0:
                        var ts = timespec_t(
                            Int64(ns // 1_000_000_000),
                            Int64(ns % 1_000_000_000),
                        )
                        var ts_ptr = (
                            Pointer(to=ts)
                            .unsafe_mut_cast[False]()
                            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
                        )
                        rc = epoll_pwait2(
                            self._epfd,
                            ev_ptr,
                            c_int(EPOLL_BATCH_CAP),
                            Optional(ts_ptr),
                        )
                        _ = ts
                        if (
                            rc < 0
                            and IoError.from_errno(errno_val()) == IoError.NOSYS
                        ):
                            self._pwait2_unsupported = True
                        else:
                            used_pwait2 = True
                            self.epoll_pwait2_syscalls += 1
                            self.epoll_wait_syscalls += 1

            if not used_pwait2:
                var timeout_ms: c_int = -1
                if case .some(ns) = timeout_ns:
                    if ns == 0:
                        timeout_ms = 0
                    else:
                        var ms = ns // 1_000_000
                        if ms == 0:
                            ms = 1
                        timeout_ms = c_int(ms) if ms < 2_000_000_000 else c_int(
                            2_000_000_000
                        )

                rc = epoll_wait(
                    self._epfd, ev_ptr, c_int(EPOLL_BATCH_CAP), timeout_ms
                )
                self.epoll_wait_syscalls += 1

            if local_park_fence:
                self._local_park_state.store[ordering=.relaxed](PARK_RUNNING)

            var dispatched = 0
            if rc > 0:
                dispatched += self._process_epoll_events(Int(rc), worker)
            dispatched += self.adapter.drain_canceled_and_file_completions(
                EPOLL_BATCH_CAP, worker
            )
            return dispatched
        else:
            return 0
