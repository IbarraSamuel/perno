"""OS-native async signal delivery (`kqueue` `EVFILT_SIGNAL` on macOS, `signalfd` + self-pipe on Linux).

Provides:
  - Per-OS signal constants (`SIGHUP`, `SIGINT`, `SIGTERM`, `SIGUSR1`, `SIGUSR2`)
  - POSIX signal mask / delivery bindings (`sigemptyset`, `sigaddset`,
    `pthread_sigmask`, `signalfd`, `kill`, `getpid`, `pthread_kill`)
  - `SignalSet` value type and thread mask helpers (`block_signals_current_thread`,
    `unblock_signals_current_thread`)
  - `SignalWatcher` (`not Movable`) owning OS resources and restoring prior
    `sigaction` dispositions in `__deinit__`:
    - macOS: private `kqueue()` with `EVFILT_SIGNAL` (plus `SIG_IGN` so default
      actions cannot terminate the process; XNU still delivers `EVFILT_SIGNAL`
      for ignored process-directed signals) and `EVFILT_USER` for thread-safe
      `wake()`.
    - Linux: `signalfd(SFD_NONBLOCK | SFD_CLOEXEC)` for blocked signals, a
      non-blocking `O_CLOEXEC` self-pipe fed by an async-signal-safe `sigaction`
      handler (reading its write FD from an LLVM zero-initialized static atomic
      slot so signals landing on unblocked threads such as Mojo runtime threads
      are still captured safely), and an `eventfd` for `wake()`, multiplexed
      with `poll()`.
"""

from std.atomic import Atomic
from std.collections import Array
from std.collections.string.string_span import _get_kgen_string
from std.ffi import c_int, c_size_t, c_ssize_t, c_uint, external_call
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
from std.sys import CompilationTarget, align_of, inlined_assembly, size_of

from perno.core.error import IoError
from perno.sys.arch import cpu_relax
from perno.sys.linux_epoll import EFD_CLOEXEC, EFD_NONBLOCK, eventfd
from perno.sys.macos_kqueue import (
    EV_ADD,
    EV_CLEAR,
    EV_ENABLE,
    EV_ERROR,
    EVFILT_SIGNAL,
    EVFILT_USER,
    KEVENT_FLAG_IMMEDIATE,
    KEVENT_FLAG_NONE,
    NOTE_FFNOP,
    NOTE_TRIGGER,
    kevent64,
    kevent64_s,
    kqueue,
    timespec_c,
)
from perno.sys.posix import (
    CLOCK_MONOTONIC,
    SA_RESTART,
    clock_gettime_nsec_np,
    errno_val,
    getpid,
    set_errno_val,
    sigaction,
    sigaction_linux_t,
    sigaction_macos_t,
    sigaction_t,
    sigset_linux_t,
    sigset_macos_t,
    sigset_t,
)
from perno.sys.socket import O_CLOEXEC, O_NONBLOCK, close, fcntl


# ===-----------------------------------------------------------------------===#
# Signal number & mask constants (per-OS)
# ===-----------------------------------------------------------------------===#

comptime SIGHUP: c_int = 1
comptime SIGINT: c_int = 2
comptime SIGTERM: c_int = 15
comptime SIGUSR1: c_int = 30 if CompilationTarget.is_macos() else 10
comptime SIGUSR2: c_int = 31 if CompilationTarget.is_macos() else 12

comptime SIG_BLOCK: c_int = 1 if CompilationTarget.is_macos() else 0
comptime SIG_UNBLOCK: c_int = 2 if CompilationTarget.is_macos() else 1
comptime SIG_SETMASK: c_int = 3 if CompilationTarget.is_macos() else 2

comptime SIG_DFL: UInt = 0
comptime SIG_IGN: UInt = 1

comptime SFD_NONBLOCK: c_int = 0x00800
comptime SFD_CLOEXEC: c_int = 0x80000

comptime _MAX_OS_SIGNAL: Int = 31 if CompilationTarget.is_macos() else 64
comptime _EINTR_ERRNO: Int32 = 4
comptime _POLLIN: Int16 = 0x0001
comptime _F_SETFD: c_int = 2
comptime _FD_CLOEXEC: c_int = 1
comptime _WAKE_USER_IDENT: UInt64 = 0x5045524E_57414B45
comptime _ZERO_U64: UInt64 = 0
comptime _SIG_WATCHER_MAX_SLOTS: Int = 16
comptime _SIG_TABLE_MAX_SIGS: Int = 64


# ===-----------------------------------------------------------------------===#
# ABI structs & compiler barrier
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _pin_ptr[T: AnyType](p: MutPointer[T, MutUnsafeUntrackedOrigin]):
    """Compiler barrier preventing Mojo ASAP `lifetime.end` / LLVM DSE across syscalls.
    """
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p.unsafe_bitcast[NoneType]())


struct signalfd_siginfo_t(Copyable, Defaultable, Movable):
    """Linux `struct signalfd_siginfo` (128 bytes, align 8)."""

    var ssi_signo: UInt32
    var ssi_errno: Int32
    var _rest: Array[UInt64, 15]

    def __init__(out self):
        self.ssi_signo = 0
        self.ssi_errno = 0
        self._rest = Array[UInt64, 15](fill=0)


@fieldwise_init
struct _PollFd(Defaultable, TrivialRegisterPassable):
    """POSIX `struct pollfd` (8 bytes, align 4)."""

    var fd: c_int
    var events: Int16
    var revents: Int16

    def __init__(out self):
        self.fd = -1
        self.events = 0
        self.revents = 0


# ===-----------------------------------------------------------------------===#
# Process-wide Multi-Watcher Registry (Async-Signal-Safe Pipe Slots + Sigaction Refcounts)
# ===-----------------------------------------------------------------------===#


struct _SigWatcherRegistry(not Movable):
    """Process-wide signal watcher table supporting out-of-order open/drop.

    - `pipe_wfds` / `pipe_masks`: lock-free 16-slot dispatch table read by
      `_linux_signal_handler` (zero locks, zero allocations in signal context).
    - `reg_lock`: serializes `SignalWatcher.open()` / `_cleanup()` only (never
      acquired from signal handlers).
    - `sig_refcounts` / `sig_orig_actions`: per-signal active watcher refcounts
      so dropping watcher A out of order while watcher B still watches the same
      signal preserves the armed disposition until the last watcher closes.
    """

    var reg_lock: Atomic[UInt8]
    var pipe_wfds: Array[UInt64, _SIG_WATCHER_MAX_SLOTS]
    var pipe_masks: Array[UInt64, _SIG_WATCHER_MAX_SLOTS]
    var sig_refcounts: Array[UInt32, _SIG_TABLE_MAX_SIGS]
    var sig_orig_actions: Array[sigaction_t, _SIG_TABLE_MAX_SIGS]

    def __init__(out self):
        self.reg_lock = Atomic[UInt8](UInt8(0))
        self.pipe_wfds = Array[UInt64, _SIG_WATCHER_MAX_SLOTS](fill=UInt64(0))
        self.pipe_masks = Array[UInt64, _SIG_WATCHER_MAX_SLOTS](fill=UInt64(0))
        self.sig_refcounts = Array[UInt32, _SIG_TABLE_MAX_SIGS](fill=UInt32(0))
        self.sig_orig_actions = Array[sigaction_t, _SIG_TABLE_MAX_SIGS](
            fill=sigaction_t()
        )

    @inline(.always)
    def _wfd_atomic(
        mut self, idx: Int
    ) -> MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin]:
        return (
            Pointer(to=self.pipe_wfds[idx])
            .unsafe_bitcast[Atomic[UInt64]]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    @inline(.always)
    def _mask_atomic(
        mut self, idx: Int
    ) -> MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin]:
        return (
            Pointer(to=self.pipe_masks[idx])
            .unsafe_bitcast[Atomic[UInt64]]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )

    def lock(mut self):
        while True:
            var expected = UInt8(0)
            if self.reg_lock.compare_exchange[
                success_ordering=.acquire, failure_ordering=.relaxed
            ](expected, UInt8(1)):
                return
            while self.reg_lock.load[ordering=.relaxed]() != 0:
                cpu_relax()

    def unlock(mut self):
        self.reg_lock.store[ordering=.release](UInt8(0))

    def claim_pipe_slot(mut self, wfd: c_int, sig_mask: UInt64) -> Int:
        """Claims a free async-signal-safe pipe slot for `(wfd, sig_mask)`."""
        var encoded = UInt64(wfd) + 1
        for i in range(_SIG_WATCHER_MAX_SLOTS):
            var expected = UInt64(0)
            if self._wfd_atomic(i)[].compare_exchange[
                success_ordering=.acquire_release, failure_ordering=.relaxed
            ](expected, encoded):
                self._mask_atomic(i)[].store[ordering=.release](sig_mask)
                return i
        return -1

    def release_pipe_slot(mut self, slot_idx: Int):
        """Releases `slot_idx` without disturbing any other active watcher slot.
        """
        if slot_idx < 0 or slot_idx >= _SIG_WATCHER_MAX_SLOTS:
            return
        self._mask_atomic(slot_idx)[].store[ordering=.release](UInt64(0))
        self._wfd_atomic(slot_idx)[].store[ordering=.release](UInt64(0))


@inline(.never)
def _sig_registry_ptr_slot() -> (
    MutPointer[Atomic[UInt64], MutUnsafeUntrackedOrigin]
):
    """Process-wide zero-initialized BSS slot holding `_SigWatcherRegistry*`."""
    var raw = Pointer[UInt64, MutUnsafeUntrackedOrigin](
        kgen_pointer=__mlir_op.`pop.global_alloc`[
            name=_get_kgen_string["_perno_sig_watcher_registry"](),
            count=Int(1).__mlir_index__(),
            _type=Pointer[
                UInt64, MutUnsafeUntrackedOrigin
            ]._mlir_kgen_pointer_type,
            alignment=align_of[UInt64]().__mlir_index__(),
            initializer=_ZERO_U64,
        ]()
    )
    return raw.unsafe_bitcast[Atomic[UInt64]]()


def _get_or_init_sig_registry() -> (
    MutPointer[_SigWatcherRegistry, MutUnsafeUntrackedOrigin]
):
    var slot = _sig_registry_ptr_slot()
    var existing = slot[].load[ordering=.acquire]()
    if existing != 0:
        return MutPointer[_SigWatcherRegistry, MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(existing)
        )
    var mem = alloc(Layout[_SigWatcherRegistry](length=1))
    var ptr = mem^.unsafe_leak().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    def _mk_reg() -> _SigWatcherRegistry:
        return _SigWatcherRegistry()

    ptr.unsafe_write(init_with=_mk_reg)
    var expected = UInt64(0)
    var cand = UInt64(Int(ptr))
    if slot[].compare_exchange[
        success_ordering=.acquire_release, failure_ordering=.acquire
    ](expected, cand):
        return ptr
    ptr.unsafe_deinit_pointee()
    dealloc(
        Allocation(
            unsafe_owned_ptr=ptr,
            layout=Layout[_SigWatcherRegistry](length=1),
        )
    )
    return MutPointer[_SigWatcherRegistry, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(expected)
    )


def _linux_signal_handler(sig: c_int):
    """Async-signal-safe Linux fallback handler for unblocked threads.

    Dispatches the 1-byte signal number to every active watcher slot whose
    `pipe_masks[i]` includes `sig`, preserving thread-local `errno`.
    """
    comptime if CompilationTarget.is_linux():
        var reg_addr = _sig_registry_ptr_slot()[].load[ordering=.acquire]()
        if reg_addr != 0 and sig > 0 and Int(sig) <= _SIG_TABLE_MAX_SIGS:
            var saved_err = errno_val()
            var reg = MutPointer[_SigWatcherRegistry, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(reg_addr)
            )
            var bit = UInt64(1) << UInt64(sig - 1)
            var sig_byte = UInt8(sig)
            var b_ptr = Pointer(to=sig_byte).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            _pin_ptr(b_ptr)
            for i in range(_SIG_WATCHER_MAX_SLOTS):
                var mask = reg[]._mask_atomic(i)[].load[ordering=.acquire]()
                if (mask & bit) != 0:
                    var encoded = (
                        reg[]._wfd_atomic(i)[].load[ordering=.acquire]()
                    )
                    if encoded != 0:
                        var wfd = c_int(encoded - 1)
                        _ = external_call["write", c_ssize_t](
                            wfd,
                            b_ptr.unsafe_bitcast[NoneType](),
                            c_size_t(1),
                        )
            _pin_ptr(b_ptr)
            _ = sig_byte
            set_errno_val(saved_err)


# ===-----------------------------------------------------------------------===#
# Low-level POSIX / Linux signal syscall wrappers
# ===-----------------------------------------------------------------------===#


@inline(.always)
def sigemptyset(set: MutPointer[sigset_t, _]):
    """Zero-initializes an OS `sigset_t`."""
    comptime if CompilationTarget.is_macos():
        var m = set.unsafe_bitcast[sigset_macos_t]()
        m[].bits = UInt32(0)
    else:
        var l = set.unsafe_bitcast[sigset_linux_t]()
        for i in range(16):
            l[].val[i] = UInt64(0)


@inline(.always)
def sigaddset(set: MutPointer[sigset_t, _], sig: c_int) -> Bool:
    """Sets bit `sig` in an OS `sigset_t`; returns `False` if out of range."""
    var n = Int(sig)
    comptime if CompilationTarget.is_macos():
        if n < 1 or n > 31:
            return False
        var m = set.unsafe_bitcast[sigset_macos_t]()
        m[].bits |= UInt32(1) << UInt32(n - 1)
        return True
    else:
        if n < 1 or n > 64:
            return False
        var l = set.unsafe_bitcast[sigset_linux_t]()
        l[].val[0] |= UInt64(1) << UInt64(n - 1)
        return True


@inline(.always)
def pthread_sigmask(
    how: c_int,
    set: Optional[ImmPointer[sigset_t, _]],
    oldset: Optional[MutPointer[sigset_t, _]],
) -> c_int:
    """POSIX `pthread_sigmask`; returns 0 on success or positive errno."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_sigmask", c_int](how, set, oldset)
    else:
        return -1


@inline(.always)
def signalfd(
    fd: c_int,
    mask: ImmPointer[sigset_t, _],
    flags: c_int,
) -> c_int:
    """Linux `signalfd(fd, mask, flags)` wrapper; returns -1 on non-Linux."""
    comptime if CompilationTarget.is_linux():
        return external_call["signalfd", c_int](fd, mask, flags)
    else:
        return -1


@inline(.always)
def kill(pid: c_int, sig: c_int) -> c_int:
    """POSIX `kill(pid, sig)`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["kill", c_int](pid, sig)
    else:
        return -1


@inline(.always)
def pthread_kill(thread: UInt, sig: c_int) -> c_int:
    """POSIX `pthread_kill(thread, sig)`; returns 0 on success or errno."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_kill", c_int](thread, sig)
    else:
        return -1


# ===-----------------------------------------------------------------------===#
# SignalSet & current-thread signal mask helpers
# ===-----------------------------------------------------------------------===#


struct SignalSet(Copyable, Defaultable, Equatable, ImplicitlyCopyable, Movable):
    """Compact 64-bit set of POSIX signal numbers (`1..64`)."""

    var _bits: UInt64

    def __init__(out self):
        self._bits = UInt64(0)

    def add(mut self, sig: c_int):
        """Adds `sig` to the set if within `[1, 64]`."""
        var n = Int(sig)
        if n >= 1 and n <= 64:
            self._bits |= UInt64(1) << UInt64(n - 1)

    def remove(mut self, sig: c_int):
        """Removes `sig` from the set if present."""
        var n = Int(sig)
        if n >= 1 and n <= 64:
            self._bits &= ~(UInt64(1) << UInt64(n - 1))

    def contains(self, sig: c_int) -> Bool:
        """Returns `True` iff `sig` is a member of the set."""
        var n = Int(sig)
        if n < 1 or n > 64:
            return False
        return (self._bits & (UInt64(1) << UInt64(n - 1))) != 0

    def is_empty(self) -> Bool:
        """Returns `True` iff the set contains no signals."""
        return self._bits == 0

    def __eq__(self, other: Self) -> Bool:
        return self._bits == other._bits

    @staticmethod
    def shutdown_default() -> Self:
        """Returns the default graceful-shutdown signal set `{SIGINT, SIGTERM, SIGHUP}`.
        """
        var s = Self()
        s.add(SIGINT)
        s.add(SIGTERM)
        s.add(SIGHUP)
        return s

    def union(self, other: Self) -> Self:
        """Returns a new `SignalSet` containing signals from both `self` and `other`.
        """
        var out = Self()
        out._bits = self._bits | other._bits
        return out


def _build_os_sigset(set: SignalSet) -> sigset_t:
    var os_set = sigset_t()
    var os_ptr = Pointer(to=os_set)
    sigemptyset(os_ptr)
    for sig in range(1, _MAX_OS_SIGNAL + 1):
        if set.contains(c_int(sig)):
            _ = sigaddset(os_ptr, c_int(sig))
    return os_set^


def block_signals_current_thread(set: SignalSet) -> Bool:
    """Blocks all signals in `set` on the calling thread via `pthread_sigmask(SIG_BLOCK)`.

    Threads spawned afterwards inherit the blocked signal mask.
    """
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var os_set = _build_os_sigset(set)
        var set_ptr = (
            Pointer(to=os_set)
            .unsafe_bitcast[sigset_t]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var empty_old = Optional[
            MutPointer[sigset_t, MutUnsafeUntrackedOrigin]
        ]()
        _pin_ptr(set_ptr)
        var rc = pthread_sigmask(
            SIG_BLOCK, Optional(set_ptr.as_imm()), empty_old
        )
        _pin_ptr(set_ptr)
        _ = os_set
        return rc == 0
    else:
        return False


def unblock_signals_current_thread(set: SignalSet) -> Bool:
    """Unblocks all signals in `set` on the calling thread via `pthread_sigmask(SIG_UNBLOCK)`.
    """
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var os_set = _build_os_sigset(set)
        var set_ptr = (
            Pointer(to=os_set)
            .unsafe_bitcast[sigset_t]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        )
        var empty_old = Optional[
            MutPointer[sigset_t, MutUnsafeUntrackedOrigin]
        ]()
        _pin_ptr(set_ptr)
        var rc = pthread_sigmask(
            SIG_UNBLOCK, Optional(set_ptr.as_imm()), empty_old
        )
        _pin_ptr(set_ptr)
        _ = os_set
        return rc == 0
    else:
        return False


# ===-----------------------------------------------------------------------===#
# SignalWatcher
# ===-----------------------------------------------------------------------===#


struct SignalWatcher(not Movable):
    """Owns OS signal delivery resources and restores prior `sigaction`s on destruction.

    - macOS: private `kqueue()` with `EVFILT_SIGNAL` + `SIG_IGN` per signal
      (captures process-directed signals like `SIGINT`, `SIGTERM`, `SIGHUP`,
      `kill(getpid(), sig)`) and `EVFILT_USER` for thread-safe `wake()`.
    - Linux: `signalfd(SFD_NONBLOCK | SFD_CLOEXEC)` + async-signal-safe
      `sigaction` fallback self-pipe (for unblocked threads) + `eventfd` for
      `wake()`, multiplexed via `poll()`.
    """

    var _set: SignalSet
    var _kq: c_int
    var _sfd: c_int
    var _wake_efd: c_int
    var _sig_pipe_rfd: c_int
    var _sig_pipe_wfd: c_int
    var _pipe_slot_idx: Int
    var _registered_sigs: List[c_int]
    var _received: Atomic[UInt64]

    def __init__(out self):
        """Constructs an unarmed watcher (call `open(set)` to attach OS signal sources).
        """
        self._set = SignalSet()
        self._kq = -1
        self._sfd = -1
        self._wake_efd = -1
        self._sig_pipe_rfd = -1
        self._sig_pipe_wfd = -1
        self._pipe_slot_idx = -1
        self._registered_sigs = List[c_int]()
        self._received = Atomic[UInt64](UInt64(0))

    def __init__(out self, set: SignalSet) raises IoError:
        self._set = set
        self._kq = -1
        self._sfd = -1
        self._wake_efd = -1
        self._sig_pipe_rfd = -1
        self._sig_pipe_wfd = -1
        self._pipe_slot_idx = -1
        self._registered_sigs = List[c_int]()
        self._received = Atomic[UInt64](UInt64(0))
        self.open(set)

    def open(mut self, set: SignalSet) raises IoError:
        """Arms an unarmed `SignalWatcher` for the signals in `set`."""
        if self.is_open():
            self._cleanup()
        self._set = set
        comptime if CompilationTarget.is_macos():
            self._init_macos(set)
        elif CompilationTarget.is_linux():
            self._init_linux(set)
        else:
            raise IoError.NOT_SUPPORTED

    @inline(.always)
    def is_open(self) -> Bool:
        """Returns `True` if OS signal resources are currently armed."""
        return self._kq >= 0 or self._sfd >= 0

    @inline(.always)
    def watched_signals(self) -> SignalSet:
        """Returns the `SignalSet` currently watched by this watcher."""
        return self._set

    def _init_macos(mut self, set: SignalSet) raises IoError:
        comptime if CompilationTarget.is_macos():
            var kq = kqueue()
            if kq < 0:
                raise IoError.from_errno(errno_val())
            self._kq = kq
            _ = fcntl(kq, _F_SETFD, _FD_CLOEXEC)

            # Register EVFILT_USER for thread-safe wake().
            var wake_ev = kevent64_s(
                ident=_WAKE_USER_IDENT,
                filter=EVFILT_USER,
                flags=EV_ADD | EV_CLEAR,
                fflags=NOTE_FFNOP,
                data=0,
                udata=0,
                ext=Array[UInt64, 2](fill=0),
            )
            var wake_ptr = Pointer(to=wake_ev).unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            var empty_ev = Optional[
                MutPointer[kevent64_s, MutUnsafeUntrackedOrigin]
            ]()
            var empty_to = Optional[
                ImmPointer[timespec_c, ImmUnsafeUntrackedOrigin]
            ]()
            _pin_ptr(wake_ptr)
            var rc = kevent64(
                self._kq,
                Optional(wake_ptr.as_imm()),
                c_int(1),
                empty_ev,
                c_int(0),
                KEVENT_FLAG_IMMEDIATE,
                empty_to,
            )
            _pin_ptr(wake_ptr)
            _ = wake_ev
            if rc < 0:
                var err = IoError.from_errno(errno_val())
                self._cleanup()
                raise err

            # Install SIG_IGN first (refcounted per signal so out-of-order watcher
            # drops keep SIG_IGN armed while any watcher still watches the signal)
            # and attach EVFILT_SIGNAL per requested signal.
            var reg = _get_or_init_sig_registry()
            for sig_i in range(1, 32):
                var sig = c_int(sig_i)
                if not set.contains(sig):
                    continue

                var sig_slot = sig_i - 1
                var sa_err = IoError.OK
                reg[].lock()
                if reg[].sig_refcounts[sig_slot] == UInt32(0):
                    var sa_m = sigaction_macos_t()
                    sa_m.handler = SIG_IGN
                    sa_m.sa_mask = sigset_macos_t()
                    sa_m.sa_flags = c_int(0)
                    var act_ptr = (
                        Pointer(to=sa_m)
                        .unsafe_bitcast[sigaction_t]()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    var old_act = sigaction_t()
                    var old_ptr = (
                        Pointer(to=old_act)
                        .unsafe_bitcast[sigaction_t]()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    _pin_ptr(act_ptr)
                    _pin_ptr(old_ptr)
                    var sa_rc = sigaction(
                        sig, Optional(act_ptr), Optional(old_ptr)
                    )
                    _pin_ptr(act_ptr)
                    _pin_ptr(old_ptr)
                    _ = sa_m
                    if sa_rc != 0:
                        sa_err = IoError.from_errno(errno_val())
                    else:
                        reg[].sig_orig_actions[sig_slot] = rebind[sigaction_t](
                            old_act
                        )
                        reg[].sig_refcounts[sig_slot] = UInt32(1)
                else:
                    reg[].sig_refcounts[sig_slot] += UInt32(1)
                reg[].unlock()

                if sa_err != IoError.OK:
                    self._cleanup()
                    raise sa_err

                self._registered_sigs.append(sig)

                var sig_ev = kevent64_s(
                    ident=UInt64(sig_i),
                    filter=EVFILT_SIGNAL,
                    flags=EV_ADD | EV_ENABLE | EV_CLEAR,
                    fflags=UInt32(0),
                    data=0,
                    udata=0,
                    ext=Array[UInt64, 2](fill=0),
                )
                var sig_ptr = Pointer(to=sig_ev).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _pin_ptr(sig_ptr)
                var krc = kevent64(
                    self._kq,
                    Optional(sig_ptr.as_imm()),
                    c_int(1),
                    empty_ev,
                    c_int(0),
                    KEVENT_FLAG_IMMEDIATE,
                    empty_to,
                )
                _pin_ptr(sig_ptr)
                _ = sig_ev
                if krc < 0:
                    var err = IoError.from_errno(errno_val())
                    self._cleanup()
                    raise err

    def _init_linux(mut self, set: SignalSet) raises IoError:
        comptime if CompilationTarget.is_linux():
            var os_mask = _build_os_sigset(set)
            var mask_ptr = (
                Pointer(to=os_mask)
                .unsafe_bitcast[sigset_t]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
            )
            _pin_ptr(mask_ptr)
            var sfd = signalfd(
                c_int(-1), mask_ptr.as_imm(), SFD_NONBLOCK | SFD_CLOEXEC
            )
            _pin_ptr(mask_ptr)
            _ = os_mask
            if sfd < 0:
                raise IoError.from_errno(errno_val())
            self._sfd = sfd

            var efd = eventfd(c_uint(0), EFD_NONBLOCK | EFD_CLOEXEC)
            if efd < 0:
                var err = IoError.from_errno(errno_val())
                self._cleanup()
                raise err
            self._wake_efd = efd

            var pipe_fds = Array[c_int, 2](fill=c_int(-1))
            var pfds_ptr = pipe_fds.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            _pin_ptr(pfds_ptr)
            var pipe_rc = external_call["pipe2", c_int](
                pfds_ptr, O_NONBLOCK | O_CLOEXEC
            )
            _pin_ptr(pfds_ptr)
            if pipe_rc != 0:
                var err = IoError.from_errno(errno_val())
                self._cleanup()
                raise err
            self._sig_pipe_rfd = pipe_fds[0]
            self._sig_pipe_wfd = pipe_fds[1]
            _ = pipe_fds

            # Claim an independent async-signal-safe pipe slot in the global
            # multi-watcher registry BEFORE installing the fallback sigaction handler.
            var reg = _get_or_init_sig_registry()
            var slot_idx = reg[].claim_pipe_slot(self._sig_pipe_wfd, set._bits)
            if slot_idx < 0:
                self._cleanup()
                raise IoError.NO_BUFS
            self._pipe_slot_idx = slot_idx

            var handler_fn = _linux_signal_handler
            var handler_addr = Pointer(to=handler_fn).unsafe_bitcast[UInt]()[]
            _ = handler_fn

            for sig_i in range(1, 65):
                var sig = c_int(sig_i)
                if not set.contains(sig):
                    continue

                var sig_slot = sig_i - 1
                var sa_err = IoError.OK
                reg[].lock()
                if reg[].sig_refcounts[sig_slot] == UInt32(0):
                    var sa_l = sigaction_linux_t()
                    sa_l.handler = handler_addr
                    sa_l.sa_mask = sigset_linux_t()
                    sa_l.sa_flags = SA_RESTART
                    sa_l._pad = c_int(0)
                    sa_l.sa_restorer = UInt(0)
                    var act_ptr = (
                        Pointer(to=sa_l)
                        .unsafe_bitcast[sigaction_t]()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    var old_act = sigaction_t()
                    var old_ptr = (
                        Pointer(to=old_act)
                        .unsafe_bitcast[sigaction_t]()
                        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                    )
                    _pin_ptr(act_ptr)
                    _pin_ptr(old_ptr)
                    var sa_rc = sigaction(
                        sig, Optional(act_ptr), Optional(old_ptr)
                    )
                    _pin_ptr(act_ptr)
                    _pin_ptr(old_ptr)
                    _ = sa_l
                    if sa_rc != 0:
                        sa_err = IoError.from_errno(errno_val())
                    else:
                        reg[].sig_orig_actions[sig_slot] = old_act^
                        reg[].sig_refcounts[sig_slot] = UInt32(1)
                else:
                    reg[].sig_refcounts[sig_slot] += UInt32(1)
                reg[].unlock()

                if sa_err != IoError.OK:
                    self._cleanup()
                    raise sa_err

                self._registered_sigs.append(sig)

    def _cleanup(mut self):
        comptime if CompilationTarget.is_linux():
            if self._pipe_slot_idx >= 0:
                var reg = _get_or_init_sig_registry()
                reg[].release_pipe_slot(self._pipe_slot_idx)
                self._pipe_slot_idx = -1

            # Drain any pending blocked signals from signalfd before restoring
            # prior dispositions so later unblocks do not trigger stale signals.
            if self._sfd >= 0:
                var info = signalfd_siginfo_t()
                var info_ptr = Pointer(to=info).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                for _ in range(64):
                    _pin_ptr(info_ptr)
                    var n = external_call["read", c_ssize_t](
                        self._sfd,
                        info_ptr.unsafe_bitcast[NoneType](),
                        c_size_t(size_of[signalfd_siginfo_t]()),
                    )
                    _pin_ptr(info_ptr)
                    if Int(n) != size_of[signalfd_siginfo_t]():
                        break
                _ = info

        # Decrement per-signal active watcher refcounts and restore the original
        # sigaction ONLY when the last watcher for that signal closes.
        var n_reg = len(self._registered_sigs)
        if n_reg > 0:
            var reg = _get_or_init_sig_registry()
            reg[].lock()
            for rev in range(n_reg):
                var idx = n_reg - 1 - rev
                var sig = self._registered_sigs[idx]
                var sig_slot = Int(sig) - 1
                if (
                    sig_slot >= 0
                    and sig_slot < _SIG_TABLE_MAX_SIGS
                    and reg[].sig_refcounts[sig_slot] > UInt32(0)
                ):
                    reg[].sig_refcounts[sig_slot] -= UInt32(1)
                    if reg[].sig_refcounts[sig_slot] == UInt32(0):
                        var old_act = reg[].sig_orig_actions[sig_slot].copy()
                        var act_ptr = (
                            Pointer(to=old_act)
                            .unsafe_bitcast[sigaction_t]()
                            .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
                        )
                        _pin_ptr(act_ptr)
                        _ = sigaction(sig, Optional(act_ptr), None)
                        _pin_ptr(act_ptr)
                        _ = old_act
            reg[].unlock()
            self._registered_sigs.clear()

        if self._kq >= 0:
            _ = close(self._kq)
            self._kq = -1
        if self._sfd >= 0:
            _ = close(self._sfd)
            self._sfd = -1
        if self._sig_pipe_rfd >= 0:
            _ = close(self._sig_pipe_rfd)
            self._sig_pipe_rfd = -1
        if self._sig_pipe_wfd >= 0:
            _ = close(self._sig_pipe_wfd)
            self._sig_pipe_wfd = -1
        if self._wake_efd >= 0:
            _ = close(self._wake_efd)
            self._wake_efd = -1

    def __deinit__(deinit self):
        self._cleanup()

    def try_take(mut self) -> c_int:
        """Non-blocking poll: returns signal number, `0` if none pending, or `-1` if woken.
        """
        comptime if CompilationTarget.is_macos():
            return self.wait(0)
        elif CompilationTarget.is_linux():
            return self._try_take_linux()
        else:
            return c_int(0)

    def _try_take_linux(mut self) -> c_int:
        comptime if CompilationTarget.is_linux():
            if self._sfd >= 0:
                var info = signalfd_siginfo_t()
                var info_ptr = Pointer(to=info).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _pin_ptr(info_ptr)
                var n = external_call["read", c_ssize_t](
                    self._sfd,
                    info_ptr.unsafe_bitcast[NoneType](),
                    c_size_t(size_of[signalfd_siginfo_t]()),
                )
                _pin_ptr(info_ptr)
                var signo = info.ssi_signo
                _ = info
                if Int(n) == size_of[signalfd_siginfo_t]() and signo > 0:
                    _ = self._received.fetch_add[ordering=.relaxed](UInt64(1))
                    return c_int(signo)

            if self._sig_pipe_rfd >= 0:
                var sig_byte: UInt8 = 0
                var b_ptr = Pointer(to=sig_byte).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _pin_ptr(b_ptr)
                var n = external_call["read", c_ssize_t](
                    self._sig_pipe_rfd,
                    b_ptr.unsafe_bitcast[NoneType](),
                    c_size_t(1),
                )
                _pin_ptr(b_ptr)
                var b_val = sig_byte
                _ = sig_byte
                if n == 1 and b_val != 0:
                    _ = self._received.fetch_add[ordering=.relaxed](UInt64(1))
                    return c_int(b_val)

            if self._wake_efd >= 0:
                var val: UInt64 = 0
                var v_ptr = Pointer(to=val).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _pin_ptr(v_ptr)
                var n = external_call["read", c_ssize_t](
                    self._wake_efd,
                    v_ptr.unsafe_bitcast[NoneType](),
                    c_size_t(8),
                )
                _pin_ptr(v_ptr)
                var got = val
                _ = val
                if n == 8 and got != 0:
                    return c_int(-1)
        return c_int(0)

    def wait(mut self, timeout_ms: Int) -> c_int:
        """Waits for a watched signal or `wake()`.

        Args:
            timeout_ms: `< 0` waits indefinitely, `0` polls non-blockingly,
                `> 0` waits up to `timeout_ms` milliseconds.

        Returns:
            Positive signal number on signal delivery, `0` on timeout, or `-1`
            when unblocked by `wake()`.
        """
        comptime if CompilationTarget.is_macos():
            return self._wait_macos(timeout_ms)
        elif CompilationTarget.is_linux():
            return self._wait_linux(timeout_ms)
        else:
            return c_int(0)

    def _wait_macos(mut self, timeout_ms: Int) -> c_int:
        comptime if CompilationTarget.is_macos():
            if self._kq < 0:
                return c_int(0)

            var has_deadline = timeout_ms > 0
            var deadline_ns: UInt64 = 0
            if has_deadline:
                deadline_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC) + UInt64(
                    timeout_ms
                ) * UInt64(1_000_000)

            var empty_ch = Optional[
                ImmPointer[kevent64_s, ImmUnsafeUntrackedOrigin]
            ]()

            while True:
                var ev = kevent64_s()
                var ev_ptr = Pointer(to=ev).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var ts = timespec_c(0, 0)
                var ts_ptr = Pointer(to=ts).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var flags: c_uint = KEVENT_FLAG_NONE
                var to_opt = Optional[
                    ImmPointer[timespec_c, ImmUnsafeUntrackedOrigin]
                ]()
                var final_poll = False

                if timeout_ms == 0:
                    flags = KEVENT_FLAG_IMMEDIATE
                    to_opt = Optional(ts_ptr.as_imm())
                    final_poll = True
                elif has_deadline:
                    var now_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC)
                    if now_ns >= deadline_ns:
                        flags = KEVENT_FLAG_IMMEDIATE
                        to_opt = Optional(ts_ptr.as_imm())
                        final_poll = True
                    else:
                        var rem_ns = deadline_ns - now_ns
                        ts = timespec_c(
                            Int64(rem_ns // UInt64(1_000_000_000)),
                            Int64(rem_ns % UInt64(1_000_000_000)),
                        )
                        to_opt = Optional(ts_ptr.as_imm())

                _pin_ptr(ev_ptr)
                _pin_ptr(ts_ptr)
                var rc = kevent64(
                    self._kq,
                    empty_ch,
                    c_int(0),
                    Optional(ev_ptr),
                    c_int(1),
                    flags,
                    to_opt,
                )
                _pin_ptr(ev_ptr)
                _pin_ptr(ts_ptr)
                var ev_filter = ev.filter
                var ev_flags = ev.flags
                var ev_ident = ev.ident
                _ = ev
                _ = ts

                if rc > 0:
                    if (ev_flags & EV_ERROR) != 0:
                        if final_poll:
                            return c_int(0)
                        continue
                    if ev_filter == EVFILT_USER:
                        return c_int(-1)
                    if ev_filter == EVFILT_SIGNAL:
                        _ = self._received.fetch_add[ordering=.relaxed](
                            UInt64(1)
                        )
                        return c_int(ev_ident)
                    if final_poll:
                        return c_int(0)
                    continue

                if rc == 0:
                    return c_int(0)

                if errno_val() == _EINTR_ERRNO:
                    if final_poll:
                        return c_int(0)
                    continue
                return c_int(0)
        return c_int(0)

    def _wait_linux(mut self, timeout_ms: Int) -> c_int:
        comptime if CompilationTarget.is_linux():
            var immediate = self._try_take_linux()
            if immediate != 0 or timeout_ms == 0:
                return immediate

            var has_deadline = timeout_ms > 0
            var deadline_ns: UInt64 = 0
            if has_deadline:
                deadline_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC) + UInt64(
                    timeout_ms
                ) * UInt64(1_000_000)

            while True:
                var poll_ms: c_int = c_int(-1)
                if has_deadline:
                    var now_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC)
                    if now_ns >= deadline_ns:
                        return self._try_take_linux()
                    var rem_ms = (
                        deadline_ns - now_ns + UInt64(999_999)
                    ) // UInt64(1_000_000)
                    if rem_ms > UInt64(2_147_483_647):
                        poll_ms = c_int(2_147_483_647)
                    else:
                        poll_ms = c_int(rem_ms)

                var pfds = Array[_PollFd, 3](fill=_PollFd())
                pfds[0] = _PollFd(self._sfd, _POLLIN, Int16(0))
                pfds[1] = _PollFd(self._sig_pipe_rfd, _POLLIN, Int16(0))
                pfds[2] = _PollFd(self._wake_efd, _POLLIN, Int16(0))
                var pfds_ptr = pfds.unsafe_ptr().unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _pin_ptr(pfds_ptr)
                var rc = external_call["poll", c_int](
                    pfds_ptr.unsafe_bitcast[NoneType](),
                    c_size_t(3),
                    poll_ms,
                )
                _pin_ptr(pfds_ptr)
                _ = pfds

                if rc > 0:
                    var got = self._try_take_linux()
                    if got != 0:
                        return got
                    continue
                if rc == 0:
                    return self._try_take_linux()
                if errno_val() == _EINTR_ERRNO:
                    var got = self._try_take_linux()
                    if got != 0:
                        return got
                    continue
                return c_int(0)
        return c_int(0)

    def wake(self):
        """Thread-safely unblocks a concurrent or subsequent `wait()` with `-1`.
        """
        comptime if CompilationTarget.is_macos():
            if self._kq >= 0:
                var trig = kevent64_s(
                    ident=_WAKE_USER_IDENT,
                    filter=EVFILT_USER,
                    flags=UInt16(0),
                    fflags=NOTE_TRIGGER,
                    data=0,
                    udata=0,
                    ext=Array[UInt64, 2](fill=0),
                )
                var trig_ptr = Pointer(to=trig).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                var empty_ev = Optional[
                    MutPointer[kevent64_s, MutUnsafeUntrackedOrigin]
                ]()
                var empty_to = Optional[
                    ImmPointer[timespec_c, ImmUnsafeUntrackedOrigin]
                ]()
                _pin_ptr(trig_ptr)
                _ = kevent64(
                    self._kq,
                    Optional(trig_ptr.as_imm()),
                    c_int(1),
                    empty_ev,
                    c_int(0),
                    KEVENT_FLAG_IMMEDIATE,
                    empty_to,
                )
                _pin_ptr(trig_ptr)
                _ = trig
        elif CompilationTarget.is_linux():
            if self._wake_efd >= 0:
                var one: UInt64 = 1
                var p = Pointer(to=one).unsafe_origin_cast[
                    MutUnsafeUntrackedOrigin
                ]()
                _pin_ptr(p)
                _ = external_call["write", c_ssize_t](
                    self._wake_efd,
                    p.unsafe_bitcast[NoneType](),
                    c_size_t(8),
                )
                _pin_ptr(p)
                _ = one

    def received_count(self) -> UInt64:
        """Returns the number of OS signals returned by `wait()` / `try_take()`.
        """
        return self._received.load[ordering=.acquire]()


def verify_signal_abi():
    """Compile-time assertions verifying signal ABI constants and struct sizes.
    """
    comptime assert size_of[signalfd_siginfo_t]() == 128
    comptime assert align_of[signalfd_siginfo_t]() == 8
    comptime assert size_of[_PollFd]() == 8
    comptime assert align_of[_PollFd]() == 4
    comptime assert size_of[Atomic[UInt64]]() == size_of[UInt64]()
    comptime assert SIGHUP == 1
    comptime assert SIGINT == 2
    comptime assert SIGTERM == 15
    comptime if CompilationTarget.is_macos():
        comptime assert SIGUSR1 == 30
        comptime assert SIGUSR2 == 31
        comptime assert SIG_BLOCK == 1
        comptime assert SIG_UNBLOCK == 2
        comptime assert SIG_SETMASK == 3
    else:
        comptime assert SIGUSR1 == 10
        comptime assert SIGUSR2 == 12
        comptime assert SIG_BLOCK == 0
        comptime assert SIG_UNBLOCK == 1
        comptime assert SIG_SETMASK == 2
