"""POSIX / Darwin / Linux virtual memory, clock, signal, and errno ABI bindings."""

from std.collections import Array
from std.ffi import (
    c_char,
    c_int,
    c_long,
    c_size_t,
    c_uint,
    external_call,
)
from std.memory import MutOpaquePointer, MutPointer, OpaquePointer
from std.sys import CompilationTarget, align_of, size_of


# ===-----------------------------------------------------------------------===#
# Virtual memory & sysconf constants
# ===-----------------------------------------------------------------------===#

comptime PROT_NONE: c_int = 0
comptime PROT_READ: c_int = 1
comptime PROT_WRITE: c_int = 2
comptime PROT_EXEC: c_int = 4

comptime MAP_SHARED: c_int = 0x0001
comptime MAP_PRIVATE: c_int = 0x0002
comptime MAP_ANONYMOUS: c_int = 0x1000 if CompilationTarget.is_macos() else 0x0020
comptime MAP_ANON: c_int = MAP_ANONYMOUS
comptime MAP_FAILED_ADDR: UInt = ~UInt(0)

comptime MADV_NORMAL: c_int = 0
comptime MADV_RANDOM: c_int = 1
comptime MADV_SEQUENTIAL: c_int = 2
comptime MADV_WILLNEED: c_int = 3
comptime MADV_DONTNEED: c_int = 4
comptime MADV_FREE: c_int = 5 if CompilationTarget.is_macos() else 8
comptime MADV_HUGEPAGE: c_int = 0 if CompilationTarget.is_macos() else 14

comptime _SC_PAGESIZE: c_int = 29 if CompilationTarget.is_macos() else 30
comptime _SC_NPROCESSORS_ONLN: c_int = 58 if CompilationTarget.is_macos() else 84

# ===-----------------------------------------------------------------------===#
# Clock constants
# ===-----------------------------------------------------------------------===#

comptime CLOCK_REALTIME: c_int = 0
comptime CLOCK_MONOTONIC: c_int = 6 if CompilationTarget.is_macos() else 1
comptime CLOCK_UPTIME_RAW: c_int = 8 if CompilationTarget.is_macos() else 1

# ===-----------------------------------------------------------------------===#
# Signal ABI constants & OS-divergent structs
# ===-----------------------------------------------------------------------===#

comptime SIGSEGV: c_int = 11
comptime SIGBUS: c_int = 10 if CompilationTarget.is_macos() else 7

comptime SA_ONSTACK: c_int = 0x0001 if CompilationTarget.is_macos() else 0x08000000
comptime SA_RESTART: c_int = 0x0002 if CompilationTarget.is_macos() else 0x10000000
comptime SA_SIGINFO: c_int = 0x0040 if CompilationTarget.is_macos() else 0x00000004

comptime SS_ONSTACK: c_int = 0x0001 if CompilationTarget.is_macos() else 1
comptime SS_DISABLE: c_int = 0x0004 if CompilationTarget.is_macos() else 2

comptime MINSIGSTKSZ_BYTES: Int = 32768 if CompilationTarget.is_macos() else 2048
comptime SIGSTKSZ_BYTES: Int = 131072 if CompilationTarget.is_macos() else 32768

comptime RUSAGE_SELF: c_int = 0


@fieldwise_init
struct timespec_t(Defaultable, TrivialRegisterPassable):
    """POSIX `struct timespec` (16 bytes, align 8)."""

    var tv_sec: Int64
    var tv_nsec: Int64

    def __init__(out self):
        self.tv_sec = 0
        self.tv_nsec = 0


@fieldwise_init
struct mach_timebase_info_t(Defaultable, TrivialRegisterPassable):
    """Darwin `struct mach_timebase_info` (8 bytes, align 4)."""

    var numer: UInt32
    var denom: UInt32

    def __init__(out self):
        self.numer = 0
        self.denom = 0


@fieldwise_init
struct timeval_t(Defaultable, TrivialRegisterPassable):
    """OS-matched `struct timeval` (16 bytes, align 8)."""

    var tv_sec: Int64
    var tv_usec: Int64  # On macOS 64-bit: int32 + 4B tail padding -> 8B slot

    def __init__(out self):
        self.tv_sec = 0
        self.tv_usec = 0


@fieldwise_init
struct rusage_t(Defaultable, TrivialRegisterPassable):
    """POSIX `struct rusage` (144 bytes on LP64, align 8)."""

    var ru_utime: timeval_t
    var ru_stime: timeval_t
    var ru_maxrss: Int64
    var ru_ixrss: Int64
    var ru_idrss: Int64
    var ru_isrss: Int64
    var ru_minflt: Int64
    var ru_majflt: Int64
    var ru_nswap: Int64
    var ru_inblock: Int64
    var ru_oublock: Int64
    var ru_msgsnd: Int64
    var ru_msgrcv: Int64
    var ru_nsignals: Int64
    var ru_nvcsw: Int64
    var ru_nivcsw: Int64

    def __init__(out self):
        self.ru_utime = timeval_t()
        self.ru_stime = timeval_t()
        self.ru_maxrss = 0
        self.ru_ixrss = 0
        self.ru_idrss = 0
        self.ru_isrss = 0
        self.ru_minflt = 0
        self.ru_majflt = 0
        self.ru_nswap = 0
        self.ru_inblock = 0
        self.ru_oublock = 0
        self.ru_msgsnd = 0
        self.ru_msgrcv = 0
        self.ru_nsignals = 0
        self.ru_nvcsw = 0
        self.ru_nivcsw = 0


struct sigset_macos_t(Defaultable, TrivialRegisterPassable):
    """Darwin `sigset_t` (4 bytes, align 4)."""

    var bits: UInt32

    def __init__(out self):
        self.bits = 0


struct sigset_linux_t(Copyable, Defaultable, Movable):
    """Linux glibc `sigset_t` (128 bytes, align 8)."""

    var val: Array[UInt64, 16]

    def __init__(out self):
        self.val = Array[UInt64, 16](fill=0)


comptime sigset_t = sigset_macos_t if CompilationTarget.is_macos() else sigset_linux_t


@fieldwise_init
struct stack_macos_t(Defaultable, Movable):
    """Darwin `stack_t`: `(ss_sp, ss_size, ss_flags)` (24 bytes, align 8)."""

    var ss_sp: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var ss_size: c_size_t
    var ss_flags: c_int

    def __init__(out self):
        self.ss_sp = None
        self.ss_size = 0
        self.ss_flags = 0


@fieldwise_init
struct stack_linux_t(Defaultable, Movable):
    """Linux `stack_t`: `(ss_sp, ss_flags, ss_size)` (24 bytes, align 8)."""

    var ss_sp: Optional[MutOpaquePointer[MutUntrackedOrigin]]
    var ss_flags: c_int
    var ss_size: c_size_t

    def __init__(out self):
        self.ss_sp = None
        self.ss_flags = 0
        self.ss_size = 0


comptime stack_t = stack_macos_t if CompilationTarget.is_macos() else stack_linux_t


@fieldwise_init
struct sigaction_macos_t(Defaultable, TrivialRegisterPassable):
    """Darwin `struct sigaction`: 16 bytes, align 8."""

    var handler: UInt
    var sa_mask: sigset_macos_t
    var sa_flags: c_int

    def __init__(out self):
        self.handler = 0
        self.sa_mask = sigset_macos_t()
        self.sa_flags = 0


@fieldwise_init
struct sigaction_linux_t(Copyable, Defaultable, Movable):
    """Linux `struct sigaction`: 152 bytes, align 8."""

    var handler: UInt
    var sa_mask: sigset_linux_t
    var sa_flags: c_int
    var _pad: c_int
    var sa_restorer: UInt

    def __init__(out self):
        self.handler = 0
        self.sa_mask = sigset_linux_t()
        self.sa_flags = 0
        self._pad = 0
        self.sa_restorer = 0


comptime sigaction_t = sigaction_macos_t if CompilationTarget.is_macos() else sigaction_linux_t


# ===-----------------------------------------------------------------------===#
# Guarded POSIX / Darwin / Linux external calls
# ===-----------------------------------------------------------------------===#


@inline(.always)
def errno_val() -> Int32:
    """Returns the thread-local C `errno` value on POSIX platforms."""
    comptime if CompilationTarget.is_macos():
        return external_call[
            "__error", MutPointer[c_int, MutUntrackedOrigin]
        ]()[]
    elif CompilationTarget.is_linux():
        return external_call[
            "__errno_location", MutPointer[c_int, MutUntrackedOrigin]
        ]()[]
    else:
        return 0


@inline(.always)
def set_errno_val(err: Int32):
    """Sets the thread-local C `errno` value on POSIX platforms."""
    comptime if CompilationTarget.is_macos():
        external_call[
            "__error", MutPointer[c_int, MutUntrackedOrigin]
        ]()[] = err
    elif CompilationTarget.is_linux():
        external_call[
            "__errno_location", MutPointer[c_int, MutUntrackedOrigin]
        ]()[] = err


@inline(.always)
def mmap(
    addr: Optional[MutOpaquePointer[MutUntrackedOrigin]],
    length: Int,
    prot: c_int,
    flags: c_int,
    fd: c_int,
    offset: Int64,
) -> Optional[MutOpaquePointer[MutUntrackedOrigin]]:
    """POSIX `mmap`; returns `None` on failure (`MAP_FAILED`)."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var raw = external_call["mmap", UInt](
            addr, c_size_t(length), prot, flags, fd, offset
        )
        if raw == MAP_FAILED_ADDR or raw == 0:
            return None
        return MutOpaquePointer[MutUntrackedOrigin](
            unsafe_from_address=Int(raw)
        )
    else:
        return None


@inline(.always)
def munmap(addr: MutOpaquePointer[MutUntrackedOrigin], length: Int) -> c_int:
    """POSIX `munmap`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["munmap", c_int](addr, c_size_t(length))
    else:
        return -1


@inline(.always)
def mprotect(
    addr: MutOpaquePointer[MutUntrackedOrigin], length: Int, prot: c_int
) -> c_int:
    """POSIX `mprotect`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["mprotect", c_int](addr, c_size_t(length), prot)
    else:
        return -1


@inline(.always)
def madvise(
    addr: MutOpaquePointer[MutUntrackedOrigin], length: Int, advice: c_int
) -> c_int:
    """POSIX `madvise`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["madvise", c_int](addr, c_size_t(length), advice)
    else:
        return -1


@inline(.always)
def sysconf(name: c_int) -> Int:
    """POSIX `sysconf`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return Int(external_call["sysconf", c_long](name))
    else:
        return -1


@inline(.always)
def clock_gettime(clk_id: c_int, tp: MutPointer[timespec_t, _]) -> c_int:
    """POSIX `clock_gettime`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["clock_gettime", c_int](clk_id, tp)
    else:
        return -1


@inline(.always)
def clock_gettime_nsec_np(clk_id: c_int) -> UInt64:
    """Darwin `clock_gettime_nsec_np`; falls back to `clock_gettime` on Linux.
    """
    comptime if CompilationTarget.is_macos():
        return external_call["clock_gettime_nsec_np", UInt64](clk_id)
    elif CompilationTarget.is_linux():
        var ts = timespec_t()
        if clock_gettime(clk_id, Pointer(to=ts)) == 0:
            return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
        return 0
    else:
        return 0


@inline(.always)
def mach_timebase_info(info: MutPointer[mach_timebase_info_t, _]) -> c_int:
    """Darwin `mach_timebase_info`; returns -1 on non-macOS."""
    comptime if CompilationTarget.is_macos():
        return external_call["mach_timebase_info", c_int](info)
    else:
        return -1


@inline(.always)
def mach_absolute_time() -> UInt64:
    """Darwin `mach_absolute_time`; returns 0 on non-macOS."""
    comptime if CompilationTarget.is_macos():
        return external_call["mach_absolute_time", UInt64]()
    else:
        return 0


@inline(.always)
def sysctlbyname(
    name: StaticString,
    oldp: MutOpaquePointer[_],
    oldlenp: MutPointer[c_size_t, _],
) -> c_int:
    """Darwin `sysctlbyname` read-only query; returns -1 on non-macOS."""
    comptime if CompilationTarget.is_macos():
        var name_str = String(name)
        var null_ptr = Optional[MutOpaquePointer[MutUntrackedOrigin]]()
        return external_call["sysctlbyname", c_int](
            name_str.as_c_string_span(),
            oldp,
            oldlenp,
            null_ptr,
            c_size_t(0),
        )
    else:
        return -1


@inline(.always)
def sigaltstack(
    ss: Optional[MutPointer[stack_t, MutUntrackedOrigin]],
    old_ss: Optional[MutPointer[stack_t, MutUntrackedOrigin]],
) -> c_int:
    """POSIX `sigaltstack`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["sigaltstack", c_int](ss, old_ss)
    else:
        return -1


@inline(.always)
def sigaction(
    signum: c_int,
    act: Optional[MutPointer[sigaction_t, MutUntrackedOrigin]],
    oldact: Optional[MutPointer[sigaction_t, MutUntrackedOrigin]],
) -> c_int:
    """POSIX `sigaction`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["sigaction", c_int](signum, act, oldact)
    else:
        return -1


@inline(.always)
def getpid() -> c_int:
    """POSIX `getpid`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["getpid", c_int]()
    else:
        return 0


@inline(.always)
def getrusage(who: c_int, usage: MutPointer[rusage_t, _]) -> c_int:
    """POSIX `getrusage`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["getrusage", c_int](who, usage)
    else:
        return -1


def verify_posix_abi():
    """Compile-time assertions verifying POSIX / Darwin / Linux struct layouts.
    """
    comptime assert size_of[timespec_t]() == 16
    comptime assert align_of[timespec_t]() == 8
    comptime assert size_of[mach_timebase_info_t]() == 8
    comptime assert align_of[mach_timebase_info_t]() == 4
    comptime assert size_of[timeval_t]() == 16
    comptime assert align_of[timeval_t]() == 8
    comptime assert size_of[rusage_t]() == 144
    comptime assert align_of[rusage_t]() == 8
    comptime assert size_of[sigset_macos_t]() == 4
    comptime assert align_of[sigset_macos_t]() == 4
    comptime assert size_of[sigset_linux_t]() == 128
    comptime assert align_of[sigset_linux_t]() == 8
    comptime assert size_of[stack_macos_t]() == 24
    comptime assert align_of[stack_macos_t]() == 8
    comptime assert size_of[stack_linux_t]() == 24
    comptime assert align_of[stack_linux_t]() == 8
    comptime assert size_of[sigaction_macos_t]() == 16
    comptime assert align_of[sigaction_macos_t]() == 8
    comptime assert size_of[sigaction_linux_t]() == 152
    comptime assert align_of[sigaction_linux_t]() == 8
    comptime if CompilationTarget.is_macos():
        comptime assert size_of[sigset_t]() == 4
        comptime assert size_of[sigaction_t]() == 16
        comptime assert SIGSTKSZ_BYTES == 131072
    else:
        comptime assert size_of[sigset_t]() == 128
        comptime assert size_of[sigaction_t]() == 152
        comptime assert SIGSTKSZ_BYTES == 32768
