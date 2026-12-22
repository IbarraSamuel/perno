"""POSIX / Darwin / Linux virtual memory, clock, signal, and errno ABI bindings."""

from std.collections import Array
from std.ffi import (
    c_char,
    c_int,
    c_long,
    c_size_t,
    c_ssize_t,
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

    var ss_sp: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
    var ss_size: c_size_t
    var ss_flags: c_int

    def __init__(out self):
        self.ss_sp = None
        self.ss_size = 0
        self.ss_flags = 0


@fieldwise_init
struct stack_linux_t(Defaultable, Movable):
    """Linux `stack_t`: `(ss_sp, ss_flags, ss_size)` (24 bytes, align 8)."""

    var ss_sp: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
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
            "__error", MutPointer[c_int, MutUnsafeUntrackedOrigin]
        ]()[]
    elif CompilationTarget.is_linux():
        return external_call[
            "__errno_location", MutPointer[c_int, MutUnsafeUntrackedOrigin]
        ]()[]
    else:
        return 0


@inline(.always)
def set_errno_val(err: Int32):
    """Sets the thread-local C `errno` value on POSIX platforms."""
    comptime if CompilationTarget.is_macos():
        external_call[
            "__error", MutPointer[c_int, MutUnsafeUntrackedOrigin]
        ]()[] = err
    elif CompilationTarget.is_linux():
        external_call[
            "__errno_location", MutPointer[c_int, MutUnsafeUntrackedOrigin]
        ]()[] = err


@inline(.always)
def mmap(
    addr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    length: Int,
    prot: c_int,
    flags: c_int,
    fd: c_int,
    offset: Int64,
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    """POSIX `mmap`; returns `None` on failure (`MAP_FAILED`)."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var raw = external_call["mmap", UInt](
            addr, c_size_t(length), prot, flags, fd, offset
        )
        if raw == MAP_FAILED_ADDR or raw == 0:
            return None
        return MutOpaquePointer[MutUnsafeUntrackedOrigin](
            unsafe_from_address=Int(raw)
        )
    else:
        return None


@inline(.always)
def munmap(
    addr: MutOpaquePointer[MutUnsafeUntrackedOrigin], length: Int
) -> c_int:
    """POSIX `munmap`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["munmap", c_int](addr, c_size_t(length))
    else:
        return -1


@inline(.always)
def mprotect(
    addr: MutOpaquePointer[MutUnsafeUntrackedOrigin], length: Int, prot: c_int
) -> c_int:
    """POSIX `mprotect`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["mprotect", c_int](addr, c_size_t(length), prot)
    else:
        return -1


@inline(.always)
def madvise(
    addr: MutOpaquePointer[MutUnsafeUntrackedOrigin], length: Int, advice: c_int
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
        var null_ptr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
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
    ss: Optional[MutPointer[stack_t, MutUnsafeUntrackedOrigin]],
    old_ss: Optional[MutPointer[stack_t, MutUnsafeUntrackedOrigin]],
) -> c_int:
    """POSIX `sigaltstack`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["sigaltstack", c_int](ss, old_ss)
    else:
        return -1


@inline(.always)
def sigaction(
    signum: c_int,
    act: Optional[MutPointer[sigaction_t, MutUnsafeUntrackedOrigin]],
    oldact: Optional[MutPointer[sigaction_t, MutUnsafeUntrackedOrigin]],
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
def pidfd_open(pid: Int32, flags: UInt32 = 0) -> Int32:
    """Linux `pidfd_open(pid, flags)` syscall wrapper (`ENOSYS` on <5.3 kernels).
    """
    comptime if CompilationTarget.is_linux():
        return Int32(
            external_call["syscall", c_int, num_fixed_args=1](
                SYS_pidfd_open, c_long(pid), c_long(flags)
            )
        )
    else:
        return Int32(-1)


@inline(.always)
def getrusage(who: c_int, usage: MutPointer[rusage_t, _]) -> c_int:
    """POSIX `getrusage`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["getrusage", c_int](who, usage)
    else:
        return -1


# ===-----------------------------------------------------------------------===#
# Filesystem ABI: `struct stat`, `dirent`, path syscalls & `sendfile`
# ===-----------------------------------------------------------------------===#

# File type bits of `st_mode` (identical on Darwin and Linux).
comptime S_IFMT: UInt32 = 0o170000
comptime S_IFDIR: UInt32 = 0o040000
comptime S_IFREG: UInt32 = 0o100000
comptime S_IFLNK: UInt32 = 0o120000

comptime AT_FDCWD: c_int = -2 if CompilationTarget.is_macos() else -100
comptime AT_SYMLINK_NOFOLLOW: c_int = (
    0x0020 if CompilationTarget.is_macos() else 0x0100
)
comptime AT_EMPTY_PATH_LINUX: c_int = 0x1000

# Linux generic-ABI (`asm-generic/unistd.h`, aarch64) vs x86_64
# (`arch/x86/entry/syscalls/syscall_64.tbl`) syscall numbers. Raw syscalls
# avoid the glibc < 2.33 `__xstat`/`__fxstat` versioned-symbol trap; the
# kernel `struct stat` is byte-identical to glibc's on both 64-bit ABIs.
comptime _NR_FSTAT: c_long = 5 if CompilationTarget.is_x86() else 80
comptime _NR_NEWFSTATAT: c_long = 262 if CompilationTarget.is_x86() else 79
comptime SYS_pidfd_open: c_long = 434

# `struct stat` byte offsets per OS/arch.
#
# Darwin arm64 (`<sys/stat.h>` `__DARWIN_STRUCT_STAT64`, 64-bit inodes; the
# unsuffixed `stat`/`fstat`/`lstat` symbols use it on arm64), 144 bytes:
#   st_dev i32 @0, st_mode u16 @4, st_nlink u16 @6, st_ino u64 @8,
#   st_uid u32 @16, st_gid u32 @20, st_rdev i32 @24, (pad) @28,
#   st_atimespec @32, st_mtimespec @48, st_ctimespec @64,
#   st_birthtimespec @80, st_size i64 @96, st_blocks i64 @104,
#   st_blksize i32 @112, st_flags u32 @116, st_gen u32 @120,
#   st_lspare i32 @124, st_qspare[2] i64 @128.
#
# Linux x86_64 (glibc `sysdeps/unix/sysv/linux/x86/bits/struct_stat.h`,
# `__x86_64__` branch == kernel `arch/x86/include/uapi/asm/stat.h`), 144 B:
#   st_dev u64 @0, st_ino u64 @8, st_nlink u64 @16, st_mode u32 @24,
#   st_uid u32 @28, st_gid u32 @32, __pad0 i32 @36, st_rdev u64 @40,
#   st_size i64 @48, st_blksize i64 @56, st_blocks i64 @64,
#   st_atim @72, st_mtim @88, st_ctim @104, __glibc_reserved[3] @120.
#
# Linux aarch64 (glibc `sysdeps/unix/sysv/linux/generic/bits/struct_stat.h`
# == kernel `include/uapi/asm-generic/stat.h`), 128 bytes:
#   st_dev u64 @0, st_ino u64 @8, st_mode u32 @16, st_nlink u32 @20,
#   st_uid u32 @24, st_gid u32 @28, st_rdev u64 @32, __pad1 u64 @40,
#   st_size i64 @48, st_blksize i32 @56, __pad2 i32 @60, st_blocks i64 @64,
#   st_atim @72, st_mtim @88, st_ctim @104, __glibc_reserved[2] i32 @120.
comptime STAT_ST_MODE_OFFSET: Int = (
    4 if CompilationTarget.is_macos() else (
        24 if CompilationTarget.is_x86() else 16
    )
)
comptime STAT_ST_MODE_IS_U16: Bool = CompilationTarget.is_macos()
comptime STAT_ST_INO_OFFSET: Int = 8
comptime STAT_ST_SIZE_OFFSET: Int = 96 if CompilationTarget.is_macos() else 48
comptime STAT_ST_MTIME_OFFSET: Int = (
    48 if CompilationTarget.is_macos() else 88
)
comptime STAT_ST_ATIME_OFFSET: Int = (
    32 if CompilationTarget.is_macos() else 72
)
comptime STAT_SIZE_BYTES: Int = (
    144 if CompilationTarget.is_macos() or CompilationTarget.is_x86() else 128
)

# `struct dirent` `d_name` offsets: glibc LP64 (`d_ino` u64, `d_off` i64,
# `d_reclen` u16, `d_type` u8, `d_name` @19); Darwin 64-bit-inode
# (`d_ino` u64, `d_seekoff` u64, `d_reclen` u16, `d_namlen` u16, `d_type` u8,
# `d_name[1024]` @21).
comptime DIRENT_NAME_OFFSET: Int = 21 if CompilationTarget.is_macos() else 19
comptime DIRENT_NAME_MAX: Int = 1024 if CompilationTarget.is_macos() else 256

comptime mode_t = UInt16 if CompilationTarget.is_macos() else UInt32


struct stat_t(Copyable, Defaultable, Movable):
    """Opaque, 8-byte-aligned `struct stat` buffer with per-OS field accessors.

    Stored as 18 raw `u64` words (144 bytes, the largest supported layout) and
    decoded through the audited `STAT_ST_*_OFFSET` constants above, so the
    Mojo field layout never has to mirror three different C structs.
    """

    var _words: Array[UInt64, 18]

    def __init__(out self):
        self._words = Array[UInt64, 18](fill=0)

    @inline(.always)
    def _read[T: TrivialRegisterPassable](self, byte_offset: Int) -> T:
        return (
            Pointer(to=self._words)
            .unsafe_bitcast[UInt8]()
            .unsafe_offset(byte_offset)
            .unsafe_bitcast[T]()[]
        )

    @inline(.always)
    def st_mode(self) -> UInt32:
        comptime if STAT_ST_MODE_IS_U16:
            return UInt32(self._read[UInt16](STAT_ST_MODE_OFFSET))
        else:
            return self._read[UInt32](STAT_ST_MODE_OFFSET)

    @inline(.always)
    def st_ino(self) -> UInt64:
        return self._read[UInt64](STAT_ST_INO_OFFSET)

    @inline(.always)
    def st_size(self) -> Int64:
        return self._read[Int64](STAT_ST_SIZE_OFFSET)

    @inline(.always)
    def st_mtime_sec(self) -> Int64:
        return self._read[Int64](STAT_ST_MTIME_OFFSET)

    @inline(.always)
    def st_mtime_nsec(self) -> Int64:
        return self._read[Int64](STAT_ST_MTIME_OFFSET + 8)

    @inline(.always)
    def st_atime_sec(self) -> Int64:
        return self._read[Int64](STAT_ST_ATIME_OFFSET)

    @inline(.always)
    def st_atime_nsec(self) -> Int64:
        return self._read[Int64](STAT_ST_ATIME_OFFSET + 8)


@inline(.always)
def fstat(fd: c_int, buf: MutPointer[stat_t, _]) -> c_int:
    """POSIX `fstat`; returns 0 or -1 with `errno` set."""
    comptime if CompilationTarget.is_macos():
        return external_call["fstat", c_int](fd, buf)
    elif CompilationTarget.is_linux():
        return external_call["syscall", c_int, num_fixed_args=1](
            _NR_FSTAT, c_long(fd), buf
        )
    else:
        return -1


@inline(.always)
def _stat_at(path: String, buf: MutPointer[stat_t, _], flags: c_int) -> c_int:
    comptime if CompilationTarget.is_macos():
        var p = path
        if flags != 0:
            return external_call["lstat", c_int](p.as_c_string_span(), buf)
        return external_call["stat", c_int](p.as_c_string_span(), buf)
    elif CompilationTarget.is_linux():
        var p = path
        return external_call["syscall", c_int, num_fixed_args=1](
            _NR_NEWFSTATAT,
            c_long(AT_FDCWD),
            p.as_c_string_span(),
            buf,
            c_long(flags),
        )
    else:
        return -1


@inline(.always)
def stat(path: String, buf: MutPointer[stat_t, _]) -> c_int:
    """POSIX `stat` (follows symlinks); returns 0 or -1 with `errno` set."""
    return _stat_at(path, buf, 0)


@inline(.always)
def lstat(path: String, buf: MutPointer[stat_t, _]) -> c_int:
    """POSIX `lstat` (does not follow symlinks); returns 0 or -1 with `errno`.
    """
    return _stat_at(path, buf, AT_SYMLINK_NOFOLLOW)


@inline(.always)
def mkdir(path: String, mode: Int) -> c_int:
    """POSIX `mkdir` (passes `Int` mode to match `std.os.mkdir` and readiness pool).
    """
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["mkdir", c_int](p.as_c_string_span(), mode)
    else:
        return -1


@inline(.always)
def rmdir(path: String) -> c_int:
    """POSIX `rmdir`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["rmdir", c_int](p.as_c_string_span())
    else:
        return -1


@inline(.always)
def unlink(path: String) -> c_int:
    """POSIX `unlink`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call["unlink", c_int](p.as_c_string_span())
    else:
        return -1


@inline(.always)
def rename(src: String, dst: String) -> c_int:
    """POSIX `rename`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var s = src
        var d = dst
        return external_call["rename", c_int](
            s.as_c_string_span(), d.as_c_string_span()
        )
    else:
        return -1


@inline(.always)
def ftruncate(fd: c_int, length: Int64) -> c_int:
    """POSIX `ftruncate` (64-bit `off_t` on both LP64 targets)."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["ftruncate", c_int](fd, length)
    else:
        return -1


@inline(.always)
def opendir(
    path: String,
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    """POSIX `opendir`; returns `None` on failure (`errno` set)."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        return external_call[
            "opendir", Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
        ](p.as_c_string_span())
    else:
        return None


@inline(.always)
def readdir(
    dir: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]:
    """POSIX `readdir`; returns `None` at end of stream or on error."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call[
            "readdir", Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
        ](dir)
    else:
        return None


@inline(.always)
def closedir(dir: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> c_int:
    """POSIX `closedir`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["closedir", c_int](dir)
    else:
        return -1


def dirent_name(ent: MutOpaquePointer[MutUnsafeUntrackedOrigin]) -> String:
    """Copies the NUL-terminated `d_name` of a `readdir` entry into a `String`.
    """
    var name_ptr = ent.unsafe_bitcast[UInt8]().unsafe_offset(DIRENT_NAME_OFFSET)
    var n = 0
    while n < DIRENT_NAME_MAX and name_ptr[unsafe_offset=n] != 0:
        n += 1
    return String(
        StringSpan(unsafe_from_utf8=Span(unsafe_ptr=name_ptr, length=n))
    )


def realpath_buf(
    path: String, out_buf: MutPointer[UInt8, MutUnsafeUntrackedOrigin]
) -> c_int:
    """POSIX `realpath(path, out_buf)` into a caller-provided >= 4096B buffer.

    Returns the resolved byte length (>= 0) on success, or `-errno` on failure.
    Must be invoked off P-core reactor threads (e.g., via `io_blocking`).
    """
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var p = path
        var res = external_call[
            "realpath", Optional[MutPointer[UInt8, MutUnsafeUntrackedOrigin]]
        ](p.as_c_string_span(), out_buf)
        if case .some(ptr) = res:
            var n = 0
            while n < 4095 and ptr[unsafe_offset=n] != 0:
                n += 1
            return c_int(n)
        var err = errno_val()
        return -err if err > 0 else c_int(-5)
    else:
        return c_int(-78)


@inline(.always)
def sendfile(out_fd: c_int, in_fd: c_int, offset: Int64, count: Int) -> Int:
    """Zero-copy file -> socket transfer of up to `count` bytes at `offset`.

    Returns the number of bytes sent (`0` at end of file) or `-errno`.
    Linux: `ssize_t sendfile(out_fd, in_fd, off_t *offset, size_t count)`.
    Darwin: `int sendfile(fd, s, off_t offset, off_t *len, hdtr, flags)`; a
    partial transfer interrupted by `EAGAIN`/`EINTR` reports its byte count
    in `*len`, which is returned instead of the error.
    """
    if count <= 0:
        return 0
    comptime if CompilationTarget.is_linux():
        var off = offset
        var rc = external_call["sendfile", c_ssize_t](
            out_fd, in_fd, Pointer(to=off), c_size_t(count)
        )
        if rc < 0:
            return -Int(errno_val())
        return Int(rc)
    elif CompilationTarget.is_macos():
        var length = Int64(count)
        var no_hdtr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        var rc = external_call["sendfile", c_int](
            in_fd, out_fd, offset, Pointer(to=length), no_hdtr, c_int(0)
        )
        if rc == 0:
            return Int(length)
        var err = errno_val()
        if length > 0:
            return Int(length)
        return -Int(err)
    else:
        return -Int(78)


def verify_posix_abi():
    """Compile-time assertions verifying POSIX / Darwin / Linux struct layouts.
    """
    comptime assert size_of[stat_t]() == 144
    comptime assert align_of[stat_t]() == 8
    comptime assert STAT_SIZE_BYTES <= size_of[stat_t]()
    comptime if CompilationTarget.is_macos():
        comptime assert STAT_ST_MODE_OFFSET == 4
        comptime assert STAT_ST_SIZE_OFFSET == 96
        comptime assert STAT_ST_MTIME_OFFSET == 48
        comptime assert DIRENT_NAME_OFFSET == 21
    elif CompilationTarget.is_x86():
        comptime assert STAT_ST_MODE_OFFSET == 24
        comptime assert STAT_ST_SIZE_OFFSET == 48
        comptime assert STAT_ST_MTIME_OFFSET == 88
        comptime assert DIRENT_NAME_OFFSET == 19
    else:
        comptime assert STAT_ST_MODE_OFFSET == 16
        comptime assert STAT_ST_SIZE_OFFSET == 48
        comptime assert STAT_ST_MTIME_OFFSET == 88
        comptime assert DIRENT_NAME_OFFSET == 19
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
        comptime assert SYS_pidfd_open == 434
        comptime assert size_of[sigset_t]() == 128
        comptime assert size_of[sigaction_t]() == 152
        comptime assert SIGSTKSZ_BYTES == 32768
