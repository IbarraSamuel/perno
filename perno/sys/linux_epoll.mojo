"""Linux `epoll` (x86_64 packed 12B align-1 & ARM64 16B align-8) and `eventfd` ABI bindings."""

from std.collections import Array
from std.ffi import c_int, c_size_t, c_uint, external_call
from std.memory import ImmOpaquePointer, ImmPointer, MutPointer
from std.sys import CompilationTarget, align_of, size_of

from perno.sys.posix import timespec_t


# ===-----------------------------------------------------------------------===#
# epoll & eventfd constants
# ===-----------------------------------------------------------------------===#

comptime EPOLL_CLOEXEC: c_int = 0x80000

comptime EPOLL_CTL_ADD: c_int = 1
comptime EPOLL_CTL_DEL: c_int = 2
comptime EPOLL_CTL_MOD: c_int = 3

comptime EPOLLIN: UInt32 = 0x0001
comptime EPOLLPRI: UInt32 = 0x0002
comptime EPOLLOUT: UInt32 = 0x0004
comptime EPOLLERR: UInt32 = 0x0008
comptime EPOLLHUP: UInt32 = 0x0010
comptime EPOLLRDHUP: UInt32 = 0x2000
comptime EPOLLONESHOT: UInt32 = 1 << 30
comptime EPOLLET: UInt32 = 1 << 31

comptime EFD_SEMAPHORE: c_int = 0x00001
comptime EFD_NONBLOCK: c_int = 0x00800
comptime EFD_CLOEXEC: c_int = 0x80000

# Linux 5.11+ syscall number for `epoll_pwait2` (identical on x86_64 and aarch64)
comptime __NR_epoll_pwait2: Int64 = 441


# ===-----------------------------------------------------------------------===#
# Architecture-specific epoll_event structs
# ===-----------------------------------------------------------------------===#


struct epoll_event_x86_64(Copyable, Defaultable, Movable):
    """Packed Linux x86_64 `struct epoll_event` (`__attribute__((__packed__))`): 12 bytes, align 1.
    """

    var _events: Array[UInt8, 4]
    var _data: Array[UInt8, 8]

    def __init__(out self):
        self._events = Array[UInt8, 4](fill=0)
        self._data = Array[UInt8, 8](fill=0)

    def __init__(out self, events: UInt32, data: UInt64):
        self._events = Array[UInt8, 4](fill=0)
        self._data = Array[UInt8, 8](fill=0)
        self.set_events(events)
        self.set_data(data)

    @inline(.always)
    def events(self) -> UInt32:
        return (
            UInt32(self._events[0])
            | (UInt32(self._events[1]) << 8)
            | (UInt32(self._events[2]) << 16)
            | (UInt32(self._events[3]) << 24)
        )

    @inline(.always)
    def set_events(mut self, val: UInt32):
        self._events[0] = UInt8(val & 0xFF)
        self._events[1] = UInt8((val >> 8) & 0xFF)
        self._events[2] = UInt8((val >> 16) & 0xFF)
        self._events[3] = UInt8((val >> 24) & 0xFF)

    @inline(.always)
    def data(self) -> UInt64:
        var out: UInt64 = 0
        comptime for i in range(8):
            out |= UInt64(self._data[i]) << UInt64(i * 8)
        return out

    @inline(.always)
    def set_data(mut self, val: UInt64):
        comptime for i in range(8):
            self._data[i] = UInt8((val >> UInt64(i * 8)) & 0xFF)


@fieldwise_init
struct epoll_event_arm64(Defaultable, TrivialRegisterPassable):
    """Linux ARM64 `struct epoll_event`: 16 bytes, align 8."""

    var _events: UInt32
    var _pad: UInt32
    var _data: UInt64

    def __init__(out self):
        self._events = 0
        self._pad = 0
        self._data = 0

    def __init__(out self, events: UInt32, data: UInt64):
        self._events = events
        self._pad = 0
        self._data = data

    @inline(.always)
    def events(self) -> UInt32:
        return self._events

    @inline(.always)
    def set_events(mut self, val: UInt32):
        self._events = val

    @inline(.always)
    def data(self) -> UInt64:
        return self._data

    @inline(.always)
    def set_data(mut self, val: UInt64):
        self._data = val


comptime epoll_event = epoll_event_x86_64 if CompilationTarget.is_x86() else epoll_event_arm64


# ===-----------------------------------------------------------------------===#
# Guarded Linux epoll & eventfd syscalls
# ===-----------------------------------------------------------------------===#


@inline(.always)
def epoll_create1(flags: c_int) -> c_int:
    comptime if CompilationTarget.is_linux():
        return external_call["epoll_create1", c_int](flags)
    else:
        return -1


@inline(.always)
def epoll_ctl(
    epfd: c_int,
    op: c_int,
    fd: c_int,
    event: Optional[MutPointer[epoll_event, MutUnsafeUntrackedOrigin]],
) -> c_int:
    comptime if CompilationTarget.is_linux():
        return external_call["epoll_ctl", c_int](epfd, op, fd, event)
    else:
        return -1


@inline(.always)
def epoll_wait(
    epfd: c_int,
    events: MutPointer[epoll_event, _],
    maxevents: c_int,
    timeout: c_int,
) -> c_int:
    comptime if CompilationTarget.is_linux():
        return external_call["epoll_wait", c_int](
            epfd, events, maxevents, timeout
        )
    else:
        return -1


@inline(.always)
def epoll_pwait2(
    epfd: c_int,
    events: MutPointer[epoll_event, _],
    maxevents: c_int,
    timeout: Optional[ImmPointer[timespec_t, ImmUnsafeUntrackedOrigin]],
) -> c_int:
    """Linux 5.11+ nanosecond-precision `epoll_pwait2` syscall wrapper (NULL sigmask).
    """
    comptime if CompilationTarget.is_linux():
        var null_sigmask = Optional[
            ImmOpaquePointer[ImmUnsafeUntrackedOrigin]
        ]()
        return external_call["syscall", c_int, num_fixed_args=1](
            __NR_epoll_pwait2,
            epfd,
            events,
            maxevents,
            timeout,
            null_sigmask,
            c_size_t(8),
        )
    else:
        return -1


@inline(.always)
def eventfd(initval: c_uint, flags: c_int) -> c_int:
    comptime if CompilationTarget.is_linux():
        return external_call["eventfd", c_int](initval, flags)
    else:
        return -1


def verify_linux_epoll_abi():
    """Compile-time assertions verifying `epoll_event` ABI on x86_64 and ARM64.
    """
    comptime assert size_of[epoll_event_x86_64]() == 12
    comptime assert align_of[epoll_event_x86_64]() == 1
    comptime assert size_of[epoll_event_arm64]() == 16
    comptime assert align_of[epoll_event_arm64]() == 8
    comptime if CompilationTarget.is_x86():
        comptime assert size_of[epoll_event]() == 12
        comptime assert align_of[epoll_event]() == 1
    else:
        comptime assert size_of[epoll_event]() == 16
        comptime assert align_of[epoll_event]() == 8
