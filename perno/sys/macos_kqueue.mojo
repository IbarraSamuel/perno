"""Darwin `kevent64_s`, `timespec_c`, and `kqueue` / `kevent64` ABI bindings."""

from std.collections import Array
from std.ffi import c_int, c_uint, external_call
from std.memory import ImmPointer, MutPointer
from std.sys import CompilationTarget, align_of, size_of


# ===-----------------------------------------------------------------------===#
# kqueue / kevent64 constants
# ===-----------------------------------------------------------------------===#

comptime EVFILT_READ: Int16 = -1
comptime EVFILT_WRITE: Int16 = -2
comptime EVFILT_AIO: Int16 = -3
comptime EVFILT_VNODE: Int16 = -4
comptime EVFILT_PROC: Int16 = -5
comptime EVFILT_SIGNAL: Int16 = -6
comptime EVFILT_TIMER: Int16 = -7
comptime EVFILT_USER: Int16 = -10

comptime EV_ADD: UInt16 = 0x0001
comptime EV_DELETE: UInt16 = 0x0002
comptime EV_ENABLE: UInt16 = 0x0004
comptime EV_DISABLE: UInt16 = 0x0008
comptime EV_ONESHOT: UInt16 = 0x0010
comptime EV_CLEAR: UInt16 = 0x0020
comptime EV_RECEIPT: UInt16 = 0x0040
comptime EV_DISPATCH: UInt16 = 0x0080
comptime EV_UDATA_SPECIFIC: UInt16 = 0x0100
comptime EV_EOF: UInt16 = 0x8000
comptime EV_ERROR: UInt16 = 0x4000

comptime NOTE_FFNOP: UInt32 = 0x00000000
comptime NOTE_FFAND: UInt32 = 0x40000000
comptime NOTE_FFOR: UInt32 = 0x80000000
comptime NOTE_FFCOPY: UInt32 = 0xC0000000
comptime NOTE_TRIGGER: UInt32 = 0x01000000
comptime NOTE_NSECONDS: UInt32 = 0x00000004
comptime NOTE_ABSOLUTE: UInt32 = 0x00000008
comptime NOTE_EXIT: UInt32 = 0x80000000
comptime NOTE_EXITSTATUS: UInt32 = 0x04000000

comptime KEVENT_FLAG_NONE: c_uint = 0x000000
comptime KEVENT_FLAG_IMMEDIATE: c_uint = 0x000001
comptime KEVENT_FLAG_ERROR_EVENTS: c_uint = 0x000002


@fieldwise_init
struct kevent64_s(Copyable, Defaultable, Movable):
    """Darwin `struct kevent64_s` (48 bytes, align 8)."""

    var ident: UInt64
    var filter: Int16
    var flags: UInt16
    var fflags: UInt32
    var data: Int64
    var udata: UInt64
    var ext: Array[UInt64, 2]

    def __init__(out self):
        self.ident = 0
        self.filter = 0
        self.flags = 0
        self.fflags = 0
        self.data = 0
        self.udata = 0
        self.ext = Array[UInt64, 2](fill=0)


@fieldwise_init
struct timespec_c(Defaultable, TrivialRegisterPassable):
    """Darwin `struct timespec` for `kevent64` timeout (16 bytes, align 8)."""

    var tv_sec: Int64
    var tv_nsec: Int64

    def __init__(out self):
        self.tv_sec = 0
        self.tv_nsec = 0


# ===-----------------------------------------------------------------------===#
# Guarded macOS kqueue syscalls
# ===-----------------------------------------------------------------------===#


@inline(.always)
def kqueue() -> c_int:
    """Creates a Darwin kernel event queue descriptor."""
    comptime if CompilationTarget.is_macos():
        return external_call["kqueue", c_int]()
    else:
        return -1


@inline(.always)
def kevent64(
    kq: c_int,
    changelist: Optional[ImmPointer[kevent64_s, _]],
    nchanges: c_int,
    eventlist: Optional[MutPointer[kevent64_s, _]],
    nevents: c_int,
    flags: c_uint,
    timeout: Optional[ImmPointer[timespec_c, _]],
) -> c_int:
    """Darwin `kevent64` syscall wrapper."""
    comptime if CompilationTarget.is_macos():
        return external_call["kevent64", c_int](
            kq, changelist, nchanges, eventlist, nevents, flags, timeout
        )
    else:
        return -1


def verify_macos_kqueue_abi():
    """Compile-time assertions verifying `kevent64_s` and `timespec_c` ABI."""
    comptime assert size_of[kevent64_s]() == 48
    comptime assert align_of[kevent64_s]() == 8
    comptime assert size_of[timespec_c]() == 16
    comptime assert align_of[timespec_c]() == 8
    comptime assert EVFILT_PROC == -5
    comptime assert EVFILT_USER == -10
    comptime assert NOTE_EXIT == 0x80000000
    comptime assert NOTE_TRIGGER == 0x01000000
    comptime assert KEVENT_FLAG_IMMEDIATE == 0x000001
