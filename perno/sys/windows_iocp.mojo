"""Windows IOCP (`OVERLAPPED`, `OVERLAPPED_ENTRY`, `WSABUF`) and Win32/Winsock bindings."""

from std.ffi import external_call
from std.memory import MutOpaquePointer, MutPointer
from std.sys import CompilationTarget, align_of, size_of


# ===-----------------------------------------------------------------------===#
# Windows IOCP & Win32 / Winsock constants
# ===-----------------------------------------------------------------------===#

comptime INVALID_HANDLE_VALUE: UInt = ~UInt(0)
comptime INFINITE_TIMEOUT: UInt32 = 0xFFFFFFFF
comptime WAIT_TIMEOUT: UInt32 = 258
comptime ERROR_IO_PENDING: UInt32 = 997
comptime ERROR_OPERATION_ABORTED: UInt32 = 995
comptime WSAEWOULDBLOCK: Int32 = 10035
comptime WSA_IO_PENDING: Int32 = 997


@fieldwise_init
struct OVERLAPPED(Defaultable, TrivialRegisterPassable):
    """Win32 `OVERLAPPED` structure (32 bytes on Win64, align 8)."""

    var Internal: UInt64
    var InternalHigh: UInt64
    var Offset: UInt32
    var OffsetHigh: UInt32
    var hEvent: UInt64

    def __init__(out self):
        self.Internal = 0
        self.InternalHigh = 0
        self.Offset = 0
        self.OffsetHigh = 0
        self.hEvent = 0


@fieldwise_init
struct OVERLAPPED_ENTRY(Defaultable, TrivialRegisterPassable):
    """Win32 `OVERLAPPED_ENTRY` structure (32 bytes on Win64, align 8)."""

    var lpCompletionKey: UInt64
    var lpOverlapped: UInt64
    var Internal: UInt64
    var dwNumberOfBytesTransferred: UInt32
    var _pad: UInt32

    def __init__(out self):
        self.lpCompletionKey = 0
        self.lpOverlapped = 0
        self.Internal = 0
        self.dwNumberOfBytesTransferred = 0
        self._pad = 0


@fieldwise_init
struct WSABUF(Defaultable, TrivialRegisterPassable):
    """Winsock `WSABUF` structure (16 bytes on Win64, align 8)."""

    var len: UInt32
    var _pad: UInt32
    var buf: UInt64

    def __init__(out self):
        self.len = 0
        self._pad = 0
        self.buf = 0


# ===-----------------------------------------------------------------------===#
# Guarded Win32 IOCP & timer bindings
# ===-----------------------------------------------------------------------===#


@inline(.always)
def CreateIoCompletionPort(
    file_handle: UInt,
    existing_completion_port: UInt,
    completion_key: UInt,
    number_of_concurrent_threads: UInt32,
) -> UInt:
    """Win32 `CreateIoCompletionPort`."""
    comptime if CompilationTarget._os() == "windows":
        return external_call["CreateIoCompletionPort", UInt](
            file_handle,
            existing_completion_port,
            completion_key,
            number_of_concurrent_threads,
        )
    else:
        return 0


@inline(.always)
def GetQueuedCompletionStatusEx(
    completion_port: UInt,
    completion_port_entries: MutPointer[OVERLAPPED_ENTRY, _],
    count: UInt32,
    num_entries_removed: MutPointer[UInt32, _],
    milliseconds: UInt32,
    alertable: Int32,
) -> Int32:
    """Win32 `GetQueuedCompletionStatusEx`."""
    comptime if CompilationTarget._os() == "windows":
        return external_call["GetQueuedCompletionStatusEx", Int32](
            completion_port,
            completion_port_entries,
            count,
            num_entries_removed,
            milliseconds,
            alertable,
        )
    else:
        return 0


@inline(.always)
def PostQueuedCompletionStatus(
    completion_port: UInt,
    number_of_bytes_transferred: UInt32,
    completion_key: UInt,
    overlapped: Optional[MutPointer[OVERLAPPED, MutUntrackedOrigin]],
) -> Int32:
    """Win32 `PostQueuedCompletionStatus`."""
    comptime if CompilationTarget._os() == "windows":
        return external_call["PostQueuedCompletionStatus", Int32](
            completion_port,
            number_of_bytes_transferred,
            completion_key,
            overlapped,
        )
    else:
        return 0


@inline(.always)
def CancelIoEx(
    file_handle: UInt,
    overlapped: Optional[MutPointer[OVERLAPPED, MutUntrackedOrigin]],
) -> Int32:
    """Win32 `CancelIoEx`."""
    comptime if CompilationTarget._os() == "windows":
        return external_call["CancelIoEx", Int32](file_handle, overlapped)
    else:
        return 0


@inline(.always)
def CloseHandle(handle: UInt) -> Int32:
    """Win32 `CloseHandle`."""
    comptime if CompilationTarget._os() == "windows":
        return external_call["CloseHandle", Int32](handle)
    else:
        return 0


@inline(.always)
def GetLastError() -> UInt32:
    """Win32 `GetLastError`."""
    comptime if CompilationTarget._os() == "windows":
        return external_call["GetLastError", UInt32]()
    else:
        return 0


@inline(.always)
def QueryPerformanceCounter(
    lp_performance_count: MutPointer[Int64, _]
) -> Int32:
    """Win32 `QueryPerformanceCounter`."""
    comptime if CompilationTarget._os() == "windows":
        return external_call["QueryPerformanceCounter", Int32](
            lp_performance_count
        )
    else:
        return 0


@inline(.always)
def QueryPerformanceFrequency(lp_frequency: MutPointer[Int64, _]) -> Int32:
    """Win32 `QueryPerformanceFrequency`."""
    comptime if CompilationTarget._os() == "windows":
        return external_call["QueryPerformanceFrequency", Int32](lp_frequency)
    else:
        return 0


def verify_windows_iocp_abi():
    """Compile-time assertions verifying Windows IOCP & Winsock struct layouts.
    """
    comptime assert size_of[OVERLAPPED]() == 32
    comptime assert align_of[OVERLAPPED]() == 8
    comptime assert size_of[OVERLAPPED_ENTRY]() == 32
    comptime assert align_of[OVERLAPPED_ENTRY]() == 8
    comptime assert size_of[WSABUF]() == 16
    comptime assert align_of[WSABUF]() == 8
