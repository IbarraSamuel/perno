"""Thread topology detection, Apple Silicon QoS steering, Linux CPU affinity, and pthreads."""

from std.collections import Array
from std.ffi import c_int, c_size_t, c_uint, external_call
from std.memory import MutOpaquePointer, MutPointer
from std.sys import CompilationTarget, align_of, size_of

from .arch import CACHE_LINE_SIZE
from .posix import _SC_NPROCESSORS_ONLN, sysconf, sysctlbyname


# ===-----------------------------------------------------------------------===#
# Apple Silicon QoS Classes (LD-4)
# ===-----------------------------------------------------------------------===#

comptime QOS_CLASS_USER_INTERACTIVE: UInt32 = 0x21
comptime QOS_CLASS_USER_INITIATED: UInt32 = 0x19
comptime QOS_CLASS_DEFAULT: UInt32 = 0x15
comptime QOS_CLASS_UTILITY: UInt32 = 0x11
comptime QOS_CLASS_BACKGROUND: UInt32 = 0x09


comptime ThreadStartFn = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> MutOpaquePointer[MutUnsafeUntrackedOrigin]

comptime ThreadStartFnOpt = def(
    MutOpaquePointer[MutUnsafeUntrackedOrigin]
) thin -> Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]


@inline(.always)
def detect_p_core_count() -> Int:
    """Detects performance core count (`hw.perflevel0.physicalcpu` on macOS)."""
    comptime if CompilationTarget.is_macos():
        var count: Int32 = 0
        var sz = c_size_t(size_of[Int32]())
        var res = sysctlbyname(
            "hw.perflevel0.physicalcpu",
            Pointer(to=count).unsafe_bitcast[NoneType](),
            Pointer(to=sz),
        )
        if res == 0 and count > 0:
            return Int(count)
    var online = sysconf(_SC_NPROCESSORS_ONLN)
    return online if online > 0 else 1


@inline(.always)
def detect_e_core_count() -> Int:
    """Detects efficiency core count (`hw.perflevel1.physicalcpu` on macOS, 0 elsewhere).
    """
    comptime if CompilationTarget.is_macos():
        var count: Int32 = 0
        var sz = c_size_t(size_of[Int32]())
        var res = sysctlbyname(
            "hw.perflevel1.physicalcpu",
            Pointer(to=count).unsafe_bitcast[NoneType](),
            Pointer(to=sz),
        )
        if res == 0 and count >= 0:
            return Int(count)
    return 0


@inline(.always)
def detect_total_core_count() -> Int:
    """Detects total online logical CPU cores."""
    var online = sysconf(_SC_NPROCESSORS_ONLN)
    return online if online > 0 else 1


@inline(.always)
def detect_cache_line_size() -> Int:
    """Detects hardware cache-line size via `hw.cachelinesize` on macOS."""
    comptime if CompilationTarget.is_macos():
        var line_sz: Int64 = 0
        var sz = c_size_t(size_of[Int64]())
        var res = sysctlbyname(
            "hw.cachelinesize",
            Pointer(to=line_sz).unsafe_bitcast[NoneType](),
            Pointer(to=sz),
        )
        if res == 0 and line_sz > 0:
            return Int(line_sz)
    return CACHE_LINE_SIZE


@inline(.always)
def set_current_thread_qos(qos_class: UInt32) -> Int32:
    """Sets best-effort XNU QoS class for the current thread on macOS."""
    comptime if CompilationTarget.is_macos():
        return external_call["pthread_set_qos_class_self_np", c_int](
            c_uint(qos_class), c_int(0)
        )
    else:
        return 0


@inline(.always)
def set_current_thread_affinity(cpu_id: Int) -> Int32:
    """Pins the current thread to `cpu_id` via `sched_setaffinity` on Linux."""
    comptime if CompilationTarget.is_linux():
        if cpu_id < 0 or cpu_id >= 1024:
            return -1
        var mask = Array[UInt64, 16](fill=0)
        var word_idx = cpu_id >> 6
        var bit_idx = cpu_id & 63
        mask[word_idx] = UInt64(1) << UInt64(bit_idx)
        return external_call["sched_setaffinity", c_int](
            c_int(0),
            c_size_t(128),
            mask.unsafe_ptr().unsafe_bitcast[NoneType](),
        )
    else:
        return 0


@inline(.always)
def pthread_create(
    thread_out: MutPointer[UInt, _],
    start_routine: ThreadStartFn,
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Int32:
    """Raw POSIX `pthread_create` with default attributes (`attr = NULL`)."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        return external_call["pthread_create", c_int](
            thread_out, null_attr, start_routine, arg
        )
    else:
        return -1


@inline(.always)
def pthread_create_opt(
    thread_out: MutPointer[UInt, _],
    start_routine: ThreadStartFnOpt,
    arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
) -> Int32:
    """Raw POSIX `pthread_create` accepting optional-pointer return."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var null_attr = Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]()
        return external_call["pthread_create", c_int](
            thread_out, null_attr, start_routine, arg
        )
    else:
        return -1


@inline(.always)
def pthread_join(
    thread: UInt,
    retval_out: Optional[
        MutPointer[
            Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
            MutUnsafeUntrackedOrigin,
        ]
    ],
) -> Int32:
    """Raw POSIX `pthread_join`."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_join", c_int](thread, retval_out)
    else:
        return -1


@inline(.always)
def pthread_self() -> UInt:
    """Returns the current `pthread_t` handle."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        return external_call["pthread_self", UInt]()
    else:
        return 0


struct Thread(Movable):
    """Lightweight RAII wrapper around an OS `pthread_t` handle."""

    var _handle: UInt
    var _active: Bool

    def __init__(out self):
        self._handle = 0
        self._active = False

    def __init__(out self, *, deinit move: Self):
        self._handle = move._handle
        self._active = move._active

    @staticmethod
    def spawn(
        start_routine: ThreadStartFn,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises -> Self:
        """Spawns a new OS thread running `start_routine(arg)`."""
        var t = Self()
        var handle: UInt = 0
        var rc = pthread_create(Pointer(to=handle), start_routine, arg)
        if rc != 0:
            raise Error(t"pthread_create failed with code {rc}")
        t._handle = handle
        t._active = True
        return t^

    @staticmethod
    def spawn_opt(
        start_routine: ThreadStartFnOpt,
        arg: MutOpaquePointer[MutUnsafeUntrackedOrigin],
    ) raises -> Self:
        """Spawns a new OS thread running `start_routine(arg)`."""
        var t = Self()
        var handle: UInt = 0
        var rc = pthread_create_opt(Pointer(to=handle), start_routine, arg)
        if rc != 0:
            raise Error(t"pthread_create failed with code {rc}")
        t._handle = handle
        t._active = True
        return t^

    def join(mut self) -> Int32:
        """Joins the thread if active; returns 0 on success or POSIX error code.
        """
        if not self._active:
            return 0
        self._active = False
        var null_ret = Optional[
            MutPointer[
                Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                MutUnsafeUntrackedOrigin,
            ]
        ]()
        return pthread_join(self._handle, null_ret)

    def __deinit__(deinit self):
        if self._active:
            var null_ret = Optional[
                MutPointer[
                    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
                    MutUnsafeUntrackedOrigin,
                ]
            ]()
            _ = pthread_join(self._handle, null_ret)


def verify_thread_abi():
    """Compile-time assertions for thread and QoS constants."""
    comptime assert QOS_CLASS_USER_INTERACTIVE == 0x21
    comptime assert QOS_CLASS_USER_INITIATED == 0x19
    comptime assert QOS_CLASS_DEFAULT == 0x15
    comptime assert QOS_CLASS_UTILITY == 0x11
    comptime assert QOS_CLASS_BACKGROUND == 0x09
    comptime assert size_of[UInt]() == 8
    comptime assert align_of[UInt]() == 8
