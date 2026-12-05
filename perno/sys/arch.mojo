"""Architecture-specific constants, cache-line padding, counters, and intrinsics."""

from std.bit import count_leading_zeros, count_trailing_zeros
from std.ffi import c_int, c_long, external_call
from std.memory import OpaquePointer
from std.sys import (
    CompilationTarget,
    align_of,
    inlined_assembly,
    llvm_intrinsic,
    size_of,
)


comptime IS_APPLE_ARM64: Bool = (
    CompilationTarget.is_macos() and CompilationTarget.is_arm()
)
comptime CACHE_LINE_SIZE: Int = 128 if IS_APPLE_ARM64 else 64
comptime CROSS_CORE_LINE_SIZE: Int = 128
comptime DEFAULT_OS_PAGE_SIZE: Int = 16384 if IS_APPLE_ARM64 else 4096

comptime _SC_PAGESIZE_OS: c_int = 29 if CompilationTarget.is_macos() else 30


@align(128)
struct CacheLineAligned[T: Defaultable & Movable & Deinitable](
    Defaultable, Movable
):
    """Wrapper ensuring 128-byte alignment and size to prevent cross-core false sharing.
    """

    var value: Self.T

    def __init__(out self):
        self.value = Self.T()

    def __init__(out self, *, deinit move: Self):
        self.value = move.value^


@inline(.always)
def os_page_size() -> Int:
    """Returns the OS virtual memory page size in bytes."""
    comptime if CompilationTarget.is_macos() or CompilationTarget.is_linux():
        var res = external_call["sysconf", c_long](_SC_PAGESIZE_OS)
        if res > 0:
            return Int(res)
    return DEFAULT_OS_PAGE_SIZE


@inline(.always)
def cpu_relax():
    """Emits a processor-appropriate spin-wait hint (ARM64 yield / x86 pause).
    """
    comptime if CompilationTarget.is_arm():
        inlined_assembly[
            "yield", NoneType, constraints="", has_side_effect=True
        ]()
    elif CompilationTarget.is_x86():
        inlined_assembly[
            "pause", NoneType, constraints="", has_side_effect=True
        ]()


@inline(.always)
def read_raw_counter() -> UInt64:
    """Reads the hardware monotonic tick counter (`cntvct_el0` on ARM64, `rdtsc` on x86_64).
    """
    comptime if CompilationTarget.is_arm():
        return inlined_assembly[
            "mrs $0, cntvct_el0",
            UInt64,
            constraints="=r",
            has_side_effect=True,
        ]()
    elif CompilationTarget.is_x86():
        return inlined_assembly[
            "rdtsc\nshlq $$32, %rdx\norq %rdx, %rax",
            UInt64,
            constraints="={rax},~{rdx},~{flags}",
            has_side_effect=True,
        ]()
    else:
        return 0


@inline(.always)
def read_cntfrq_hz() -> UInt64:
    """Reads the ARM64 architectural counter frequency register (`cntfrq_el0`); 0 elsewhere.
    """
    comptime if CompilationTarget.is_arm():
        return inlined_assembly[
            "mrs $0, cntfrq_el0",
            UInt64,
            constraints="=r",
            has_side_effect=False,
        ]()
    else:
        return 0


@inline(.always)
def ctz64(x: UInt64) -> Int:
    """Counts trailing zero bits in a 64-bit unsigned integer (64 if x == 0)."""
    if x == 0:
        return 64
    return Int(count_trailing_zeros(x))


@inline(.always)
def clz64(x: UInt64) -> Int:
    """Counts leading zero bits in a 64-bit unsigned integer (64 if x == 0)."""
    if x == 0:
        return 64
    return Int(count_leading_zeros(x))


@inline(.always)
def prefetch_r(ptr: OpaquePointer[_]):
    """Prefetches the cache line at `ptr` for reading into L1 data cache."""
    llvm_intrinsic["llvm.prefetch", NoneType](ptr, Int32(0), Int32(3), Int32(1))


@inline(.always)
def prefetch_w(ptr: OpaquePointer[_]):
    """Prefetches the cache line at `ptr` for writing into L1 data cache."""
    llvm_intrinsic["llvm.prefetch", NoneType](ptr, Int32(1), Int32(3), Int32(1))


def verify_arch_abi():
    """Compile-time assertions for architecture ABI constants and cache-line padding.
    """
    comptime assert CROSS_CORE_LINE_SIZE == 128
    comptime assert size_of[CacheLineAligned[UInt64]]() == 128
    comptime assert align_of[CacheLineAligned[UInt64]]() == 128
    comptime if IS_APPLE_ARM64:
        comptime assert CACHE_LINE_SIZE == 128
        comptime assert DEFAULT_OS_PAGE_SIZE == 16384
    else:
        comptime assert CACHE_LINE_SIZE == 64
        comptime assert DEFAULT_OS_PAGE_SIZE == 4096
