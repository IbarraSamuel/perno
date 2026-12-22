"""Architecture-specific constants, cache-line padding, counters, and intrinsics."""

from std.bit import count_leading_zeros, count_trailing_zeros
from std.collections import Array, List
from std.ffi import c_int, c_long, c_size_t, c_ssize_t, external_call
from std.memory import (
    ImmPointer,
    MutOpaquePointer,
    MutPointer,
    OpaquePointer,
    Pointer,
)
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
comptime _SC_NPROCESSORS_ONLN_OS: c_int = (
    58 if CompilationTarget.is_macos() else 84
)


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


# ===-----------------------------------------------------------------------===#
# Gap 10.6: Linux NUMA / SMT / Cgroup-Aware CPU Topology Detection
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct CpuCoreInfo(Copyable, Defaultable, Movable):
    """Per-logical-CPU hardware placement metadata (`10.6`)."""

    var cpu_id: Int
    var numa_node: UInt16
    var core_id: Int
    var is_smt_sibling: Bool

    def __init__(out self):
        self.cpu_id = 0
        self.numa_node = UInt16(0)
        self.core_id = 0
        self.is_smt_sibling = False


def _read_sysfs_int(path: String, default_val: Int) -> Int:
    """Reads a non-negative integer from a Linux sysfs file; returns `default_val` on error.
    """
    comptime if CompilationTarget.is_linux():
        var p = path
        var fd = external_call["open", c_int, num_fixed_args=2](
            p.as_c_string_span(), c_int(0), c_int(0)
        )
        if fd < 0:
            return default_val
        var buf = Array[UInt8, 32](fill=UInt8(0))
        var n = external_call["read", c_ssize_t](
            fd,
            buf.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            c_size_t(31),
        )
        _ = external_call["close", c_int](fd)
        if n <= 0:
            return default_val
        var acc = 0
        var saw_digit = False
        for i in range(Int(n)):
            var b = buf[i]
            if b >= UInt8(48) and b <= UInt8(57):
                acc = acc * 10 + Int(b - UInt8(48))
                saw_digit = True
            elif saw_digit:
                break
        return acc if saw_digit else default_val
    return default_val


def _sysfs_path_exists(path: String) -> Bool:
    comptime if CompilationTarget.is_linux():
        var p = path
        return (
            external_call["access", c_int](p.as_c_string_span(), c_int(0)) == 0
        )
    return False


struct CpuTopology(Copyable, Movable):
    """Detected host CPU topology ordering physical cores before SMT siblings (`10.6`).

    On Linux, intersects with `sched_getaffinity(0, ...)` (respecting Docker /
    Kubernetes cgroup cpusets) and reads `/sys/devices/system/cpu/cpu*/topology`
    and `node*` so `Runtime` pins shards onto distinct physical cores with real
    NUMA-node affinity instead of hardcoding `numa = 0` and logical CPU `i`.
    """

    var cores: List[CpuCoreInfo]
    var physical_core_count: Int
    var numa_node_count: Int

    def __init__(out self):
        self.cores = List[CpuCoreInfo]()
        self.physical_core_count = 1
        self.numa_node_count = 1

    @staticmethod
    def detect() -> Self:
        var topo = Self()
        comptime if CompilationTarget.is_linux():
            var allowed = List[Int]()
            # 128-byte cpu_set_t covers up to 1024 logical CPUs.
            var mask = Array[UInt64, 16](fill=UInt64(0))
            var rc = external_call["sched_getaffinity", c_int](
                c_int(0),
                c_size_t(128),
                mask.unsafe_ptr()
                .unsafe_bitcast[NoneType]()
                .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            )
            if rc == 0:
                for w in range(16):
                    var bits = mask[w]
                    while bits != UInt64(0):
                        var bit = ctz64(bits)
                        allowed.append(w * 64 + bit)
                        bits &= bits - UInt64(1)
            if len(allowed) == 0:
                var online = Int(
                    external_call["sysconf", c_long](_SC_NPROCESSORS_ONLN_OS)
                )
                if online < 1:
                    online = 1
                for i in range(online):
                    allowed.append(i)

            var primary = List[CpuCoreInfo]()
            var siblings = List[CpuCoreInfo]()
            var seen_keys = List[Int]()
            var max_numa = 0

            for idx in range(len(allowed)):
                var cpu = allowed[idx]
                var pkg = _read_sysfs_int(
                    String(
                        t"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id"
                    ),
                    0,
                )
                var cid = _read_sysfs_int(
                    String(
                        t"/sys/devices/system/cpu/cpu{cpu}/topology/core_id"
                    ),
                    cpu,
                )
                var numa = 0
                for n in range(16):
                    if _sysfs_path_exists(
                        String(t"/sys/devices/system/cpu/cpu{cpu}/node{n}")
                    ):
                        numa = n
                        break
                if numa > max_numa:
                    max_numa = numa

                var key = (pkg << 20) | (cid & 0xFFFFF)
                var is_sib = False
                for k in range(len(seen_keys)):
                    if seen_keys[k] == key:
                        is_sib = True
                        break
                if not is_sib:
                    seen_keys.append(key)
                    primary.append(CpuCoreInfo(cpu, UInt16(numa), cid, False))
                else:
                    siblings.append(CpuCoreInfo(cpu, UInt16(numa), cid, True))

            topo.physical_core_count = len(primary) if len(primary) > 0 else 1
            topo.numa_node_count = max_numa + 1
            for i in range(len(primary)):
                topo.cores.append(primary[i].copy())
            for i in range(len(siblings)):
                topo.cores.append(siblings[i].copy())
            return topo^

        var n_cpus = 1
        comptime if CompilationTarget.is_macos():
            var online = Int(
                external_call["sysconf", c_long](_SC_NPROCESSORS_ONLN_OS)
            )
            if online > 0:
                n_cpus = online
        topo.physical_core_count = n_cpus
        topo.numa_node_count = 1
        for i in range(n_cpus):
            topo.cores.append(CpuCoreInfo(i, UInt16(0), i, False))
        return topo^

    @inline(.always)
    def logical_core_count(self) -> Int:
        return len(self.cores)

    @inline(.always)
    def shard_cpu_id(self, shard_idx: Int) -> Int:
        var n = len(self.cores)
        if n <= 0:
            return shard_idx
        return self.cores[shard_idx % n].cpu_id

    @inline(.always)
    def shard_numa_node(self, shard_idx: Int) -> UInt16:
        var n = len(self.cores)
        if n <= 0:
            return UInt16(0)
        return self.cores[shard_idx % n].numa_node
