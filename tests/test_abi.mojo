from std.ffi import c_size_t
from std.testing import assert_equal, assert_true, TestSuite
from std.sys.info import CompilationTarget, size_of, align_of
from std.time import sleep

from perno.sys.arch import (
    CACHE_LINE_SIZE,
    CROSS_CORE_LINE_SIZE,
    DEFAULT_OS_PAGE_SIZE,
    IS_APPLE_ARM64,
    CpuTopology,
    os_page_size,
    read_raw_counter,
    read_cntfrq_hz,
    ctz64,
    clz64,
)
from perno.sys.posix import (
    SIGSTKSZ_BYTES,
    sigset_t,
    stack_t,
    sigaction_t,
    clock_gettime_nsec_np,
    CLOCK_UPTIME_RAW,
    sysctlbyname,
)
from perno.sys.socket import (
    AT_REMOVEDIR,
    O_EXCL,
    sockaddr_in,
    sockaddr_in6,
    sockaddr_storage,
    iovec,
    msghdr,
)
from perno.sys.thread import (
    QOS_CLASS_USER_INTERACTIVE,
    QOS_CLASS_USER_INITIATED,
    QOS_CLASS_DEFAULT,
    QOS_CLASS_UTILITY,
    QOS_CLASS_BACKGROUND,
    detect_p_core_count,
    detect_e_core_count,
    set_current_thread_qos,
    verify_thread_abi,
)
from perno.sys.linux_uring import verify_linux_uring_abi
from perno.sys.linux_epoll import verify_linux_epoll_abi
from perno.sys.macos_kqueue import verify_macos_kqueue_abi
from perno.core.duration import Duration, verify_duration_abi
from perno.core.header import (
    IntrusiveOpHeader,
    OpKind,
    OpStateCode,
    WorkerHandle,
    verify_header_abi,
)
from perno.core.traits import (
    IoBufferDomain,
    SendBytes,
    SendInt,
    SendScalar,
    SendString,
)
from perno.mem.clock import CalibratedClock, SystemTime, verify_clock_abi
from perno.mem.slab import verify_slab_abi
from perno.sched.heartbeat import (
    ComputeWorkerSlot,
    DisjointSpan,
    verify_heartbeat_abi,
)
from perno.core.waker import ParkState as CoreParkState
from perno.sched.runtime import MAX_RUNTIME_SHARDS, RuntimePhase
from perno.sched.worker import ParkState, verify_worker_abi
from perno.sync.mpsc import VyukovMpscNode


def test_sys_abi_verifiers() raises:
    verify_linux_uring_abi()
    verify_linux_epoll_abi()
    verify_macos_kqueue_abi()
    verify_thread_abi()


def test_arch_constants_and_struct_layouts() raises:
    comptime if IS_APPLE_ARM64:
        assert_equal(CACHE_LINE_SIZE, 128)
        assert_equal(DEFAULT_OS_PAGE_SIZE, 16384)
        assert_equal(os_page_size(), 16384)
    else:
        assert_equal(CACHE_LINE_SIZE, 64)
        assert_equal(os_page_size(), DEFAULT_OS_PAGE_SIZE)

    assert_equal(CROSS_CORE_LINE_SIZE, 128)

    assert_equal(size_of[VyukovMpscNode](), 8)
    assert_equal(align_of[VyukovMpscNode](), 8)

    assert_equal(size_of[sockaddr_in](), 16)
    assert_equal(align_of[sockaddr_in](), 4)
    assert_equal(size_of[sockaddr_in6](), 28)
    assert_equal(align_of[sockaddr_in6](), 4)
    assert_equal(size_of[sockaddr_storage](), 128)
    assert_equal(align_of[sockaddr_storage](), 8)
    assert_equal(size_of[iovec](), 16)
    assert_equal(align_of[iovec](), 8)
    assert_equal(size_of[stack_t](), 24)
    assert_equal(align_of[stack_t](), 8)

    comptime if CompilationTarget.is_macos():
        assert_equal(SIGSTKSZ_BYTES, 131072)
        assert_equal(size_of[sigset_t](), 4)
        assert_equal(size_of[sigaction_t](), 16)
        assert_equal(size_of[msghdr](), 48)
        assert_equal(Int(O_EXCL), 0x0800)
        assert_equal(Int(AT_REMOVEDIR), 0x0080)
    elif CompilationTarget.is_linux():
        assert_equal(SIGSTKSZ_BYTES, 32768)
        assert_equal(size_of[sigset_t](), 128)
        assert_equal(size_of[sigaction_t](), 152)
        assert_equal(size_of[msghdr](), 56)
        assert_equal(Int(O_EXCL), 0x0080)
        assert_equal(Int(AT_REMOVEDIR), 0x0200)

    assert_equal(ctz64(UInt64(1)), 0)
    assert_equal(ctz64(UInt64(8)), 3)
    assert_equal(ctz64(UInt64(1) << 63), 63)
    assert_equal(clz64(UInt64(1) << 63), 0)
    assert_equal(clz64(UInt64(1) << 60), 3)
    assert_equal(clz64(UInt64(1)), 63)


def test_topology_and_qos_steering() raises:
    assert_equal(QOS_CLASS_USER_INTERACTIVE, 0x21)
    assert_equal(QOS_CLASS_USER_INITIATED, 0x19)
    assert_equal(QOS_CLASS_DEFAULT, 0x15)
    assert_equal(QOS_CLASS_UTILITY, 0x11)
    assert_equal(QOS_CLASS_BACKGROUND, 0x09)

    var p_cores = detect_p_core_count()
    var e_cores = detect_e_core_count()
    assert_true(p_cores >= 1, "expected at least 1 P-core")

    comptime if IS_APPLE_ARM64:
        var nperflevels: Int32 = 0
        var sz = c_size_t(size_of[Int32]())
        var rc = sysctlbyname(
            "hw.nperflevels",
            Pointer(to=nperflevels).unsafe_bitcast[NoneType](),
            Pointer(to=sz),
        )
        var hv_vmm: Int32 = 0
        var hv_sz = c_size_t(size_of[Int32]())
        var hv_rc = sysctlbyname(
            "kern.hv_vmm_present",
            Pointer(to=hv_vmm).unsafe_bitcast[NoneType](),
            Pointer(to=hv_sz),
        )
        var is_vm = hv_rc == 0 and hv_vmm != 0
        if rc == 0 and nperflevels >= 2 and not is_vm:
            assert_true(
                e_cores >= 1,
                "expected at least 1 E-core when hw.nperflevels >= 2",
            )
        else:
            assert_true(
                e_cores >= 0,
                "expected non-negative E-core count on virtualized macOS",
            )

    var qos_rc = set_current_thread_qos(QOS_CLASS_USER_INITIATED)
    assert_equal(qos_rc, 0)


def test_calibrated_clock_monotonic_and_accuracy() raises:
    var clk = CalibratedClock()
    assert_true(clk.mult > 0, "CalibratedClock.mult must be positive")
    assert_equal(clk.shift, UInt8(32))

    var prev = clk.now_ns()
    for _ in range(100_000):
        var cur = clk.now_ns()
        if cur < prev:
            raise Error(
                String(t"CalibratedClock went backwards: {cur} < {prev}")
            )
        prev = cur

    comptime if CompilationTarget.is_macos():
        var ref_start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        var clk_start = clk.now_ns()
        sleep(0.02)
        var ref_end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        var clk_end = clk.now_ns()

        var ref_delta = ref_end - ref_start
        var clk_delta = clk_end - clk_start
        assert_true(ref_delta >= 10_000_000, "reference sleep too short")
        assert_true(clk_delta >= 10_000_000, "calibrated sleep too short")

        var diff = (
            clk_delta - ref_delta if clk_delta
            >= ref_delta else ref_delta - clk_delta
        )
        # Allow 5% + 2 ms scheduling jitter between consecutive reads in CI VMs
        assert_true(
            diff <= (ref_delta // 20) + 2_000_000,
            String(
                t"CalibratedClock drift too large:"
                t" clk={clk_delta} ref={ref_delta}"
            ),
        )


def test_calibrated_clock_uint128_edge_values() raises:
    var clk = CalibratedClock()
    var freq = read_cntfrq_hz()
    var raw_before = read_raw_counter()
    assert_true(raw_before > 0 or freq > 0)

    # Test large raw counter values that would overflow 64-bit intermediate
    # `raw * mult` (e.g. 1 hour, 24 hours, 10 days, and 2^40 / 2^44 ticks) to
    # ensure UInt128 arithmetic is lossless across both 24 MHz ARM counters and
    # multi-GHz x86_64 TSCs.
    var tick_hz = clk.freq_hz if clk.freq_hz > 0 else (
        freq if freq > 0 else UInt64(1_000_000_000)
    )
    var one_hour_ticks = UInt64(3600) * tick_hz
    var ns_1h = clk.raw_to_ns(one_hour_ticks)
    # 1 hour = 3.6e12 ns; verify no wraparound (must be within [3.0e12, 4.2e12])
    assert_true(
        ns_1h > UInt64(3_000_000_000_000) and ns_1h < UInt64(4_200_000_000_000),
        String(t"1h UInt128 conversion wrapped or inaccurate: {ns_1h}"),
    )

    var one_day_ticks = one_hour_ticks * UInt64(24)
    var ns_24h = clk.raw_to_ns(one_day_ticks)
    assert_true(
        ns_24h > ns_1h * UInt64(20),
        String(t"24h UInt128 conversion wrapped: {ns_24h}"),
    )

    var ten_day_ticks = one_day_ticks * UInt64(10)
    var ns_10d = clk.raw_to_ns(ten_day_ticks)
    assert_true(
        ns_10d > ns_24h * UInt64(9),
        String(t"10d UInt128 conversion wrapped: {ns_10d}"),
    )

    var edge_2_40 = UInt64(1) << 40
    var ns_2_40 = clk.raw_to_ns(edge_2_40)
    var expected_2_40 = UInt64(
        (UInt128(edge_2_40) * UInt128(1_000_000_000)) // UInt128(tick_hz)
    )
    assert_true(
        ns_2_40 > (expected_2_40 * UInt64(9)) // UInt64(10)
        and ns_2_40 < (expected_2_40 * UInt64(11)) // UInt64(10),
        String(
            t"2^40 tick edge value wrapped or inaccurate:"
            t" got={ns_2_40} expected~={expected_2_40}"
        ),
    )
    var edge_2_44 = UInt64(1) << 44
    var ns_2_44 = clk.raw_to_ns(edge_2_44)
    assert_true(
        ns_2_44 >= ns_2_40 * UInt64(15) and ns_2_44 <= ns_2_40 * UInt64(17),
        String(
            t"2^44 tick edge value wrapped: ns_2_44={ns_2_44} ns_2_40={ns_2_40}"
        ),
    )
    assert_equal(clk.elapsed_ns(UInt64(100), UInt64(100)), UInt64(0))
    assert_equal(
        clk.elapsed_ns(UInt64(100), UInt64(100) + one_hour_ticks), ns_1h
    )


def test_r3_ux_zero_cost_abi_layouts() raises:
    verify_duration_abi()
    verify_header_abi()
    verify_clock_abi()
    verify_slab_abi()
    verify_worker_abi()
    verify_heartbeat_abi()
    comptime assert size_of[Duration]() == 8
    comptime assert size_of[Duration]() == size_of[UInt64]()
    comptime assert size_of[SystemTime]() == 8
    comptime assert size_of[OpKind]() == 1
    comptime assert size_of[OpStateCode]() == 1
    comptime assert size_of[IoBufferDomain]() == 1
    comptime assert size_of[IntrusiveOpHeader]() == 32
    comptime assert size_of[WorkerHandle]() == 64
    comptime assert size_of[ParkState]() == 1
    comptime assert ParkState == CoreParkState
    comptime assert size_of[RuntimePhase]() == 1
    assert_true(Duration.ms(1) != Duration.ms(2))
    assert_true(not (Duration.ms(1) != Duration.ms(1)))
    comptime assert align_of[ComputeWorkerSlot]() == 128
    comptime assert size_of[ComputeWorkerSlot]() % 128 == 0
    comptime assert MAX_RUNTIME_SHARDS == 256
    var topo = CpuTopology.detect()
    assert_true(topo.logical_core_count() >= 1)
    assert_true(topo.physical_core_count >= 1)
    assert_true(topo.numa_node_count >= 1)
    comptime assert size_of[SendInt]() == size_of[Int]()
    comptime assert size_of[SendScalar[DType.float64]]() == size_of[Float64]()
    comptime assert size_of[SendScalar[DType.int32]]() == size_of[Int32]()
    comptime assert size_of[SendString]() == size_of[String]()
    comptime assert size_of[SendBytes]() == size_of[List[UInt8]]()
    comptime assert (
        size_of[DisjointSpan[Int]]() == size_of[Span[Int, MutUntrackedOrigin]]()
    )
    assert_equal(size_of[Duration](), 8)
    assert_equal(size_of[SendInt](), size_of[Int]())
    assert_equal(size_of[SendScalar[DType.float64]](), 8)
    assert_equal(
        size_of[DisjointSpan[Int]](), size_of[Span[Int, MutUntrackedOrigin]]()
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
