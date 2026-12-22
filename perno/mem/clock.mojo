"""Overflow-free `UInt128` widening-multiply calibrated monotonic clock & zero-TLS `WallClock` / `SystemTime`."""

from std.ffi import external_call
from std.memory import MutOpaquePointer
from std.sys import CompilationTarget, size_of

from perno.core.duration import Duration
from perno.sys.arch import cpu_relax, read_cntfrq_hz, read_raw_counter
from perno.sys.posix import (
    CLOCK_MONOTONIC,
    CLOCK_REALTIME,
    CLOCK_UPTIME_RAW,
    MAP_ANON,
    MAP_PRIVATE,
    PROT_READ,
    PROT_WRITE,
    clock_gettime,
    clock_gettime_nsec_np,
    mach_timebase_info,
    mach_timebase_info_t,
    mmap,
    munmap,
    timespec_t,
)


comptime DEFAULT_CLOCK_SHIFT: UInt8 = 32
# 13-byte key fits inside C++ std::string SSO (15B libstdc++ / 22B libc++) so
# CompilerRT global lookup never triggers a heap allocation under alloc_spy.
comptime _X86_TSC_CACHE_KEY: StaticString = "perno_x86_tsc"


@fieldwise_init
struct _X86TscCalibration(Defaultable, TrivialRegisterPassable):
    var mult: UInt64
    var freq_hz: UInt64
    var use_os_fallback: Bool

    def __init__(out self):
        self.mult = UInt64(1) << UInt64(DEFAULT_CLOCK_SHIFT)
        self.freq_hz = 1_000_000_000
        self.use_os_fallback = True


def _calibrate_x86_tsc_uncached() -> _X86TscCalibration:
    """Calibrates Linux x86_64 TSC against `CLOCK_MONOTONIC` over ~2 ms with
    bracketed reads to reject hypervisor preemption skew."""
    var best = _X86TscCalibration()
    var best_overhead = UInt64.max

    comptime if CompilationTarget.is_linux() and CompilationTarget.is_x86():
        var ts0 = timespec_t()
        var ts1 = timespec_t()
        for _ in range(3):
            var r0a = read_raw_counter()
            if clock_gettime(CLOCK_MONOTONIC, Pointer(to=ts0)) != 0:
                return _X86TscCalibration()
            var r0b = read_raw_counter()
            var ns0 = UInt64(ts0.tv_sec) * 1_000_000_000 + UInt64(ts0.tv_nsec)
            var ns1 = ns0
            var r1a = r0b
            var r1b = r0b
            var ok = True
            while ns1 - ns0 < 2_000_000:
                cpu_relax()
                r1a = read_raw_counter()
                if clock_gettime(CLOCK_MONOTONIC, Pointer(to=ts1)) != 0:
                    ok = False
                    break
                r1b = read_raw_counter()
                ns1 = UInt64(ts1.tv_sec) * 1_000_000_000 + UInt64(ts1.tv_nsec)
            if not ok or ns1 <= ns0 or r0b < r0a or r1b < r1a or r1a <= r0b:
                continue
            var r0 = r0a + ((r0b - r0a) >> UInt64(1))
            var r1 = r1a + ((r1b - r1a) >> UInt64(1))
            var dt_ns = ns1 - ns0
            var dt_raw = r1 - r0
            var overhead = (r0b - r0a) + (r1b - r1a)
            if dt_ns == 0 or dt_raw == 0:
                continue
            var freq = UInt64(
                (UInt128(dt_raw) * UInt128(1_000_000_000)) // UInt128(dt_ns)
            )
            # Reject bogus VM/preemption measurements outside [100 MHz, 20 GHz].
            if freq < UInt64(100_000_000) or freq > UInt64(20_000_000_000):
                continue
            if overhead < best_overhead:
                best_overhead = overhead
                best = _X86TscCalibration(
                    mult=_compute_mult_from_ratio(
                        dt_ns, dt_raw, DEFAULT_CLOCK_SHIFT
                    ),
                    freq_hz=freq,
                    use_os_fallback=False,
                )
            # Accept immediately if bracket jitter is < 5% of total ticks.
            if overhead * UInt64(20) < dt_raw:
                return best
    return best


def _init_x86_tsc_cache() -> (
    Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]]
):
    var page = mmap(
        None,
        4096,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANON,
        -1,
        0,
    )
    if case .some(raw) = page:
        raw.unsafe_bitcast[
            _X86TscCalibration
        ]()[] = _calibrate_x86_tsc_uncached()
        return raw
    return None


def _destroy_x86_tsc_cache(
    ptr: Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
):
    if case .some(raw) = ptr:
        _ = munmap(raw, 4096)


@inline(.always)
def _get_cached_x86_tsc_calibration() -> _X86TscCalibration:
    var p = external_call[
        "KGEN_CompilerRT_GetOrCreateGlobal",
        Optional[MutOpaquePointer[MutUnsafeUntrackedOrigin]],
    ](_X86_TSC_CACHE_KEY, _init_x86_tsc_cache, _destroy_x86_tsc_cache)
    if case .some(raw) = p:
        return raw.unsafe_bitcast[_X86TscCalibration]()[]
    return _calibrate_x86_tsc_uncached()


@inline(.always)
def _compute_mult_from_ratio(
    numer: UInt64, denom: UInt64, shift: UInt8
) -> UInt64:
    if denom == 0:
        return UInt64(1) << UInt64(shift)
    var num128 = UInt128(numer) << UInt128(shift)
    var den128 = UInt128(denom)
    return UInt64((num128 + (den128 >> UInt128(1))) // den128)


@inline(.always)
def _compute_mult_from_hz(freq_hz: UInt64, shift: UInt8) -> UInt64:
    return _compute_mult_from_ratio(1_000_000_000, freq_hz, shift)


struct CalibratedClock(TrivialRegisterPassable):
    """Fast monotonic clock scaling hardware ticks to nanoseconds via `UInt128` mul-shift.

    `now_ns()` computes:
        `UInt64((UInt128(raw) * UInt128(self.mult)) >> UInt128(Self.shift))`
    which lowers to a single `umulh` / `mulq` widening multiply without 64-bit
    overflow even after decades of continuous uptime.
    """

    comptime shift: UInt8 = DEFAULT_CLOCK_SHIFT

    var mult: UInt64
    var freq_hz: UInt64
    var _use_os_fallback: Bool

    def __init__(out self):
        self.mult = UInt64(1) << UInt64(Self.shift)
        self.freq_hz = 1_000_000_000
        self._use_os_fallback = False

        comptime if CompilationTarget.is_macos():
            var cnt_freq = read_cntfrq_hz()
            if cnt_freq > 0:
                # On ARM64 macOS (bare-metal M1..M6 and Virtualization.framework
                # VMs), `read_raw_counter()` reads `cntvct_el0`, whose exact
                # architectural frequency is `cntfrq_el0`. Computing `mult`
                # directly from `cntfrq_el0` guarantees consistency across both
                # 24 MHz and 1 GHz counters even if `mach_timebase_info` differs.
                self.freq_hz = cnt_freq
                self.mult = _compute_mult_from_hz(cnt_freq, Self.shift)
                if read_raw_counter() == 0:
                    self._use_os_fallback = True
            else:
                var tb = mach_timebase_info_t()
                var tb_rc = mach_timebase_info(Pointer(to=tb))
                if tb_rc == 0 and tb.denom != 0 and tb.numer != 0:
                    self.mult = _compute_mult_from_ratio(
                        UInt64(tb.numer), UInt64(tb.denom), Self.shift
                    )
                    self.freq_hz = UInt64(
                        (UInt128(1_000_000_000) * UInt128(tb.denom))
                        // UInt128(tb.numer)
                    )
                    var t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                    var r0 = read_raw_counter()
                    if t0 == 0 or r0 == 0:
                        self._use_os_fallback = True
                else:
                    self._use_os_fallback = True
        elif CompilationTarget.is_linux():
            comptime if CompilationTarget.is_arm():
                var cnt_freq = read_cntfrq_hz()
                if cnt_freq > 0:
                    self.freq_hz = cnt_freq
                    self.mult = _compute_mult_from_hz(cnt_freq, Self.shift)
                else:
                    self._use_os_fallback = True
            elif CompilationTarget.is_x86():
                # Process-wide cached TSC calibration (runs ~2 ms spin once per
                # process; ~15 ns and 0 heap allocations on subsequent calls).
                var cal = _get_cached_x86_tsc_calibration()
                self.mult = cal.mult
                self.freq_hz = cal.freq_hz
                self._use_os_fallback = cal.use_os_fallback
            else:
                self._use_os_fallback = True
        else:
            self._use_os_fallback = True

    @inline(.always)
    @staticmethod
    def now_raw() -> UInt64:
        """Reads the raw hardware counter."""
        return read_raw_counter()

    @inline(.always)
    def raw_to_ns(self, raw: UInt64) -> UInt64:
        """Converts raw counter ticks to nanoseconds using overflow-free `UInt128` multiply-shift.
        """
        return UInt64(
            (UInt128(raw) * UInt128(self.mult)) >> UInt128(DEFAULT_CLOCK_SHIFT)
        )

    @inline(.always)
    def ns_to_raw(self, ns: UInt64) -> UInt64:
        """Converts nanoseconds to approximate raw counter ticks (saturating to `UInt64.max`).
        """
        if self.mult == 0:
            return 0
        var raw128 = (UInt128(ns) << UInt128(DEFAULT_CLOCK_SHIFT)) // UInt128(
            self.mult
        )
        comptime MAX_U64 = UInt128(UInt64.max)
        return UInt64(MAX_U64 if raw128 > MAX_U64 else raw128)

    @inline(.always)
    def now_ns(self) -> UInt64:
        """Returns current monotonic nanoseconds."""
        if self._use_os_fallback:
            comptime if CompilationTarget.is_macos():
                return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
            elif CompilationTarget.is_linux():
                return clock_gettime_nsec_np(CLOCK_MONOTONIC)
            else:
                return 0
        return self.raw_to_ns(Self.now_raw())

    @inline(.always)
    def elapsed_ns(self, start_raw: UInt64, end_raw: UInt64) -> UInt64:
        """Returns elapsed nanoseconds between two `now_raw()` samples."""
        if end_raw <= start_raw:
            return 0
        return self.raw_to_ns(end_raw - start_raw)


# ===-----------------------------------------------------------------------===#
# Wall-Clock Time (`SystemTime` & `WallClock`, Zero TLS, `CLOCK_REALTIME`)
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct SystemTime(
    Comparable, Defaultable, Equatable, TrivialRegisterPassable, Writable
):
    """Zero-cost 8-byte Unix wall-clock timestamp (nanoseconds since 1970-01-01T00:00:00Z).

    Backed by POSIX `CLOCK_REALTIME` with zero TLS and saturating `Duration`
    arithmetic (`+`, `-`, `duration_since`, `saturating_duration_since`).
    """

    var unix_ns: UInt64

    comptime UNIX_EPOCH = Self(UInt64(0))

    @inline(.always)
    def __init__(out self):
        self.unix_ns = 0

    @staticmethod
    @inline(.always)
    def now() -> Self:
        """Returns the current wall-clock time via `CLOCK_REALTIME`."""
        return Self(WallClock.now_unix_ns())

    @staticmethod
    @inline(.always)
    def from_unix_ns(ns: UInt64) -> Self:
        return Self(ns)

    @staticmethod
    @inline(.always)
    def from_unix_ms(ms: UInt64) -> Self:
        var wide = UInt128(ms) * UInt128(1_000_000)
        comptime MAX_U64 = UInt128(UInt64.max)
        return Self(UInt64(MAX_U64 if wide > MAX_U64 else wide))

    @staticmethod
    @inline(.always)
    def from_unix_secs(secs: UInt64) -> Self:
        var wide = UInt128(secs) * UInt128(1_000_000_000)
        comptime MAX_U64 = UInt128(UInt64.max)
        return Self(UInt64(MAX_U64 if wide > MAX_U64 else wide))

    @inline(.always)
    def as_unix_ns(self) -> UInt64:
        return self.unix_ns

    @inline(.always)
    def as_unix_ms(self) -> UInt64:
        return self.unix_ns // UInt64(1_000_000)

    @inline(.always)
    def as_unix_secs(self) -> UInt64:
        return self.unix_ns // UInt64(1_000_000_000)

    @inline(.always)
    def subsec_nanos(self) -> UInt32:
        return UInt32(self.unix_ns % UInt64(1_000_000_000))

    @inline(.always)
    def __add__(self, d: Duration) -> Self:
        var wide = UInt128(self.unix_ns) + UInt128(d.nanos)
        comptime MAX_U64 = UInt128(UInt64.max)
        return Self(UInt64(MAX_U64 if wide > MAX_U64 else wide))

    @inline(.always)
    def __sub__(self, d: Duration) -> Self:
        return Self(
            self.unix_ns - d.nanos if self.unix_ns >= d.nanos else UInt64(0)
        )

    @inline(.always)
    def duration_since(self, earlier: Self) -> Optional[Duration]:
        """Returns elapsed `Duration` since `earlier`, or `None` if `self < earlier` (e.g. NTP step).
        """
        if self.unix_ns < earlier.unix_ns:
            return None
        return Duration.ns(self.unix_ns - earlier.unix_ns)

    @inline(.always)
    def saturating_duration_since(self, earlier: Self) -> Duration:
        """Returns elapsed `Duration` since `earlier`, saturating to `Duration.ZERO` on backward skew.
        """
        if self.unix_ns <= earlier.unix_ns:
            return Duration.ZERO
        return Duration.ns(self.unix_ns - earlier.unix_ns)

    @inline(.always)
    def elapsed(self) -> Optional[Duration]:
        """Returns elapsed wall-clock `Duration` since `self`, or `None` if clock moved backwards.
        """
        return Self.now().duration_since(self)

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return self.unix_ns == other.unix_ns

    @inline(.always)
    def __lt__(self, other: Self) -> Bool:
        return self.unix_ns < other.unix_ns

    @inline(.always)
    def __le__(self, other: Self) -> Bool:
        return self.unix_ns <= other.unix_ns

    @inline(.always)
    def __gt__(self, other: Self) -> Bool:
        return self.unix_ns > other.unix_ns

    @inline(.always)
    def __ge__(self, other: Self) -> Bool:
        return self.unix_ns >= other.unix_ns

    def write_to(self, mut writer: Some[Writer]):
        writer.write(
            "SystemTime(",
            self.as_unix_secs(),
            "s+",
            self.subsec_nanos(),
            "ns)",
        )


struct WallClock(Defaultable, TrivialRegisterPassable):
    """Zero-TLS, thread-safe OS wall clock backed by `CLOCK_REALTIME`.

    Unlike `CalibratedClock` (strictly monotonic), `WallClock` tracks real-world
    Unix epoch time suitable for HTTP `Date`/`Expires` headers, JWT/cookie
    expirations, structured log timestamps, and persistent TTLs.
    """

    @inline(.always)
    def __init__(out self):
        pass

    @staticmethod
    @inline(.always)
    def now_timespec() -> timespec_t:
        """Reads raw POSIX `timespec_t` from `CLOCK_REALTIME`."""
        var ts = timespec_t()
        if clock_gettime(CLOCK_REALTIME, Pointer(to=ts)) == 0:
            return ts
        return timespec_t()

    @staticmethod
    @inline(.always)
    def now_unix_ns() -> UInt64:
        """Returns current Unix timestamp in nanoseconds via `CLOCK_REALTIME`.
        """
        var ts = timespec_t()
        if clock_gettime(CLOCK_REALTIME, Pointer(to=ts)) == 0:
            if ts.tv_sec < 0:
                return 0
            return UInt64(ts.tv_sec) * UInt64(1_000_000_000) + UInt64(
                ts.tv_nsec
            )
        return 0

    @staticmethod
    @inline(.always)
    def now_unix_ms() -> UInt64:
        """Returns current Unix timestamp in milliseconds via `CLOCK_REALTIME`.
        """
        return Self.now_unix_ns() // UInt64(1_000_000)

    @staticmethod
    @inline(.always)
    def now_unix_secs() -> UInt64:
        """Returns current Unix timestamp in whole seconds via `CLOCK_REALTIME`.
        """
        return Self.now_unix_ns() // UInt64(1_000_000_000)

    @staticmethod
    @inline(.always)
    def now() -> SystemTime:
        """Returns current wall-clock time as a `SystemTime`."""
        return SystemTime(Self.now_unix_ns())


def verify_clock_abi():
    """Compile-time assertions verifying `SystemTime` is 8-byte identical to `UInt64`.
    """
    comptime assert size_of[SystemTime]() == size_of[UInt64]()
