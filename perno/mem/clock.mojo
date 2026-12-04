"""Overflow-free `UInt128` widening-multiply calibrated monotonic clock."""

from std.sys import CompilationTarget

from perno.sys.arch import read_cntfrq_hz, read_raw_counter
from perno.sys.posix import (
    CLOCK_MONOTONIC,
    CLOCK_UPTIME_RAW,
    clock_gettime,
    clock_gettime_nsec_np,
    mach_timebase_info,
    mach_timebase_info_t,
    timespec_t,
)
from perno.sys.windows_iocp import (
    QueryPerformanceCounter,
    QueryPerformanceFrequency,
)


comptime DEFAULT_CLOCK_SHIFT: UInt8 = 32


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
            var tb = mach_timebase_info_t()
            var tb_rc = mach_timebase_info(Pointer(to=tb))
            var cnt_freq = read_cntfrq_hz()
            if tb_rc == 0 and tb.denom != 0 and tb.numer != 0:
                self.mult = _compute_mult_from_ratio(
                    UInt64(tb.numer), UInt64(tb.denom), Self.shift
                )
                if cnt_freq > 0:
                    self.freq_hz = cnt_freq
                else:
                    self.freq_hz = UInt64(
                        (UInt128(1_000_000_000) * UInt128(tb.denom))
                        // UInt128(tb.numer)
                    )
                # Sanity-verify against clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                # when cntfrq_el0 is present on Apple Silicon.
                var t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                var r0 = read_raw_counter()
                if t0 == 0 or r0 == 0:
                    self._use_os_fallback = cnt_freq == 0
            elif cnt_freq > 0:
                self.freq_hz = cnt_freq
                self.mult = _compute_mult_from_hz(cnt_freq, Self.shift)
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
                # Calibrate TSC against CLOCK_MONOTONIC over ~2 ms.
                var ts0 = timespec_t()
                var ts1 = timespec_t()
                if clock_gettime(CLOCK_MONOTONIC, Pointer(to=ts0)) == 0:
                    var r0 = read_raw_counter()
                    var ns0 = UInt64(ts0.tv_sec) * 1_000_000_000 + UInt64(
                        ts0.tv_nsec
                    )
                    var ns1 = ns0
                    var r1 = r0
                    while ns1 - ns0 < 2_000_000:
                        if clock_gettime(CLOCK_MONOTONIC, Pointer(to=ts1)) != 0:
                            break
                        r1 = read_raw_counter()
                        ns1 = UInt64(ts1.tv_sec) * 1_000_000_000 + UInt64(
                            ts1.tv_nsec
                        )
                    var dt_ns = ns1 - ns0
                    var dt_raw = r1 - r0
                    if dt_ns > 0 and dt_raw > 0:
                        self.mult = _compute_mult_from_ratio(
                            dt_ns, dt_raw, Self.shift
                        )
                        self.freq_hz = UInt64(
                            (UInt128(dt_raw) * UInt128(1_000_000_000))
                            // UInt128(dt_ns)
                        )
                    else:
                        self._use_os_fallback = True
                else:
                    self._use_os_fallback = True
            else:
                self._use_os_fallback = True
        elif CompilationTarget._os() == "windows":
            var qpf: Int64 = 0
            if QueryPerformanceFrequency(Pointer(to=qpf)) != 0 and qpf > 0:
                self.freq_hz = UInt64(qpf)
                self.mult = _compute_mult_from_hz(self.freq_hz, Self.shift)
            else:
                self._use_os_fallback = True
        else:
            self._use_os_fallback = True

    @inline(.always)
    @staticmethod
    def now_raw() -> UInt64:
        """Reads the raw hardware counter (or QPC on Windows)."""
        comptime if CompilationTarget._os() == "windows":
            var qpc: Int64 = 0
            _ = QueryPerformanceCounter(Pointer(to=qpc))
            return UInt64(qpc)
        else:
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
