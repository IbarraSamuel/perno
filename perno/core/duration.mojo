"""Zero-cost 8-byte `Duration` value type (`TrivialRegisterPassable`, identical ABI to `UInt64`)."""

from std.sys import size_of


@fieldwise_init
struct Duration(
    Comparable, Defaultable, Equatable, TrivialRegisterPassable, Writable
):
    """Non-negative nanosecond duration with zero-overhead `UInt64` layout.

    Construct via `Duration.ns(...)`, `Duration.us(...)`, `Duration.ms(...)`,
    `Duration.secs(...)`, `Duration.zero()`, or `Duration(nanos)`.
    """

    var nanos: UInt64

    comptime ZERO = Self(UInt64(0))

    @inline(.always)
    def __init__(out self):
        self.nanos = 0

    @staticmethod
    @inline(.always)
    def zero() -> Self:
        return Self(UInt64(0))

    @staticmethod
    @inline(.always)
    def ns(n: UInt64) -> Self:
        return Self(n)

    @staticmethod
    @inline(.always)
    def ns(n: Int) -> Self:
        return Self(UInt64(n) if n > 0 else UInt64(0))

    @staticmethod
    @inline(.always)
    def from_ns(n: UInt64) -> Self:
        return Self(n)

    @staticmethod
    @inline(.always)
    def from_ns(n: Int) -> Self:
        return Self(UInt64(n) if n > 0 else UInt64(0))

    @staticmethod
    @inline(.always)
    def us(n: UInt64) -> Self:
        return Self(n * UInt64(1_000))

    @staticmethod
    @inline(.always)
    def us(n: Int) -> Self:
        return Self((UInt64(n) if n > 0 else UInt64(0)) * UInt64(1_000))

    @staticmethod
    @inline(.always)
    def ms(n: UInt64) -> Self:
        return Self(n * UInt64(1_000_000))

    @staticmethod
    @inline(.always)
    def ms(n: Int) -> Self:
        return Self((UInt64(n) if n > 0 else UInt64(0)) * UInt64(1_000_000))

    @staticmethod
    @inline(.always)
    def secs(n: UInt64) -> Self:
        return Self(n * UInt64(1_000_000_000))

    @staticmethod
    @inline(.always)
    def secs(n: Int) -> Self:
        return Self((UInt64(n) if n > 0 else UInt64(0)) * UInt64(1_000_000_000))

    @inline(.always)
    def as_ns(self) -> UInt64:
        return self.nanos

    @inline(.always)
    def as_us(self) -> UInt64:
        return self.nanos // UInt64(1_000)

    @inline(.always)
    def as_ms(self) -> UInt64:
        return self.nanos // UInt64(1_000_000)

    @inline(.always)
    def as_secs(self) -> UInt64:
        return self.nanos // UInt64(1_000_000_000)

    @inline(.always)
    def is_zero(self) -> Bool:
        return self.nanos == 0

    @inline(.always)
    def __add__(self, other: Self) -> Self:
        return Self(self.nanos + other.nanos)

    @inline(.always)
    def __sub__(self, other: Self) -> Self:
        return Self(
            self.nanos - other.nanos if self.nanos >= other.nanos else UInt64(0)
        )

    @inline(.always)
    def __mul__(self, factor: UInt64) -> Self:
        return Self(self.nanos * factor)

    @inline(.always)
    def __mul__(self, factor: Int) -> Self:
        return Self(self.nanos * (UInt64(factor) if factor > 0 else UInt64(0)))

    @inline(.always)
    def __rmul__(self, factor: UInt64) -> Self:
        return Self(factor * self.nanos)

    @inline(.always)
    def __rmul__(self, factor: Int) -> Self:
        return Self((UInt64(factor) if factor > 0 else UInt64(0)) * self.nanos)

    @inline(.always)
    def __floordiv__(self, divisor: UInt64) -> Self:
        return Self(self.nanos // divisor)

    @inline(.always)
    def __eq__(self, other: Self) -> Bool:
        return self.nanos == other.nanos

    @inline(.always)
    def __ne__(self, other: Self) -> Bool:
        return self.nanos != other.nanos

    @inline(.always)
    def __lt__(self, other: Self) -> Bool:
        return self.nanos < other.nanos

    @inline(.always)
    def __le__(self, other: Self) -> Bool:
        return self.nanos <= other.nanos

    @inline(.always)
    def __gt__(self, other: Self) -> Bool:
        return self.nanos > other.nanos

    @inline(.always)
    def __ge__(self, other: Self) -> Bool:
        return self.nanos >= other.nanos

    def write_to(self, mut writer: Some[Writer]):
        if (
            self.nanos >= UInt64(1_000_000_000)
            and self.nanos % UInt64(1_000_000_000) == 0
        ):
            writer.write(self.nanos // UInt64(1_000_000_000), "s")
        elif (
            self.nanos >= UInt64(1_000_000)
            and self.nanos % UInt64(1_000_000) == 0
        ):
            writer.write(self.nanos // UInt64(1_000_000), "ms")
        elif self.nanos >= UInt64(1_000) and self.nanos % UInt64(1_000) == 0:
            writer.write(self.nanos // UInt64(1_000), "us")
        else:
            writer.write(self.nanos, "ns")


def verify_duration_abi():
    """Compile-time layout check ensuring `Duration` is 8-byte identical to `UInt64`.
    """
    comptime assert size_of[Duration]() == size_of[UInt64]()
