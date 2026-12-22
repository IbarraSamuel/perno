"""Register-fused elementwise & binary SIMD kernels (`SimdKernel`, `BinarySimdKernel`, `FusedSimd`).

Provides:
  - Unary `SimdKernel` trait with `width: SIMDLength` width inference (`11.3`),
    register-fused `k1 | k2` composition, hardware FMA fusion (`ScaleSimd | BiasSimd -> LinearSimd`, `10.8`),
    and fluent dtype-propagating chaining (`k.with_scale(a).with_bias(b).clamp(lo, hi).cast[DType.float64]()`, `11.7`).
  - Built-in unary kernels: `ScaleSimd`, `BiasSimd`, `LinearSimd`, `ClampSimd`,
    `CastSimd`, `SimdFn`.
  - Multi-input `BinarySimdKernel` trait (`4.3`) and built-in kernels:
    `AddSimd`, `SubSimd`, `MulSimd`, `MinSimd`, `MaxSimd`, `AxpySimd`, `BinarySimdFn`.
"""

from std.reflection import reflect
from std.sys.info import simd_width_of


trait SimdKernel(Copyable, Deinitable):
    """Stateless or value-carrying elementwise SIMD kernel.

    Any type conforming to `SimdKernel` automatically supports:
      - Register-fused `|` chaining (`k1 | k2`)
      - Automatic SIMD lane width inference (`kernel.apply(v)` via `SIMDLength`)
      - Fluent dtype-propagating chaining (`.with_scale(...)`, `.with_bias(...)`,
        `.with_linear(...)`, `.clamp(...)`, `.cast[...]()`).
    """

    comptime dtype: DType
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dtype
    """Output scalar element `DType` (defaults to `Self.dtype`)."""

    def apply[
        width: SIMDLength
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Transform a SIMD vector of `width` elements in registers."""
        ...

    @inline(.always)
    def __or__[
        _NextK: SimdKernel
    ](self, other: _NextK) -> FusedSimd[Self, _NextK]:
        """Fuse `self` followed by `other` in SIMD registers."""
        comptime assert Self.out_dtype == _NextK.dtype, (
            "SimdKernel `|` dtype mismatch between "
            + reflect[Self].name()
            + " and "
            + reflect[_NextK].name()
            + ": upstream out_dtype must equal downstream dtype"
        )
        return FusedSimd[Self, _NextK](self.copy(), other.copy())

    @inline(.always)
    def with_scale(
        self, factor: Scalar[Self.out_dtype]
    ) -> FusedSimd[Self, ScaleSimd[Self.out_dtype]]:
        """Fluent register-fused scaling stage (`v * factor`)."""
        return FusedSimd[Self, ScaleSimd[Self.out_dtype]](
            self.copy(), ScaleSimd[Self.out_dtype](factor)
        )

    @inline(.always)
    def with_bias(
        self, offset: Scalar[Self.out_dtype]
    ) -> FusedSimd[Self, BiasSimd[Self.out_dtype]]:
        """Fluent register-fused additive bias stage (`v + offset`)."""
        return FusedSimd[Self, BiasSimd[Self.out_dtype]](
            self.copy(), BiasSimd[Self.out_dtype](offset)
        )

    @inline(.always)
    def with_linear(
        self, factor: Scalar[Self.out_dtype], offset: Scalar[Self.out_dtype]
    ) -> FusedSimd[Self, LinearSimd[Self.out_dtype]]:
        """Fluent register-fused affine FMA stage (`fma(v, factor, offset)`)."""
        return FusedSimd[Self, LinearSimd[Self.out_dtype]](
            self.copy(), LinearSimd[Self.out_dtype](factor, offset)
        )

    @inline(.always)
    def clamp(
        self, lo: Scalar[Self.out_dtype], hi: Scalar[Self.out_dtype]
    ) -> FusedSimd[Self, ClampSimd[Self.out_dtype]]:
        """Fluent register-fused clamping stage (`v.clamp(lo, hi)`)."""
        return FusedSimd[Self, ClampSimd[Self.out_dtype]](
            self.copy(), ClampSimd[Self.out_dtype](lo, hi)
        )

    @inline(.always)
    def cast[
        dst_dt: DType
    ](self) -> FusedSimd[Self, CastSimd[Self.out_dtype, dst_dt]]:
        """Fluent register-fused dtype cast (`v.cast[dst_dt]()`)."""
        return FusedSimd[Self, CastSimd[Self.out_dtype, dst_dt]](
            self.copy(), CastSimd[Self.out_dtype, dst_dt]()
        )


@inline(.always)
def simd_kernel_width[K: SimdKernel]() -> Int:
    """Returns the portable target SIMD lane width for unary kernel `K`."""
    comptime in_w = simd_width_of[K.dtype]()
    comptime out_w = simd_width_of[K.out_dtype]()
    return in_w if in_w < out_w else out_w


struct FusedSimd[
    K1: SimdKernel,
    K2: SimdKernel,
](Copyable, Movable, SimdKernel):
    """Register-fused composition of two `SimdKernel` stages (`k1 | k2`)."""

    comptime dtype: DType = Self.K1.dtype
    comptime out_dtype: DType = Self.K2.out_dtype

    var k1: Self.K1
    var k2: Self.K2

    @inline(.always)
    def __init__(out self, var k1: Self.K1, var k2: Self.K2):
        comptime assert Self.K1.out_dtype == Self.K2.dtype, (
            "FusedSimd dtype mismatch between "
            + reflect[Self.K1].name()
            + " and "
            + reflect[Self.K2].name()
            + ": K1.out_dtype must equal K2.dtype"
        )
        self.k1 = k1^
        self.k2 = k2^

    @inline(.always)
    def apply[
        width: SIMDLength
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        comptime assert Self.K1.out_dtype == Self.K2.dtype, (
            "FusedSimd dtype mismatch between "
            + reflect[Self.K1].name()
            + " and "
            + reflect[Self.K2].name()
        )
        var mid = self.k1.apply[width](v)
        return self.k2.apply[width](rebind[SIMD[Self.K2.dtype, width]](mid))


@inline(.always)
def fused_simd[
    K1: SimdKernel,
    K2: SimdKernel,
](k1: K1, k2: K2) -> FusedSimd[K1, K2]:
    """Compose two `SimdKernel` instances into a register-fused `FusedSimd`."""
    comptime assert K1.out_dtype == K2.dtype, (
        "fused_simd dtype mismatch between "
        + reflect[K1].name()
        + " and "
        + reflect[K2].name()
        + ": K1.out_dtype must equal K2.dtype"
    )
    return FusedSimd[K1, K2](k1.copy(), k2.copy())


@fieldwise_init
struct ScaleSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise multiplicative scaling kernel (`v * scale`).

    Fuses directly into hardware FMA `LinearSimd[dt]` when piped into
    `BiasSimd[dt]` via `|` or `.bias(offset)` (`10.8`).
    """

    comptime dtype: DType = Self.dt
    comptime out_dtype: DType = Self.dt

    var scale: Scalar[Self.dt]

    @inline(.always)
    def apply[
        width: SIMDLength
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        return v * self.scale

    @inline(.always)
    def __or__(self, other: BiasSimd[Self.dt]) -> LinearSimd[Self.dt]:
        """Hardware FMA fusion (`ScaleSimd | BiasSimd -> LinearSimd`)."""
        return LinearSimd[Self.dt](self.scale, other.bias)

    @inline(.always)
    def __or__[
        _NextK: SimdKernel
    ](self, other: _NextK) -> FusedSimd[Self, _NextK]:
        comptime assert Self.out_dtype == _NextK.dtype, (
            "ScaleSimd `|` dtype mismatch with " + reflect[_NextK].name()
        )
        return FusedSimd[Self, _NextK](self.copy(), other.copy())

    @inline(.always)
    def bias(self, offset: Scalar[Self.dt]) -> LinearSimd[Self.dt]:
        """Hardware FMA fusion (`ScaleSimd.bias(offset) -> LinearSimd`)."""
        return LinearSimd[Self.dt](self.scale, offset)

    @inline(.always)
    def with_bias(self, offset: Scalar[Self.dt]) -> LinearSimd[Self.dt]:
        """Hardware FMA fusion (`ScaleSimd.with_bias(offset) -> LinearSimd`)."""
        return LinearSimd[Self.dt](self.scale, offset)


@fieldwise_init
struct BiasSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise additive bias kernel (`v + bias`)."""

    comptime dtype: DType = Self.dt
    comptime out_dtype: DType = Self.dt

    var bias: Scalar[Self.dt]

    @inline(.always)
    def apply[
        width: SIMDLength
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        return v + self.bias


@fieldwise_init
struct LinearSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise affine linear kernel (`fma(v, scale, bias)` / `v * scale + bias`).
    """

    comptime dtype: DType = Self.dt
    comptime out_dtype: DType = Self.dt

    var scale: Scalar[Self.dt]
    var bias: Scalar[Self.dt]

    @inline(.always)
    def apply[
        width: SIMDLength
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        comptime if Self.dt.is_floating_point():
            return v.fma(
                SIMD[Self.dtype, width](self.scale),
                SIMD[Self.dtype, width](self.bias),
            )
        else:
            return v * self.scale + self.bias


@fieldwise_init
struct ClampSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise clamping kernel (`v.clamp(lo, hi)`)."""

    comptime dtype: DType = Self.dt
    comptime out_dtype: DType = Self.dt

    var lo: Scalar[Self.dt]
    var hi: Scalar[Self.dt]

    @inline(.always)
    def apply[
        width: SIMDLength
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        return v.clamp(self.lo, self.hi)


@fieldwise_init
struct CastSimd[in_dt: DType, out_dt: DType](
    Copyable, Defaultable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise type-casting kernel (`v.cast[out_dt]()`)."""

    comptime dtype: DType = Self.in_dt
    comptime out_dtype: DType = Self.out_dt

    @inline(.always)
    def apply[
        width: SIMDLength
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        return v.cast[Self.out_dtype]()


@fieldwise_init
struct SimdFn[
    in_dt: DType,
    out_dt: DType = in_dt,
    //,
    func: def[width: SIMDLength](SIMD[in_dt, width]) thin -> SIMD[
        out_dt, width
    ],
](Copyable, Defaultable, Movable, SimdKernel, TrivialRegisterPassable):
    """Stateless wrapper lifting a parameterized SIMD function into a `SimdKernel`.
    """

    comptime dtype: DType = Self.in_dt
    comptime out_dtype: DType = Self.out_dt

    @inline(.always)
    def apply[
        width: SIMDLength
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        return Self.func[width](v)


# ===-----------------------------------------------------------------------===#
# Binary Multi-Input SIMD Kernels (`BinarySimdKernel`, 4.3)
# ===-----------------------------------------------------------------------===#


trait BinarySimdKernel(Copyable, Deinitable):
    """Multi-input elementwise SIMD kernel combining two vectors in registers.
    """

    comptime lhs_dtype: DType
    comptime rhs_dtype: DType = Self.lhs_dtype
    comptime out_dtype: DType = Self.lhs_dtype

    def apply[
        width: SIMDLength
    ](
        self,
        a: SIMD[Self.lhs_dtype, width],
        b: SIMD[Self.rhs_dtype, width],
    ) -> SIMD[Self.out_dtype, width]:
        ...


@inline(.always)
def simd_binary_width[K: BinarySimdKernel]() -> Int:
    """Returns the portable target SIMD lane width for binary kernel `K`."""
    comptime a_w = simd_width_of[K.lhs_dtype]()
    comptime b_w = simd_width_of[K.rhs_dtype]()
    comptime o_w = simd_width_of[K.out_dtype]()
    comptime ab_w = a_w if a_w < b_w else b_w
    return ab_w if ab_w < o_w else o_w


@fieldwise_init
struct AddSimd[dt: DType](
    BinarySimdKernel, Copyable, Defaultable, Movable, TrivialRegisterPassable
):
    """Elementwise binary addition (`a + b`)."""

    comptime lhs_dtype: DType = Self.dt
    comptime rhs_dtype: DType = Self.dt
    comptime out_dtype: DType = Self.dt

    @inline(.always)
    def apply[
        width: SIMDLength
    ](
        self,
        a: SIMD[Self.lhs_dtype, width],
        b: SIMD[Self.rhs_dtype, width],
    ) -> SIMD[Self.out_dtype, width]:
        return a + b


@fieldwise_init
struct SubSimd[dt: DType](
    BinarySimdKernel, Copyable, Defaultable, Movable, TrivialRegisterPassable
):
    """Elementwise binary subtraction (`a - b`)."""

    comptime lhs_dtype: DType = Self.dt
    comptime rhs_dtype: DType = Self.dt
    comptime out_dtype: DType = Self.dt

    @inline(.always)
    def apply[
        width: SIMDLength
    ](
        self,
        a: SIMD[Self.lhs_dtype, width],
        b: SIMD[Self.rhs_dtype, width],
    ) -> SIMD[Self.out_dtype, width]:
        return a - b


@fieldwise_init
struct MulSimd[dt: DType](
    BinarySimdKernel, Copyable, Defaultable, Movable, TrivialRegisterPassable
):
    """Elementwise binary multiplication (`a * b`)."""

    comptime lhs_dtype: DType = Self.dt
    comptime rhs_dtype: DType = Self.dt
    comptime out_dtype: DType = Self.dt

    @inline(.always)
    def apply[
        width: SIMDLength
    ](
        self,
        a: SIMD[Self.lhs_dtype, width],
        b: SIMD[Self.rhs_dtype, width],
    ) -> SIMD[Self.out_dtype, width]:
        return a * b


@fieldwise_init
struct MinSimd[dt: DType](
    BinarySimdKernel, Copyable, Defaultable, Movable, TrivialRegisterPassable
):
    """Elementwise binary minimum (`min(a, b)`)."""

    comptime lhs_dtype: DType = Self.dt
    comptime rhs_dtype: DType = Self.dt
    comptime out_dtype: DType = Self.dt

    @inline(.always)
    def apply[
        width: SIMDLength
    ](
        self,
        a: SIMD[Self.lhs_dtype, width],
        b: SIMD[Self.rhs_dtype, width],
    ) -> SIMD[Self.out_dtype, width]:
        return min(a, b)


@fieldwise_init
struct MaxSimd[dt: DType](
    BinarySimdKernel, Copyable, Defaultable, Movable, TrivialRegisterPassable
):
    """Elementwise binary maximum (`max(a, b)`)."""

    comptime lhs_dtype: DType = Self.dt
    comptime rhs_dtype: DType = Self.dt
    comptime out_dtype: DType = Self.dt

    @inline(.always)
    def apply[
        width: SIMDLength
    ](
        self,
        a: SIMD[Self.lhs_dtype, width],
        b: SIMD[Self.rhs_dtype, width],
    ) -> SIMD[Self.out_dtype, width]:
        return max(a, b)


@fieldwise_init
struct AxpySimd[dt: DType](
    BinarySimdKernel, Copyable, Movable, TrivialRegisterPassable
):
    """Elementwise FMA AXPY kernel (`alpha * x + y`)."""

    comptime lhs_dtype: DType = Self.dt
    comptime rhs_dtype: DType = Self.dt
    comptime out_dtype: DType = Self.dt

    var alpha: Scalar[Self.dt]

    @inline(.always)
    def apply[
        width: SIMDLength
    ](
        self,
        a: SIMD[Self.lhs_dtype, width],
        b: SIMD[Self.rhs_dtype, width],
    ) -> SIMD[Self.out_dtype, width]:
        comptime if Self.dt.is_floating_point():
            return a.fma(SIMD[Self.dt, width](self.alpha), b)
        else:
            return a * self.alpha + b


@fieldwise_init
struct BinarySimdFn[
    lhs_dt: DType,
    rhs_dt: DType = lhs_dt,
    out_dt: DType = lhs_dt,
    //,
    func: def[width: SIMDLength](
        SIMD[lhs_dt, width], SIMD[rhs_dt, width]
    ) thin -> SIMD[out_dt, width],
](BinarySimdKernel, Copyable, Defaultable, Movable, TrivialRegisterPassable):
    """Stateless wrapper lifting a binary SIMD function into `BinarySimdKernel`.
    """

    comptime lhs_dtype: DType = Self.lhs_dt
    comptime rhs_dtype: DType = Self.rhs_dt
    comptime out_dtype: DType = Self.out_dt

    @inline(.always)
    def apply[
        width: SIMDLength
    ](
        self,
        a: SIMD[Self.lhs_dtype, width],
        b: SIMD[Self.rhs_dtype, width],
    ) -> SIMD[Self.out_dtype, width]:
        return Self.func[width](a, b)
