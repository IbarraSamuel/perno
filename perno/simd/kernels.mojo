"""Register-fused elementwise SIMD kernels (`SimdKernel`, `FusedSimd`, built-in kernels).

Provides the `SimdKernel` trait, register-fused `FusedSimd[K1, K2]` (`k1 | k2`),
and ergonomic built-in kernels (`ScaleSimd`, `BiasSimd`, `LinearSimd`,
`ClampSimd`, `CastSimd`, `SimdFn`) for zero-intermediate-allocation vectorized
computation.

Consecutive `SimdKernel` stages compose via `|` or `fused_simd(...)` into
`FusedSimd`, evaluating the entire chain directly in SIMD registers with zero
intermediate memory materialization.
"""

from std.sys.info import simd_width_of


trait SimdKernel(Copyable, Deinitable):
    """Stateless or value-carrying elementwise SIMD kernel.

    Any type conforming to `SimdKernel` automatically supports register-fused
    chaining via the `|` operator (`k1 | k2`) whenever `k1.out_dtype == k2.dtype`.
    """

    comptime dtype: DType
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dtype
    """Output scalar element `DType` (defaults to `Self.dtype`)."""

    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Transform a SIMD vector of `width` elements in registers.

        Parameters:
            width: SIMD vector lane count.

        Args:
            v: Input SIMD vector of `Self.dtype`.

        Returns:
            Transformed SIMD vector of `Self.out_dtype`.
        """
        ...

    @inline(.always)
    def __or__[NextK: SimdKernel](self, other: NextK) -> FusedSimd[Self, NextK]:
        """Fuse `self` followed by `other` in SIMD registers.

        Parameters:
            NextK: Downstream `SimdKernel` type accepting `Self.out_dtype`.

        Args:
            other: Downstream kernel to apply after `self`.

        Returns:
            A `FusedSimd[Self, NextK]` evaluating `other(self(v))` in registers.
        """
        comptime assert Self.out_dtype == NextK.dtype, (
            "SimdKernel `|` dtype mismatch: upstream out_dtype must equal"
            " downstream dtype"
        )
        return FusedSimd[Self, NextK](self.copy(), other.copy())


@inline(.always)
def simd_kernel_width[K: SimdKernel]() -> Int:
    """Returns the portable target SIMD lane width for kernel `K`.

    Uses `min(simd_width_of[K.dtype](), simd_width_of[K.out_dtype]())` so both
    input and output vectors fit cleanly in hardware SIMD registers without
    spilling across widening or narrowing `CastSimd` chains on any CPU target.
    """
    comptime in_w = simd_width_of[K.dtype]()
    comptime out_w = simd_width_of[K.out_dtype]()
    return in_w if in_w < out_w else out_w


struct FusedSimd[
    K1: SimdKernel,
    K2: SimdKernel,
](Copyable, Movable, SimdKernel):
    """Register-fused composition of two `SimdKernel` stages (`k1 | k2`).

    Evaluates `k2.apply(k1.apply(v))` directly in SIMD registers with zero
    intermediate memory allocations or extra memory passes.

    Parameters:
        K1: Upstream `SimdKernel` type.
        K2: Downstream `SimdKernel` type whose `dtype` matches `K1.out_dtype`.
    """

    comptime dtype: DType = Self.K1.dtype
    """Input element `DType` inherited from `K1`."""
    comptime out_dtype: DType = Self.K2.out_dtype
    """Output element `DType` inherited from `K2`."""

    var k1: Self.K1
    """Upstream SIMD kernel."""
    var k2: Self.K2
    """Downstream SIMD kernel."""

    @inline(.always)
    def __init__(out self, var k1: Self.K1, var k2: Self.K2):
        comptime assert (
            Self.K1.out_dtype == Self.K2.dtype
        ), "FusedSimd dtype mismatch: K1.out_dtype must equal K2.dtype"
        self.k1 = k1^
        self.k2 = k2^

    @inline(.always)
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Apply `k1` then `k2` in SIMD registers.

        Parameters:
            width: SIMD vector lane count.

        Args:
            v: Input SIMD vector.

        Returns:
            Output SIMD vector produced by `k2(k1(v))`.
        """
        comptime assert (
            Self.K1.out_dtype == Self.K2.dtype
        ), "FusedSimd dtype mismatch: K1.out_dtype must equal K2.dtype"
        var mid = self.k1.apply[width](v)
        return self.k2.apply[width](rebind[SIMD[Self.K2.dtype, width]](mid))


@inline(.always)
def fused_simd[
    K1: SimdKernel,
    K2: SimdKernel,
](k1: K1, k2: K2) -> FusedSimd[K1, K2]:
    """Compose two `SimdKernel` instances into a register-fused `FusedSimd`.

    Parameters:
        K1: Upstream `SimdKernel` type.
        K2: Downstream `SimdKernel` type whose `dtype` matches `K1.out_dtype`.

    Args:
        k1: Upstream SIMD kernel.
        k2: Downstream SIMD kernel.

    Returns:
        A `FusedSimd[K1, K2]` evaluating `k2(k1(v))` in registers.
    """
    comptime assert (
        K1.out_dtype == K2.dtype
    ), "fused_simd dtype mismatch: K1.out_dtype must equal K2.dtype"
    return FusedSimd[K1, K2](k1.copy(), k2.copy())


@fieldwise_init
struct ScaleSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise multiplicative scaling kernel (`v * scale`).

    Parameters:
        dt: Scalar element `DType`.
    """

    comptime dtype: DType = Self.dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dt
    """Output scalar element `DType`."""

    var scale: Scalar[Self.dt]
    """Multiplicative scale factor."""

    @inline(.always)
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Multiply each lane of `v` by `self.scale`."""
        return v * self.scale


@fieldwise_init
struct BiasSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise additive bias kernel (`v + bias`).

    Parameters:
        dt: Scalar element `DType`.
    """

    comptime dtype: DType = Self.dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dt
    """Output scalar element `DType`."""

    var bias: Scalar[Self.dt]
    """Additive bias offset."""

    @inline(.always)
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Add `self.bias` to each lane of `v`."""
        return v + self.bias


@fieldwise_init
struct LinearSimd[dt: DType](
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise affine linear kernel (`fma(v, scale, bias)` / `v * scale + bias`).

    Uses hardware FMA (`SIMD.fma`) for floating-point dtypes and exact
    `v * scale + bias` for integer dtypes.

    Parameters:
        dt: Scalar element `DType`.
    """

    comptime dtype: DType = Self.dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dt
    """Output scalar element `DType`."""

    var scale: Scalar[Self.dt]
    """Multiplicative scale factor."""
    var bias: Scalar[Self.dt]
    """Additive bias offset."""

    @inline(.always)
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Compute `v * self.scale + self.bias` elementwise (FMA for floats)."""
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
    """Elementwise clamping kernel (`v.clamp(lo, hi)`).

    Parameters:
        dt: Scalar element `DType`.
    """

    comptime dtype: DType = Self.dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.dt
    """Output scalar element `DType`."""

    var lo: Scalar[Self.dt]
    """Inclusive lower clamp bound."""
    var hi: Scalar[Self.dt]
    """Inclusive upper clamp bound."""

    @inline(.always)
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Clamp each lane of `v` to `[self.lo, self.hi]`."""
        return v.clamp(self.lo, self.hi)


@fieldwise_init
struct CastSimd[in_dt: DType, out_dt: DType](
    Copyable, Defaultable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Elementwise type-casting kernel (`v.cast[out_dt]()`).

    Parameters:
        in_dt: Input scalar element `DType`.
        out_dt: Output scalar element `DType`.
    """

    comptime dtype: DType = Self.in_dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.out_dt
    """Output scalar element `DType`."""

    @inline(.always)
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Cast each lane of `v` from `in_dt` to `out_dt`."""
        return v.cast[Self.out_dtype]()


@fieldwise_init
struct SimdFn[
    in_dt: DType,
    out_dt: DType = in_dt,
    //,
    func: def[width: Int](SIMD[in_dt, width]) thin -> SIMD[out_dt, width],
](Copyable, Defaultable, Movable, SimdKernel, TrivialRegisterPassable):
    """Stateless wrapper lifting a parameterized SIMD function into a `SimdKernel`.

    Parameters:
        in_dt: Input scalar element `DType` (inferred from `func`).
        out_dt: Output scalar element `DType` (inferred from `func`).
        func: Compile-time parameterized stateless SIMD function.
    """

    comptime dtype: DType = Self.in_dt
    """Input scalar element `DType`."""
    comptime out_dtype: DType = Self.out_dt
    """Output scalar element `DType`."""

    @inline(.always)
    def apply[
        width: Int
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        """Invoke `Self.func[width](v)` in SIMD registers."""
        return Self.func[width](v)
