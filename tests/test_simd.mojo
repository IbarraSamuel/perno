"""Comprehensive test suite for Option B register-fused SIMD compute (`perno.simd`).

Covers:
  - All built-in `SimdKernel`s: `ScaleSimd`, `BiasSimd`, `LinearSimd` (FMA),
    `ClampSimd`, `CastSimd`, `SimdFn`, plus custom user `SimdKernel` types
  - Deep register-fused `|` chains (`FusedSimd`, `fused_simd`, `ParSpanStage | ParSpanStage`)
  - Odd/tail/tile-straddling lengths (0, 1, 3, 7, 13, 15, 16, 17, 63, 64, 65, 1023, 65537)
  - Unaligned odd-offset slices with `NaN` / sentinel guard bands (zero OOB writes)
  - Zero-copy `Span` / `MutSpan` / `DisjointSpan` (in-place and out-of-place,
    including dtype-changing `CastSimd`) and `List` convenience overloads
  - Direct `ComputeCtx` and multi-shard `Runtime` (both `DefaultProactor` and
    `SimProactor`, started and unstarted)
  - `alloc_spy == 0` across inline, `ComputeCtx`, and live started `Runtime`
    zero-copy span paths
"""

from std.atomic import Atomic
from std.benchmark import keep
from std.collections import ImmSpan, List, MutSpan, Span
from std.ffi import OwnedDLHandle
from std.math import abs, isnan
from std.memory import Pointer
from std.sys import inlined_assembly
from std.testing import TestSuite, assert_equal, assert_true
from std.time import sleep

from perno.core.duration import Duration
from perno.proactor.sim import SimProactor
from perno.sched.heartbeat import ComputeCtx, DisjointSpan
from perno.sched.runtime import Runtime, RuntimeConfig
from perno.simd import (
    DEFAULT_SIMD_TILE_SIZE,
    AddSimd,
    AxpySimd,
    BiasSimd,
    BinarySimdFn,
    CastSimd,
    ClampSimd,
    FusedSimd,
    LinearSimd,
    MaxSimd,
    MinSimd,
    MulSimd,
    ParSpanStage,
    ScaleSimd,
    SimdFn,
    SimdKernel,
    SubSimd,
    ascii_to_lower_inplace,
    axpy,
    find_crlf,
    find_crlf_crlf,
    fused_simd,
    memchr,
    par_span,
    simd_dot,
    simd_kernel_width,
    simd_max,
    simd_min,
    simd_prefix_sum,
    simd_prefix_sum_inplace,
    simd_sum,
    zip_with,
)


# ===-----------------------------------------------------------------------===#
# Helpers & Custom Kernels
# ===-----------------------------------------------------------------------===#


def _assert_close_f32(
    got: Float32, expected: Float32, tol: Float32 = Float32(1e-5)
) raises:
    var diff = abs(got - expected)
    assert_true(
        diff <= tol,
        String(
            t"Float32 mismatch: got={got}, expected={expected}, diff={diff}"
        ),
    )


def _assert_close_f64(
    got: Float64, expected: Float64, tol: Float64 = Float64(1e-10)
) raises:
    var diff = abs(got - expected)
    assert_true(
        diff <= tol,
        String(
            t"Float64 mismatch: got={got}, expected={expected}, diff={diff}"
        ),
    )


def _relu_f32[
    w: SIMDLength
](v: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    return max(v, SIMD[DType.float32, w](0.0))


def _square_f32[
    w: SIMDLength
](v: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    return v * v


def _i32_to_f64_shifted[
    w: SIMDLength
](v: SIMD[DType.int32, w]) -> SIMD[DType.float64, w]:
    return v.cast[DType.float64]() * 0.5 + 1.25


@fieldwise_init
struct _UserAffineShiftF32(
    Copyable, Movable, SimdKernel, TrivialRegisterPassable
):
    """Custom user-defined `SimdKernel` testing trait default `|` composition.
    """

    comptime dtype: DType = DType.float32
    comptime out_dtype: DType = DType.float32

    var offset: Float32

    @inline(.always)
    def apply[
        width: SIMDLength
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        return v + self.offset


@inline(.always)
def _pin_stack[T: AnyType](mut val: T):
    """Compiler barrier preventing Mojo ASAP `lifetime.end` / `__deinit__`
    before untracked-pointer uses complete."""
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](Pointer(to=val).unsafe_bitcast[NoneType]())


def _make_standalone_ctx(
    mut hb: Atomic[UInt8], mut steal: Atomic[UInt]
) -> ComputeCtx:
    return ComputeCtx(
        Pointer(to=hb).unsafe_origin_cast[MutUntrackedOrigin](),
        Pointer(to=steal).unsafe_origin_cast[MutUntrackedOrigin](),
    )


def _ref_deep_chain_f32_to_f64(x: Float32) -> Float64:
    # Matches: ScaleSimd(2.5) | BiasSimd(-3.0) | ClampSimd(-5.0, 20.0)
    #        | SimdFn[_square_f32]() | CastSimd[F32, F64]()
    var y = x * Float32(2.5) + Float32(-3.0)
    if y < Float32(-5.0):
        y = Float32(-5.0)
    if y > Float32(20.0):
        y = Float32(20.0)
    y = y * y
    return Float64(y)


# ===-----------------------------------------------------------------------===#
# 1. Built-in Single Kernels & Custom Kernel Composition
# ===-----------------------------------------------------------------------===#


def test_single_builtin_kernels() raises:
    assert_true(simd_kernel_width[ScaleSimd[DType.float32]]() >= 1)
    assert_true(
        simd_kernel_width[CastSimd[DType.float32, DType.float64]]() >= 1
    )
    assert_true(simd_kernel_width[CastSimd[DType.uint8, DType.float64]]() >= 1)

    var inp: List[Float32] = [-4.0, -1.5, 0.0, 1.25, 3.5, 10.0, 15.75]
    var n = len(inp)

    # ScaleSimd (explicit dtype and inferred dtype)
    var scaled = par_span(ScaleSimd[DType.float32](3.0))(inp)
    var scaled_inf = par_span(ScaleSimd(Float32(3.0)))(inp)
    for i in range(n):
        _assert_close_f32(scaled[i], inp[i] * Float32(3.0))
        _assert_close_f32(scaled_inf[i], inp[i] * Float32(3.0))

    # BiasSimd
    var biased = par_span(BiasSimd[DType.float32](-2.5))(inp)
    for i in range(n):
        _assert_close_f32(biased[i], inp[i] - Float32(2.5))

    # LinearSimd (Float32 FMA + Float64 true-FMA precision + Int32 exact)
    var lin = par_span(LinearSimd[DType.float32](2.0, -1.5))(inp)
    for i in range(n):
        _assert_close_f32(lin[i], inp[i] * Float32(2.0) - Float32(1.5))

    # True IEEE-754 FMA check: (1 + 2^-52) * (1 - 2^-52) - 1.0 == -2^-104
    # Separate mul+add rounds intermediate to 1.0 and yields 0.0; FMA preserves -2^-104.
    var eps = Float64(1.0) / Float64(1 << 52)
    var fma_in: List[Float64] = [
        Float64(1.0) + eps,
        Float64(1.0) + eps,
        Float64(1.0) + eps,
        Float64(1.0) + eps,
        Float64(1.0) + eps,
    ]
    var fma_out = par_span(
        LinearSimd[DType.float64](Float64(1.0) - eps, Float64(-1.0))
    ).apply(fma_in)
    var expected_fma = -(eps * eps)
    assert_true(expected_fma < Float64(0.0), "expected_fma must be non-zero")
    for i in range(len(fma_in)):
        assert_equal(fma_out[i], expected_fma)

    var inp_i32: List[Int32] = [-10, -1, 0, 1, 7, 42, 1000]
    var lin_i32 = par_span(LinearSimd[DType.int32](3, -5))(inp_i32)
    for i in range(len(inp_i32)):
        assert_equal(lin_i32[i], inp_i32[i] * Int32(3) - Int32(5))

    # Explicit apply_disjoint, apply_disjoint_inplace, and List apply_inplace checks
    var dis_out = List[Float64](length=n, fill=0.0)
    par_span(CastSimd[DType.float32, DType.float64]()).apply_disjoint(
        Span(inp), DisjointSpan(MutSpan(dis_out))
    )
    for i in range(n):
        _assert_close_f64(dis_out[i], Float64(inp[i]))

    var dis_ip = inp.copy()
    par_span(ScaleSimd[DType.float32](2.0)).apply_disjoint_inplace(
        DisjointSpan(MutSpan(dis_ip))
    )
    var list_ip_inline = inp.copy()
    par_span(ScaleSimd[DType.float32](2.0)).apply_inplace(list_ip_inline)
    for i in range(n):
        _assert_close_f32(dis_ip[i], inp[i] * Float32(2.0))
        _assert_close_f32(list_ip_inline[i], inp[i] * Float32(2.0))

    # ClampSimd (Float32 & Int32)
    var clamped = par_span(ClampSimd[DType.float32](-1.0, 5.0))(inp)
    for i in range(n):
        var exp = inp[i]
        if exp < Float32(-1.0):
            exp = Float32(-1.0)
        if exp > Float32(5.0):
            exp = Float32(5.0)
        _assert_close_f32(clamped[i], exp)

    var clamped_i32 = par_span(ClampSimd[DType.int32](0, 50))(inp_i32)
    for i in range(len(inp_i32)):
        var exp = inp_i32[i]
        if exp < Int32(0):
            exp = Int32(0)
        if exp > Int32(50):
            exp = Int32(50)
        assert_equal(clamped_i32[i], exp)

    # CastSimd: Float32 -> Float64, Float64 -> Float32, Int32 -> Float32, UInt8 -> Float64
    var f64_out = par_span(CastSimd[DType.float32, DType.float64]())(inp)
    for i in range(n):
        _assert_close_f64(f64_out[i], Float64(inp[i]))

    var f32_roundtrip = par_span(CastSimd[DType.float64, DType.float32]())(
        f64_out
    )
    for i in range(n):
        _assert_close_f32(f32_roundtrip[i], inp[i])

    var i32_to_f32 = par_span(CastSimd[DType.int32, DType.float32]())(inp_i32)
    for i in range(len(inp_i32)):
        _assert_close_f32(i32_to_f32[i], Float32(inp_i32[i]))

    var bytes_in: List[UInt8] = [0, 1, 17, 127, 128, 255]
    var bytes_f64 = par_span(CastSimd[DType.uint8, DType.float64]())(bytes_in)
    for i in range(len(bytes_in)):
        _assert_close_f64(bytes_f64[i], Float64(bytes_in[i]))

    # SimdFn (same dtype and cross-dtype)
    var relu_out = par_span(SimdFn[_relu_f32]())(inp)
    for i in range(n):
        var exp = inp[i] if inp[i] > Float32(0.0) else Float32(0.0)
        _assert_close_f32(relu_out[i], exp)

    var cross_fn_out = par_span(SimdFn[_i32_to_f64_shifted]())(inp_i32)
    for i in range(len(inp_i32)):
        _assert_close_f64(cross_fn_out[i], Float64(inp_i32[i]) * 0.5 + 1.25)

    # Custom user SimdKernel + default `|` operator + `fused_simd` + `ParSpanStage | ParSpanStage`
    var custom_k = _UserAffineShiftF32(10.0) | ScaleSimd[DType.float32](0.5)
    var custom_out = par_span(custom_k)(inp)
    var fused_helper = fused_simd(
        _UserAffineShiftF32(10.0), ScaleSimd[DType.float32](0.5)
    )
    var fused_helper_out = par_span(fused_helper)(inp)
    var fused_stage = par_span(
        _UserAffineShiftF32(10.0), tile_size=64
    ) | par_span(ScaleSimd[DType.float32](0.5), tile_size=32)
    assert_equal(fused_stage.tile_size, 32)
    var fused_stage_out = fused_stage(inp)
    for i in range(n):
        var exp = (inp[i] + Float32(10.0)) * Float32(0.5)
        _assert_close_f32(custom_out[i], exp)
        _assert_close_f32(fused_helper_out[i], exp)
        _assert_close_f32(fused_stage_out[i], exp)


# ===-----------------------------------------------------------------------===#
# 2. Deep Fused Chains & Multi-DType Transitions
# ===-----------------------------------------------------------------------===#


def test_deep_fused_chains() raises:
    # 5-stage chain: ScaleSimd | BiasSimd | ClampSimd | SimdFn | CastSimd
    var deep_k = (
        ScaleSimd[DType.float32](2.5)
        | BiasSimd[DType.float32](-3.0)
        | ClampSimd[DType.float32](-5.0, 20.0)
        | SimdFn[_square_f32]()
        | CastSimd[DType.float32, DType.float64]()
    )
    # 6-stage chain continuing in Float64 after CastSimd!
    var six_k = deep_k | LinearSimd[DType.float64](0.25, 7.5)

    var n = 257
    var inp = List[Float32](capacity=n)
    for i in range(n):
        inp.append(Float32(i - 100) * Float32(0.15))

    var out5 = par_span(deep_k, tile_size=64)(inp)
    var out6 = par_span(six_k, tile_size=64)(inp)
    for i in range(n):
        var exp5 = _ref_deep_chain_f32_to_f64(inp[i])
        _assert_close_f64(out5[i], exp5, tol=Float64(1e-4))
        _assert_close_f64(out6[i], exp5 * 0.25 + 7.5, tol=Float64(1e-4))

    # Double dtype transition: Int32 -> Float32 -> Float64
    var double_cast_k = (
        CastSimd[DType.int32, DType.float32]()
        | LinearSimd[DType.float32](1.5, -2.0)
        | ClampSimd[DType.float32](-10.0, 10.0)
        | CastSimd[DType.float32, DType.float64]()
        | BiasSimd[DType.float64](100.0)
    )
    var i_in = List[Int32](capacity=131)
    for i in range(131):
        i_in.append(Int32(i - 65))
    var d_out = par_span(double_cast_k, tile_size=32)(i_in)
    for i in range(131):
        var t = Float32(i_in[i]) * Float32(1.5) - Float32(2.0)
        if t < Float32(-10.0):
            t = Float32(-10.0)
        if t > Float32(10.0):
            t = Float32(10.0)
        _assert_close_f64(d_out[i], Float64(t) + 100.0, tol=Float64(1e-5))


# ===-----------------------------------------------------------------------===#
# 3. Odd / Tail / Tile-Straddling Lengths & Guard Bands (Unaligned Slices)
# ===-----------------------------------------------------------------------===#


def test_odd_lengths_and_guard_bands() raises:
    var lengths: List[Int] = [
        0,
        1,
        3,
        7,
        13,
        15,
        16,
        17,
        63,
        64,
        65,
        1023,
        65537,
    ]
    var deep_k = (
        ScaleSimd[DType.float32](2.5)
        | BiasSimd[DType.float32](-3.0)
        | ClampSimd[DType.float32](-5.0, 20.0)
        | SimdFn[_square_f32]()
        | CastSimd[DType.float32, DType.float64]()
    )
    var ip_k = (
        LinearSimd[DType.float32](1.75, -0.5)
        | ClampSimd[DType.float32](-100.0, 100.0)
        | SimdFn[_relu_f32]()
    )

    var stage_oop = par_span(deep_k, tile_size=256)
    var stage_ip = par_span(ip_k, tile_size=256)
    # Also test tile_size <= 0 falls back to DEFAULT_SIMD_TILE_SIZE
    var stage_default_tile = par_span(ip_k, tile_size=0)
    assert_equal(stage_default_tile.tile_size, DEFAULT_SIMD_TILE_SIZE)

    var pad = 3  # odd offset to also verify unaligned base pointers!
    var nan_f64 = Float64(0.0) / Float64(0.0)
    var nan_f32 = Float32(0.0) / Float32(0.0)

    var hb = Atomic[UInt8](0)
    var steal = Atomic[UInt](0)
    var ctx = _make_standalone_ctx(hb, steal)

    for length in lengths:
        var n = length
        var inp = List[Float32](capacity=n + 2 * pad)
        var out_buf = List[Float64](capacity=n + 2 * pad)
        var ip_buf = List[Float32](capacity=n + 2 * pad)

        for _ in range(pad):
            inp.append(nan_f32)
            out_buf.append(nan_f64)
            ip_buf.append(nan_f32)
        for i in range(n):
            var v = Float32((i % 97) - 48) * Float32(0.25)
            inp.append(v)
            out_buf.append(Float64(-12345.0))
            ip_buf.append(v)
        for _ in range(pad):
            inp.append(nan_f32)
            out_buf.append(nan_f64)
            ip_buf.append(nan_f32)

        # Out-of-place over interior odd-offset slice via ComputeCtx
        var in_slice = Span(inp)[pad : pad + n]
        var out_slice = MutSpan(out_buf)[pad : pad + n]
        stage_oop.run_spans(ctx, in_slice, out_slice)

        # Verify guard bands untouched
        for g in range(pad):
            assert_true(isnan(out_buf[g]), "leading guard overwritten (oop)")
            assert_true(
                isnan(out_buf[pad + n + g]),
                "trailing guard overwritten (oop)",
            )
        for i in range(n):
            _assert_close_f64(
                out_buf[pad + i],
                _ref_deep_chain_f32_to_f64(inp[pad + i]),
                tol=Float64(1e-4),
            )

        # In-place over interior odd-offset slice via ComputeCtx
        var ip_slice = MutSpan(ip_buf)[pad : pad + n]
        stage_ip.run_inplace(ctx, ip_slice)
        for g in range(pad):
            assert_true(isnan(ip_buf[g]), "leading guard overwritten (ip)")
            assert_true(
                isnan(ip_buf[pad + n + g]),
                "trailing guard overwritten (ip)",
            )
        for i in range(n):
            var x = inp[pad + i]
            var y = x * Float32(1.75) - Float32(0.5)
            if y < Float32(-100.0):
                y = Float32(-100.0)
            if y > Float32(100.0):
                y = Float32(100.0)
            if y < Float32(0.0):
                y = Float32(0.0)
            _assert_close_f32(ip_buf[pad + i], y, tol=Float32(1e-5))

        # Also test List overload on empty & tiny lengths
        if n <= 65:
            var list_in = List[Float32](capacity=n)
            for i in range(n):
                list_in.append(inp[pad + i])
            var list_out = stage_oop.run(ctx, list_in)
            assert_equal(len(list_out), n)
            for i in range(n):
                _assert_close_f64(
                    list_out[i],
                    _ref_deep_chain_f32_to_f64(list_in[i]),
                    tol=Float64(1e-4),
                )
            stage_ip.run_inplace(ctx, list_in)
            for i in range(n):
                _assert_close_f32(
                    list_in[i], ip_buf[pad + i], tol=Float32(1e-5)
                )
    _pin_stack(hb)
    _pin_stack(steal)


# ===-----------------------------------------------------------------------===#
# 4. Multi-Shard Runtime Execution (DefaultProactor + SimProactor + Unstarted)
# ===-----------------------------------------------------------------------===#


def test_runtime_parallel_execution() raises:
    var deep_k = (
        ScaleSimd[DType.float32](2.5)
        | BiasSimd[DType.float32](-3.0)
        | ClampSimd[DType.float32](-5.0, 20.0)
        | SimdFn[_square_f32]()
        | CastSimd[DType.float32, DType.float64]()
    )
    var ip_k = (
        ScaleSimd[DType.float32](2.0)
        | BiasSimd[DType.float32](1.5)
        | ClampSimd[DType.float32](-50.0, 50.0)
    )

    var n = 65537
    var inp = List[Float32](capacity=n)
    var out = List[Float64](capacity=n)
    var ip_data = List[Float32](capacity=n)
    for i in range(n):
        var v = Float32((i % 251) - 125) * Float32(0.1)
        inp.append(v)
        out.append(0.0)
        ip_data.append(v)

    # 4a. Started multi-shard DefaultProactor Runtime (real P-core Heartbeat pool!)
    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        # Multi-tile default tile size (65537 / 4096 = 17 tiles)
        var stage_oop = par_span(deep_k)
        stage_oop.run_spans(rt[], Span(inp), MutSpan(out))
        for i in range(n):
            _assert_close_f64(
                out[i], _ref_deep_chain_f32_to_f64(inp[i]), tol=Float64(1e-4)
            )

        # Direct DisjointSpan out-of-place on Runtime with smaller tiles
        var stage_small_tile = par_span(deep_k, tile_size=1024)
        for i in range(n):
            out[i] = -1.0
        stage_small_tile.run_disjoint(
            rt[], Span(inp), DisjointSpan(MutSpan(out))
        )
        for i in range(n):
            _assert_close_f64(
                out[i], _ref_deep_chain_f32_to_f64(inp[i]), tol=Float64(1e-4)
            )

        # In-place MutSpan on Runtime
        var stage_ip = par_span(ip_k, tile_size=2048)
        stage_ip.run_inplace(rt[], MutSpan(ip_data))
        for i in range(n):
            var exp = inp[i] * Float32(2.0) + Float32(1.5)
            if exp < Float32(-50.0):
                exp = Float32(-50.0)
            if exp > Float32(50.0):
                exp = Float32(50.0)
            _assert_close_f32(ip_data[i], exp, tol=Float32(1e-5))

        # List out-of-place & in-place overloads on Runtime
        var out_list = stage_oop.run(rt[], inp)
        assert_equal(len(out_list), n)
        for i in range(n):
            _assert_close_f64(
                out_list[i],
                _ref_deep_chain_f32_to_f64(inp[i]),
                tol=Float64(1e-4),
            )

        var list_ip = inp.copy()
        stage_ip.run_inplace(rt[], list_ip)
        for i in range(n):
            _assert_close_f32(list_ip[i], ip_data[i], tol=Float32(1e-5))

        # Inside rt[].compute(...) using ComputeCtx directly
        var out_ds = DisjointSpan(MutSpan(out))
        var in_span = Span(inp)

        def _inside_compute(
            mut ctx: ComputeCtx,
        ) {imm stage_oop, imm in_span, imm out_ds}:
            stage_oop.run_disjoint(ctx, in_span, out_ds)

        for i in range(n):
            out[i] = -2.0
        rt[].compute(_inside_compute)
        for i in range(n):
            _assert_close_f64(
                out[i], _ref_deep_chain_f32_to_f64(inp[i]), tol=Float64(1e-4)
            )

    # 4b. Unstarted Runtime + SimProactor Runtime generic parameter compatibility
    var sim_rt = Runtime[SimProactor](RuntimeConfig(num_p_shards=2))
    var small_in: List[Float32] = [-2.0, 0.0, 3.0, 5.0, 7.0]
    var sim_out = par_span(deep_k, tile_size=2).run(sim_rt, small_in)
    for i in range(len(small_in)):
        _assert_close_f64(
            sim_out[i],
            _ref_deep_chain_f32_to_f64(small_in[i]),
            tol=Float64(1e-4),
        )


# ===-----------------------------------------------------------------------===#
# 5. Zero-Allocation Verification (`alloc_spy == 0` on ALL Span Paths)
# ===-----------------------------------------------------------------------===#


def test_zero_alloc_span_paths() raises:
    var dl = OwnedDLHandle()
    var spy_active = dl.check_symbol(
        "perno_alloc_spy_count"
    ) and dl.check_symbol("perno_alloc_spy_reset")

    var n = 65537
    var inp = List[Float32](capacity=n)
    var out = List[Float64](capacity=n)
    var ip_buf = List[Float32](capacity=n)
    for i in range(n):
        var v = Float32((i % 127) - 63) * Float32(0.125)
        inp.append(v)
        out.append(0.0)
        ip_buf.append(v)

    var deep_k = (
        ScaleSimd[DType.float32](2.5)
        | BiasSimd[DType.float32](-3.0)
        | ClampSimd[DType.float32](-5.0, 20.0)
        | SimdFn[_square_f32]()
        | CastSimd[DType.float32, DType.float64]()
    )
    var ip_k = LinearSimd[DType.float32](1.0, 0.5) | ClampSimd[DType.float32](
        -1000.0, 1000.0
    )

    var stage_oop = par_span(deep_k, tile_size=4096)
    var stage_ip = par_span(ip_k, tile_size=4096)

    var hb = Atomic[UInt8](0)
    var steal = Atomic[UInt](0)
    var ctx = _make_standalone_ctx(hb, steal)

    # Start Runtime BEFORE resetting alloc_spy so thread/shard setup isn't counted
    with Runtime(RuntimeConfig(num_p_shards=4, num_e_workers=0)) as rt:
        assert_true(rt[].is_ready())
        # Wait for all P-shard threads (including `_WorkerSigAltStack` startup)
        # and the HeartbeatMonitor pthread to finish first-touch initialization
        # before arming process-wide `alloc_spy`.
        var startup_spins = 0
        while (
            rt[].liveness_report(Duration.secs(10)).min_tick_seq < UInt64(1)
            or rt[]._hb_monitor[].loop_wakeups() < UInt64(1)
        ) and startup_spins < 2000:
            sleep(0.0005)
            startup_spins += 1
        assert_true(
            rt[].liveness_report(Duration.secs(10)).min_tick_seq >= UInt64(1),
            "Runtime P-shards did not finish startup before alloc_spy check",
        )

        # Warm up 1 run before resetting spy
        stage_oop.run_spans(rt[], Span(inp), MutSpan(out))

        var idle_spins = 0
        while rt[].global_idle_workers() < 4 and idle_spins < 1000:
            sleep(0.0005)
            idle_spins += 1

        # Confirm alloc_spy genuinely intercepts heap allocations when active
        if spy_active:
            var reset_fn = dl.get_function[NoneType]("perno_alloc_spy_reset")
            var count_fn = dl.get_function[UInt64]("perno_alloc_spy_count")
            reset_fn()
            var spy_probe = List[Float32](capacity=32)
            spy_probe.append(Float32(1.0))
            keep(spy_probe.unsafe_ptr())
            assert_true(
                count_fn() > UInt64(0),
                "alloc_spy failed to intercept List allocation",
            )
            _ = spy_probe^
            # Confirm background OS thread startup allocations have quiesced
            for _ in range(20):
                reset_fn()
                sleep(0.001)
                if count_fn() == UInt64(0):
                    break
            reset_fn()

        # 5a. Inline zero-copy spans (out-of-place + in-place + odd slice)
        stage_oop.apply_spans(Span(inp), MutSpan(out))
        stage_ip.apply_inplace(MutSpan(ip_buf))
        stage_oop.apply_spans(Span(inp)[0:17], MutSpan(out)[0:17])
        stage_ip.apply_inplace(MutSpan(ip_buf)[1:1024])

        # 5b. Direct ComputeCtx zero-copy spans (out-of-place + in-place + DisjointSpan)
        stage_oop.run_spans(ctx, Span(inp), MutSpan(out))
        stage_ip.run_inplace(ctx, MutSpan(ip_buf))
        stage_oop.run_disjoint(ctx, Span(inp), DisjointSpan(MutSpan(out)))
        stage_ip.run_disjoint_inplace(ctx, DisjointSpan(MutSpan(ip_buf)))
        _pin_stack(hb)
        _pin_stack(steal)

        # 5c. Live started multi-shard Runtime zero-copy spans
        stage_oop.run_spans(rt[], Span(inp), MutSpan(out))
        stage_ip.run_inplace(rt[], MutSpan(ip_buf))
        stage_oop.run_disjoint(rt[], Span(inp), DisjointSpan(MutSpan(out)))
        stage_ip.run_disjoint_inplace(rt[], DisjointSpan(MutSpan(ip_buf)))

        if spy_active:
            var allocs = dl.get_function[UInt64]("perno_alloc_spy_count")()
            if allocs != UInt64(0) and dl.check_symbol(
                "perno_alloc_spy_dump_recent"
            ):
                dl.get_function[NoneType]("perno_alloc_spy_dump_recent")()
            assert_equal(
                allocs,
                UInt64(0),
                String(
                    t"perno.simd zero-copy span paths allocated {allocs} times!"
                ),
            )

    # Sanity-check results weren't optimized away
    _assert_close_f64(
        out[0], _ref_deep_chain_f32_to_f64(inp[0]), tol=Float64(1e-4)
    )
    _assert_close_f64(
        out[n - 1], _ref_deep_chain_f32_to_f64(inp[n - 1]), tol=Float64(1e-4)
    )
    assert_true(ip_buf[0] != inp[0])


def _bin_weighted_sum[
    w: SIMDLength
](a: SIMD[DType.float32, w], b: SIMD[DType.float32, w]) -> SIMD[
    DType.float32, w
]:
    return a * Float32(0.75) + b * Float32(0.25)


def test_wave3_simd_fma_fluent_binary_reduce_scan_and_bytes_4_3_10_8_11_3_11_7() raises:
    """Wave 3 tests: `ScaleSimd | BiasSimd -> LinearSimd` FMA fusion (`10.8`),
    fluent chaining (`11.7`), `SIMDLength` width inference (`11.3`),
    `BinarySimdKernel` + `zip_with`/`axpy`, reductions (`sum`/`min`/`max`/`dot`),
    prefix scan, and SIMD byte scanners (`memchr`/`find_crlf`/`find_crlf_crlf`/`ascii_to_lower_inplace`, `4.3`).
    """
    # 1. ScaleSimd | BiasSimd fuses directly into LinearSimd (not FusedSimd!)
    var fused_fma = ScaleSimd[DType.float32](2.5) | BiasSimd[DType.float32](
        -3.0
    )
    comptime assert type_of(fused_fma) == LinearSimd[DType.float32]
    assert_equal(fused_fma.scale, Float32(2.5))
    assert_equal(fused_fma.bias, Float32(-3.0))

    # 2. Fluent chaining + SIMDLength automatic width inference on `.apply(v)`
    var fluent_k = (
        ScaleSimd[DType.float32](2.5)
        .bias(-3.0)
        .clamp(-5.0, 20.0)
        .cast[DType.float64]()
    )
    var v4 = SIMD[DType.float32, 4](-4.0, 0.0, 4.0, 20.0)
    var res4 = fluent_k.apply(v4)  # width=4 inferred via SIMDLength!
    _assert_close_f64(res4[0], -5.0)
    _assert_close_f64(res4[1], -3.0)
    _assert_close_f64(res4[2], 7.0)
    _assert_close_f64(res4[3], 20.0)

    # 3. BinarySimdKernel + zip_with + axpy (sequential & ComputeCtx parallel)
    var n = 1003
    var a = List[Float32](capacity=n)
    var b = List[Float32](capacity=n)
    var out = List[Float32](capacity=n)
    for i in range(n):
        a.append(Float32(i) * 0.5)
        b.append(Float32(n - i) * 0.25)
        out.append(0.0)

    axpy(Float32(2.0), Span(a), Span(b), MutSpan(out))
    for i in range(n):
        _assert_close_f32(out[i], Float32(2.0) * a[i] + b[i], tol=Float32(1e-3))

    var hb = Atomic[UInt8](0)
    var steal = Atomic[UInt](0)
    var ctx = _make_standalone_ctx(hb, steal)
    zip_with(AddSimd[DType.float32](), tile_size=128).run_spans(
        ctx, Span(a), Span(b), MutSpan(out)
    )
    _pin_stack(hb)
    _pin_stack(steal)
    for i in range(n):
        _assert_close_f32(out[i], a[i] + b[i], tol=Float32(1e-3))

    zip_with(BinarySimdFn[_bin_weighted_sum]()).apply_spans(
        Span(a), Span(b), MutSpan(out)
    )
    _assert_close_f32(
        out[17],
        a[17] * Float32(0.75) + b[17] * Float32(0.25),
        tol=Float32(1e-3),
    )

    # 4. Reductions (sum, min, max, dot) & prefix scan
    var ints = List[Int32](capacity=257)
    var expected_sum = Int32(0)
    for i in range(257):
        var val = Int32(i - 50)
        ints.append(val)
        expected_sum += val
    assert_equal(simd_sum(Span(ints)), expected_sum)
    assert_equal(simd_sum(ctx, Span(ints), tile_size=64), expected_sum)
    assert_equal(simd_min(Span(ints)), Int32(-50))
    assert_equal(simd_max(Span(ints)), Int32(206))

    var d1 = List[Float64](capacity=129)
    var d2 = List[Float64](capacity=129)
    var expected_dot = Float64(0.0)
    for i in range(129):
        var x = Float64(i + 1) * 0.5
        var y = Float64(130 - i) * 0.25
        d1.append(x)
        d2.append(y)
        expected_dot += x * y
    _assert_close_f64(
        simd_dot(Span(d1), Span(d2)), expected_dot, tol=Float64(1e-8)
    )
    _assert_close_f64(
        simd_dot(ctx, Span(d1), Span(d2), tile_size=32),
        expected_dot,
        tol=Float64(1e-8),
    )

    var p_out = List[Int32](length=257, fill=0)
    simd_prefix_sum(Span(ints), MutSpan(p_out))
    var run_s = Int32(0)
    for i in range(257):
        run_s += ints[i]
        assert_equal(p_out[i], run_s)
    var p_ip = ints.copy()
    simd_prefix_sum_inplace(MutSpan(p_ip))
    assert_equal(p_ip[256], expected_sum)

    # 5. SIMD byte scanners (memchr, find_crlf, find_crlf_crlf, ascii_to_lower_inplace)
    var req = String(
        "GET /index.html HTTP/1.1\r\nHost: Example.COM\r\nUser-Agent:"
        " Perno/1.0\r\n\r\nBODY"
    )
    var req_bytes = req.as_bytes()
    assert_equal(memchr(req_bytes, UInt8(ord("/"))), 4)
    assert_equal(memchr(req_bytes, UInt8(ord("Z"))), -1)
    assert_equal(find_crlf(req_bytes), 24)
    assert_equal(find_crlf_crlf(req_bytes), 66)
    assert_equal(find_crlf_crlf(String("no header end\r\n").as_bytes()), -1)

    var mixed = List[UInt8]()
    var mixed_s = String("Content-Type: Application/JSON; X-Test-123! ABCxyz")
    for b_val in mixed_s.as_bytes():
        mixed.append(b_val)
    ascii_to_lower_inplace(MutSpan(mixed))
    var expected_lower = String(
        "content-type: application/json; x-test-123! abcxyz"
    )
    var exp_b = expected_lower.as_bytes()
    assert_equal(len(mixed), len(exp_b))
    for i in range(len(mixed)):
        assert_equal(mixed[i], exp_b[i])

    # 6. Zero heap allocations (`alloc_spy == 0`) across binary/reduce/scan/byte-scan!
    var dl = OwnedDLHandle()
    var spy_active = dl.check_symbol(
        "perno_alloc_spy_count"
    ) and dl.check_symbol("perno_alloc_spy_reset")
    if spy_active:
        dl.get_function[NoneType]("perno_alloc_spy_reset")()
        axpy(Float32(2.0), Span(a), Span(b), MutSpan(out))
        var s = simd_sum(Span(ints))
        var dt = simd_dot(Span(d1), Span(d2))
        simd_prefix_sum(Span(ints), MutSpan(p_out))
        var idx = find_crlf_crlf(req_bytes)
        ascii_to_lower_inplace(MutSpan(mixed))
        keep(s)
        keep(dt)
        keep(idx)
        var allocs = dl.get_function[UInt64]("perno_alloc_spy_count")()
        if allocs != UInt64(0) and dl.check_symbol(
            "perno_alloc_spy_dump_recent"
        ):
            dl.get_function[NoneType]("perno_alloc_spy_dump_recent")()
        assert_equal(
            allocs,
            UInt64(0),
            String(t"Wave 3 perno.simd ops allocated {allocs} times!"),
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
