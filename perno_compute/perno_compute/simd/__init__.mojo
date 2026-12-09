"""Perno Option A Register-Fused SIMD Compute (`perno_compute.simd`).

Standalone sibling package submodule (zero dependency from core `perno/`) providing:
  - `SimdKernel` trait with `SIMDLength` inference, `FusedSimd[K1, K2]` (`k1 | k2`),
    hardware FMA fusion (`ScaleSimd | BiasSimd -> LinearSimd`), and fluent
    dtype-propagating chaining (`.scale/.bias/.linear/.clamp/.cast`)
  - Built-in unary kernels: `ScaleSimd`, `BiasSimd`, `LinearSimd`, `ClampSimd`,
    `CastSimd`, `SimdFn`
  - Binary multi-input kernels (`BinarySimdKernel`, `AddSimd`, `SubSimd`,
    `MulSimd`, `MinSimd`, `MaxSimd`, `AxpySimd`, `BinarySimdFn`) + `ZipSpanStage` / `zip_with` / `axpy`
  - Cache-tiled, 4x-unrolled `ParSpanStage` / `par_span` over `DisjointSpan`,
    `ComputeCtx`, and `Runtime`
  - Register-fused reductions (`simd_sum`, `simd_min`, `simd_max`, `simd_dot`,
    `simd_l2_norm`, `WelfordState`, `simd_welford_stats`, `simd_variance_welford`),
    prefix scan (`simd_prefix_sum`, `simd_prefix_sum_inplace`), SIMD-masked
    compaction (`filter_span`), and SIMD byte scanners (`memchr`, `find_crlf`,
    `find_crlf_crlf`, `ascii_to_lower_inplace`)
"""

from perno_compute.simd.kernels import (
    AddSimd,
    AxpySimd,
    BiasSimd,
    BinarySimdFn,
    BinarySimdKernel,
    CastSimd,
    ClampSimd,
    FusedSimd,
    LinearSimd,
    MaxSimd,
    MinSimd,
    MulSimd,
    ScaleSimd,
    SimdFn,
    SimdKernel,
    SubSimd,
    fused_simd,
    simd_binary_width,
    simd_kernel_width,
)
from perno_compute.simd.par_span import (
    DEFAULT_SIMD_TILE_SIZE,
    ParSpanStage,
    WelfordState,
    ZipSpanStage,
    ascii_to_lower_inplace,
    axpy,
    filter_span,
    find_crlf,
    find_crlf_crlf,
    memchr,
    par_span,
    simd_dot,
    simd_l2_norm,
    simd_max,
    simd_min,
    simd_prefix_sum,
    simd_prefix_sum_inplace,
    simd_sum,
    simd_variance_welford,
    simd_welford_stats,
    zip_with,
)
