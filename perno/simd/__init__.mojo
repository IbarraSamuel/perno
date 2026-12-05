"""Perno Option B Register-Fused SIMD Compute (`perno.simd`).

Opt-in submodule (zero dependency from core `perno/`) providing:
  - `SimdKernel` trait and `FusedSimd[K1, K2]` (`k1 | k2`) register-fused chains
  - Built-in kernels: `ScaleSimd`, `BiasSimd`, `LinearSimd`, `ClampSimd`,
    `CastSimd`, `SimdFn`
  - Cache-tiled `ParSpanStage` / `par_span` executing directly over Perno's
    `DisjointSpan[T]`, `ComputeCtx`, and `Runtime.parallel_for_chunks`
"""

from perno.simd.kernels import (
    BiasSimd,
    CastSimd,
    ClampSimd,
    FusedSimd,
    LinearSimd,
    ScaleSimd,
    SimdFn,
    SimdKernel,
    fused_simd,
    simd_kernel_width,
)
from perno.simd.par_span import (
    DEFAULT_SIMD_TILE_SIZE,
    ParSpanStage,
    par_span,
)
