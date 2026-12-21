from perno_compute.simd import BiasSimd, ScaleSimd


def _fused_simd_dtype_mismatch():
    var bad = ScaleSimd[DType.float32](2.0) | BiasSimd[DType.float64](1.0)
    _ = bad


def main():
    _fused_simd_dtype_mismatch()
