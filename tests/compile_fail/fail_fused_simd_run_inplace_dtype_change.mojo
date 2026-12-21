from perno.sched.runtime import Runtime, RuntimeConfig
from perno_compute.simd import CastSimd, par_span


def _run_inplace_with_dtype_changing_kernel():
    var stage = par_span(CastSimd[DType.float32, DType.float64]())
    var data = List[Float32](length=16, fill=Float32(1.0))
    var rt = Runtime(RuntimeConfig(num_p_shards=1))
    stage.run_inplace(rt, data)


def main():
    _run_inplace_with_dtype_changing_kernel()
