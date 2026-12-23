"""Isolated `.mojoc` consumer test suite for Option-A `perno_gpu.mojoc` + `perno.mojoc`."""

from std.testing import TestSuite, assert_equal, assert_true

from perno.spi import CoreShard, SimProactor
from perno_gpu import (
    GpuBackendKind,
    GpuCompletionBridge,
    GpuPipelineExecutor,
    MaxGpuEventPoller,
    MaxHostBuffer,
    gpu_bias,
    gpu_scale,
)


def test_mojoc_gpu_host_dma_pipeline() raises:
    var stage = gpu_scale[DType.float32](2.0) | gpu_bias[DType.float32](1.0)
    var src = MaxHostBuffer[DType.float32](16)
    var dst = MaxHostBuffer[DType.float32](16)
    for i in range(16):
        src[i] = Float32(i)
    var shard = CoreShard[SimProactor]()
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())
    var exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_INLINE
    )
    var receipt = shard.block_on(exec.submit_sender(stage, src, dst, bridge))
    exec.shutdown()
    assert_equal(receipt.elem_count, 16)
    assert_equal(dst[5], Float32(11.0))
    assert_true(shard.proactor_ref().verify_zero_leaks())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
