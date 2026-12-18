# `perno-gpu` *(Experimental / Deferred — Requires Modular MAX)*

> **Status: Experimental & Deferred Last-Layer Extension**  
> Core [`perno`](../README.md) retains strictly **zero `max`** and **zero `std.python`** imports (`LD-6`). `perno_gpu/` is an optional, lower-priority sibling package that bridges Perno's thread-per-core reactors to GPU DMA buffers and fused elementwise pipelines without ever calling blocking `.synchronize()` on a reactor thread.

## What's Inside

- **Host-DMA & Linear Pinned Pools (`perno_gpu.max_bridge`)**: 4096 B DMA-aligned `MaxHostBuffer`, `MaxPinnedIoBuffer`, and linear `not Deinitable` `PinnedBufPool` / `PinnedBufLease`.
- **Non-Blocking Reactor Bridge (`perno_gpu.domain`, `perno_gpu.max_bridge`)**: Host→GPU `HostToGpuGate` / `DeviceGraphGate`, zero-alloc 64B-SBO `MaxHalEventPoller`, `MaxCudaHostCallbackBridge`, and `GpuCompletionBridge` integrated into `CoreShard` `TickPollHook` + `DoorbellHandle`.
- **Fused Pipelines & Batching (`perno_gpu.pipeline`, `perno_gpu.batcher`)**: `DevicePassable` `GpuOpTable`, algebraic `.optimize()` affine folding (`FusedGpuStage`), `ComposableSender` `GpuPipelineSender`, and zero-TLS cross-fiber `DynamicBatcher`.
- **Guarded MAX Device Hooks**: Live GPU device dispatch is gated behind `-D PERNO_GPU_ENABLE_MAX_DEVICE=1` and requires the Modular MAX SDK and compatible GPU hardware/drivers.

## Local Build & Test

From the repository root:

```bash
# Precompile perno.mojoc + perno_gpu.mojoc
pixi run build-gpu-package

# Run host-DMA, fused pipeline, and isolated .mojoc consumer tests
pixi run test-gpu
pixi run test-gpu-pipeline
pixi run test-mojoc-gpu

# Streaming SSE + DynamicBatcher + perno_gpu host-DMA example
pixi run mojo run --Werror -I . -I perno_compute -I perno_gpu examples/ai_sse_gateway.mojo
```

## Licensing & Documentation

- Perno's integration code under `perno_gpu/` is licensed under **Apache-2.0** ([`../LICENSE`](../LICENSE)). Optional use combined with Modular's **MAX SDK** (`max` package / GPU runtime) remains subject to the **MAX License** for Modular MAX components.
- For full architecture details, see [`../docs/memory-packaging-and-gpu.md`](../docs/memory-packaging-and-gpu.md), [`../docs/compatibility.md`](../docs/compatibility.md), and [`../README.md`](../README.md).
