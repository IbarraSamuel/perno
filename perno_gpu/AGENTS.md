# AGENTS.md — `perno-gpu` *(Experimental / Deferred)*

Concise guide for AI coding agents working with `perno_gpu/`. See [`../AGENTS.md`](../AGENTS.md) for core `perno` conventions and CI invariants.

## Status & Isolation Rules

- `perno-gpu` is an **experimental, deferred last-layer extension** bridging Perno reactors to GPU host-DMA buffers, completion events, fused elementwise pipelines, and `DynamicBatcher`.
- **Strict `LD-6` isolation:** Core `perno/` MUST contain **zero** `max` and **zero** `std.python` imports (enforced by `pixi run bench-footprint`). Never move MAX or GPU dependencies into core `perno/`.
- **Licensing:** Integration code under `perno_gpu/` is Apache-2.0; optional use with Modular's MAX SDK remains subject to the MAX License.

```toml
[workspace]
channels = ["https://prefix.dev/max", "https://prefix.dev/mojo-forge", "https://prefix.dev/conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]

[dependencies]
mojo = "==1.3.0"
perno = ">=1.3.2,<1.4"
perno-gpu = ">=1.3.2,<1.4"
```

## Public Imports (`perno_gpu`)

- **Host-DMA & pinned pools (`perno_gpu.max_bridge`):** `MaxHostBuffer`, `MaxPinnedIoBuffer`, `PinnedBufPool`, `PinnedBufLease`, `HostToGpuGate`, `DeviceGraphGate`, `MaxHalEventPoller`, `MaxGpuEventPoller`, `MaxCudaHostCallbackBridge`, `MaxCompletionFlag`.
- **Reactor bridge (`perno_gpu.domain`):** `GpuCompletionBridge`, `PinnedIoBuffer`, `PinnedMemProvider`, `EventQueryProvider`, `PendingGpuSlot`.
- **Fused pipelines (`perno_gpu.pipeline`):** `GpuOpTable`, `FusedGpuStage`, `GpuPipelineExecutor`, `GpuPipelineSender`, `await_gpu_pipeline`, `gpu_*` ops, `PERNO_GPU_ENABLE_MAX_DEVICE`, `max_device_backend_enabled`.
- **Batching (`perno_gpu.batcher`):** `DynamicBatcher`, `BatchTicket`.

## Key Traps

- **Never block a reactor thread:** Do **not** call blocking `.synchronize()` on a shard/reactor thread. Use `GpuCompletionBridge` / `HostToGpuGate` / `MaxHalEventPoller` via `TickPollHook` + `DoorbellHandle`.
- **Linear `PinnedBufLease`:** Always consume/return `PinnedBufLease` explicitly; dropping it or using it after release is a compile error (see `tests/compile_fail/fail_drop_pinned_buf_lease.mojo` and `fail_pinned_buf_lease_uaf.mojo`).
- **Live device dispatch flag:** Real GPU dispatch is guarded behind `-D PERNO_GPU_ENABLE_MAX_DEVICE=1` and requires the Modular MAX SDK and compatible GPU drivers.
- **Worker teardown order:** Shut down `GpuPipelineExecutor` cleanly before dropping shared bridge/shard state.
- **Include flags from repo checkout:** Pass `-I . -I perno_compute -I perno_gpu` when running `examples/ai_sse_gateway.mojo`.

## Verification Commands (from repo root)

```bash
pixi run build-gpu-package     # Precompile perno.mojoc + perno_gpu.mojoc
pixi run test-gpu              # Host-DMA & reactor bridge tests
pixi run test-gpu-pipeline     # Fused GPU pipeline tests
pixi run test-mojoc-gpu        # Isolated .mojoc consumer check
pixi run mojo run --Werror -I . -I perno_compute -I perno_gpu examples/ai_sse_gateway.mojo
```

Reference: [`../docs/memory-packaging-and-gpu.md`](../docs/memory-packaging-and-gpu.md).
