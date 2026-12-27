# `perno-gpu` *(Experimental)*

**An optional bridge between [Perno](../README.md)'s async runtime and Modular MAX GPU workloads.**

> **Status: Experimental & Deferred** — Core `perno` has zero `max` or Python dependencies. `perno-gpu` lives here as an opt-in companion for future GPU-backed services and requires the Modular MAX SDK plus compatible hardware when enabling live device dispatch.

## What It Provides

- **Pinned host memory & buffer pools (`perno_gpu.max_bridge`)** — Aligned host buffers for DMA transfers and leak-checked pooled leases.
- **Non-blocking reactor integration (`perno_gpu.domain`, `perno_gpu.max_bridge`)** — Coordinates GPU completion events with Perno's event loop so reactor threads never block waiting on the device.
- **Fused GPU pipelines & dynamic batching (`perno_gpu.pipeline`, `perno_gpu.batcher`)** — Composable elementwise pipelines and cross-fiber request batching for inference-style workloads.
- **Opt-in live device dispatch** — Enable real GPU dispatch with `-D PERNO_GPU_ENABLE_MAX_DEVICE=1` when Modular MAX and supported drivers are installed.

## Installation

Install the experimental `perno-gpu` package from [Mojo Forge](https://prefix.dev/mojo-forge):

```toml
[workspace]
channels = ["https://prefix.dev/max", "https://prefix.dev/mojo-forge", "https://prefix.dev/conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]

[dependencies]
mojo = "==1.3.0"
perno = ">=1.3.2,<1.4"
perno-gpu = ">=1.3.2,<1.4"
```

```bash
pixi install
```

## Try It Locally

From the repository root:

```bash
pixi run test-gpu
pixi run test-gpu-pipeline
pixi run test-mojoc-gpu

# Run the streaming SSE + dynamic batcher example
pixi run mojo run --Werror -I . -I perno_compute -I perno_gpu examples/ai_sse_gateway.mojo
```

## Learn More

- [Memory, Packaging & GPU Guide](../docs/memory-packaging-and-gpu.md) — Architecture and integration details.
- [Agent Guide (`AGENTS.md`)](AGENTS.md) — Key constraints and commands for AI coding agents.
- [Parent Runtime (`perno`)](../README.md) · [Compatibility & Packaging](../docs/compatibility.md)
- **License:** `perno-gpu` integration code is [Apache-2.0](../LICENSE). Using it alongside Modular's MAX SDK remains subject to the MAX License.
