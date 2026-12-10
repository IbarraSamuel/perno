# `perno_compute`

Standalone Option-A sibling package providing single-entry Heartbeat compute DAG pipelines, compile-time DAG evaluation, static Mermaid/DOT introspection, zero-cost tracing, and register-fused numeric SIMD kernels on top of [`perno`](../README.md).

Extracting `perno_compute` as a separate sibling package keeps core `perno.mojoc` lean for network/TLS/HTTP/web consumers while sharing Perno's Chase-Lev Heartbeat `Runtime` and `ComputePool`. Portable SIMD byte scanners (`validate_utf8`, `memchr`, `memrchr`, `find_crlf`, `find_crlf_crlf`, `find_subslice`, `ascii_to_lower`, `ascii_to_lower_in_place`) remain in core `perno.bytes` (and `perno_compute.simd` re-exports compatible wrappers delegating directly to `perno.bytes`).

## Modules

- **`perno_compute.pipeline`**: Single-entry Heartbeat compute DAGs (`|` sequential, flat `&` parallel, `group(...)` / `.grouped()` nested), closure/function stages (`fn_stage`, `stage`, `spread`, `zip_stages`, `branch`, `map_stage`, `reduce_stage`, `map_reduce_stage`, `named[...]`), fallible/cancellable pipelines (`try_stage`, `as_try`, `rt_try_run`, `TryReduce`, `TryMapReduce`, `CancellableExecutor`), Layer-0 I/O-compute bridges (`on_compute`, `pipeline_sender`, `try_pipeline_sender`), and compile-time `comptime_run` (`F`, `ComptSpread`).
- **`perno_compute.introspect`**: Static DAG stats & diagrams (`GraphStats`, `graph_stats`, `to_mermaid`, `to_dot`) and zero-cost `Tracing` (`rt_run_traced`, `BranchTraceBuffer`, `PipelineTrace`, `IS_TRACING=False` 100% DCE). Live runtime fiber/metrics introspection (`dump_executor_fibers`, `RuntimeMetricsSnapshot`, `HdrLatencyHistogram`) lives in core `perno.introspect`.
- **`perno_compute.simd`**: Register-fused unary & binary `SimdKernel` (`ScaleSimd | BiasSimd -> LinearSimd` hardware FMA, `ClampSimd`, `CastSimd`, `AddSimd`..`AxpySimd`), cache-tiled `ParSpanStage` / `ZipSpanStage` over `DisjointSpan[T]` (`alloc_spy == 0`), fused reductions (`simd_sum`, `simd_min`, `simd_max`, `simd_dot`, `simd_l2_norm`, `simd_variance_welford`), stream compaction (`filter_span`), and parallel `simd_prefix_sum`.

## Build, Precompile & Test

From the repository root:

```bash
# Precompile `perno.mojoc` and `perno_compute.mojoc`
pixi run build-package          # -> package/perno.mojoc
pixi run build-compute-package  # -> package/perno_compute.mojoc

# Run compute DAG, SIMD, and isolated `.mojoc` consumer tests (`alloc_spy == 0`)
pixi run test-pipeline
pixi run test-simd
pixi run test-mojoc-compute

# Build standalone conda package via rattler-build
pixi exec rattler-build build \
  -c https://conda.modular.com/max-nightly -c conda-forge \
  --recipe perno_compute/conda.recipe/recipe.yaml
```

For full architecture details, ASM proofs, and runnable examples, see [`docs/compute-pipelines-and-simd.md`](../docs/compute-pipelines-and-simd.md) and [`examples/ergonomic_pipelines.mojo`](../examples/ergonomic_pipelines.mojo).
