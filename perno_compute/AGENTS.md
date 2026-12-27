# AGENTS.md — `perno-compute`

Concise guide for AI coding agents using or editing `perno_compute/`. See [`../AGENTS.md`](../AGENTS.md) for core `perno` conventions and CI invariants.

## Purpose & Packaging

`perno-compute` is the optional sibling package for single-entry Heartbeat compute DAG pipelines, compile-time DAG evaluation, static Mermaid/DOT introspection and zero-cost tracing, and register-fused numeric SIMD kernels. Portable byte scanners (`validate_utf8`, `memchr`, `find_crlf_crlf`, etc.) remain in core `perno.bytes`.

```toml
[workspace]
channels = ["https://prefix.dev/max", "https://prefix.dev/mojo-forge", "https://prefix.dev/conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]

[dependencies]
mojo = "==1.3.0"
perno = ">=1.3.2,<1.4"
perno-compute = ">=1.3.2,<1.4"
```

## Public Imports

- **`perno_compute.pipeline`** — `fn_stage`, `stage`, `owned_stage`, `spread`, `named`, `group`, `map_stage`, `reduce_stage`, `map_reduce_stage`, `try_stage`, `try_reduce_stage`, `try_map_reduce_stage`, `on_compute`, `rt_run`, `rt_try_run`, `F`, `ComptSpread`, `pipeline_sender`, `try_pipeline_sender`, `zip_stages`, `select`.
- **`perno_compute.introspect`** — `to_mermaid`, `to_dot`, `rt_run_traced`, `compt_rt_run_traced` (zero overhead when `IS_TRACING=False`).
- **`perno_compute.simd`** — `ScaleSimd`, `BiasSimd`, `LinearSimd`, `ClampSimd`, `CastSimd`, `AddSimd`, `SubSimd`, `MulSimd`, `MinSimd`, `MaxSimd`, `AxpySimd`, `FusedSimd`, `par_span`, `zip_with`, `filter_span`, `simd_sum`, `simd_dot`, `simd_l2_norm`, `simd_min`, `simd_max`, `simd_prefix_sum`, `simd_variance_welford`, `WelfordState`.

## Key Patterns & Traps

- **Single front-door rule:** Build the entire DAG with `|` (sequential) and `&` (parallel), then enter `rt[].compute(...)` or `dag.run(rt[], input)` **once** instead of submitting tiny nested compute calls.
- **Compile-time evaluation:** Encode static DAGs with `F[_fn]` and `ComptSpread[_fn]`, and evaluate with `ct_dag.comptime_run[value]`.
- **SIMD dtype matching:** Chaining incompatible dtypes inside `FusedSimd` or changing dtype during in-place execution is a compile error (see `tests/compile_fail/fail_fused_simd_dtype_mismatch.mojo` and `fail_fused_simd_run_inplace_dtype_change.mojo`). Place `CastSimd[src, dst]()` at the end of out-of-place `run_spans` pipelines.
- **Include flags when running from repo checkout:** Pass `-I . -I perno_compute`.
- **Doc tests:** `perno/tests/test_docs.mojo` compiles every untagged ` ```mojo ` block in `perno_compute/README.md` with `--Werror`. Do not break or remove its quickstart block.

## Verification Commands (from repo root)

```bash
pixi run build-compute-package   # -> package/perno_compute.mojoc
pixi run test-pipeline           # Compute DAG suite (alloc_spy == 0)
pixi run test-simd               # Register-fused SIMD suite (alloc_spy == 0)
pixi run test-mojoc-compute      # Isolated .mojoc consumer check
pixi run test-docs               # Includes perno_compute/README.md
```

Reference: [`../docs/compute-pipelines-and-simd.md`](../docs/compute-pipelines-and-simd.md) · Example: [`../examples/ergonomic_pipelines.mojo`](../examples/ergonomic_pipelines.mojo).
