# `perno-compute`

**Parallel compute DAGs, compile-time evaluation, tracing, and fused SIMD kernels for [Perno](../README.md).**

`perno-compute` is an optional sibling package that builds on Perno's multi-core runtime. Keeping it separate keeps the core `perno` package slim for networking, TLS, HTTP, and web apps — while core byte scanners stay right inside `perno.bytes`.

## Installation

Add `perno` and `perno-compute` to your `pixi.toml`:

```toml
[workspace]
name = "my-compute-app"
version = "0.2.0"
channels = ["https://conda.modular.com/max/", "conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]
preview = ["pixi-build"]

[dependencies]
mojo = "==1.3.0"
perno = { git = "https://github.com/IbarraSamuel/perno", tag = "v1.3.2" }
perno-compute = { git = "https://github.com/IbarraSamuel/perno", tag = "v1.3.2", subdirectory = "perno_compute" }
```

```bash
pixi install
pixi run mojo run --Werror main.mojo
```

Requires exact `mojo == 1.3.0` on macOS Apple Silicon or Linux (`x86_64` / `arm64`); see [Compatibility & Packaging](../docs/compatibility.md).

## Quickstart

Build a parallel compute pipeline (`|` runs steps in sequence, `&` runs branches in parallel), evaluate the same shape at compile time, print a Mermaid diagram, and fuse four numeric transforms into a single SIMD pass:

```mojo
from std.collections import MutSpan

from perno import Runtime, RuntimeConfig
from perno_compute.introspect import rt_run_traced, to_mermaid
from perno_compute.pipeline import ComptSpread, F, fn_stage, named, spread
from perno_compute.simd import BiasSimd, CastSimd, ClampSimd, ScaleSimd, par_span


def _inc(x: Int) -> Int:
    return x + 1


def _dbl(x: Int) -> Int:
    return x * 2


def _sq(x: Int) -> Int:
    return x * x


def _sum2(a: Int, b: Int) -> Int:
    return a + b


def main() raises:
    # 1. Compile-time DAG evaluation: 4 -> 5 -> (10, 25) -> 35
    comptime ct_dag = F[_inc] | (F[_dbl] & F[_sq]) | ComptSpread[_sum2]
    comptime CT_VAL = ct_dag.comptime_run[4]
    comptime assert CT_VAL == 35

    var dag = (
        named["inc"](fn_stage(_inc))
        | (named["double"](fn_stage(_dbl)) & named["square"](fn_stage(_sq)))
        | named["sum"](spread(_sum2))
    )

    # 2. Register-fused SIMD pipeline (single vector pass, 0 temp buffers)
    var inp: List[Float32] = [-4.0, 0.0, 5.0, 12.0]
    var out = List[Float64](length=4, fill=0.0)
    var simd_stage = par_span(
        ScaleSimd[DType.float32](2.5)
        | BiasSimd[DType.float32](-3.0)
        | ClampSimd[DType.float32](-5.0, 20.0)
        | CastSimd[DType.float32, DType.float64]()
    )

    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:
        var traced = rt_run_traced(rt[], dag, 4)
        simd_stage.run_spans(rt[], Span(inp), MutSpan(out))
        print("comptime =", CT_VAL, "dag =", traced[0], "out[2] =", out[2])

    print(to_mermaid(dag))
```

## What's Inside

- **`perno_compute.pipeline`** — Composable sequential/parallel compute DAGs, map/reduce stages, fallible pipelines, and compile-time evaluation.
- **`perno_compute.introspect`** — Static graph stats, Mermaid/DOT diagram export, and opt-in execution tracing with zero overhead when disabled.
- **`perno_compute.simd`** — Register-fused numeric SIMD pipelines, reductions, filters, and parallel prefix sums without intermediate buffers.

## Verification

From the repository root:

```bash
pixi run test-pipeline
pixi run test-simd
pixi run test-mojoc-compute
```

## Learn More

- [Compute Pipelines & SIMD Guide](../docs/compute-pipelines-and-simd.md) — Full API details, diagrams, and assembly checks.
- [Runnable Showcase](../examples/ergonomic_pipelines.mojo) — Complete example covering DAGs, tracing, and fused SIMD.
- [Agent Guide (`AGENTS.md`)](AGENTS.md) — Quick reference for AI coding agents working with `perno-compute`.
- [Parent Runtime (`perno`)](../README.md) · [Compatibility & Packaging](../docs/compatibility.md) · [License](../LICENSE)
