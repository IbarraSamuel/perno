# `perno-compute`

Standalone Option-A sibling package providing **single-entry Heartbeat compute DAG pipelines**, **compile-time DAG evaluation**, **static Mermaid/DOT introspection & zero-cost tracing**, and **register-fused numeric SIMD kernels** on top of [`perno`](../README.md).

> **Zero-Leakage Packaging**: Keeping `perno-compute` as an opt-in sibling package keeps core `perno.mojoc` lean for network, TLS, HTTP, and web consumers while sharing Perno's lock-free Chase-Lev Heartbeat `Runtime` and `ComputePool`. Portable SIMD byte scanners (`validate_utf8`, `memchr`, `memrchr`, `find_crlf`, `find_crlf_crlf`, `find_subslice`, `ascii_to_lower`) remain in core `perno.bytes`.

---

## Installation

Add both `perno` and `perno-compute` to your `pixi.toml` using `pixi-build-mojo` (exact `mojo == 1.3.0` required for `.mojoc` IR compatibility — see [`docs/compatibility.md`](../docs/compatibility.md)):

```toml
[workspace]
name = "my-compute-app"
version = "0.2.0"
channels = ["https://conda.modular.com/max/", "conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]
preview = ["pixi-build"]

[dependencies]
mojo = "==1.3.0"
perno = { git = "https://github.com/IbarraSamuel/perno", tag = "v1.3.0" }
perno-compute = { git = "https://github.com/IbarraSamuel/perno", tag = "v1.3.0", subdirectory = "perno_compute" }
```

```bash
pixi install
pixi run mojo run --Werror main.mojo
```

---

## Quickstart

Compile-time + Heartbeat parallel DAG (`|` sequential, flat `&` parallel) alongside a 4-stage register-fused SIMD pipeline (single vector pass, `0` intermediate buffers, `alloc_spy == 0`):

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

---

## Modules

| Module | Capabilities | Highlights |
| :--- | :--- | :--- |
| **`perno_compute.pipeline`** | Single-entry Heartbeat DAGs (`\|`, flat `&`, `group` / `.grouped()`), `fn_stage`, `stage`, `spread`, `branch`, `map_stage`, `reduce_stage`, fallible `TryStage`/`TryReduce`/`TryMapReduce`, `on_compute`, `comptime_run` | Crosses `rt[].compute(...)` once per DAG; zero tracing/cancel overhead when off |
| **`perno_compute.introspect`** | `GraphStats`, `to_mermaid`, `to_dot`, lock-free `Tracing` (`rt_run_traced`, `format_trace`) | 100% DCE when `IS_TRACING=False` (live fiber/runtime metrics live in core `perno.introspect`) |
| **`perno_compute.simd`** | Register-fused unary/binary `SimdKernel` (hardware FMA `LinearSimd`), `ParSpanStage`/`ZipSpanStage`, `simd_sum`/`simd_dot`/`simd_l2_norm`/`simd_variance_welford`, `filter_span`, parallel `simd_prefix_sum` | Compiles multi-stage chains to one fused SIMD loop with `alloc_spy == 0` |

---

## Build, Test & Documentation

From the repository root:

```bash
pixi run build-compute-package     # -> package/perno_compute.mojoc
pixi run test-pipeline             # Compute DAG suite (alloc_spy == 0)
pixi run test-simd                 # Register-fused SIMD suite (alloc_spy == 0)
pixi run test-mojoc-compute        # Isolated .mojoc consumer verification
```

- **Parent runtime**: [`../README.md`](../README.md)
- **Full guide & ASM proofs**: [`../docs/compute-pipelines-and-simd.md`](../docs/compute-pipelines-and-simd.md)
- **Runnable showcase**: [`../examples/ergonomic_pipelines.mojo`](../examples/ergonomic_pipelines.mojo)
- **Compatibility & packaging**: [`../docs/compatibility.md`](../docs/compatibility.md)
