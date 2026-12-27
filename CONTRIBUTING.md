# Contributing to Perno

Thank you for your interest in contributing to **Perno**. This guide covers the local development setup, full test/sanitizer/benchmark matrix, packaging verification, and engineering invariants enforced in CI.

---

## 1. Prerequisites

- **[Pixi](https://pixi.sh/)** (manages the pinned `mojo == 1.3.0` toolchain from `https://prefix.dev/max` and `https://prefix.dev/conda-forge`)
- **`clang`** (used to compile `tests/support/alloc_spy.c` and the `.s` fiber ASM oracle)
- Supported host platforms: **macOS Apple Silicon (`osx-arm64`, macOS 15+)**, **Linux `x86_64` (`linux-64`, kernel 5.15+)**, or **Linux `ARM64` (`linux-aarch64`, kernel 5.15+)**

Install the development environment once from the repository root:

```bash
pixi install
```

---

## 2. Core Engineering Invariants

All pull requests must preserve Perno's strict CI gates:

1. **Zero compiler warnings**: Every package, doc snippet, example, and consumer test builds with `--Werror`.
2. **Zero hot-path heap allocations (`alloc_spy == 0`)**: Hot-path test suites and benchmarks run with `PERNO_REQUIRE_ALLOC_SPY=1` interposing `malloc`/`free`.
3. **Zero ambient TLS (`LD-5`) & zero MAX/Python in core `perno/` (`LD-6`)**: Enforced by `pixi run bench-footprint` (scans `perno/` for `thread_local`, `pthread_key_create`, `import max`, and `std.python`).
4. **Tier-1 prelude allowlist (`<= 55` symbols)**: Enforced by `pixi run test-prelude`; low-level systems APIs belong in `perno.spi` (see [`docs/compatibility.md`](docs/compatibility.md)).
5. **Formatting**: Run `pixi run format` before submitting (`git diff --exit-code` after formatting is checked in CI).
6. **Doc & example compilation parity**: Every fenced `mojo` block in `README.md`, `docs/*.md`, and `perno_compute/README.md` (unless tagged `<!-- doc-test: fragment -->` or `<!-- doc-test: compile-fail -->`) and every `examples/*.mojo` file must compile cleanly under `pixi run test-docs`.

---

## 3. Running Tests & Verification Suites

### Quick Full Matrix

```bash
# Run core unit, integration, examples, DST, compile-fail, cross-compile, docs, prelude & .mojoc suites
pixi run test-all

# Format all Mojo sources
pixi run format
```

### Strict CI Suites (Fuzzer, Sanitizers, Conformance, Stress, Soak)

```bash
pixi run test-fuzz         # Seeded fuzzer (bench/bench_fuzz.mojo)
pixi run test-slab-stats   # -D PERNO_SLAB_STATS=1 verification
pixi run test-conformance  # Cross-proactor conformance
pixi run test-stress       # Cancellation & exhaustion stress (fd_delta == 0)
pixi run test-asan         # AddressSanitizer + UBSAN (12 suites + alloc_spy.c)
pixi run test-tsan         # ThreadSanitizer (9 suites, -D PERNO_SANITIZE_THREAD=1)
pixi run test-soak         # -O3 -D ASSERT=all RSS & FD leak soak
pixi run test-prelude      # Tier-1 prelude export count & leak gate (53/55)
pixi run test-linux-core   # Non-io_uring core suite (Linux)
```

### Individual Test Targets

All targets below are wired into `pixi run test` / `pixi run test-all`:

```bash
pixi run test-abi
pixi run test-mem
pixi run test-slab-hybrid
pixi run test-sync
pixi run test-core
pixi run test-core-algebra
pixi run test-bytes
pixi run test-service
pixi run test-wave1
pixi run test-v02
pixi run test-kqueue
pixi run test-linux-policy
pixi run test-sched
pixi run test-fiber
pixi run test-io
pixi run test-runtime-loop
pixi run test-iogroup-zero-alloc
pixi run test-dns-fs
pixi run test-uring-bundles
pixi run test-vectored-process
pixi run test-runtime-diagnostics
pixi run test-udp-batch
pixi run test-unix-scm
pixi run test-resilience
pixi run test-pipeline
pixi run test-simd
pixi run test-gpu
pixi run test-gpu-pipeline
pixi run test-challenger
pixi run test-challenger-runtime
pixi run test-challenger-io
pixi run test-regressions
pixi run test-quickstart
pixi run test-docs
pixi run test-examples
pixi run test-dst
pixi run test-compile-fail
pixi run test-cross
pixi run test-mojoc
pixi run test-mojoc-compute
pixi run test-pixi-build
```

### Optional `perno_gpu` + `perno_compute` Example

```bash
pixi run mojo run --Werror -I . -I perno_compute -I perno_gpu examples/ai_sse_gateway.mojo
```

---

## 4. Packaging & `.mojoc` Consumer Verification

```bash
# End-to-end external pixi-build-mojo consumer test (isolated /tmp project, zero -I flags)
pixi run test-pixi-build

# Precompile core `perno` and Option-A sibling packages (`perno_compute`, `perno_gpu`)
pixi run build-package          # -> package/perno.mojoc
pixi run build-compute-package  # -> package/perno_compute.mojoc
pixi run build-gpu-package      # -> package/perno_gpu.mojoc

# Run isolated user-perspective `.mojoc` consumer tests (`core`, `compute`, `gpu`)
pixi run test-mojoc

# Build local .conda packages via rattler-build (exact mojo-compiler pinning)
pixi exec rattler-build build -c https://prefix.dev/max -c https://prefix.dev/conda-forge --recipe conda.recipe/recipe.yaml
pixi exec rattler-build build -c https://prefix.dev/max -c https://prefix.dev/conda-forge --recipe perno_compute/conda.recipe/recipe.yaml
```

---

## 5. Benchmarks & Footprint

```bash
pixi run bench-l0          # Layer-0 pipelined HTTP/RESP loopback
pixi run bench-micro       # Core microbenchmarks (alloc_spy == 0)
pixi run bench-macro       # End-to-end TCP/HTTP/Heartbeat macrobenchmarks
pixi run bench-footprint   # .mojoc & -O3 binary footprint + LD-5/LD-6 audit
```

See [`docs/benchmarks.md`](docs/benchmarks.md) for methodology, Apple M1 reference numbers, and the `.s` fiber ASM oracle microbenchmark command.

---

## 6. CI Pipeline Overview

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs **9 strict push/PR jobs** plus **2 scheduled/dispatch jobs**:

- **Test (`macos-15`, `ubuntu-24.04`, `ubuntu-24.04-arm`)**: Full native `kqueue` (macOS) and live kernel `io_uring` (Linux `x86_64` & `ARM64`), `test-prelude`, `bench-footprint`, `test-compile-fail` (37/37), `test-cross`, `test-docs`, `test-mojoc`, `test-pixi-build`, and `mojo format` diff check.
- **Linux LD-3 Seccomp Fallback (`linux-ld3-seccomp`)**: Runs inside Docker `ubuntu:24.04` where default seccomp returns `EPERM` for `io_uring_setup`, verifying loud fail-fast without opt-in and live `EpollProactor` fallback with `PERNO_ALLOW_EPOLL_FALLBACK=1`.
- **Sanitizers (`macos-15`, `ubuntu-24.04`)**: `test-asan` (12 suites + `alloc_spy.c` UBSAN) and `test-tsan` (9 suites).
- **Package (`macos-15`, `ubuntu-24.04`, `ubuntu-24.04-arm`)**: 3-way `rattler-build` `.conda` archive build and smoke test.
- **Weekly / Dispatch**: `soak-o3` (`-O3 -D ASSERT=all` RSS/FD soak) and `tested-mojo-version` artifact publication.
