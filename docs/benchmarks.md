# Perno Benchmarks & Performance Methodology

> **Related Guides:** [README](../README.md) · [Compatibility & Packaging](compatibility.md) · [Layer-0 P2300 & Linear Safety](layer0-p2300-and-linear-safety.md) · [Fibers, Resilience & DST](fibers-resilience-and-dst.md) · [Compute Pipelines & SIMD](compute-pipelines-and-simd.md) · [Architecture (`DESIGN.md`)](../DESIGN.md)

This document records Perno's verified microbenchmark, macrobenchmark, and binary/archive footprint results alongside the measurement methodology and exact reproduction commands.

---

## 1. Methodology & Zero-Allocation Verification

All timings below are **100% raw wall-clock 3-run medians** (`0` invalid out-of-order loop-overhead subtraction) measured sequentially on an idle **Apple Silicon M1 (`arm64-apple-darwin`)** with **Mojo `1.3.0 (421b1046)`** (`mojo build -O3`):

- **Zero hot-path heap allocations (`alloc_spy == 0`)**: Every timed benchmark executes with `PERNO_REQUIRE_ALLOC_SPY=1` and dynamic `malloc`/`calloc`/`realloc`/`free` interposition (`DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` on macOS, `LD_PRELOAD=/tmp/libperno_alloc_spy.so` on Linux) verifying **0** allocations across every timed region.
- **P-core pinning & warmup**: Benchmarks steer worker threads to performance cores (`QOS_CLASS_USER_INITIATED` on macOS, `sched_setaffinity` on Linux), run untimed warmup passes, and guard against dead-code elimination with `inlined_assembly` memory barriers.
- **Open-loop HDR latency & structured output**: `bench-l0`, `bench-micro`, and `bench-macro` report fixed-allocation `HdrHistogram` percentiles (`p50` / `p99` / `p99.9` / `p99.99`), open-loop coordinated-omission-free latency, RSS (`getrusage`), and structured JSON/CSV blocks.
- **Proactor selection**: `bench-l0`, `bench-micro`, and `bench-macro` accept `--proactor=<name>` to select a backend explicitly when testing across proactors.

---

## 2. Verified Performance Results (Apple M1 `-O3`, Mojo `1.3.0`, `alloc_spy == 0`)

| Metric | Perno (`-O3`, Med) | SOTA Reference (`clang++ -O3` / `rustc -O` / `zig`) | Notes |
| :--- | :---: | :---: | :--- |
| **L0 `OpState` Static / Dynamic (`LetValue+Then`)** | **`0.414 ns`** / **`2.359 ns`** | — | `128 B` `OpState`, beats `< 3.0 ns` L0 budget (`0.400` / `2.348 ns` best) |
| **`SlabAllocator[False]` Single / Burst64 (`free_class`)** | **`2.693 ns`** / **`1.535 ns`** | — | 2-hop `_hot_free[cls]`; `0` stat insns in `-O3` ASM (`2.692` / `1.529 ns` best) |
| **`TimingWheel` Sweep / Mixed `RandL0-3`** | **`4.151 ns`** / **`4.153 ns`** | — | Branchless 4-level wheel + O(1) `next_deadline_ns()` (`4.137` / `4.113 ns` best) |
| **`CoreShard` Local LIFO Push+Pop+Run** | **`2.088 ns`** | — | 128B cache-line isolated indirect-call floor (`2.076 ns` best) |
| **`RigtorpSpsc` 2T Stream (`B=16` / `B=64` P+P)** | **`381.9 M/s`** / **`1,064.6 M/s`** | `181–308 M/s` (C++20) / `196–312 M/s` (Rust, `B=16`) | `0` `bl _memcpy`, `0.939 ns/op` (`>1.06B/s`; `1,074.8 M/s` peak) |
| **`RigtorpSpsc` 2T Cross-Core RTT (P+P)** | **`119.1 ns`** (`117.9 ns` best) | `238.5–266.0 ns` (C++20) / `254.5–264.4 ns` (Rust) | `59.0–59.5 ns` 1-way cross-core latency |
| **`FiberContext` Switch (ARM64 naked `pop.inline_asm`)** | **`7.169 ns`** (`7.103 ns` best) | `8.07–8.10 ns` (C++20) / `7.96–7.97 ns` (Zig) | Naked ARM64 & RSB-safe x86_64 |
| **`FiberExecutor` Spawn+Run+Recycle (20K)** | **`24.665 ns/fiber`** (`24.654 ns` best) | — | Zero-RAS-drift direct entry + one-way restore, `0` allocs |
| **`Runtime.compute()` Short-Task RTT** | **`0.490 µs`** (`0.482 µs` best) | — | Clock-paced adaptive spin (`0.482–0.516 µs`), `0` allocs |
| **4-Core Tree-Sum (`16.7M`) / Quicksort (`262K`)** | **`539 QPS` (`4.24×`, `1.806 ms` med)** / **`240 QPS` (`3.28×`)** | `2.48 ms` / `4.85–5.09 ms` (C++20); `2.46–2.50 ms` / `4.24–5.11 ms` (Rust) | Lock-free Chase-Lev deque (`555 QPS` / `1.786 ms` peak Tree-Sum; `241 QPS` / `3.34×` peak Quicksort) |
| **HTTP/1.1 P16 2T (`32c`) / TCP Echo 64B FiberIo (`64c`)** | **`1,950,819 QPS`** (`3.231M` peak) / **`228,552 QPS`** (`296k` peak) | `1.31M–1.35M QPS` (C++20 `kevent64`, 32c) | `0` write arms, `168 B/conn`, `0` allocs (L0 1KB Echo `276.6k` med / `297.7k` peak) |
| **L0 Loopback HTTP / RESP P16 (`bench-l0`, 1c)** | **`783,721`** (`914k` peak) / **`870,908`** (`1.075M` peak) | — | UNIX 1T `452k–458k` / `472k–482k QPS` (`2.08–2.21 µs` p50), `0` allocs |
| **Linux `io_uring` `lookup_fixed_slot` / `BufRing`** | **`0.335–0.598 ns`** / **`1.297 ns`** | — | `0` `idiv`, `0` `debug_assert`, live Linux CI verified |

---

## 3. Binary & Precompiled Archive Footprint (`pixi run bench-footprint`)

CI enforces strict upper bounds on both the precompiled core archive and `-O3` binary size alongside zero `max`/`std.python` imports and zero ambient TLS (`thread_local` / `pthread_key_create`):

| Artifact | Measured (Apple M1, Mojo `1.3.0`) | CI Gate Limit |
| :--- | :---: | :---: |
| `package/perno.mojoc` | `4,722,563 B` (`4.50 MiB`) | `<= 8 MB` |
| `bench_micro` (`-O3` binary) | `553,440 B` (`~540 KiB`) | `<= 1.5 MB` |

---

## 4. Reproducing Benchmarks

All benchmark tasks build `alloc_spy`, compile at `-O3`, and enforce `PERNO_REQUIRE_ALLOC_SPY=1`:

```bash
# Layer-0 pipelined HTTP/1.1 & RESP loopback benchmarks
pixi run bench-l0

# Core microbenchmarks (L0 OpState, SlabAllocator, TimingWheel, RigtorpSpsc, FiberContext, Heartbeat)
pixi run bench-micro

# Macrobenchmarks (TCP Echo, HTTP/1.1 P16 2T, 90/10 skewed hot-core, 4-core Tree-Sum & Quicksort)
pixi run bench-macro

# Archive (.mojoc) & binary size footprint + zero-MAX / zero-TLS gate
pixi run bench-footprint
```

### Fiber `.s` DWARF CFI ASM Oracle Microbenchmark

To compare the default naked `pop.inline_asm` switch against the external `.s` DWARF CFI oracle (`-D PERNO_FIBER_USE_ASM_ORACLE=1`):

```bash
pixi run build-fiber-asm
pixi run build-alloc-spy
pixi run mojo build -O3 -I . -D PERNO_FIBER_USE_ASM_ORACLE=1 \
  -Xlinker /tmp/perno_fiber_switch.o bench/bench_micro.mojo -o /tmp/perno_bench_micro_asm
# macOS:
PERNO_REQUIRE_ALLOC_SPY=1 DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib /tmp/perno_bench_micro_asm
# Linux:
# PERNO_REQUIRE_ALLOC_SPY=1 LD_PRELOAD=/tmp/libperno_alloc_spy.so /tmp/perno_bench_micro_asm
```

For full per-phase optimization logs, SOTA comparison details, and disassembly proofs, see [`DESIGN.md`](../DESIGN.md).
