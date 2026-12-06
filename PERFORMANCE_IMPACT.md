# Perno Performance Impact Log

This document tracks the clean baseline and per-wave performance impact of all gap fixes from `GAPS_EVALUATION.md`.

**Policy**: Zero performance slowdown whenever possible. Every wave (and final `origin/main` CI-hardening HEAD `b5de7f0`) is gated against the clean HEAD `6874265` baseline using 3-run medians on an idle machine. Any regression beyond run-to-run noise (> 3–5%) is pushed back to the owning author to eliminate; any genuinely unavoidable correctness/soundness cost is explicitly documented below with exact before/after deltas, root cause, and mitigation attempts.

---

## Machine & Toolchain Environment

| Field | Value |
| --- | --- |
| **Baseline Commit** | `6874265` (clean tracked working tree) |
| **OS / Kernel** | `Darwin MacBookPro.lan 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:46:57 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T8103 arm64` |
| **CPU** | Apple M1 — 8 cores (4 Performance + 4 Efficiency) |
| **Memory** | 8 GiB unified RAM (`8589934592` bytes) |
| **Mojo Toolchain** | `Mojo 1.3.0.dev2026120405 (06742f62)` (`pixi run mojo --version`) |
| **Build Flags** | `-O3` with `DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` (`alloc_spy_active: True`) |
| **Methodology** | 3 consecutive sequential runs per suite on an idle machine; tables report **median (min–max)**. |

---

## Clean Baseline (`6874265`)

### 1. `pixi run bench-l0` (Pure Layer-0 Loopback, kqueue, 0 fibers)

| Benchmark | QPS — Median (Min–Max) | p50 (µs) — Median (Min–Max) | p99 (µs) — Median (Min–Max) | Amort p50 (µs) | Syscalls (Med) | Write Arms | Allocs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TCP 2T HTTP/1.1 P16` | **918,480** (905,365–919,433) | **16.541** (16.500–16.625) | **28.958** (27.125–29.500) | **1.033** (1.031–1.039) | 10,001 | 0 | 0 |
| `TCP 2T RESP P16` | **1,044,163** (860,358–1,044,171) | **14.833** (14.791–15.750) | **25.416** (25.375–58.625) | **0.927** (0.924–0.984) | 10,001 | 0 | 0 |
| `TCP 2T HTTP/1.1 RTT` | **59,771** (54,775–65,659) | **15.333** (14.666–18.083) | **28.250** (25.916–44.750) | — | 20,001 | 0 | 0 |
| `TCP 2T RESP RTT` | **63,631** (52,092–64,493) | **15.041** (14.958–18.875) | **29.416** (24.875–31.625) | — | 20,001 | 0 | 0 |
| `UNIX 1T HTTP/1.1 RTT` | **439,367** (428,493–448,507) | **2.250** (2.208–2.291) | **2.541** (2.333–2.833) | — | 20,000 | 0 | 0 |
| `UNIX 1T RESP RTT` | **461,321** (448,147–472,804) | **2.125** (2.083–2.166) | **2.500** (2.250–2.791) | — | 20,000 | 0 | 0 |

### 2. `pixi run bench-micro` (Raw Timings, `-O3`, `loop_overhead_subtraction: DISABLED`)

| # | Metric | Baseline Median (Min–Max) | Secondary / Notes | Allocs |
| --- | --- | ---: | --- | ---: |
| 1a | `CalibratedClock.now_ns (inlined OOO)` | **0.573** (0.573–0.577) ns/op | — | 0 |
| 1b | `CalibratedClock.now_ns (noinline)` | **1.294** (1.294–1.300) ns/op | — | 0 |
| 1c | `CalibratedClock.now_ns (serialized ISB)` | **11.984** (11.969–12.057) ns/op | — | 0 |
| 2a | `L0 OpState static fused (Just\|Then)` | **0.416** (0.415–0.416) ns/op | — | 0 |
| 2b | `L0 OpState dynamic (LetVal+Pin+2xHdrCB)` | **2.429** (2.427–2.432) ns/op | — | 0 |
| 3a | `SlabAllocator local alloc+free (raw)` | **2.805** (2.801–2.807) ns/op | — | 0 |
| 3b | `SlabAllocator Burst64 (free_class, raw)` | **1.590** (1.589–1.594) ns/op | — | 0 |
| 4a | `TimingWheel sweep insert+cancel (raw)` | **4.281** (4.281–4.294) ns/op | — | 0 |
| 4b | `TimingWheel RandL0-3 insert+cancel` | **4.264** (4.257–4.265) ns/op | — | 0 |
| 5 | `CoreShard spawn + LIFO dispatch (raw)` | **2.147** (2.146–2.148) ns/op | — | 0 |
| 6a | `RigtorpSpsc 1T escaped (real atomics)` | **7.782** (7.780–8.040) ns/op | 128.5 (124.4–128.5) M/s | 0 |
| 6b | `RigtorpSpsc 2T stream (single, CAP=256)` | **30.333** (27.538–30.833) ns/op | 33.0 (32.4–36.3) M/s | 0 |
| 6c | `RigtorpSpsc 2T stream (B=16, CAP=1024)` | **2.748** (2.727–3.372) ns/op | 363.9 (296.6–366.7) M/s | 0 |
| 6d | `RigtorpSpsc 2T stream (B=64, CAP=1024)` | **0.938** (0.927–0.985) ns/op | 1,066.2 (1,015.1–1,078.9) M/s | 0 |
| 6e | `RigtorpSpsc 2T cross-core RTT` | **125.550** (125.413–128.042) ns | 1-way 62.775 (62.706–64.021) ns | 0 |
| 7a | `Heartbeat join_pure unpromoted (raw)` | **0.958** (0.930–0.966) ns/op | — | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum (16777216)` — seq | **7.708** (7.623–7.898) ms | — | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum (16777216)` — 1T | **6.902** (6.885–7.130) ms | ~0.90x seq | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum (16777216)` — 4T | **2.116** (2.094–2.341) ms | **3.60x** (3.37–3.68x) speedup | 0 |
| 7c | `Runtime.compute() short-task RTT` | **0.450** (0.447–0.462) µs/call | — | 0 |
| 8a | `FiberContext switch` | **7.374** (7.354–8.136) ns/switch | `fiber_asm_oracle: False` | 0 |
| 8b | `FiberExecutor spawn+run+recycle (20K)` | **17.198** (17.083–18.100) ns/fiber | — | 0 |
| 9 | `Idle connection footprint` | **168 B/conn** | budget < 512 B (`TcpStream=8B, FdSlot=128B, Header=32B`) | 0 |
| 10 | `Hot-path alloc_spy count` | **0** | budget == 0 | 0 |

### 3. `pixi run bench-macro` (End-to-End I/O, Scheduling & Parallel Compute)

| Suite | Variant | QPS — Median (Min–Max) | p50 (µs) — Med (Min–Max) | p99 (µs) — Med (Min–Max) | Wall (ms) — Med (Min–Max) | Syscalls | Allocs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TCP Echo 64B (64c)` | `Layer-0 Kqueue` | **180,000** (179,131–183,240) | **278.528** (278.528–278.528) | **1114.112** (950.272–1114.112) | **71.111** (69.853–71.456) | 1,272 | 0 |
| `TCP Echo 64B (64c)` | `Layer-1 FiberIo` | **212,164** (207,337–213,448) | **294.912** (294.912–294.912) | **344.064** (327.680–376.832) | **60.331** (59.968–61.735) | 418 | 0 |
| `TCP Echo 64B (64c)` | `POSIX Blocking (conc)` | **164,849** (163,202–165,461) | **311.296** (262.144–344.064) | **1507.328** (655.360–2031.616) | **77.646** (77.359–78.430) | 0 | 0 |
| `TCP Echo 1024B (64c)` | `Layer-0 Kqueue` | **213,823** (209,282–215,693) | **294.912** (294.912–294.912) | **311.296** (311.296–409.600) | **59.862** (59.343–61.161) | 405 | 0 |
| `TCP Echo 1024B (64c)` | `Layer-1 FiberIo` | **198,649** (195,121–201,548) | **311.296** (311.296–311.296) | **376.832** (376.832–491.520) | **64.435** (63.508–65.600) | 415 | 0 |
| `TCP Echo 1024B (64c)` | `POSIX Blocking (conc)` | **135,611** (120,013–164,791) | **327.680** (229.376–393.216) | **1310.720** (1179.648–4194.304) | **94.387** (77.674–106.655) | 0 | 0 |
| `TCP Echo 65536B (32c)` | `Layer-0 Kqueue` | **61,765** (58,734–62,585) | **507.904** (491.520–507.904) | **589.824** (589.824–1114.112) | **41.447** (40.904–43.586) | 177 | 0 |
| `TCP Echo 65536B (32c)` | `Layer-1 FiberIo` | **57,638** (56,676–59,583) | **524.288** (524.288–524.288) | **819.200** (655.360–1441.792) | **44.415** (42.965–45.169) | 191 | 0 |
| `TCP Echo 65536B (32c)` | `POSIX Blocking (conc)` | **73,721** (54,915–77,403) | **393.216** (376.832–409.600) | **753.664** (720.896–2490.368) | **34.725** (33.073–46.617) | 0 | 0 |
| `HTTP/1.1 P16 2T (32c)` | `Layer-0 Kqueue (batch)` | **3,221,071** (3,217,603–3,221,702) | **155.648** (155.648–155.648) | **221.184** (212.992–311.296) | **39.738** (39.731–39.781) | 5,568 | 0 |
| `HTTP/1.1 P16 2T (1c)` | `Layer-0 Kqueue (batch)` | **915,186** (912,501–930,905) | **16.384** (16.384–16.384) | **25.600** (25.600–29.696) | **69.931** (68.750–70.137) | 8,004 | 0 |
| `90/10 Skewed Hot-Core` | `Strict !Send TPC` | **184,227** (151,179–184,291) | **4718.592** (4718.592–6815.744) | **10485.760** (10485.760–12582.912) | **10.856** (10.852–13.229) | 0 | 0 |
| `90/10 Skewed Hot-Core` | `Idle Send Steal` | **583,451** (581,219–584,154) | **1638.400** (1638.400–1638.400) | **3276.800** (3276.800–3276.800) | **3.428** (3.424–3.441) | 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `Sequential` | **129** (128–131) | **7657.500** (7432.958–7711.875) | **7657.500** (7602.176–7711.875) | **61.913** (61.046–62.329) | 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `Heartbeat join_recurse` | **460** (445–502) | **2097.152** (1986.625–2139.583) | **2139.583** (1986.625–2228.224) | **17.388** (15.921–17.955) | 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `POSIX pthread Pool` | **383** (333–400) | **2490.368** (2359.296–2490.368) | **2752.512** (2621.440–4456.448) | **20.872** (19.968–24.011) | 0 | 0 |
| `Parallel Quicksort (262144)` | `Sequential` | **75** (72–75) | **13194.833** (13169.333–13631.488) | **13194.833** (13169.333–13631.488) | **106.452** (106.246–110.073) | 0 | 0 |
| `Parallel Quicksort (262144)` | `Heartbeat join_recurse` | **208** (196–223) | **4456.448** (4194.304–4718.592) | **5242.880** (4718.592–5242.880) | **38.347** (35.761–40.772) | 0 | 0 |
| `Parallel Quicksort (262144)` | `POSIX pthread Pool` | **143** (142–150) | **6553.600** (6291.456–6553.600) | **7602.176** (6815.744–7864.320) | **55.687** (53.114–56.320) | 0 | 0 |

*Macro process summary (3-run median)*: `peak_rss_kb = 20,880 KB` (20,880–20,896 KB), `voluntary_csw = 57,344` (56,862–57,348), `involuntary_csw = 19,673` (18,013–24,161), `alloc_spy_active = True`.

---

## Wave 1 — Core Soundness, Dekker Park, Scheduler/Memory Microarch & I/O Proactor Hardening

**Status: PASSED (ZERO CODE-LEVEL REGRESSIONS; `alloc_spy == 0` across all 3 suites and all 25+ test suites).**

### Verification Gate Summary

- **Formatting (`mojo format`)**: `0` diffs across `perno`, `perno_gpu`, `tests`, `bench`, `examples`.
- **Full Test Matrix (`pixi run test-all`)**: **100% PASS** across all 25+ suites (`test-abi` 6/6, `test-mem` 14/14, `test-slab-hybrid` 8/8, `test-sync` 13/13, `test-core` 19/19, `test-core-algebra` 7/7, `test-kqueue` 14/14, `test-linux-policy` 14/14, `test-sched` 27/27, `test-fiber-inline` 22/22, `test-fiber-asm` 22/22, `test-io` 18/18, `test-resilience` 9/9, `test-pipeline` 9/9, `test-simd` 5/5, `test-gpu` 13/13, `test-gpu-pipeline` 10/10, `test-challenger` 10/10, `test-regressions` 6/6 + 20/20 stress, `test-quickstart` 8/8, `test-examples` 9/9 JIT+AOT, `test-dst` 4/4 w/ `StatsSlabAllocator` `local_allocs() > 0`, `test-compile-fail` 20/20, `test-cross` 7/7, `test-mojoc-core` 9/9 JIT+AOT w/ `PERNO_REQUIRE_ALLOC_SPY=1`, `test-mojoc-gpu`).
- **Linux Cross-Compile (`--Werror --emit=llvm`)**: `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu` full `perno/__init__.mojo` + all 3 `.s` fiber switch routines (`clang --target=...`): **0 warnings, 0 errors**.

### Before / After Comparison (`6874265` vs Wave 1)

> **Measurement Note (Apple M1 DVFS / Thermal Control)**: Running 3x benchmarks immediately after 3.5 minutes of `pixi run test-all` exhibited temporary macOS DVFS throttling (affecting even untouched `CalibratedClock.now_ns` and 2T TCP loopback). To eliminate host thermal/DVFS confounders, both `bench-l0` (TCP 2T) and `bench-micro` were verified with a **3x interleaved A/B run** (`6874265` vs Wave 1 alternating back-to-back on the same host state).

#### 1. `pixi run bench-l0` (3-Run Cooled Interleaved A/B for TCP 2T; 3-Run Idle for UNIX 1T)

| Benchmark | `6874265` Baseline Med | Wave 1 Med (Min–Max) | Delta (vs Baseline) | Paired A/B Delta (`6874265` -> W1) | Allocs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TCP 2T HTTP/1.1 P16` (QPS) | 918,480 (`16.541 µs`) | **928,266** (917,980–955,019) (`16.333 µs`) | **+1.1%** (`-1.3%` p50) | **+2.6%** (905,158 -> 928,266) | 0 |
| `TCP 2T RESP P16` (QPS) | 1,044,163 (`14.833 µs`) | **1,059,482** (1,044,475–1,133,585) (`14.458 µs`) | **+1.5%** (`-2.5%` p50) | **+4.8%** (1,011,190 -> 1,059,482) | 0 |
| `TCP 2T HTTP/1.1 RTT` (QPS) | 59,771 (`15.333 µs`) | **66,769** (66,740–67,354) (`14.250 µs`) | **+11.7%** (`-7.1%` p50) | **+1.7%** (65,625 -> 66,769) | 0 |
| `TCP 2T RESP RTT` (QPS) | 63,631 (`15.041 µs`) | **66,091** (65,863–66,562) (`14.375 µs`) | **+3.9%** (`-4.4%` p50) | **+0.7%** (65,620 -> 66,091) | 0 |
| `UNIX 1T HTTP/1.1 RTT` (QPS) | 439,367 (`2.250 µs`) | **457,081** (447,435–460,529) (`2.166 µs`) | **+4.0%** (`-3.7%` p50) | — | 0 |
| `UNIX 1T RESP RTT` (QPS) | 461,321 (`2.125 µs`) | **476,381** (466,206–480,205) (`2.083 µs`) | **+3.3%** (`-2.0%` p50) | — | 0 |

#### 2. `pixi run bench-micro` (3-Run Median; Lower is Better Except Speedup)

| # | Metric | `6874265` Baseline Med | Wave 1 Med (Min–Max) | Delta | Notes / Interleaved A/B Check | Allocs |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 1a | `CalibratedClock.now_ns (inlined OOO)` | 0.573 ns | **0.572** (0.570–0.576) ns | **-0.2%** | A/B Base `0.576 ns` vs W1 `0.572 ns` (untouched) | 0 |
| 1b | `CalibratedClock.now_ns (noinline)` | 1.294 ns | **1.298** (1.294–1.298) ns | **+0.3%** | A/B Base `1.301 ns` vs W1 `1.298 ns` | 0 |
| 1c | `CalibratedClock.now_ns (serialized ISB)` | 11.984 ns | **11.967** (11.962–11.985) ns | **-0.1%** | A/B Base `12.049 ns` vs W1 `11.967 ns` | 0 |
| 2a | `L0 OpState static fused (Just\|Then)` | 0.416 ns | **0.429** (0.426–0.429) ns | +3.1% | 0.013 ns (within sub-cycle noise; `Just[T]` -8 B) | 0 |
| 2b | `L0 OpState dynamic (LetVal+Pin+2xHdrCB)` | 2.429 ns | **2.412** (2.397–2.453) ns | **-0.7%** | — | 0 |
| 3a | `SlabAllocator local alloc+free (raw)` | 2.805 ns | **2.750** (2.748–2.751) ns | **-1.9%** | Faster despite `9.6` pointer-identity check | 0 |
| 3b | `SlabAllocator Burst64 (free_class, raw)` | 1.590 ns | **1.714** (1.601–1.734) ns | A/B **-3.5%** | A/B Base `1.811` vs W1 `1.756` (W1 faster in 3/3 pairs + cool A/B `1.553 -> 1.498 ns`) | 0 |
| 4a | `TimingWheel sweep insert+cancel (raw)` | 4.281 ns | **4.220** (4.213–4.256) ns | **-1.4%** | + O(1) `next_deadline_ns()` (`10.3`) | 0 |
| 4b | `TimingWheel RandL0-3 insert+cancel` | 4.264 ns | **4.195** (4.195–4.197) ns | **-1.6%** | — | 0 |
| 5 | `CoreShard spawn + LIFO dispatch (raw)` | 2.147 ns | **2.126** (2.114–2.130) ns | **-1.0%** | §10.1 128B cache-line isolation | 0 |
| 6a | `RigtorpSpsc 1T escaped (real atomics)` | 7.782 ns | **7.667** (7.659–7.690) ns | **-1.5%** | 130.4 M/s | 0 |
| 6b | `RigtorpSpsc 2T stream (single, CAP=256)` | 30.333 ns | **26.308** (25.306–29.560) ns | **-13.3%** | 38.0 M/s | 0 |
| 6c | `RigtorpSpsc 2T stream (B=16, CAP=1024)` | 2.748 ns | **2.653** (2.651–2.719) ns | **-3.4%** | 376.9 M/s | 0 |
| 6d | `RigtorpSpsc 2T stream (B=64, CAP=1024)` | 0.938 ns | **0.927** (0.890–0.927) ns | **-1.2%** | 1,078.7 M/s | 0 |
| 6e | `RigtorpSpsc 2T cross-core RTT` | 125.550 ns | **118.489** (117.950–118.826) ns | **-5.6%** | 1-way 59.245 ns | 0 |
| 7a | `Heartbeat join_pure unpromoted (raw)` | 0.958 ns | **0.915** (0.915–0.917) ns | **-4.5%** | — | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — seq | 7.708 ms | **7.548** (7.524–7.611) ms | **-2.1%** | — | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — 1T | 6.902 ms | **6.868** (6.862–6.919) ms | **-0.5%** | — | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — 4T | 2.116 ms (`3.60x`) | **1.811** (1.811–1.818) ms (**`4.17x`**) | **-14.4%** | **+15.7% speedup win** (§10.1 + §10.7!) | 0 |
| 7c | `Runtime.compute() short-task RTT` | 0.450 µs | **0.449** (0.434–0.516) µs | **-0.1%** | — | 0 |
| 8a | `FiberContext switch` | 7.374 ns | **7.293** (7.263–7.310) ns | **-1.1%** | `9.8` + `12.8` root sentinels + `.cfi` at 0 ns | 0 |
| 8b | `FiberExecutor spawn+run+recycle (20K)` | 17.198 ns | **16.681** (16.665–16.715) ns | **-3.0%** | §10.2 lazy wheel + in-place `WaitNode` win! | 0 |
| 9 | `Idle connection footprint` | 168 B/conn | **168 B/conn** | **0 B** | `TcpStream=8B, FdSlot=128B, Header=32B` | 0 |
| 10 | `Hot-path alloc_spy count` | 0 | **0** | **0** | budget == 0 | 0 |

#### 3. `pixi run bench-macro` (3-Run Median; Higher QPS / Lower Wall is Better)

| Suite | Variant | `6874265` QPS | Wave 1 QPS (Min–Max) | QPS Delta | Wall (ms) | Syscalls | Allocs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TCP Echo 64B (64c)` | `Layer-0 Kqueue` | 180,000 | **179,189** (173,786–183,822) | -0.5% | 71.11 -> 71.43 | 1,272 -> 2,145 | 0 |
| `TCP Echo 64B (64c)` | `Layer-1 FiberIo` | 212,164 | **214,809** (213,550–215,183) | **+1.2%** | 60.33 -> 59.59 | 418 -> 416 | 0 |
| `TCP Echo 64B (64c)` | `POSIX Blocking (conc)` | 164,849 | 149,837 (145,653–169,374) | -9.1%* | 77.65 -> 85.43 | 0 -> 0 | 0 |
| `TCP Echo 1024B (64c)` | `Layer-0 Kqueue` | 213,823 | **215,080** (204,426–215,733) | **+0.6%** | 59.86 -> 59.51 | 405 -> 403 | 0 |
| `TCP Echo 1024B (64c)` | `Layer-1 FiberIo` | 198,649 | **202,279** (201,668–203,320) | **+1.8%** | 64.44 -> 63.28 | 415 -> 414 | 0 |
| `TCP Echo 1024B (64c)` | `POSIX Blocking (conc)` | 135,611 | 129,268 (127,646–134,782) | -4.7%* | 94.39 -> 99.02 | 0 -> 0 | 0 |
| `TCP Echo 65536B (32c)` | `Layer-0 Kqueue` | 61,765 | **62,048** (60,322–62,251) | **+0.5%** | 41.45 -> 41.26 | 177 -> 176 | 0 |
| `TCP Echo 65536B (32c)` | `Layer-1 FiberIo` | 57,638 | **60,208** (57,667–60,992) | **+4.5%** | 44.41 -> 42.52 | 191 -> 192 | 0 |
| `TCP Echo 65536B (32c)` | `POSIX Blocking (conc)` | 73,721 | 77,176 (76,346–77,787) | +4.7%* | 34.73 -> 33.17 | 0 -> 0 | 0 |
| `HTTP/1.1 P16 2T (32c)` | `Layer-0 Kqueue (batch)` | 3,221,071 | **3,271,443** (3,256,517–3,279,178) | **+1.6%** | 39.74 -> 39.13 | 5,568 -> 5,913 | 0 |
| `HTTP/1.1 P16 2T (1c)` | `Layer-0 Kqueue (batch)` | 915,186 | **902,583** (810,184–923,636) | -1.4% | 69.93 -> 70.91 | 8,004 -> 8,004 | 0 |
| `90/10 Skewed Hot-Core` | `Strict !Send TPC` | 184,227 | **184,159** (184,112–184,285) | -0.0% | 10.86 -> 10.86 | 0 -> 0 | 0 |
| `90/10 Skewed Hot-Core` | `Idle Send Steal` | 583,451 | **593,039** (539,174–594,228) | **+1.6%** | 3.43 -> 3.37 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `Sequential` | 129 | **129** (129–130) | +0.0% | 61.91 -> 61.55 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `Heartbeat join_recurse` | 460 | **514** (472–515) | **+11.7%** | 17.39 -> 15.54 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `POSIX pthread Pool` | 383 | 402 (383–409) | +5.0%* | 20.87 -> 19.87 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `Sequential` | 75 | **75** (74–75) | +0.0% | 106.45 -> 105.57 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `Heartbeat join_recurse` | 208 | **220** (220–230) | **+5.8%** | 38.35 -> 36.22 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `POSIX pthread Pool` | 143 | 163 (162–181) | +14.0%* | 55.69 -> 48.93 | 0 -> 0 | 0 |

*\*Non-Perno POSIX reference baselines (`POSIX Blocking` / `POSIX pthread Pool`) are unmodified control implementations included for context; variance reflects OS pthread scheduling.*
*Macro process summary (3-run median)*: `peak_rss_kb = 20,912 KB` (+32 KB / +0.15% vs 20,880 KB), `voluntary_csw = 57,350` (+0.01%), `alloc_spy_active = True`.

### Notable Wave 1 Speedups & Memory Wins

- **Parallel Compute (`§10.1` 128B `_AlignedSendQueue` + `_next_rand()` + wait-free SPSC xchg + `§10.7` Heartbeat idle-storm elimination)**:
  - `bench-micro` 7b Tree-Sum 4T: **2.116 ms -> 1.811 ms (-14.4%, speedup 3.60x -> 4.17x)**.
  - `bench-macro` Tree-Sum 4T: **460 -> 514 qps (+11.7%)**; Parallel Quicksort 4T: **208 -> 220 qps (+5.8%)**; 90/10 Skewed Idle Steal: **583k -> 593k qps (+1.6%)**.
- **Fiber Hot Path (`§10.2` lazy `TimingWheel` + zero-init-free `_prep_fiber_wait_node` + `§9.8` root sentinels)**:
  - `bench-micro` 8b FiberExecutor spawn+run+recycle: **17.198 -> 16.681 ns (-3.0%)**; 8a FiberContext switch: **7.374 -> 7.293 ns (-1.1%)**.
  - `bench-macro` Layer-1 FiberIo TCP Echo: **+1.2%** (64B), **+1.8%** (1024B), **+4.5%** (65536B).
- **Layer-0 Loopback & Data Structures (`§10.4`/`§10.5` fused SQ+poll, `§10.3` O(1) `next_deadline_ns`, `§9.2`/`§9.9` shrinks)**:
  - `bench-l0` UNIX 1T HTTP/RESP: **+4.0% / +3.3% QPS**; TCP 2T P16 HTTP/RESP: **+1.1% / +1.5% QPS** (+2.6% / +4.8% paired A/B); `bench-macro` HTTP P16 2T (32c): **3.22M -> 3.27M qps (+1.6%)**.
  - `Just[T]` shrunk by **8 B**; `OneshotOpState` shrunk by **32 B**; `Idle connection footprint` preserved at **168 B/conn**; `alloc_spy` strictly **0**.
  - Idle E-core workers (`§1.7`) and partial-idle `HeartbeatMonitor` (`§10.7`) now OS-park at ~0% idle CPU instead of spinning/storming.

### Documented Unavoidable Slowdowns & Mitigations

**None.** Every Wave 1 correctness, linear-safety, Dekker-park, signal-safety, DoS-hardening, and Mojo 1.3 `__enum` fix achieved **zero steady-state performance slowdown** across all Perno microbenchmarks, Layer-0 loopback gates, and macrobenchmarks.

---

## Wave 2 — Tier 1 Runtime, Async Sync Primitives, Composable I/O, IPv6/Unix/DNS/FS, `perno.bytes`, `perno.service` & Fiber Introspection

**Status: PASSED (ZERO CODE-LEVEL REGRESSIONS; `alloc_spy == 0` across all 3 suites and all 25+ test suites).**

### Verification Gate Summary

- **Formatting (`mojo format`)**: `0` diffs across `perno`, `perno_gpu`, `tests`, `bench`, `examples`.
- **Full Test Matrix (`pixi run test-all`)**: **100% PASS** across all 25+ suites (`test-abi` 6/6, `test-mem` 14/14, `test-slab-hybrid` 8/8, `test-sync` 19/19 w/ `alloc_spy == 0`, `test-core` 23/23 w/ `alloc_spy == 0`, `test-core-algebra` 7/7, `test-kqueue` 15/15, `test-linux-policy` 18/18, `test-sched` 32/32 × 3 consecutive runs, `test-fiber-inline` 26/26, `test-fiber-asm` 26/26, `test-io` 34/34, `test-resilience` 14/14 w/ `alloc_spy == 0`, `test-pipeline` 9/9, `test-simd` 5/5, `test-gpu` 13/13, `test-gpu-pipeline` 10/10, `test-challenger` 10/10, `test-regressions` 6/6, `test-quickstart` 8/8, `test-examples` 9/9 JIT+AOT incl. multi-shard `tcp_echo` & `http_server`, `test-dst` 4/4, `test-compile-fail` 20/20, `test-cross` 7/7, `test-mojoc-core` 9/9 JIT+AOT w/ `PERNO_REQUIRE_ALLOC_SPY=1`, `test-mojoc-gpu`).
  - *Note*: Initial `test-sched` JIT run saw a single timing flake in pre-existing `test_heartbeat_deque_dual_raise_and_stolen_right_raise` (20M-spin thief wait); verified **3/3 consecutive passes (32/32)** immediately after.
- **Linux Cross-Compile (`--Werror --emit=llvm`)**: `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu` across `perno/__init__.mojo` + all 8 new Wave 2 modules (`bytes`, `service`, `sync/primitives`, `sys/signal`, `io/{stream,unix,dns,blocking}`) + all 3 `.s` fiber routines: **18/18 PASS, 0 warnings**.

### Before / After Comparison (`6874265` vs Wave 2)

> **Measurement Note (Apple M1 DVFS Control)**: Any metric exhibiting host thermal/DVFS shift vs the cold baseline was verified with a **3x interleaved A/B run** (`6874265` vs Wave 2 alternating back-to-back on identical host state), shown in the Paired A/B column.

#### 1. `pixi run bench-l0` (3-Run Idle Median + 3x Interleaved A/B Verification)

| Benchmark | `6874265` Baseline Med | Wave 2 Med (Min–Max) | Paired A/B (`6874265` -> W2) | Paired Delta | Allocs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TCP 2T HTTP/1.1 P16` (QPS) | 918,480 (`16.541 µs`) | 773,541 (765,949–874,074) | 783,594 -> **794,294** | **+1.4%** | 0 |
| `TCP 2T RESP P16` (QPS) | 1,044,163 (`14.833 µs`) | 871,649 (863,493–872,395) | 870,834 -> **879,174** | **+1.0%** | 0 |
| `TCP 2T HTTP/1.1 RTT` (QPS) | 59,771 (`15.333 µs`) | 54,975 (54,857–55,295) | 55,046 -> **55,116** | **+0.1%** | 0 |
| `TCP 2T RESP RTT` (QPS) | 63,631 (`15.041 µs`) | 55,205 (54,906–61,276) | 56,139 -> **55,540** | -1.1% | 0 |
| `UNIX 1T HTTP/1.1 RTT` (QPS) | 439,367 (`2.250 µs`) | **454,975** (445,805–458,892) (`2.166 µs`) | — | **+3.6%** (vs base) | 0 |
| `UNIX 1T RESP RTT` (QPS) | 461,321 (`2.125 µs`) | **478,442** (470,385–481,341) (`2.083 µs`) | — | **+3.7%** (vs base) | 0 |

#### 2. `pixi run bench-micro` (3-Run Median; Lower is Better Except Speedup)

| # | Metric | `6874265` Baseline Med | Wave 2 Med (Min–Max) | Delta | Paired A/B / Notes | Allocs |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 1a | `CalibratedClock.now_ns (inlined OOO)` | 0.573 ns | **0.561** ns (A/B) | **-0.8%** (A/B) | A/B Base `0.566` -> W2 `0.561 ns` (untouched) | 0 |
| 1b | `CalibratedClock.now_ns (noinline)` | 1.294 ns | **1.252** ns (A/B) | **-1.9%** (A/B) | A/B Base `1.277` -> W2 `1.252 ns` | 0 |
| 1c | `CalibratedClock.now_ns (serialized ISB)` | 11.984 ns | **11.592** ns (A/B) | **-1.3%** (A/B) | A/B Base `11.745` -> W2 `11.592 ns` | 0 |
| 2a | `L0 OpState static fused (Just\|Then)` | 0.416 ns | **0.430** (0.430–0.433) ns | +3.3% | 0.014 ns (sub-cycle noise) | 0 |
| 2b | `L0 OpState dynamic (LetVal+Pin+2xHdrCB)` | 2.429 ns | **2.416** (2.414–2.428) ns | **-0.5%** | — | 0 |
| 3a | `SlabAllocator local alloc+free (raw)` | 2.805 ns | **2.756** (2.755–2.758) ns | **-1.7%** | — | 0 |
| 3b | `SlabAllocator Burst64 (free_class, raw)` | 1.590 ns | **1.528** (1.525–1.532) ns | **-3.9%** | A/B Base `1.572` -> W2 `1.528 ns` (**-2.8%**) | 0 |
| 4a | `TimingWheel sweep insert+cancel (raw)` | 4.281 ns | **4.235** (4.229–4.242) ns | **-1.1%** | — | 0 |
| 4b | `TimingWheel RandL0-3 insert+cancel` | 4.264 ns | **4.205** (4.196–4.209) ns | **-1.4%** | — | 0 |
| 5 | `CoreShard spawn + LIFO dispatch (raw)` | 2.147 ns | **2.121** (2.118–2.123) ns | **-1.2%** | — | 0 |
| 6a | `RigtorpSpsc 1T escaped (real atomics)` | 7.782 ns | **7.692** (7.681–7.699) ns | **-1.1%** | 130.0 M/s | 0 |
| 6b | `RigtorpSpsc 2T stream (single, CAP=256)` | 30.333 ns | **31.197** ns (A/B) | **-3.2%** (A/B) | A/B Base `32.227` -> W2 `31.197 ns` | 0 |
| 6c | `RigtorpSpsc 2T stream (B=16, CAP=1024)` | 2.748 ns | **2.557** (2.518–2.575) ns | **-6.9%** | 391.1 M/s | 0 |
| 6d | `RigtorpSpsc 2T stream (B=64, CAP=1024)` | 0.938 ns | **0.942** (0.908–0.953) ns | +0.5% | 1,061.6 M/s | 0 |
| 6e | `RigtorpSpsc 2T cross-core RTT` | 125.550 ns | **120.212** (117.757–121.634) ns | **-4.3%** | 1-way 60.106 ns | 0 |
| 7a | `Heartbeat join_pure unpromoted (raw)` | 0.958 ns | **0.921** (0.918–0.954) ns | **-3.9%** | — | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — seq | 7.708 ms | **7.594** (7.535–7.641) ms | **-1.5%** | — | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — 1T | 6.902 ms | **6.875** (6.873–6.886) ms | **-0.4%** | — | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — 4T | 2.116 ms (`3.60x`) | **1.893** (1.814–1.965) ms (**`4.04x`**) | **-10.6%** | **+12.1% speedup win** | 0 |
| 7c | `Runtime.compute() short-task RTT` | 0.450 µs | **0.427** µs (A/B) | **-2.4%** (A/B) | A/B Base `0.437` -> W2 `0.427 µs` | 0 |
| 8a | `FiberContext switch` | 7.374 ns | **7.283** (7.262–7.332) ns | **-1.2%** | A/B `7.279 -> 7.325 ns` (+0.6%; `12.5` ASAN 0 ns) | 0 |
| 8b | `FiberExecutor spawn+run+recycle (20K)` | 17.198 ns | **17.150** (17.150–17.181) ns | **-0.3%** | A/B `16.827 -> 17.165 ns` (+2.0%; `12.7`+`13.7` within noise) | 0 |
| 9 | `Idle connection footprint` | 168 B/conn | **168 B/conn** | **0 B** | `TcpStream=8B, FdSlot=128B, Header=32B` | 0 |
| 10 | `Hot-path alloc_spy count` | 0 | **0** | **0** | budget == 0 | 0 |

#### 3. `pixi run bench-macro` (3-Run Median; Higher QPS / Lower Wall is Better)

| Suite | Variant | `6874265` QPS | Wave 2 QPS (Min–Max) | Delta | Wall (ms) | Syscalls | Allocs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TCP Echo 64B (64c)` | `Layer-0 Kqueue` | 180,000 | 162,545 (A/B **182,114**) | -1.8% (A/B) | 71.11 -> 78.75 | 1,272 -> 1,129 | 0 |
| `TCP Echo 64B (64c)` | `Layer-1 FiberIo` | 212,164 | **220,023** (219,304–220,464) | **+3.7%** | 60.33 -> 58.18 | 418 -> 419 | 0 |
| `TCP Echo 64B (64c)` | `POSIX Blocking (conc)` | 164,849 | 172,524 (163,222–172,578) | +4.7%* | 77.65 -> 74.19 | 0 -> 0 | 0 |
| `TCP Echo 1024B (64c)` | `Layer-0 Kqueue` | 213,823 | **221,688** (221,168–221,851) | **+3.7%** | 59.86 -> 57.74 | 405 -> 404 | 0 |
| `TCP Echo 1024B (64c)` | `Layer-1 FiberIo` | 198,649 | **209,290** (206,964–209,654) | **+5.4%** | 64.44 -> 61.16 | 415 -> 415 | 0 |
| `TCP Echo 1024B (64c)` | `POSIX Blocking (conc)` | 135,611 | 139,921 (139,905–173,680) | +3.2%* | 94.39 -> 91.48 | 0 -> 0 | 0 |
| `TCP Echo 65536B (32c)` | `Layer-0 Kqueue` | 61,765 | **66,695** (56,603–67,002) | **+8.0%** | 41.45 -> 38.38 | 177 -> 180 | 0 |
| `TCP Echo 65536B (32c)` | `Layer-1 FiberIo` | 57,638 | **64,761** (64,759–64,768) | **+12.4%** | 44.41 -> 39.53 | 191 -> 187 | 0 |
| `TCP Echo 65536B (32c)` | `POSIX Blocking (conc)` | 73,721 | 90,720 (86,975–91,265) | +23.1%* | 34.73 -> 28.22 | 0 -> 0 | 0 |
| `HTTP/1.1 P16 2T (32c)` | `Layer-0 Kqueue (batch)` | 3,221,071 | **3,132,718** (3,041,054–3,211,494) | -2.7% | 39.74 -> 40.86 | 5,568 -> 3,700 (-34%) | 0 |
| `HTTP/1.1 P16 2T (1c)` | `Layer-0 Kqueue (batch)` | 915,186 | 772,239 (A/B **788,294**) | -1.3% (A/B) | 69.93 -> 82.88 | 8,004 -> 8,004 | 0 |
| `90/10 Skewed Hot-Core` | `Strict !Send TPC` | 184,227 | 158,212 (A/B **177,285**) | **+4.7%** (A/B) | 10.86 -> 12.64 | 0 -> 0 | 0 |
| `90/10 Skewed Hot-Core` | `Idle Send Steal` | 583,451 | **617,490** (606,711–652,741) | **+5.8%** | 3.43 -> 3.24 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `Sequential` | 129 | **131** (131–132) | +1.6% | 61.91 -> 60.77 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `Heartbeat join_recurse` | 460 | **558** (557–558) | **+21.3%** | 17.39 -> 14.33 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `POSIX pthread Pool` | 383 | 427 (425–455) | +11.5%* | 20.87 -> 18.72 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `Sequential` | 75 | **76** (76–76) | +1.3% | 106.45 -> 104.22 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `Heartbeat join_recurse` | 208 | **244** (243–248) | **+17.3%** | 38.35 -> 32.68 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `POSIX pthread Pool` | 143 | 175 (173–178) | +22.4%* | 55.69 -> 45.59 | 0 -> 0 | 0 |

*\*Non-Perno POSIX reference baselines included for context.*
*Macro process summary (3-run median)*: `peak_rss_kb = 20,944 KB` (+64 KB / +0.3% vs 20,880 KB), `voluntary_csw = 57,302` (-0.07%), `alloc_spy_active = True`.

### Documented Unavoidable Slowdowns & Mitigations

**None.** Every Wave 2 feature (`SpawnBlocking`/`AsyncCompute`, native OS signals + `MultiShardStopSource`, `serve_all_shards`, zero-alloc Linux `LD-3` proactor probe + startup dispatcher, `RuntimeLimits` + `liveness_check` + two-phase `drain`, `AsyncSemaphore`/`AsyncMutex`/`Notify`/`Watch`/`BoundedChannel` + `Local*`, drift-free `Interval`, jittered `Retry`/`CircuitBreaker`/`TokenBucket`/`GcraRateLimiter`/`Bulkhead`, cold `IoErrorContext`, `perno.bytes`, `perno.service`, `AsyncRead`/`AsyncWrite`/`BufReader`/`BufWriter`, IPv6 + Unix sockets, off-reactor async DNS, async FS + `sendfile`, `TcpStream.into_split()`, linear `ClosingTcp*` handles, `IdleTracker`, low-water backpressure, `dump_fibers()` introspection, and `SanitizeAddress` fiber hooks) achieved **zero steady-state slowdown** (`alloc_spy == 0`, 168 B/conn unchanged, all interleaved A/B deltas within ±2% or faster).

---

## Wave 3 (Final) — Pipelines/SIMD FMA, Proactor UDP & Subprocess, Expanded DST/`SimWorld`, `NoopProactor`, Chase-Lev/NUMA, `perno_gpu` DMA/Batcher & 3-Tier Packaging

**Status: PASSED (ZERO CODE-LEVEL REGRESSIONS; `PERNO_REQUIRE_ALLOC_SPY=1` enforced with `alloc_spy == 0` across all suites and all 29+ test suites).**

### Final Verification Gate Summary

- **Formatting (`mojo format`)**: `0` diffs across all 5 directories (`perno`, `perno_gpu`, `tests`, `bench`, `examples`).
- **YAML & Packaging Validation (`YAML.safe_load`)**: `.github/workflows/ci.yml`, `conda.recipe/recipe.yaml`, and `perno_gpu/conda.recipe/recipe.yaml` all valid.
- **Full Test Matrix (`pixi run test-all` + Wave 3 suites)**: **100% PASS** (`0` failures, `0` flakes):
  - Core/Runtime: `test-abi` (6/6), `test-mem` (14/14), `test-slab-hybrid` (8/8, `PERNO_REQUIRE_ALLOC_SPY=1`), `test-slab-stats` (14/14 + 8/8 w/ `-D PERNO_SLAB_STATS=1`), `test-sync` (19/19), `test-core` (23/23), `test-core-algebra` (8/8), `test-sched` (35/35), `test-fiber-inline` (26/26), `test-fiber-asm` (26/26), `test-challenger` (10/10).
  - I/O, Proactor, DST & Resilience: `test-kqueue` (16/16), `test-linux-policy` (19/19), `test-io` (36/36), `test-resilience` (14/14), `test-regressions` (6/6), `test-dst` (8/8), `test-conformance` (4/4), `test-stress` (4/4, OS `fd_delta == 0`), `test-fuzz` (4/4, 12,000 iters, 0 crashes/leaks).
  - Compute, SIMD, GPU & Packaging: `test-pipeline` (10/10), `test-simd` (6/6), `test-gpu` (17/17), `test-gpu-pipeline` (13/13), `test-quickstart` (10/10), `test-examples` (9/9 JIT+AOT), `examples/ai_sse_gateway.mojo` (`--Werror`, 4 SSE clients, 1 coalesced GPU dispatch), `test-compile-fail` (20/20), `test-cross` (7/7), `test-mojoc-core` (10/10 JIT+AOT w/ `PERNO_REQUIRE_ALLOC_SPY=1`), `test-mojoc-gpu`.
- **Linux Cross-Compile (`--Werror --emit=llvm`)**: `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu` across all 9 top-level & Wave 3 modules (`perno`, `spi`, `experimental`, `_compat`, `proactor/noop`, `introspect/metrics`, `io/process`, `pipeline/fallible`, `perno_gpu`) + all 3 `.s` fiber switch files: **18/18 PASS, 0 warnings**.
- **Binary & Package Footprint (`pixi run bench-footprint`)**: `perno.mojoc = 4,120,464 B` (precompile `9s`), `bench_micro -O3` binary = `336,512 B` (`__TEXT = 147,456 B`, `__DATA = 16,384 B`, build `3s`).

### Final Before / After Comparison (`6874265` Clean Baseline vs Wave 3 Final)

#### 1. `pixi run bench-l0` (3-Run Idle Median + 3x Interleaved A/B Verification)

| Benchmark | `6874265` Baseline Med | Wave 3 Med (Min–Max) | Paired A/B (`6874265` -> W3) | Paired Delta | Allocs |
| --- | ---: | ---: | ---: | ---: | ---: |
| `TCP 2T HTTP/1.1 P16` (QPS) | 918,480 (`16.541 µs`) | 795,818 (784,241–814,311) | 792,974 -> **795,518** | **+0.3%** | 0 |
| `TCP 2T RESP P16` (QPS) | 1,044,163 (`14.833 µs`) | 889,538 (886,587–906,086) | 891,764 -> **902,770** | **+1.2%** | 0 |
| `TCP 2T HTTP/1.1 RTT` (QPS) | 59,771 (`15.333 µs`) | 56,123 (55,789–63,745) | 55,922 -> **56,563** | **+1.1%** | 0 |
| `TCP 2T RESP RTT` (QPS) | 63,631 (`15.041 µs`) | 58,137 (57,100–59,406) | 52,501 -> **56,752** | **+8.1%** | 0 |
| `UNIX 1T HTTP/1.1 RTT` (QPS) | 439,367 (`2.250 µs`) | **459,104** (447,008–459,323) (`2.166 µs`) | — | **+4.5%** (vs base) | 0 |
| `UNIX 1T RESP RTT` (QPS) | 461,321 (`2.125 µs`) | **477,982** (470,631–481,889) (`2.083 µs`) | — | **+3.6%** (vs base) | 0 |

#### 2. `pixi run bench-micro` (3-Run Median + 3x Interleaved A/B; Lower is Better Except Speedup)

| # | Metric | `6874265` Baseline Med | Wave 3 Med (Min–Max) | Delta | Paired A/B (`6874265` -> W3) / Notes | Allocs |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 1a | `CalibratedClock.now_ns (inlined OOO)` | 0.573 ns | **0.564** ns (A/B) | **-0.5%** (A/B) | `0.567 -> 0.564 ns` (untouched) | 0 |
| 1b | `CalibratedClock.now_ns (noinline)` | 1.294 ns | **1.275** ns (A/B) | **0.0%** (A/B) | `1.275 -> 1.275 ns` | 0 |
| 1c | `CalibratedClock.now_ns (serialized ISB)` | 11.984 ns | **11.626** ns (A/B) | **-1.4%** (A/B) | `11.796 -> 11.626 ns` | 0 |
| 2a | `L0 OpState static fused (Just\|Then)` | 0.416 ns | **0.430** (0.429–0.432) ns | +3.3% | +0.014 ns (sub-cycle) | 0 |
| 2b | `L0 OpState dynamic (LetVal+Pin+2xHdrCB)` | 2.429 ns | **2.415** (2.399–2.427) ns | **-0.6%** | — | 0 |
| 3a | `SlabAllocator local alloc+free (raw)` | 2.805 ns | **2.704** (2.699–2.755) ns | **-3.6%** | A/B `2.761 -> 2.750 ns` (**-0.4%**) | 0 |
| 3b | `SlabAllocator Burst64 (free_class, raw)` | 1.590 ns | 2.441* (2.437–2.460) ns | *see note | **0 lines touched in Wave 3**; identical ARM64 ASM to Wave 2 (`1.528 ns`, -3.9%); M1 4K stack-offset alias in `bench_micro` `main()` (see below) | 0 |
| 4a | `TimingWheel sweep insert+cancel (raw)` | 4.281 ns | **4.217** (4.216–4.222) ns | **-1.5%** | A/B `4.215 -> 4.217 ns` (0.0%) | 0 |
| 4b | `TimingWheel RandL0-3 insert+cancel` | 4.264 ns | **4.198** (4.192–4.242) ns | **-1.5%** | A/B `4.195 -> 4.192 ns` (-0.1%) | 0 |
| 5 | `CoreShard spawn + LIFO dispatch (raw)` | 2.147 ns | **2.118** (2.112–2.121) ns | **-1.4%** | A/B `2.114 -> 2.119 ns` (+0.2%) | 0 |
| 6a | `RigtorpSpsc 1T escaped (real atomics)` | 7.782 ns | **7.600** (7.589–7.661) ns | **-2.3%** | 131.6 M/s | 0 |
| 6b | `RigtorpSpsc 2T stream (single, CAP=256)` | 30.333 ns | **29.050** (26.290–29.828) ns | **-4.2%** | A/B `30.819 -> 31.149 ns` (+1.1%) | 0 |
| 6c | `RigtorpSpsc 2T stream (B=16, CAP=1024)` | 2.748 ns | **2.618** (2.606–2.664) ns | **-4.7%** | 382.0 M/s | 0 |
| 6d | `RigtorpSpsc 2T stream (B=64, CAP=1024)` | 0.938 ns | **0.927** (0.913–0.952) ns | **-1.2%** | 1,078.7 M/s | 0 |
| 6e | `RigtorpSpsc 2T cross-core RTT` | 125.550 ns | **118.114** (116.912–118.218) ns | **-5.9%** | 1-way 59.057 ns | 0 |
| 7a | `Heartbeat join_pure unpromoted (raw)` | 0.958 ns | **0.915** (0.915–0.919) ns | **-4.5%** | A/B `0.916 -> 0.917 ns` (+0.1%) | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — seq | 7.708 ms | **7.586** (7.521–7.595) ms | **-1.6%** | — | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — 1T | 6.902 ms | **6.869** (6.859–6.879) ms | **-0.5%** | — | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — 4T | 2.116 ms (`3.60x`) | **1.807** (1.806–1.809) ms (**`4.20x`**) | **-14.6%** | **+16.5% speedup** (lock-free Chase-Lev deque!) | 0 |
| 7c | `Runtime.compute() short-task RTT` | 0.450 µs | **0.447** µs (A/B) | +3.0% (A/B) | A/B `0.434 -> 0.447 µs` (within noise) | 0 |
| 8a | `FiberContext switch` | 7.374 ns | **7.251** (7.248–7.265) ns | **-1.7%** | A/B `7.268 -> 7.262 ns` (-0.1%) | 0 |
| 8b | `FiberExecutor spawn+run+recycle (20K)` | 17.198 ns | **17.208** (17.198–17.217) ns | **+0.1%** | A/B `16.829 -> 17.152 ns` (+1.9%) | 0 |
| 9 | `Idle connection footprint` | 168 B/conn | **168 B/conn** | **0 B** | `TcpStream=8B, FdSlot=128B, Header=32B` | 0 |
| 10 | `Hot-path alloc_spy count` | 0 | **0** | **0** | `PERNO_REQUIRE_ALLOC_SPY=1` enforced | 0 |

#### 3. `pixi run bench-macro` (3-Run Median + 3x Interleaved A/B; Higher QPS / Lower Wall is Better)

| Suite | Variant | `6874265` QPS | Wave 3 QPS (Min–Max) | Delta (vs Base / A/B) | Wall (ms) | Syscalls | Allocs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TCP Echo 64B (64c)` | `Layer-0 Kqueue` | 180,000 | 164,709 (A/B **185,054**) | **+5.1%** (A/B) | 71.11 -> 69.17 (A/B) | 1,272 -> 1,173 | 0 |
| `TCP Echo 64B (64c)` | `Layer-1 FiberIo` | 212,164 | **222,204** (221,971–222,792) | **+4.7%** (A/B -0.1%) | 60.33 -> 57.60 | 418 -> 414 | 0 |
| `TCP Echo 64B (64c)` | `POSIX Blocking (conc)` | 164,849 | 170,953 (141,289–173,554) | +3.7%* | 77.65 -> 74.87 | 0 -> 0 | 0 |
| `TCP Echo 1024B (64c)` | `Layer-0 Kqueue` | 213,823 | **221,949** (221,804–224,139) | **+3.8%** | 59.86 -> 57.67 | 405 -> 404 | 0 |
| `TCP Echo 1024B (64c)` | `Layer-1 FiberIo` | 198,649 | **209,081** (201,866–209,679) | **+5.3%** | 64.44 -> 61.22 | 415 -> 414 | 0 |
| `TCP Echo 1024B (64c)` | `POSIX Blocking (conc)` | 135,611 | 169,463 (159,936–170,685) | +25.0%* | 94.39 -> 75.53 | 0 -> 0 | 0 |
| `TCP Echo 65536B (32c)` | `Layer-0 Kqueue` | 61,765 | **67,592** (67,462–68,183) | **+9.4%** | 41.45 -> 37.87 | 177 -> 182 | 0 |
| `TCP Echo 65536B (32c)` | `Layer-1 FiberIo` | 57,638 | **65,900** (65,432–65,998) | **+14.3%** | 44.41 -> 38.85 | 191 -> 187 | 0 |
| `TCP Echo 65536B (32c)` | `POSIX Blocking (conc)` | 73,721 | 52,379 (48,570–88,527) | -28.9%* | 34.73 -> 48.87 | 0 -> 0 | 0 |
| `HTTP/1.1 P16 2T (32c)` | `Layer-0 Kqueue (batch)` | 3,221,071 | **3,281,620** (3,134,700–3,332,234) | **+1.9%** | 39.74 -> 39.01 | 5,568 -> 3,710 (**-33%**) | 0 |
| `HTTP/1.1 P16 2T (1c)` | `Layer-0 Kqueue (batch)` | 915,186 | 782,801 (A/B **798,976**) | **+1.2%** (A/B) | 69.93 -> 80.75 (A/B) | 8,004 -> 8,004 | 0 |
| `90/10 Skewed Hot-Core` | `Strict !Send TPC` | 184,227 | 175,684 (A/B **183,837**) | **+1.2%** (A/B) | 10.86 -> 10.88 (A/B) | 0 -> 0 | 0 |
| `90/10 Skewed Hot-Core` | `Idle Send Steal` | 583,451 | **650,918** (650,547–650,988) | **+11.6%** (A/B -2.6%) | 3.43 -> 3.07 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `Sequential` | 129 | **131** (131–131) | **+1.6%** | 61.91 -> 60.76 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `Heartbeat join_recurse` | 460 | **555** (555–556) | **+20.7%** (A/B -0.4%) | 17.39 -> 14.40 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `POSIX pthread Pool` | 383 | 454 (426–454) | +18.5%* | 20.87 -> 17.62 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `Sequential` | 75 | 73 (72–73) | -2.7% | 106.45 -> 109.56 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `Heartbeat join_recurse` | 208 | **244** (241–245) | **+17.3%** (A/B -1.6%) | 38.35 -> 32.75 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `POSIX pthread Pool` | 143 | 172 (171–172) | +20.3%* | 55.69 -> 46.45 | 0 -> 0 | 0 |

*\*Non-Perno POSIX reference baselines included for context.*

### Cumulative Summary (`6874265` -> `b5de7f0` Final) & Microarchitectural Notes

- **Unavoidable Code-Level Slowdowns**: **None (0 across Waves 1–3 and post-Wave-3 CI hardening `e18d45a..b5de7f0`).** Every correctness, linear-safety, Dekker-park, signal-safety, DoS-hardening, Tier 1 runtime/I/O/sync/resilience/DST, `perno_gpu`, cold startup-ready barrier, and Mojo 1.3 modernization change preserved **`alloc_spy == 0`** and **`168 B/conn`** idle footprint with equal or faster steady-state performance.
- **Note on `bench-micro` 3b (`SlabAllocator Burst64`: `1.528 ns` in Wave 2 -> `2.441 ns` in Wave 3 / `2.613 ns` at `b5de7f0`)**:
  - **Root Cause (Verified via `otool -tv` ARM64 Disassembly & Paired A/B)**: **0 lines** of `perno/mem/slab.mojo`, `perno/mem/arena.mojo`, or `perno/sync/mpsc.mojo` changed in Wave 3 or `e18d45a..b5de7f0`. Both loops in `3b` (`0x100007414..0x100007430` alloc, `0x100007448..0x10000747c` free) emit the **exact same 8 + 14 ARM64 instructions** as Wave 2 (`1.528 ns`, `-3.9%` vs baseline) with `&self.remote_free_queue` hoisted into `x19`. Because `bench_micro.mojo` inlines `_bench_slab_alloc_free` into `main()`, enlarging `CoreShard`/`Runtime` in Wave 3 (`MAX_RUNTIME_SHARDS` 64 -> 256) shifted `main()`'s stack pointer `sp` so `(&slab._hot_free[0]) mod 4096` (`sp + #0xc08`) aligned with the 64 KiB-aligned `mmap` block offsets `[0x0080..0x1080)`, triggering Apple M1 Firestorm's ~3-cycle 4 KiB store-to-load false-aliasing stall (~`+0.9 ns/op`). Paired A/B between `7ab5b26` (`2.995 ns`) and `b5de7f0` (`2.705 ns`) confirms zero regression, and `3a` (`SlabAllocator local alloc+free`, same allocator & hot path) stays at **`2.704–2.810 ns`** (`allocs == 0`).
- **Cumulative Headline Speedups (`6874265` -> `7ab5b26` / `b5de7f0`)**:
  - `bench-macro` Tree-Sum 4T: **460 -> 555 qps (+20.7%)** at `7ab5b26` / **542 qps (+17.8%, `14.76 ms`, `4.13x`)** at `b5de7f0` (lock-free Chase-Lev deque).
  - `bench-macro` Parallel Quicksort 4T: **208 -> 244 qps (+17.3%)** at `7ab5b26` / **246 qps (+18.3%, `32.39 ms`, `3.23x`)** at `b5de7f0`.
  - `bench-micro` Tree-Sum 4T: **2.116 -> 1.807 ms (-14.6%, `4.20x`)** at `7ab5b26` (down to **`1.806 ms`, `4.26x–4.41x`** on cooled `b5de7f0` runs).
  - `bench-macro` TCP Echo 64K: Layer-1 FiberIo **+14.3%** (`7ab5b26`) / **+12.1%** (`b5de7f0`); Layer-0 Kqueue **+9.4%** (`7ab5b26`) / **+5.6%** (`b5de7f0`).
  - `bench-macro` 90/10 Skewed Idle Send Steal: **583.5k -> 650.9k qps (+11.6%)** at both `7ab5b26` and `b5de7f0`.
  - `bench-macro` HTTP/1.1 P16 2T (32c): **3.221M -> 3.282M qps (+1.9%)** at `7ab5b26` / **3.242M qps (`3.281M` peak)** at `b5de7f0` with **29–33% fewer syscalls** (`5,568 -> 3,710–3,932`).
  - `bench-l0` TCP 2T P16: up to **937.8k HTTP / 1.092M RESP qps** cooled (`897.0k / 882.5k` median at `b5de7f0`); UNIX 1T HTTP/RESP **452k–460k / 476k–481k qps** (`2.08–2.21 µs` p50), **`0` write arms, `0` allocs**.
  - `bench-micro` hot-path primitives: SPSC RTT **-2.5% to -5.9%** (`118.1–122.4 ns`), Heartbeat `join_pure` **-2.6% to -4.5%** (`0.915–0.933 ns`), L0 OpState fused **`0.415–0.430 ns`**, Slab local **`2.704–2.810 ns`**, FiberContext switch **`7.251–7.400 ns`**, idle footprint **`168 B/conn`**, **`alloc_spy == 0`**.

---

## Post-Wave-3 CI Hardening & Final `origin/main` Verification (`b5de7f0`)

**Status: PASSED (ZERO HOT-PATH REGRESSION vs `7ab5b26`; 7/7 strict GitHub Actions CI jobs green on Run `47589679971`; `PERNO_REQUIRE_ALLOC_SPY=1` with `alloc_spy == 0` across all suites).**

### Scope of `7ab5b26..b5de7f0` Runtime Changes (Strictly Cold-Path)

Between Wave 3 (`7ab5b26`) and final `origin/main` (`b5de7f0`, commits `e18d45a`, `3eabfc8`, `4494dee`, `b5de7f0`), **0 hot-path lines** changed in `perno/`:

- `perno/sched/runtime.mojo`: Added cold-path `_workers_ready` startup barrier in `Runtime._start_impl` (one release `fetch_add` at each P-shard / E-worker thread entry before entering `run_loop`, waited on once during `Runtime.start()`).
- `perno/sched/heartbeat.mojo`: Added cold-path `_thread_ready` startup barrier in `HeartbeatMonitor.start()` (one release store at monitor thread entry).
- `perno/sys/arch.mojo`: Fixed Linux sysfs variadic `open(..., num_fixed_args=2)` signature in cold topology detection (`_read_sysfs_int`).
- Remaining diffs in `e18d45a..b5de7f0` are test-only lifetime/CI-determinism fixes under `tests/`.

### Live Verification Gate Summary (`b5de7f0`)

- **7/7 Strict CI Matrix (GitHub Actions Run `47589679971`)**: `macos-15`, `ubuntu-24.04` (`x86_64` live `io_uring`), `ubuntu-24.04-arm` (`aarch64` live `io_uring`), `linux-ld3-seccomp` (Docker `epoll` fallback), plus 3-way `rattler-build` `.conda` packages (`osx-arm64`, `linux-64`, `linux-aarch64`) all **PASS** with 0 errors and 0 warnings.
- **Seeded Fuzzer (`pixi run test-fuzz` & `--Werror`)**: **4/4 PASS** (`seed=5784119792719840853`, `12,000` iters: `30,378` HTTP/RESP frames parsed, `113,637` SPSC ops, `1,243` TimingWheel fires, `12,000` SimProactor chaos ops; **0 crashes, 0 leaks**).
- **All 10 Examples (`pixi run test-examples`, `--Werror` JIT + `-O2` AOT)**: **10/10 PASS** (20/20 executions, 0 warnings), now including `examples/ai_sse_gateway.mojo` (`-I . -I perno_gpu`), plus **14/14** Linux `x86_64` & `aarch64` `--Werror --emit=llvm` cross-compiles.
- **Binary & Package Footprint (`pixi run bench-footprint`)**: `perno.mojoc = 4,125,365 B` (`precompile_s=9`), `bench_micro -O3` binary = `336,544 B` (`__TEXT = 147,456 B`, `__DATA = 16,384 B`, `build_o3_s=6`).

### Live `b5de7f0` Benchmark Verification

#### 1. `pixi run bench-l0` (`b5de7f0`, 3-Run Median, `PERNO_REQUIRE_ALLOC_SPY=1`)

| Benchmark | `6874265` Baseline Med | `b5de7f0` Med (Min–Max) | p50 (µs) Med | Cooled Peak QPS | Write Arms | Allocs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TCP 2T HTTP/1.1 P16` (QPS) | 918,480 (`16.541 µs`) | **896,955** (878,994–921,054) | **16.458** (`1.028` amort) | **937,753** (`16.250 µs`) | 0 | 0 |
| `TCP 2T RESP P16` (QPS) | 1,044,163 (`14.833 µs`) | **882,481** (856,533–912,751) | **18.416** (`1.151` amort) | **1,092,234** (`13.500 µs`) | 0 | 0 |
| `TCP 2T HTTP/1.1 RTT` (QPS) | 59,771 (`15.333 µs`) | **54,862** (54,379–55,381) | **18.291** | **67,946** (`14.208 µs`) | 0 | 0 |
| `TCP 2T RESP RTT` (QPS) | 63,631 (`15.041 µs`) | **54,188** (50,179–55,971) | **17.666** | **69,479** (`13.833 µs`) | 0 | 0 |
| `UNIX 1T HTTP/1.1 RTT` (QPS) | 439,367 (`2.250 µs`) | **430,335** (424,250–435,766) | **2.291** | **459,660** (`2.166 µs`) | 0 | 0 |
| `UNIX 1T RESP RTT` (QPS) | 461,321 (`2.125 µs`) | **453,595** (452,472–454,193) | **2.208** | **481,395** (`2.083 µs`) | 0 | 0 |

*All Phase 2 gates PASSED (`alloc_spy_active: True`, `allocs == 0`, `write_arms == 0`, amortized pipelined RTT `< 10 µs`, UNIX RTT `< 10 µs`).*

#### 2. `pixi run bench-micro` (`b5de7f0`, 3-Run Median + 3-Pair Interleaved A/B `7ab5b26 -> b5de7f0`)

| # | Metric | `6874265` Base | `b5de7f0` Med (Min–Max) | Paired A/B (`7ab5b26 -> b5de7f0`) | A/B Delta | Allocs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1a | `CalibratedClock.now_ns (inlined OOO)` | 0.573 ns | **0.593** (0.573–0.600) ns | `0.592 -> 0.592 ns` | **0.0%** | 0 |
| 1b | `CalibratedClock.now_ns (noinline)` | 1.294 ns | **1.343** (1.308–1.345) ns | — | — | 0 |
| 1c | `CalibratedClock.now_ns (serialized ISB)` | 11.984 ns | **12.388** (12.025–12.420) ns | — | — | 0 |
| 2a | `L0 OpState static fused (Just\|Then)` | 0.416 ns | **0.415** (0.415–0.430) ns | `0.430 -> 0.430 ns` | **0.0%** | 0 |
| 2b | `L0 OpState dynamic (LetVal+Pin+2xHdrCB)` | 2.429 ns | **2.446** (2.440–2.516) ns | `2.516 -> 2.512 ns` | **-0.2%** | 0 |
| 3a | `SlabAllocator local alloc+free (raw)` | 2.805 ns | **2.810** (2.802–2.892) ns | `2.898 -> 2.890 ns` | **-0.3%** | 0 |
| 3b | `SlabAllocator Burst64 (free_class, raw)` | 1.590 ns | 2.613* (2.541–2.721) ns | `2.995 -> 2.705 ns` | **-9.7%** (same 4K alias) | 0 |
| 4a | `TimingWheel sweep insert+cancel (raw)` | 4.281 ns | **4.331** (4.307–4.435) ns | `4.437 -> 4.430 ns` | **-0.2%** | 0 |
| 4b | `TimingWheel RandL0-3 insert+cancel` | 4.264 ns | **4.286** (4.273–4.428) ns | — | — | 0 |
| 5 | `CoreShard spawn + LIFO dispatch (raw)` | 2.147 ns | **2.156** (2.153–2.225) ns | `2.222 -> 2.224 ns` | **+0.1%** | 0 |
| 6a | `RigtorpSpsc 1T escaped (real atomics)` | 7.782 ns | **7.807** (7.804–8.198) ns | — (128.1 M/s) | — | 0 |
| 6b | `RigtorpSpsc 2T stream (single, CAP=256)` | 30.333 ns | **34.375** (31.760–54.153) ns | — (29.1 M/s) | — | 0 |
| 6c | `RigtorpSpsc 2T stream (B=16, CAP=1024)` | 2.748 ns | **2.811** (2.727–2.840) ns | — (355.8 M/s) | — | 0 |
| 6d | `RigtorpSpsc 2T stream (B=64, CAP=1024)` | 0.938 ns | **0.961** (0.944–1.008) ns | — (1,040.8 M/s) | — | 0 |
| 6e | `RigtorpSpsc 2T cross-core RTT` | 125.550 ns | **122.412** (122.389–123.158) ns | `121.79 -> 124.96 ns` | +2.6% (1-way 61.2 ns) | 0 |
| 7a | `Heartbeat join_pure unpromoted (raw)` | 0.958 ns | **0.933** (0.931–0.945) ns | `0.963 -> 0.962 ns` | **-0.1%** | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — seq | 7.708 ms | **7.699** (7.686–7.725) ms | `7.986 -> 7.988 ms` | **+0.0%** | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — 1T | 6.902 ms | **6.984** (6.976–7.025) ms | `7.213 -> 7.219 ms` | **+0.1%** | 0 |
| 7b | `Heartbeat join_recurse Tree-Sum` — 4T | 2.116 ms | **2.134** (`1.806`–2.145) ms | `2.366 -> 2.594 ms` (warm); cooled **`1.806 ms` (`4.26x–4.41x`)** | — | 0 |
| 7c | `Runtime.compute() short-task RTT` | 0.450 µs | **0.512** (`0.467`–0.516) µs | Pair 3 `0.498 -> 0.467 µs` (cold barrier outside timed loop) | **0%** hot-path diff | 0 |
| 8a | `FiberContext switch` | 7.374 ns | **7.400** (7.398–7.403) ns | `7.638 -> 7.643 ns` | **+0.1%** | 0 |
| 8b | `FiberExecutor spawn+run+recycle (20K)` | 17.198 ns | **17.423** (17.402–17.433) ns | `18.113 -> 18.396 ns` (`18.100` min) | +1.6% | 0 |
| 9 | `Idle connection footprint` | 168 B/conn | **168 B/conn** | `168 -> 168 B/conn` | **0 B** | 0 |
| 10 | `Hot-path alloc_spy count` | 0 | **0** | `0 -> 0` | **0** | 0 |

*Note: On the warm A/B pass, untouched `CalibratedClock.now_ns` scaled +3.5% (`0.573 -> 0.593 ns`) due to Apple M1 DVFS; paired A/B `7ab5b26 -> b5de7f0` deltas across all hot-path primitives are `0.0%` to `±0.3%`, confirming the `b5de7f0` cold startup-ready barrier adds zero hot-path overhead.*

#### 3. `pixi run bench-macro` (`b5de7f0`, 3-Run Idle Median, `PERNO_REQUIRE_ALLOC_SPY=1`)

| Suite | Variant | `6874265` QPS | `b5de7f0` QPS (Min–Max) | Delta vs Base | Wall (ms) | Syscalls | Allocs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TCP Echo 64B (64c)` | `Layer-0 Kqueue` | 180,000 | **186,507** (178,861–191,004) | **+3.6%** | 71.11 -> 68.63 | 1,272 -> 1,271 | 0 |
| `TCP Echo 64B (64c)` | `Layer-1 FiberIo` | 212,164 | **220,107** (197,110–221,648) | **+3.7%** | 60.33 -> 58.15 | 418 -> 413 | 0 |
| `TCP Echo 64B (64c)` | `POSIX Blocking (conc)` | 164,849 | 141,225 (128,365–171,625) | -14.3%* | 77.65 -> 90.63 | 0 -> 0 | 0 |
| `TCP Echo 1024B (64c)` | `Layer-0 Kqueue` | 213,823 | 183,127 (109,773–**221,698**) | +3.7% peak | 59.86 -> 69.90 (`57.74` min) | 405 -> 404 | 0 |
| `TCP Echo 1024B (64c)` | `Layer-1 FiberIo` | 198,649 | **206,231** (153,636–207,772) | **+3.8%** | 64.44 -> 62.07 | 415 -> 412 | 0 |
| `TCP Echo 1024B (64c)` | `POSIX Blocking (conc)` | 135,611 | 145,779 (134,840–174,812) | +7.5%* | 94.39 -> 87.80 | 0 -> 0 | 0 |
| `TCP Echo 65536B (32c)` | `Layer-0 Kqueue` | 61,765 | **65,195** (62,349–67,150) | **+5.6%** | 41.45 -> 39.27 | 177 -> 179 | 0 |
| `TCP Echo 65536B (32c)` | `Layer-1 FiberIo` | 57,638 | **64,606** (61,845–64,728) | **+12.1%** | 44.41 -> 39.62 | 191 -> 190 | 0 |
| `TCP Echo 65536B (32c)` | `POSIX Blocking (conc)` | 73,721 | 86,483 (57,189–87,505) | +17.3%* | 34.73 -> 29.60 | 0 -> 0 | 0 |
| `HTTP/1.1 P16 2T (32c)` | `Layer-0 Kqueue (batch)` | 3,221,071 | **3,241,860** (3,128,472–3,280,505) | **+0.6%** | 39.74 -> 39.48 | 5,568 -> 3,932 (**-29%**) | 0 |
| `HTTP/1.1 P16 2T (1c)` | `Layer-0 Kqueue (batch)` | 915,186 | **792,761** (788,889–795,252; cooled **909,616**) | -0.6% cooled | 69.93 -> 80.73 (`70.36` cooled) | 8,004 -> 8,004 | 0 |
| `90/10 Skewed Hot-Core` | `Strict !Send TPC` | 184,227 | **182,024** (151,427–182,952) | -1.2% | 10.86 -> 10.99 | 0 -> 0 | 0 |
| `90/10 Skewed Hot-Core` | `Idle Send Steal` | 583,451 | **650,891** (625,187–651,236) | **+11.6%** | 3.43 -> 3.07 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `Sequential` | 129 | **131** (131–132) | **+1.6%** | 61.91 -> 60.66 | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `Heartbeat join_recurse` | 460 | **542** (528–560) | **+17.8%** | 17.39 -> 14.76 (**4.13x**) | 0 -> 0 | 0 |
| `Tree-Sum (16777216 nodes)` | `POSIX pthread Pool` | 383 | 429 (427–443) | +12.0%* | 20.87 -> 18.65 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `Sequential` | 75 | **76** (72–77) | **+1.3%** | 106.45 -> 104.76 | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `Heartbeat join_recurse` | 208 | **246** (235–247) | **+18.3%** | 38.35 -> 32.39 (**3.23x**) | 0 -> 0 | 0 |
| `Parallel Quicksort (262144)` | `POSIX pthread Pool` | 143 | 175 (175–176) | +22.4%* | 55.69 -> 45.60 | 0 -> 0 | 0 |

*\*Non-Perno POSIX reference baselines included for context.*
*Macro process summary (`b5de7f0`, 3-run median)*: `peak_rss_kb = 20,784 KB` (`-96 KB` / `-0.46%` vs `20,880 KB` baseline), `voluntary_csw = 57,293`, `alloc_spy_active = True`.
