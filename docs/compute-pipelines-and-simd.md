# Compute Pipelines, Heartbeat Fork-Join, Introspection & Register-Fused SIMD

Perno runs CPU-bound parallel compute on the **same thread-per-core P-core shards** that drive async I/O—with zero ambient thread-local storage (`LD-5`), zero hot-path heap allocations (`alloc_spy == 0`), and strict compile-time dead-code elimination for optional features.

This guide covers Perno's three composable compute layers:

| Layer / Module | Role | Feature Gating | Key Overhead / Scaling |
| :--- | :--- | :--- | :--- |
| **`perno.sched.heartbeat` + `Runtime` / `ComputePool`** *(Level 5, re-exported in `perno`)* | Zero-TLS Heartbeat fork-join with lock-free Chase-Lev deque (`ComputeCtx`, `join_pure`, `join_recurse`, `DisjointSpan[T]`, `Runtime.compute`/`parallel_for`/`parallel_reduce`, zero-FD `ComputePool = Runtime[NoopProactor]`, `SpawnBlocking*`/`AsyncCompute*`) | Core runtime | `0.90–0.91 ns` unpromoted `join_pure`, `0.48–0.52 µs` `Runtime.compute()` RTT, `4.12×–4.26×` 4-core tree-sum (`1.806 ms` med / `539 QPS` macro), `240 QPS` quicksort (`3.28×–3.34×`) |
| **`perno_compute.pipeline` + `perno_compute.introspect`** *(Option A sibling package; live fiber/metrics in `perno.introspect`)* | Single-entry Heartbeat compute DAGs (`\|`, flat `&`, `group`), fallible/cancellable `TryStage` & I/O-compute bridge (`on_compute`/`pipeline_sender`), `comptime_run`, Mermaid/DOT diagrams, zero-cost `Tracing` (+ pull-only `RuntimeMetricsSnapshot` & `HdrLatencyHistogram` in core `perno.introspect`) | Standalone **Option A** (`perno_compute.mojoc`) | `0` tracing/clock/cancel insns when off (`5` insns inline/comptime; `<= 1` shard-0 wake per DAG) |
| **`perno_compute.simd`** *(Option A sibling package; byte scanners in `perno.bytes`)* | Register-fused unary & binary `SimdKernel` (`\|`, hardware FMA `ScaleSimd \| BiasSimd -> LinearSimd`), 4×-unrolled cache-tiled `ParSpanStage` / `ZipSpanStage`, fused reductions (`simd_sum`/`simd_dot`), stream compaction (`filter_span`), and parallel prefix scan (byte scanners live in core `perno.bytes`) | Standalone **Option A** (`perno_compute.mojoc`) | Single `11`-insn ARM64 NEON loop for 5-stage chain, `0` intermediate buffers, `alloc_spy == 0` |

> **Related Guides:** [README](../README.md) · [Compatibility & Packaging](compatibility.md) · [Layer-0 P2300 & Linear Safety](layer0-p2300-and-linear-safety.md) · [Fibers, Resilience & DST](fibers-resilience-and-dst.md) · [Memory, Packaging & GPU](memory-packaging-and-gpu.md) · [Benchmarks](benchmarks.md) · [DESIGN.md](../DESIGN.md)

---

## 1. Heartbeat Fork-Join Scheduler & the Single Front-Door Rule

### 1.1 How Perno's Zero-TLS Heartbeat Scheduler Works

Every `CoreShard` embeds an `@align(128)` `ComputeWorkerSlot` containing a **128B cache-line-split lock-free Chase-Lev 32-slot work-stealing deque** (`COMPUTE_DEQUE_CAP = 32`, `align_of == 128`, `size_of % 128 == 0`):

- **Cache-line isolation**: Line 0 (`@align(128)`) holds thief-contended `top` + `HeartbeatMonitor` `heartbeat` + `steal_slot`; Line 1+ holds owner-private `bottom` + TSAN-clean atomic ring `q_buf`.
- **Lock-free, CAS-free owner push**: Owner `push_tail` uses zero locks and zero CAS; owner `try_pop_tail` uses a CAS only when popping the single last item (`t == b`).
- **NUMA-aware oldest-first stealing**: Idle peer shards steal oldest-first (FIFO) at `top`, checking same-NUMA siblings (`CpuTopology` / `CoreShard.numa_node`) before remote NUMA nodes so each steal claims the largest top-of-tree subtree locally.
- **Bounded-depth + demand-driven promotion**: `ComputeCtx._should_publish()` returns `True` only when `depth < COMPUTE_PUBLISH_DEPTH` (`8`), `global_idle_workers > 0`, or the shard's `heartbeat` flag is raised by `HeartbeatMonitor` (`QOS_CLASS_USER_INITIATED`, `150 µs` target interval, OS-parked when all shards are idle so idle CPU stays ~0% and saturated workloads incur zero promotion overhead; lock-free Chase-Lev reduced 4T Tree-Sum promotions `5,582 -> 628`).
- **0-byte frameless fast path**: Deep unpromoted leaves never instantiate a `ForkFrame` or touch atomics—executing `join_pure` in **`0.911 ns/op`** (`0.897 ns` best, `-O3`, Apple M1, Mojo `1.3.0 (421b1046)`).
- **Pure-compute `ComputePool` (`Runtime[NoopProactor]`) & async offload bridges**: For CPU-only workloads that need zero OS I/O file descriptors and zero buffer pools, use `ComputePool(compute_pool_config(...))` (backed by `NoopProactor` with Dekker-synchronized POSIX condvar parking). Mixed I/O+compute servers bridge cleanly via `SpawnBlockingSender`/`SpawnBlockingPureSender`/`SpawnBlockingStoppableSender` (blocking pool) and `AsyncComputeSender`/`AsyncComputePureSender` (Heartbeat pool resuming on the caller's home shard via `ShardWaker`).
- **Work-conserving wait & unwind safety**: While waiting for a stolen right branch (`frame.done.load[acquire]() == 0`), the owner calls `try_steal_any(adjust_idle=False)` instead of spinning idly. In raising `join` / `join_recurse_raises`, if the left branch raises while the right branch was stolen, the owner drains `frame.done == 1` before unwinding so stack-pinned `ForkFrame` and result boxes remain valid.

### 1.2 The Single Front-Door `rt[].compute(...)` Rule

Submitting work from an external thread into a running `Runtime` crosses an MPSC inbox + adaptive clock-paced spin wait (`_wait_compute_done`: `50 µs` `CalibratedClock.now_raw()` spin with sibling doorbell wakes deferred to `~4 µs`). On Apple M1 (`-O3`, Mojo `1.3.0 (421b1046)`), that external round-trip is **`0.490 µs`** (`0.482 µs` best)—fast for a full job, but **`~538×` more expensive than an unpromoted `0.911 ns` Heartbeat split**.

Therefore, both hand-written compute kernels and `perno_compute.pipeline` obey the **Single Front-Door Rule**:

> **Enter `rt[].compute(...)` ONCE for the entire DAG or divide-and-conquer tree.** Keep every nested fork-join split, `|`, `&`, `Zip`, `Map`, `Reduce`, and `MapReduce` inside the single `ComputeCtx` passed in registers—never re-enter `rt[].compute(...)` per stage.

```mermaid
flowchart LR
  subgraph anti["Anti-Pattern: Per-Stage Front-Door Entry"]
    direction LR
    C1["Caller"] -->|"0.490 us RTT"| S1["Stage 1"]
    S1 -->|"0.490 us RTT"| S2["Stage 2"]
    S2 -->|"0.490 us RTT"| S3["Stage 3"]
  end
  subgraph good["Perno Single Front-Door Rule: rt[].compute(...) Once"]
    direction LR
    C2["Caller"] -->|"1x 0.490 us RTT (<= 1 wake)"| CTX["ComputeCtx (Register-Passed)"]
    CTX -->|"0.911 ns split"| B1["Branch A"]
    CTX -->|"0.911 ns split"| B2["Branch B"]
    CTX -->|"0.911 ns split"| B3["Branch C"]
    B1 --> J["Join & Merge"]
    B2 --> J
    B3 --> J
  end
```

In `tests/test_pipeline.mojo`, an 11-stage nested DAG (`phase1 | phase2` containing 3-way `&`, grouped 2-way `&`, and a second 2-way `&`) running via `full_dag.run(rt[], 3)` triggers **`<= 1` shard-0 doorbell wake** while genuinely stealing across all 4 P-cores inside that single `rt.compute(...)` call.

### 1.3 Core Compute Primitives (`ComputeCtx`, `DisjointSpan`, `Runtime`)

| Primitive | Signature / Purpose | When to Use |
| :--- | :--- | :--- |
| `ctx.join_pure(left, right)` / `join_pure` | Non-raising fork-join returning `Tuple[L, R]` (`0.911 ns` unpromoted) | Heterogeneous 2-way non-raising splits |
| `ctx.join(left, right)` / `join` | Raising fork-join with stolen-branch unwind drain | Heterogeneous 2-way raising splits |
| `ctx.join_recurse(fn, arg_l, arg_r)` / `join_recurse` | Runtime-recursive non-raising fork-join taking `def(mut ComputeCtx, Arg) thin -> R` | Recursive divide-and-conquer (quicksort, tree reductions)—breaks Mojo's parametric closure elaboration cycle while LLVM `-O2` constant-propagates `fn` to a direct `bl` (0 `blr`) |
| `ctx.join_recurse_raises(fn, arg_l, arg_r)` / `join_recurse_raises` | Raising variant of `join_recurse` | Recursive divide-and-conquer that may `raise` |
| `DisjointSpan[T]` | Zero-cost `ImplicitlyCopyable` mutable slice (`split_disjoint(left_len, right_start)`, `split_at(mid)`, `slice(start, end)`) | Safe parallel in-place mutation without `MutUntrackedOrigin` in user code (byte-identical `-O3` ASM) |
| `split_disjoint_mut(span, left_len, right_start)` | Low-level clamped splitter returning `Tuple[Span[T, MutUntrackedOrigin], Span[T, MutUntrackedOrigin]]` | Low-level raw span partitioning when you already operate on untracked spans |
| `rt[].compute(fn, shard_idx=0)` | Single front-door entry executing `fn(mut ctx: ComputeCtx)` (raising or non-raising, `0` heap allocs) | Launching any custom Heartbeat tree or multi-phase DAG |
| `ComputePool(compute_pool_config(...))` | `comptime ComputePool = Runtime[NoopProactor]` (`0` OS I/O FDs, `0 B` I/O buffer pools, Dekker condvar park) | Pure-compute workloads (pipelines, SIMD, fork-join) that need no network/file proactor |
| `AsyncComputeSender` / `SpawnBlockingSender` | Layer-0 `ComposableSender` bridges dispatching compute onto Heartbeat or blocking calls onto `BlockingFilePool` and resuming on the caller's shard | Combining async I/O fibers/senders with CPU-heavy or blocking work without stalling the shard |
| `rt[].parallel_for(start, end, body, min_chunk=0)` / `parallel_for_chunks` | Parallel per-index or `[lo, hi)` chunk loop on Heartbeat (raising or non-raising; also on `ComputeCtx`) | Data-parallel index loops |
| `rt[].parallel_reduce(start, end, identity, map_chunk, combine, min_chunk=0)` | Associative parallel reduction on Heartbeat (also on `ComputeCtx`) | Sums, histograms, min/max, dot products |

### 1.4 Runnable Example: Parallel Quicksort & Reduction (`DisjointSpan` + `join_recurse`)

```mojo
from std.testing import assert_equal, assert_true

from perno import Runtime, RuntimeConfig
from perno.spi import ComputeCtx, DisjointSpan, join_recurse


def _parallel_qsort(mut ctx: ComputeCtx, span: DisjointSpan[Int]) -> NoneType:
    var n = len(span)
    if n <= 32:
        for i in range(1, n):
            var key = span[i]
            var j = i - 1
            while j >= 0 and span[j] > key:
                span[j + 1] = span[j]
                j -= 1
            span[j + 1] = key
        return NoneType()

    var pivot = span[n // 2]
    var i = 0
    var j = n - 1
    while i <= j:
        while span[i] < pivot:
            i += 1
        while span[j] > pivot:
            j -= 1
        if i <= j:
            var tmp = span[i]
            span[i] = span[j]
            span[j] = tmp
            i += 1
            j -= 1

    # Clamped non-overlapping [0, j+1) and [i, n) — zero unsafe casts in user code
    var halves = span.split_disjoint(j + 1, i)
    _ = join_recurse(ctx, _parallel_qsort, halves[0], halves[1])
    return NoneType()


def main() raises:
    comptime N = 4096
    var data = List[Int](capacity=N)
    for k in range(N):
        data.append(((k * 1103515245 + 12345) >> 4) & 0xFFFF)

    var total: Int64
    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        var span = DisjointSpan(Span(data))

        def _sort(mut ctx: ComputeCtx) {imm span} -> NoneType:
            return _parallel_qsort(ctx, span)

        # Single front-door entry for the entire recursive sort tree
        _ = rt[].compute(_sort)

        def _sum_chunk(lo: Int, hi: Int) {imm span} -> Int64:
            var acc: Int64 = 0
            for idx in range(lo, hi):
                acc += Int64(span[idx])
            return acc

        def _add(a: Int64, b: Int64) -> Int64:
            return a + b

        total = rt[].parallel_reduce(0, N, Int64(0), _sum_chunk, _add)

    for i in range(1, N):
        assert_true(data[i] >= data[i - 1])
    assert_true(total > 0)
```

### 1.5 Verified Heartbeat Compute Performance (Apple M1, `-O3`, Mojo `1.3.0 (421b1046)`, `alloc_spy == 0`)

| Benchmark | Perno (`-O3`, Med) | Reference (`clang++ -O3` / `rustc -O` / `pthread`) | Scaling / Notes |
| :--- | :---: | :---: | :--- |
| **`Heartbeat` `join_pure` (unpromoted)** | **`0.911 ns/op`** (`0.897 ns` best) | — | Opaque leaves, 0B frameless fast path |
| **`Runtime.compute()` Short-Task RTT** | **`0.490 µs/call`** (`0.482 µs` best) | — | Clock-paced adaptive spin (`0.482–0.516 µs`), `0` allocs |
| **4-Core Tree-Sum (`16.7M` nodes, `bench-micro`)** | **`1.806 ms`** med (`1.786 ms` best) | — | **`4.12×–4.18×`** vs sequential (`4` P-cores, Chase-Lev deque) |
| **4-Core Tree-Sum (`16.7M` nodes, `bench-macro`)** | **`539 QPS`** (`555` peak, `p50=1.84 ms`) | `127 QPS` (Seq), `399 QPS` (`pthread`) | **`4.24×`** med (`4.26×` peak) vs Seq; beats C++20 & Rust |
| **4-Core Parallel Quicksort (`262K` keys, `bench-macro`)** | **`240 QPS`** (`241` peak, `p50=4.06 ms`) | `73 QPS` (Seq), `146 QPS` (`pthread`) | **`3.28×`** med (`3.34×` peak) vs Seq; beats C++20 & Rust |

---

## 2. `perno_compute.pipeline` Algebra & Combinators

`perno_compute.pipeline` lives in the standalone **Option A** sibling package [`perno_compute/`](../perno_compute/README.md) (`0` imports from core `perno/`, `0` ambient TLS, `0` `std.runtime._asyncrt`; pass `-I perno_compute` or consume `perno_compute.mojoc`). It builds statically-typed compute DAGs using three operators:

- **`|`** (`Sequence` / `OwnedSequence`): Sequential pipe (`T1.O == T2.I` checked at compile time).
- **`&`** (`Parallel` / `OwnedParallel`): Associatively flattened parallel fan-out broadcasting the same input `I` to every branch over Heartbeat `ComputeCtx`. Left-nested `(a & b) & c`, right-nested `a & (b & c)`, and balanced `(a & b) & (c & d)` all produce a single **flat** `Tuple[O0, O1, ...]` dispatched in one `fork_join`.
- **`group(...)`** / **`owned_group(...)`** (`Group` / `OwnedGroup`): Explicit opaque boundary that prevents `&` from flattening an inner parallel stage, producing nested tuples (`Tuple[Tuple[A, B], C]`) and visual subgraphs in Mermaid/DOT exports.

```mermaid
flowchart LR
  subgraph flat["Flat Fan-Out: s_in | (s_a & s_b & s_c) | spread(sum3)"]
    direction LR
    f_in["ingest (Int -> Int)"] --> f_a["double"]
    f_in --> f_b["square"]
    f_in --> f_c["scale"]
    f_a --> f_m["merge (Tuple[Int, Int, Int] -> Int)"]
    f_b --> f_m
    f_c --> f_m
  end
  subgraph grp["Explicit Nesting: (group(s_a & s_b) & s_c) | pack"]
    direction LR
    subgraph g0["group 0"]
      g_a["double"]
      g_b["square"]
    end
    g_c["scale"]
    g_a --> g_p["pack (Tuple[Tuple[Int, Int], Int] -> Int)"]
    g_b --> g_p
    g_c --> g_p
  end
```

### 2.1 Stage Wrappers, Capturing Closures & Value-Owning Factories

| API (`from perno_compute.pipeline import ...`) | Input / Output | Ownership & Use Case |
| :--- | :--- | :--- |
| `Fn(func)` / `fn_stage(func)` | `In -> Out` | Wraps a `thin` function pointer (`Copyable, Movable`, zero alloc) |
| `UnitFn(func)` | `NoneType -> NoneType` | Wraps a void `def() thin` function |
| `ClosureStage` / `stage[In, Out](closure)` | `In -> Out` | Zero-alloc borrowed wrapper for `{imm}` capturing closures |
| `OwnedClosureStage` / `owned_stage[In, Out](closure)` | `In -> Out` | Value-owning wrapper moving a capturing closure by value |
| `Owned` / `owned(s^)`, `OwnedSequence`, `OwnedParallel`, `OwnedGroup` / `owned_group(s^)` | Mirrors inner stage | Value-owning pipelines returnable from factory functions with zero dangling origins |
| `Named` / `named["label"](s)` | Mirrors inner stage | Zero-byte compile-time label for Mermaid/DOT diagrams & trace spans |
| Custom `struct MyStage(ComposableStage)` | `comptime I`, `comptime O` | Implement `__call__(self, arg: Self.I) -> Self.O` to plug directly into `\|` and `&` |

### 2.2 Built-In Dataflow Combinators

| Combinator (`perno_compute.pipeline`) | Factory | Type Transformation | Heartbeat Execution & Notes |
| :--- | :--- | :--- | :--- |
| **`Id[T]`** | `identity[T]()` | `T -> T` | Returns `arg.copy()`; useful inside `identity[Int]() & transform` to keep the input alongside derived values |
| **`Select[Idx, *Ts]`** | `select[Idx, *Ts]()` | `Tuple[*Ts] -> Ts[Idx]` | Compile-time bounds-checked tuple projection (`0 <= Idx < Ts.length`) |
| **`Spread[Out, *ArgTypes]`** | `spread(fn)` | `Tuple[*ArgTypes] -> Out` | Unpacks a tuple into positional arguments via an origin-tracked `VariadicPack` (zero `MutUnsafeAnyOrigin`) |
| **`Zip[*stages]`** | `zip_stages(s1, s2, ...)` | `(I0, I1, ...) -> (O0, O1, ...)` | Heterogeneous parallel product: applies each `stages[i]` concurrently to `arg[i]` on Heartbeat |
| **`Branch[TrueS, FalseS]`** | `branch(pred, on_true, on_false)` | `I -> O` | Evaluates `pred(arg)` and routes to `on_true` or `on_false` (both share `I` and `O`); renders as a diamond node in Mermaid/DOT |
| **`Map[Inner]`** | `map_stage(inner, min_chunk=1)` | `List[I] -> List[O]` | Parallel `List` map on Heartbeat `parallel_for_pure`, forwarding each worker's `ComputeCtx` into nested `Inner` stages |
| **`Reduce[T]`** | `reduce_stage(id, combine, min_chunk=1)` | `List[T] -> T` | Zero-alloc parallel reduction directly on Heartbeat `parallel_reduce` (cooperatively polls `is_cancelled()` per chunk under `CancellableExecutor`) |
| **`MapReduce[Inner]`** | `map_reduce_stage(inner, id, combine, min_chunk=1)` | `List[I] -> O` | Fused zero-intermediate-`List` parallel map-reduce folding chunks inside `parallel_reduce` (with cooperative per-chunk cancellation) |

### 2.3 Executing Pipelines, Fallible `TryStage`s & Unified Async I/O Bridge

Every `Stage` supports four execution entry points:

- `dag.run(rt[], arg, shard_idx=0)` or `rt_run(rt[], dag, arg)` — **Single front-door `rt.compute(...)` entry** running the entire DAG in parallel on Heartbeat (`alloc_spy == 0` for non-allocating stages).
- `dag.run(ctx, arg)` or `run(ctx, dag, arg)` — Runs directly inside an existing `ComputeCtx` (via `HeartbeatExecutor`).
- `dag.run_inline(arg)` or `dag(arg)` — Deterministic single-threaded execution on `InlineExecutor` (`0` thread overhead).
- `dag.run_with(exec, arg)` or `run_with(exec, dag, arg)` — Runs under any custom `PipelineExecutor` (e.g., `TracingExecutor`, `CancellableExecutor`).

**Fallible, `StopToken`-Cancellable & Async-I/O-Bridged Pipelines (`perno_compute.pipeline.fallible`, re-exported from `perno_compute.pipeline`)**:
- **Fallible stages (`TryStage` / `ComposableTryStage`)**: `try_stage(f)` (`TryFn`), `as_try(s)` (`TryLiftStage`), `try_map_stage(f, min_chunk=64)` (`TryMapStage`), `try_reduce_stage(...)` (`TryReduce`), `try_map_reduce_stage(...)` (`TryMapReduce`), `TrySequence` (`|`), and `TryParallel` (`&`), executed via `rt_try_run` or `run_cancellable(rt[], stage, arg, stop_token)` (`CancellableExecutor` / `cancellable(...)`). Cancellation checks gate on `Exec.IS_CANCELLABLE`, compiling away 100% on default non-cancellable executors.
- **Unified Async I/O + Parallel Compute Bridge**: `pipeline_sender(stage^, arg^, shard)` (`ComputeStageSender`), `try_pipeline_sender(try_stage^, arg^, shard)` (`TryComputeStageSender`), and the pipeable `SenderAdaptor` **`on_compute(stage^, shard)`** (`ComputeStageAdaptor`) let Layer-0 async I/O pipelines flow straight into Heartbeat compute and back to the caller's shard with zero heap allocations: `io_sender | on_compute(stage^, shard) | then(...)`.

### 2.4 Runnable Example: Borrowed DAG, `{imm}` Closures, Combinators & Owned Factory

```mojo
from std.collections import List
from std.testing import assert_equal

from perno import Runtime, RuntimeConfig
from perno_compute.pipeline import (
    Fn,
    OwnedSequence,
    branch,
    fn_stage,
    group,
    identity,
    map_reduce_stage,
    map_stage,
    named,
    owned,
    owned_group,
    owned_stage,
    reduce_stage,
    select,
    spread,
    stage,
    zip_stages,
)


def _inc(x: Int) -> Int:
    return x + 1


def _dbl(x: Int) -> Int:
    return x * 2


def _sq(x: Int) -> Int:
    return x * x


def _add2(a: Int, b: Int) -> Int:
    return a + b


def _sum3(a: Int, b: Int, c: Int) -> Int:
    return a + b + c


def _is_even(x: Int) -> Bool:
    return x % 2 == 0


def _pack_grouped(v: Tuple[Tuple[Int, Int], Int]) -> Int:
    return v[0][0] * 100 + v[0][1] * 10 + v[1]


def make_owned_pipeline() -> OwnedSequence[Fn[Int, Int], Fn[Int, Int]]:
    # Value-owning pipelines move stages by value and can be returned safely
    return owned(Fn(_inc)) | Fn(_dbl)


def main() raises:
    # 1. Borrowed DAG with `{imm}` closure, flat `&`, `named[...]`, and `spread`
    var scale = 3

    def _mul_scale(x: Int) {imm scale} -> Int:
        return x * scale

    var s_in = named["ingest"](fn_stage(_inc))
    var s_a = named["double"](fn_stage(_dbl))
    var s_b = named["square"](fn_stage(_sq))
    var s_c = named["scale"](stage[Int, Int](_mul_scale))
    var dag = s_in | (s_a & s_b & s_c) | named["merge"](spread(_sum3))

    # 2. Explicit `group(...)` produces Tuple[Tuple[Int, Int], Int]
    var pair_ab = s_a & s_b
    var grouped = (group(pair_ab) & s_c) | fn_stage(_pack_grouped)

    # 3. Combinators: identity, select, zip_stages, branch, map, reduce, map_reduce
    var keep_and_dbl = (identity[Int]() & s_a) | select[1, Int, Int]()
    var zipped = zip_stages(s_in, s_b) | spread(_add2)
    var routed = branch(_is_even, s_a, s_b)
    var mapped_then_reduced = map_stage(s_b, min_chunk=16) | reduce_stage(
        0, _add2, min_chunk=16
    )
    var fused_mr = map_reduce_stage(s_b, 0, _add2, min_chunk=16)

    # 4. Value-owning factory + owned closure + owned_group
    var factory_pipe = make_owned_pipeline()
    var bias = 10

    def _add_bias(x: Int) {imm bias} -> Int:
        return x + bias

    var owned_closure_pipe = owned(owned_stage[Int, Int](_add_bias)) | owned(
        Fn(_dbl)
    )
    var og = (
        owned_group(owned(Fn(_dbl)) & owned(Fn(_sq))) & owned(Fn(_inc))
    ) | owned(Fn(_pack_grouped))

    var items: List[Int] = [1, 2, 3, 4]

    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        # 4 -> 5 -> (10, 25, 15) -> 50 (single rt[].compute entry!)
        assert_equal(dag.run(rt[], 4), 50)
        # 4 -> ((8, 16), 12) -> 800 + 160 + 12 = 972
        assert_equal(grouped.run(rt[], 4), 972)
        assert_equal(keep_and_dbl.run(rt[], 7), 14)
        assert_equal(zipped.run(rt[], (10, 5)), 11 + 25)
        assert_equal(routed.run(rt[], 6), 12)
        assert_equal(routed.run(rt[], 5), 25)
        assert_equal(mapped_then_reduced.run(rt[], items), 30)
        assert_equal(fused_mr.run(rt[], items), 30)
        assert_equal(factory_pipe.run(rt[], 9), 20)
        assert_equal(owned_closure_pipe.run(rt[], 5), 30)
        assert_equal(og.run(rt[], 4), 8 * 100 + 16 * 10 + 5)
```

---

## 3. Compile-Time Evaluation (`perno_compute.pipeline.compt`)

`perno_compute.pipeline.compt` encodes the entire pipeline DAG directly into zero-sized `ComptStage` types (`TrivialRegisterPassable`, `0` runtime graph memory):

- **`F[fn]`** (`Function[fn]()`): Wraps a stateless `def(In) thin -> Out` function.
- **`Unit[fn]`** (`ComptUnit[fn]`): Wraps a void `def() thin` function (`NoneType -> NoneType`).
- **`Id[T]`** (`ComptId[T]`): Zero-sized identity pass-through (`T -> T`).
- **`Spread[fn]`** (`ComptSpread[fn]`): Unpacks a flat `Tuple` into positional arguments (uses comptime-safe pack dispatch for arities `1..8` when `__is_run_in_comptime_interpreter`, and `_call_unpacked_tuple` at runtime).
- **`group(stage)`** (`compt_group(stage)`): Opaque `Group` wrapper preserving nested tuples across `&` and emitting visual subgraphs in Mermaid/DOT.

Every composed `ComptStage` supports **dual compile-time & parallel Heartbeat execution** from one definition:

1. **Compile time**: `comptime VAL = pipe.comptime_run[x]` evaluates sequentially via `run_sequential` so `comptime assert` validates pipeline math and invariants during compilation.
2. **Runtime**: `pipe.run(rt[], x)` (or `compt_rt_run`, `pipe.run(ctx, x)`, `pipe.run_traced(rt[], x)`) executes the exact same DAG in parallel on Perno's Heartbeat compute pool via a single `rt[].compute(...)` front-door entry, automatically labeling nodes and trace spans with real Mojo function names via `std.reflection.get_function_name`.

```mojo
from std.testing import assert_equal

from perno import Runtime, RuntimeConfig
from perno_compute.pipeline.compt import F, Id, Spread, Unit, group


def _inc(x: Int) -> Int:
    return x + 1


def _dbl(x: Int) -> Int:
    return x * 2


def _sq(x: Int) -> Int:
    return x * x


def _add10(x: Int) -> Int:
    return x + 10


def _sum3(a: Int, b: Int, c: Int) -> Int:
    return a + b + c


def _pack_nested(v: Tuple[Tuple[Int, Int], Int]) -> Int:
    return v[0][0] * 100 + v[0][1] * 10 + v[1]


def _noop():
    pass


# Entire parallel diamond encoded in the type system:
comptime diamond = F[_inc] | (F[_dbl] & F[_sq] & F[_add10]) | Spread[_sum3]
comptime grouped = (group(F[_dbl] & F[_sq]) & F[_add10]) | F[_pack_nested]
comptime keep_pair = Id[Int] & F[_dbl]
comptime void_seq = Unit[_noop] | Unit[_noop]

# Evaluated completely at compile time:
comptime CT_DIAMOND = diamond.comptime_run[4]  # 4 -> 5 -> (10, 25, 15) -> 50
comptime CT_GROUPED = grouped.comptime_run[4]  # ((8, 16), 14) -> 974
comptime CT_PAIR = keep_pair.comptime_run[7]  # (7, 14)


def main() raises:
    comptime assert CT_DIAMOND == 50
    comptime assert CT_GROUPED == 974
    comptime assert CT_PAIR[0] == 7 and CT_PAIR[1] == 14

    _ = void_seq.run_sequential(None)
    # Executed in parallel on Heartbeat at runtime (single rt[].compute entry):
    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        assert_equal(diamond.run(rt[], 4), CT_DIAMOND)
        assert_equal(grouped.run(rt[], 4), CT_GROUPED)
```

---

## 4. Static Introspection (`perno_compute.introspect` & `perno.introspect`) & Zero-Cost `Tracing`

### 4.1 Static Topology Metrics & Mermaid / Graphviz DOT Export

Every runtime `Stage` and compile-time `ComptStage` carries four compile-time structural constants (`0 B` runtime storage, `0 ns` runtime cost unless called):

- **`NODE_COUNT`**: Total leaf/operation nodes (`Branch` adds `+1` for its decision node; `MapReduce` adds `+1` for its fused reduction node).
- **`DEPTH`**: Critical path length (sums across `|`, takes `max` across `&`).
- **`MAX_FANOUT`**: Maximum simultaneous parallel branch width (sums across `&`/`Zip`, takes `max` across `|`).
- **`GROUP_COUNT`**: Count of explicit `group(...)` / `owned_group(...)` wrappers.

`perno_compute.introspect` (DAG introspection & tracing) and core `perno.introspect` (live fiber & pull-only runtime metrics) export:
- **Static DAG Introspection (`perno_compute.introspect`)**: `GraphStats`, `graph_stats(dag)`, `to_mermaid(dag)`, `to_dot(dag)`, and zero-cost `Tracing`/`rt_run_traced` (also available as methods `.stats()`, `.to_mermaid()`, `.to_dot()`):
  - `to_mermaid()` emits a `flowchart LR` diagram with `subgraph g0["..."]` blocks for `Group` / `Map` / multi-node `Named` stages and diamond `{"Branch (...)"}` decision nodes.
  - `to_dot()` emits a Graphviz `digraph PernoPipeline` (`rankdir=LR;`) with `subgraph cluster_0` blocks and `[shape=diamond]` decision nodes.
- **Live Fiber & Pull-Only Runtime Telemetry (core `perno.introspect` / `perno.introspect.metrics`)**:
  - `dump_executor_fibers(exec, writer)` / `FiberSnapshot` for live suspended-fiber inspection.
  - Pull-only zero-hot-path-cost telemetry snapshots: `snapshot_runtime(rt)` → `RuntimeMetricsSnapshot`, `snapshot_shard(shard)` → `ShardMetricsSnapshot`, and `snapshot_proactor(proactor)` → `ProactorStatsSnapshot` (reading existing proactor/shard/slab/timer/stall counters on demand via compile-time `comptime if` backend dispatch).
  - Stack-resident, zero-allocation **`HdrLatencyHistogram`** supporting open-loop `record_open_loop(scheduled_ns, completed_ns)` (eliminating coordinated omission) and lock-free `merge()` across per-shard histograms.

### 4.2 Zero-Cost `PipelineExecutor` & `IS_TRACING` Policy

All execution and instrumentation dispatch is resolved at compile time through `trait PipelineExecutor`:

| Executor | `IS_PARALLEL` | `IS_TRACING` | `UntracedExec` | Purpose |
| :--- | :---: | :---: | :---: | :--- |
| `InlineExecutor` | `False` | `False` | `InlineExecutor` | Deterministic sequential execution (`0` trace insns) |
| `HeartbeatExecutor[origin]` | `True` | `False` | `HeartbeatExecutor[origin]` | Parallel Heartbeat execution over borrowed `ComputeCtx` (`0` trace insns) |
| `TracingExecutor[Inner]` (`Tracing`) | `Inner.IS_PARALLEL` | `True` | `Inner.UntracedExec` | Wraps `InlineExecutor` or `HeartbeatExecutor`, capturing `CalibratedClock.now_ns()` spans |
| `BranchTracingExecutor[ctx_o, buf_o]` | `True` | `True` | `HeartbeatExecutor[ctx_o]` | Internal per-branch executor writing lock-free to a stack-resident `BranchTraceBuffer` |

#### Preserving Full Heartbeat Parallelism Inside `named[...](map_stage(...))`

`Stage` declares `comptime _USES_EXECUTOR: Bool = False` (set to `True` on `Sequence`, `Parallel`, `Zip`, `Branch`, `Map`, `Reduce`, `MapReduce`, and propagated through `Group`, `Owned`, and `Named`). When a 1-node executor-backed stage like `Map` or `Reduce` is wrapped in `named["my_map"](map_stage(...))` and run under a parallel tracing executor (`E.IS_TRACING and E.IS_PARALLEL`), `Named.run_with` obtains an untraced handle via `var uexec = exec.as_untraced()` (yielding a `HeartbeatExecutor` sharing the exact same `ComputeCtx`) and wraps `self.inner[].run_with(uexec, arg)` in a single `on_stage_start("my_map")` / `on_stage_end("my_map", t0)`. This guarantees:

1. Full multi-core Heartbeat chunk stealing inside `Map` / `Reduce` (even when nested inside `&` under `BranchTracingExecutor`), and
2. Exactly **one** cleanly named span (`"my_map"` / `"my_red"`) with no duplicate inner `"Map"` / `"Reduce"` span.

### 4.3 Lock-Free Per-Branch Stack Capture & Deterministic Post-Join Merge

When `Parallel` or `Zip` runs under `E.IS_TRACING == True`, Perno avoids mutexes, atomics, and false sharing on Heartbeat worker threads by allocating an array of `N` **`@align(128)` stack-resident `BranchTraceBuffer`s** (`INLINE_BRANCH_SPANS = 16` inline `TraceSpan` slots per branch, overflowing to a `List[TraceSpan]` only if a single branch records `> 16` nested spans):

```mermaid
flowchart LR
  P["Parent TracingExecutor (depth 0)"] -->|"stack alloc N x @align(128) BranchTraceBuffer"| FJ["Heartbeat fork_join"]
  FJ -->|"Branch 0 (worker wA)"| B0["BranchTracingExecutor -> buf[0] (0 locks, 0 atomics)"]
  FJ -->|"Branch 1 (worker wB)"| B1["BranchTracingExecutor -> buf[1] (0 locks, 0 atomics)"]
  FJ -->|"Branch 2 (worker wC)"| B2["BranchTracingExecutor -> buf[2] (0 locks, 0 atomics)"]
  B0 --> J["Join Barrier"]
  B1 --> J
  B2 --> J
  J -->|"deterministic order: buf[0], buf[1], buf[2]"| M["exec.merge_branch_spans -> TraceReport"]
```

- Every `TraceSpan` records `(stage: StaticString, start_ns: UInt64, end_ns: UInt64, worker_id: UInt16, depth: UInt16)` using `CalibratedClock.now_ns()`.
- Nested `&` inside `&` increments `trace_depth` (`0 -> 1 -> 2`), flushing inner branch buffers into their parent's `BranchTraceBuffer` via `flush_into_buffer(...)`.
- With a pre-reserved `TracingExecutor(HeartbeatExecutor(ctx), capacity=16)`, an entire parallel traced run executes with **`alloc_spy == 0`**.
- `TraceReport.format_trace()` (and `Writable` `String(report)`) prints `PipelineTrace(spans=N, total=...ns, wall=...ns)` followed by depth-indented `[w<id>] <stage>: <dur>ns` lines.

### 4.4 Verified `-O3` ARM64 ASM 100% DCE Proof

Audited via `mojo build -O3 --emit=asm` on Apple Silicon (`arm64-apple-darwin`) for `F[_inc] | (F[_dbl] & F[_sq] & F[_add10]) | Spread[_sum3]`:

| Probe Function | `-O3` ARM64 Insns | Clock / Trace Insns | Verification Result |
| :--- | :---: | :---: | :--- |
| Direct hand-written arithmetic (`probe_direct`) | **`5`** | **`0`** | Baseline (`add`/`madd`/`add`/`add`/`ret`) |
| `InlineExecutor` runtime DAG (`probe_inline_pipe`) | **`5`** | **`0`** | **Byte-identical** to direct arithmetic |
| `perno_compute.pipeline.compt` (`probe_compt_pipe`) | **`5`** | **`0`** | **Byte-identical** to direct arithmetic |
| Untraced `HeartbeatExecutor` (`probe_hb_untraced`) | **`42`** | **`0`** | **0 `CalibratedClock` / `cntvct_el0` / `BranchTraceBuffer` insns** |
| Traced `TracingExecutor(HeartbeatExecutor)` (`probe_hb_traced`) | `628` | Present | Full lock-free per-branch span capture active only when opted in |

### 4.5 Runnable Example: Introspection, Mermaid/DOT & Lock-Free Parallel Tracing

```mojo
from std.testing import assert_equal, assert_true

from perno import Runtime, RuntimeConfig
from perno_compute.introspect import (
    GraphStats,
    Tracing,
    graph_stats,
    rt_run_traced,
    to_dot,
    to_mermaid,
)
from perno_compute.pipeline import (
    HeartbeatExecutor,
    InlineExecutor,
    fn_stage,
    group,
    named,
    spread,
)


def _inc(x: Int) -> Int:
    return x + 1


def _dbl(x: Int) -> Int:
    return x * 2


def _sq(x: Int) -> Int:
    return x * x


def _add10(x: Int) -> Int:
    return x + 10


def _sum3(a: Int, b: Int, c: Int) -> Int:
    return a + b + c


def main() raises:
    # Compile-time IS_TRACING verification:
    comptime assert not InlineExecutor.IS_TRACING
    comptime assert not HeartbeatExecutor[MutUntrackedOrigin].IS_TRACING
    comptime assert Tracing[InlineExecutor].IS_TRACING

    var s_in = named["ingest"](fn_stage(_inc))
    var s_a = named["double"](fn_stage(_dbl))
    var s_b = named["square"](fn_stage(_sq))
    var s_c = named["plus10"](fn_stage(_add10))
    var s_out = named["merge"](spread(_sum3))

    var dag = s_in | (s_a & s_b & s_c) | s_out

    # Compile-time structural metrics (0 runtime cost):
    comptime DTypeDag = type_of(dag)
    comptime assert DTypeDag.NODE_COUNT == 5
    comptime assert DTypeDag.DEPTH == 3
    comptime assert DTypeDag.MAX_FANOUT == 3
    comptime assert DTypeDag.GROUP_COUNT == 0
    assert_equal(graph_stats(dag), GraphStats(5, 3, 3, 0))

    # Static Mermaid and Graphviz DOT exports:
    var mmd = to_mermaid(dag)
    var dot = to_dot(dag)
    assert_true("flowchart LR" in mmd and "ingest" in mmd)
    assert_true("digraph PernoPipeline {" in dot and "merge" in dot)

    # Single front-door parallel traced run:
    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        var out, report = rt_run_traced(rt[], dag, 4)
        assert_equal(out, 50)
        assert_equal(report.span_count(), 5)
        assert_equal(String(report.spans[0].stage), "ingest")
        assert_equal(String(report.spans[4].stage), "merge")
        assert_equal(Int(report.spans[1].depth), 1)  # parallel branch depth
        assert_true("PipelineTrace(spans=5" in report.format_trace())
```

---

## 5. `perno_compute.simd` Register-Fused SIMD Compute

`perno_compute.simd` lives in the standalone **Option A** sibling package [`perno_compute/`](../perno_compute/README.md) and fuses arbitrary elementwise SIMD chains directly in hardware vector registers, tiling them across Perno's Heartbeat compute pool over `DisjointSpan[T]`—with **zero intermediate memory buffers** and **`alloc_spy == 0`** on all span APIs. Portable SIMD byte scanners (`validate_utf8`, `memchr`, `memrchr`, `find_crlf`, `find_crlf_crlf`, `find_subslice`, `ascii_to_lower`, `ascii_to_lower_in_place`) live in core `perno.bytes` (with compatible re-export wrappers in `perno_compute.simd`).

### 5.1 `SimdKernel`, `BinarySimdKernel`, Hardware FMA Fusion & Built-In Kernels

Every unary kernel conforms to `trait SimdKernel(Copyable, Deinitable)` declaring `comptime dtype: DType`, `comptime out_dtype: DType = Self.dtype`, and `def apply[width: SIMDLength](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]`. Chaining `k1 | k2` (or fluent `.with_scale(...)` / `.with_bias(...)` / `.with_linear(...)` / `.clamp(...)` / `.cast[dst_dt]()`) builds a `FusedSimd[K1, K2]` that evaluates `k2.apply(k1.apply(v))` inside SIMD registers—and **`ScaleSimd | BiasSimd`** (as well as `ScaleSimd.bias(offset)` / `.with_bias(offset)`) fuses directly into hardware FMA **`LinearSimd[dt]`** at compile time!

| Kernel / Primitive (`from perno_compute.simd import ...`) | Elementwise / Span Formula | Notes |
| :--- | :--- | :--- |
| **`ScaleSimd[dt](scale)`** / **`BiasSimd[dt](bias)`** | `v * scale` / `v + bias` | `TrivialRegisterPassable`; `ScaleSimd \| BiasSimd` auto-fuses to `LinearSimd` |
| **`LinearSimd[dt](scale, bias)`** | `v.fma(scale, bias)` (floats) / `v * scale + bias` (ints) | True IEEE-754 hardware FMA (`fmla`/`fmadd`) for floating-point dtypes |
| **`ClampSimd[dt](lo, hi)`** | `v.clamp(lo, hi)` | Inclusive bounds `[lo, hi]` |
| **`CastSimd[in_dt, out_dt]()`** | `v.cast[out_dt]()` | Cross-dtype transitions (`Float32 -> Float64`, `Int32 -> Float32`, `UInt8 -> Float64`, etc.) |
| **`SimdFn[func]()`** | `func[width](v)` | Zero-sized wrapper lifting any `def[w: SIMDLength](SIMD[in_dt, w]) thin -> SIMD[out_dt, w]` |
| **`FusedSimd[K1, K2]`** (`k1 \| k2`) | `k2.apply(k1.apply(v))` | Arbitrarily deep register-fused chains; also fuses `ParSpanStage \| ParSpanStage` |
| **Binary Kernels (`BinarySimdKernel`)** | `AddSimd`, `SubSimd`, `MulSimd`, `MinSimd`, `MaxSimd`, `AxpySimd(alpha)`, `BinarySimdFn[func]` | Two-input register-fused vector ops executed via `ZipSpanStage` / `zip_with(kernel)` / `axpy(...)` |
| **Fused Reductions, Compaction & Prefix Scan** | `simd_sum`, `simd_min`, `simd_max`, `simd_dot`, `simd_l2_norm`, `simd_variance_welford`, `filter_span`, `simd_prefix_sum`, `simd_prefix_sum_inplace` | 4×-unrolled register-accumulated reductions (single-thread and `Runtime` parallel), branchless `filter_span` stream compaction, numerically stable Welford variance / L2 norm, and single-thread + multi-core parallel inclusive prefix scan |
| **SIMD Byte Scanners** *(canonical in `perno.bytes`)* | `memchr`, `find_crlf`, `find_crlf_crlf`, `ascii_to_lower_inplace` *(delegating to `perno.bytes`; plus `validate_utf8`, `memrchr`, `find_subslice`, `ascii_to_lower` in `perno.bytes`)* | Vectorized protocol framing & HTTP header helpers (`examples/http_server.mojo` and `examples/ai_sse_gateway.mojo` import `perno.bytes.find_crlf_crlf`) |

**Portable SIMD Lane Width**: `simd_kernel_width[K]()` (and `simd_binary_width[K]()`) chooses `min(simd_width_of[K.dtype](), simd_width_of[K.out_dtype]())` so widening or narrowing `CastSimd` chains fit cleanly in hardware vector registers without register spilling on any target CPU.

### 5.2 Compile-Time Dtype Safety

- **Chain compatibility**: Both `SimdKernel.__or__`, `FusedSimd.__init__`, `fused_simd`, and `ParSpanStage.__or__` enforce `comptime assert K1.out_dtype == K2.dtype`. Chaining `ScaleSimd[DType.float32](2.0) | BiasSimd[DType.float64](1.0)` fails at compile time.
- **In-place safety**: All in-place methods (`apply_inplace`, `apply_disjoint_inplace`, `run_inplace`, `run_disjoint_inplace`) carry `where Self.K.dtype == Self.K.out_dtype`, rejecting dtype-changing kernels like `CastSimd[DType.float32, DType.float64]()` at compile time.

### 5.3 Cache-Tiled, 4×-Unrolled `ParSpanStage` & `ZipSpanStage` Execution Modes

`par_span(kernel, tile_size=DEFAULT_SIMD_TILE_SIZE)` creates a `ParSpanStage[K]` (and `zip_with(binary_kernel, tile_size=...)` creates a two-input `ZipSpanStage[K]`) with default **`DEFAULT_SIMD_TILE_SIZE = 4096`** elements (`16 KiB/stream` for `Float32`, `32 KiB/stream` for `Float64`, keeping input + output streams L1-cache-resident). Inside every tile, `_exec_tile_spans` / `_exec_tile_inplace` snapshots `kernel.copy()` into a local value (letting LLVM prove non-aliasing with `out_ptr` and hoist every scalar constant into SIMD registers) and invokes 4×-unrolled `std.algorithm.vectorize[simd_kernel_width[K]()]`, handling arbitrary odd tail lengths and unaligned slices safely.

| Execution Mode | Out-of-Place (Zero-Copy `0` Allocs) | In-Place (`dtype == out_dtype`, `0` Allocs) | `List` Convenience Overloads |
| :--- | :--- | :--- | :--- |
| **Sequential inline** | `stage.apply_spans(Span(inp), MutSpan(out))` / `apply_disjoint(Span(inp), ds)` | `stage.apply_inplace(MutSpan(buf))` / `apply_disjoint_inplace(ds)` | `stage(inp)` / `stage.apply(inp)` / `stage.apply_inplace(list)` |
| **Inside `ComputeCtx`** | `stage.run_spans(ctx, Span(inp), MutSpan(out))` / `run_disjoint(ctx, ...)` | `stage.run_inplace(ctx, MutSpan(buf))` / `run_disjoint_inplace(ctx, ds)` | `stage.run(ctx, inp)` / `stage.run_inplace(ctx, list)` |
| **Multi-core `Runtime`** | `stage.run_spans(rt[], Span(inp), MutSpan(out))` / `run_disjoint(rt[], ...)` | `stage.run_inplace(rt[], MutSpan(buf))` / `run_disjoint_inplace(rt[], ds)` | `stage.run(rt[], inp)` / `stage.run_inplace(rt[], list)` |

- On `ComputeCtx`, tiles divide recursively via `DisjointSpan.split_at(mid)` + `ctx.join_recurse`.
- On `Runtime`, tiles dispatch via `rt.parallel_for_chunks(0, num_tiles, 1, ...)`—automatically inheriting Perno's Apple Silicon P-core QoS (`LD-4`) and Linux CPU affinity.
- Fusing two stages (`par_span(k1, tile_size=64) | par_span(k2, tile_size=32)`) merges them into one single-pass `ParSpanStage[FusedSimd[K1, K2]]` using `min(t1, t2)` as the tile size.

### 5.4 Verified `-O3` Register-Fusion ASM Proof

For the 5-stage cross-dtype chain:

<!-- doc-test: fragment -->
```mojo
var deep_k = (
    ScaleSimd[DType.float32](2.5)
    | BiasSimd[DType.float32](-3.0)
    | ClampSimd[DType.float32](-5.0, 20.0)
    | SimdFn[_square_f32]()
    | CastSimd[DType.float32, DType.float64]()
)
```

- **Apple Silicon ARM64 (`-O3 --emit=asm`)**: Compiles to a **single 11-instruction NEON loop** (`ldr d7`, `fmla.2s`, `fminnm.2s`, `fmaxnm.2s`, `fmul.2s`, `fcvtl v7.2d, v7.2s`, `str q7`, plus loop induction/branch) with **all scalar constants hoisted into SIMD registers** (`0` constant reloads inside the loop, `0` intermediate buffers, identical on both inline and parallel `ComputeCtx` workers).
- **Linux `x86_64` (`-O3 --emit=asm`)**: Cross-compiles to a single fused vector loop (`mulps` / `addps` / `minps` / `maxps` / `cvtps2pd`) with zero intermediate materialization.
- **Zero-allocation & edge safety**: Verified in `tests/test_simd.mojo` with `alloc_spy == 0` across inline, `ComputeCtx`, and live 4-shard `Runtime` runs over odd/tail/tile-straddling lengths (`0, 1, 3, 7, 13, 15, 16, 17, 63, 64, 65, 1023, 65537`) and unaligned odd-offset slices bordered by `NaN` guard bands.

### 5.5 Runnable Example: 5-Stage Fused SIMD + Custom Kernel on `Runtime`

```mojo
from std.collections import List, MutSpan, Span
from std.math import abs
from std.testing import assert_true

from perno import Runtime, RuntimeConfig
from perno_compute.simd import (
    BiasSimd,
    CastSimd,
    ClampSimd,
    LinearSimd,
    ScaleSimd,
    SimdFn,
    SimdKernel,
    par_span,
)


def _square_f32[w: SIMDLength](v: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    return v * v


@fieldwise_init
struct ShiftF32(Copyable, Movable, SimdKernel, TrivialRegisterPassable):
    comptime dtype: DType = DType.float32
    comptime out_dtype: DType = DType.float32
    var delta: Float32

    @inline(.always)
    def apply[
        width: SIMDLength
    ](self, v: SIMD[Self.dtype, width]) -> SIMD[Self.out_dtype, width]:
        return v + self.delta


def main() raises:
    comptime N = 16_385  # Odd tail length exercising SIMD + scalar tail
    var inp = List[Float32](capacity=N)
    var out = List[Float64](capacity=N)
    for i in range(N):
        inp.append(Float32((i % 101) - 50) * Float32(0.25))
        out.append(0.0)

    # 5-stage register-fused chain: Float32 -> Float64 in one pass, 0 temp buffers
    var fused_k = (
        ScaleSimd[DType.float32](2.5)
        | BiasSimd[DType.float32](-3.0)
        | ClampSimd[DType.float32](-5.0, 20.0)
        | SimdFn[_square_f32]()
        | CastSimd[DType.float32, DType.float64]()
    )
    var stage_oop = par_span(fused_k)

    # In-place same-dtype kernel combining custom SimdKernel + IEEE-754 FMA LinearSimd
    var inplace_stage = par_span(
        ShiftF32(1.0) | LinearSimd[DType.float32](2.0, -0.5)
    )
    var buf = inp.copy()

    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        # Zero-copy Span -> MutSpan (alloc_spy == 0)
        stage_oop.run_spans(rt[], Span(inp), MutSpan(out))
        # Zero-copy in-place MutSpan (alloc_spy == 0)
        inplace_stage.run_inplace(rt[], MutSpan(buf))

    # Spot-check fused math at index 0 and tail index N - 1:
    for idx in [0, N - 1]:
        var y = inp[idx] * Float32(2.5) + Float32(-3.0)
        if y < Float32(-5.0):
            y = Float32(-5.0)
        elif y > Float32(20.0):
            y = Float32(20.0)
        assert_true(abs(out[idx] - Float64(y * y)) < 1e-4)
        var ip_exp = (inp[idx] + Float32(1.0)) * Float32(2.0) - Float32(0.5)
        assert_true(abs(buf[idx] - ip_exp) < 1e-5)
```

---

## Behavioral Notes & Best Practices

- **Always enter `Runtime` once per DAG**: Prefer `dag.run(rt[], x)` / `rt_run(rt[], dag, x)` over wrapping individual stages in separate `rt[].compute(...)` calls. Inside `ComputeCtx`, prefer `dag.run(ctx, x)` or `par_span_stage.run_spans(ctx, ...)`.
- **Zero-alloc SIMD hot paths**: Use `run_spans` / `run_disjoint` / `run_inplace` / `apply_spans` over pre-allocated `Span`/`MutSpan`/`DisjointSpan` buffers for strictly `0` heap allocations; use the `List` overloads (`stage(inp)` / `stage.run(rt[], inp)`) when allocating a fresh result `List` is convenient.
- **Borrowed vs. owned compute pipelines**: Borrowed stages (`fn_stage`, `stage`, `group`, `named`) hold immutable `Pointer`s with zero copies so one stage can be shared across multiple graphs; use `owned(...)`, `owned_stage(...)`, and `owned_group(...)` whenever returning a pipeline from a factory function.
- **Zero-cost tracing discipline**: Leave `InlineExecutor` / `HeartbeatExecutor` (`IS_TRACING = False`) on production hot paths so `comptime if E.IS_TRACING:` eliminates 100% of clock reads and trace buffers; wrap with `rt_run_traced` or a pre-reserved `TracingExecutor` only when profiling or exporting traces.

---

## See Also

- [README](../README.md) — Quickstarts, runnable examples (`examples/ergonomic_pipelines.mojo`, `examples/parallel_quicksort.mojo`, `examples/parallel_analytics.mojo`), and full benchmark highlights
- [Layer-0 P2300 & Linear Safety](layer0-p2300-and-linear-safety.md) — Zero-vtable P2300 senders, Layer-0 `|` / flat `&` / `group` algebra, and linear `not Deinitable` `BufLease`/`InFlightOp`
- [Fibers, Resilience & DST](fibers-resilience-and-dst.md) — Layer-1 stackful fibers (`FiberExecutor`/`IoGroup`/`Closing*`), zero-TLS `perno.resilience`, and `SimProactor` deterministic simulation testing
- [Memory, Packaging & GPU](memory-packaging-and-gpu.md) — Hybrid `SlabAllocator[STATS]`, `TimingWheel`, `pixi-build-mojo`/`.mojoc` packaging, and optional last-layer `perno_gpu`
- [DESIGN.md](../DESIGN.md) — Full living architecture specification, ABI tables, and optimization history
