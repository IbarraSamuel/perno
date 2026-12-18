# Perno

**Perno** is a fast, safe, and robust thread-per-core, zero-allocation async I/O and compute runtime written in pure Mojo 1.3 — built as a low-level runtime foundation for building web frameworks, RPC services, and network/data systems on top (not a web framework itself).

**Priority Hierarchy**: `1. Speed → 2. Safety → 3. Robustness → 4. Ease of use`

- **Zero-allocation execution core**: Layer-0 P2300 senders (`|` sequential, flat `&` parallel, `group(...)` / `.grouped()` nested, `PinnedSlot.connect_sender`) and linear `not Deinitable` `BufLease` / `InFlightOp` / `Closing*` (`ClosingTempFile`) handles that prevent buffer UAF, forgotten cancellations, orphan temp files, `!Send` `LocalRc` leaks, and linear leaks at compile time (**37/37** compile-fail guards).
- **Ergonomic Layer-1 fibers, unified `Io`, full Unix I/O & deterministic simulation**: One-line `perno.run` / `perno.sim_run`, shard-persistent `StackPool` (inline `64 KiB` + `256 KiB` fast paths, configurable `warm_watermark_256k`) & cooperative `CoreShard.run_loop` fibers (`7.10–7.17 ns` switch, `24.66 ns` spawn+run+recycle, `PERNO_FIBER_LINK_CALLER_FP=1`), 16B type-erased `AnyIo` (`perno.spi`), slab-backed zero-alloc `IoGroup` & `TcpStream.into_split(io)`, generalized `ShardedTcpListener` / 5-arg `serve_all_shards` / `serve_service_all_shards` (`MakeService` + `on_shard_shutdown`), `Runtime.dump_diagnostics()` / `SIGUSR1` / `drain()` wedged-fiber diagnostics, unified `trait Io` (`io_shard_id`, `io_wall_now_ns`, `io_fill_random`, `io_*_with`, `io_try_recv`, `io_poll_{readable,writable}`, `io_fstat`, `io_openat`, dirfd `io_unlinkat`, `io_canonicalize`), full IPv4/IPv6 (`SockAddr.{ipv4_bits,ipv4_octets,ipv6_octets,unmap_ipv4,is_loopback,is_ip_literal}` + zero-alloc `CidrRange`)/Unix (`SCM_RIGHTS` + `AsyncWriteVectored`)/`AsyncDnsResolver` (`resolve_host_with`)/batch UDP (`recvmmsg`/`sendmmsg`)/vectored & stoppable TCP (`write_chain_with`)/TOCTOU-free `File.{open_dir,open_at,create_unique_at,metadata}` + `OpenOptions.create_new(0o600)` (`O_EXCL`/`AT_REMOVEDIR`) + linear `ClosingTempFile` + dirfd `remove_file_at` + off-reactor `canonicalize` + bounded `sendfile_to`/OOM-capped `BufReader`/event-driven subprocesses & async stdio, `!Send` `LocalRc` + `TimeoutStopGuard` + fiber-native sync primitives + `SpinLock` + compiler-barriered `perno.spi.{constant_time_eq,secure_zero}`, zero-TLS resilience (`retry`/`CircuitBreaker`/`TokenBucket.check`/`GcraRateLimiter.{check,remaining,reset_after_ns}`/`RateLimitDecision`/`Bulkhead`/`hedged_race`/generic-error `timeout[E]` over `io.io_now_ns()`), `HdrLatencyHistogram.{sum_ns,count_le_ns}`, upgraded `perno.bytes` (`BytesBatch`, `BytesMut: Writer`, `BytesSlabPool`, `BufChain`, portable SIMD UTF-8 & byte scanners), canonical `perno.service`, and `SimProactor` / `SimWorld` / `SimShardWorld` crash-consistent DST (incl. `O_EXCL -> IoError.EXIST`).
- **Single-runtime parallel compute & standalone `perno_compute/`**: Lock-free Chase-Lev Heartbeat fork-join (`0.90–0.91 ns` unpromoted split, `0.48–0.52 µs` `Runtime.compute()` RTT, `4.12×–4.26×` 4-core Tree-Sum, NUMA first-touch & `TaskPriority`), zero-FD `ComputePool`, and standalone Option-A sibling package **`perno_compute/`** (`perno_compute.pipeline` DAGs incl. fallible `TryStage`/`TryReduce`/`TryMapReduce` + `on_compute` + `comptime_run`, `perno_compute.introspect` Mermaid/DOT/zero-cost `Tracing`, and `perno_compute.simd` FMA-fused unary/binary kernels, `filter_span`, parallel `simd_prefix_sum`, `simd_l2_norm`, `simd_variance_welford`).

---

## Choosing Your Layer

Perno partitions its API into three explicit stability tiers — **Tier 1 (`perno`, 53/55 allowlisted symbols)**, **Tier 2 (`perno.spi`)**, and **Tier 3 (`perno.experimental`)** (see [`COMPATIBILITY.md`](COMPATIBILITY.md)) — alongside `DefaultProactor` (`KqueueProactor` on macOS, `IoUringProactor` on Linux), which is the default type parameter on `Runtime`, `CoreShard`, `FiberExecutor`, `FiberIo`, and `ProactorIo`. Core opt-in **Option B** submodules (`perno.introspect`, `perno.resilience`, `perno.bytes`, `perno.service`) have zero hot-path overhead when unused; standalone **`perno_compute/`** (compute DAG pipelines, DAG introspection & register-fused numeric SIMD) and optional deferred last-layer **`perno_gpu/`** are separate **Option A** sibling packages.

| Layer / Mode | Entry Points | Best For | Overhead / Trade-off |
| :--- | :--- | :--- | :--- |
| **Layer 1: Stackful Fibers (`Io` + `IoGroup` + `Runtime`)** *(Recommended default)* | `perno.run(...)`, `with Runtime(...) as rt: rt.run_fiber(...)` / `rt.serve_all_shards(...)` / `rt.serve_service_all_shards(...)`, `ShardedTcpListener` & 16B `AnyIo` (`perno.spi`), `FiberExecutor(shard).run_fiber(...)`, `IoGroup.for_io(io)` / `with io.scope() as g:`, `Closing*` (`[]`-free `*Handle` views), `TcpStream.into_split(io)`/`read_with`/`write_with`/`write_chain_with`/`writev`, `UnixStream` (`SCM_RIGHTS`, `AsyncWriteVectored`), `AsyncDnsResolver` (`resolve_host_with`), `UdpSocket` (batch `recvmmsg`/`sendmmsg`), `File.{open_dir,open_at,metadata}`/`canonicalize`/`sendfile_to`, `BufReader` (`max_bytes`), `Command`/`async_stdin`/`stdout`/`stderr`, `LocalRc`, `TimeoutStopGuard`, `AsyncMutex`/`AsyncRwLock`/`AsyncSemaphore`/`Notify`/`Watch`/`Broadcast`/`BoundedChannel`, `Interval` | Multi-shard network servers, RPC clients, file/UDP/subprocess services, structured concurrency, and protocols written once as `def proto[I: Io](mut io: I)` | `24.7 ns` spawn+run+recycle, `7.17 ns` switch, shard-persistent `StackPool` (`64 KiB` + `256 KiB` inline fast paths), slab-backed zero-alloc `IoGroup` & `into_split`, O(1) reaping, sequential `try`/`with`/loops |
| **Layer 0: P2300 Senders (`core` + `proactor` / `perno.spi`)** | `Just`, `Then`, `LetValue`, `WhenAllFlat`, `IoSelect`, `WithTimeout`, `WithStopToken`, `\|` / flat `&` / `group(...)` / `.grouped()`, `PinnedSlot.connect_sender`, `then`, `let_value`, `when_all`, `SleepSender`, `IntervalTickSender`, `RecvBufferedSender`, `SendSender`, `RecvFromSender`, `CoreShard.block_on` | Ultra-low-latency custom pipelines (e.g., pipelined HTTP/RESP parsers, zero-copy linear `BufLease` loops) where even a fiber stack is unnecessary | `0.414 ns` static fused / `2.359 ns` dynamic `OpState`, `128 B` pinned state, `0` allocs, zero vtables |
| **Parallel Compute (`Heartbeat` + `ComputePool` + `DisjointSpan`)** | `rt.compute(...)`, `ComputePool(compute_pool_config(...))`, `TaskPriority.{LATENCY, BACKGROUND}`, `rt.parallel_for(...)`, `rt.parallel_reduce(...)`, `DisjointSpan[T]`, `join_pure`, `join_recurse`, `join_recurse_raises`, `AsyncComputeSender` / `SpawnBlockingSender`, `oneshot_channel[SendInt]()` | CPU-bound fork-join divide-and-conquer (quicksort, tree reductions, range scans) co-scheduled on P-core shards or zero-FD `ComputePool` | `0.911 ns` unpromoted `join_pure`, `0.490 µs` `Runtime.compute` RTT, `4.12×–4.26×` 4-core scaling (`1.806 ms` med), NUMA-local Chase-Lev deque, `0` allocs |
| **Core Opt-In Submodules (Option B)** | `perno.bytes` (`Bytes`/`BytesBatch`/`try_mut`/`Hashable`, `BytesMut: Writer`/`writable_spare_span`/`reclaim_if_unique`, `BytesSlabPool`, `BufChain`, SIMD `validate_utf8`/`memchr`/`memrchr`/`find_crlf`/`find_crlf_crlf`/`find_subslice`/`ascii_to_lower`), `perno.service` (`Service`/`Layer`/`MakeService`/`SharedMakeService`/`LayeredMakeService`/`layer_for_shard`/`on_shard_shutdown`), `perno.resilience` (`Retry`/`JitteredRetryPolicy`/`CircuitBreaker`/`TokenBucket.check`/`GcraRateLimiter.{check,remaining,reset_after_ns}`/`RateLimitDecision`/`Bulkhead`/generic-error `timeout[E]`/`hedged_race`), `perno.introspect` (`RuntimeMetricsSnapshot`/`HdrLatencyHistogram.{sum_ns,count_le_ns}`/`dump_executor_fibers`) | Zero-copy protocol buffers & SIMD byte scanners, shard-aware zero-vtable middleware, real `StopToken` resilience, and live telemetry | `0` hot-path overhead when unused, `0` TLS (`LD-5`), included in `perno.mojoc` |
| **Standalone Sibling `perno_compute/` (Option A)** | `perno_compute.pipeline` (`\|`/`&`/`group`, `TryStage`, `TryReduce`/`TryMapReduce`, `on_compute`, `comptime_run`), `perno_compute.introspect` (`GraphStats`, `to_mermaid`, `rt_run_traced`), `perno_compute.simd` (`FusedSimd`, `ZipSpanStage`, `simd_sum`/`simd_dot`/`simd_l2_norm`/`simd_variance_welford`, `filter_span`, parallel `simd_prefix_sum`) | Single-entry Heartbeat compute DAGs, compile-time DAG evaluation, zero-cost tracing, and FMA-fused numeric SIMD pipelines | Separate `perno_compute.mojoc` package (keeps core `perno.mojoc` lean); `0` tracing/cancel insns when off |
| **Deterministic Simulation Testing (`SimProactor`, `SimWorld` & `SimShardWorld`)** | `perno.sim_run(...)`, `CoreShard[SimProactor](config=ProactorConfig(seed=..., sim_faults=SimFaultConfig.swarm(seed)))`, `perno.proactor.sim.SimWorld`, `perno.sched.sim_world.SimShardWorld` | Testing generic `def run_protocol[I: Io](mut io: I)` under 15 deterministic fault classes (incl. virtual DNS, symlinks/`canonicalize`, crash-consistent FS), partitions, multi-shard SPSC/MPSC latency, and virtual time | `0` instructions / `0 ns` overhead on `DefaultProactor` (`comptime if Self.P == SimProactor`) |

---

## Quickstart & Feature Examples

All 6 inline Mojo 1.3 examples below (plus `perno.run`, `perno.sim_run`, and three-tier exports) are CI-verified verbatim in [`tests/test_readme_quickstart.mojo`](tests/test_readme_quickstart.mojo) (`pixi run test-quickstart`, 10/10, `--Werror`).

### 1. Parallel Compute (`with Runtime`, `parallel_reduce`, & `Runtime.compute`)

```mojo
from perno import Runtime, RuntimeConfig
from perno.spi import ComputeCtx


def main() raises:
    var total: Int
    var checked: Int
    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:

        def _sum_chunk(lo: Int, hi: Int) -> Int:
            var acc = 0
            for i in range(lo, hi):
                acc += i
            return acc

        def _add(a: Int, b: Int) -> Int:
            return a + b

        total = rt[].parallel_reduce(0, 10_000, 0, _sum_chunk, _add)

        def _fork_join(mut ctx: ComputeCtx) {imm total} -> Int:
            def _left(mut c: ComputeCtx) {imm total} -> Int:
                return total // 2

            def _right(mut c: ComputeCtx) {imm total} -> Int:
                return total - total // 2

            var pair = ctx.join_pure(_left, _right)
            return pair[0] + pair[1]

        checked = rt[].compute(_fork_join)

    print("sum =", total, "checked =", checked)
```

**Why it matters:** Unpromoted `join_pure` splits cost `0.90–0.91 ns`, `Runtime.compute()` short-task RTT is `0.48–0.52 µs` (`0.490 µs` med), and 4-core Chase-Lev Heartbeat scaling reaches `4.12×–4.26×` on Tree-Sum (`1.806 ms` med / `1.786 ms` best micro; `539 QPS` med / `555 QPS` peak macro) and `3.28×–3.34×` on Quicksort (`240 QPS` med macro) with `0` hot-path allocations.

---

### 2. Async TCP Echo (`FiberExecutor.run_fiber` + `ClosingListener`/`ClosingStream`)

```mojo
from perno import (
    FiberIo,
    IoGroup,
    SockAddr,
    TcpListener,
    TcpStream,
)
from perno.spi import CoreShard, FiberExecutor


def main() raises:
    var shard = CoreShard()
    var exec = FiberExecutor(shard)

    def _echo_demo(mut io: FiberIo[]) raises -> Int:
        with TcpListener.bind(io, SockAddr.localhost(0)).closing(io) as listener:
            var addr = listener[].local_addr()
            var grp = IoGroup.for_io(io)
            var echoed = 0

            def _server(
                mut sio: FiberIo[],
            ) raises {var listener, mut echoed}:
                with listener[].accept(sio).closing(sio) as conn:
                    var rstream = conn[].recv_stream()
                    while case .some(var chunk) = rstream.next_scoped(sio):
                        with chunk^ as data:
                            echoed += conn[].send_all(sio, data)

            grp.spawn(io, _server)

            with TcpStream.connect(io, addr).closing(io) as client:
                _ = client[].send_all(io, "perno")
                var reply = List[UInt8](length=5, fill=UInt8(0))
                client[].recv_exact(io, Span(reply))

            grp^.wait_all_raising(io)
            return echoed

    var echoed = exec.run_fiber(_echo_demo)
    print("echoed bytes =", echoed)
```

**Why it matters:** Stackful fibers switch in `7.10–7.17 ns` (`24.66 ns` spawn+run+recycle), `Closing*` handles close automatically on scope exit, and `RecvStream.next_scoped` recycles linear `BufLease` buffers with `0` steady-state heap allocations.

---

### 3. Compute DAG Pipelines, `comptime_run`, Mermaid & Zero-Cost Tracing (`perno_compute.pipeline` + `perno_compute.introspect`)

```mojo
from perno import Runtime, RuntimeConfig
from perno_compute.introspect import rt_run_traced, to_mermaid
from perno_compute.pipeline import (
    ComptSpread,
    F,
    fn_stage,
    group,
    named,
    spread,
    stage,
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


def _pack(v: Tuple[Tuple[Int, Int], Int]) -> Int:
    return v[0][0] * 100 + v[0][1] * 10 + v[1]


def main() raises:
    # Compile-time DAG evaluation: 4 -> 5 -> (10, 25, 15) -> 50
    comptime ct_dag = (
        F[_inc] | (F[_dbl] & F[_sq] & F[_add10]) | ComptSpread[_sum3]
    )
    comptime CT_VAL = ct_dag.comptime_run[4]
    comptime assert CT_VAL == 50

    var scale = 3

    def _mul_scale(x: Int) {imm scale} -> Int:
        return x * scale

    var s_a = named["double"](fn_stage(_dbl))
    var s_b = named["square"](fn_stage(_sq))
    var s_c = named["scale"](stage[Int, Int](_mul_scale))
    var dag = (
        named["ingest"](fn_stage(_inc))
        | (s_a & s_b & s_c)
        | named["merge"](spread(_sum3))
    )
    var g_inner = s_a & s_b
    var grouped = (group(g_inner) & s_c) | fn_stage(_pack)

    var mermaid = to_mermaid(dag)

    var res: Int
    var grp_res: Int
    var trace_text: String
    with Runtime(RuntimeConfig(num_p_shards=2)) as rt:
        # Single `rt[].compute(...)` entry for the entire parallel Heartbeat DAG
        res = dag.run(rt[], 4)          # 5 -> (10, 25, 15) -> 50
        grp_res = grouped.run(rt[], 4)  # ((8, 16), 12) -> 972
        var traced = rt_run_traced(rt[], dag, 4)
        trace_text = traced[1].format_trace()

    print("comptime =", CT_VAL, "res =", res, "grouped =", grp_res)
    print(mermaid)
    print(trace_text)
```

**Why it matters:** `&` flattens tuples associatively while `group(...)` opts into nesting, `dag.run(rt[], x)` crosses `rt[].compute(...)` only once for the whole graph, and untraced runs compile away `100%` of tracing/clock code (`IS_TRACING=False`).

---

### 4. Register-Fused SIMD Compute (`perno_compute.simd` + `par_span`)

```mojo
from std.collections import MutSpan

from perno import Runtime, RuntimeConfig
from perno_compute.simd import BiasSimd, CastSimd, ClampSimd, ScaleSimd, par_span


def main() raises:
    comptime N = 16_385  # exercises vectorized tiles + scalar tail
    var inp = List[Float32](capacity=N)
    var out = List[Float64](length=N, fill=0.0)
    for i in range(N):
        inp.append(Float32(i % 20) - 5.0)

    # All 4 stages fuse in SIMD registers (single vector pass, 0 temp buffers)
    var simd_stage = par_span(
        ScaleSimd[DType.float32](2.5)
        | BiasSimd[DType.float32](-3.0)
        | ClampSimd[DType.float32](-5.0, 20.0)
        | CastSimd[DType.float32, DType.float64]()
    )

    with Runtime(RuntimeConfig(num_p_shards=4)) as rt:
        simd_stage.run_spans(rt[], Span(inp), MutSpan(out))

    print("out[0] =", out[0], "out[10] =", out[10], "out[19] =", out[19])
```

**Why it matters:** Consecutive `SimdKernel` stages fuse directly in SIMD registers (compiling a 5-stage chain to an 11-instruction NEON loop with `0` intermediate buffers), tiled across P-cores via `DisjointSpan` with `alloc_spy == 0`.

---

### 5. Zero-TLS Resilience & Deterministic Simulation Testing (`perno.resilience` + `SimProactor`)

```mojo
from perno import (
    Duration,
    FiberIo,
    IoError,
    StopToken,
)
from perno.spi import (
    CoreShard,
    FiberExecutor,
    ProactorConfig,
    SimProactor,
)
from perno.resilience import (
    RetryPolicy,
    fallback,
    hedged_race,
    retry,
    sleep_stoppable,
    timeout,
)


def main() raises:
    var shard = CoreShard[SimProactor](config=ProactorConfig(seed=UInt64(42)))
    var exec = FiberExecutor(shard)

    def _scenario(mut io: FiberIo[SimProactor]) raises -> Tuple[Int, Int, Int]:
        # Exponential backoff retry over virtual TimingWheel time
        def _flaky(
            mut sio: FiberIo[SimProactor], attempt: Int, tok: StopToken
        ) raises IoError -> Int:
            if attempt < 2:
                raise IoError.CONNREFUSED
            return 100 + attempt

        var r_val = retry(
            io,
            RetryPolicy.exponential(
                max_attempts=4,
                initial_backoff=Duration.ms(10),
                max_backoff=Duration.ms(50),
            ),
            _flaky,
        )

        # Timeout cancels a 30s hang in 20ms virtual time, then falls back
        def _slow_call(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            def _hang(
                mut iio: FiberIo[SimProactor], itok: StopToken
            ) raises IoError -> Int:
                sleep_stoppable(iio, Duration.secs(30), itok)
                return 1

            return timeout(sio, Duration.ms(20), _hang, tok)

        def _cached(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            return 777

        var fb_val = fallback(io, _slow_call, _cached)

        # Hedged race: backup fires at 15ms, wins in 5ms, cancels 30s primary
        def _primary(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            sleep_stoppable(sio, Duration.secs(30), tok)
            return 1

        def _backup(
            mut sio: FiberIo[SimProactor], tok: StopToken
        ) raises IoError -> Int:
            sleep_stoppable(sio, Duration.ms(5), tok)
            return 888

        var hr_val = hedged_race(io, _primary, _backup, Duration.ms(15))
        return (r_val, fb_val, hr_val)

    var out = exec.run_fiber(_scenario)
    var virtual_ms = shard.proactor_ref().virtual_now_ns // UInt64(1_000_000)
    print(
        "retry =",
        out[0],
        "fallback =",
        out[1],
        "hedged =",
        out[2],
        "virtual_ms =",
        virtual_ms,
    )
```

**Why it matters:** Every combinator propagates real `StopToken` cancellation with zero ambient TLS (`LD-5`), uses `TimingWheel` timers instead of OS thread sleeps, and simulates 30-second timeouts and retries deterministically in `< 1 ms` wall time on `SimProactor`.

---

### 6. Layer-0 Zero-Allocation P2300 Algebra & Hybrid `StatsSlabAllocator`

```mojo
from perno.spi import (
    CoreShard,
    Just,
    SlabAllocator,
    StatsSlabAllocator,
    group,
    then,
)


def _add1(var x: Int) -> Int:
    return x + 1


def _combine(var v: Tuple[Int, Int, Tuple[Int, Int]]) -> Int:
    return v[0] + v[1] + v[2][0] * v[2][1]


def main() raises:
    # Layer-0 P2300 zero-alloc sender algebra: `|` pipe, flat `&`, and `group(...)`
    var shard = CoreShard()
    var sender = (Just(10) | then(_add1)) & Just(20) & group(
        Just(3) & Just(4)
    ) | then(_combine)
    var result = shard.block_on(sender^)  # 11 + 20 + (3 * 4) = 43

    # Coexisting zero-overhead SlabAllocator() and opt-in StatsSlabAllocator()
    # in the same binary (and across .mojoc) without `-D PERNO_SLAB_STATS=1`
    var fast = SlabAllocator()
    var tracked = StatsSlabAllocator()

    guard case .some(fp) = fast.alloc[UInt64]() else:
        raise Error("fast alloc failed")
    guard case .some(tp) = tracked.alloc[UInt64]() else:
        raise Error("tracked alloc failed")
    fast.free_typed(fp)
    tracked.free_typed(tp)

    print(
        "l0 =",
        result,
        "fast_allocs =",
        fast.local_allocs(),
        "tracked_allocs =",
        tracked.local_allocs(),
        "tracked_frees =",
        tracked.local_frees(),
    )
```

**Why it matters:** Layer-0 P2300 pipelines run at `0.414 ns` static / `2.359 ns` dynamic `OpState` (`2.348 ns` best) with zero heap allocations, while hybrid `SlabAllocator[STATS]` lets production `SlabAllocator()` (`0` stat insns in `-O3` ASM) coexist with per-instance `StatsSlabAllocator()` telemetry.

---

## Deep-Dive Guides

All technical specifications, API details, ASM proofs, and architectural trade-offs live in the focused guides:

| Guide | What's Inside |
| :--- | :--- |
| **[Getting Started](docs/getting-started.md)** | Newcomer Layer-1 async tutorial (`perno.run`, `with Runtime`, `TcpListener`/`TcpStream`, `Closing*` handles, `IoGroup`, `UdpSocket`, `File`, `AsyncMutex`/`Broadcast`, `sim_run`). |
| **[Troubleshooting & Compiler Errors](docs/troubleshooting.md)** | Compiler-error cookbook mapped directly to `tests/compile_fail/` diagnostics (`not Deinitable` linear guards, `BL-07` origin escape, `Send` violation, immutable `Span` recv, `Error` mismatch, `LD-3`). |
| **[Layer-0 P2300 & Linear Safety](docs/layer0-p2300-and-linear-safety.md)** | Layer-0 P2300 senders, `\|` / `&` / `group` algebra, `Interval`/`IoErrorContext`, linear `not Deinitable` `BufLease` / `InFlightOp` / `ClosingTempFile` (**37/37** compile-fail guards), `StopToken`/`TimeoutStopGuard`, and zero-alloc `OpState` mechanics. |
| **[Compute Pipelines & SIMD](docs/compute-pipelines-and-simd.md)** | Lock-free Chase-Lev Heartbeat fork-join, `ComputePool`, and standalone `perno_compute/` (`perno_compute.pipeline` DAGs incl. `TryStage` & `on_compute`, `comptime_run`, `perno_compute.introspect` Mermaid/DOT/zero-cost `Tracing`, and FMA-fused `perno_compute.simd`). |
| **[Fibers, Resilience & DST](docs/fibers-resilience-and-dst.md)** | Layer-1 stackful fibers (`perno.run`, `FiberExecutor`, 16B `AnyIo`, `IoGroup`/`ScopedIoGroup`, `Closing*`, unified `Io` + full Unix I/O, `ShardedTcpListener`/`serve_service_all_shards`, `perno.bytes`, `perno.service`, sync primitives), zero-TLS `perno.resilience` (`Retry`/`CircuitBreaker`/`TokenBucket`/`GcraRateLimiter`/`Bulkhead`/generic `timeout[E]`), and `SimProactor` / `SimWorld` crash-consistent DST. |
| **[Memory, Packaging & GPU](docs/memory-packaging-and-gpu.md)** | Hybrid `SlabAllocator[STATS]`, `LocalRc`, `TimingWheel` / `CalibratedClock` / `WallClock`, OS CSPRNG, cross-platform proactors (`Kqueue`/`IoUring`/`Epoll`/`Noop`), Apache-2.0 `pixi-build-mojo` & `.mojoc` packaging (`perno`, `perno_compute`, `perno_gpu`), and optional last-layer `perno_gpu`. |
| **[Compatibility & Packaging Policy (`COMPATIBILITY.md`)](COMPATIBILITY.md)** | Three-tier API stability contract (`perno`, `perno.spi`, `perno.experimental`, `perno._compat`), Mojo `1.3.0` `.mojoc` exact-pin policy, and `pixi-build-mojo` GitHub / `uv` / `rattler-build` downstream guides. |
| **[Architecture & ABI Specification (`DESIGN.md`)](DESIGN.md)** | Full living architecture specification, ABI tables, and engineering verification log. |

---

## Runnable Examples

All **10** examples are CI-verified at both `-O0` (`mojo run --Werror`) and `-O2` (`mojo build --Werror -O2`) with `0` compiler warnings via `pixi run test-examples`:

- [`examples/tcp_echo.mojo`](examples/tcp_echo.mojo) — Multi-shard TCP echo server with `with Runtime(RuntimeConfig(num_p_shards=2)) as rt:`, `rt[].start_serving_all_shards(...)` (Linux `SO_REUSEPORT` / macOS FD handoff + `accept_resilient`), O(1) `IoGroup` reaping, `ClosingListener`/`ClosingStream`, `RecvStream.next_scoped`, `SockAddr.localhost(0)`, and graceful `MultiShardStopSource` + `rt[].drain(...)` shutdown.
- [`examples/http_server.mojo`](examples/http_server.mojo) — Concurrent multi-shard HTTP/1.1 server with `rt[].start_serving_all_shards(...)`, zero-copy `BufLease` + `BytesMut` (`Writer` + `reclaim_if_unique()`) & SIMD `perno.bytes.find_crlf_crlf` pipelined request parsing, shard-local `!Send` `LocalRc` `MakeService`/`Service` routing (`200 OK` / `404 Not Found`) + `on_shard_shutdown`, `write_all_with`, keep-alive connections, and two-phase `MultiShardStopSource` + `rt[].drain(...)` shutdown.
- [`examples/rpc_timeout_cancel.mojo`](examples/rpc_timeout_cancel.mojo) — Client/server RPC using `Duration.ms(...)`, `Io.sleep`, unified `TcpStream.read_with`, stack-pinned `TimeoutStopGuard`, `WithStopToken` canceling a 10s `SleepSender`, `TcpListener.accept_resilient`, and O(1) `IoGroup.reap_completed`.
- [`examples/async_fanout_race.mojo`](examples/async_fanout_race.mojo) — Structured concurrency showcasing scatter-gather fan-out (`IoGroup` + `oneshot_channel` with `SendInt`/`SendString`), hedged request racing (`io_select` canceling the slow primary), and a pure Layer-0 zero-alloc P2300 pipeline (`Just` / `Then` / `LetValue` / `WhenAll` / `WithTimeout` on `CoreShard.block_on`).
- [`examples/udp_and_fs.mojo`](examples/udp_and_fs.mojo) — Proactor-backed async UDP ping-pong (`UdpSocket.recv_from_timeout`, `ClosingUdpSocket`) and async file I/O (`ClosingFile`, `OpenOptions` presets, TOCTOU-free `File.open_dir` / `File.open_at(..., with_no_follow(True))` / `File.create_unique_at`, linear `ClosingTempFile`, dirfd `remove_file_at`, off-reactor `canonicalize(io, ...)`, `File.metadata` via `io_fstat`, `StringSpan`, and short-I/O-safe `write_all_at`/`read_exact_at`).
- [`examples/parallel_quicksort.mojo`](examples/parallel_quicksort.mojo) — Multi-core parallel quicksort (`DisjointSpan` + `join_recurse`), `Runtime.parallel_reduce`, and async `oneshot_channel[SendInt]()` with moved `OneshotSender`.
- [`examples/parallel_analytics.mojo`](examples/parallel_analytics.mojo) — Multi-core data analytics & IPC pipeline: parallel in-place transforms (`Runtime.parallel_for_chunks` + `DisjointSpan[Float64]`), single-pass `(sum, min, max)` `Runtime.parallel_reduce`, concurrent `ctx.join_pure` + recursive `join_recurse` dot-product & L2² norm, and batched lock-free `CoreSpscChannel` (`B=64`) streaming.
- [`examples/dst_protocol_test.mojo`](examples/dst_protocol_test.mojo) — One generic `def run_protocol[I: Io](mut io: I, ...)` (`accept_resilient`) executed on BOTH live `DefaultProactor` and 20 fault-injected `SimProactor` seeds via one-line `perno.sim_run(...)` (`100` simulated seconds in `< 1 ms` wall time, automatic zero-leak/FD invariant check), plus a deterministic v0.2.0 foundation showcase (`CidrRange`, `GcraRateLimiter.check` / `TokenBucket.check` `RateLimitDecision`, `File.create_unique_at` / `ClosingTempFile`, `constant_time_eq`/`secure_zero`, `HdrLatencyHistogram.{sum_ns,count_le_ns}`, `io.io_shard_id()`).
- [`examples/ergonomic_pipelines.mojo`](examples/ergonomic_pipelines.mojo) — End-to-end ergonomics showcase (`perno` + `perno_compute`): single-entry Heartbeat compute DAGs (`|` / flat `&` / `.grouped()`, type-inferred `stage(...)`, fallible `try_stage` + `as_try` + `rt_try_run`, `comptime_run`, `GraphStats`, `to_mermaid()`, lock-free `rt_run_traced` + `format_trace()`), Layer-0 P2300 `|`/`&`/`group` senders, deterministic `SimProactor` virtual-time resilience (`retry`, `timeout`, `fallback`, `hedged_race`), register-fused `FusedSimd` (`ScaleSimd | BiasSimd | ClampSimd | CastSimd`) + `par_span` on `Runtime`, and coexisting `StatsSlabAllocator` + `SlabAllocator[False]` without `-D PERNO_SLAB_STATS=1`.
- [`examples/ai_sse_gateway.mojo`](examples/ai_sse_gateway.mojo) — Optional standalone `perno_gpu` + `perno_compute` streaming SSE gateway example (included in `pixi run test-examples` via `-I . -I perno_compute -I perno_gpu`): `accept_resilient`, partial-recv-safe `BytesMut` + `perno.bytes.find_crlf_crlf` HTTP/1.1 framing, FMA-fused SIMD input normalization (`perno_compute.simd.LinearSimd | ClampSimd`), zero-TLS cross-fiber `DynamicBatcher` coalescing, non-blocking fused `perno_gpu` pipeline over linear `PinnedBufPool`/`PinnedBufLease` + `GpuCompletionBridge`, and concurrent streaming Server-Sent Events (`text/event-stream`).

---

## Architecture Overview & Feature Gating

Perno is organized as a strictly acyclic, layered system with three-tier public APIs (`perno`, `perno.spi`, `perno.experimental`, plus internal `perno._compat` — see [`COMPATIBILITY.md`](COMPATIBILITY.md)). Optional capabilities follow a strict three-way gating discipline:

- **Option B (Opt-in submodules + compile-time parameters / `comptime if` DCE)** — Default for standalone or generic-boundary core runtime features (`perno/introspect/`, `perno/resilience/`, `perno/bytes/`, `perno/service/`): 0 hot-path overhead when unused, and fully composable from precompiled `perno.mojoc` without `-D` flags.
- **Hybrid (`struct SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS]`)** — Used inside non-generic core runtime structs (`CoreShard`, `Runtime`, `FiberExecutor`, `ProactorIo`) to avoid viral type-parameter contagion while still allowing per-instance `StatsSlabAllocator` (`SlabAllocator[STATS=True]`) alongside zero-overhead `SlabAllocator[False]` in the same binary and across `.mojoc` without `-D PERNO_SLAB_STATS=1`.
- **Option A (Separate sibling packages)** — Keeps compute-pipeline/numeric-SIMD extensions (**`perno_compute/`**: `perno_compute.{pipeline,simd,introspect}`) and external heavy/license-distinct dependencies (**`perno_gpu/`**: optional deferred last-layer Modular MAX GPU bridge, preserving `LD-6`: zero `max` and zero `std.python` imports anywhere in core `perno/`) cleanly isolated from core `perno.mojoc`.

### Acyclic Layered DAG (Level 0 → Level 8)

- **Level 0 — `perno/sys/` & `perno/_compat/`**: Zero-dependency OS ABI bindings and `comptime assert` layout checks (`arch` + `CpuTopology`, `posix` incl. 3-platform `O_DIRECTORY`/`O_EXCL`/`O_NOFOLLOW`/`AT_REMOVEDIR`/`POLLIN`/`POLLOUT`/`realpath_buf`, `thread`, `socket` incl. `openat_file`/`openat_cstr`/`unlinkat_file`/`unlinkat_cstr`, `linux_uring`, `linux_epoll`, `macos_kqueue`, `random` OS CSPRNG via `arc4random_buf`/`getrandom`, `signal` via `EVFILT_SIGNAL`/`signalfd`), plus isolated Mojo `1.3.0` compiler compatibility shim (`perno._compat`, `PERNO_VERSION = "0.2.0"`).
- **Level 1 — `perno/sync/`**: 128-byte cache-line-isolated lock-free IPC (`RigtorpSpsc` reaching `1,075 M/s` peak / `1,065 M/s` med at `B=64` with `0` `bl _memcpy`; wait-free `VyukovMpscQueue` with 8B `VyukovMpscNode` ABI overlay and 16B `union PopResult`; `ONESHOT_NOTIFYING`-safe `Oneshot` & `-32 B` `OneshotOpState` + `!Send` `local_oneshot_channel`; `CoreSpscChannel` & slab-reclaiming `CoreMpscChannel`; `SpinLock`; plus fiber-native `AsyncSemaphore`, `AsyncMutex`, `AsyncRwLock`, `Notify`, `Watch`, `Broadcast`, `BoundedChannel` and single-shard zero-atomic `Local*` variants).
- **Level 2 — `perno/core/`**: `Send`/`Sync` markers (`perno/core/markers.mojo`; `Duration`, `IoError`, `StopToken: Send & Sync`), zero-vtable P2300 sender/receiver core (`2.359 ns` dynamic `LetValue+Then`, `0.414 ns` static fused, compile-time `comptime assert` Error/Value safety), Layer-0 operator algebra (`ComposableSender` incl. `.grouped()`, `SenderAdaptor`, `|` pipe, associatively flattened `&` via `WhenAllFlat`, explicit `group(...)`, `pipe(...)`), `PinnedSlot.connect_sender`, 8B `Duration`, drift-free `Interval` + native `enum MissedTickBehavior`, 4B `IoError` (`NOTDIR`/`ISDIR`/`LOOP`) + cold `IoErrorContext`, whitelisted `SendInt`/`SendScalar`/`SendString`/`SendBytes`/`SendList`/`SendOptional`/`SendResult`, 32B `IntrusiveOpHeader` with 1B native `enum` `OpKind`/`OpStateCode`/`IoBufferDomain`, `TickPollHook.pending_poll_interval_ns`, linear `not Deinitable` `InFlightOp`/`OwnedInFlightOp`/`BufLease`/`BufLeaseScope`/`ScopedInFlightOp` + `LinearCancelable` & conditional-`Deinitable` `Just`/`Then`/`SelectValue`/`FallbackStage` (**37/37** compile-fail guards incl. `ClosingTempFile`), and `TimeoutStopGuard`/`OptionalStopSlot`/`WithStopToken`/`WithTimeout`/`SleepSender`.
- **Level 3 — `perno/mem/`**: `CalibratedClock` (`UInt128` widening multiply + `shift=32`), `WallClock` / `SystemTime`, `HugeArena`, `CancelQuarantine` (`CQE_F_MORE`-safe), `!Send !Sync` `LocalRc[T]`, **Hybrid `SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS]`** (`StatsSlabAllocator`, 128B `SegmentHeader`, `2.693 ns` single LIFO, `0` stat insns in `-O3` ASM for `[False]`), and 4-level branchless `TimingWheel` (`4.153 ns` mixed L0–L3, O(1) `next_deadline_ns()` and bitmap jump).
- **Level 4 — `perno/proactor/`**: `Proactor` trait (`take_lease_or_raise`, `proactor_wall_now_ns`, `fill_random`, `try_recv`, `submit_poll_fd`, `submit_fstat`, `submit_openat_dirfd`, `submit_unlinkat_dirfd`) + cross-platform `DefaultProactor` (concrete `Int32` FDs), native `enum` (`RingProfile`, `UringTier`, `UringRingProfile`, `LinuxProactorKind`), `SimProactor` (configurable pbuf pools, virtual DNS records & fault injection, `create_virtual_symlink`/`canonicalize_sim_path`, `O_DIRECTORY`/`O_NOFOLLOW`/`O_EXCL -> IoError.EXIST`, `virtual_unlink_at`) & multi-node `SimWorld` (`15` fault classes, `SimFaultConfig.swarm(seed)`, crash-consistent storage `simulate_power_loss`/`crash_and_recover`, `SimFlightRecorder`, fault shrinkers), zero-FD compute-only `NoopProactor`, 128B-`FdSlot` `ReadinessAdapter` + `KqueueProactor` (`kevent64`, `EVFILT_PROC`), `IoUringProactor` (Linux 5.15–6.15+, `32768` pbuf ring cap, `IORING_RECVSEND_BUNDLE` + `IORING_CQE_F_SOCK_NONEMPTY`, native `OPENAT`/`STATX`/`MKDIRAT`/`UNLINKAT(dirfd)`/`RENAMEAT`/`FTRUNCATE` SQEs, `pidfd_open`, live CI verified on `x86_64` & `ARM64`), opt-in `EpollProactor` (strict `LD-3` Docker seccomp CI verified).
- **Level 5 — `perno/sched/`**: `CoreShard[P = DefaultProactor]` 9-step reactor loop (embeds `SlabAllocator[]`, shard-persistent `StackPool`, cooperative fiber phase + Dekker parking, `250 µs` soft tick budget, native `enum ParkState`, NUMA first-touch & seeded xorshift64 stealing), 128B cache-line-split lock-free Chase-Lev `ComputeWorkerSlot` + OS-parked `QOS_CLASS_USER_INITIATED` `HeartbeatMonitor` + `TaskPriority.{LATENCY, BACKGROUND}` + `DisjointSpan[T]` / `join_recurse` / `join_pure`, multi-shard `SimShardWorld` DST (`perno/sched/sim_world.mojo`), `OwnedPointer`-pinned `Runtime[P = DefaultProactor]` (`MAX_RUNTIME_SHARDS = 256`, `[]`-free `RuntimeHandle`, `ComputePool = Runtime[NoopProactor]`, generalized `ShardedTcpListener`/`ShardTcpAcceptor`, `start_serving_all_shards`/5-arg `serve_all_shards`/`serve_service_all_shards`, `MultiShardStopSource`, `RuntimeLimits`, native `enum RuntimePhase`, `liveness_check`, `dump_diagnostics()` + `SIGUSR1` handler, two-phase `drain()` with wedged-fiber reporting, `SpawnBlocking*`/`AsyncCompute*`, `run_with_linux_proactor`, and cold-path startup ready fence).
- **Level 6 — `perno/fiber/`**: Zero-alloc stack-top-CB stackful fibers (naked direct-`ret` ARM64 + RSB-safe x86_64 `pop.inline_asm` + `.s` DWARF CFI oracle, `7.169 ns` switch, `24.665 ns` spawn+run+recycle, ASan/TSan/UBSan/FP/PAC guards + CI ASM zero-prologue gate, `PERNO_FIBER_SAVE_FP_CTRL`, opt-in `-D PERNO_FIBER_LINK_CALLER_FP=1` flamegraph FP linking), shard-persistent lazy-`madvise` `StackPool` (inline `64 KiB` + `256 KiB` fast paths, configurable `warm_watermark_256k`, guard pages & `sigaltstack`), origin-tracked `FiberExecutor`/`FiberIo`, and live `FiberSnapshot` / `dump_fibers()`.
- **Level 7 — `perno/io/`, `perno/bytes/`, `perno/service/`, `perno/introspect/` & `perno/spi/`**: Unified `Io(BufferRecycler)` (`async_op_stoppable`, `io_shard_id`, `io_wall_now_ns`, `io_fill_random`, `io_try_recv`, `io_poll_{readable,writable}`, `io_*_with`, `io_fstat`, `io_openat`, dirfd `io_unlinkat`, `io_canonicalize`), `EagerIo`, `ProactorIo`, 16B type-erased `AnyIo` (`perno.spi`, full `Io` + `ScopedIoGroup` + DST + `alloc_spy == 0`), compiler-barriered `perno.spi.{constant_time_eq,secure_zero}` (zero crypto algorithms), slab-backed zero-alloc `IoGroup` (O(1) reaping, `TaskTracker`, linear `ScopedIoGroup`), `IdleTracker`/`Deadline`, `SockAddr` (IPv4, IPv6, `ipv4_bits`/`ipv4_octets`/`ipv6_octets`/`unmap_ipv4`/`is_loopback`/`is_{ipv4,ipv6,ip}_literal`, `AF_UNIX`, zero-alloc `std.net.SocketAddr` conversions) + zero-alloc `CidrRange` (`Send, Sync, TrivialRegisterPassable`, default `::ffff:` unmapping), `TcpListener`/`TcpStream` (`accept_resilient`, slab-backed `into_split(io)` `alloc_spy == 0`, `*_with`, `write_chain_with`, `readv`/`writev`, `Closing*` with `[]`-free `*Handle` views, `RecvStream.next_scoped`), `UnixListener`/`UnixStream` (`AsyncWriteVectored`, `SCM_RIGHTS` FD passing), `AsyncDnsResolver` (`resolve_host_with`/`resolve_with`), proactor-backed `UdpSocket` (Linux `recvmmsg`/`sendmmsg` batch UDP, IPv6), async `File` & FS (`OpenOptions.{exclusive,with_exclusive,with_create_new,create_new(0o600)}`, `File.{open_dir,open_at,open_dir_at,create_unique_at,metadata}` with `O_EXCL`/`O_NOFOLLOW`/`O_DIRECTORY`, linear `ClosingTempFile`/`TempFileHandle`, dirfd `remove_file_at`/`remove_dir_at`, off-reactor `canonicalize`, bounded `sendfile_to`), event-driven async subprocesses (`Command`/`Child`/`AsyncPipe`/`Stdio`/non-blocking stdio), `AsyncClose`/`SplittableStream`/`AsyncRead`/`AsyncWrite`/`AsyncWriteVectored`/`BufReader` (`max_bytes` cap)/`BufWriter`, upgraded `perno.bytes` (`ImmPointer` `Bytes`, empty-slice slab release, single-atomic `BytesBatch`, `try_mut`/`try_into_mut`, `Hashable`, `BytesMut: Writer`/`writable_spare_span`/`commit_written`/`reclaim_if_unique`, `BytesSlabPool`, `BufChain` compaction + `pop_front`, portable SIMD `validate_utf8`/`memchr`/`memrchr`/`find_crlf`/`find_crlf_crlf`/`find_subslice`/`ascii_to_lower`), canonical `perno.service` (`Service`/`Layer`/`MakeService`/`SharedMakeService`/`LayeredMakeService`/`layer_for_shard`/`on_shard_shutdown`/conditional `Copyable`/`Send`/`Sync`), live `perno.introspect` (`dump_executor_fibers`, `Send`/`Sync` `RuntimeMetricsSnapshot`/`ShardMetricsSnapshot`/`ProactorStatsSnapshot`, `HdrLatencyHistogram.{sum_ns,count_le_ns}`), plus one-line `perno.run` / `perno.sim_run` and strictly enforced **53-symbol** Tier-1 prelude (`perno`, `perno.spi`, `perno.experimental`).
- **Level 7b (Opt-in Option B) — `perno/resilience/`**: Zero-TLS (`LD-5`), real-`StopToken` resilience across Layer-0 P2300 (`RetryPolicy`, `JitteredRetryPolicy` + native `enum JitterMode`, `RetryPredicate`/`retryable_io_error`, `Retry`, `Fallback`, `Recover`, `Timeout`, `AfterDelay`, `Race`, `HedgedSelect`, `CircuitBreaker` + native `enum CircuitState` / `with_circuit_breaker`) and Layer-1 `Io`/`FiberIo` (`sleep_stoppable`, `retry`, `fallback`, `recover`, `timeout` + generic-error `timeout[I, V, E, ...]`, `race`, `hedged_race`, `circuit_breaker_call`, `RateLimitDecision`, `Send`/`Sync` `TokenBucket.check` & `GcraRateLimiter.{check,remaining,reset_after_ns}` driven by `io.io_now_ns()`, `Bulkhead`).
- **Level 8 (Option A Sibling Packages) — `perno_compute/` & optional `perno_gpu/`**:
  - **`perno_compute/`**: Single-entry Heartbeat compute DAGs (`perno_compute.pipeline`: `|`/`&`/`group`, `TryStage`/`TryReduce`/`TryMapReduce`, `CancellableExecutor`, `on_compute`/`pipeline_sender`, `comptime_run`), static DAG introspection & zero-cost tracing (`perno_compute.introspect`: `GraphStats`, `to_mermaid`/`to_dot`, `Tracing`, `rt_run_traced`), and register-fused numeric SIMD (`perno_compute.simd`: `SimdKernel`, `FusedSimd`, FMA `LinearSimd`, `ZipSpanStage`, `ParSpanStage`, `simd_sum`/`simd_dot`/`simd_l2_norm`/`simd_variance_welford`, `filter_span`, parallel `simd_prefix_sum`).
  - **`perno_gpu/`** *(optional, deferred last layer)*: 4096B DMA `MaxHostBuffer`, linear `PinnedBufPool`/`PinnedBufLease`, Host→GPU `HostToGpuGate`/`DeviceGraphGate`, zero-alloc 64B-SBO `MaxHalEventPoller`, `MaxCudaHostCallbackBridge`, `GpuCompletionBridge`, `DynamicBatcher`, fused `GpuOpTable`/`FusedGpuStage`, `ComposableSender` `GpuPipelineSender`, `-D PERNO_GPU_ENABLE_MAX_DEVICE=1` device hooks; core `perno/` retains zero `max` and zero `std.python` imports under `LD-6`.

---

## Packaging & Downstream Usage (`pixi-build-mojo` & `.mojoc`)

The primary way for downstream Mojo projects to consume Perno is directly from GitHub via **`pixi-build-mojo`** (`[workspace] preview = ["pixi-build"]` and `[package]` in [`pixi.toml`](pixi.toml)). Because `pixi-build-mojo >=0.2.10,<1` is published on `conda-forge` for all 3 Tier-1 platforms (`osx-arm64`, `linux-64`, `linux-aarch64`), consumers need no extra custom channels — `pixi install` automatically runs `mojo precompile --Werror` against the consumer's exact `mojo-compiler`, installs `lib/mojo/perno.mojoc`, and links it with zero `-I` flags:

```toml
[workspace]
name = "my-app"
version = "0.2.0"
channels = ["https://conda.modular.com/max/", "conda-forge"]
platforms = ["osx-arm64", "linux-64", "linux-aarch64"]
preview = ["pixi-build"]

[dependencies]
mojo = "==1.3.0"
perno = { git = "https://github.com/IbarraSamuel/perno", rev = "<commit-sha>" }
# Or for a local checkout:
# perno = { path = "/path/to/perno" }
```

```bash
# Install Perno via pixi-build-mojo and run/build with zero `-I` flags
pixi install
pixi run mojo run --Werror main.mojo
pixi run mojo build --Werror -O3 main.mojo -o my-app
```

For manual precompilation, isolated `.mojoc` testing, or local `rattler-build` packaging via [`conda.recipe/recipe.yaml`](conda.recipe/recipe.yaml):

```bash
# End-to-end external pixi-build-mojo consumer test (builds & runs isolated /tmp consumer)
pixi run test-pixi-build

# Precompile core `perno` and Option-A sibling packages (`perno_compute`, `perno_gpu`)
pixi run build-package          # -> package/perno.mojoc
pixi run build-compute-package  # -> package/perno_compute.mojoc
pixi run build-gpu-package      # -> package/perno_gpu.mojoc

# Consume `perno.mojoc` (and optionally `perno_compute.mojoc`) without raw `.mojo` sources
mojo run -I /path/to/package app.mojo
mojo build -O3 -I /path/to/package app.mojo -o app

# Run isolated user-perspective `.mojoc` consumer tests (`core`, `compute`, `gpu`)
pixi run test-mojoc

# Optional: build local conda packages via rattler-build
# (installs ${PREFIX}/lib/mojo/perno.mojoc, pins mojo-compiler exact)
pixi exec rattler-build build --recipe conda.recipe/recipe.yaml
pixi exec rattler-build build --recipe perno_compute/conda.recipe/recipe.yaml
```

Because `.mojoc` preserves non-elaborated Mojo IR, downstream consumers get full access to the three-tier API (`perno`, `perno.spi`, `perno.experimental` — see [`COMPATIBILITY.md`](COMPATIBILITY.md)), one-line `perno.run` / `perno.sim_run` entry points, all core Option B submodules (`perno.introspect`, `perno.resilience`, `perno.bytes`, `perno.service`), and per-instance hybrid `SlabAllocator()` (`STATS=False`) alongside `StatsSlabAllocator()` without `-D PERNO_SLAB_STATS=1`. Compute DAGs & numeric SIMD live in standalone [`perno_compute/`](perno_compute/README.md) (`perno_compute.mojoc`), and optional last-layer `perno_gpu/` remains isolated from core `perno/` (`LD-6`).

---

## Build & Verification

Requires Mojo 1.3 pinned to `mojo == 1.3.0` managed via `pixi` (using Modular's `max` channel + `conda-forge`) or a `uv` PyPI wheel environment (see [`COMPATIBILITY.md`](COMPATIBILITY.md) for full `pixi-build-mojo`, `uv`, and local `rattler-build` guides):

```bash
# Run full unit, integration, example, DST, compile-fail, cross-compile & `.mojoc` matrix
pixi run test-all

# Additional strict CI suites (fuzzer, -D PERNO_SLAB_STATS=1, conformance, stress, sanitizers, soak, prelude)
pixi run test-fuzz
pixi run test-slab-stats
pixi run test-conformance
pixi run test-stress
pixi run test-asan
pixi run test-tsan
pixi run test-soak
pixi run test-prelude
pixi run test-linux-core

# Individual suites (all wired into `pixi run test` / `pixi run test-all`)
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

# Optional standalone perno_gpu + perno_compute streaming SSE gateway example
pixi run mojo run --Werror -I . -I perno_compute -I perno_gpu examples/ai_sse_gateway.mojo

# Format all Mojo sources
pixi run format

# Benchmarks & binary/archive footprint (`PERNO_REQUIRE_ALLOC_SPY=1`, `alloc_spy == 0`)
pixi run bench-l0
pixi run bench-micro
pixi run bench-macro
pixi run bench-footprint

# Fiber ASM oracle microbenchmark (-D PERNO_FIBER_USE_ASM_ORACLE=1)
pixi run build-fiber-asm
pixi run build-alloc-spy
mojo build -O3 -I . -D PERNO_FIBER_USE_ASM_ORACLE=1 -Xlinker /tmp/perno_fiber_switch.o bench/bench_micro.mojo -o /tmp/perno_bench_micro_asm && PERNO_REQUIRE_ALLOC_SPY=1 DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib /tmp/perno_bench_micro_asm
```

### Verified Performance Highlights (Apple M1 `-O3`, Mojo `1.3.0 (421b1046)`, `alloc_spy == 0`)

All timings below are 100% raw wall-clock 3-run medians (`0` loop-overhead subtraction) measured sequentially on an idle Apple Silicon M1 (`arm64-apple-darwin27.2.0`, 2026-12-18) with **Mojo `1.3.0 (421b1046)`** (`mojo build -O3`) and `PERNO_REQUIRE_ALLOC_SPY=1 DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` verifying **`0` hot-path heap allocations** across every timed workload (`pixi run bench-l0`, `bench-micro`, and `bench-macro` also support structured JSON export and open-loop HDR latency reporting):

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

### Platform & Hardware Verification Boundary (`origin/main` `d839428`, Mojo `1.3.0`)

All **9 strict push/PR GitHub Actions CI jobs** run live and pass on `origin/main` (`d839428`, GitHub Actions Run `50197336699`, Mojo `1.3.0`) with `0` warnings and `PERNO_REQUIRE_ALLOC_SPY=1` (`alloc_spy == 0`), plus **2 weekly/dispatch jobs** (`soak-o3` `-O3 -D ASSERT=all` RSS/FD soak and `tested-mojo-version.txt` publication):

- **Live Native macOS Apple Silicon (`macos-15`, `osx-arm64`)**: Full native execution of `test-prelude` (53/55 Tier-1 symbols), `bench-footprint` (`perno.mojoc = 4,722,563 B` [`4.50 MiB`] `<= 8 MB`, `bench_micro -O3 = 553,440 B` [`~540 KiB`] `<= 1.5 MB`), all **34** `pixi run test` suites (`test-bytes`, `test-service`, `test-wave1`, `test-v02`, `test-examples` **10/10** JIT+AOT `--Werror` including `examples/ai_sse_gateway.mojo`), `test-dst` **11/11**, `test-fuzz` 4/4, `test-slab-stats` 22/22, `test-conformance` 4/4, `test-stress` 4/4 (`fd_delta == 0`), `test-compile-fail` **37/37** (incl. `ClosingTempFile`), `test-cross` **8/8** (incl. `O_EXCL`/`AT_REMOVEDIR`/`constant_time_eq`/`secure_zero` & fiber switch zero-prologue ASM guard), `test-docs` (28 compiled + 8 compile-fail snippets `--Werror`), isolated `test-mojoc` (core 8/8 + compute 2/2 + gpu JIT & AOT `-O3` w/ `PERNO_REQUIRE_ALLOC_SPY=1`), `test-pixi-build`, `Sanitizers (macOS ARM64)` (`test-asan` 12/12 suites + `test-tsan` 9/9 suites), and `rattler-build` `.conda` packaging.
- **Live Native Linux `x86_64` & `ARM64` (`ubuntu-24.04`, `ubuntu-24.04-arm`)**: Full `test-linux-core` (29 suites incl. `test-bytes`, `test-service`, `LD_PRELOAD` `alloc_spy == 0`, native x86_64/ARM64 fiber inline & `.s` asm oracle, `test-compile-fail` 37/37, `test-cross` 8/8, `test-docs`, `test-mojoc-gpu`), all **17 live native kernel `io_uring` integration suites** (`test-linux-policy`, `test-conformance`, `test-stress`, `test-challenger`, `test-resilience`, `test-runtime-loop`, `test-iogroup-zero-alloc`, `test-dns-fs`, `test-vectored-process`, `test-udp-batch`, `test-unix-scm`, `test-wave1`, `test-v02`, `test-quickstart`, `test-examples`, `test-mojoc-core`, `test-mojoc-compute`), `Sanitizers (Linux x86_64)` (`test-asan` 12/12 suites + `alloc_spy.c` UBSAN + `test-tsan` 9/9 suites), `test-prelude`, `bench-footprint`, `test-pixi-build`, `mojo format` diff check, and 2-way Linux `rattler-build` `.conda` packaging.
- **Live Docker Seccomp `epoll` Fallback (`linux-ld3-seccomp`)**: Runs inside Docker `ubuntu:24.04` where default seccomp blocks `io_uring_setup` with `EPERM`, verifying core/DST/`test-conformance` (live `EpollProactor`), `LD-3` loud fail without opt-in (`test-linux-policy`), and `PERNO_ALLOW_EPOLL_FALLBACK=1` `test-mojoc-core` + `test-mojoc-compute` live.
- **Optional MAX GPU Extension (`perno_gpu/`, `-D PERNO_GPU_ENABLE_MAX_DEVICE=1`, deferred last layer)**: `perno_gpu/` host-DMA, linear `PinnedBufPool`, `DynamicBatcher`, `HostToGpuGate`, `MaxHalEventPoller`, and `GpuCompletionBridge` suites (`test-gpu` 17/17, `test-gpu-pipeline` 13/13, `test-mojoc-gpu`, `examples/ai_sse_gateway.mojo`) run live on Mojo-only CI hosts; live GPU device kernel execution is an optional lower-priority extension requiring MAX GPU drivers/hardware (core `perno/` itself retains strictly zero `max` imports under `LD-6`).

---

## License & Notices

- **Core `perno` & standalone `perno_compute/`**: Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`COMPATIBILITY.md`](COMPATIBILITY.md)).
- **Optional `perno_gpu/` (deferred last-layer extension)**: The Perno integration code under `perno_gpu/` is Apache-2.0, while optional use combined with Modular's **MAX SDK** (`max` package / GPU runtime) remains subject to the **MAX License** for Modular MAX components. Core `perno/` retains zero `max` and zero `std.python` imports (`LD-6`).
