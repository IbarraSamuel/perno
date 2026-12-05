# Perno

**Perno** is a thread-per-core, zero-allocation async I/O and compute runtime written in pure Mojo 1.3.

**Priority Hierarchy**: `1. Speed → 2. Safety → 3. Robustness → 4. Ease of use`

- **Zero-allocation execution core**: Layer-0 P2300 senders (`|` sequential, flat `&` parallel, `group(...)` nested) and linear `not Deinitable` `BufLease` / `InFlightOp` handles that prevent buffer UAF and in-flight leaks at compile time.
- **Ergonomic Layer-1 fibers & deterministic testing**: Stackful fibers (`7.237 ns` switch, `16.833 ns` spawn+run+recycle) with `Closing*` handles, structured `IoGroup`, zero-TLS resilience (`retry` / `fallback` / `timeout` / `hedged_race`), and `SimProactor` virtual-time DST.
- **Single-runtime parallel compute & register-fused SIMD**: Heartbeat fork-join (`0.921 ns` unpromoted split, `0.445 µs` `Runtime.compute()` RTT), single-entry `perno.pipeline` DAGs (`comptime_run`, `to_mermaid()`, zero-cost `Tracing`), and register-fused `perno.simd`.

---

## Choosing Your Layer

Core runtime types and functions are re-exported from the top-level `perno` package alongside `DefaultProactor` (`KqueueProactor` on macOS, `IoUringProactor` on Linux), which is the default type parameter on `Runtime`, `CoreShard`, `FiberExecutor`, `FiberIo`, and `ProactorIo`. Optional ergonomics (`perno.pipeline`, `perno.introspect`, `perno.simd`, `perno.resilience`) are opt-in **Option B** submodules with zero byte and zero runtime cost when unused.

| Layer / Mode | Entry Points | Best For | Overhead / Trade-off |
| :--- | :--- | :--- | :--- |
| **Layer 1: Stackful Fibers (`Io` + `IoGroup`)** *(Recommended default)* | `with Runtime(...) as rt: rt[].run_fiber(...)`, `FiberExecutor(shard).run_fiber(...)`, `IoGroup.for_io(io)`, `ClosingListener` / `ClosingStream` / `ClosingFile` / `ClosingUdpSocket`, `TcpStream.recv_timeout`, `Io.sleep(Duration)` | Network servers, RPC clients, file/UDP services, structured concurrency, and any protocol written once as `def proto[I: Io](mut io: I)` | `16.8 ns` spawn+run+recycle, `0` steady-state allocs, straightforward sequential control flow (`try`/`with`/loops) |
| **Layer 0: P2300 Senders (`core` + `proactor`)** | `Just`, `Then`, `LetValue`, `WhenAll`, `WhenAllFlat`, `IoSelect`, `WithTimeout`, `WithStopToken`, `\|` / flat `&` / `group(...)`, `then`, `let_value`, `when_all`, `SleepSender`, `RecvBufferedSender`, `SendSender`, `CoreShard.block_on` | Ultra-low-latency custom pipelines (e.g., pipelined HTTP/RESP parsers, zero-copy linear `BufLease` loops) where even a fiber stack is unnecessary | `0.43 ns` static fused / `2.43 ns` dynamic `OpState`, `128 B` pinned state, `0` allocs, zero vtables |
| **Parallel Compute (`Heartbeat` + `DisjointSpan`)** | `rt[].compute(...)`, `rt[].parallel_for(...)`, `rt[].parallel_reduce(...)`, `DisjointSpan[T]`, `join_pure`, `join_recurse`, `join_recurse_raises`, `oneshot_channel[SendInt]()` | CPU-bound fork-join divide-and-conquer (quicksort, tree reductions, range scans) co-scheduled on the same P-core shards | `0.92 ns` unpromoted `join_pure`, `0.45 µs` `Runtime.compute` RTT, `3.2×–4.2×` 4-core scaling, `0` allocs |
| **Opt-in Pipelines, SIMD & Resilience (Option B)** | `perno.pipeline` (`\|` / flat `&` / `group`, `comptime_run`, `rt_run_traced`), `perno.introspect` (`GraphStats`, `to_mermaid`, `to_dot`), `perno.simd` (`FusedSimd`, `par_span`), `perno.resilience` (`Retry`/`Fallback`/`Recover`/`Timeout`/`Race`/`hedged_race`) | Expressive single-entry Heartbeat compute DAGs, register-fused SIMD span transforms, static DAG diagrams/tracing, and real `StopToken` resilience | `0` bytes when unused, `0` overhead when tracing is off (`IS_TRACING=False`), single `rt[].compute(...)` entry per DAG, `0` TLS (`LD-5`) |
| **Deterministic Simulation Testing (`SimProactor`)** | `CoreShard[SimProactor](config=ProactorConfig(seed=..., sim_faults=SimFaultConfig(...)))` | Testing generic `def run_protocol[I: Io](mut io: I)` and resilience policies under deterministic short-I/O, reordering, and virtual time | `0` instructions / `0 ns` overhead on `DefaultProactor` (`comptime if Self.P == SimProactor`) |

---

## Quickstart & Feature Examples

All 6 inline Mojo 1.3 examples below are CI-verified verbatim in [`tests/test_readme_quickstart.mojo`](tests/test_readme_quickstart.mojo) (`pixi run test-quickstart`, `--Werror` at both `-O0` and `-O2`).

### 1. Parallel Compute (`with Runtime`, `parallel_reduce`, & `Runtime.compute`)

```mojo
from perno import ComputeCtx, Runtime, RuntimeConfig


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

**Why it matters:** Unpromoted `join_pure` splits cost `0.921 ns`, `Runtime.compute()` short-task RTT is `0.445 µs`, and 4-core Heartbeat scaling reaches `4.13×` on Tree-Sum (`1.801 ms`) and `3.21×` on Quicksort (`3.974 ms`) with `0` hot-path allocations.

---

### 2. Async TCP Echo (`FiberExecutor.run_fiber` + `ClosingListener`/`ClosingStream`)

```mojo
from perno import (
    CoreShard,
    FiberExecutor,
    FiberIo,
    IoGroup,
    SockAddr,
    TcpListener,
    TcpStream,
)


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

**Why it matters:** Stackful fibers switch in `7.237 ns` (`16.833 ns` spawn+run+recycle), `Closing*` handles close automatically on scope exit, and `RecvStream.next_scoped` recycles linear `BufLease` buffers with `0` steady-state heap allocations.

---

### 3. Compute DAG Pipelines, `comptime_run`, Mermaid & Zero-Cost Tracing (`perno.pipeline` + `perno.introspect`)

```mojo
from perno import Runtime, RuntimeConfig
from perno.introspect import rt_run_traced, to_mermaid
from perno.pipeline import (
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

### 4. Register-Fused SIMD Compute (`perno.simd` + `par_span`)

```mojo
from std.collections import MutSpan

from perno import Runtime, RuntimeConfig
from perno.simd import BiasSimd, CastSimd, ClampSimd, ScaleSimd, par_span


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
    CoreShard,
    Duration,
    FiberExecutor,
    FiberIo,
    IoError,
    ProactorConfig,
    SimProactor,
    StopToken,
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
from perno import (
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

**Why it matters:** Layer-0 P2300 pipelines run at `0.430 ns` static / `2.434 ns` dynamic `OpState` with zero heap allocations, while hybrid `SlabAllocator[STATS]` lets production `SlabAllocator()` (`0` stat insns in `-O3` ASM) coexist with per-instance `StatsSlabAllocator()` telemetry.

---

## Deep-Dive Guides

All technical specifications, API details, ASM proofs, and architectural trade-offs live in the focused guides:

| Guide | What's Inside |
| :--- | :--- |
| **[Layer-0 P2300 & Linear Safety](docs/layer0-p2300-and-linear-safety.md)** | Layer-0 P2300 senders, `\|` / `&` / `group` algebra, linear `not Deinitable` `BufLease` / `InFlightOp`, `StopToken`, and zero-alloc `OpState` mechanics. |
| **[Compute Pipelines & SIMD](docs/compute-pipelines-and-simd.md)** | Heartbeat fork-join, single-entry `perno.pipeline` DAGs, `comptime_run`, Mermaid/DOT introspection, zero-cost `Tracing`, and register-fused `perno.simd`. |
| **[Fibers, Resilience & DST](docs/fibers-resilience-and-dst.md)** | Layer-1 stackful fibers (`FiberExecutor` / `IoGroup` / `Closing*`), zero-TLS `perno.resilience`, and `SimProactor` deterministic simulation testing. |
| **[Memory, Packaging & GPU](docs/memory-packaging-and-gpu.md)** | Hybrid `SlabAllocator[STATS]`, `TimingWheel` / `CalibratedClock`, cross-platform proactors, Apache-2.0 `.mojoc` packaging, and standalone `perno_gpu`. |
| **[Architecture & ABI Specification (`DESIGN.md`)](DESIGN.md)** | Full living architecture specification and ABI tables. |

---

## Runnable Examples

All 9 examples are CI-verified at both `-O0` and `-O2` with `0` compiler warnings via `pixi run test-examples` (the 8 core examples use only top-level `from perno import ...`, and `examples/ergonomic_pipelines.mojo` showcases the opt-in Option B submodules alongside hybrid `StatsSlabAllocator`):

- [`examples/tcp_echo.mojo`](examples/tcp_echo.mojo) — Multi-client TCP echo server with `with Runtime`, `FiberExecutor`, `ClosingListener`/`ClosingStream`, `IoGroup.for_io`/`spawn(io, stream^, ...)`, `RecvStream.next_scoped`, `SockAddr.localhost(0)`, and graceful `StopSource` shutdown.
- [`examples/http_server.mojo`](examples/http_server.mojo) — Concurrent HTTP/1.1 server with zero-copy `BufLease` pipelined request parsing (`RecvStream.next_scoped`), `StringSpan` routing (`200 OK` / `404 Not Found`), keep-alive connections, and graceful `StopSource` shutdown.
- [`examples/rpc_timeout_cancel.mojo`](examples/rpc_timeout_cancel.mojo) — Client/server RPC using `Duration.ms(...)`, `Io.sleep`, `TcpStream.recv_timeout`, `WithStopToken` canceling a 10s `SleepSender`, and `TcpListener.accept_stoppable`.
- [`examples/async_fanout_race.mojo`](examples/async_fanout_race.mojo) — Structured concurrency showcasing scatter-gather fan-out (`IoGroup` + `oneshot_channel` with `SendInt`/`SendString`), hedged request racing (`io_select` canceling the slow primary), and a pure Layer-0 zero-alloc P2300 pipeline (`Just` / `Then` / `LetValue` / `WhenAll` / `WithTimeout` on `CoreShard.block_on`).
- [`examples/udp_and_fs.mojo`](examples/udp_and_fs.mojo) — Async UDP ping-pong and async file I/O with `ClosingUdpSocket`, `ClosingFile`, `OpenOptions` presets, `StringSpan`, and short-I/O-safe `write_all_at`/`read_exact_at`.
- [`examples/parallel_quicksort.mojo`](examples/parallel_quicksort.mojo) — Multi-core parallel quicksort (`DisjointSpan` + `join_recurse`), `Runtime.parallel_reduce`, and async `oneshot_channel[SendInt]()` with moved `OneshotSender`.
- [`examples/parallel_analytics.mojo`](examples/parallel_analytics.mojo) — Multi-core data analytics & IPC pipeline: parallel in-place transforms (`Runtime.parallel_for_chunks` + `DisjointSpan[Float64]`), single-pass `(sum, min, max)` `Runtime.parallel_reduce`, concurrent `ctx.join_pure` + recursive `join_recurse` dot-product & L2² norm, and batched lock-free `CoreSpscChannel` (`B=64`) streaming.
- [`examples/dst_protocol_test.mojo`](examples/dst_protocol_test.mojo) — One generic `def run_protocol[I: Io](mut io: I, ...)` executed on BOTH live `DefaultProactor` and 20 fault-injected `SimProactor` seeds (`100` simulated seconds in `< 1 ms` wall time).
- [`examples/ergonomic_pipelines.mojo`](examples/ergonomic_pipelines.mojo) — End-to-end ergonomics showcase: single-entry Heartbeat compute DAGs (`|` / flat `&` / `group`, capturing `{imm}` closures, `comptime_run`, `GraphStats`, `to_mermaid()`, lock-free `rt_run_traced` + `format_trace()`), Layer-0 P2300 `|`/`&`/`group` senders, deterministic `SimProactor` virtual-time resilience (`retry`, `timeout`, `fallback`, `hedged_race`), register-fused `FusedSimd` (`ScaleSimd | BiasSimd | ClampSimd | CastSimd`) + `par_span` on `Runtime`, and coexisting `StatsSlabAllocator` + `SlabAllocator[False]` without `-D PERNO_SLAB_STATS=1`.

---

## Architecture Overview & Feature Gating

Perno is organized as a strictly acyclic, layered system with cycle-free public re-exports in `perno/__init__.mojo` and each subpackage `__init__.mojo`. Optional capabilities follow a strict three-way gating discipline:

- **Option B (Opt-in submodules + compile-time parameters / `comptime if` DCE)** — Default for standalone or generic-boundary features (`perno/pipeline/`, `perno/introspect/`, `perno/simd/`, `perno/resilience/`): 0 bytes and 0 runtime cost when unused, and fully composable from precompiled `perno.mojoc` without `-D` flags.
- **Hybrid (`struct SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS]`)** — Used inside non-generic core runtime structs (`CoreShard`, `Runtime`, `FiberExecutor`, `ProactorIo`) to avoid viral type-parameter contagion while still allowing per-instance `StatsSlabAllocator` (`SlabAllocator[STATS=True]`) alongside zero-overhead `SlabAllocator[False]` in the same binary and across `.mojoc` without `-D PERNO_SLAB_STATS=1`.
- **Option A (Separate package)** — Keeps external heavy/license-distinct dependencies isolated (`perno_gpu/` for Modular MAX GPU, preserving `LD-6`: zero `max` imports anywhere in core `perno/`).

### Acyclic Layered DAG (Level 0 → Level 8)

- **Level 0 — `perno/sys/`**: Zero-dependency OS ABI bindings and `comptime assert` layout checks (`arch`, `posix`, `thread`, `socket`, `linux_uring`, `linux_epoll`, `macos_kqueue`).
- **Level 1 — `perno/sync/`**: 128-byte cache-line-isolated lock-free IPC (`RigtorpSpsc` with relaxed owner loads, read-only spins, `try_pop_into`, wrap-safe `len()`, and 4×-unrolled bitmasked `try_push_batch`/`try_pop_batch` with `0` `bl _memcpy` reaching `1,123 M/s` at `B=64`; wait-free `VyukovMpscQueue` with 8-byte `VyukovMpscNode` ABI overlay, single-item tail-safe `has_pending_nonblocking()`, and 16B `__union PopResult`; `ONESHOT_NOTIFYING`-safe `Oneshot`; `CoreSpscChannel` `Span` batch/bind helpers; slab-reclaiming `CoreMpscChannel` with generic `send_slab[STATS]` / `try_recv_slab[STATS]`).
- **Level 2 — `perno/core/`**: Zero-vtable P2300 sender/receiver execution core (`2.43 ns` dynamic `LetValue+Then`, `0.43 ns` static fused, compile-time `comptime assert` Error/Value type safety), Layer-0 operator algebra (`perno/core/algebra.mojo`, `ComposableSender`, `SenderAdaptor`, `|` pipe via `then`/`let_value`/`with_timeout`/`with_stop_token`, associatively flattened `&` via variadic `WhenAllFlat`, explicit `group(...)` nesting, `pipe(...)`), 8B `TrivialRegisterPassable` `Duration`, complete `IoError.write_to`, explicitly whitelisted zero-cost `SendInt`/`SendScalar`/`SendString`/`SendBytes`, 32B intrusive operation headers, standalone depth-safe trampoline drain, conditionally-`Deinitable` `PinnedSlot`, 16B/72B `__union SelectValue`, multishot-`F_MORE`-safe & pre-submit-unwind-safe linear `not Deinitable` `InFlightOp`/`OwnedInFlightOp` & origin-tracked `BufLease` / `BufLeaseScope` / `ScopedInFlightOp`, and stop-token cancellation (`OptionalStopSlot` + `WithStopToken` + `WithTimeout` / `SleepSender`).
- **Level 3 — `perno/mem/`**: `CalibratedClock` (`TrivialRegisterPassable`, `UInt128` widening multiply + `comptime shift=32` + saturating `ns_to_raw`), `HugeArena` (`align_up` + invalid-arg guard), `CancelQuarantine` (`CQE_F_MORE`-safe), **Hybrid `SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS]`** (`DEFAULT_SLAB_STATS = get_defined_bool["PERNO_SLAB_STATS", False]()`, `ENABLE_SLAB_STATS = DEFAULT_SLAB_STATS`, `StatsSlabAllocator = SlabAllocator[STATS=True]`, 128B `SegmentHeader`, 2-hop `_hot_free[cls]` + `free_class`/`free_typed[T]` at `1.76 ns` Burst64, hybrid untyped `free` at `2.72 ns`, `free_remote_raw`; `-O3` ARM64 ASM verified 0 stat-tracking instructions on `SlabAllocator[False]`: `alloc_class` 6 vs 13 insns, `free_class` & `free` 10 vs 16 insns), and 4-level branchless `TimingWheel` (`4.19 ns` mixed L0–L3, `UInt128` saturating deadlines, re-entrant-safe `_firing_head` splice, O(1) bitmap revolution jump).
- **Level 4 — `perno/proactor/`**: `Proactor` (`traits.mojo`) + cross-platform `DefaultProactor`, `ProactorConfig(seed=..., sim_faults=SimFaultConfig(...))`, deterministic `SimProactor` (virtual clock, parked recv/accept waiters, virtual TCP & virtual FS tables), ABI-locked 128B-`FdSlot` `ReadinessAdapter` (32-bit FD generation tagging, `peer_eof` propagation, `connect_pending` cancel drain) + SOTA `KqueueProactor` (`kevent64`, zero-copy `ref ev`, `ev.data` `read_avail_hint`, gated Dekker fence, stale-`changelist` purge on close), `IoUringProactor` (Linux 5.15–6.15+, O(1) `_fd_to_fixed_slot`, 16B AoS `_BufSlotMeta`, batched incremental `IOU_PBUF_RING_INC` slice offsets + OOB clamp, `SEND_ZC` `WAIT_NOTIF`/`F_NOTIF`), opt-in `EpollProactor`.
- **Level 5 — `perno/sched/`**: `CoreShard[P = DefaultProactor]` 9-step thread-per-core reactor loop (embeds `SlabAllocator[]` with zero viral type parameters, `ParkState` `EnumLike`, batched SPSC drain, `comptime if Self.P == SimProactor` virtual clock, `oneshot`/`bind_spsc`), 128B oldest-first `ComputeWorkerSlot` deque + `QOS_CLASS_USER_INITIATED` `HeartbeatMonitor` + `DisjointSpan[T]` / `join_recurse` / `join_recurse_raises` / `join_pure` / `ComputeCtx.parallel_for`/`parallel_reduce`, `OwnedPointer`-pinned `Runtime[P = DefaultProactor]` with `with Runtime(RuntimeConfig(...)) as rt:`, adaptive-spin zero-alloc `compute` (`0.45 µs` short-task RTT) / `parallel_for` / `parallel_reduce` / `block_on` / `run_fiber` and Shard-0 `StopSource` shutdown quiescing (Apple Silicon P-core / opt-in E-core topology).
- **Level 6 — `perno/fiber/`**: Zero-alloc stack-top-CB stackful fibers (naked direct-`ret` ARM64 + RSB-safe x86_64 `pop.inline_asm` + `.s` DWARF CFI oracle, zero-RAS-drift direct entry + one-way tail-called restore at `16.8 ns` spawn+run+recycle, outlined lazy-`madvise` `StackPool`, single-`poll_and_wait` idle loop, origin-tracked `FiberExecutor[P = DefaultProactor]` & `FiberIo[P = DefaultProactor]` with `SimProactor` virtual clock, generic `run_fiber[R, F]`, & abandoned `async_op` stop-cancellation before stack unmap) with guard pages and `sigaltstack` overflow diagnostics.
- **Level 6b/7a (Opt-in Option B) — `perno/pipeline/` & `perno/introspect/`**: Parallel Heartbeat compute DAGs (`|` sequential, associatively flattened `&` parallel fan-out, `group(...)` nested tuples, `{imm}` closures `stage(...)`, `Owned*` stages, `spread`, `zip_stages`, `branch`, `map_stage`, `reduce_stage`, `map_reduce_stage`, `named[...]`) entering `rt[].compute(...)` **once** for the entire DAG; stateless `perno/pipeline/compt.mojo` (`comptime_run[x]` compile-time evaluation + Heartbeat parallel runtime execution); static introspection (`GraphStats`, `to_mermaid()`, `to_dot()`); and zero-cost `Tracing` (`IS_TRACING=False` compiles away 100% of tracing/clock code in `-O3` ASM; `IS_TRACING=True` captures spans in lock-free `@align(128)` stack-resident `BranchTraceBuffer`s merged after `&` joins + `format_trace()`).
- **Level 6b/7a (Opt-in Option B) — `perno/simd/`**: Register-fused SIMD elementwise compute (`SimdKernel`, `FusedSimd` `|` chaining via `std.algorithm.vectorize`, `ScaleSimd`, `BiasSimd`, `LinearSimd` FMA, `ClampSimd`, `CastSimd`, `SimdFn`) and cache-tiled `ParSpanStage` / `par_span` over `DisjointSpan[T]` + `ComputeCtx` / `Runtime.parallel_for_chunks` (zero-copy `Span`/`MutSpan` with `alloc_spy == 0`, plus `List` convenience overloads; 5-stage chain compiles to an 11-insn NEON loop with 0 intermediate buffers).
- **Level 7 — `perno/io/`**: Monomorphized `Io(BufferRecycler)` (`traits.mojo`) with `sleep(Duration)`/`yield_now()` and virtual-DST TCP/FS hooks, `StopAwareSender`-safe `EagerIo`, origin-tracked `ProactorIo[P = DefaultProactor]`, `IoGroup.for_io(io)` + move-only `spawn(io, arg^, handler)`, `Span[mut=True, UInt8, _]` reads & zero-copy `StringSpan` writes, `SockAddr.parse`/`localhost`/`any`/`Equatable`, `ClosingListener`/`ClosingStream`/`ClosingUdpSocket`/`ClosingFile`/`ScopedIoLease`, `OpenOptions` presets, `File.write_all_at`/`read_exact_at`, `RecvStream.next_scoped`/`next_or_eof`, `TcpStream.recv_timeout`, `TcpListener.accept_stoppable`, and stop-aware `RecvTimeoutSender` / `RecvBufferedTimeoutSender`.
- **Level 7b (Opt-in Option B) — `perno/resilience/`**: Zero-TLS (`LD-5`), real `StopToken` resilience combinators across both Layer-0 P2300 zero-alloc `ComposableSender`/`SenderAdaptor` stages (`RetryPolicy`, `Retry` on `TimingWheel`/`SleepSender`, `Fallback`, `Recover`, `Timeout`, `AfterDelay`, immediate/hedged `Race`, `HedgedSelect` — preserving linear `BufLease` and never masking `STOPPED`/cancellation) and Layer-1 `Io`/`FiberIo` helpers (`sleep_stoppable`, `retry`, `fallback`, `recover`, `timeout`, `race`, `hedged_race`) deterministic under `SimProactor` virtual-time DST and live `DefaultProactor`.
- **Level 8 (Option A) — `perno_gpu/`**: Standalone package bridging Perno reactors to 4096B DMA-aligned `MaxHostBuffer`, spinlock-protected atomic single-completion `GpuCompletionBridge` / `MaxCompletionFlag` non-blocking polling (zero blocking `DeviceEvent.synchronize()`), and composable fused GPU pipelines (`perno_gpu/perno_gpu/pipeline.mojo`: 14-op `DevicePassable` `GpuOpTable`, `FusedGpuStage` `|` fusion + affine folding, `GpuPipelineExecutor`, and `BL-07` origin-tracked Layer-0 `GpuPipelineSender` / `GpuPipelineOp`, with `-D PERNO_GPU_ENABLE_MAX_DEVICE=1` guarded device hooks; core `perno/` retains zero `max` imports under `LD-6`).

---

## Packaging & Downstream `.mojoc` Usage

Perno builds cleanly into precompiled Mojo packages (`.mojoc`) with `--Werror` (zero warnings, zero import cycles) and ships a standard `rattler-build` conda recipe at [`conda.recipe/recipe.yaml`](conda.recipe/recipe.yaml):

```bash
# Precompile core `perno` and optional `perno_gpu` into `package/`
pixi run build-package        # -> package/perno.mojoc
pixi run build-gpu-package    # -> package/perno_gpu.mojoc

# Consume `perno.mojoc` from any downstream project (no raw `.mojo` sources needed)
mojo run -I /path/to/package app.mojo
mojo build -O3 -I /path/to/package app.mojo -o app

# Run isolated user-perspective `.mojoc` consumer tests (copies ONLY `.mojoc` into /tmp)
pixi run test-mojoc

# Build conda packages via rattler-build (installs ${PREFIX}/lib/mojo/*.mojoc,
# pins mojo-compiler via pin_compatible('mojo-compiler', exact=true))
pixi exec rattler-build build --recipe conda.recipe/recipe.yaml
pixi exec rattler-build build --recipe perno_gpu/conda.recipe/recipe.yaml
```

Because `.mojoc` preserves non-elaborated Mojo IR, downstream consumers get full access to the three-tier API (`perno`, `perno.spi`, `perno.experimental` — see [`COMPATIBILITY.md`](COMPATIBILITY.md)), one-line `perno.run` / `perno.sim_run` entry points, all opt-in Option B submodules (`perno.pipeline`, `perno.introspect`, `perno.simd`, `perno.resilience`, `perno.bytes`, `perno.service`), per-instance hybrid `SlabAllocator()` (`STATS=False`) alongside `StatsSlabAllocator()` without `-D PERNO_SLAB_STATS=1`, plus standalone Option-A packages `perno_gpu/` (non-blocking MAX GPU bridge, `PinnedBufPool`, `DynamicBatcher`) and `perno_py/` (GIL-releasing Python interop).

---

## Build & Verification

Requires Mojo 1.3+ (`mojo >= 1.3.0.dev0`) managed via `pixi` (using Modular's `max-nightly` channel + `conda-forge`) or a `uv` nightly wheel environment (see [`COMPATIBILITY.md`](COMPATIBILITY.md) for full `pixi`, `uv`, and `rattler-build` guides):

```bash
# Run full unit, integration, example, DST, compile-fail, cross-compile & `.mojoc` suites
pixi run test
pixi run test-dst
pixi run test-compile-fail
pixi run test-cross
pixi run test-mojoc

# Individual suites (all wired into `pixi run test`)
pixi run test-abi
pixi run test-mem
pixi run test-slab-hybrid
pixi run test-sync
pixi run test-core
pixi run test-core-algebra
pixi run test-kqueue
pixi run test-linux-policy
pixi run test-sched
pixi run test-fiber
pixi run test-io
pixi run test-resilience
pixi run test-pipeline
pixi run test-simd
pixi run test-gpu
pixi run test-gpu-pipeline
pixi run test-challenger
pixi run test-regressions
pixi run test-quickstart
pixi run test-examples

# Global `-D PERNO_SLAB_STATS=1` verification
mojo run -I . -D PERNO_SLAB_STATS=1 tests/test_mem_clock_wheel.mojo
mojo run -I . -D PERNO_SLAB_STATS=1 tests/test_sync.mojo
mojo run -I . -D PERNO_SLAB_STATS=1 tests/test_slab_hybrid.mojo

# Format all Mojo sources
pixi run format

# Phase 2 & Phase 6 benchmarks and seeded fuzzers
pixi run bench-l0
pixi run bench-micro
pixi run bench-macro
mojo build -O2 -I . bench/bench_fuzz.mojo -o /tmp/perno_bench_fuzz && /tmp/perno_bench_fuzz

# Fiber ASM oracle microbenchmark (-D PERNO_FIBER_USE_ASM_ORACLE=1)
pixi run build-fiber-asm
pixi run build-alloc-spy
mojo build -O3 -I . -D PERNO_FIBER_USE_ASM_ORACLE=1 -Xlinker /tmp/perno_fiber_switch.o bench/bench_micro.mojo -o /tmp/perno_bench_micro_asm && DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib /tmp/perno_bench_micro_asm
```

### Verified Performance Highlights (Apple M1 `-O3`, `alloc_spy == 0`)

All timings below are 100% raw wall-clock measurements (`0` loop-overhead subtraction) measured sequentially on an idle host with `DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` verifying **`0` hot-path heap allocations** across every timed workload:

| Metric | Perno (`-O3`) | SOTA Reference (`clang++ -O3` / `rustc -O` / `zig`) | Notes |
| :--- | :---: | :---: | :--- |
| **L0 `OpState` Static / Dynamic (`LetValue+Then`)** | **`0.430 ns`** / **`2.434 ns`** | — | `128 B` `OpState`, beats `< 3.0 ns` L0 budget |
| **`SlabAllocator[False]` Single / Burst64 (`free_class`)** | **`2.722 ns`** / **`1.761 ns`** | — | 2-hop `_hot_free[cls]`; `0` stat insns in `-O3` ASM |
| **`TimingWheel` Sweep / Mixed `RandL0-3`** | **`4.218 ns`** / **`4.185 ns`** | — | Branchless 4-level wheel |
| **`CoreShard` Local LIFO Push+Pop+Run** | **`2.114 ns`** | — | At 13-instruction ARM64 indirect-call floor |
| **`RigtorpSpsc` 2T Stream (`B=16` / `B=64` P+P)** | **`386.0 M/s`** / **`1,122.9 M/s`** | `181–308 M/s` (C++20) / `196–312 M/s` (Rust, `B=16`) | `0` `bl _memcpy`, `0.891 ns/op` (`>1.1B msgs/s`) at `B=64` |
| **`RigtorpSpsc` 2T Cross-Core RTT (P+P)** | **`118.2 ns`** | `238.5–266.0 ns` (C++20) / `254.5–264.4 ns` (Rust) | `59.1 ns` 1-way cross-core latency |
| **`FiberContext` Switch (ARM64 naked `pop.inline_asm`)** | **`7.237 ns`** | `8.07–8.10 ns` (C++20) / `7.96–7.97 ns` (Zig) | Naked ARM64 & RSB-safe x86_64 |
| **`FiberExecutor` Spawn+Run+Recycle (20K)** | **`16.833 ns/fiber`** | — | Zero-RAS-drift direct entry + one-way restore, `0` allocs |
| **`Runtime.compute()` Short-Task RTT** | **`0.445 µs`** | — | Clock-paced adaptive spin, `0` allocs |
| **4-Core Tree-Sum (`16.7M`) / Quicksort (`262K`)** | **`1.801 ms` (`4.13×`)** / **`3.974 ms` (`3.21×`)** | `2.48 ms` / `4.85–5.09 ms` (C++20); `2.46–2.50 ms` / `4.24–5.11 ms` (Rust) | Beats C++20 & Rust on both Tree-Sum & Quicksort |
| **HTTP/1.1 P16 2T (`32c`) / TCP Echo 1KB (`64c`)** | **`3,151,199 QPS`** / **`217,665 QPS` (`p99=327.7 µs`)** | `1.31M–1.35M QPS` (C++20 `kevent64`, 32c) | `0` write arms, `168 B/conn` (`128 B` `FdSlot`), `0` allocs |
| **Linux `io_uring` `lookup_fixed_slot` / `BufRing`** | **`0.335–0.598 ns`** / **`1.297 ns`** | — | `0` `idiv`, `0` `debug_assert`, x86_64 `-O3` ASM verified |

### Platform & Hardware Verification Boundary

- **Executed Live on macOS Apple Silicon (`arm64-apple-darwin27.2.0`)**: All **`289/289`** `TestSuite` tests across 28 suite runs (`pixi run test` 217/217 across 20 runs — including `8/8` verbatim README example & export tests in `tests/test_readme_quickstart.mojo` — plus `9/9` CI-checked `examples/` at `-O0`/`-O2`, `test-dst` 3/3, `test-compile-fail` 13/13, `test-cross` 9/9, `-D PERNO_SLAB_STATS=1` `-O2 --Werror` 29/29, isolated `test-mojoc-core` 9/9 `mojo run --Werror` + 9/9 `mojo build --Werror -O3` with `PERNO_REQUIRE_ALLOC_SPY=1`, plus isolated `test-mojoc-gpu`, `0` warnings, `122/122` formatted `.mojo` files): `perno/sys/*`, `perno/sync/*`, `perno/mem/*`, `perno/core/*`, `KqueueProactor` (`kevent64`), `SimProactor` DST, `CoreShard`/`HeartbeatMonitor`/`Runtime`, stackful `Fiber` (`pop.inline_asm` + `switch_aarch64_darwin.s`), `Io`/`Tcp`/`Udp`/`File`, opt-in `perno/pipeline/`, `perno/introspect/`, `perno/simd/`, `perno/resilience/`, standalone `perno_gpu/` bridge + fused GPU pipeline, `bench-l0` (2T TCP P16 HTTP `772,545 QPS` / RESP `932,061 QPS`, `AF_UNIX` RESP `459,105 QPS` / `p50=2.17 µs`, `0` allocs, `0` write arms), `bench-micro` (`0` hot-path allocs, `2.434 ns` dynamic L0, `2.722 ns` single / `1.761 ns` Burst64 slab, `4.185 ns` mixed L0–L3 wheel, `168 B/conn` idle footprint), and `bench-macro` (`2T` HTTP P16 32c `3,151,199 QPS`, `1KB` Echo 64c `217,665 QPS` / `p99=327.7 µs` L0 & `205,579 QPS` / `p99=344.1 µs` FiberIo, `1.801 ms` 4-core Tree-Sum & `3.974 ms` Quicksort, `0` allocs).
- **Cross-Compiled & Policy-Verified on macOS**: Linux `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu` LLVM IR / assembly generation (`--emit=llvm`, `--emit=asm`), including the acyclic top-level `perno` prelude, opt-in Option B submodules, `perno_gpu`, and `DefaultProactor`, ABI `comptime assert` checks, `.s` context-switch assembly, and Linux `IoUringProactor` 4-tier probe & explicit `LD-3` `epoll` fallback policy state machines.
- **Requires Native Target OS / GPU Hardware for Live Execution**: Live Linux kernel `io_uring_setup` / `io_uring_enter` / `epoll_wait` syscalls (Linux 5.15–6.15+) and live `max.gpu.host` DMA / device execution require native Linux or MAX GPU hosts (core `perno/` itself retains zero `max` imports under `LD-6`).

---

## License & Notices

- **Core `perno`**: Licensed under the **Apache License, Version 2.0** (see [`LICENSE`](LICENSE) and [`COMPATIBILITY.md`](COMPATIBILITY.md)).
- **Optional `perno_gpu/` & `perno_py/`**: The Perno integration code under `perno_gpu/` and `perno_py/` is Apache-2.0, while optional use combined with Modular's **MAX SDK** (`max` package / GPU runtime) remains subject to the **MAX License** for Modular MAX components. Core `perno/` retains zero `max` and zero `std.python` imports (`LD-6`).
