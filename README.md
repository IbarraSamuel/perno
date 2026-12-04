# Perno

**Perno** is a thread-per-core, zero-allocation async I/O and compute runtime written in pure Mojo 1.3.

**Priority Hierarchy**: `1. Speed → 2. Safety → 3. Robustness → 4. Ease of use`

---

## Choosing Your Layer

All user-facing types and functions are re-exported from the top-level `perno` package alongside `DefaultProactor` (`KqueueProactor` on macOS, `IoUringProactor` on Linux, `WindowsIocpProactor` on Windows), which is the default type parameter on `Runtime`, `CoreShard`, `FiberExecutor`, `FiberIo`, and `ProactorIo`.

| Layer / Mode | Entry Points | Best For | Overhead / Trade-off |
| :--- | :--- | :--- | :--- |
| **Layer 1: Stackful Fibers (`Io` + `IoGroup`)** *(Recommended default)* | `with Runtime(...) as rt: rt[].run_fiber(...)`, `FiberExecutor(shard).run_fiber(...)`, `IoGroup.for_io(io)`, `ClosingListener` / `ClosingStream` / `ClosingFile` / `ClosingUdpSocket`, `TcpStream.recv_timeout`, `Io.sleep(Duration)` | Network servers, RPC clients, file/UDP services, structured concurrency, and any protocol written once as `def proto[I: Io](mut io: I)` | `17.7 ns` spawn+run+recycle, `0` steady-state allocs, straightforward sequential control flow (`try`/`with`/loops) |
| **Layer 0: P2300 Senders (`core` + `proactor`)** | `Just`, `Then`, `LetValue`, `WhenAll`, `IoSelect`, `WithTimeout`, `WithStopToken`, `SleepSender`, `RecvBufferedSender`, `SendSender`, `CoreShard.block_on` | Ultra-low-latency custom pipelines (e.g., pipelined HTTP/RESP parsers, zero-copy `BufLease` loops) where even a fiber stack is unnecessary | `0.43 ns` static fused / `2.51 ns` dynamic `OpState`, `128 B` pinned state, `0` allocs, zero vtables |
| **Parallel Compute (`Heartbeat` + `DisjointSpan`)** | `rt[].compute(...)`, `rt[].parallel_for(...)`, `rt[].parallel_reduce(...)`, `DisjointSpan[T]`, `join_pure`, `join_recurse`, `join_recurse_raises`, `oneshot_channel[SendInt]()` | CPU-bound fork-join divide-and-conquer (quicksort, tree reductions, range scans) co-scheduled on the same P-core shards | `0.96 ns` unpromoted `join_pure`, `0.82–1.73 µs` `Runtime.compute` RTT, `3.1×–5.2×` 4-core scaling, `0` allocs |
| **Deterministic Simulation Testing (`SimProactor`)** | `CoreShard[SimProactor](config=ProactorConfig(seed=..., sim_faults=SimFaultConfig(...)))` | Testing generic `def run_protocol[I: Io](mut io: I)` under deterministic short-I/O, completion reordering, and virtual time (100s–250s simulated time in `< 4 ms`) | `0` instructions / `0 ns` overhead on `DefaultProactor` (`comptime if Self.P == SimProactor`) |

---

## Quickstart

Both examples below are CI-tested verbatim in [`tests/test_readme_quickstart.mojo`](tests/test_readme_quickstart.mojo) (`pixi run test-quickstart`).

### Parallel Compute (`with Runtime`, `parallel_reduce`, & `Runtime.compute`)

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

### Async TCP Echo (`FiberExecutor.run_fiber` + `ClosingListener`/`ClosingStream`)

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

---

## Runnable Examples

All 8 examples use only top-level `from perno import ...` (zero raw origin casts or `perno.sys.*`) and are CI-verified at both `-O0` and `-O2` with `0` compiler warnings via `pixi run test-examples`:

- [`examples/tcp_echo.mojo`](examples/tcp_echo.mojo) — Multi-client TCP echo server with `with Runtime`, `FiberExecutor`, `ClosingListener`/`ClosingStream`, `IoGroup.for_io`/`spawn(io, stream^, ...)`, `RecvStream.next_scoped`, `SockAddr.localhost(0)`, and graceful `StopSource` shutdown.
- [`examples/http_server.mojo`](examples/http_server.mojo) — Concurrent HTTP/1.1 server with zero-copy `BufLease` pipelined request parsing (`RecvStream.next_scoped`), `StringSpan` routing (`200 OK` / `404 Not Found`), keep-alive connections, and graceful `StopSource` shutdown.
- [`examples/rpc_timeout_cancel.mojo`](examples/rpc_timeout_cancel.mojo) — Client/server RPC using `Duration.ms(...)`, `Io.sleep`, `TcpStream.recv_timeout`, `WithStopToken` canceling a 10s `SleepSender`, and `TcpListener.accept_stoppable`.
- [`examples/async_fanout_race.mojo`](examples/async_fanout_race.mojo) — Structured concurrency showcasing scatter-gather fan-out (`IoGroup` + `oneshot_channel` with `SendInt`/`SendString`), hedged request racing (`io_select` canceling the slow primary), and a pure Layer-0 zero-alloc P2300 pipeline (`Just` / `Then` / `LetValue` / `WhenAll` / `WithTimeout` on `CoreShard.block_on`).
- [`examples/udp_and_fs.mojo`](examples/udp_and_fs.mojo) — Async UDP ping-pong and async file I/O with `ClosingUdpSocket`, `ClosingFile`, `OpenOptions` presets, `StringSpan`, and short-I/O-safe `write_all_at`/`read_exact_at`.
- [`examples/parallel_quicksort.mojo`](examples/parallel_quicksort.mojo) — Multi-core parallel quicksort (`DisjointSpan` + `join_recurse`), `Runtime.parallel_reduce`, and async `oneshot_channel[SendInt]()` with moved `OneshotSender`.
- [`examples/parallel_analytics.mojo`](examples/parallel_analytics.mojo) — Multi-core data analytics & IPC pipeline: parallel in-place transforms (`Runtime.parallel_for_chunks` + `DisjointSpan[Float64]`), single-pass `(sum, min, max)` `Runtime.parallel_reduce`, concurrent `ctx.join_pure` + recursive `join_recurse` dot-product & L2² norm, and batched lock-free `CoreSpscChannel` (`B=64`) streaming.
- [`examples/dst_protocol_test.mojo`](examples/dst_protocol_test.mojo) — One generic `def run_protocol[I: Io](mut io: I, ...)` executed on BOTH live `DefaultProactor` and 20 fault-injected `SimProactor` seeds (`100` simulated seconds in `< 1 ms` wall time).

---

## Architecture Overview

Perno is organized as a strictly acyclic, layered system with cycle-free public re-exports in `perno/__init__.mojo` and each subpackage `__init__.mojo`:

- **Level 0 — `perno/sys/`**: Zero-dependency OS ABI bindings and `comptime assert` layout checks (`arch`, `posix`, `thread`, `socket`, `linux_uring`, `linux_epoll`, `macos_kqueue`, `windows_iocp`).
- **Level 1 — `perno/sync/`**: 128-byte cache-line-isolated lock-free IPC (`RigtorpSpsc` with relaxed owner loads, read-only spins, `try_pop_into`, wrap-safe `len()`, and 4×-unrolled bitmasked `try_push_batch`/`try_pop_batch` with `0` `bl _memcpy` reaching `738–1,083 M/s` at `B=64`; wait-free `VyukovMpscQueue` with 8-byte `VyukovMpscNode` ABI overlay, single-item tail-safe `has_pending_nonblocking()`, and 16B `__union PopResult`; `ONESHOT_NOTIFYING`-safe `Oneshot` with same-shard `local_worker` park/wake + cross-shard `ShardWaker` helpers; `CoreSpscChannel` `Span` batch/bind helpers; slab-reclaiming `CoreMpscChannel`).
- **Level 2 — `perno/core/`**: Zero-vtable P2300 sender/receiver execution core (`2.51 ns` dynamic `LetValue+Then`, `0.43 ns` static fused, compile-time `comptime assert` Error/Value type safety), 8B `TrivialRegisterPassable` `Duration` (`duration.mojo`), complete `IoError.write_to`, explicitly whitelisted zero-cost `SendInt`/`SendScalar`/`SendString`/`SendBytes`, 32B intrusive operation headers, standalone depth-safe trampoline drain, conditionally-`Deinitable` `PinnedSlot`, 16B/72B `__union SelectValue`, multishot-`F_MORE`-safe & pre-submit-unwind-safe linear `not Deinitable` `InFlightOp`/`OwnedInFlightOp` & origin-tracked `BufLease` / owning `BufLeaseScope` / `ScopedInFlightOp`, and stop-token cancellation (`OptionalStopSlot` + `WithStopToken` + `WithTimeout` / `SleepSender`).
- **Level 3 — `perno/mem/`**: `CalibratedClock` (`TrivialRegisterPassable`, `UInt128` widening multiply + `comptime shift=32` + saturating `ns_to_raw`), `HugeArena` (`align_up` + invalid-arg guard), `CancelQuarantine` (`CQE_F_MORE`-safe), `SlabAllocator` (2-hop `_hot_free[cls]` + `free_class`/`free_typed[T]` at `1.64–1.91 ns` Burst64, hybrid untyped `free`, `free_remote_raw`, opt-in `PERNO_SLAB_STATS`), 4-level branchless `TimingWheel` (`5.05 ns` mixed L0–L3, `UInt128` saturating deadlines, re-entrant-safe `_firing_head` splice & `next_deadline_ns`, O(1) bitmap revolution jump).
- **Level 4 — `perno/proactor/`**: `Proactor` (`traits.mojo`) + cross-platform `DefaultProactor`, `ProactorConfig(seed=..., sim_faults=SimFaultConfig(...))`, deterministic `SimProactor` (virtual clock, parked recv/accept waiters, virtual TCP port & virtual FS tables for full generic-protocol DST), ABI-locked 128B-`FdSlot` `ReadinessAdapter` (32-bit FD generation tagging, `peer_eof` propagation, `connect_pending` cancel drain) + SOTA `KqueueProactor` (`kevent64`, zero-copy `ref ev`, `ev.data` `read_avail_hint`, gated Dekker fence, stale-`changelist` purge on close), `IoUringProactor` (Linux 5.15–6.15+, O(1) `_fd_to_fixed_slot`, 16B AoS `_BufSlotMeta` with `0 idiv`/`0 debug_assert`, batched incremental `IOU_PBUF_RING_INC` slice offsets + OOB clamp, `SEND_ZC` `WAIT_NOTIF`/`F_NOTIF`), opt-in `EpollProactor`, `WindowsIocpProactor`.
- **Level 5 — `perno/sched/`**: `CoreShard[P = DefaultProactor]` 9-step thread-per-core reactor loop (`ParkState` `EnumLike`, batched SPSC drain, `comptime if Self.P == SimProactor` virtual clock, `oneshot`/`bind_spsc`), 128B oldest-first `ComputeWorkerSlot` deque + `QOS_CLASS_USER_INITIATED` `HeartbeatMonitor` + `DisjointSpan[T]` / `join_recurse` / `join_recurse_raises` / `join_pure` / `ComputeCtx.parallel_for`/`parallel_reduce`, `OwnedPointer`-pinned `Runtime[P = DefaultProactor]` with `with Runtime(RuntimeConfig(...)) as rt:`, adaptive-spin zero-alloc `compute` (`0.82–1.73 µs` short-task RTT) / `parallel_for` / `parallel_reduce` / `block_on` / `run_fiber` and Shard-0 `StopSource` shutdown quiescing (Apple Silicon P-core / opt-in E-core topology).
- **Level 6 — `perno/fiber/`**: Zero-alloc stack-top-CB stackful fibers (naked direct-`ret` ARM64 + RSB-safe x86_64 `pop.inline_asm` + `.s` DWARF CFI oracle, zero-RAS-drift direct entry + one-way tail-called restore at `17.1–17.7 ns` spawn+run+recycle, outlined lazy-`madvise` `StackPool`, single-`poll_and_wait` idle loop, origin-tracked `FiberExecutor[P = DefaultProactor]` & `FiberIo[P = DefaultProactor]` with `SimProactor` virtual clock, generic `run_fiber[R, F]`, & abandoned `async_op` stop-cancellation before stack unmap) with guard pages and `sigaltstack` overflow diagnostics.
- **Level 7 — `perno/io/`**: Monomorphized `Io(BufferRecycler)` (`traits.mojo`) with `sleep(Duration)`/`yield_now()` and virtual-DST TCP/FS hooks, `StopAwareSender`-safe `EagerIo`, origin-tracked `ProactorIo[P = DefaultProactor]`, `IoGroup.for_io(io)` + move-only `spawn(io, arg^, handler)` (`raises Error`, `raises IoError`, infallible), compile-time-enforced `Span[mut=True, UInt8, _]` reads & zero-copy `StringSpan` writes, `SockAddr.parse`/`localhost`/`any`/`Equatable`, `ClosingListener`/`ClosingStream`/`ClosingUdpSocket`/`ClosingFile`/empty-after-exit `ScopedIoLease`, `OpenOptions` presets, `File.write_all_at`/`read_exact_at`, `RecvStream.next_scoped`/`next_or_eof`, `TcpStream.recv_timeout`, `TcpListener.accept_stoppable`, and stop-aware `RecvTimeoutSender` / `RecvBufferedTimeoutSender`.
- **Level 8 — `perno_gpu/`**: Standalone package bridging Perno reactors to 4096B DMA-aligned MAX GPU pinned memory and spinlock-protected atomic single-completion `GpuCompletionBridge` (`notify_external` slot cleanup + atomic CAS `INIT -> SUBMITTED`, zero UAF/double-completion races; `perno/` itself has zero `max` dependency).

---

## Build & Verification

Requires Mojo 1.3+ (`mojo`) and `pixi` (offline-capable `pixi.toml` uses `mojo` from `PATH`):

```bash
# Run core test suites (or run all via `pixi run test`)
pixi run test-abi
pixi run test-mem
pixi run test-sync
pixi run test-core
pixi run test-kqueue
pixi run test-linux-policy
pixi run test-sched
pixi run test-fiber
pixi run test-io
pixi run test-gpu
pixi run test-challenger
pixi run test-regressions
pixi run test-quickstart
pixi run test-examples
pixi run test-dst
pixi run test-cross
pixi run test-compile-fail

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

All timings below are 100% raw wall-clock measurements (`0` loop-overhead subtraction) with `DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` verifying **`0` hot-path heap allocations** across every timed workload (post-Round-3 verified):

| Metric | Perno (`-O3`) | SOTA Reference (`clang++ -O3` / `rustc -O` / `zig`) | Notes |
| :--- | :---: | :---: | :--- |
| **L0 `OpState` Static / Dynamic (`LetValue+Then`)** | **`0.429 ns`** / **`2.510 ns`** | — | `128 B` `OpState`, beats `< 3.0 ns` L0 budget |
| **`SlabAllocator` Single / Burst64 (`free_class`)** | **`3.23–3.26 ns`** / **`1.64–1.68 ns`** | — | 2-hop `_hot_free[cls]` + hybrid untyped `free` |
| **`TimingWheel` Sweep / Mixed `RandL0-3`** | **`5.02 ns`** / **`5.05 ns`** | — | Branchless 4-level wheel (`2.30×` faster on mixed L0–L3) |
| **`CoreShard` Local LIFO Push+Pop+Run** | **`2.22–2.54 ns`** | — | At 13-instruction ARM64 indirect-call floor |
| **`RigtorpSpsc` 2T Stream (`B=16` / `B=64` P+P)** | **`173–373 M/s`** / **`465–1,083 M/s`** | `181–308 M/s` (C++20) / `196–312 M/s` (Rust, `B=16`) | `0` `bl _memcpy`, `>1B msgs/s` peak at `B=64` |
| **`RigtorpSpsc` 2T Cross-Core RTT (P+P)** | **`179.3–205.8 ns`** | `238.5–266.0 ns` (C++20) / `254.5–264.4 ns` (Rust) | `< 200 ns` RTT (`89.6–102.9 ns` 1-way) |
| **`FiberContext` Switch (ARM64 naked `pop.inline_asm`)** | **`7.62–9.45 ns`** | `8.07–8.10 ns` (C++20) / `7.96–7.97 ns` (Zig) | Naked ARM64 & RSB-safe x86_64; ASM oracle `9.49 ns` |
| **`FiberExecutor` Spawn+Run+Recycle (20K)** | **`17.70 ns/fiber`** | — | Zero-RAS-drift direct entry + one-way restore, `0` allocs |
| **`Runtime.compute()` Short-Task RTT** | **`0.82–1.73 µs`** | — | `50 µs` clock-paced adaptive spin, `0` allocs |
| **4-Core Tree-Sum (`16.7M`) / Quicksort (`262K`)** | **`1.80–1.97 ms` (`4.3×–5.2×`)** / **`4.06–4.46 ms`** | `2.48 ms` / `4.85–5.09 ms` (C++20); `2.46–2.50 ms` / `4.24–5.11 ms` (Rust) | Beats C++20 & Rust on both Tree-Sum & Quicksort |
| **HTTP/1.1 P16 2T (`32c`) / TCP Echo 1KB (`64c`)** | **`1.37M–1.52M QPS`** / **`205K QPS` (`p99=311 µs`)** | `1.31M–1.35M QPS` (C++20 `kevent64`, 32c) | `0` write arms, `168 B/conn` (`128 B` `FdSlot`), `0` allocs |
| **Linux `io_uring` `lookup_fixed_slot` / `BufRing`** | **`0.335–0.598 ns`** / **`1.297 ns`** | — | `0` `idiv`, `0` `debug_assert`, x86_64 `-O3` ASM verified |

### Platform & Hardware Verification Boundary

- **Executed Live on macOS Apple Silicon (`arm64-apple-darwin27.2.0`)**: All `192/192` tests across 17 `TestSuite` suites + `5/5` CI-checked `examples/` (`10/10` runs at `-O0`/`-O2`) + `12/12` `-D PERNO_SLAB_STATS=1` + `4/4` seeded fuzzers (`0` compiler warnings, `93/93` formatted `.mojo` files): `perno/sys/*`, `perno/sync/*`, `perno/mem/*`, `perno/core/*`, `KqueueProactor` (`kevent64`), `SimProactor` DST (`10,240+` seeds + dual-proactor 250 sim-sec generic protocol in `< 4 ms`), `CoreShard`/`HeartbeatMonitor`/`Runtime`, stackful `Fiber` (`pop.inline_asm` + `switch_aarch64_darwin.s`, `17.70 ns` zero-alloc spawn+run+recycle), `Io`/`Tcp`/`Udp`/`File`, `perno_gpu` bridge, `bench-l0` (`2T` TCP P16 HTTP `617K` / RESP `691K QPS`, `AF_UNIX` RESP RTT `2.17 µs` / `461K QPS`, `0` allocs, `0` write arms), `bench-micro` (`0` loop-overhead subtraction, `0` hot-path allocs, `2.51 ns` dynamic L0, `1.64–1.68 ns` Burst64 slab, `5.05 ns` mixed L0–L3 wheel, `168 B/conn` idle footprint), `bench-macro` (`2T` HTTP P16 `1.37M–1.52M QPS`, `1KB` Echo `205K QPS` / `p99=311 µs` L0 & `191K QPS` / `p99=360 µs` FiberIo, `1.80–1.97 ms` 4-core Tree-Sum & `4.06–4.46 ms` Quicksort, `0` allocs), and `bench/bench_fuzz.mojo` (`12,000` ops/suite, `0` crashes/leaks).
- **Cross-Compiled & Policy-Verified on macOS**: Linux `x86_64-unknown-linux-gnu`, Linux `aarch64-unknown-linux-gnu`, and Windows `x86_64-pc-windows-msvc` LLVM IR / assembly generation (`--emit=llvm`, `--emit=asm`), including the acyclic top-level `perno` prelude & `DefaultProactor` across all 3 targets, ABI `comptime assert` checks, `.s` context-switch assembly, and Linux `IoUringProactor` 4-tier probe & explicit `LD-3` `epoll` fallback policy state machines.
- **Requires Native Target OS / GPU Hardware for Live Execution**: Live Linux kernel `io_uring_setup` / `io_uring_enter` / `epoll_wait` syscalls (Linux 5.15–6.15+), live Windows `CreateIoCompletionPort` / `GetQueuedCompletionStatusEx` syscalls, and live `max.gpu.host` DMA / device execution require native Linux, Windows, or MAX GPU hosts (core `perno/` itself retains zero `max` imports under `LD-6`).

---

## Design Documentation

See [`DESIGN.md`](DESIGN.md) for the living architectural and ABI specification.
