# Perno

**Perno** is a thread-per-core, zero-allocation async I/O and compute runtime written in pure Mojo 1.3.

**Priority Hierarchy**: `1. Speed → 2. Safety → 3. Robustness → 4. Ease of use`

---

## Quickstart

All user-facing types and functions are re-exported from the top-level `perno` package alongside the cross-platform `DefaultProactor` (`KqueueProactor` on macOS, `IoUringProactor` on Linux, `WindowsIocpProactor` on Windows). Both examples below are CI-tested verbatim in [`tests/test_readme_quickstart.mojo`](tests/test_readme_quickstart.mojo) (`pixi run test-quickstart`).

### Parallel Compute (`Runtime.compute` & `parallel_reduce`)

```mojo
from perno import ComputeCtx, DefaultProactor, Runtime, RuntimeConfig


def main() raises:
    var cfg = RuntimeConfig()
    cfg.num_p_shards = 2
    var rt = Runtime[DefaultProactor](cfg)
    rt.start()

    def _sum_chunk(lo: Int, hi: Int) -> Int:
        var acc = 0
        for i in range(lo, hi):
            acc += i
        return acc

    def _add(a: Int, b: Int) -> Int:
        return a + b

    var total = rt.parallel_reduce(0, 10_000, 1024, 0, _sum_chunk, _add)

    def _fork_join(mut ctx: ComputeCtx) {imm total} -> Int:
        def _left(mut c: ComputeCtx) {imm total} -> Int:
            return total // 2

        def _right(mut c: ComputeCtx) {imm total} -> Int:
            return total - total // 2

        var pair = ctx.join_pure(_left, _right)
        return pair[0] + pair[1]

    var checked = rt.compute(_fork_join)
    rt.shutdown()
    print("sum =", total, "checked =", checked)
```

### Async TCP Echo (`FiberExecutor.run_fiber` + `ClosingListener`/`ClosingStream`)

```mojo
from perno import (
    CoreShard,
    DefaultProactor,
    FiberExecutor,
    FiberIo,
    IoGroup,
    SockAddr,
    TcpListener,
    TcpStream,
)


def main() raises:
    var shard = CoreShard[DefaultProactor](shard_id=UInt16(0))
    var exec = FiberExecutor(shard)

    def _echo_demo(mut io: FiberIo[DefaultProactor]) raises -> Int:
        with TcpListener.bind(io, SockAddr.loopback(0)).closing(io) as listener:
            var addr = listener[].local_addr()
            var grp = IoGroup[FiberIo[DefaultProactor]]()
            var echoed = 0

            def _server(
                mut sio: FiberIo[DefaultProactor],
            ) raises {var listener, mut echoed}:
                with listener[].accept(sio).closing(sio) as conn:
                    var rstream = conn[].recv_stream(sio)
                    while case .some(var chunk) = rstream.next_scoped(sio):
                        with chunk^ as data:
                            echoed += conn[].send_all(sio, data)
                    rstream^.cancel_and_drain(sio)

            grp.spawn(io, _server)

            with TcpStream.connect(io, addr).closing(io) as client:
                var msg: List[UInt8] = [
                    UInt8(ord("p")),
                    UInt8(ord("e")),
                    UInt8(ord("r")),
                    UInt8(ord("n")),
                    UInt8(ord("o")),
                ]
                _ = client[].send_all(io, Span(msg))
                var reply: List[UInt8] = [0, 0, 0, 0, 0]
                client[].recv_exact(io, Span(reply))

            grp^.wait_all_raising(io)
            return echoed

    var echoed = exec.run_fiber(_echo_demo)
    print("echoed bytes =", echoed)
```

---

## Architecture Overview

Perno is organized as a strictly acyclic, layered system with cycle-free public re-exports in `perno/__init__.mojo` and each subpackage `__init__.mojo`:

- **Level 0 — `perno/sys/`**: Zero-dependency OS ABI bindings and `comptime assert` layout checks (`arch`, `posix`, `thread`, `socket`, `linux_uring`, `linux_epoll`, `macos_kqueue`, `windows_iocp`).
- **Level 1 — `perno/sync/`**: 128-byte cache-line-isolated lock-free IPC (`RigtorpSpsc` with relaxed owner loads, read-only spins, `try_pop_into`, wrap-safe `len()`, and 4×-unrolled bitmasked `try_push_batch`/`try_pop_batch` with `0` `bl _memcpy` reaching `738–1,083 M/s` at `B=64`; wait-free `VyukovMpscQueue` with 8-byte `VyukovMpscNode` ABI overlay, single-item tail-safe `has_pending_nonblocking()`, and 16B `__union PopResult`; `ONESHOT_NOTIFYING`-safe `Oneshot`; slab-reclaiming `CoreMpscChannel`).
- **Level 2 — `perno/core/`**: Zero-vtable P2300 sender/receiver execution core (`2.51 ns` dynamic `LetValue+Then`, `0.43 ns` static fused, compile-time `comptime assert` Error/Value type safety), 32B intrusive operation headers, standalone depth-safe trampoline drain, conditionally-`Deinitable` `PinnedSlot`, 16B/72B `__union SelectValue`, multishot-`F_MORE`-safe & pre-submit-unwind-safe linear `not Deinitable` `InFlightOp`/`OwnedInFlightOp` & origin-tracked `BufLease` / owning `BufLeaseScope` / `ScopedInFlightOp`, stop-token cancellation (`OptionalStopSlot` + `WithTimeout` / `SleepSender`).
- **Level 3 — `perno/mem/`**: `CalibratedClock` (`TrivialRegisterPassable`, `UInt128` widening multiply + `comptime shift=32` + saturating `ns_to_raw`), `HugeArena` (`align_up` + invalid-arg guard), `CancelQuarantine` (`CQE_F_MORE`-safe), `SlabAllocator` (2-hop `_hot_free[cls]` + `free_class`/`free_typed[T]` at `1.64–1.91 ns` Burst64, hybrid untyped `free`, `free_remote_raw`, opt-in `PERNO_SLAB_STATS`), 4-level branchless `TimingWheel` (`5.05 ns` mixed L0–L3, `UInt128` saturating deadlines, re-entrant-safe `_firing_head` splice & `next_deadline_ns`, O(1) bitmap revolution jump).
- **Level 4 — `perno/proactor/`**: `Proactor` (`traits.mojo`) + cross-platform `DefaultProactor`, deterministic `SimProactor` (DST), ABI-locked 128B-`FdSlot` `ReadinessAdapter` (32-bit FD generation tagging, `peer_eof` propagation, `connect_pending` cancel drain) + SOTA `KqueueProactor` (`kevent64`, zero-copy `ref ev`, `ev.data` `read_avail_hint`, gated Dekker fence, stale-`changelist` purge on close), `IoUringProactor` (Linux 5.15–6.15+, O(1) `_fd_to_fixed_slot`, 16B AoS `_BufSlotMeta` with `0 idiv`/`0 debug_assert`, batched incremental `IOU_PBUF_RING_INC` slice offsets + OOB clamp, `SEND_ZC` `WAIT_NOTIF`/`F_NOTIF`), opt-in `EpollProactor`, `WindowsIocpProactor`.
- **Level 5 — `perno/sched/`**: `CoreShard` 9-step thread-per-core reactor loop (`ParkState` `EnumLike`, batched SPSC drain), 128B oldest-first `ComputeWorkerSlot` deque + `QOS_CLASS_USER_INITIATED` `HeartbeatMonitor` + `join_recurse`/`join_pure`/`parallel_reduce`, `OwnedPointer`-pinned `Runtime` with adaptive-spin zero-alloc `compute` (`0.82–1.56 µs` short-task RTT) / `parallel_for` / `parallel_reduce` / `block_on` / `run_fiber` and Shard-0 `StopSource` shutdown quiescing (Apple Silicon P-core / opt-in E-core topology).
- **Level 6 — `perno/fiber/`**: Zero-alloc stack-top-CB stackful fibers (naked direct-`ret` ARM64 + RSB-safe x86_64 `pop.inline_asm` + `.s` DWARF CFI oracle, zero-RAS-drift direct entry + one-way tail-called restore at `17.1–17.7 ns` spawn+run+recycle, outlined lazy-`madvise` `StackPool`, single-`poll_and_wait` idle loop, origin-tracked `FiberExecutor` with generic `run_fiber[R, F]` & abandoned `async_op` stop-cancellation before stack unmap) with guard pages and `sigaltstack` overflow diagnostics.
- **Level 7 — `perno/io/`**: Monomorphized `Io(BufferRecycler)` (`traits.mojo`), `StopAwareSender`-safe `EagerIo`, origin-tracked `ProactorIo`, `IoGroup` (`raises Error` + `wait_all_raising`), `TcpListener`/`TcpStream`/`UdpSocket`/`File` with `io`-parameterized factories, `OptionalStopSlot` TCP ops, `@inline(.always)` `Span` overloads, `ClosingListener`/`ClosingStream`/empty-after-exit `ScopedIoLease`, `RecvStream.next_scoped`/`next_or_eof`, and stop-aware `RecvTimeoutSender` / `RecvBufferedTimeoutSender`.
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

All timings below are 100% raw wall-clock measurements (`0` loop-overhead subtraction) with `DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` verifying **`0` hot-path heap allocations** across every timed workload:

| Metric | Perno (`-O3`) | SOTA Reference (`clang++ -O3` / `rustc -O` / `zig`) | Notes |
| :--- | :---: | :---: | :--- |
| **L0 `OpState` Static / Dynamic (`LetValue+Then`)** | **`0.429 ns`** / **`2.510 ns`** | — | `128 B` `OpState`, beats `< 3.0 ns` L0 budget |
| **`SlabAllocator` Single / Burst64 (`free_class`)** | **`3.00–3.25 ns`** / **`1.64–1.91 ns`** | — | 2-hop `_hot_free[cls]` + hybrid untyped `free` |
| **`TimingWheel` Sweep / Mixed `RandL0-3`** | **`5.02 ns`** / **`5.05 ns`** | — | Branchless 4-level wheel (`2.30×` faster on mixed L0–L3) |
| **`CoreShard` Local LIFO Push+Pop+Run** | **`2.22–2.55 ns`** | — | At 13-instruction ARM64 indirect-call floor |
| **`RigtorpSpsc` 2T Stream (`B=16` / `B=64` P+P)** | **`319–373 M/s`** / **`738–1,083 M/s`** | `181–308 M/s` (C++20) / `196–312 M/s` (Rust, `B=16`) | `0` `bl _memcpy`, `>1B msgs/s` at `B=64` |
| **`RigtorpSpsc` 2T Cross-Core RTT (P+P)** | **`187.2–209.0 ns`** | `238.5–266.0 ns` (C++20) / `254.5–264.4 ns` (Rust) | `< 200 ns` RTT (`93.6–104.5 ns` 1-way) |
| **`FiberContext` Switch (ARM64 naked `pop.inline_asm`)** | **`7.615 ns`** | `8.07–8.10 ns` (C++20) / `7.96–7.97 ns` (Zig) | Beats C++20 & Zig; x86_64 naked RSB-safe |
| **`FiberExecutor` Spawn+Run+Recycle (20K)** | **`17.08–17.71 ns/fiber`** | — | Zero-RAS-drift direct entry + one-way restore, `0` allocs |
| **`Runtime.compute()` Short-Task RTT** | **`0.824–1.563 µs`** | — | `50 µs` clock-paced adaptive spin, `0` allocs |
| **4-Core Tree-Sum (`16.7M`) / Quicksort (`262K`)** | **`1.984 ms` (`3.90×`)** / **`4.72–5.24 ms`** | `2.48 ms` / `4.85–5.09 ms` (C++20); `2.46–2.50 ms` / `4.24–5.11 ms` (Rust) | Beats C++20 & Rust on Tree-Sum |
| **HTTP/1.1 P16 2T (`32c`) / TCP Echo 1KB (`64c`)** | **`1.38M–1.48M QPS`** / **`205K QPS` (`p99=311 µs`)** | `1.31M–1.35M QPS` (C++20 `kevent64`, 32c) | `0` write arms, `168 B/conn` (`128 B` `FdSlot`), `0` allocs |
| **Linux `io_uring` `lookup_fixed_slot` / `BufRing`** | **`0.335–0.598 ns`** / **`1.297 ns`** | — | `0` `idiv`, `0` `debug_assert`, x86_64 `-O3` ASM verified |

### Platform & Hardware Verification Boundary

- **Executed Live on macOS Apple Silicon (`arm64-apple-darwin27.2.0`)**: All `178/178` tests across 17 suites (`+ 12/12` `-D PERNO_SLAB_STATS=1` + `4/4` seeded fuzzers, `0` compiler warnings, `86/86` formatted `.mojo` files): `perno/sys/*`, `perno/sync/*`, `perno/mem/*`, `perno/core/*`, `KqueueProactor` (`kevent64`), `SimProactor` DST (`10,240+` seeds), `CoreShard`/`HeartbeatMonitor`/`Runtime`, stackful `Fiber` (`pop.inline_asm` naked direct-`ret` at `7.615 ns/switch` + `switch_aarch64_darwin.s`, `17.08–17.71 ns` zero-alloc spawn+run+recycle), `Io`/`Tcp`/`Udp`/`File`, `perno_gpu` bridge, `bench-l0` (`2T` TCP P16 HTTP `624K` / RESP `677K QPS`, `AF_UNIX` RTT `2.21–2.29 µs` / `437K–454K QPS`, `0` allocs, `0` write arms), `bench-micro` (`0` loop-overhead subtraction, `0` hot-path allocs, `2.51 ns` dynamic L0, `1.64–1.91 ns` Burst64 slab, `5.05 ns` mixed L0–L3 wheel, `168 B/conn` idle footprint), `bench-macro` (`2T` HTTP P16 `1.38M–1.48M QPS`, `1KB` Echo `205K QPS` / `p99=311 µs` L0 & `190K QPS` / `p99=344 µs` FiberIo, `3.90×` 4-core Tree-Sum & `2.82×–3.01×` Quicksort scaling, `0` allocs), and `bench/bench_fuzz.mojo` (`12,000` ops/suite, `0` crashes/leaks).
- **Cross-Compiled & Policy-Verified on macOS**: Linux `x86_64-unknown-linux-gnu`, Linux `aarch64-unknown-linux-gnu`, and Windows `x86_64-pc-windows-msvc` LLVM IR / assembly generation (`--emit=llvm`, `--emit=asm`), including the top-level `perno` prelude & `DefaultProactor` across all 3 targets, ABI `comptime assert` checks, `.s` context-switch assembly, and Linux `IoUringProactor` 4-tier probe & explicit `LD-3` `epoll` fallback policy state machines.
- **Requires Native Target OS / GPU Hardware for Live Execution**: Live Linux kernel `io_uring_setup` / `io_uring_enter` / `epoll_wait` syscalls (Linux 5.15–6.15+), live Windows `CreateIoCompletionPort` / `GetQueuedCompletionStatusEx` syscalls, and live `max.gpu.host` DMA / device execution require native Linux, Windows, or MAX GPU hosts (core `perno/` itself retains zero `max` imports under `LD-6`).

---

## Design Documentation

See [`DESIGN.md`](DESIGN.md) for the living architectural and ABI specification.
