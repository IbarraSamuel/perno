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
- **Level 1 — `perno/sync/`**: 128-byte cache-line-isolated lock-free IPC (`RigtorpSpsc` with relaxed owner loads, read-only spins, `try_pop_into`, and `try_push_batch`/`try_pop_batch`; wait-free `VyukovMpscQueue` with 8-byte `VyukovMpscNode` ABI overlay and 16B `__union PopResult`; `ONESHOT_NOTIFYING`-safe `Oneshot`; slab-reclaiming `CoreMpscChannel`).
- **Level 2 — `perno/core/`**: Zero-vtable P2300 sender/receiver execution core, 32B intrusive operation headers, standalone depth-safe trampoline drain, conditionally-`Deinitable` `PinnedSlot`, 16B/72B `__union SelectValue`, linear `not Deinitable` in-flight I/O & origin-tracked `BufLease` / owning `BufLeaseScope` / `ScopedInFlightOp` tokens with actionable diagnostics, stop-token cancellation (`WithTimeout` / `SleepSender`).
- **Level 3 — `perno/mem/`**: `CalibratedClock` (`TrivialRegisterPassable`, `UInt128` widening multiply + `comptime shift=32` + saturating `ns_to_raw`), `HugeArena` (`align_up` + invalid-arg guard), `CancelQuarantine` (`CQE_F_MORE`-safe), `SlabAllocator` (`free_remote_raw` + opt-in `PERNO_SLAB_STATS`), 4-level `TimingWheel` (`UInt128` saturating deadlines, snapshot-drained `slot0`, O(1) bitmap revolution jump).
- **Level 4 — `perno/proactor/`**: `Proactor` (`traits.mojo`) + cross-platform `DefaultProactor`, deterministic `SimProactor` (DST), compact 128B-`FdSlot` `ReadinessAdapter` + SOTA `KqueueProactor` (`kevent64`, zero-copy `ref ev`, `ev.data` `read_avail_hint`, gated Dekker fence, stale-`changelist` purge on close), `IoUringProactor` (Linux 5.15–6.15+, `SEND_ZC` `WAIT_NOTIF`/`F_NOTIF` & `IOU_PBUF_RING_INC` offset tracking), opt-in `EpollProactor`, `WindowsIocpProactor`.
- **Level 5 — `perno/sched/`**: `CoreShard` 9-step thread-per-core reactor loop (`ParkState` `EnumLike`, batched SPSC drain), 128B oldest-first `ComputeWorkerSlot` deque + `QOS_CLASS_USER_INITIATED` `HeartbeatMonitor` + `join_recurse`/`join_pure`/`parallel_reduce`, `OwnedPointer`-pinned `Runtime` with ergonomic `compute`/`parallel_for`/`parallel_reduce`/`block_on`/`run_fiber` (Apple Silicon P-core / opt-in E-core topology).
- **Level 6 — `perno/fiber/`**: Zero-alloc stack-top-CB stackful fibers (naked direct-`ret` ARM64 `pop.inline_asm` + `.s` DWARF CFI oracle, lazy `madvise` `StackPool`, single-`poll_and_wait` idle loop, origin-tracked `FiberExecutor` with generic `run_fiber[R, F]` & leak-free teardown) with guard pages and `sigaltstack` overflow diagnostics.
- **Level 7 — `perno/io/`**: Monomorphized `Io(BufferRecycler)` (`traits.mojo`), origin-tracked `ProactorIo`, `IoGroup` (`raises Error` + `wait_all_raising`), `TcpListener`/`TcpStream`/`UdpSocket`/`File` with `io`-parameterized factories, `@inline(.always)` `Span` overloads, `ClosingListener`/`ClosingStream`/`ScopedIoLease`, `RecvStream.next_scoped`/`next_or_eof`, and stop-aware `RecvTimeoutSender` / `RecvBufferedTimeoutSender`.
- **Level 8 — `perno_gpu/`**: Standalone package bridging Perno reactors to 4096B DMA-aligned MAX GPU pinned memory and atomic single-completion `GpuCompletionBridge` polling (`perno/` itself has zero `max` dependency).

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

### Platform & Hardware Verification Boundary

- **Executed Live on macOS Apple Silicon (`arm64-apple-darwin27.2.0`)**: All `150/150` tests across 17 suites (`0` compiler warnings, `82/82` formatted `.mojo` files): `perno/sys/*`, `perno/sync/*`, `perno/mem/*`, `perno/core/*`, `KqueueProactor` (`kevent64`), `SimProactor` DST, `CoreShard`/`HeartbeatMonitor`/`Runtime`, stackful `Fiber` (`pop.inline_asm` naked direct-`ret` at `7.93 ns/switch` + `switch_aarch64_darwin.s`, `41.1–41.8 ns` zero-alloc spawn+run+recycle), `Io`/`Tcp`/`Udp`/`File`, `perno_gpu` bridge, honest `bench-l0` (`2T` TCP P16 HTTP `675K` / RESP `745K QPS`, `UNIX` RTT `2.21–2.29 µs`, `0` allocs, `0` write arms), honest raw `bench-micro` (`0` loop-overhead subtraction, `0` hot-path allocs, `3.03 ns` slab, `4.88 ns` wheel, `2.24 ns` shard LIFO, `168 B/conn` idle footprint), honest `bench-macro` (`2T` HTTP P16 `1.32M–1.48M QPS`, `1KB` Echo `205K QPS` / `p99=311 µs` L0 & `183K QPS` FiberIo, `3.59×` 4-core Tree-Sum & `2.83×` Quicksort scaling, `0` allocs), and `bench/bench_fuzz.mojo` (`12,000` ops/suite, `0` crashes/leaks).
- **Cross-Compiled & Policy-Verified on macOS**: Linux `x86_64-unknown-linux-gnu`, Linux `aarch64-unknown-linux-gnu`, and Windows `x86_64-pc-windows-msvc` LLVM IR / assembly generation (`--emit=llvm`, `--emit=asm`), including the top-level `perno` prelude & `DefaultProactor` across all 3 targets, ABI `comptime assert` checks, `.s` context-switch assembly, and Linux `IoUringProactor` 4-tier probe & explicit `LD-3` `epoll` fallback policy state machines.
- **Requires Native Target OS / GPU Hardware for Live Execution**: Live Linux kernel `io_uring_setup` / `io_uring_enter` / `epoll_wait` syscalls (Linux 5.15–6.15+), live Windows `CreateIoCompletionPort` / `GetQueuedCompletionStatusEx` syscalls, and live `max.gpu.host` DMA / device execution require native Linux, Windows, or MAX GPU hosts (core `perno/` itself retains zero `max` imports under `LD-6`).

---

## Design Documentation

See [`DESIGN.md`](DESIGN.md) for the living architectural and ABI specification.
