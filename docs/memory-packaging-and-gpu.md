# Memory Allocators, Cross-Platform Proactors, `pixi-build-mojo`/`.mojoc` Packaging & Optional `perno_gpu`

This guide covers Perno's systems foundation — from the **Hybrid `SlabAllocator[STATS]`**, **`HugeArena`**, **4-level `TimingWheel`**, **`CalibratedClock`** / **`WallClock`**, and OS **CSPRNG** (`perno/sys/random.mojo`), through the cross-platform **`Proactor`** backends (`KqueueProactor`, `IoUringProactor`, opt-in `EpollProactor`, `NoopProactor`, `SimProactor`) and **Apple Silicon P/E-core + Linux NUMA topology** (`LD-3`, `LD-4`), to **Apache-2.0 `pixi-build-mojo` & `.mojoc` packaging**, the three-tier stability contract ([`COMPATIBILITY.md`](../COMPATIBILITY.md)), and the optional, deferred last-layer **`perno_gpu`** extension (`LD-6`). Perno's core mission is a fast, safe, and robust async runtime foundation (built to power web frameworks and services on top).

---

## 1. Hybrid `SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS]` (`perno/mem/slab.mojo`)

Perno shards allocate fixed-size blocks (`64..4096 B`) on a lock-free per-core fast path without touching `malloc`/`free`. Because telemetry counters (`SegmentHeader.free_count`, `_local_allocs`, `_local_frees`) add 6–7 instructions per fast-path operation, Perno uses a **Hybrid** compile-time gating design rather than a pure global `-D` flag or viral generic parameters:

| Strategy | Pros | Why Perno Chose **Hybrid** |
| :--- | :--- | :--- |
| Pure global `-D PERNO_SLAB_STATS=1` | Zero type parameters anywhere | Cannot enable stats on a single diagnostic allocator without paying accounting cost across every shard, and cannot toggle stats from a precompiled `.mojoc` without recompiling core `perno`. |
| Pure viral generic `CoreShard[P, SLAB_STATS]` | Per-instance stats | Pollutes every core type signature (`CoreShard`, `Runtime`, `FiberExecutor`, `ProactorIo`) with a viral `Bool` parameter. |
| **Hybrid `SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS]`** *(Perno)* | **Best of both worlds** | Core structs embed `var slab: SlabAllocator[]` (0 viral type params, still honors `-D PERNO_SLAB_STATS=1`), while standalone callers and `.mojoc` consumers instantiate `StatsSlabAllocator` (`SlabAllocator[STATS=True]`) side-by-side with zero-overhead `SlabAllocator[False]` in the same binary without `-D` flags. |

### Exact Declarations & Mojo 1.3 `SlabAllocator[]` Concrete-Type Note

<!-- doc-test: fragment -->
```mojo
comptime DEFAULT_SLAB_STATS: Bool = get_defined_bool["PERNO_SLAB_STATS", False]()
comptime ENABLE_SLAB_STATS: Bool = DEFAULT_SLAB_STATS

struct SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS](
    Defaultable, Deinitable, not Movable
): ...

comptime StatsSlabAllocator = SlabAllocator[STATS=True]
```

> **Mojo 1.3 Syntax Note (`SlabAllocator[]`):** In Mojo 1.3, writing a bare parameterized struct name (`var slab: SlabAllocator`) as a field type is an unbound generic type. Writing empty brackets **`var slab: SlabAllocator[]`** (as used inside `CoreShard` in `perno/sched/worker.mojo`) binds all defaulted parameters concretely to `SlabAllocator[DEFAULT_SLAB_STATS]`, keeping `CoreShard`, `Runtime`, `FiberExecutor`, and `ProactorIo` free of `STATS` type parameters while still honoring `-D PERNO_SLAB_STATS=1` at build time.

### 128-Byte `SegmentHeader`, 7 Size Classes & Cross-Shard Reclamation

Every slab segment is a strictly **64 KiB-aligned** (`SEGMENT_64K_SIZE = 65536`) slice carved from `HugeArena` with an ABI-locked **`@align(128)` `SegmentHeader` (`size_of == 128`, `align_of == 128`)** at offset 0. Any block pointer `ptr` inside a segment locates its `SegmentHeader` in a single bitmask (`UInt(Int(ptr)) & SLAB_SEGMENT_MASK`, where `SLAB_SEGMENT_MASK = ~UInt(65535)`).

| Size Class | Block Size (B) | Start Offset (B) | Capacity / 64 KiB Segment | Notes |
| :---: | :---: | :---: | :---: | :--- |
| `0` | `64` | `128` | `1022` | Minimum block (`>= 64 B` guarantees room for offset-0 `VyukovMpscNode`) |
| `1` | `128` | `128` | `511` | Matches `SegmentHeader` / Apple Silicon cache line |
| `2` | `256` | `256` | `255` | Natural block-size alignment |
| `3` | `512` | `512` | `127` | Natural block-size alignment |
| `4` | `1024` | `1024` | `63` | Natural block-size alignment |
| `5` | `2048` | `2048` | `31` | Natural block-size alignment |
| `6` | `4096` | `4096` | `15` | `SLAB_MAX_BYTES = 4096` (`size_class_for_bytes` returns `-1` above 4096 B) |

```mermaid
flowchart LR
    subgraph Local["Owner Shard (0 locks, 0 atomics)"]
        HF["_hot_free[cls] (2-hop LIFO head)"] -->|"alloc_class(cls) / free_class(cls, ptr)"| BLK["Allocated Block (>= 64 B)"]
        SEG["64 KiB SegmentHeader (offset 0, 128 B)"] -->|"O(1) batch refill"| HF
        BLK -->|"untyped free(ptr) on owner shard"| SEG
    end
    subgraph Remote["Other Shard / Destructor (wait-free)"]
        MASK["ptr & ~65535 -> SegmentHeader"] -->|"overlay VyukovMpscNode at offset 0"| MPSC["owner_remote_queue (VyukovMpscQueue)"]
    end
    BLK -->|"free(ptr) on remote shard OR SlabAllocator.free_remote_raw(ptr)"| MASK
    MPSC -->|"CoreShard Step E: reclaim_remote_frees()"| SEG
```

- **Local 2-hop fast path**: `alloc_class(cls)` / `free_class(cls, ptr)` / `free_typed[T](ptr)` push and pop directly on `_hot_free[cls]`, while untyped `free(ptr)` pushes to `seg[].local_free` with O(1) batch refill into `_hot_free[cls]`.
- **Cross-shard remote frees (`free_remote_raw`)**: When `seg[].owner_shard_id != self.shard_id` — or inside a destructor with no local `SlabAllocator` handle (such as `CoreMpscChannel.__deinit__`) — `SlabAllocator.free_remote_raw(ptr)` masks `ptr` to locate `seg[].owner_remote_queue`, overlays an 8-byte `VyukovMpscNode` at offset 0 of the freed block, and enqueues it wait-free. The owning shard reclaims remote frees in batches during `CoreShard` Step E (`reclaim_remote_frees()`).
- **Generic `CoreMpscChannel` slab methods (`perno/sync/channels.mojo`)**: `send_slab[STATS: Bool](mut self, mut slab: SlabAllocator[STATS], var item)` and `try_recv_slab[STATS: Bool](mut self, mut slab: SlabAllocator[STATS])` infer `STATS` automatically and support mixed-mode cross-shard transfers (e.g., producer using `StatsSlabAllocator`, consumer using `SlabAllocator[False]` or `try_recv()`).

### Runnable Example: Coexisting `SlabAllocator[False]`, `StatsSlabAllocator` & `CoreMpscChannel`

```mojo
from perno.spi import (
    CoreMpscChannel,
    SendInt,
    SlabAllocator,
    StatsSlabAllocator,
)


def main() raises:
    # Both zero-overhead and instrumented allocators coexist without `-D PERNO_SLAB_STATS=1`:
    var fast_slab = SlabAllocator[False](UInt16(0))
    var stats_slab = StatsSlabAllocator(UInt16(1))
    var ch = CoreMpscChannel[SendInt]()

    # 1. Typed allocation & free on StatsSlabAllocator (exact live accounting)
    if case .some(p) = stats_slab.alloc[UInt64]():
        p[] = UInt64(0xCAFE_BABE)
        var seg = StatsSlabAllocator.segment_for_ptr(
            p.unsafe_bitcast[NoneType]()
        )
        print("after alloc free_count =", seg[].free_count, "cap =", seg[].capacity)
        stats_slab.free_typed(p)

    # 2. Cross-shard mixed-mode MPSC: allocate from stats_slab, dequeue on fast_slab
    _ = ch.send_slab(stats_slab, SendInt(42))
    if case .some(msg) = ch.try_recv_slab(fast_slab):
        print("received =", msg.value)  # 42

    # 3. Owner shard reclaims the remote-freed envelope in O(1) batch
    var reclaimed = stats_slab.reclaim_remote_frees()
    print(
        "reclaimed =",
        reclaimed,
        "stats allocs =",
        stats_slab.local_allocs(),
        "fast allocs (STATS=False) =",
        fast_slab.local_allocs(),
    )
```

### Verified `-O3` ARM64 ASM Zero-Overhead Proof & Microbenchmarks

Compiled with `mojo build --emit=asm -O3` on Apple Silicon M1 (`arm64-apple-darwin27.2.0`, **Mojo `1.3.0 (421b1046)`**) and timed sequentially via `pixi run bench-micro` (3-run medians, 2026-12-18, `alloc_spy == 0`):

| Operation | `SlabAllocator[False]` (`-O3` ASM) | `StatsSlabAllocator` (`STATS=True`) | Measured Latency (`bench-micro`, `-O3`) |
| :--- | :---: | :---: | :---: |
| `alloc_class(0)` fast path | **`6` insns** *(0 segment mask, 0 `free_count` RMW, 0 `_local_allocs` inc)* | `13` insns *(+7 accounting insns)* | — |
| `free_class(0)` fast path | **`10` insns** | `16` insns *(+6 accounting insns)* | **`1.535 ns/op`** (`1.529 ns` best) |
| Untyped `free(ptr)` fast path | **`10` insns** | `16` insns *(+6 accounting insns)* | **`2.693 ns/op`** (`2.692 ns` best) |

Even when `STATS == False`, `SegmentHeader.count_free()` remains available as a cold O(n) freelist walk for diagnostics and leak checks.

---

## 2. `HugeArena`, `CancelQuarantine`, 4-Level `TimingWheel` & `CalibratedClock`

### `HugeArena` & `CancelQuarantine` (`perno/mem/arena.mojo`)

- **`HugeArena`**: Maps **2 MiB-aligned** virtual chunks (`HUGE_CHUNK_SIZE = 2 * 1024 * 1024`) using `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` with over-allocation plus head/tail `munmap` trimming (respecting macOS 16 KiB pages via `os_page_size()` and `std.math.align_up`), applies `madvise(..., MADV_HUGEPAGE)` on Linux, validates `size > 0` and power-of-two `align > 0` (returning `None` on invalid inputs), and carves strictly 64 KiB-aligned segments via `alloc_segment_64k()`.
- **`CancelQuarantine`**: Holds abandoned slab-allocated `IntrusiveOpHeader` pointers paired with a `CleanupFn` without importing `perno.core.linear`. During `CoreShard` Step D, `reap()` swap-pops and reclaims an entry **only** when `hdr[].state == OpStateCode.DONE and (hdr[].flags & IORING_CQE_F_MORE) == 0`, preventing premature slab reuse while kernel `SEND_ZC` notifications or multishot CQEs remain pending.

### 4-Level Hierarchical `TimingWheel` (`perno/mem/wheel.mojo`)

`TimingWheel` schedules and cancels timers in strict **O(1)** time with zero heap allocations using intrusive `TimerNode`s (`40 B`, doubly-linked):

| Level | Shift | Slot Width | Total Horizon | Bitmask / Structure |
| :---: | :---: | :---: | :---: | :--- |
| **L0** | `0` (`TICK_SHIFT = 18`) | `262,144 ns` (`~262 µs`) | `64` ticks (`~16.78 ms`) | `64` buckets + 64-bit occupancy bitmap |
| **L1** | `6` | `64` ticks (`~16.78 ms`) | `4,096` ticks (`~1.07 s`) | `64` buckets + 64-bit occupancy bitmap |
| **L2** | `12` | `4,096` ticks (`~1.07 s`) | `262,144` ticks (`~68.72 s`) | `64` buckets + 64-bit occupancy bitmap |
| **L3** | `18` | `262,144` ticks (`~68.72 s`) | `64^4 = 16,777,216` ticks (`~4,398 s` ≈ `73.3 min`) | `64` buckets + 64-bit occupancy bitmap |
| **Overflow** | — | — | Up to `MAX_WHEEL_TICK = UInt64.max >> 18` | Intrusive overflow list (`OVERFLOW_LEVEL = 4`) |

Key engineering details:
- **2-cycle branchless level selection**: `_place_node` computes `lvl = Int(delta >= 64) + Int(delta >= 4096) + Int(delta >= 262144)` with `@inline(.never)` cold paths (`_cancel_reinsert`, `_cancel_special`), achieving **`4.151 ns/op`** (`4.137 ns` best, monotonic L0+L1 sweep) and **`4.153 ns/op`** (`4.113 ns` best, mixed `RandL0-3` insert+cancel) at `-O3` on Mojo `1.3.0 (421b1046)` (`alloc_spy == 0`).
- **Overflow-free `UInt128` deadlines**: `insert()` computes `(UInt128(now_ns) + UInt128(delay_ns) + UInt128(TICK_NS - 1)) >> 18` clamped to `MAX_WHEEL_TICK` so timers never fire early or wrap.
- **Re-entrant `advance()` safety & O(1) bitmap jump**: Detaches the current slot onto `_firing_head` (`FIRING_LEVEL = 5`), stashes mid-advance `delay_ns == 0` re-insertions onto `_deferred_head` (`DEFERRED_LEVEL = 6`), checks `_firing_head` in `next_deadline_ns()` in O(1), and jumps empty revolutions in O(1) via `ctz64` over higher-level bitmaps (`13 ms -> 0 ms`).

### Overflow-Free `CalibratedClock`, `WallClock` & OS CSPRNG (`perno/mem/clock.mojo`, `perno/sys/random.mojo`)

`CalibratedClock` (`TrivialRegisterPassable`, `comptime shift: UInt8 = DEFAULT_CLOCK_SHIFT` = `32`) converts hardware counter ticks to monotonic nanoseconds via a single widening `UInt128` multiply-shift:

<!-- doc-test: fragment -->
```mojo
UInt64((UInt128(raw) * UInt128(self.mult)) >> UInt128(DEFAULT_CLOCK_SHIFT))
```

- **Platform calibration**: Apple Silicon calibrates from `mach_timebase_info` (`125/3`) and `cntfrq_el0` (`24 MHz`), verified against `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`; Linux ARM64 reads `cntfrq_el0`; Linux x86_64 calibrates 64-bit reconstructed `rdtsc` (`EDX:EAX`) over 2 ms against `CLOCK_MONOTONIC`.
- **Performance & safety**: Compiles to a single widening multiply + fixed-immediate `extr ..., #32` on ARM64 (**`1.293 ns`** non-inlined [`1.249 ns` best], **`0.569 ns`** raw inlined OOO [`0.550 ns` best]), cannot overflow `UInt64` across decades of uptime, and saturates `ns_to_raw()` to `UInt64.max` before narrowing.
- **Wall-clock time (`WallClock` & `SystemTime`)**: `perno.mem` / `perno.spi` also expose `WallClock` (`now()`, `now_timespec()`, `now_unix_ns()`, `now_unix_ms()`, `now_unix_secs()`) and 8-byte `SystemTime` (`duration_since`, `saturating_duration_since`, `elapsed`, `subsec_nanos`) backed by `CLOCK_REALTIME` (and mirrored by `SimProactor.wall_now_ns()` / `set_wall_clock_skew_ns` / `advance_wall_clock_jump` under DST).
- **Zero-TLS OS CSPRNG & compiler-barriered security hygiene (`perno/sys/random.mojo`, `perno/spi/sec.mojo`)**: `fill_random(buf: Span[mut=True, UInt8, _]) raises IoError` and `random_u64() raises IoError -> UInt64` call `arc4random_buf` on macOS and `getrandom(2)` on Linux (`EINTR`-safe, zero ambient TLS). For downstream TLS/auth/session crates (`perno-tls`, `perno-web`), `perno.spi` also exports `@inline(.never)` volatile-`inlined_assembly`-barriered `constant_time_eq(a, b) -> Bool` and `secure_zero(buf)` (`alloc_spy == 0`, zero cryptographic algorithms in core `perno`).
- **3-Platform ABI-exact temp-file & dirfd flags (`perno/sys/socket.mojo`, `perno.spi`)**: `O_EXCL` (`0x0800` macOS / `0x0080` Linux `x86_64` & `aarch64`) and `AT_REMOVEDIR` (`0x0080` macOS / `0x0200` Linux) are compile-time verified in `test-abi` and `test-cross`, backing `OpenOptions.create_new(0o600)`, `File.create_unique_at`, linear `ClosingTempFile`, and `Proactor.submit_unlinkat_dirfd` (`remove_file_at` / `remove_dir_at`).

---

## 3. Cross-Platform Proactors & Hardware Topology (`LD-3`, `LD-4`)

`perno.proactor` defines the zero-vtable `Proactor(AsyncCancelSink, BufferRecycler)` trait and a compile-time `DefaultProactor` alias defaulted on `Runtime`, `CoreShard`, `FiberExecutor`, `FiberIo`, and `ProactorIo`:

<!-- doc-test: fragment -->
```mojo
comptime DefaultProactor = KqueueProactor if CompilationTarget.is_macos() else IoUringProactor
```

| Backend | Platform | Completion Model | Doorbell | Key Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **`KqueueProactor`** | macOS (`DefaultProactor`) | `kevent64` + `ReadinessAdapter` | `EVFILT_USER` (`NOTE_TRIGGER`) | 48 B `kevent64_s`, single-syscall `changelist[256]` + `eventlist[256]`, `EV_ADD \| EV_CLEAR`, inline non-blocking send/recv (`0` write arms), `ev.data` `read_avail_hint`, 128 B gen-tagged `FdSlot` (`168 B/conn`), stale-changelist purge on close, lazy 4–8T `BlockingFilePool`. |
| **`IoUringProactor`** | Linux 5.15–6.15+ (`DefaultProactor`) | Native SQ/CQ ring (`io_uring`) | `eventfd` / `IORING_OP_MSG_RING` | 4-tier `UringTier` ladder (`TIER3_5_15` → `TIER0_6_12`), `UringRingProfile` (`DEFAULT`, `SqPoll`, `Extended`), O(1) `_fd_to_fixed_slot` (`0.335–0.598 ns`), 16 B AoS `UringBufRingState` (`1.297 ns`, `0` `idiv`, configurable up to `32768` entries), wired `IORING_RECVSEND_BUNDLE` + `IORING_CQE_F_SOCK_NONEMPTY`, native FS path SQEs (`OPENAT`/`STATX`/`MKDIRAT`/`UNLINKAT(dirfd)`/`RENAMEAT`/`FTRUNCATE`), `pidfd_open`, batched `IOU_PBUF_RING_INC` slice offsets + OOB clamp, `SEND_ZC` `WAIT_NOTIF`/`F_NOTIF`. |
| **`EpollProactor`** | Linux *(explicit opt-in)* | `epoll_wait` / `epoll_pwait2` + `ReadinessAdapter` | `eventfd` | Strictly gated by **LD-3** (`allow_epoll_fallback=True` or `PERNO_ALLOW_EPOLL_FALLBACK=1`); shares 128 B `FdSlot`, `EPOLLET`, lazy `EPOLLOUT`, `EPOLLRDHUP` `peer_eof`, `BufLease` pool, and `BlockingFilePool`; verified live under Docker seccomp CI. |
| **`NoopProactor`** | All Unix platforms (`ComputePool`) | Compute-only (`0 B` I/O buffers, `0` OS FDs) | Dekker POSIX condvar | Powers `ComputePool = Runtime[NoopProactor]` for pure-compute workloads with ~0% idle CPU and zero network/file overhead. |
| **`SimProactor`** | All platforms (DST) | Deterministic virtual clock + `Xoshiro256**` | Virtual wakeup | Virtual TCP/UDP/Unix/pipe + crash-consistent FS tables, `SimWorld` multi-node cluster, `SimFaultConfig.swarm()`, `SimFlightRecorder`, `assert_invariants()`, `0` insns on `DefaultProactor` (`comptime if Self.P == SimProactor`). |

### Linux 4-Tier Probe Ladder, Native `enum` & Loud `LD-3` `epoll` Fallback Policy

`IoUringProactor` enforces a strict **Linux 5.15 floor** (`build_uring_probe_plan` raises `IoError.NOT_SUPPORTED` below 5.15) and escalates across four capability tiers (`UringTier`, migrated along with `RingProfile`, `UringRingProfile`, `LinuxProactorKind`, `ParkState`, `RuntimePhase`, `GpuOpKind`, and `GpuBackendKind` to native Mojo 1.3 `enum` — zero `EnumLike._subtree` hooks remain repo-wide):
- **`TIER3_5_15`** (`5.15+`): `IORING_SETUP_CLAMP`, `SINGLE_MMAP | NODROP | EXT_ARG`, registered files/buffers, `PROVIDE_BUFFERS`, `ASYNC_CANCEL`.
- **`TIER2_6_1`** (`6.1+`): `SINGLE_ISSUER | COOP_TASKRUN | TASKRUN_FLAG | SUBMIT_ALL | DEFER_TASKRUN`, registered ring FDs, `PBUF_RING`, multishot `accept`/`recv`, `MSG_RING`, `SEND_ZC`.
- **`TIER1_6_6`** (`6.6+`): `NO_SQARRAY`, sparse fixed-file tables.
- **`TIER0_6_12`** (`6.12+` / `6.15+`): `IOU_PBUF_RING_INC` (`CQE_F_BUF_MORE`), `RECVSEND_BUNDLE`, `REGISTER_NAPI`, `REGISTER_ZCRX_IFQ`.

Under **Locked Decision 3 (LD-3)**, `handle_uring_init_failure`, `probe_linux_proactor_kind`, and `run_with_linux_proactor` **never** silently degrade to `epoll` when `io_uring_setup` returns `-EPERM`, `-ENOSYS`, or `-EOPNOTSUPP` (e.g., restricted container seccomp profiles). Instead, startup fails loudly with `IoError.EPOLL_FALLBACK_REQUIRED` and `format_uring_fallback_diagnostic(err)` unless the operator explicitly opts in via `ProactorConfig(allow_epoll_fallback=True)` or `PERNO_ALLOW_EPOLL_FALLBACK=1` (in which case single-binary `run_with_linux_proactor` dispatches cleanly onto `Runtime[EpollProactor]` with zero hot-path dynamic dispatch).

### Apple Silicon P/E-Core Topology, NUMA & QoS Steering (`LD-4`, `perno/sys/{thread,arch}.mojo`)

Under **Locked Decision 4 (LD-4)**, `RuntimeConfig` (supporting up to `MAX_RUNTIME_SHARDS = 256` with a cold-path startup ready fence in `Runtime._start_impl` / `HeartbeatMonitor`) detects heterogeneous core and NUMA topology automatically:
- **Default P-core shards**: `detect_p_core_count()` queries `hw.perflevel0.physicalcpu` on macOS (e.g., `4` P-cores on Apple M1; `hw.cachelinesize = 128 B`, `os_page_size() = 16384 B`) and steers reactor threads to **`QOS_CLASS_USER_INITIATED` (`0x19`)** — or **`QOS_CLASS_USER_INTERACTIVE` (`0x21`)** when `RuntimeConfig(minimal_spin=True)` is set for parked `kqueue` shards. On Linux, `CpuTopology` reads NUMA node affinity (`CoreShard.numa_node`) and pins shards via `set_current_thread_affinity(cpu_id)` (`sched_setaffinity`, 128-byte `cpu_set_t`) while work-stealing prefers same-NUMA siblings first.
- **Opt-in E-core offload pool**: `detect_e_core_count()` queries `hw.perflevel1.physicalcpu`. Setting `RuntimeConfig(enable_ecore_offload=True)` (or `num_e_workers > 0`) spawns dedicated background offload workers at **`QOS_CLASS_UTILITY` (`0x11`)** (OS-parked at ~0% idle CPU, with **`QOS_CLASS_BACKGROUND` (`0x09`)** also available via `set_current_thread_qos`).

> **Live Multi-Platform CI Coverage (`origin/main` `d839428`, Mojo `1.3.0`):** Every OS-specific `external_call` is guarded by `comptime if CompilationTarget.is_macos()` / `is_linux()`. All **9 strict push/PR GitHub Actions CI jobs** (plus **2 weekly/dispatch jobs** `soak-o3` and `tested-mojo-version`) execute live and pass on `origin/main` (`d839428`, Run `50197336699`, Mojo `1.3.0`):
> - **`Test (macOS ARM64, macos-15)`**: Full native `KqueueProactor` + `SimProactor` + `perno_compute` + `perno_gpu` + `.mojoc` (`core`, `compute`, `gpu` with `PERNO_REQUIRE_ALLOC_SPY=1`) + `test-prelude` (53/55) + `bench-footprint` + `test-v02` (6/6) + `test-fuzz` + `test-slab-stats` + `test-conformance` + `test-stress` + `test-compile-fail` (37/37) + `test-cross` (8/8) + `test-docs` + `test-pixi-build`.
> - **`Test (Linux x86_64, ubuntu-24.04)` & `Test (Linux ARM64, ubuntu-24.04-arm)`**: Full `test-linux-core` (29 suites incl. `test-bytes`, `test-service`, `LD_PRELOAD` `alloc_spy == 0`, native x86_64/ARM64 fiber inline & `.s` asm oracle, `test-compile-fail` 37/37, `test-cross` 8/8, `test-docs`) **plus** all **17 live native Linux `io_uring` integration suites** (`test-linux-policy`, `test-conformance`, `test-stress`, `test-challenger`, `test-resilience`, `test-runtime-loop`, `test-iogroup-zero-alloc`, `test-dns-fs`, `test-vectored-process`, `test-udp-batch`, `test-unix-scm`, `test-wave1`, `test-v02`, `test-quickstart`, `test-examples`, `test-mojoc-core`, `test-mojoc-compute`) + `test-prelude` + `bench-footprint` + `test-pixi-build`.
> - **`Linux LD-3 Seccomp Fallback (epoll)` (`linux-ld3-seccomp`)**: Runs inside Docker `ubuntu:24.04` where default seccomp blocks `io_uring_setup` with `EPERM`, verifying core/DST/`test-conformance`, `LD-3` loud failure (`test-linux-policy`), and `PERNO_ALLOW_EPOLL_FALLBACK=1` `test-mojoc-core` + `test-mojoc-compute` live.
> - **`Sanitizers` (`macos-15` & `ubuntu-24.04`)**: Executes `pixi run test-asan` (12 suites incl. `test_bytes`, `test_service_local_rc_stack`, `test_wave1_io_spi_runtime`, `test_v02_foundation` + `alloc_spy.c` UBSAN) and `pixi run test-tsan` (9 suites incl. `test_v02_foundation`) on both macOS ARM64 and Linux x86_64.
> - **`Package` (3-way `macos-15`, `ubuntu-24.04`, `ubuntu-24.04-arm`)**: Builds and smoke-tests `.conda` packages via `rattler-build`.
>
> Only live `max.gpu.host` GPU device execution (`-D PERNO_GPU_ENABLE_MAX_DEVICE=1`) requires MAX GPU drivers/hardware (core `perno/` itself retains strictly zero `max` imports under `LD-6`).

---

## 4. Feature Gating, Apache-2.0 Licensing, `pixi-build-mojo` & `.mojoc` Packaging

### Three-Way Feature Gating Discipline

| Pattern | Modules / Types | Unused Cost | Works from `.mojoc` without `-D`? |
| :--- | :--- | :---: | :---: |
| **Option B (Opt-in submodules + `comptime if` DCE)** | `perno.introspect` (live fibers & metrics), `perno.resilience`, `perno.bytes` (buffers + SIMD byte scanners), `perno.service`, Layer-0 `\|`/`&`/`group` | `0 B` / `0 ns` | **Yes** — auto-included in `perno.mojoc`, zero core prelude bloat |
| **Hybrid (Defaulted `Bool` param + `-D` default)** | `SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS]`, `StatsSlabAllocator` | `0` extra insns on `[False]` | **Yes** — `SlabAllocator[]` (`False`) & `StatsSlabAllocator` (`True`) coexist |
| **Option A (Standalone sibling packages)** | **`perno_compute/`** (`perno_compute.{pipeline,simd,introspect}` compute DAGs & numeric SIMD) and **`perno_gpu/`** (optional deferred last-layer Modular MAX GPU bridge, `PinnedBufPool`, `DynamicBatcher`) | `0` compute-DAG bloat and `0` `max`/`std.python` imports in `perno/` (`LD-6`) | **Yes** — separate `perno_compute.mojoc` & `perno_gpu.mojoc` |

### Licensing Boundary

- **Core `perno`** (and Perno's own optional integration sources under `perno_gpu/`): licensed under the **Apache License, Version 2.0** (see root [`LICENSE`](../LICENSE) and [`COMPATIBILITY.md`](../COMPATIBILITY.md)).
- **Modular MAX SDK boundary**: When optional `perno_gpu/` is combined with Modular's MAX SDK (`max` package / GPU runtime), Modular's MAX components remain subject to the **MAX License**. Core `perno/` retains strictly zero `max` and zero `std.python` imports (`LD-6`).

### Primary Downstream Consumption (`pixi-build-mojo` via GitHub Repo Pin)

The recommended way for downstream projects to depend on Perno is directly from GitHub via **`pixi-build-mojo`** (configured in root [`pixi.toml`](../pixi.toml) with `[workspace] preview = ["pixi-build"]`, `backend = { name = "pixi-build-mojo", version = ">=0.2.10,<1" }` from `conda-forge`, and `extra-args = ["--Werror"]`). No extra custom channels are needed:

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
# Install Perno (`lib/mojo/perno.mojoc`) and run/build with zero `-I` flags
pixi install
pixi run mojo run --Werror main.mojo
pixi run mojo build --Werror -O3 main.mojo -o my-app
```

### Precompiled `.mojoc` Packages, Local Conda Recipe & Isolated Consumer Verification

Because Mojo 1.3's `.mojoc` format preserves **non-elaborated Mojo IR**, downstream consumers (whether via `pixi-build-mojo` or manual `.mojoc` builds) can instantiate parametric types with fresh compile-time arguments (such as `SlabAllocator[STATS=True]`, `CoreShard[SimProactor]`, `FusedSimd`, or `Tracing[HeartbeatExecutor]`) directly against `perno.mojoc` without raw `.mojo` sources and without `-D` flags:

```bash
# 1. Verify end-to-end external `pixi-build-mojo` consumer installation & execution
pixi run test-pixi-build

# 2. Precompile core `perno` and Option-A sibling packages (`perno_compute`, `perno_gpu`) manually
pixi run build-package          # mojo precompile --Werror perno -o package/perno.mojoc
pixi run build-compute-package  # mojo precompile --Werror -I package perno_compute/perno_compute -o package/perno_compute.mojoc
pixi run build-gpu-package      # mojo precompile --Werror -I package perno_gpu/perno_gpu -o package/perno_gpu.mojoc

# 3. Consume a local `.mojoc` directory manually (no raw `.mojo` sources needed)
mojo run -I /path/to/package app.mojo
mojo build -O3 -I /path/to/package app.mojo -o app

# 4. Optional: build local Conda packages via rattler-build
#    (pins `mojo-compiler` exact)
pixi exec rattler-build build --recipe conda.recipe/recipe.yaml
pixi exec rattler-build build --recipe perno_compute/conda.recipe/recipe.yaml

# 5. Run isolated user-perspective `.mojoc` consumer tests (`core`, `compute`, `gpu`)
pixi run test-mojoc
```

What `pixi run test-pixi-build` and `pixi run test-mojoc` verify (see [`COMPATIBILITY.md`](../COMPATIBILITY.md) for the full `pixi-build-mojo`, `uv`, and local `rattler-build` guides and three-tier `perno` / `perno.spi` / `perno.experimental` stability contract):
- **`test-pixi-build`**: Creates an isolated external Pixi project depending on `perno` via `pixi-build-mojo`, installs `lib/mojo/perno.mojoc`, and executes real `perno` APIs under both `pixi run mojo run --Werror` and `pixi run mojo build --Werror -O3` with zero `-I` source flags.
- **`test-mojoc-core`**: Copies **only** `package/perno.mojoc` into a clean `/tmp/perno_mojoc_user_test/package` directory (asserting zero raw `.mojo` files and passing no `-I .`), then executes all **8** core user journeys in [`tests/test_mojoc_consumer.mojo`](../tests/test_mojoc_consumer.mojo) (TCP echo, `Runtime.compute`, `SimProactor` DST, live `alloc_spy == 0` enforcement, coexisting `SlabAllocator()` + `StatsSlabAllocator()` without `-D PERNO_SLAB_STATS=1`, Layer-0 algebra + `BufLease`, `perno.resilience`, and `perno.run`/`perno.sim_run` + `perno.bytes` + three-tier exports) under **both** `mojo run --Werror` (**8/8**) and `mojo build --Werror -O3` with `PERNO_REQUIRE_ALLOC_SPY=1` (**8/8**, `alloc_spy == 0`).
- **`test-mojoc-compute`**: Copies **only** `perno.mojoc` + `perno_compute.mojoc` into `/tmp/perno_compute_mojoc_user_test/package` and runs compute DAG pipelines (`perno_compute.pipeline` + `perno_compute.introspect` `Tracing`) and register-fused SIMD (`perno_compute.simd`) in [`tests/test_mojoc_compute_consumer.mojo`](../tests/test_mojoc_compute_consumer.mojo) under both `mojo run --Werror` (**2/2**) and `mojo build --Werror -O3` with `PERNO_REQUIRE_ALLOC_SPY=1` (**2/2**, `alloc_spy == 0`).
- **`test-mojoc-gpu`**: Copies **only** `perno.mojoc` + `perno_gpu.mojoc` into `/tmp/perno_gpu_mojoc_user_test/package` and runs a fused GPU pipeline through `CoreShard[SimProactor]` + `GpuCompletionBridge` under both `mojo run --Werror` and `mojo build --Werror -O3`.
- **Binary & archive footprint (`pixi run bench-footprint`, Mojo `1.3.0 (421b1046)`, CI-gated `<= 8 MB` `.mojoc` / `<= 1.5 MB` binary)**: `perno.mojoc = 4,722,563 B` (`4.50 MiB`, lean after extracting `perno_compute/`), `bench_micro -O3` binary = `553,440 B` (`~540 KiB`).

---

## 5. Optional Last-Layer `perno_gpu`: Fused Pipelines & Non-Blocking Reactor Bridge (`LD-6`)

> **Priority & Scope**: Core `perno/` is a fast, safe, and robust async runtime foundation (built so web frameworks and services can be layered on top). `perno_gpu/` is an **optional, deferred last-layer extension** (lower priority than core runtime work).

`perno_gpu/` bridges Perno's thread-per-core reactors to GPU DMA memory and fused elementwise kernels while enforcing two non-negotiable invariants (both automatically audited across every `.mojo` file in `tests/test_gpu_pipeline.mojo`):
1. **`LD-6` Isolation**: Zero `import max` / `from max` statements anywhere inside core `perno/`.
2. **Zero Blocking `.synchronize()`**: Neither `GpuCompletionBridge` nor `GpuPipelineExecutor` ever calls blocking `DeviceEvent.synchronize()` or `ctx.synchronize()` on a reactor thread.

```mermaid
flowchart LR
    STAGE["FusedGpuStage (gpu_scale | gpu_bias | gpu_relu | .optimize())"] -->|"GpuOpTable (DevicePassable, <= 16 ops)"| EXEC["GpuPipelineExecutor"]
    BUF["MaxHostBuffer (4096 B DMA-aligned, origin-tracked as_span)"] --> EXEC
    EXEC -->|"submit_sender(stage, src, dst, bridge) [BL-07 exec_origin, bridge_origin]"| SND["GpuPipelineSender (Sender & StopAwareSender)"]
    SND -->|"connect()"| OP["GpuPipelineOp (not Movable, OperationState)"]
    EXEC -->|"signal(target_value) [release]"| FLAG["MaxCompletionFlag"]
    FLAG -->|"MaxGpuEventPoller.is_ready() [acquire, non-blocking]"| BRIDGE["GpuCompletionBridge (spinlock OwnedPointer state, atomic single-completion)"]
    BRIDGE -->|"Step C TickPollHook + DoorbellHandle"| SHARD["CoreShard Reactor Loop"]
    SHARD -->|"run_or_defer (0 blocking syncs)"| OP
```

### Core `perno_gpu` Building Blocks

- **4096 B DMA `MaxHostBuffer[dtype]`, `MaxPinnedIoBuffer` & Linear `PinnedBufPool` (`perno_gpu/perno_gpu/max_bridge.mojo`)**:
  - `MaxHostBuffer[dtype]` allocates host-pinned memory aligned to `HOST_DMA_ALIGN = Alignment.of_bytes[4096]()` inside a refcounted `ArcPointer[_PinnedSlabBox]`, exposing `as_span(ref self) -> Span[Scalar[Self.dtype], origin_of(self)]` (`BL-06`).
  - `MaxPinnedIoBuffer.from_host_buffer(buf)` implements `PinnedMemProvider` and `perno.core.traits.IoBuffer` with `io_domain_kind() == IoBufferDomain.GPU_PINNED` (`3`) for zero-copy NIC ↔ GPU staging.
  - **`PinnedBufPool` & linear `PinnedBufLease`** (`Gap 13.2`): Pre-allocates a fixed slab of 4096 B page-aligned host-pinned buffers with an O(1) LIFO free stack (`alloc_spy == 0` on acquire/recycle). `PinnedBufLease` is **`not Deinitable`** (linear) and conforms to `IoBuffer` (`io_domain_kind() == IoBufferDomain.GPU_PINNED`), so every NIC/GPU lease must be explicitly returned via `lease^.release()` or `pool.recycle(lease^)`.
- **`DevicePassable` `GpuOpTable[dtype, MAX_OPS = 16]` & `FusedGpuStage` (`perno_gpu/perno_gpu/pipeline.mojo`)**:
  - Encodes up to `MAX_OPS` consecutive elementwise operations inline (`GpuOpEntry[DType.float32] = 12 B`, `GpuOpTable[DType.float32, 16] = 196 B`, zero heap allocs) with identical host and GPU ABI layout (`DevicePassable`).
  - Uses native Mojo 1.3 **`enum`** for `GpuOpKind` (14 opcodes: `NOP`, `SCALE`, `BIAS`, `LINEAR`, `CLAMP`, `RELU`, `LEAKY_RELU`, `ABS`, `NEG`, `SQUARE`, `MIN_SCALAR`, `MAX_SCALAR`, `SIGMOID`, `SILU`) and `GpuBackendKind` (`Gap 11.1`, zero `_subtree` hooks repo-wide).
  - Composes via `|` (including at `comptime`), compacts algebraically via `.optimize()` / `fold_affine()`, executes in a single `vectorize` SIMD pass over `MaxHostBuffer`s on host, and exposes `table.eval_element_at(src, dst, tid, n)` for 1D MAX GPU kernels.
- **MAX Direction-Accurate Primitives & Zero-Alloc `GpuCompletionBridge` (`perno_gpu/perno_gpu/domain.mojo`, `perno_gpu/perno_gpu/max_bridge.mojo`)**:
  - **Host → GPU signaling (`HostToGpuGate` / `DeviceGraphGate`, `Gap 13.1`)**: Models MAX `CompletionFlag`'s true Host → GPU direction (`signal_release()` / `is_released()` / `reset()`), gating pre-enqueued `DeviceGraph` launches without blocking the reactor.
  - **GPU → Host completion (`MaxHalEventPoller`, `MaxCudaHostCallbackBridge`, `MaxGpuEventPoller`)**: `MaxHalEventPoller` polls cross-vendor HAL `Event[EVENT_FLAG_CPU_VISIBLE].is_ready()` non-blockingly and fits inside `PendingGpuSlot`'s **64-byte inline SBO buffer** (`0` heap allocations in `register_poll`, `alloc_spy == 0`). `MaxCudaHostCallbackBridge` bridges CUDA `enqueue_host_func` callbacks directly into `GpuCompletionBridge.notify_external` + `DoorbellHandle`.
  - **Poll-interval clamping (`TickPollHook.pending_poll_interval_ns`)**: `GpuCompletionBridge.as_tick_poll_hook(pending_poll_interval_ns=DEFAULT_GPU_POLL_INTERVAL_NS)` wires a `TickPendingFn` predicate and 50 µs default clamp into `CoreShard` so parked shards never stall waiting on polled HAL events while idle shards (0 pending GPU ops) sleep indefinitely with zero wakeup overhead.
  - **`GpuPipelineSender` (`ComposableSender`) & `await_gpu_pipeline`**: Conforms to `ComposableSender` (`| then(...)`, `| with_timeout(...)`, `| with_stop_token(...)`), passes `ShardWaker` + `DoorbellHandle` inside `GpuDispatchDesc`, and exposes the `await_gpu_pipeline(...)` `FiberIo` helper.
- **Zero-TLS Cross-Fiber `DynamicBatcher[Req, Resp]` (`perno_gpu/perno_gpu/batcher.mojo`, `Gap 13.2`)**:
  - Coalesces concurrent fiber requests into GPU-sized batches bounded by `max_batch`, `token_budget`, and `max_wait_ns`, with pre-dispatch `StopToken` eviction so canceled callers never consume GPU slots.
- **Optional Streaming SSE Gateway Example (`examples/ai_sse_gateway.mojo`)**:
  - Demonstrates end-to-end HTTP request framing (`perno.bytes.find_crlf_crlf`) → register-fused SIMD normalization (`perno_compute.simd`) → `DynamicBatcher` coalescing → `perno_gpu` fused pipeline over `PinnedBufPool` → streaming Server-Sent Events (`text/event-stream`).
- **`GpuPipelineExecutor` Backends & Guarded `-D PERNO_GPU_ENABLE_MAX_DEVICE=1`**:
  - `GpuBackendKind.HOST_DMA_INLINE`: deterministic 1-pass SIMD over 4096 B `MaxHostBuffer` (`alloc_spy == 0`).
  - `GpuBackendKind.HOST_DMA_DEFERRED`: manual `GpuPendingDispatch.complete()` for deterministic tick-by-tick `SimProactor` DST.
  - `GpuBackendKind.HOST_DMA_ASYNC_WORKER`: lazy off-reactor thread (`QOS_CLASS_USER_INITIATED`) signaling `MaxCompletionFlag` + `DoorbellHandle`.
  - `GpuBackendKind.MAX_DEVICE_HOOK`: dispatches a `GpuDispatchDesc` (`abi_version = MAX_KERNEL_ABI_VERSION`, `is_dma_aligned()`, `grid_dim`, `block_dim`) through `MaxGpuDispatchHooks` without ever blocking the reactor; live device enablement is guarded behind `-D PERNO_GPU_ENABLE_MAX_DEVICE=1` (`PERNO_GPU_ENABLE_MAX_DEVICE`, `gpu_accelerator_available()`, `max_device_backend_enabled()`).
- **`BL-07` Origin-Tracked `GpuPipelineSender`**:
  - `exec.submit_sender(stage, src, dst, bridge)` returns `GpuPipelineSender[dtype, MAX_OPS, Q, exec_origin, bridge_origin]` (`Sender, StopAwareSender`), tracking both `exec_origin: MutOrigin` and `bridge_origin: MutOrigin` at compile time (`0 B / 0 ns`). Mojo's ASAP destructor pass therefore guarantees `exec` and `bridge` outlive the sender and connected `GpuPipelineOp` across `shard.block_on(...)`, `Then(...)`, `WithTimeout`, and `WithStopToken` with zero manual keep-alives.

### Runnable Example: Fused GPU Pipeline + `.optimize()` + Origin-Tracked `GpuPipelineSender`

```mojo
from perno import Duration
from perno.spi import CoreShard, Then, WithTimeout
from perno_gpu import (
    GpuBackendKind,
    GpuCompletionBridge,
    GpuDispatchReceipt,
    GpuPipelineExecutor,
    MaxGpuEventPoller,
    MaxHostBuffer,
    gpu_bias,
    gpu_clamp,
    gpu_relu,
    gpu_scale,
)


def receipt_ops(var r: GpuDispatchReceipt) -> Int:
    return r.ops_fused


def main() raises:
    # 1. Compose with `|` and fold adjacent affine ops (SCALE | BIAS -> LINEAR)
    var fused = (
        gpu_scale[DType.float32](2.0)
        | gpu_bias[DType.float32](1.0)
        | gpu_relu[DType.float32]()
        | gpu_clamp[DType.float32](0.0, 10.0)
    ).optimize()
    print("optimized op count =", fused.op_count())  # 3 (LINEAR | RELU | CLAMP)

    # 2. Allocate 4096 B DMA-aligned host buffers
    var src = MaxHostBuffer[DType.float32](16)
    var dst = MaxHostBuffer[DType.float32](16)
    for i in range(16):
        src[i] = Float32(i) - 4.0

    # 3. Wire GpuCompletionBridge into CoreShard Step C TickPollHook (zero .synchronize())
    var shard = CoreShard(minimal_spin=True)
    var bridge = GpuCompletionBridge[MaxGpuEventPoller](shard.waker())
    shard.set_tick_poll_hook(bridge.as_tick_poll_hook())

    var exec = GpuPipelineExecutor[DType.float32](
        GpuBackendKind.HOST_DMA_ASYNC_WORKER
    )

    # 4. BL-07 origin tracking keeps `exec` & `bridge` alive across block_on + Then + WithTimeout
    var ops_ran = shard.block_on(
        WithTimeout(
            Then(exec.submit_sender(fused, src, dst, bridge), receipt_ops),
            Duration.ms(250),
        )
    )
    print("ops_ran =", ops_ran, "dst[0] =", dst[0], "dst[6] =", dst[6])
    # ops_ran = 3, dst[0] = 0.0 (clamped ReLU of -7), dst[6] = 5.0 (2*2 + 1)
    print("blocking sync calls =", exec.stats().blocking_sync_calls)  # 0
```

---

## Behavioral Notes & Further Reading

- **`CoreShard` 9-Step Reactor Integration**: Step C drains `RigtorpSpsc` (`non_empty_senders` `ctz64`), `VyukovMpscQueue`, and `TickPollHook` (`GpuCompletionBridge`, with `pending_poll_interval_ns` clamping parked poll deadlines when GPU ops are pending); Step D refreshes `CalibratedClock.now_ns()`, advances `TimingWheel`, and reaps `CancelQuarantine`; Step E calls `SlabAllocator.reclaim_remote_frees()`; Step I runs the Dekker `fence(sequential)` park protocol before `proactor.poll_and_wait(wheel.next_deadline_ns(now_ns), worker)`.
- **Verified Gate Coverage (`origin/main` `d839428`, Mojo `1.3.0`, Run `50197336699`)**: `test-mem` (14/14), `test-slab-hybrid` (8/8), `test-slab-stats` (`-D PERNO_SLAB_STATS=1`, 14/14 + 8/8), `test-sync` (23/23), `test-bytes` (11/11), `test-service` (7/7), `test-wave1` (8/8), `test-v02` (6/6), `test-kqueue` (16/16), `test-linux-policy` (22/22, live on Linux `x86_64`/`ARM64` `io_uring` and Docker seccomp `epoll`), `test-uring-bundles` (5/5), `test-conformance` (4/4), `test-stress` (4/4, OS `fd_delta == 0`), `test-fuzz` (4/4, 12,000 iters each), `test-dst` (11/11), `test-compile-fail` (37/37), `test-cross` (8/8 incl. `O_EXCL`/`AT_REMOVEDIR`/`constant_time_eq`/`secure_zero` & fiber switch zero-prologue ASM check), `test-docs` (fenced `--Werror` + compile-fail snippets), `test-prelude` (53/55 Tier-1 symbols), `test-asan` (12/12 suites), `test-tsan` (9/9 suites), `test-gpu` (17/17), `test-gpu-pipeline` (13/13), isolated `test-mojoc-core` (8/8 `mojo run --Werror` + 8/8 `mojo build --Werror -O3` with `PERNO_REQUIRE_ALLOC_SPY=1`), isolated `test-mojoc-compute` (2/2 + `alloc_spy == 0`), isolated `test-mojoc-gpu`, and `test-pixi-build` all pass with `0` warnings and `alloc_spy == 0`.

**Related Guides:**
- [README.md](../README.md) — Quickstarts, layer selection matrix, and runnable examples
- [COMPATIBILITY.md](../COMPATIBILITY.md) — Three-tier API stability contract, `.mojoc` exact-pin policy, `pixi-build-mojo` GitHub / `uv` / `rattler-build` guides
- [Layer-0 P2300 Senders, Operator Algebra & Linear Safety](layer0-p2300-and-linear-safety.md) — `Sender`/`Receiver`, `IntrusiveOpHeader`, `|`/`&`/`group`, linear `BufLease`/`InFlightOp`, and `StopToken`
- [Compute Pipelines, Introspection & Register-Fused SIMD](compute-pipelines-and-simd.md) — Heartbeat fork-join, standalone `perno_compute.pipeline`, `comptime_run`, `Tracing`, and `perno_compute.simd`
- [Fibers, Resilience & Deterministic Simulation Testing](fibers-resilience-and-dst.md) — Layer-1 `FiberExecutor` / `Io` / `IoGroup`, `perno.resilience`, and `SimProactor` DST
- [DESIGN.md](../DESIGN.md) — Full living architecture & ABI specification
