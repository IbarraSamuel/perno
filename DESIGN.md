# Perno — Living Design & Architecture Specification (`DESIGN.md`)

> **Repository**: `/Users/samuel/coding/mojo/perno`  
> **Mojo Baseline**: `Mojo 1.3.0.dev2026120317 (26e2f8b3)`  
> **Priority Hierarchy**: **1. Speed → 2. Safety → 3. Robustness → 4. Ease of use**  
> **Integrity Mode**: `demo` (100% original Mojo / ASM / C-shim implementation)

---

## 1. Overall Architecture & Acyclic Layered DAG

Perno is a thread-per-core (TPC), zero-allocation async I/O and fork-join compute runtime. Every internal module obeys a strict acyclic topological import order (Level 0 → Level 8) using concrete submodule imports, while top-level `perno/__init__.mojo` and each subpackage `__init__.mojo` re-export a clean, cycle-free public prelude (including cross-platform `comptime DefaultProactor`, `BL-29`) with zero runtime overhead:

| Level | Package / Modules | Responsibility |
| :--- | :--- | :--- |
| **0** | `perno/sys/*` | OS ABI structs, `comptime assert` layout verification, guarded `external_call` & `inlined_assembly` (`arch`, `posix`, `thread`, `socket`, `linux_uring`, `linux_epoll`, `macos_kqueue`, `windows_iocp`) |
| **1** | `perno/sync/{spsc,mpsc}.mojo` | 128B cache-line-isolated lock-free IPC (`RigtorpSpsc`, `VyukovMpscQueue`, `VyukovMpscNode`) |
| **2** | `perno/core/*` | Zero-vtable P2300 `Sender`/`Receiver`/`OperationState`, 8B `Duration` (`duration.mojo`), zero-cost `SendInt`/`SendScalar`/`SendString`/`SendBytes`, 32B `IntrusiveOpHeader`, linear `not Deinitable` `InFlightOp`/`BufLease`, bounded trampoline, `WithStopToken`, combinators & Layer-0 operator algebra (`algebra.mojo`: `ComposableSender`, `SenderAdaptor`, `\|` / flat `&` / `group`, `WhenAllFlat`) |
| **3** | `perno/mem/*` | `CalibratedClock` (`UInt128` mul-shift), `HugeArena`, `CancelQuarantine`, hybrid `SlabAllocator[STATS = DEFAULT_SLAB_STATS]` & `StatsSlabAllocator`, 4-level `TimingWheel` |
| **4** | `perno/proactor/*` | `Proactor` trait, `ProactorConfig.sim_faults`, `SimProactor` (virtual clock, parked waiters, virtual TCP/FS DST), shared `ReadinessAdapter`, `KqueueProactor`, `IoUringProactor`, opt-in `EpollProactor`, `WindowsIocpProactor` |
| **5** | `perno/sched/*`, `perno/sync/channels.mojo` | `CoreShard[P = DefaultProactor]` 9-step reactor loop (embeds `SlabAllocator[]`, `SimProactor` virtual clock), `HeartbeatMonitor` fork-join compute + `DisjointSpan[T]`, `with Runtime[P = DefaultProactor]`, typed `CoreSpscChannel` / `Oneshot` / generic-slab `CoreMpscChannel` |
| **6** | `perno/fiber/*` | Stackful fibers (`pop.inline_asm` + `.s` DWARF CFI oracle), `StackPool` with `mprotect(PROT_NONE)` guard pages & `sigaltstack`, `FiberExecutor[P = DefaultProactor]` & `FiberIo[P = DefaultProactor]` |
| **6b / 7a** *(Opt-in Option B)* | `perno/pipeline/*`, `perno/introspect/` | Single-entry Heartbeat compute DAGs (`\|` / flat `&` / `group`, closures, `spread`/`zip`/`branch`/`map`/`reduce`), `comptime_run`, static `GraphStats`/`to_mermaid()`/`to_dot()`, and zero-cost `Tracing` (`IS_TRACING=False` 100% DCE + lock-free `BranchTraceBuffer`) |
| **6b / 7a** *(Opt-in Option B)* | `perno/simd/*` | Register-fused SIMD kernels (`SimdKernel`, `FusedSimd`, `ScaleSimd`/`BiasSimd`/`LinearSimd`/`ClampSimd`/`CastSimd`/`SimdFn`) and cache-tiled `ParSpanStage` / `par_span` over `DisjointSpan[T]` + `Runtime.parallel_for_chunks` |
| **7** | `perno/io/*` | Monomorphized `Io` (`sleep(Duration)`, `yield_now()`, virtual-DST hooks), `EagerIo`, `ProactorIo[P = DefaultProactor]`, `IoGroup.for_io`/`spawn(arg^)`, `IoSelect`, `TcpListener`/`TcpStream` (`MutSpan`/`StringSpan`/`recv_timeout`/`accept_stoppable`), `RecvStream`, `UdpSocket`/`ClosingUdpSocket`, `File`/`ClosingFile`/`OpenOptions` |
| **7b** *(Opt-in Option B)* | `perno/resilience/*` | Zero-TLS (`LD-5`), real-`StopToken` resilience across Layer-0 P2300 `ComposableSender`/`SenderAdaptor` (`RetryPolicy`, `Retry`, `Fallback`, `Recover`, `Timeout`, `AfterDelay`, `Race`, `HedgedSelect`) and Layer-1 `Io`/`FiberIo` (`retry`, `fallback`, `recover`, `timeout`, `race`, `hedged_race`) |
| **8** *(Option A)* | `perno_gpu/` | Independent package bridging Perno reactors to 4096B DMA `MaxHostBuffer`, non-blocking `GpuCompletionBridge`/`MaxCompletionFlag` polling, and composable fused GPU pipelines (`pipeline.mojo`: `GpuOpTable`, `FusedGpuStage`, `GpuPipelineExecutor`, `BL-07` origin-tracked `GpuPipelineSender`) |

### Feature Gating Strategy (Option B vs. Hybrid vs. Option A)

- **Option B (Opt-in submodules + compile-time type parameters / `comptime if` DCE)** — Default for standalone or generic-boundary capabilities (`perno/pipeline/`, `perno/introspect/`, `perno/simd/`, `perno/resilience/`, Layer-0 `|`/`&`/`group`, `comptime_run`, `Tracing` `IS_TRACING: Bool`): core `perno/` has zero imports of Option B submodules (0 bytes and 0 runtime cost when unused), and they work cleanly from precompiled `perno.mojoc` without `-D` flags.
- **Hybrid (`struct SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS]`)** — Used only where a feature lives inside non-generic core structs (`CoreShard`, `Runtime`, `FiberExecutor`, `ProactorIo`) so core types avoid viral type-parameter contagion (`var slab: SlabAllocator[]`), while standalone callers and `.mojoc` consumers can still instantiate `StatsSlabAllocator` (`SlabAllocator[STATS=True]`) alongside zero-overhead `SlabAllocator[False]` in the same program without `-D PERNO_SLAB_STATS=1`.
- **Option A (Separate package)** — Keeps heavy external dependencies and distinct licensing isolated (`perno_gpu/` for Modular MAX GPU; core `perno/` retains 0 `max` imports under `LD-6`).

### Enforced Locked Decisions (LD-1 through LD-6)

1. **LD-1 (Stackful Fibers Timing)**: Layer 0 defines `SuspensionHook` first; Phase 2 validates zero-alloc P2300 combinators on a real HTTP/1.1 & RESP pipelined loopback benchmark before Phase 5 fibers land.
2. **LD-2 (Dual Fiber Switch)**: Pure-Mojo `@inline(.never)` `pop.inline_asm` (explicit register pinning, `"memory"` clobber, `d8`–`d15` preserved on ARM64, never touching `x18` on Darwin; zero-prologue naked direct-`ret` with `isStackAligned=False` on ARM64 at `-O1`+ without ASan, falling back to frame-safe `isStackAligned=True` `adr/br` at `-O0`/ASan) paired with `-D PERNO_FIBER_USE_ASM_ORACLE=1` `.s` assembly routines carrying full `.cfi_*` DWARF unwind metadata.
3. **LD-3 (Explicit Linux `epoll` Fallback)**: `io_uring_setup` failure never falls back silently; requires `config.allow_epoll_fallback == True` or `PERNO_ALLOW_EPOLL_FALLBACK=1`, otherwise fails loudly with `IoError.EPOLL_FALLBACK_REQUIRED`.
4. **LD-4 (Apple Silicon Topology)**: Default shards = `hw.perflevel0.physicalcpu` (P-cores only) at `QOS_CLASS_USER_INITIATED` (`0x19`), with `QOS_CLASS_USER_INTERACTIVE` (`0x21`) reserved for explicit minimal-spin parked `kqueue` shards and opt-in E-core offload (`hw.perflevel1.physicalcpu`) at `QOS_CLASS_UTILITY` (`0x11`) / `QOS_CLASS_BACKGROUND` (`0x09`).
5. **LD-5 (Zero Ambient TLS)**: Core `perno/` never uses thread-local storage; `WorkerHandle` / `Io` / `ComputeCtx` are passed explicitly in registers.
6. **LD-6 (Zero `max` Dependency in Core `perno/`)**: Core `perno/` exposes `IoBuffer`, `ShardWaker`, and `TickPollHook`; `perno_gpu/` lives in a separate package.

---

## 2. Phase 0: OS ABI, Apple Silicon Topology, Clock & Lock-Free IPC (Wave 1 / M0)

### 2.1 Cross-Target `external_call` Gating & Verification Matrix

Every OS-specific `external_call` is strictly guarded behind `comptime if CompilationTarget.is_macos()`, `CompilationTarget.is_linux()`, or `CompilationTarget._os() == "windows"` so cross-compilation succeeds cleanly across:
- `arm64-apple-darwin` (native runtime + live `kqueue`, `pthread`, `sysctlbyname`, `socket`, `mach_timebase_info`)
- `x86_64-unknown-linux-gnu` (`--emit=llvm`, `--emit=asm`)
- `aarch64-unknown-linux-gnu` (`--emit=llvm`, `--emit=asm`)
- `x86_64-pc-windows-msvc` (`--emit=llvm`)

> **Platform Boundary**: Live Linux kernel `io_uring_setup` / `io_uring_enter` / `epoll_wait` syscalls and live Windows `CreateIoCompletionPort` / `GetQueuedCompletionStatusEx` syscalls require target Linux (5.15–6.15+) or Windows OS hardware for kernel execution. On macOS, their full ABI assertions, policy state machines, and LLVM IR / assembly output are verified natively and via cross-compilation.

### 2.2 Verified OS ABI Struct Layouts & Subtle Mojo 1.3 Findings

| Module | Struct / Type | Size (B) | Align (B) | Notes / OS Divergence |
| :--- | :--- | :---: | :---: | :--- |
| `arch` | `CacheLineAligned[T]` | `128` | `128` | Uses `@align(128)` on struct (`CACHE_LINE_SIZE = 128` on Apple Silicon, `64` elsewhere) |
| `posix` | `timespec_t` | `16` | `8` | `(tv_sec: Int64, tv_nsec: Int64)` |
| `posix` | `mach_timebase_info_t` | `8` | `4` | `(numer: UInt32, denom: UInt32)` |
| `posix` | `rusage_t` | `144` | `8` | LP64 `struct rusage` |
| `posix` | `sigset_t` | `4` / `128` | `4` / `8` | `UInt32` on macOS vs `Array[UInt64, 16]` on Linux |
| `posix` | `stack_t` | `24` | `8` | Divergent field order: macOS `(ss_sp, ss_size, ss_flags)` vs Linux `(ss_sp, ss_flags, ss_size)` |
| `posix` | `sigaction_t` | `16` / `152` | `8` | macOS `(handler, sa_mask(4), sa_flags(4))` vs Linux `(handler, sa_mask(128), sa_flags(4)+pad(4), sa_restorer)` |
| `socket` | `sockaddr_in` | `16` | `4` | macOS `(sin_len, sin_family, ...)` vs Linux `(sin_family: UInt16, ...)` |
| `socket` | `sockaddr_in6` | `28` | `4` | macOS `(sin6_len, sin6_family, ...)` vs Linux `(sin6_family: UInt16, ...)` |
| `socket` | `sockaddr_storage` | `128` | `8` | macOS `(ss_len, ss_family, ...)` vs Linux `(ss_family: UInt16, ...)` |
| `socket` | `iovec` | `16` | `8` | `(iov_base, iov_len)` |
| `socket` | `msghdr` | `48` / `56` | `8` | macOS `int` lengths (`48B`) vs Linux `size_t` lengths (`56B`) |
| `linux_uring` | `io_uring_sqe` / `sqe128` | `64` / `128` | `8` | Canonical 64B SQE + 64B `cmd` tail |
| `linux_uring` | `io_uring_cqe` / `cqe32` | `16` / `32` | `8` | Canonical 16B CQE + 16B `big_cqe` tail |
| `linux_uring` | `io_uring_params` | `120` | `8` | Includes 40B `io_sqring_offsets` + 40B `io_cqring_offsets` |
| `linux_uring` | `io_uring_probe` / `probe_op` | `16` / `8` | `4` | Header + 8B per-op capability entry |
| `linux_uring` | `io_uring_buf` / `buf_ring` / `buf_reg` | `16` / `16` / `40` | `8` | Ring-mapped & incremental (`IOU_PBUF_RING_INC = 2`) buffer rings |
| `linux_uring` | `io_uring_getevents_arg` / `napi` / `zcrx_ifq_reg` | `24` / `16` / `56` | `8` / `4` / `8` | Linux 6.12–6.15+ extensions |
| `linux_epoll` | `epoll_event_x86_64` | `12` | `1` | Packed `_events: Array[UInt8, 4]` + `_data: Array[UInt8, 8]` (no `@align(4)`!) |
| `linux_epoll` | `epoll_event_arm64` | `16` | `8` | `(_events: UInt32, _pad: UInt32, _data: UInt64)` |
| `macos_kqueue` | `kevent64_s` / `timespec_c` | `48` / `16` | `8` | Darwin `kevent64` + `EVFILT_USER` (`-10`) + `NOTE_TRIGGER` (`0x01000000`) |
| `windows_iocp` | `OVERLAPPED` / `OVERLAPPED_ENTRY` / `WSABUF` | `32` / `32` / `16` | `8` | Win64 IOCP & Winsock scatter/gather ABI |
| `sync/mpsc` | `VyukovMpscNode` | `8` | `8` | `next: Atomic[UInt]` ABI-locked to offset 0 of `IntrusiveOpHeader` |

**Subtle ABI & Mojo 1.3 Findings**:
1. **`Array[T, N]` & `Optional[MutOpaquePointer]` Trait Semantics**: In Mojo 1.3, `Array` is `(Copyable, Movable)` (neither `ImplicitlyCopyable` nor `TrivialRegisterPassable`), and `Optional[Pointer]` is `(Copyable, Movable)` (not `TrivialRegisterPassable`). FFI structs holding fixed arrays or nullable pointers use `(Copyable, Movable)` or `(Movable)` while preserving exact C ABI layout.
2. **Variadic C Syscalls on ARM64 Darwin**: Under AAPCS64 on Apple Silicon, variadic arguments are passed on the stack rather than in registers. `fcntl` and `open` **must** specify `num_fixed_args=2` in `external_call`, and Linux `syscall(...)` **must** specify `num_fixed_args=1`.
3. **Struct-Only `@align(N)` & Packed `epoll_event_x86_64`**: Mojo 1.3's `@align(N)` only raises alignment on `struct` declarations (invalid on fields and cannot lower alignment below field natural alignment). Thus `epoll_event_x86_64` uses byte arrays (`Array[UInt8, 4]` + `Array[UInt8, 8]`) with bit-shift accessors to enforce `size_of == 12`, `align_of == 1`.
4. **`x86_64` `rdtsc` 64-bit Reconstruction**: `rdtsc` splits the 64-bit TSC across `EDX:EAX`; `read_raw_counter()` combines them (`shlq $32, %rdx; orq %rdx, %rax`) to prevent 32-bit (~1s) wraparound.
5. **Mojo 1.3 ASAP Destruction Across `pthread_create`**: Passing a stack/owned `args` pointer laundered through `.unsafe_origin_cast[MutUntrackedOrigin]()` to `Thread.spawn` allows Mojo's ASAP lifetime pass to reclaim `args`'s stack slot or heap buffer immediately after `Thread.spawn` returns. Callers passing stack/owned thread args MUST keep `args` alive until after `thread.join()` (e.g., `_ = args` / `_ = args_list^` after `join()`).

### 2.3 Apple Silicon Topology & QoS Steering (`perno/sys/thread.mojo`)

Verified on host Apple M1 (`arm64-apple-darwin27.2.0`):
- `hw.perflevel0.physicalcpu` = **4** P-cores (default `CoreShard` pool, steered with `QOS_CLASS_USER_INITIATED = 0x19`; `QOS_CLASS_USER_INTERACTIVE = 0x21` reserved for explicit minimal-spin parked `kqueue` shards).
- `hw.perflevel1.physicalcpu` = **4** E-cores (opt-in E-core offload pool at `QOS_CLASS_UTILITY = 0x11` / `QOS_CLASS_BACKGROUND = 0x09`).
- `hw.cachelinesize` = **128** bytes; `sysconf(_SC_PAGESIZE)` = **16384** bytes.
- On Linux, `set_current_thread_affinity(cpu_id)` uses `sched_setaffinity` with a 128-byte `cpu_set_t` bitmask; on macOS, XNU QoS steering is best-effort (`pthread_set_qos_class_self_np`).

### 2.4 128-Byte Cache-Line Padding & Lock-Free IPC (`perno/sync/{spsc,mpsc}.mojo`)

- **`RigtorpSpsc[T: Movable, CAP: Int = 256]`**:
  - Separate `@align(128)` `_SpscProducerLine` (`tail: Atomic[UInt64]`, `cached_head: UInt64`), `@align(128)` `_SpscConsumerLine` (`head: Atomic[UInt64]`, `cached_tail: UInt64`), and `@align(128)` `_SpscSlotStorage` (`Array[MaybeUninit[Self.T], Self.CAP]`).
  - Uses `Ordering.relaxed` on thread-private owner loads (`tail` on producer, `head` on consumer) and `Ordering.acquire` / `Ordering.release` (`LDAPR`/`STLR` on ARM64, 0 RMW instructions) on cross-thread synchronization, with read-only empty/full spins (updating `cached_head`/`cached_tail` only when space/items exist).
  - Exposes `try_pop_into(mut out)` (zero `Optional` tag overhead), wrapping unsigned `len()` safe across `UInt64.max` wraparound (`R2-EDGE-18`), and 4×-unrolled bitmasked `try_push_batch` / `try_pop_batch` (`R2-PERF-06`, verified `0` `bl _memcpy` in `-O3` ASM, reaching `319–373 M msgs/s` at `B=16` and `738–1,083 M msgs/s` at `B=64` on Apple M1 P+P cores).
  - Slot pointers cast through `.unsafe_bitcast[Self.T]()` so arbitrary non-trivially-movable `T: Movable` types work with zero heap allocations. `try_push_or_return` supports linear non-`Deinitable` `T`, while `try_push` constrains `conforms_to(Self.T, Deinitable)`.
- **`VyukovMpscNode` & `VyukovMpscQueue`**:
  - `VyukovMpscNode` is an 8-byte `Atomic[UInt]` (`next`), ABI-locked to offset 0 of `IntrusiveOpHeader` for zero-wrapper intrusive enqueueing.
  - `_tail` (`Atomic[UInt]`) and `_head` (`UInt`) reside on separate `@align(128)` cache lines.
  - Uses `0` as a relocation-safe sentinel for `&self.stub` so `__init__` holds no self-referential pointer.
  - `push()` performs a single wait-free `Atomic[UInt]._xchg[ordering=Ordering.acquire_release]` followed by a `release` store to `prev[].next`.
  - `try_pop()` is strictly non-blocking: returns a 16B Mojo 1.3 `__union PopResult` (`BL-40`, reflection `Equatable` `BL-42`) with cases `.empty`, `.retry_later` (never spinning on the 1-instruction producer publication window), or `.item(ptr)`, eliminating pointer-to-int laundering.
  - `has_pending_nonblocking()` checks `effective_head != stub_addr` first (`R2-EDGE-02`, preventing permanent park deadlocks when a single unconsumed real node remains at `head == tail != stub`), then `effective_head != effective_tail` and `head.next != 0` so `CoreShard` Step I.3 treats both single-item tail states and `RETRY_LATER` as non-empty.

### 2.5 Calibrated Monotonic Clock (`perno/mem/clock.mojo`)

- Conforms to `TrivialRegisterPassable` (`BL-43`).
- On Apple Silicon: calibrates `mult` (`shift = 32`) from `mach_timebase_info` (`125/3`) and `cntfrq_el0` (`24_000_000 Hz` → `mult = 178956970667`), verified against `clock_gettime_nsec_np(CLOCK_UPTIME_RAW)`.
- On Linux ARM64: reads `cntfrq_el0`; on Linux x86_64: calibrates `rdtsc` against `clock_gettime(CLOCK_MONOTONIC)`; on Windows: uses `QueryPerformanceFrequency` / `QueryPerformanceCounter`.
- `now_ns()` computes `UInt64((UInt128(raw) * UInt128(self.mult)) >> UInt128(Self.shift))` with `comptime shift: UInt8 = DEFAULT_CLOCK_SHIFT` (`32`), compiling to a single widening multiply + fixed-immediate `extr ..., #32` on ARM64 (`1.34 ns` non-inlined, `0.59 ns` raw inlined OOO, `13.75 ns` `isb`-serialized) that cannot overflow `UInt64` across decades of continuous uptime. `ns_to_raw()` clamps the `UInt128` quotient to `UInt128(UInt64.max)` before narrowing (`BL-34`), preventing silent truncation on `>1 GHz` clocks.


---

## 3. Phase 1: Layer 0 P2300 Core, Linear Tokens, Memory/Timers & `SimProactor` DST (Wave 2 / M1)

### 3.1 Zero-Vtable P2300 State Machines & `WorkerHandle` (`perno/core/`)

- **32-Byte ABI-Locked `IntrusiveOpHeader` (`perno/core/header.mojo`)**:
  - `not Movable`, `size_of == 32`, `align_of == 8`.
  - Offset 0 holds `next: Optional[MutPointer[IntrusiveOpHeader, MutUntrackedOrigin]]` (8 B null niche), matching `VyukovMpscNode.next` at offset 0 for zero-wrapper intrusive cross-thread wakes via `as_mpsc_node_ptr()`.
  - Offset 8 holds a non-nullable `CompleteFn` (`def(MutPointer[IntrusiveOpHeader, MutUntrackedOrigin], mut WorkerHandle, Int32, UInt32) thin -> None`) defaulting to `_noop_complete_fn` (avoiding `Optional[fn]` 16 B bloat).
  - `TimerNode` and `WorkerHandle` reside alongside `IntrusiveOpHeader` in `header.mojo` and are re-exported from `timer.mojo` and `traits.mojo` so the Level 2 import graph remains strictly acyclic.
- **Zero-Vtable `WorkerHandle` & Leaf Proactor Traits (`perno/core/traits.mojo`)**:
  - `WorkerHandle` (`TrivialRegisterPassable`) carries `shard_ptr`, `now_ns_ptr` (`ImmPointer[UInt64, ImmUntrackedOrigin]`, `BL-41`), `shard_id`, `inline_depth`, `in_block_on`, and thin function pointers (`push_lifo_fn`, `push_fifo_fn`, `schedule_timer_fn`, `cancel_timer_fn`) explicitly in registers (zero ambient TLS).
  - `core` never imports `proactor`; instead, `BufferRecycler`, `AsyncCancelSink`, and `ProactorDrainer` live in `core/traits.mojo` and `Proactor` inherits them.
  - `OperationState(Deinitable)` is pinned (`not Movable` in concrete implementations) and `Sender.connect` writes directly into `out op: Self.OpState[R]`.
  - `IoError` uses reflection `Equatable` and complete `match` formatting in `write_to` / `from_win32_error` (`BL-42`, `R3-UX-01`: covers all defined POSIX errnos including `FAULT`, `NOMEM`, `ACCES`, `EXIST`, `MFILE`, `ADDRINUSE`, `ADDRNOTAVAIL`, `NETRESET`, `CONNABORTED`, `ISCONN`, `NOTCONN`, `INTR`, `IO`, `OPNOTSUPP`, `ALREADY`).
  - **Zero-Cost `Duration` (`perno/core/duration.mojo`, `R3-UX-05`) & Whitelisted `Send*` Wrappers (`perno/core/traits.mojo`, `R3-UX-03`)**: `Duration` is an 8-byte `TrivialRegisterPassable` (`size_of[Duration]() == 8 == size_of[UInt64]()`, verified byte-identical `-O3` ARM64 ASM `4 vs 4` insns) offering `ns`/`us`/`ms`/`secs`/`zero`, arithmetic, comparison, and `Writable` formatting (`50ms`, `2s`, `150us`), accepted by `SleepSender`, `WithTimeout`, `RecvTimeoutSender`, `RecvBufferedTimeoutSender`, `Io.sleep`, and `TcpStream.recv_timeout`. `SendInt`, `SendScalar[dt]`, `SendString`, and `SendBytes` provide explicitly whitelisted zero-cost `Send` wrappers (`2 vs 2` insns for `SendInt`) without opening a blanket `TrivialRegisterPassable` pointer-smuggling loophole.
  - **`WithStopToken[S: Sender]` (`perno/core/combinators.mojo`, `R3-UX-05`)**: Zero-allocation combinator supplying a `StopToken` (`StopTokenProvider`) directly to any stop-aware sender (`SleepSender`, `AcceptSender`, `RecvSender`, `RecvTimeoutSender`, `RecvBufferedTimeoutSender`), canceling 10s waits in `~2.4 ms` with `alloc_spy == 0`.
- **In-Place `init_with` Staging, Lean L0 `OpState`, `__union SelectValue`, Compile-Time Error Safety & Stop Cancellation (`perno/core/combinators.mojo`, `perno/core/stop.mojo`)**:
  - `PinnedSlot[T]` wraps `!pop.array<1, T>` with conditional `Deinitable where IsTriviallyDeinitable[T]` plus explicit `unsafe_deinit()` / `unsafe_forget()` (`BL-27`), preventing silent leaks of non-trivial `T` at compile time while keeping zero-cost `-O2` codegen for `ThenOp`, `LetValueOp`, `WhenAllOp`, `IoSelectOp`, and `WithTimeoutOp`.
  - **Lean L0 `OpState` & `OptionalStopSlot[enabled]` (`R2-PERF-05`)**: Removed dead `_pin`/`_active`/`_has_op1` fields and `MaybeUninit` receiver wrappers in `ThenReceiver`/`LetValueReceiver` (`168 B → 128 B`, `-40 B`), introduced 0-byte/0-store `OptionalStopSlot[enabled]` in `stop.mojo` (shrinking `SleepOp` to `<= 96 B` and TCP ops by `-40 B` when `not conforms_to(R, StopTokenProvider)`), and enforced whole-struct `Pointer(to=self)` LLVM SROA escape + 16 B Apple M1 STLF field alignment — cutting dynamic L0 `LetValue+Then` pipeline latency from `4.174 ns → 2.510 ns/op` (`1.66×`, beating the `< 3.0 ns` budget).
  - **Static Error Type Safety (`R2-EDGE-03`)**: Enforced `comptime assert` + `rebind_var` Error/Value equality checks across `WhenAll`, `IoSelect`, `WithTimeout`, `LetValue`, `ThenReceiver`, `_WaitOpReceiver`, `_EagerWaitOpReceiver`, `_ShardBlockOnReceiver`, and `_RtBlockOnReceiver`, rejecting mismatched error types at compile time instead of bitcasting incompatible stack slots (`12/12` compile-fail fixtures verified).
  - `SelectValue[A, B]` is a Mojo 1.3 `__union` (`BL-40`), cutting payload size by up to `47%` (`24 B → 16 B` for `Int`, `136 B → 72 B` for 64 B payloads) with branchless register-only `is_first` while still supporting `A == B`.
  - Single-path combinators (`Just`, `Then`, `LetValue`) AND timeout/select paths (`WithTimeout`, `IoSelect`, `RecvTimeoutSender`, `RecvBufferedTimeoutSender`) support linear `not Deinitable` `BufLease` values cleanly, entering non-blocking `Draining` until all branches/timers finish.
  - `StopSource` / `StopToken` / `StopCallbackNode` + `OptionalStopSlot` + `StopTokenProvider` / `StopAwareSender` wire zero-allocation intrusive cancellation directly into `WithTimeout`, `IoSelect`, `SleepSender`/`SleepOp`, and all TCP ops (`submit_cancel` fires on timeout expiration instead of hanging).
- **Bounded Trampoline, Standalone Drain & Doorbells (`trampoline.mojo`, `waker.mojo`)**:
  - `run_or_defer` bounds inline completion recursion to `INLINE_DEPTH_LIMIT = 16`, spilling deeper chains to `worker.push_lifo(op)`. On `WorkerHandle.standalone()` (`BL-22`), `@inline(.never) _defer_standalone_drain` drains overflow chains through a stack-allocated `IntrusiveOpQueue` with `0` heap allocs and `0` fast-path overhead (`1000/1000` completions instead of dropping past depth 16).
  - `DoorbellHandle` (`Send, Sync`) and `ShardWaker` (`Send, Sync`) pair `VyukovMpscQueue.push` with a Dekker `fence(sequential)` + `compare_exchange` wakeup gate.

### 3.2 Linear Tokens, Origin-Tracked Spans & Dynamic `SEND_ZC` `CQE_F_NOTIF` (`perno/core/linear.mojo`)

- **`InFlightOp[buf_origin, P: AsyncCancelSink]` (`not Movable, not Deinitable`) & `ScopedInFlightOp` (`InFlightScope`)**:
  - Compiler enforces consumption via `await_complete(deinit self, mut proactor, mut worker)` or `cancel_and_drain(deinit self, mut proactor, mut worker)` (including across `raise` boundaries).
  - Owning linear `ScopedInFlightOp` (constructed in place via `out scoped` by `@staticmethod InFlightOp.scope(buf_ptr, buf_len, fd, ref proactor, ref worker, op_kind=OpKind.RECV)` since `InFlightOp` is `not Movable`) tracks borrowed proactor/worker/buffer origins with `__accesses(none ...)` contracts and provides a single `def __exit__(deinit self)` that works across `raises IoError`, `raises Error`, and normal exits.
  - Tracks `_pinned_hdr` set at `header_ptr()` so `deinit self` consumption always operates on the exact submitted header address.
  - **Dynamic `WAIT_NOTIF`, Multishot `CQE_F_MORE` & Pre-Submit Unwind Safety (`R2-EDGE-12`, `R2-EDGE-13`)**: `InFlightOp` and `OwnedInFlightOp` initialize `state = OpStateCode.INIT` so unwinding after `header_ptr()` before `submit_*()` returns `None` immediately with zero spurious cancel and zero hang (`R2-EDGE-13`). `_inflight_complete_cb` transitions `OpKind.SEND_ZC` `SUBMITTED -> WAIT_NOTIF` on `IORING_CQE_F_MORE` (preserving primary `res` until `IORING_CQE_F_NOTIF`) and keeps multishot ops in `SUBMITTED`/`CANCEL_PENDING` while `IORING_CQE_F_MORE` is set; `OwnedInFlightOp.cancel_to_quarantine` / `is_done` / `_pump_until_done` likewise guard against `F_MORE` so slabs are never freed while kernel multishot SQEs remain live (`R2-EDGE-12`).
  - `cancel_and_drain` enforces `INIT`/`DONE` early-exit guards so unsubmitted or completed operations never issue a spurious `ASYNC_CANCEL`.
- **`OwnedInFlightOp`, `BufLease` & Owning `BufLeaseScope`**:
  - `OwnedInFlightOp` references a slab-allocated `IntrusiveOpHeader`; `cancel_to_quarantine()` transfers only the 8 B slab pointer + `CleanupFn` into `CancelQuarantine` without moving `IntrusiveOpHeader`.
  - `BufLease` (`Movable, not Deinitable`) returns origin-tracked `Span[UInt8, origin_of(self)]` from `as_span(ref self)` (making use-after-release a compile-time error at 0B / 0ns cost), marks move/scope methods `@inline(.always)` (`BL-30`), and releases via `release[P: BufferRecycler](deinit self, mut proactor)`. All 5 `not Deinitable else "..."` messages on `InFlightOp`, `ScopedInFlightOp`, `OwnedInFlightOp`, `BufLease`, and `BufLeaseScope` include concrete fix idioms (`BL-39`).
  - Owning linear `BufLeaseScope` (40 B, `not Deinitable`) tracks the recycler origin with `__accesses(none ...)` and provides a single `def __exit__(deinit self)` releasing the lease cleanly across `raises IoError`, `raises Error`, and normal returns.

### 3.3 64 KiB-Aligned Slab, Arena & 4-Level Timing Wheel (`perno/mem/`)

- **`HugeArena` & `CancelQuarantine` (`perno/mem/arena.mojo`)**:
  - Maps 2 MiB-aligned virtual chunks (over-alloc + head/tail `munmap` trim on 16 KiB-page macOS; `MADV_HUGEPAGE` on Linux) using `std.math.align_up` (`BL-43`) and carves strictly 64 KiB-aligned segments; `alloc_aligned_chunk` validates `size > 0` and power-of-two `align > 0` returning `None` on invalid inputs (`BL-21`).
  - `CancelQuarantine` tracks slab-allocated `IntrusiveOpHeader` pointers until `state == DONE` **and** `(flags & IORING_CQE_F_MORE) == 0` (preventing premature reaping of `SEND_ZC` / multishot headers while kernel notifications are still pending) and reaps them via `CleanupFn` with zero dependency on `core/linear.mojo`.
- **Hybrid `SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS]` (`perno/mem/slab.mojo`, `BL-24`, `BL-33`, `BL-37`, `R2-PERF-09`)**:
  - 7 power-of-two size classes (`64..4096` B) in 64 KiB-aligned segments with an ABI-locked 128 B `@align(128)` `SegmentHeader` at offset 0 (`ptr & ~UInt(65535)`).
  - Uses a 2-hop per-class `_hot_free[cls]` fast path with `free_class(cls, ptr)` / `free_typed[T](ptr)` (**`1.76 ns/op` on Burst64**) paired with a hybrid untyped `free(ptr)` (**`2.72 ns/op` single LIFO**) pushing to `seg[].local_free` with O(1) batch refill into `_hot_free[cls]`. Remote frees (`owner_shard_id != current_shard_id`) overlay `VyukovMpscNode` at offset 0 of the freed `>= 64 B` block and push onto the owner's `VyukovMpscQueue` via `free_remote_raw(ptr)` (`BL-24`) for batch reclamation via `reclaim_remote_frees()`.
  - **Hybrid Stats Gating**: `comptime DEFAULT_SLAB_STATS: Bool = get_defined_bool["PERNO_SLAB_STATS", False]()` (with backwards-compatible `comptime ENABLE_SLAB_STATS: Bool = DEFAULT_SLAB_STATS`), `struct SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS](Defaultable, Deinitable, not Movable)`, and `comptime StatsSlabAllocator = SlabAllocator[STATS=True]` (re-exported from `perno.mem` and `perno`). Internal accounting (`seg[].free_count`, `_local_allocs`, `_local_frees`) is gated by `comptime if Self.STATS:` so `SlabAllocator[False]` emits **zero** stat-tracking instructions in `-O3` ARM64 ASM (`alloc_class` 6 vs 13 insns; `free_class` & `free` 10 vs 16 insns) while `StatsSlabAllocator` / `SlabAllocator[STATS=True]` maintains exact `0..capacity` accounting even without `-D PERNO_SLAB_STATS=1` and across precompiled `.mojoc`. `CoreShard` embeds `var slab: SlabAllocator[]` (Mojo 1.3 concrete default-parameter binding) with zero viral type parameters on `CoreShard`/`Runtime`/`FiberExecutor`/`ProactorIo`, while still honoring global `-D PERNO_SLAB_STATS=1`.
- **`TimingWheel` (`perno/mem/wheel.mojo`, `BL-19`, `BL-37`, `R2-PERF-08`, `R2-EDGE-11`, `R2-EDGE-17`)**:
  - 4 levels × 64 slots (`TICK_SHIFT = 18` = `262,144 ns`/tick, covering `64^4` ticks ≈ 73 minutes in O(1)) plus an overflow list, with 2-cycle parallel branchless level selection (`R2-PERF-08`) and `@inline(.never)` cold paths (`_cancel_reinsert`, `_cancel_special`) — cutting realistic mixed L0–L3 (`RandL0-3`) insert+cancel latency **`2.30×` (`11.60 ns → 5.05 ns/op`)** while holding monotonic L0+L1 sweep at `5.02 ns/op`.
  - Uses `UInt128` saturating deadline math clamped to `MAX_WHEEL_TICK`, safely drains and splices `_firing_head` across re-entrant `advance()` calls without losing sibling timers or leaking `_active_count` (`R2-EDGE-11`), checks `_firing_head` in `next_deadline_ns()` (`R2-EDGE-17`), jumps empty revolutions in O(1) via higher-level bitmaps (`13 ms → 0 ms`), and keeps `current_tick = target_tick`.

### 3.4 `Proactor` Trait, `DefaultProactor` & `SimProactor` DST (`perno/proactor/`)

- **`trait Proactor(AsyncCancelSink, BufferRecycler)` (`perno/proactor/traits.mojo`, `BL-41`, `BL-42`, `BL-43`)**:
  - Renamed from `trait.mojo` → `traits.mojo` (eliminating all backtick `` `trait` `` imports repo-wide) and re-exported in `perno/proactor/__init__.mojo` alongside cross-platform `comptime DefaultProactor` (`KqueueProactor` on macOS, `WindowsIocpProactor` on Windows, `IoUringProactor` on Linux; `BL-29`).
  - `RingProfile` conforms to `EnumLike` + reflection `Equatable` with exhaustive `match`; read-only buffers use `ImmPointer[UInt8, ImmUntrackedOrigin]` (`BL-41`).
  - All `submit_*` methods accept `mut worker: WorkerHandle` for zero-syscall inline completion via `run_or_defer`.
- **`SimProactor` (`perno/proactor/sim.mojo`, `R3-UX-04`)**:
  - Deterministic Simulation Testing (DST) engine seeded by `Xoshiro256**` with `ProactorConfig(seed=..., sim_faults=SimFaultConfig(...))`, virtual monotonic clock (`virtual_now_ns`), parked `submit_recv`/`submit_recv_buffered`/`submit_accept_multi` waiters (woken on peer `submit_send`, `push_rx_bytes`, `submit_close`/`close_fd`, or `enqueue_incoming_conn`, and cleanly cancelable via `submit_cancel`), deterministic virtual TCP port & connect tables (`virtual_tcp_bind`/`virtual_tcp_local_port`/`virtual_tcp_connect`), and in-memory virtual FS (`virtual_file_open`).
  - `CoreShard` and `FiberExecutor` integrate `SimProactor.virtual_now_ns` via `@inline(.always)` `comptime if Self.P == SimProactor:` (emitting `0` extra instructions on `DefaultProactor`, `10 vs 10` insns at `-O3`), while `ProactorIo` / `FiberIo` monomorphize `io_tcp_bind`/`io_tcp_connect`/`io_file_open` for `SimProactor` — allowing ONE unmodified generic `def run_protocol[I: Io](mut io: I, ...)` to run both live on `DefaultProactor` and across 50 fault-injected `SimProactor` seeds (**250 simulated seconds under 60% short-I/O & 30% reorder in `3.5 ms` real wall time**, `0` leaks).
  - Supports configurable fault injection (`short_io_pct`, `reorder_pct`, `enobufs_pct`, `delayed_notif_pct`, `cancel_race_pct`, `buf_inc_pct`) and tracks `allocated_slabs`, `freed_slabs`, `active_leases[bid]`, and `kernel_done[bid]` for leak-free verification.

---

## 4. Phase 2: `ReadinessAdapter`, `KqueueProactor` & Pure Layer-0 Pipelined Benchmark (Wave 3 / M2)

### 4.1 Shared `ReadinessAdapter`, `FdTable` & Opportunistic Inline Fast-Path (`perno/proactor/readiness.mojo`)

- **O(1) Direct-Indexed `FdTable`, Negative-FD Guard & Exact 128B Cache-Line `FdSlot` (`BL-04`, `BL-20`, `BL-28`, `R2-EDGE-01`, `R2-EDGE-09`, `R2-EDGE-10`)**:
  - `FdTable` pre-allocates compact **128 B** `FdSlot` entries (`comptime assert size_of[FdSlot]() == 128` enforced: 8 `Bool` flags + `gen: UInt32` + `read_avail_hint: Int32` = `16 B` header + `2×32 B` `PendingIo` + `2×24 B` `List[PendingIo]`, 1 Apple Silicon cache line, `lsl #7` indexing, `168 B/conn` idle footprint, `0` hash lookups and `0` steady-state allocations). Every `ReadinessAdapter.submit_*` entry point guards `if fd < 0:` and completes cleanly with `IoError.BADF.code` before indexing `_slots`.
  - Each `FdSlot` stores `read_ready`, `write_ready`, `read_armed`, `write_armed`, `connect_pending`, `peer_eof` (`R2-EDGE-01`: propagated from `EV_EOF` in `KqueueProactor` and `EPOLLRDHUP | EPOLLHUP` in `EpollProactor` so draining trailing unread bytes preserves `read_ready = True` and subsequent unbuffered/buffered `recv` returns `0` EOF without hanging), monotonic `gen: UInt32` (`R2-EDGE-10`: bumped unconditionally on `FdTable.reset_fd` and packed in upper 32 bits of `kevent64_s.udata` / `epoll_event.data` to drop stale same-batch events on closed & immediately-reused FDs), `read_avail_hint: Int32` (populated from XNU `kevent64` `ev.data`, clamped to `Int32.max`, to skip speculative `EAGAIN` `recv()` on exact-size pipelined reads), and inline `PendingIo` waiter slots (with `extra_*_waiters` fallback only for multiple concurrent operations on the same fd+direction).
  - Canceling a pending `CONNECT` via `FdSlot.cancel_op` clears `connect_pending = False` and drains all queued `write_waiters` with `IoError.CANCELED` (`-89`, preventing silent data loss when `SEND` was queued behind `CONNECT`, `R2-EDGE-09`). When a non-blocking `connect` fails (`SO_ERROR != 0`, e.g., `ECONNREFUSED`), `on_fd_event` drains all queued `write_waiters` and `read_waiters` with the error code (`BL-20`). `submit_cancel` guards `INIT`/`DONE` states (`BL-25`), and `file_mpsc` atomic polling is skipped completely when `BlockingFilePool` has not been started (`BL-28`).
- **Opportunistic Inline Non-Blocking Fast-Path (`0` Readiness Round-Trips)**:
  - Stream sockets initialize with `write_ready = True` and `read_ready = True` (`read_armed = False`, `write_armed = False`).
  - `submit_send` attempts non-blocking `send()` (`SO_NOSIGPIPE` on macOS, `MSG_NOSIGNAL` on Linux) immediately when `write_ready` is set and dispatches via `Trampoline.run_or_defer(worker, op, n, 0)`. OS write readiness (`EVFILT_WRITE` / `EPOLLOUT`) is armed lazily **only** when `send()` hits `EAGAIN` (`ReadinessArmMask.ARM_WRITE`).
  - `submit_recv` / `submit_recv_buffered` / `submit_accept_multi` attempt inline non-blocking I/O whenever `read_ready` is set, clearing `read_ready` when a stream read drains below buffer length (`0 < n < len`) or hits `EAGAIN`, and arming `EVFILT_READ` / `EPOLLIN` once per socket (`read_armed = True`). On `accept()`, `read_ready` stays `True` until `EAGAIN` so queued backlog connections are never missed under edge-triggered `EV_CLEAR` / `EPOLLET`.
  - When `on_fd_event()` dispatches completions via `run_or_defer`, it re-fetches `fd_table.get_slot(fd)` across each callback because user callbacks may open/accept new fds (resizing `FdTable`) or close the fd.
- **Core-Local `BufLease` Pool Emulation**:
  - `ReadinessAdapter` pre-allocates a `256 × 4096 B` (`1 MiB`) buffer slab once at construction with an O(1) free-index stack and `active_leases[bid]` refcounts, issuing linear `not Deinitable` `BufLease` tokens on `submit_recv_buffered` and recycling via `recycle_buf()`.

### 4.2 Bounded `BlockingFilePool` (`QOS_CLASS_USER_INITIATED`)

- Bounded 4–8 thread POSIX worker pool (default 4, clamped `[4, 8]`, lazily started on first file submission so pure-network shards pay zero thread overhead).
- Worker threads steer to `QOS_CLASS_USER_INITIATED` (`0x19`) on macOS (`LD-4`), drain `_FileJob` items via `pread`, `pwrite`, `fsync`, or `fcntl(fd, F_FULLFSYNC)` (when `full_sync=True`), write `res` into `IntrusiveOpHeader`, and enqueue completions back to the owning shard via `ShardWaker.wake_header(op)` (`VyukovMpscQueue.push` using the offset-0 `IntrusiveOpHeader` / `VyukovMpscNode` ABI overlay + `DoorbellHandle.ring_if_parked()`).
- Shared queue storage (`_BlockingPoolShared`) is heap-pinned for the pool's lifetime and joined/destroyed before `dealloc` in `__deinit__`, avoiding Mojo ASAP stack reclamation across `pthread_create`.

### 4.3 `KqueueProactor` (`perno/proactor/macos_kqueue.mojo`)

- Implements `Proactor(AsyncCancelSink, BufferRecycler)` with `not Movable` and `comptime Fd = Int32`.
- Guards all Darwin `kqueue` / `kevent64` / `signal(SIGPIPE, SIG_IGN)` calls behind `comptime if CompilationTarget.is_macos():` so cross-compilation to `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, and `x86_64-pc-windows-msvc` succeeds cleanly.
- Uses naturally-aligned `kevent64_s` (48 B, align 8), persistent edge-triggered `EV_ADD | EV_CLEAR`, and combines `changelist[256]` + `eventlist[256]` into a **single** `kevent64()` call in `harvest_completions()` (`KEVENT_FLAG_IMMEDIATE`) and `poll_and_wait()`, iterating harvested events by zero-copy `ref ev = self._eventlist[i]` (`BL-28`).
- Registers an `EVFILT_USER` (`ident = 1`, `NOTE_TRIGGER`) doorbell for zero-pipe cross-thread wakes from `CoreShard` `DoorbellHandle` and `BlockingFilePool`, gating the Dekker `fence[sequential]` strictly on `_using_local_park and _doorbell_bound` (`BL-28`). `submit_close` purges any stale queued `ident == fd` entries from `_changelist` before closing (`BL-36`), preventing stale `EV_ADD` leaks across FD reuse.
- Exposes telemetry counters (`kqueue_write_arm_count`, `kqueue_read_arm_count`, `kqueue_syscalls`, `inline_write_completions`, `inline_read_completions`, `inline_accept_completions`, `doorbell_wake_events`), syncing `inline_write_completions` only on `submit_send` and marking `submit_{recv,recv_buffered,send}` `@inline(.always)` (`BL-28`).

### 4.4 Phase 2 Pure Layer-0 Pipelined Benchmark Results (`pixi run bench-l0`)

Measured sequentially on an idle Apple Silicon M1 (`arm64-apple-darwin27.2.0`) with `mojo build -O3` and `DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` using pure Layer-0 P2300 Senders/Receivers (`LetValue`, `Then`, `RecvBufferedSender`, `SendBytesSender`, `IntrusiveOpHeader`, origin-tracked `BufLease.as_span()`, `WorkerHandle` — **zero fibers**). All TCP workloads run with **separate server and client threads + separate `KqueueProactor` instances** (verified with `128 B` gen-tagged `FdSlot` & `peer_eof` propagation), reporting full-batch latency distinctly from amortized per-request time:

| Workload | `p50` / `batch_p50` | `p99` / `batch_p99` | Amortized `per_req` | Throughput (QPS) | `write_arms` | `alloc_spy` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TCP 2T `127.0.0.1` HTTP/1.1 (`P=16`, 1c)** | **`20.63 µs`** *(batch)* | `30.54 µs` *(batch)* | `1.289 µs/req` | **772,545 req/s** | **`0`** | **`0`** |
| **TCP 2T `127.0.0.1` RESP (`P=16`, 1c)** | **`17.79 µs`** *(batch)* | `26.92 µs` *(batch)* | `1.111 µs/req` | **932,061 req/s** | **`0`** | **`0`** |
| **TCP 2T `127.0.0.1` HTTP/1.1 RTT (`P=1`)** | `16.67 µs` *(XNU `netisr` floor)* | — | `16.67 µs/req` | 57,963 req/s | **`0`** | **`0`** |
| **TCP 2T `127.0.0.1` RESP RTT (`P=1`)** | `18.00 µs` *(XNU `netisr` floor)* | — | `18.00 µs/req` | 55,796 req/s | **`0`** | **`0`** |
| **`AF_UNIX` 1T Loopback HTTP/1.1 (`P=1`)** | **`2.33 µs`** | — | `2.33 µs/req` | **340,847 req/s** | **`0`** | **`0`** |
| **`AF_UNIX` 1T Loopback RESP (`P=1`)** | **`2.17 µs`** | — | `2.17 µs/req` | **459,105 req/s** | **`0`** | **`0`** |

*Note on XNU `127.0.0.1` TCP loopback*: On Darwin, `127.0.0.1` TCP routes through the asynchronous `netisr` loopback thread (`~17–18 µs` 2-thread 1-in-flight RTT), whereas 2-thread pipelining (`P=16`) sustains `773K–932K req/s` (`17.8–20.6 µs` batch p50) and `AF_UNIX` 1T `kqueue` round-trips run in `2.17–2.33 µs` median (`341K–459K req/s`) — all with **`0` heap allocations** across both server and client threads and **`0` `kevent64` write-arm syscalls**.

---

## 5. Phase 3: Linux `IoUringProactor`, Opt-in `EpollProactor`, and `WindowsIocpProactor`

### 5.1 `IoUringProactor` 4-Tier Probe Ladder (Linux 5.15–6.15+) (`perno/proactor/linux_uring.mojo`)

- **Strict 5.15 Kernel Floor & Loud Fallback Policy (`LD-3`)**:
  - `build_uring_probe_plan(version, config, ring_profile)` enforces `LinuxKernelVersion >= 5.15`, raising `IoError.NOT_SUPPORTED` on older kernels.
  - `handle_uring_init_failure` refuses silent fallback to `epoll`: `-EPERM` / `-ENOSYS` / `-EOPNOTSUPP` raises `IoError.EPOLL_FALLBACK_REQUIRED` with `format_uring_fallback_diagnostic(err)` unless explicitly opted in via `ProactorConfig.allow_epoll_fallback = True` or `PERNO_ALLOW_EPOLL_FALLBACK=1`.
- **4-Tier Feature Ladder (`UringTier`)**:
  - `TIER3_5_15` (`5.15+`): `IORING_SETUP_CLAMP`, `IORING_FEAT_SINGLE_MMAP | IORING_FEAT_NODROP | IORING_FEAT_EXT_ARG`, registered fixed buffers/files, legacy `PROVIDE_BUFFERS`, and `IORING_OP_ASYNC_CANCEL`.
  - `TIER2_6_1` (`6.1+`): adds `IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN | IORING_SETUP_TASKRUN_FLAG | IORING_SETUP_SUBMIT_ALL | IORING_SETUP_DEFER_TASKRUN` (disabled when `UringRingProfile.SqPoll` is enabled), registered ring FDs (`IORING_REGISTER_RING_FDS` + `IORING_ENTER_REGISTERED_RING`), `IORING_REGISTER_PBUF_RING`, multishot `accept`/`recv`, `IORING_OP_MSG_RING`, and `IORING_OP_SEND_ZC`.
  - `TIER1_6_6` (`6.6+`): adds `IORING_SETUP_NO_SQARRAY` and sparse fixed-file tables.
  - `TIER0_6_12` (`6.12+` / `6.15+`): adds incremental buffer ring consumption (`IOU_PBUF_RING_INC` / `IORING_CQE_F_BUF_MORE`), `IORING_FEAT_RECVSEND_BUNDLE`, `IORING_REGISTER_NAPI`, and `IORING_REGISTER_ZCRX_IFQ` probes.
- **O(1) Fixed-File Lookup, 16 B AoS `UringBufRingState`, Inlined SQE/CQE Hot Paths & Completion Safety (`BL-01`, `BL-02`, `R2-PERF-01`, `R2-PERF-02`, `R2-EDGE-08`, `R2-EDGE-16`)**:
  - `lookup_fixed_slot` uses an O(1) direct-indexed `_fd_to_fixed_slot` reverse table + `_fixed_active_count == 0` fast exit (**`2,359 ns → 0.335 ns` empty / `0.598 ns` active**, **`3,942×–7,043×`** speedup per SQE, `R2-PERF-01`).
  - `UringBufRingState` packs per-buffer metadata into a single 16 B AoS `_BufSlotMeta` struct indexed via `& _ring_mask` (`0` `idiv`, `0` `_debug_assert_fail`, **`4.19–5.57 ns → 1.297 ns`**, `3.2×–4.3×` faster on ARM64 and even larger on x86_64), while `_acquire_sqe` (cached SQ head + `@inline(.never)` `_acquire_sqe_flush_slow`) and `process_cqe` are marked `@inline(.always)` and verified inlined in `x86_64-unknown-linux-gnu -O3` ASM (`R2-PERF-02`).
  - `UringBufRingState` preserves exact per-CQE incremental slice offsets across batched CQEs (both FIFO and out-of-order) via a 1024-entry `_cqe_slice_offsets` ring tagged in unused CQE flags bits `[5..15]` and clamps lease length to `buf_size - slice_off` (eliminating cross-buffer OOB bleeds, `R2-EDGE-08`), clears `kernel_done = False` in `on_cqe_buffer_empty` whenever `IORING_CQE_F_BUF_MORE` is set, and guards `recycle_buf` against `active_leases == 0` (`R2-EDGE-16`).
  - `IoUringProactor.process_cqe` tracks `SEND_ZC` dual completions via `OpStateCode.WAIT_NOTIF`: saves the primary byte count `res` on `CQE_F_MORE`, keeps payload buffers pinned without firing the completion callback or decrementing `_inflight_ops`, and dispatches the single completion + single `_inflight_ops` decrement only when `IORING_CQE_F_NOTIF` arrives. `submit_cancel` guards against clobbering `OpStateCode.DONE`/`IDLE` and tags synthetic `ASYNC_CANCEL` SQEs with `CANCEL_TAG_BIT` (`bit 0 = 1`).

### 5.2 Opt-In `EpollProactor` & `WindowsIocpProactor`

- **`EpollProactor` (`perno/proactor/linux_epoll.mojo`, `BL-28`, `BL-36`, `BL-42`)**: Explicit opt-in `Proactor` gated by `LD-3` (`should_allow_epoll_fallback`), reusing `ReadinessAdapter` (`FdTable`, `EPOLLET`, lazy `EPOLLOUT`, `eventfd` doorbell, `BufLease` pool, `BlockingFilePool`) so high-level Senders/Schedulers stay backend-agnostic. Mirrors `BL-28` micro-opts (`ref ev`, gated park fence, `@inline(.always)` submits), uses `LinuxProactorKind` `EnumLike` + `match` (`BL-42`), and guards `desired == prev` before incrementing arm telemetry counters (`BL-36`).
- **`WindowsIocpProactor` (`perno/proactor/windows_iocp.mojo`, `BL-25`, `BL-41`)**: `OVERLAPPED` offset-0 layout wrapper around `CreateIoCompletionPort`, batched `GetQueuedCompletionStatusEx` (`64` entries), `CancelIoEx` (with `DONE`/`INIT` state guard and `slot[].target_op == target_op` verification before canceling, `BL-25`), `PostQueuedCompletionStatus` doorbell (`IOCP_DOORBELL_KEY`), and `BufLease` pool. `UringTier` and `UringRingProfile` in `linux_uring.mojo` likewise conform to `EnumLike` + reflection `Equatable` (`BL-42`).

### 5.3 Mojo 1.3 `-O2`/`-O3` & ASAP Lifetime Invariants

- **In-Place `not Movable` `mut self` Pinning (`_pin`)**: Under Mojo 1.3 `-O2`/`-O3`, SROA/pass-by-value optimization can split or relocate fields when `Pointer(to=self.header)` is taken without first escaping `Pointer(to=self)` or when `TrivialRegisterPassable` locals (e.g. `WorkerHandle`) are passed `mut` across loop branches (`llvm.lifetime.end` reuse). Both `CoreShard` (`_wh` + `_ensure_pinned()`), `ScheduleOnOp`, `OneshotChannel`, and test intrusive nodes escape `Pointer(to=self)` to a `_pin` field before publishing interior `MutUntrackedOrigin` pointers.

---

## 6. Phase 4: Multi-Core Asymmetric Hybrid Scheduler & Heartbeat Compute

### 6.1 Sharded Channels (`perno/sync/channels.mojo`)

- **`CoreSpscChannel[T, CAP]`**: Zero-allocation wrapper over `RigtorpSpsc[T, CAP]` with optional `ShardWaker` / `DoorbellHandle` wakes on empty-to-non-empty transitions.
- **`OneshotSender[T]` / `OneshotReceiver[T]` / `OneshotChannel[T]` (`not Movable`, `BL-03`)**: Lock-free `Atomic[UInt8]` state machine (`ONESHOT_INIT -> ONESHOT_WAITER_PARKED -> ONESHOT_NOTIFYING -> ONESHOT_VALUE_READY | ONESHOT_CLOSED`). `send()`, `close()`, and `__deinit__()` CAS `WAITER_PARKED -> ONESHOT_NOTIFYING` before invoking `_notify_oneshot_waiter()` and publish ready/closed only after touching `WaitNode`/`IntrusiveOpHeader` finishes; receiver/opstate spins via `_load_oneshot_settled_state()`, eliminating cross-thread `WaitNode` UAF races (`0 / 210,000` hits at `-O2`). `OneshotChannel` enables stack-pinned zero-heap-alloc usage via `split()`; `oneshot_channel()` allocates a refcounted `OneshotSlot`.
- **`CoreMpscChannel[T]` (`BL-24`)**: Intrusive `VyukovMpscQueue` channel with `STATS: Bool`-generic `send_slab[STATS](mut slab: SlabAllocator[STATS], ...)` and `try_recv_slab[STATS](mut slab: SlabAllocator[STATS])` allocating `_MpscEnvelope[T]` from core-local `SlabAllocator[STATS]` (`from_slab=True`) with heap fallback, reclaiming slab envelopes via `SlabAllocator.free_remote_raw` on both `try_recv()` and `__deinit__()` (spinning cleanly with `cpu_relax()` on `.retry_later()`).

### 6.2 `CoreShard[P: Proactor]` 9-Step Reactor Loop (`perno/sched/worker.mojo`, `BL-42`, `BL-43`)

- Uses `ParkState(EnumLike, Equatable, TrivialRegisterPassable)` with exhaustive `match`, `comptime match Self.P:` dispatch, `guard case .some(ref db) = self._doorbell else:`, and contextual `.acquire`/`.release`/`.relaxed`/`.sequential` atomic orderings.

- **`@align(128)` Shard State & Balanced Idle Accounting**:
  - **Step A**: `proactor.harvest_completions(256, self._wh)`.
  - **Step B**: Drain 1-slot LIFO `runnext` (bounded by `LIFO_STREAK_CAP = 32`), `!Send` `fifo_queue`, and stealable `send_queue` (protected by `Atomic[UInt64]` `_send_lock` + atomic `_send_count` mirror to avoid unsynchronized reads of `IntrusiveOpQueue._len`) up to `COOP_BUDGET = 64`.
  - **Step C**: Drain incoming N×N `RigtorpSpsc` mesh in batches of up to `COOP_BUDGET` items per ring via `try_pop_batch` (`BL-13`) driven by `@align(128) non_empty_senders: Atomic[UInt64]` (`ctz64` scan; `compare_exchange[acquire_release, acquire]` clears bit `src` **before** draining ring `src`), drain `VyukovMpscQueue` inbox (`RetryLater`-safe), and invoke optional `TickPollHook`.
  - **Step D**: Refresh `CalibratedClock.now_ns()`, advance `TimingWheel`, and reap `CancelQuarantine`.
  - **Step E**: `SlabAllocator.reclaim_remote_frees()`.
  - **Step F**: Flush SQEs if `should_flush_sq()`, record stall watchdog exceedances, and `continue` if runnable work remains.
  - **Steps G–I**: Balanced `global_idle_workers` registration (`idle_registered`); randomized bounded stealing (`_try_steal_from_peers`, NUMA-local siblings first, checking both `ComputeCtx` steal slots and `send_queue`); adaptive `cpu_relax()` micro-spin; and Dekker park protocol (`PARK_PARKED` release store -> `fence(sequential)` -> re-check `non_empty_senders`, `mpsc_inbox.has_pending_nonblocking()`, local queues, `tick_poll_hook`, `stop_flag`) before `proactor.poll_and_wait(wheel.next_deadline_ns(now_ns), self._wh)`.

### 6.3 Zero-TLS Heartbeat & Oldest-First Deque Compute (`perno/sched/heartbeat.mojo`, `BL-14`, `BL-15`)

- **128B-Padded Oldest-First Per-Worker Deque (`ComputeWorkerSlot`)**: `@align(128)` 32-slot deque (`verify_heartbeat_abi()` asserts `align == 128` and `size % 128 == 0`) embedded per `CoreShard` — owner pushes/pops LIFO at `q_tail` while idle peers steal oldest-first (FIFO) at `q_head` with zero false sharing.
- **Bounded-Depth + Demand-Driven Promotion & Work-Conserving Wait**: Zero ambient TLS (`LD-5`). `ComputeCtx` publishes top-of-tree splits at `depth < 8` (`COMPUTE_PUBLISH_DEPTH`) or whenever `idle_workers > 0` / `heartbeat != 0`, leaving deep leaves on a 0B frameless unpromoted fast path (`0.96–1.59 ns` raw). While awaiting a stolen right branch, the owner runs `try_steal_any(adjust_idle=False)` (work-conserving wait) instead of spinning idly.
- **Frameless & Compiler-Hang-Free Recursion (`BL-15`)**: Provides non-raising `join_pure` (0B frameless unpromoted fast path), runtime-recursive `join_recurse` / `join_recurse_raises` (passing a runtime `thin` function pointer that breaks Mojo's parametric closure elaboration cycle while constant-propagating to direct `bl` / 0 `blr` at `-O2`+), `parallel_for_pure`, `parallel_reduce`, and `split_disjoint_mut`.
- **`QOS_CLASS_USER_INITIATED` `HeartbeatMonitor`**: Elevated from `QOS_CLASS_UTILITY` (which suffered `662–730 µs` macOS XNU timer coalescing) to `QOS_CLASS_USER_INITIATED` (`~195 µs` actual interval on a `150 µs` target), signaling shard heartbeats only when `global_idle_workers > 0`.
- **Raise-Unwind Drain Invariant**: If `left` raises while `right` was stolen (on either the 32-slot deque or legacy 1-slot path), `join` / `join_recurse_raises` spins until `frame.done.load[acquire]() == 1` before unwinding, keeping `frame`, result boxes, and closures pinned (`_pin_keep_alive`).

### 6.4 Asymmetric Hybrid `Runtime[P: Proactor]` & `ScheduleOn` (`perno/sched/ops.mojo`, `perno/sched/runtime.mojo`, `BL-09`, `BL-31`)

- **`OwnedPointer` Heap Pinning & Interior-Origin `shard_ref` (`BL-09`)**: All 6 heap-pinned `Runtime` state fields (`_global_idle`, `_stop_flag`, `_shards`, `_spsc_mesh`, `_e_states`, `_hb_monitor`) are managed via `OwnedPointer[T](init_with=...)` with zero manual `alloc().unsafe_leak()` teardown; `shard_ref(idx)` returns an interior-origin-tracked `ref[Self._ShardOrigin[origin_of(self._shards)]] CoreShard[Self.P]` preventing ASAP use-after-free when indexing shards.
- **Zero-Alloc High-Level Entry Points & Adaptive Wait (`BL-31`, `R2-PERF-03`, `R2-EDGE-15`)**: `Runtime[P]` exposes stack-pinned, zero-hot-path-allocation `compute[R, F]`, `parallel_for`, `parallel_for_chunks`, `parallel_reduce`, `block_on[S]` (2-phase atomic `fetch_add` handshake when started, direct `shard.block_on` when unstarted), and `run_fiber[R, F]` (supporting `raises IoError`, `raises Error`, and non-raising closures returning any `R: Movable & Deinitable`). `_rt_wait_done` and `_wait_compute_done` use a `50 µs` `CalibratedClock.now_raw()`-paced spin before `sleep(20 µs)` fallback (with sibling doorbell wakes deferred to `~4 µs` so sub-microsecond tasks pay zero sibling syscall overhead while parallel work still wakes parked siblings cleanly), cutting `Runtime.compute()` short-task RTT **`25×–46×` (`38.32–39.04 µs → 0.824–1.563 µs`, `allocs=0`)** (`R2-PERF-03`).
- **`ScheduleOn` & Non-Reentrant `block_on`**: `ScheduleOn` transfers execution across shards via SPSC mesh (when `worker.shard_id == src`) or `ShardWaker` + `DoorbellHandle`. Both `CoreShard.block_on` and standalone `ops.block_on` reject reentrant nesting when `in_block_on` is already `True`, and terminal receivers enforce `comptime assert` + `rebind_var` Error/Value type safety (`R2-EDGE-03`).
- **Asymmetric P-Core / E-Core Topology (`LD-4`)**:
  - `RuntimeConfig` defaults to `detect_p_core_count()` P-core reactor shards pinned to `QOS_CLASS_USER_INITIATED` (or `QOS_CLASS_USER_INTERACTIVE` with `minimal_spin=True`) on macOS and `sched_setaffinity` on Linux, wired with an `N × N` `RigtorpSpsc` mesh, peer `compute_slot_ptr()` links, and `HeartbeatMonitor`.
  - Opt-in `enable_ecore_offload` spawns dedicated `QOS_CLASS_UTILITY` E-core offload workers (`_ECoreWorkerState` with `VyukovMpscQueue` inboxes) via `submit_ecore_offload`.
  - Graceful `shutdown()` dispatches registered `StopSource` quiescing onto Shard 0's own OS thread via stack-pinned `_RtShutdownStopTask` (`submit_local_task(0, ...)` + `_rt_wait_done`) whenever the runtime is started (`R2-EDGE-15`, preventing cross-thread `WorkerHandle` data races), then sets `stop_flag`, rings all shard doorbells, drains local/incoming/peer tasks, joins P-core and E-core threads, stops `HeartbeatMonitor`, and sweeps `quarantine`/`slab` remote frees.

---

## 7. Phase 5: Stackful Fibers & Monomorphized Layer 5 `Io`

### 7.1 Stackful Fiber Context Switching (`perno/fiber/context.mojo`, `perno/fiber/asm/*.s`, `BL-16`, `R2-PERF-04`, `R2-PERF-07`)

- **Dual-Path Context Switch & Zero-RAS-Drift Direct Entry/Restore (`LD-2`, `BL-16`, `R2-PERF-04`, `R2-PERF-07`)**:
  - **Default Path (`PERNO_FIBER_USE_ASM_ORACLE == False`)**: Pure-Mojo `@inline(.never)` `_switch_context_impl` using `__mlir_op.pop.inline_asm`. At `-O1`+ without ASan, BOTH **ARM64** (saving/restoring `x29`/`x30` directly + naked `ret`, **`7.615 ns/switch`** on M1 P-core, beating C++20 `8.07–8.10 ns` & Zig `7.96–7.97 ns`) and **Linux x86_64** (`R2-PERF-07`: zero-prologue naked `pushq 56(%rsi); retq`, `0` `pushq/popq %rax`, `0` `jmpq *%rax`, 100% RSB-friendly, plus 2-instruction `_mojo_fiber_trampoline`: `movq %r13, %rdi; jmpq *%r12`) emit zero compiler prologue/epilogue. Falls back cleanly to frame-safe `_inline_asm_aligned` at `-O0` or under ASan.
  - **Zero-RAS-Drift Direct Entry & One-Way Exit (`R2-PERF-04`)**: Adds paired `_enter_new_fiber_impl` (`br x2` on ARM64 / `jmpq *%rdx` on x86_64 — zero `init_context` stores, zero `f.ctx` loads, zero RAS push) and one-way tail-called `_restore_context_impl` (zero dead-fiber register saves, `ret` pops exact caller PC from RAS for 100% RAS prediction hit rate).
  - **Oracle / Fallback Path (`-D PERNO_FIBER_USE_ASM_ORACLE=1`)**: `external_call["perno_fiber_switch", ...]` and `perno_fiber_trampoline` (Mach-O `_perno_fiber_switch` / `_perno_fiber_trampoline` on Darwin) backed by `switch_x86_64_sysv.s`, `switch_aarch64_linux.s`, and `switch_aarch64_darwin.s` with full `.cfi_startproc` / `.cfi_def_cfa` / `.cfi_offset` / `.cfi_endproc` unwind directives.
- **ABI Layouts**:
  - `FiberContextX86_64` (`64 B`, align `8`): saves/restores `rbx, rbp, r12, r13, r14, r15, rsp, rip`.
  - `FiberContextArm64` (`176 B`, align `8`): saves/restores all 21 callee-saved registers (`x19..x28`, `fp`, `lr`, `sp`, `d8..d15`) plus an `8 B` alignment pad at `0x68` so `d8..d15` sit on 16-byte boundaries; **never touches `x18`** on Darwin.

### 7.2 Virtual Stacks, Lazy `madvise` Watermark & `sigaltstack` Diagnostics (`perno/fiber/stack_pool.mojo`, `BL-12`)

- **`VirtualStack` & `StackPool`**: Allocates `FIBER_STACK_USABLE_BYTES = 65536` (`64 KiB`) + `FIBER_GUARD_PAGE_COUNT = 1` bottom page of `os_page_size()` (`16 KiB` on Apple Silicon, `4 KiB` on Linux), protecting the guard page via `mprotect(..., PROT_NONE)` and returning a 16B-aligned `stack_top`. Pool recycling uses **lazy `madvise` reclamation** (`DEFAULT_WARM_STACK_WATERMARK = 16`): `release(stack)` skips `madvise(MADV_FREE)` / `MADV_DONTNEED` while cached stacks stay within the warm watermark (with explicit `release(stack, reclaim)` and `reclaim_excess()` preserved; `munmap` on dealloc).
- **Signal-Safe Stack Overflow Diagnostics**:
  - `setup_thread_sigaltstack()` configures a per-thread alternate stack (`SIGSTKSZ_BYTES`: `131072` on macOS, `32768` on Linux) and `install_fiber_signal_handler()` installs an `SA_ONSTACK | SA_SIGINFO` handler for `SIGSEGV` and `SIGBUS`.
  - `_GuardRegistry` (retrieved via `KGEN_CompilerRT_GetOrCreateGlobal` / `GetGlobalOrNull`) tracks active `[guard_lo, guard_hi)` and `stack_top` bounds using lock-free atomics so the signal handler formats fault address vs fiber guard bounds using only async-signal-safe `write(2, ...)` before `_exit(139)`.

### 7.3 `Fiber`, Origin-Tracked `FiberExecutor[P, origin]` & `FiberIo[P]` (`perno/fiber/executor.mojo`, `BL-01`, `BL-07`, `BL-12`, `BL-23`, `BL-32`, `R2-PERF-04`, `R2-EDGE-04`)

- **Zero-Alloc Stack-Top Embedded `Fiber` CB & `17.1–17.7 ns` Lifecycle (`BL-12`, `BL-32`, `R2-PERF-04`)**: `Fiber` (`not Movable`, offset-0 `resume_header: IntrusiveOpHeader`, `PinnedSlot`-deferred cold `ctx`/`caller_ctx`/`io_storage`/`io_wait`/`io_timer`, single-indirection `_fiber_resume_cb[P]` wired directly into `resume_header.complete_fn`, outlined `@inline(.never)` `StackPool` cold paths over raw buffer) is placed directly at `(stack_top - size_of[Fiber]()) & ~align_mask` inside the pooled 64 KiB `VirtualStack` and launched via `_enter_new_fiber_impl` + tail-called `_restore_context_impl` — cutting spawn+run+recycle from `41.8 ns → 17.08–17.71 ns/fiber` (`2.36×–2.45×` over Stage-1, `>100×` over initial `1,700–2,037 ns`, **`0` heap allocs**; `Yield1` also `1.25×` faster!). `FiberExecutor.run_fiber[R, F]` and free-function `run_fiber(mut shard, f)` unify `raises IoError`, `raises Error`, and non-raising closures returning any `R: Movable & Deinitable` on stack-pinned `_RunBoxRet*` (`0` heap allocs).
- **Single-`poll_and_wait` Idle Loops & Abandoned `async_op` Cleanup (`BL-12`, `BL-23`, `R2-EDGE-04`)**: `run_until_idle()`, `run_until_done()`, and ready-first `run_one_tick()` drain ready fibers before entering a single blocking `proactor.poll_and_wait(...)`, cutting `kevent64` syscalls by `~50%`. `FiberIo.async_op` wires a stack-local `StopSource` into `_FiberAsyncOpReceiver` (`StopTokenProvider`) and registers `Fiber.active_stop_src` (0 ns overhead on normal fibers); `FiberExecutor.__deinit__` walks `_live_head` to mark `FIBER_DONE`, invoke `stop_src[].request_stop(self._wh)` + flush/harvest proactor completions (unlinking stack-resident `async_op` `TimerNode`/proactor ops before `VirtualStack` unmap, `R2-EDGE-04`), cancel `io_timer`/`io_wait`, purge abandoned headers from `CoreShard` queues, and reclaim stacks with `0` leaks/UAFs.
- **Origin-Tracked Borrowing (`BL-07`) & `SEND_ZC` `WAIT_NOTIF` (`BL-01`)**: `FiberExecutor[P: Proactor, origin: MutOrigin]` binds `ref[Self.origin] proactor` / `ref[Self.origin] shard` (0B/0ns, with `__accesses(none Self.origin)` on metadata queries), making silent ASAP destruction of the borrowed `CoreShard`/`Proactor` impossible at compile time. `_fiber_io_op_cb` tracks `SEND_ZC` `CQE_F_MORE` / `WAIT_NOTIF` / `F_NOTIF` so fibers never wake or free stacks before kernel DMA release.

### 7.4 Monomorphized Layer 5 `Io` & Async Networking / Files (`perno/io/*`, `BL-01`, `BL-07`, `BL-11`, `BL-30`, `BL-32`, `BL-38`, `BL-39`, `BL-41`)

- **`trait Io(BufferRecycler)` (`LD-5`, `perno/io/traits.mojo`, `BL-30`, `BL-41`, `BL-43`)**: Renamed from `trait.mojo` → `traits.mojo` and refines `BufferRecycler` directly (so `lease^.release(io)` and `with lease^.scope(io) as data:` compile on any `I: Io` with zero-cost `-O2` ASM parity). Zero-vtable capability passed explicitly as `mut io: I` in registers, providing `worker[origin: MutOrigin](ref[origin] self) -> ref[origin] WorkerHandle`, `async_op`, overloaded `async_run` and `concurrent`, `io_spawn_raw`, `io_await_wait_node`, `io_yield`, `io_accept`, `io_connect`, `io_recv`, `io_recv_buffered`, `io_send`, `io_recycle_buf`/`recycle_buf`, `io_file_read`, `io_file_write`, `io_fsync`, `io_close`, and `io_sleep_ns` (with unbound `ImmPointer[UInt8, _]` read-only params, `BL-41`).
  - **`EagerIo`**: Synchronous POSIX `Io` (`Fd = Int32`); `supports_concurrency()` returns `False`, `concurrent` / `io_spawn_raw` / `io_sleep_ns` raise `IoError.CONCURRENCY_UNAVAILABLE`, and `EagerIo.async_op` rejects `StopAwareSender` at comptime before `connect`/`start` while passing pre-stopped `_EagerWaitOpReceiver` so nested stop-aware ops bail immediately via `set_stopped` with zero proactor registration or stack UAF (`R2-EDGE-05`).
  - **`ProactorIo[P: Proactor, origin: MutOrigin]`**: Origin-tracked synchronous/concurrent adapter borrowing `ref[Self.origin] proactor` / `ref[Self.origin] shard` (`__accesses(none Self.origin)` on metadata queries) with `_proactor_io_complete_cb` handling `SEND_ZC` `CQE_F_MORE`/`WAIT_NOTIF`/`F_NOTIF` cleanly before destroying stack `WaitNode`s.
  - **`FiberIo[P: Proactor]`**: Stackful fiber `Io` capability suspending onto `WaitNode` / `TimerNode` and spawning child fibers on `FiberExecutor[P, origin]`.
  - **`IoGroup[I]` & `IoSelect` (`io_select`)**: Structured child-task join group supporting `raises IoError`, standard `raises Error` + `wait_all_raising(io)` (`BL-32`), and infallible tasks (documenting `{var x}` by-value capture of copyable locals/pointers to prevent `-O3` ASAP stack-slot reuse before `wait_all`), plus two-branch deterministic/raced sender combinator (`__union SelectValue`).
- **TCP, UDP & Async File APIs (`perno/io/{tcp,udp,fs}.mojo`, `BL-30`, `BL-32`, `BL-38`, `BL-39`, `R2-PERF-05`, `R2-EDGE-14`)**:
  - **TCP (`tcp.mojo`)**: Platform-normalized `SockAddr`, stop-aware Layer 0 P2300 Senders (`AcceptSender`, `ConnectSender`, `RecvSender`, `RecvBufferedSender`, `SendSender`, `SendLeaseSender`, `CloseSender`, `RecvTimeoutSender`, `RecvBufferedTimeoutSender`) using zero-byte `OptionalStopSlot` + whole-struct `Pointer(to=self)` LLVM SROA escape (`R2-PERF-05`, `-40 B/op` on non-stop receivers) wired to `submit_cancel` on `StopToken` cancellation (`BL-11`), `io`-parameterized `TcpListener.bind(io, addr)` returning `TcpListener[I.Fd]` (`BL-39`), linear origin-tracked `ClosingListener` / `ClosingStream` `with` guards (`.closing(io)`, `BL-32`), `Deinitable` `ScopedIoLease` returning an empty `Span` when `not self._active` (`R2-EDGE-14`, preventing post-`__exit__` recycled-buffer reads) + `RecvStream.next_scoped(io)` / `next_or_eof(io)` (`BL-30`), and `@inline(.always)` `Span[UInt8, _]` overloads for `recv`/`recv_exact`/`send`/`send_all` (`BL-38`, byte-identical `-O2` ASM).
  - **UDP (`udp.mojo`)**: Non-blocking `UdpSocket[Fd]` (`bind(io, addr)`, `unbound(io)`, `local_addr`, `Span` + pointer `recv_from`/`send_to`, `close`) with cooperative fiber yield/backoff when `io.supports_concurrency()` is `True`.
  - **Filesystem (`fs.mojo`)**: Fluent `OpenOptions`, Layer 0 `FileReadAtSender` / `FileWriteAtSender` / `FileSyncSender`, and `File[Fd]` (`open(io, path, opts)`, `Span` + pointer `read_at`/`write_at`, `sync_all`, `close`).

---

## 8. Phase 6: `perno_gpu/` Bridge, Micro/Macrobenchmarks, Fuzzer & Post-Profile Optimizations (Wave 6 / M6)

### 8.1 Standalone `perno_gpu/` Package (`LD-6`)

- **`perno_gpu/pixi.toml` & Package Isolation (`perno_gpu/perno_gpu/__init__.mojo`)**:
  - Declares `max = "*"` (`conda-forge` + `https://conda.modular.com/max-nightly/`) strictly inside the standalone `perno_gpu/` workspace while keeping core `perno/` 100% free of `max` imports (verified by `test_core_perno_has_zero_max_imports_ld6`).
- **Pinned Memory & Non-Blocking Completion Bridge (`perno_gpu/perno_gpu/domain.mojo`)**:
  - `trait PinnedMemProvider(Movable)` (`ptr`, `byte_len`) and `trait EventQueryProvider(Movable)` (`is_ready(self) -> Bool` — strictly non-blocking).
  - `PinnedIoBuffer[Prov: PinnedMemProvider](IoBuffer)` reports `io_domain_kind() == IoBufferDomain.GPU_PINNED` (`3`) so proactors can route host-pinned GPU staging buffers through zero-copy DMA / I/O paths.
  - `GpuCompletionBridge[Q: EventQueryProvider = _DefaultEventQuery](Deinitable, not Movable)` stores its slot table and counters inside a spinlock-protected `OwnedPointer[_GpuBridgeState]` (0-lock idle fast path in `poll_pending_ptr`, invoking `drop_fn`/`run_or_defer` outside the lock) pairing two non-blocking completion pathways with atomic single-completion guarantees (`BL-26`, `R2-EDGE-06`, `R2-EDGE-07`) plus safe `cancel_event(op)`:
    1. External driver callbacks push intrusive `IntrusiveOpHeader` / `VyukovMpscNode` work via `bridge.waker` (`ShardWaker`) or immutable-`self` `notify_external(self, ...)` / `notify_external_node(self, ...)`, synchronously deactivating & dropping any matching `PendingGpuSlot` before `wake_header` (`R2-EDGE-06`, eliminating UAF after `op` free/unmap and completion theft on reused ops) while updating atomic `_total_external_wakes`.
    2. `as_tick_poll_hook()` (`tick_poll_hook()`) registers a `TickPollHook` invoking pointer-dispatched `poll_pending_ptr` during `CoreShard` Step C and Step I.3. `register_poll_raw` atomically CAS-arms `INIT -> SUBMITTED` under the lock (immediately dropping `query_ctx` if `notify_external` already transitioned `op` to `DONE`, eliminating double completions across `100,000/100,000` raced ops at `-O3`, `R2-EDGE-07`).
- **MAX Bridge Alignment (`perno_gpu/perno_gpu/max_bridge.mojo`, `BL-06`, `BL-35`)**:
  - `MaxHostBuffer[dtype]` (4096 B DMA-aligned via `HOST_DMA_ALIGN = Alignment.of_bytes[4096]()` on `_PinnedSlabBox` while keeping the 3-instr `_bzero` tailcall loop, `BL-35`; `as_span(ref self) -> Span[Scalar[Self.dtype], origin_of(self)]` via `unsafe_ptr=`, `BL-06`), `MaxCompletionFlag` (`Ordering.acquire` `load()`, `Ordering.release` `signal()`, `reset()`), `MaxPinnedIoBuffer`, and `MaxGpuEventPoller` mirror `max.gpu.host.{HostBuffer, CompletionFlag}` (`CompletionFlag.load() >= target_value`, **never** calling blocking `DeviceEvent.synchronize()`), allowing clean builds/tests on Mojo-only hosts while wrapping live MAX GPU handles via pointer/thunk hooks.
- **Composable Fused GPU Pipelines (`perno_gpu/perno_gpu/pipeline.mojo`)**:
  - Fixed-ABI `DevicePassable` `GpuOpTable[dtype, MAX_OPS]` + 14-op `GpuOpKind` (`NOP`, `SCALE`, `BIAS`, `LINEAR`, `CLAMP`, `RELU`, `LEAKY_RELU`, `ABS`, `NEG`, `SQUARE`, `MIN_SCALAR`, `MAX_SCALAR`, `SIGMOID`, `SILU`) and composable `FusedGpuStage[dtype, MAX_OPS]` supporting `|` operator fusion, algebraic `fold_affine()`/`.optimize()`, comptime stage construction, single-pass `vectorize` host-DMA execution over 4096B `MaxHostBuffer`, and `eval_element_at` GPU thread entrypoint.
  - Non-blocking `GpuPipelineExecutor` (`GpuBackendKind`: `HOST_DMA_INLINE`, `HOST_DMA_DEFERRED`, `HOST_DMA_ASYNC_WORKER`, `MAX_DEVICE_HOOK`, gated by `-D PERNO_GPU_ENABLE_MAX_DEVICE=1`) and zero-vtable Layer-0 P2300 `GpuPipelineSender` / `GpuPipelineOp` (`StopAwareSender`, `OptionalStopSlot`, `GpuCompletionBridge.cancel_event`, Step C `TickPollHook` + Dekker `DoorbellHandle`) parameterized with `exec_origin: MutOrigin` and `bridge_origin: MutOrigin` (`BL-07` compile-time origin tracking: zero unsafe casts, zero manual keep-alives, LLVM IR destruction order verified).

### 8.2 Full Stage 1 Hardening & Ergonomics Summary (`BL-01`–`BL-43`)

Following an adversarial multi-challenger audit (`51` runnable probes verified independently on Apple M1, deduplicated into `43` backlog items across Tiers P0–P3), **all 43 items (`BL-01`–`BL-43`)** have been resolved and verified (**`150/150` tests across 17 suites + `4/4` fuzzers + `82/82` formatted `.mojo` files, `0` compiler warnings, `0` hot-path heap allocations**):

| Track | Backlog IDs | Key Verified Upgrades |
| :--- | :--- | :--- |
| **P0 I/O & Linear Safety** | `BL-01`, `BL-02`, `BL-04`, `BL-05`, `BL-08`, `BL-10`, `BL-11` | `SEND_ZC` `WAIT_NOTIF`/`F_NOTIF` single completion across `IoUringProactor`/`FiberIo`/`ProactorIo`; `IOU_PBUF_RING_INC` per-`bid` `consumed_offset` + `UInt32` `active_leases`; `ReadinessAdapter` `fd < 0 -> BADF` guards; `CancelQuarantine.reap` `F_MORE` hold; `BufLease.as_span()` `origin_of(self)`; linear owning `BufLeaseScope` (40B) & `ScopedInFlightOp` with `__accesses` & unified `def __exit__(deinit self)`; `WithTimeout`/`SleepSender`/`IoSelect` `StopToken` cancellation & linear `BufLease` support. |
| **P0 Ownership & Concurrency** | `BL-03`, `BL-06`, `BL-07`, `BL-09` | `OneshotSender` `ONESHOT_NOTIFYING` CAS handshake (`0/210,000` WaitNode UAFs); `MaxHostBuffer.as_span()` `unsafe_ptr=` + `origin_of(self)`; origin-tracked `FiberExecutor[P, origin]` & `ProactorIo[P, origin]` + `__accesses(none Self.origin)`; `OwnedPointer` migration in `Runtime` & `GpuCompletionBridge` + `shard_ref`. |
| **P1 Runtime Speedups & Honest Benchmarks** | `BL-12`–`BL-18` | Naked direct-`ret` ARM64 fiber switch (`14.94 → 7.93 ns`, `1.88×`); stack-top embedded `Fiber` CB + lazy `madvise` + single `kevent64` (`1,700–2,037 ns` / `20K` allocs → **`41.1–41.8 ns` / `0` allocs**, `>40×`, `-50%` syscalls); relaxed/read-only/batched `RigtorpSpsc`; 128B oldest-first Heartbeat deque + `USER_INITIATED` monitor + `join_recurse`/`join_pure`; `comptime DEFAULT_CLOCK_SHIFT = 32`; 100% raw `bench_micro` (`0` loop-overhead subtraction) + honest 2T `bench_l0`/`bench_macro`. |
| **P2+P3 Reliability & Concurrency** | `BL-19`–`BL-26`, `BL-33`–`BL-36` | `TimingWheel` `UInt128` saturation, `FIRING_LEVEL`/`DEFERRED_LEVEL` snapshot drain, O(1) bitmap jump (`13 ms → 0 ms`), `current_tick = target_tick` (`BL-19`); failed-`connect` waiter drain (`BL-20`); `HugeArena` invalid size/align guard (`BL-21`); `WorkerHandle.standalone()` depth-1000 stack trampoline drain (`BL-22`); `FiberExecutor.__deinit__` op-cancel + shard-queue purge (`BL-23`); `CoreMpscChannel` slab reclaim via `SlabAllocator.free_remote_raw` (`BL-24`); `IoUringProactor`/`WindowsIocpProactor`/`ReadinessAdapter` `DONE`/`INIT` & `target_op` cancel guards (`BL-25`); `GpuCompletionBridge` atomic single-completion + `cancel_event` (`BL-26`); `ENABLE_SLAB_STATS`-gated `SegmentHeader.free_count` (`BL-33`); saturating `CalibratedClock.ns_to_raw` (`BL-34`); 4096B DMA-aligned `MaxHostBuffer` (`BL-35`); `EpollProactor` arm counter & `KqueueProactor.submit_close` `_changelist` purge (`BL-36`). |
| **P2+P3 `kqueue` SOTA & Memory Speed** | `BL-28`, `BL-37` | `KqueueProactor`/`ReadinessAdapter` A–E optimizations: compact 128B cache-line `FdSlot` + 32B `PendingIo` (`192 B → 168 B/conn`), zero-copy `ref ev`, gated Dekker fence & unstarted `file_mpsc` skip, `ev.data` `read_avail_hint` (beats C++20 `kevent64` on 32c 64B Echo `p50=107.5 vs 115.5 µs` and 1024B Echo `160K vs 137K QPS` / `p50=111.5 vs 124.1 µs`, `bench-l0` TCP HTTP P16 `+43%` peak, `bench-macro` 1KB Echo `205K QPS` / `p99=311 µs`, FiberIo 64KB Echo `26K → 50K QPS`); `SlabAllocator` `3.03 ns/op` + `TimingWheel` `@inline(.always)` `4.88 ns/op`. |
| **P2+P3 Ergonomics, Mojo 1.3 Idioms & Hygiene** | `BL-27`, `BL-29`–`BL-32`, `BL-38`–`BL-43` | Conditionally-`Deinitable` `PinnedSlot` + `unsafe_deinit`/`unsafe_forget` (`BL-27`); cycle-free `perno` + subpackage preludes, cross-platform `DefaultProactor`, CI-tested `README.md` Quickstart (`BL-29`); `trait Io(BufferRecycler)` + `ScopedIoLease` + `RecvStream.next_scoped`/`next_or_eof` + `@inline(.always)` `BufLease` (`BL-30`); zero-alloc `Runtime.compute`/`parallel_for`/`parallel_reduce`/`block_on`/`run_fiber` (`BL-31`); unified `FiberExecutor.run_fiber[R, F]`, `ClosingStream`/`ClosingListener`, `IoGroup.spawn` `raises Error` + `wait_all_raising` (`BL-32`); `@inline(.always)` `Span` overloads (`BL-38`); `io`-parameterized TCP/UDP/File factories + enriched `not Deinitable` diagnostics (`BL-39`); `__union` `SelectValue` (`-47%` size) & `PopResult` (`16 B`, `BL-40`); `ImmUntrackedOrigin` & unbound `ImmPointer[T, _]` (`BL-41`); `EnumLike` + `match` + reflection `Equatable` (`BL-42`); `std.math.align_up`, `CalibratedClock(TrivialRegisterPassable)`, `guard case`, contextual atomics, `trait.mojo → traits.mojo` (`0` backticks), `82/82` formatted (`BL-43`). |

### 8.2b Full Round-2 Performance & Edge-Case Hardening Summary (`R2-PERF-01`–`09`, `R2-EDGE-01`–`18`)

Following a second-round adversarial audit against commit `fb08a34` (9 A/B-proven speedups + 18 reproduced edge-case bugs across 20+ runnable probes and `x86_64-unknown-linux-gnu` / `arm64-apple-darwin` `-O3` ASM audits), **all 27 Round-2 findings** have been fixed, regression-tested, and independently verified (**`178/178` tests across 17 suites + `12/12` `-D PERNO_SLAB_STATS=1` + `4/4` fuzzers + `86/86` formatted `.mojo` files, `0` compiler warnings, `alloc_spy == 0`**):

| Track | Finding IDs | Key Verified Upgrades |
| :--- | :--- | :--- |
| **Linux `io_uring` P0 Speed & Safety** | `R2-PERF-01`, `R2-PERF-02`, `R2-EDGE-08`, `R2-EDGE-16` | O(1) `_fd_to_fixed_slot` + `_fixed_active_count` (`2,359 ns → 0.335 ns` empty / `0.598 ns` active, **`3,942×–7,043×`**); 16 B AoS `_BufSlotMeta` + `_ring_mask` bitmask + cached SQ head + `@inline(.always)` `_acquire_sqe`/`process_cqe` (`4.19–5.57 ns → 1.297 ns`, **`0` `idiv` & `0` `_debug_assert_fail`** in x86_64 `-O3` ASM); 1024-entry `_cqe_slice_offsets` ring + `buf_size - slice_off` OOB clamp; `on_cqe_buffer_empty` `F_BUF_MORE` `kernel_done=False` + `active_leases == 0` recycle guard. |
| **Scheduler, Sync & Fiber P0/P1 Speed** | `R2-PERF-03`, `R2-PERF-04`, `R2-PERF-06`, `R2-PERF-07` | `Runtime._rt_wait_done` / `_wait_compute_done` `50 µs` clock-paced spin + `~4 µs` deferred sibling wake (**`38.3–39.0 µs → 0.824–1.563 µs`**, `25×–46×` speedup); zero-RAS-drift `_enter_new_fiber_impl` + one-way tail-called `_restore_context_impl` + `PinnedSlot` cold `Fiber` fields + outlined `StackPool` (**`41.8 ns → 17.08–17.71 ns/fiber`**, `2.4×`); 4×-unrolled bitmasked `RigtorpSpsc` batch (`0` `bl _memcpy`, **`738–1,083 M/s` at `B=64`**); Linux x86_64 naked RSB-safe `pushq 56(%rsi); retq` + 2-instr `_mojo_fiber_trampoline`. |
| **L0 Core, Timers & Slab P1/P2 Speed** | `R2-PERF-05`, `R2-PERF-08`, `R2-PERF-09` | Lean L0 `OpState` (`-40 B`, `OptionalStopSlot`, whole-struct `Pointer(to=self)` SROA escape + 16 B STLF alignment: **`4.174 ns → 2.510 ns/op`**, beating `< 3.0 ns` budget); branchless `TimingWheel._place_node` (`RandL0-3`: **`11.60 ns → 5.05 ns/op`**, `2.30×`); `SlabAllocator` 2-hop `_hot_free[cls]` + `free_class`/`free_typed[T]` + hybrid untyped `free` (`Burst64`: **`3.73 ns → 1.64–1.91 ns/op`**, `2.0×–2.3×`, `0` single-block regression). |
| **Proactor, Readiness & I/O Edge Hardening** | `R2-EDGE-01`, `R2-EDGE-05`, `R2-EDGE-09`, `R2-EDGE-10`, `R2-EDGE-14` | `FdSlot` `peer_eof` propagation on `EV_EOF` / `EPOLLRDHUP|EPOLLHUP` (zero hang draining trailing bytes); `cancel_op` clearing `connect_pending` & failing queued `write_waiters` with `ECANCELED`; 32-bit `gen` packed into `kevent64_s.udata` / `epoll_event.data` dropping stale reused-FD same-batch events while keeping exact `comptime assert size_of[FdSlot]() == 128` (`168 B/conn`); `EagerIo.async_op` comptime `StopAwareSender` guard + pre-stopped receiver (zero stack UAF); `ScopedIoLease.as_span()` returning empty `Span` after `__exit__`. |
| **Core, Linear, Wheel, Sync, Runtime, Fiber & GPU Hardening** | `R2-EDGE-02`, `R2-EDGE-03`, `R2-EDGE-04`, `R2-EDGE-06`, `R2-EDGE-07`, `R2-EDGE-11`, `R2-EDGE-12`, `R2-EDGE-13`, `R2-EDGE-15`, `R2-EDGE-17`, `R2-EDGE-18` | `VyukovMpscQueue.has_pending_nonblocking()` checking `effective_head != stub_addr` (fixes 65-task `COOP_BUDGET+1` park deadlock); compile-time `comptime assert` + `rebind_var` Error type safety across all combinators & terminal receivers (`+4` compile-fail fixtures); `FiberExecutor.__deinit__` stopping stack-resident `async_op` before `VirtualStack` unmap; `GpuCompletionBridge` spinlock-protected `OwnedPointer[_GpuBridgeState]`, synchronous slot removal on `notify_external`, and atomic CAS `INIT -> SUBMITTED` (`0/100,000` races); `TimingWheel` re-entrant `advance()` `_firing_head` splice + `next_deadline_ns()` `_firing_head` check; multishot `F_MORE` preservation & `INIT` pre-submit unwind safety in `linear.mojo`; Shard-0 `Runtime.shutdown()` `StopSource` quiescing; wrapping unsigned `RigtorpSpsc.len()`. |

### 8.2c Full Round-3 Zero-Cost UX, Ergonomics & DST Polish Summary (`R3-UX-01`–`10`)

Following a third-round end-to-end developer UX audit across 6 real-world journeys using only top-level `from perno import ...` (`10` probe-verified zero-cost upgrades + `4` compiler/safety-rejected ideas explicitly discarded), **all 10 Round-3 UX items (`R3-UX-01`–`10`)** have landed with **`0` extra ARM64 `-O3` instructions**, **`0` hot-path allocations (`alloc_spy == 0`)**, **`size_of[FdSlot]() == 128` (`168 B/conn`)**, and **zero performance regressions** (**`192/192` tests across 17 `TestSuite` suites + `5/5` CI-checked `examples/` at `-O0`/`-O2` + `12/12` `-D PERNO_SLAB_STATS=1` + `4/4` seeded fuzzers + `93/93` formatted `.mojo` files, `0` compiler warnings**):

| Finding ID | Priority | Key Verified Upgrades | Zero-Cost Proof |
| :--- | :---: | :--- | :--- |
| **`R3-UX-01`** | **P0** | Tightened `TcpStream.recv`/`recv_span`/`recv_exact`/`recv_timeout`/`RecvTimeoutSender`/`RecvSender`, `UdpSocket.recv_from`, and `File.read_at` to `Span[mut=True, UInt8, _]` (compile-fail verified by `tests/compile_fail/fail_immut_span_recv.mojo`), added `@inline(.always)` `StringSpan` write overloads, and completed `IoError.write_to` across all defined errnos. | `12 vs 12` insns (`MutSpan`), `11 vs 11` insns (`StringSpan`), `0` warnings |
| **`R3-UX-02`** | **P0** | Added `IoGroup.for_io(io)` and move-only `IoGroup.spawn(io, arg^, handler)` (`raises Error`, `raises IoError`, infallible), storing `Arg: Movable & Deinitable` inline inside the existing `_GroupTaskBoxArg*` allocation so non-`Copyable` `TcpStream`/`OneshotSender` and loop indices move directly with zero loop-capture aliasing. | `0` extra allocs, `0` extra indirections |
| **`R3-UX-03`** | **P0** | Fixed `oneshot_channel()` + `io.async_op(rx^)` park/wake deadlock via `OneshotSlot.local_worker` fallback (`allocs == 0`), added `CoreShard.oneshot`/`bind_spsc` & `Runtime.oneshot`/`bind_spsc`, exported explicitly whitelisted `SendInt`/`SendScalar[dt]`/`SendString`/`SendBytes`, and added `CoreSpscChannel` `Span` batch & safe `bind` helpers. | `2 vs 2` insns (`SendInt`), `allocs == 0`, `!Send` 100% preserved |
| **`R3-UX-04`** | **P0** | Wired `comptime if Self.P == SimProactor:` virtual clock into `CoreShard` & `FiberExecutor`, added parked `submit_recv`/`submit_recv_buffered`/`submit_accept_multi` waiters, deterministic virtual TCP & virtual FS tables in `SimProactor`, `ProactorConfig.sim_faults`, and monomorphized `io_tcp_bind`/`io_tcp_connect`/`io_file_open` hooks on `Io`. | `10 vs 10` insns on `DefaultProactor`; 250 sim-secs in `3.5 ms` wall time |
| **`R3-UX-05`** | **P0** | Added 8B `TrivialRegisterPassable` `Duration` (`perno/core/duration.mojo`), `Io.sleep(Duration)`/`yield_now()`, zero-alloc `WithStopToken[S]`, in-flight `OptionalStopSlot` on `RecvTimeoutOp`/`RecvBufferedTimeoutOp`, `TcpStream.recv_timeout(io, buf, Duration)`, `TcpListener.accept_stoppable(io, tok)`, and `Span`/`StringSpan` sender overloads. | `4 vs 4` insns (`Duration`), `allocs == 0` on 10s cancel (`~2.4 ms`) |
| **`R3-UX-06`** | **P1** | Added zero-alloc `SockAddr.parse("a.b.c.d:port")`, `localhost`/`any`, `Int` port overloads, `Equatable`, and IPv4 `a.b.c.d:port` `write_to` (retaining explicit `.copy()`, not `ImplicitlyCopyable`). | `allocs == 0`, `0` literal ambiguity |
| **`R3-UX-07`** | **P1** | Added linear `not Deinitable` `ClosingFile` / `ClosingUdpSocket` (`.closing(io)`), `OpenOptions` presets (`read_only`, `write_create`, `read_write_create`, `append_create`, `with_mode(Int)`), `File.create`/`open_read`, and short-I/O-safe `File.write_all_at`/`read_exact_at` with `Int` offsets. | `@inline(.always)` guards, FD close verified on `raise` |
| **`R3-UX-08`** | **P1** | Defaulted `P: Proactor = DefaultProactor` on `Runtime`, `CoreShard`, `FiberExecutor`, `FiberIo`, and `ProactorIo`; single defaulted-keyword `RuntimeConfig`/`ProactorConfig`/`SimFaultConfig`; `with Runtime(...) as rt:`; `Runtime.parallel_reduce` defaulted `min_chunk`; `ComputeCtx.parallel_for`/`parallel_reduce`; 0-arg `TcpStream.recv_stream()`. | `0` runtime cost (comptime defaults / inline wrappers) |
| **`R3-UX-09`** | **P1** | Added zero-cost `DisjointSpan[T]` (`split_disjoint`, `split_at`, `slice`) eliminating `MutUntrackedOrigin` from parallel divide-and-conquer, exported `join_recurse_raises` free function, and added safe `Runtime.register_stop_source(mut src)`. | `196 vs 196` / `210 vs 210` insns at `-O3`, `0` unsafe casts in user code |
| **`R3-UX-10`** | **P2** | Fixed Level 2 → Level 7 import inversion in `perno/core/__init__.mojo`, completed top-level & subpackage preludes (verified `test-cross` 9/9 PASS), deprecated `RecvStream.next` pointing to `next_scoped`/`next_or_eof`, updated `README.md` with Layer Guide + verbatim Quickstarts, and added 5 CI-checked `examples/` (`-O0` & `-O2`). | `0` import cycles, `0` warnings across 93 `.mojo` files |

*Explicitly Rejected in Round 3 (preserving Speed & Safety)*: (1) `split_disjoint_mut` returning same-origin `Tuple[Span[T, origin], Span[T, origin]]` (rejected by Mojo 1.3 exclusivity → replaced by `DisjointSpan[T]`); (2) `Closing* .__enter__` returning `ref` (copies non-`ImplicitlyCopyable` `TcpStream` in Mojo 1.3 `with ... as`); (3) blanket `SendVal[T: TrivialRegisterPassable](Send)` (allows raw `MutPointer` smuggling → replaced by whitelisted `SendInt`/`SendScalar`/`SendString`/`SendBytes`); (4) making 136B `SockAddr` `ImplicitlyCopyable` (risks hidden copies on hot UDP paths → solved by `IoGroup.spawn(io, addr.copy(), ...)`).

### 8.3 Honest Microbenchmark Suite (`pixi run bench-micro`)

Measured sequentially on an idle Apple Silicon M1 (`arm64-apple-darwin27.2.0`), `mojo build -O3`, P-core `QOS_CLASS_USER_INITIATED` (`QOS_CLASS_USER_INTERACTIVE` for 2T SPSC P+P benchmarks), **100% raw timings with ZERO loop-overhead subtraction**, `inlined_assembly` `"r,~{memory}"` / `"=r,0"` DCE barriers, and `DYLD_INSERT_LIBRARIES=/tmp/libperno_alloc_spy.dylib` (`alloc_spy_active == True`, **`0` hot-path allocations** across every timed region):

| Benchmark | Measured (`pop.inline_asm`) | Baseline (`DESIGN.md` R3) | `alloc_spy` | Notes |
| :--- | :---: | :---: | :---: | :--- |
| 2a. L0 `OpState` static fused (`Just\|Then`) | **`0.430 ns/op`** | `0.429 ns/op` | `0` | Zero-cost compile-time fusion (~1.4 cycles) |
| 2b. L0 `OpState` dynamic (`LetVal+Pin+2xHdrCB`) | **`2.434 ns/op`** | `2.510 ns/op` | `0` | Beats `< 3.0 ns` L0 budget (`128 B` `OpState`) |
| 3a. `SlabAllocator[False]` local alloc + free (raw) | **`2.722 ns/op`** | `3.26 ns/op` | `0` | Hybrid `STATS=False` (`0` stat insns in `-O3` ASM) |
| 3b. `SlabAllocator[False]` Burst64 (`free_class`, raw) | **`1.761 ns/op`** | `1.64–1.91 ns/op` | `0` | 2-hop `_hot_free[cls]` fast path |
| 4a. `TimingWheel` sweep insert + cancel (raw) | **`4.218 ns/op`** | `5.02 ns/op` | `0` | L0+L1 monotonic sweep |
| 4b. `TimingWheel` `RandL0-3` insert + cancel | **`4.185 ns/op`** | `5.05 ns/op` | `0` | Branchless 4-level wheel |
| 5. `CoreShard` local spawn + LIFO (raw) | **`2.114 ns/op`** | `2.52–2.57 ns/op` | `0` | At 13-instr ARM64 indirect-call floor |
| 6a. `RigtorpSpsc` 1T escaped (real atomics) | **`7.70 ns/op`** (`129.8 M/s`) | `8.56–9.09 ns/op` | `0` | Verified `ldapr`/`stlr` in `-O3` ASM |
| 6c. `RigtorpSpsc` 2T stream (`B=16`, CAP=1024) | **`386.0 M/s`** | `173–373 M/s` | `0` | 4×-unrolled bitmasked batch (`0` `bl _memcpy`) |
| 6d. `RigtorpSpsc` 2T stream (`B=64`, CAP=1024) | **`0.891 ns/op`** (**`1,122.9 M/s`**) | `465–1,083 M/s` | `0` | `>1.1B msgs/s` cross-core throughput |
| 6e. `RigtorpSpsc` 2T cross-core RTT | **`118.2 ns`** (`59.1 ns` 1-way) | `179.3–272.9 ns` | `0` | Beats C++20 `266 ns` & Rust `264 ns` on P+P |
| 7a. `Heartbeat` `join_pure` unpromoted (raw) | **`0.921 ns/op`** | `0.962 ns/op` | `0` | Opaque leaves, 0B frameless fast path |
| 7b. `Heartbeat` `join_recurse` Tree-Sum (16.7M) | **`1.789 ms`** (**`4.24×` Seq**) | `2.58–3.32 ms` | `0` | 4 P-cores, 128B oldest-first deque |
| 7c. `Runtime.compute()` short-task RTT | **`0.445 µs/call`** | `0.82–1.73 µs/call` | **`0`** | Clock-paced adaptive spin, `0` allocs |
| 8a. Stackful `FiberContext` switch | **`7.237 ns/switch`** | `7.62–9.62 ns/switch` | `0` | Pure-Mojo naked direct-`ret` ARM64 `pop.inline_asm` |
| 8b. `FiberExecutor` spawn + run + recycle (20K) | **`16.833 ns/fiber`** | `17.70 ns/fiber` | **`0`** | Zero-RAS-drift direct entry + one-way restore |
| 9. Idle connection footprint | **`168 B/conn`** (`8+128+32`) | `168 B/conn` | — | Budget `< 512 B` (`comptime assert size_of[FdSlot]() == 128`) |
| 10. Hot-path `perno_alloc_spy_count()` | **`0`** | `0` | **`0`** | Strictly `== 0` across every timed region |

### 8.4 Honest Macrobenchmark Suite (`pixi run bench-macro`)

Fixed-allocation `HdrHistogram`, `getrusage` (`peak_rss_kb = 20752`), `alloc_spy` (`alloc_spy_active = True`, **`0` allocations across every timed workload**), and syscall counters measured sequentially on an idle Apple Silicon M1 (`-O3`):

| Workload | Variant | QPS | `p50 (µs)` | `p99 (µs)` | `Allocs` | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| TCP Echo 64B (64c) | `Layer-0 Kqueue` | `158,465` | — | — | **`0`** | `write_arms=0`, `128B FdSlot` |
| TCP Echo 64B (64c) | `Layer-1 FiberIo` | **`214,595`** | — | **`327.7`** | **`0`** | Beats POSIX QPS (`1.56×`) |
| TCP Echo 64B (64c) | `POSIX Blocking (conc)` | `137,979` | — | — | `0` | 128 threads |
| TCP Echo 1024B (64c) | `Layer-0 Kqueue` | **`217,665`** | — | **`327.7`** | **`0`** | **`4.4×` lower p99 vs POSIX** |
| TCP Echo 1024B (64c) | `Layer-1 FiberIo` | **`205,579`** | — | **`344.1`** | **`0`** | **`4.2×` lower p99 vs POSIX** |
| TCP Echo 1024B (64c) | `POSIX Blocking (conc)` | `145,978` | — | `1,441.8` | `0` | 128 threads |
| TCP Echo 65536B (32c) | `Layer-0 Kqueue` | **`67,741`** | — | **`507.9`** | **`0`** | **`5.4×` lower p99 vs POSIX** |
| TCP Echo 65536B (32c) | `Layer-1 FiberIo` | **`65,044`** | — | — | **`0`** | Beats POSIX QPS (`1.22×`) |
| TCP Echo 65536B (32c) | `POSIX Blocking (conc)` | `53,238` | — | `2,752.5` | `0` | 64 threads |
| **HTTP/1.1 P16 2T (32c)** | `Layer-0 Kqueue (batch)` | **`3,151,199`** | **`155.6`** *(batch)* | **`204.8`** *(batch)* | **`0`** | 2T separate proactors, `write_arms=0` |
| **HTTP/1.1 P16 2T (1c)** | `Layer-0 Kqueue (batch)` | **`781,507`** | **`20.5`** *(batch)* | **`26.6`** *(batch)* | **`0`** | 2T separate proactors, `write_arms=0` |
| 90/10 Skewed Hot-Core | `Strict !Send TPC` | `166,329` | — | — | **`0`** | Strict core-pinned baseline |
| 90/10 Skewed Hot-Core | `Idle Send Steal` | **`649,711`** | — | — | **`0`** | **`3.91×` QPS, `4.00×` lower p99** |
| Tree-Sum (`16.7M` nodes) | `Sequential` / `Heartbeat` / `pthread` | — | `7,340` / **`1,801`** / `2,030` | — | **`0`** | **`4.13×`** vs Seq (`4` P-cores, `join_recurse`) |
| Parallel Quicksort (`262K`) | `Sequential` / `Heartbeat` / `pthread` | — | `12,860` / **`3,974`** / `5,240` | — | **`0`** | **`3.21×`** vs Seq (`4` P-cores, `join_recurse`) |

### 8.5 Honest Head-to-Head SOTA Comparison (Apple Silicon M1)

All SOTA baselines compiled from source on the same Apple M1 host (`clang++ -std=c++20 -O3`, `rustc -O`, `zig 0.17.1 -OReleaseFast`, `mojo build -O3`) and measured sequentially on an idle CPU:

| Workload | Perno (`-O3`) | C++20 (`clang++ -O3`) | Rust (`rustc -O`) | Zig (`0.17.1 -OReleaseFast`) | Honest Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **ARM64 Fiber Switch** (21 callee-saved regs) | **`7.237 ns`** *(naked `pop.inline_asm`)* | `8.07–8.10 ns` | — | `7.96–7.97 ns` | **Beats C++20 & Zig**; x86_64 RSB-safe (`R2-PERF-07`) |
| **Fiber Spawn+Run+Recycle (20K, `alloc_spy`)** | **`16.833 ns/fiber`, `0` allocs** | — | — | — | **`>100×` vs initial `1,700–2,037 ns`**, `0` allocs |
| **L0 Dynamic `OpState` (`LetValue+Then+2×HdrCB`)** | **`2.434 ns/op`, `128 B`, `0` allocs** | — | — | — | **Beats `< 3.0 ns` L0 budget** |
| **2T Cross-Core SPSC Stream (`B=16` / `B=64` P+P)** | **`386.0 M/s` (`B=16`) / `1,122.9 M/s` (`B=64`)** | `181–308 M/s` (`B=16`) | `196–312 M/s` (`B=16`) | — | **Beats C++20 & Rust on P+P**, **`>1.1B/s` at `B=64`** |
| **2T Cross-Core SPSC RTT (P+P)** | **`118.2 ns`** (`59.1 ns` 1-way) | `238.5–266.0 ns` | `254.5–264.4 ns` | — | **Beats C++20 & Rust** |
| **`Runtime.compute()` Short-Task RTT** | **`0.445 µs`, `0` allocs** | — | — | — | Sub-microsecond external submission RTT |
| **4-Core Tree-Sum (`16.7M` nodes)** | **`1.801 ms` (`4.13×` Seq)** | `2.478–2.564 ms` | `2.46–2.50 ms` | — | **Beats C++20 (`1.38×`) & Rust (`1.37×`)** |
| **4-Core Quicksort (`262K` keys)** | **`3.974 ms` (`3.21×` Seq)** | `4.85–5.09 ms` | `4.24–5.11 ms` | — | **Beats C++20 & Rust** |
| **2T TCP HTTP/1.1 P16 (`32c`, `127.0.0.1`)** | **`3,151,199 QPS`** (`batch_p50=155.6 µs`, `p99=204.8 µs`) | `1.31M–1.35M QPS` | — | — | **Exceeds C++20 `kevent64`** (`0` allocs, `0` write arms, `128 B` `FdSlot`) |
| **2T TCP Echo 1024B (`64c`, L0 / FiberIo)** | **`217,665 QPS` (`p99=327.7 µs`) / `205,579 QPS` (`p99=344.1 µs`)** | `137K QPS` (`32c`, `p99=554 µs`) | — | — | **Beats C++20 & POSIX** (`4.2×–4.4×` lower p99 vs POSIX, `0` allocs) |
| **Linux `io_uring` `lookup_fixed_slot` / `BufRing`** | **`0.335–0.598 ns` / `1.297 ns`** (`0` `idiv`, `0` `dbg_assert`) | — | — | — | **`3,942×–7,043×`** & **`3.2×–4.3×`** micro-verified + x86_64 ASM verified |

### 8.6 Seeded Fuzzer Suite (`bench/bench_fuzz.mojo`)

Compiled with `mojo build -O2 -I . bench/bench_fuzz.mojo` (`Xoshiro256**`, `12,000` ops per suite):
- **HTTP/1.1 & RESP Incremental Parser Fuzzer**: `12,000` chunk-split / malformed / pipelined iterations (`frames_parsed=30378`, `0` crashes/OOBs).
- **`RigtorpSpsc` State-Machine Fuzzer**: `12,000` single-thread + `12,000` 2-thread wraparound / partial-fill ops (`total=113637`, exact checksum invariant).
- **`TimingWheel` Oracle Fuzzer**: `12,000` random insert/cancel/overflow/advance steps (`timers_fired=1243`, exact `SortedOracle` deadline parity).
- **`SimProactor` Chaos DST Fuzzer**: `12,000` chaos ops (`500` seeds × `24` mixed net/disk/`BufLease`/cancel ops under `SimFaultConfig.chaos()`, `0` leaks).

### 8.7 End-to-End Platform & Hardware Execution Boundary

| Environment | Verified Live vs Cross-Target |
| :--- | :--- |
| **macOS Apple Silicon (`arm64-apple-darwin27.2.0`)** | Full native execution of all `285/285` `TestSuite` tests across 28 runs (`pixi run test` 213/213 + `9/9` examples, `test-dst` 3/3, `test-compile-fail` 13/13, `test-cross` 9/9, `-D PERNO_SLAB_STATS=1` 29/29, isolated `test-mojoc-core` 9/9 `mojo run` + 9/9 `mojo build -O3`, plus isolated `test-mojoc-gpu`): `perno/sys/*`, `sync/*`, `mem/*`, `core/*`, `KqueueProactor`, `SimProactor` DST, `CoreShard`/`HeartbeatMonitor`/`Runtime`, `Fiber` (`pop.inline_asm` + `switch_aarch64_darwin.s`), `Io`/`Tcp`/`Udp`/`File`, opt-in `perno/pipeline/`, `perno/introspect/`, `perno/simd/`, `perno/resilience/`, standalone `perno_gpu/` bridge + fused GPU pipeline, `bench-l0`, `bench-micro`, `bench-macro`, and `bench_fuzz`. |
| **Linux (`x86_64`, `aarch64`) & Windows (`x86_64`)** | Cross-compiled LLVM IR / assembly (`--emit=llvm`, `--emit=asm`), ABI `comptime assert` checks, opt-in Option B submodules & `perno_gpu`, Linux `IoUringProactor` 4-tier probe/fallback (`LD-3`) policy tests, and `.s` context-switch assembly verified on macOS; **live kernel `io_uring`/`epoll`/`IOCP` syscalls require a native Linux (5.15–6.15+) or Windows host**. |
| **MAX GPU Hardware (`max.gpu.host`)** | `perno_gpu` declares `max` inside `perno_gpu/pixi.toml`, guards live device paths behind `-D PERNO_GPU_ENABLE_MAX_DEVICE=1`, and tests its `MaxHostBuffer`/`MaxCompletionFlag`/`FusedGpuStage`/`GpuPipelineExecutor`/`GpuPipelineSender` & `CoreShard` Step C bridge on Mojo-only hosts; **live GPU DMA / device execution requires a host with `max` GPU drivers/hardware**. |

---

## 9. Phase 7: Mostra-Inspired Ergonomics, Hybrid Slab Stats & Precompiled `.mojoc` Packaging

### 9.1 Hybrid `SlabAllocator[STATS]` & Generic `CoreMpscChannel` (`perno/mem/slab.mojo`, `perno/sync/channels.mojo`)

- **Design**: Replaced the pure global `-D PERNO_SLAB_STATS` toggle with `comptime DEFAULT_SLAB_STATS: Bool = get_defined_bool["PERNO_SLAB_STATS", False]()`, backwards-compatible `comptime ENABLE_SLAB_STATS: Bool = DEFAULT_SLAB_STATS`, `struct SlabAllocator[STATS: Bool = DEFAULT_SLAB_STATS](Defaultable, Deinitable, not Movable)`, and `comptime StatsSlabAllocator = SlabAllocator[STATS=True]` (re-exported from `perno.mem` and `perno`). Internal counter updates use `comptime if Self.STATS:`.
- **Zero Viral Type Parameters**: `CoreShard` embeds `var slab: SlabAllocator[]` (Mojo 1.3 concrete default-parameter binding), keeping `CoreShard`, `Runtime`, `FiberExecutor`, and `ProactorIo` free of `SLAB_STATS` type parameters while still honoring `-D PERNO_SLAB_STATS=1`.
- **Generic MPSC Slab Methods**: `CoreMpscChannel.send_slab[STATS: Bool]` and `try_recv_slab[STATS: Bool]` accept any `SlabAllocator[STATS]` (including mixed-mode cross-shard remote free/reclaim between `StatsSlabAllocator` and `SlabAllocator[False]`).
- **Zero-Overhead `-O3` ARM64 ASM Proof (`--emit=asm`)**:
  - `alloc_class(0)` fast path: `SlabAllocator[False]` emits **6 instructions** (zero `0xffffffffffff0000` mask, zero `free_count` RMW, zero `_local_allocs` increment) vs **13 instructions** for `StatsSlabAllocator` (+7 accounting insns).
  - `free_class(0)` and `free()` fast paths: `SlabAllocator[False]` emits **10 instructions** vs **16 instructions** for `StatsSlabAllocator` (+6 accounting insns).
  - `SegmentHeader` remains strictly `128 B` (`align == 128`), `bench-micro` shows zero regression (`2.722 ns` single, `1.761 ns` Burst64, `alloc_spy == 0`), and `tests/test_slab_hybrid.mojo` (6/6) verifies both modes side-by-side without `-D PERNO_SLAB_STATS=1` as well as with `-D PERNO_SLAB_STATS=1`.

### 9.2 Layer-0 P2300 Operator Algebra (`perno/core/combinators.mojo`, `perno/core/algebra.mojo`)

- **`ComposableSender` & `SenderAdaptor` (`0 B` overhead)**: Mixin trait on all core Layer-0 senders (`Just`, `JustError`, `SleepSender`, `Then`, `LetValue`, `WhenAll`, `WhenAllFlat`, `IoSelect`, `WithTimeout`, `WithStopToken`, `GroupSender`, `PipeSender`) providing `|` (`then`, `let_value`, `with_timeout`, `with_stop_token`, and extensible Option B `SenderAdaptor` stages) and associatively flattened `&` via variadic `WhenAllFlat[*Ss]` (`a & b & c` produces a flat 3-tuple rather than nested pairs; `group(...)` opts into nested tuples; `pipe(...)` lifts external `Sender`s onto the LHS).
- **Linear `BufLease` & Stop Cancellation Safety**: `WhenAllFlatOp` uses decoupled `_WhenAllFlatShared` with `@staticmethod` raw-pointer callbacks (zero `noalias` UB across `-O0`/`-O2`/`-O3`), inline `Tuple[*OpSlots]`/`Tuple[*ValSlots]`, compile-time `_AllSameError`, top-down `StopToken` + sibling error cancellation, and tightened `StopAwareSender` conformance (`Ss.all_conforms_to[StopAwareSender]() and _AllValuesDeinitable[Ss]`, preventing unsafe multi-branch non-`Deinitable` fanout under `WithTimeout` at compile time).
- **Zero-Cost Proof**: `-O3` ARM64 ASM of `Just(x) | then(_add1) | let_value(_mul3_sender)` is byte-identical (3 insns) to direct `LetValue(Then(...), ...)`; `Just(a) & Just(b) & Just(c) | then(_sum3)` folds to 3 insns (`add`, `add`, `ret`); `tests/test_core_algebra.mojo` (6/6) passes at `-O0`/`-O2`/`-O3` and `-D ASSERT=all` with `alloc_spy == 0`, and `tests/compile_fail/runner.mojo` passes 13/13.

### 9.3 Opt-In Compute Pipelines, `comptime_run`, Introspection & Zero-Cost Tracing (`perno/pipeline/`, `perno/introspect/`)

- **Single Front-Door Heartbeat Compute DAGs (Level 6b/7a)**: `Stage` / `ComposableStage` support `|` (sequential), associatively flattened `&` (parallel fan-out over `HeartbeatExecutor` / `ComputeCtx.join_pure`), `group(...)`, `{imm}` closures (`stage(...)`), value-owning `Owned*` stages, `named[...]`, `identity`, `select`, origin-safe `spread`, `zip_stages`, `branch`, `map_stage`, `reduce_stage`, and fused `map_reduce_stage`. Calling `stage.run(rt, x)` / `rt_run(rt, stage, x)` enters `rt.compute(...)` **once** for the entire DAG (avoiding per-stage external-submission RTT and using `~0.92 ns` Heartbeat splits inside; verified `<= 1` shard-0 wake across an 11-stage nested DAG).
- **Compile-Time Evaluation (`perno/pipeline/compt.mojo`)**: Zero-sized `ComptStage` (`F`, `Unit`, `Id`, `Spread`, `Group`, `Parallel`, `Sequence`) evaluates sequentially at compile time via `comptime_run[x]` (`comptime assert`) and executes in parallel at runtime on Heartbeat (`ComputeCtx` / `Runtime`).
- **Static Introspection (`perno/pipeline/introspect.mojo`, `perno/introspect/`)**: `GraphStats` (`node_count`, `depth`, `max_fanout`, `group_count`), `to_mermaid()` (`flowchart LR`), and `to_dot()` (`digraph PernoPipeline` with subgraphs and diamond `Branch` nodes) carry zero runtime cost unless invoked.
- **Zero-Cost Tracing (`perno/pipeline/tracing.mojo`, `executors.mojo`)**: `PipelineExecutor` defaults `comptime IS_TRACING: Bool = False`, compiling away 100% of instrumentation (`probe_inline_pipe` / `probe_compt_pipe` emit 5 ARM64 `-O3` insns byte-identical to direct arithmetic; `probe_hb_untraced` 42 insns with 0 `CalibratedClock`/`cntvct_el0`/`BranchTraceBuffer` insns vs `probe_hb_traced` 628 insns). When `IS_TRACING = True`, `BranchTracingExecutor` records `CalibratedClock.now_ns()` spans into `@align(128)` stack-resident lock-free `BranchTraceBuffer`s (zero mutexes/atomics/allocs per branch) merged deterministically after `&` joins; `Named.run_with` delegates executor-backed 1-node stages via `exec.as_untraced()` so parallel `Map`/`Reduce` retains full Heartbeat concurrency under tracing without duplicate inner spans.

### 9.4 Opt-In Perno-Native Resilience (`perno/resilience/`, Level 7b)

- **Zero Ambient TLS (`LD-5`) & Real `StopToken` Cancellation**:
  - **Layer-0 Senders (`perno/resilience/senders.mojo`)**: Zero-allocation `ComposableSender`s + `SenderAdaptor` pipe stages (`RetryPolicy`, `Retry` using `TimingWheel`/`SleepSender` with exponential backoff and zero thread-blocking sleeps, `Fallback`, `Recover`, `Timeout`, `AfterDelay`, immediate & hedged `Race`, `HedgedSelect`). Both `Fallback` and `Recover` strictly refuse to mask `set_stopped()` / `IoError.STOPPED` / active `StopToken`, and all combinators preserve linear `not Deinitable` `BufLease` values with `alloc_spy == 0`.
  - **Layer-1 `Io`/`FiberIo` Ergonomics (`perno/resilience/io.mojo`)**: `sleep_stoppable`, `retry`, `fallback`, `recover`, `timeout` (stack-pinned zero-alloc `_IoTimeoutGuard` on `TimingWheel` + chained child `StopSource`), `race`, and `hedged_race` (structured concurrency always joining child fibers before return and canceling the loser via `StopToken`). Verified across 20 deterministic `SimProactor` virtual-time DST seeds (`< 1 ms` wall time, zero leaks) and live `DefaultProactor` loopback TCP (`tests/test_resilience.mojo` 9/9).

### 9.5 Opt-In Register-Fused SIMD Compute (`perno/simd/`, Level 6b/7a)

- **`SimdKernel` & `FusedSimd` (`perno/simd/kernels.mojo`)**: `ScaleSimd`, `BiasSimd`, `LinearSimd` (IEEE-754 `SIMD.fma` for floats, exact `v * s + b` for ints), `ClampSimd`, `CastSimd`, and `SimdFn` chain via `|` into a single register-fused kernel evaluated through `std.algorithm.vectorize[simd_kernel_width[K]()]` with compile-time dtype checking. `-O3` ARM64 ASM of a 5-stage `ScaleSimd | BiasSimd | ClampSimd | SimdFn | CastSimd` chain compiles to a single 11-instruction NEON loop (`ldr d7`, `fmla.2s`, `fminnm.2s`, `fmaxnm.2s`, `fmul.2s`, `fcvtl`, `str q7`) with hoisted constants and 0 intermediate buffers (`x86_64` ASM verified `mulps`/`addps`/`minps`/`maxps`/`cvtps2pd`).
- **Cache-Tiled Parallel Spans (`perno/simd/par_span.mojo`)**: `ParSpanStage` / `par_span` (`DEFAULT_SIMD_TILE_SIZE = 4096`) executes directly over `DisjointSpan[T]` + `ComputeCtx.join_recurse` / `Runtime.parallel_for_chunks` (inheriting Apple Silicon P-core QoS and Linux affinity), exposing zero-copy out-of-place and in-place `Span`/`MutSpan` APIs (`alloc_spy == 0` verified across odd tail lengths `0..65537`) plus `List` overloads (`tests/test_simd.mojo` 5/5).

### 9.6 Apache-2.0 Licensing, Precompiled `.mojoc` Packaging & Wave 3A Verification

- **Licensing**: Root [`LICENSE`](LICENSE) provides standard **Apache License, Version 2.0** for core `perno`; optional `perno_gpu/` when combined with Modular's MAX SDK remains subject to the MAX License for MAX components.
- **Precompilation & Conda Recipe**:
  - `pixi run build-package` runs `mojo precompile --Werror perno -o package/perno.mojoc` (`0` warnings, `0` cycles; auto-includes opt-in Option B subpackages without force-importing them in `perno/__init__.mojo`, and preserves non-elaborated IR so `SlabAllocator[STATS=True]` / `StatsSlabAllocator` work without `-D` flags).
  - `pixi run build-gpu-package` runs `mojo precompile --Werror -I package perno_gpu/perno_gpu -o package/perno_gpu.mojoc` (`0` warnings, `0` cycles).
  - [`conda.recipe/recipe.yaml`](conda.recipe/recipe.yaml) follows Mojo's `rattler-build` packaging conventions: installs `${{ PREFIX }}/lib/mojo/perno.mojoc`, pins `pin_compatible('mojo-compiler')`, declares `license: Apache-2.0` / `license_file: LICENSE`, and runs `tests/test_mojoc_consumer.mojo` via both `mojo run` and `mojo build -O3`.
- **Isolated User-Perspective `.mojoc` Testing (`pixi run test-mojoc`)**:
  - `test-mojoc-core` copies **only** `package/perno.mojoc` into a clean `/tmp/perno_mojoc_user_test/package` directory (zero access to raw `.mojo` sources, no `-I .`), asserts `package/` contains solely `perno.mojoc`, and executes all 9 downstream user journeys in `tests/test_mojoc_consumer.mojo` (top-level prelude TCP echo / `Runtime.compute` / `SimProactor` DST, live `alloc_spy == 0` enforcement, coexisting `SlabAllocator()` + `StatsSlabAllocator()` without `-D PERNO_SLAB_STATS=1`, `perno.simd`, Layer-0 `|`/`&`/`group` + linear `BufLease`, `perno.pipeline` + `perno.introspect` + `Tracing`, and `perno.resilience`) under **both** `mojo run --Werror` (9/9) and `mojo build --Werror -O3` with `PERNO_REQUIRE_ALLOC_SPY=1` (9/9, `alloc_spy == 0`).
  - `test-mojoc-gpu` verifies an isolated consumer with solely `perno.mojoc` + `perno_gpu.mojoc` under both `mojo run --Werror` and `mojo build --Werror -O3`.
- **Full Verified Gate Count**: **285/285** `TestSuite` tests across 28 runs (`pixi run test` 213/213 across 20 runs + 9/9 `examples/` including `examples/ergonomic_pipelines.mojo`, `test-dst` 3/3, `test-compile-fail` 13/13, `test-cross` 9/9, `-D PERNO_SLAB_STATS=1` 29/29, `test-mojoc-core` 18/18, plus `test-mojoc-gpu`), `0` warnings, `0` `max` imports in `perno/` (`LD-6`), `0` ambient TLS / `std.runtime._asyncrt` (`LD-5`), and `122/122` formatted `.mojo` files.
